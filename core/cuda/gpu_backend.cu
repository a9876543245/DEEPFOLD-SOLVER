/**
 * @file gpu_backend.cu
 * @brief CUDA implementation of ISolverBackend.
 *
 * Phase 4.1 status:
 *   - prepare() uploads tree, matchup matrix, reach probabilities to device,
 *     allocates per-iteration solver state (regrets, strategy_sum,
 *     current_strategy).
 *   - iterate() still throws — Phase 4.5 implements the backward pass.
 *   - finalize() still throws — Phase 4.9 implements strategy download.
 *
 * The Impl struct owns all device memory and guarantees cleanup via RAII.
 */

#include "gpu_backend.h"
#include "types.h"
#include "isomorphism.h"
#include "card.h"
#include "showdown_rank_blocker.h"
#include "terminal_plan.h"
#include "gpu_value_layout.h"

#include "util.cuh"
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// Forward declarations for kernel launch helpers defined in other .cu files
// (cfr_kernel.cu and eval_kernel.cu). These are in namespace deepsolver::gpu.
// ============================================================================
namespace deepsolver {
namespace gpu {

// B1a inc 3: strategy-source modes, mirroring cfr_kernel.cu's enum. Kept as
// named constants here so the call sites read as intent, not magic ints.
constexpr int kStratSrcMaterialized = 0;
constexpr int kStratSrcRegrets      = 1;
constexpr int kStratSrcSum          = 2;

// B1a: strat-shaped state is COMPACT — indexed by d_node_offset[node] slot
// table, player nodes only, stride nc. Increment 2: no action_values buffer —
// aggregate and update_regrets gather child node_values directly. Increment 3:
// no current_strategy buffer either — the readers take a source pointer plus a
// mode (0 = materialized buffer, 1 = regret-match on the fly, 2 = normalize
// strategy_sum on the fly). See cfr_kernel.cu's StrategyRow.
void launch_compute_strategy(
    const float* d_regrets, float* d_current_strategy,
    const uint8_t* d_num_children, const uint8_t* d_node_types,
    const uint32_t* d_node_offset,
    uint32_t num_nodes, uint16_t nc);

void launch_propagate_reach(
    const uint8_t* d_node_types, const uint8_t* d_active_player,
    const uint8_t* d_num_children,
    const uint32_t* d_node_offset,
    const uint32_t* d_level_indices, uint32_t num_level_nodes,
    const float* d_strat_src, int strat_src_mode,
    float* d_reach, const uint32_t* d_reach_row_oop,
    const uint32_t* d_reach_row_ip, uint16_t nc,
    int players);   // bit 0 OOP, bit 1 IP: whose reach rows to (re)write

void launch_aggregate_node_values(
    const uint8_t* d_node_types, const uint8_t* d_active_player,
    const uint8_t* d_num_children,
    const uint32_t* d_children_offset, const uint32_t* d_children,
    const uint8_t*  d_runout_weight,
    const uint32_t* d_node_offset, const uint32_t* d_value_row,
    const uint32_t* d_level_indices, uint32_t num_level_nodes,
    const float* d_strat_src, int strat_src_mode,
    float* d_node_values,
    uint16_t nc, int traverser,
    float* d_regrets, float pos_disc, float neg_disc,
    // gridDim.z = num_traversers; blockIdx.z picks the traverser and offsets
    // node_values by blockIdx.z * value_span. 1 / 0 reproduces the old launch.
    int num_traversers = 1, size_t value_span = 0, DeviceRunoutMaps rm = {},
    // CFR passes only (d_regrets set): the fused strategy_sum update.
    float* d_strategy_sum = nullptr, const float* d_reach = nullptr,
    const uint32_t* d_reach_row_oop = nullptr, const uint32_t* d_reach_row_ip = nullptr,
    float strat_weight = 0.0f, int ss_mode = 0);

// Postsolve variant: max-over-actions at traverser-acting nodes.
// Same signature as launch_aggregate_node_values.
void launch_aggregate_node_values_br(
    const uint8_t* d_node_types, const uint8_t* d_active_player,
    const uint8_t* d_num_children,
    const uint32_t* d_children_offset, const uint32_t* d_children,
    const uint8_t*  d_runout_weight,
    const uint32_t* d_node_offset, const uint32_t* d_value_row,
    const uint32_t* d_level_indices, uint32_t num_level_nodes,
    const float* d_strat_src, int strat_src_mode,
    float* d_node_values,
    uint16_t nc, int traverser, DeviceRunoutMaps rm = {});

void launch_showdown_terminal(
    const float* d_matchup_ev, const float* d_matchup_valid,
    const float* d_canonical_weights, const float* d_reach_opp,
    uint16_t nc, float half_pot, int perspective,
    float* d_out);

void launch_fold_terminal(
    const float* d_matchup_valid, const float* d_canonical_weights,
    const float* d_reach_opp, uint16_t nc, float half_pot,
    float sign_for_perspective, int perspective, float* d_out);

void launch_terminal_level(
    const uint8_t* d_node_types,
    const uint8_t* d_terminal_types,
    const float* d_pots,
    const uint32_t* d_parent_indices,
    const float* d_bet_into,
    const int32_t* d_matchup_idx,
    const uint32_t* d_value_row,
    const uint32_t* d_level_indices,
    uint32_t num_level_nodes,
    const float* d_matchup_ev_concat,
    const float* d_matchup_valid_concat,
    const float* d_canonical_weights,
    uint32_t num_runouts,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    const uint16_t* d_opp_live,
    uint16_t num_opp_live,
    uint16_t nc,
    int perspective,
    float rake_rate,
    float rake_cap,
    const float* d_equity_concat,
    const int32_t* d_equity_slot,
    float* d_node_values);

void launch_rank_blocker_terminal_level(
    const uint8_t* d_node_types,
    const uint8_t* d_terminal_types,
    const float* d_pots,
    const uint32_t* d_parent_indices,
    const float* d_bet_into,
    const int32_t* d_matchup_idx,
    const uint32_t* d_value_row,
    const uint32_t* d_level_indices,
    uint32_t num_level_nodes,
    const uint16_t* d_combo_bucket,
    const uint16_t* d_bucket_count,
    const uint8_t* d_combo_card0,
    const uint8_t* d_combo_card1,
    const uint32_t* d_card_off,
    const uint16_t* d_card_list,
    uint32_t num_runouts,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    uint16_t max_bucket_count,
    int perspective,
    float rake_rate,
    float rake_cap,
    const float* d_equity_concat,
    const int32_t* d_equity_slot,
    float* d_node_values);

// 2026-09-10: batched equity showdowns (eval_kernel.cu). One launch settles
// every partial-board SHOWDOWN terminal of a traverser pass as a GEMM.
void launch_equity_showdown_gemm(
    const EquityTile* d_tiles,
    uint32_t num_tiles,
    const uint32_t* d_eq_terminal_order,
    const float* d_pots,
    const uint32_t* d_value_row,
    const float* d_matrix_concat,
    int index_by_runout,
    const float* d_canonical_weights,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    float rake_rate,
    float rake_cap,
    int coef_kind,
    int accumulate,
    float* d_node_values);

// 2026-09-11: batched full-board showdowns on SignedCount boards
// (eval_kernel.cu::signed_count_showdown_gemm_kernel).
void launch_signed_count_showdown_gemm(
    const EquityTile* d_tiles,
    uint32_t num_tiles,
    const uint32_t* d_terminal_order,
    const float* d_pots,
    const uint32_t* d_value_row,
    const int8_t* d_count_concat,
    const float* d_canonical_weights,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    float rake_rate,
    float rake_cap,
    float* d_node_values);

// 2026-09-11: fold kernel for iso (SignedCount) boards (eval_kernel.cu).
void launch_iso_fold_terminals(
    const uint8_t* d_terminal_types,
    const float* d_pots,
    const uint32_t* d_parent_indices,
    const float* d_bet_into,
    const int32_t* d_matchup_idx,
    const uint32_t* d_value_row,
    const uint32_t* d_fold_terminal_order,
    uint32_t num_fold_terminals,
    const uint32_t* d_orig_off,
    const uint8_t* d_orig_card0,
    const uint8_t* d_orig_card1,
    const float* d_orbit_denom,
    const unsigned long long* d_board_masks,
    uint32_t num_runouts,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    int perspective,
    float rake_rate,
    float rake_cap,
    float* d_node_values);

// 2026-09-10: dedicated fold kernel for rank-blocker boards (eval_kernel.cu).
void launch_fold_blocker_terminals(
    const uint8_t* d_terminal_types,
    const float* d_pots,
    const uint32_t* d_parent_indices,
    const float* d_bet_into,
    const int32_t* d_matchup_idx,
    const uint32_t* d_value_row,
    const uint32_t* d_fold_terminal_order,
    uint32_t num_fold_terminals,
    const uint16_t* d_combo_bucket,
    const uint8_t* d_combo_card0,
    const uint8_t* d_combo_card1,
    uint32_t num_runouts,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    int perspective,
    float rake_rate,
    float rake_cap,
    float* d_node_values);

void launch_equity_rb_compat_add(
    const uint32_t* d_eq_terminal_order,
    uint32_t num_eq_terminals,
    const float* d_pots,
    const int32_t* d_matchup_idx,
    const uint32_t* d_value_row,
    const uint16_t* d_combo_bucket,
    const uint8_t* d_combo_card0,
    const uint8_t* d_combo_card1,
    const uint32_t* d_card_off,
    const uint16_t* d_card_list,
    uint32_t num_runouts,
    const float* d_reach_opp_base,
    const uint32_t* d_reach_row_opp,
    uint16_t nc,
    float rake_rate,
    float rake_cap,
    float* d_node_values);

} // namespace gpu
} // namespace deepsolver

namespace deepsolver {

// ============================================================================
// Device data structures (internal to this TU)
// ============================================================================

namespace {

/// SoA tree on device. Mirrors FlatGameTree but with device pointers.
struct DeviceTree {
    uint8_t*  node_types          = nullptr;
    float*    pots                = nullptr;
    uint32_t* children_offset     = nullptr;
    uint8_t*  num_children        = nullptr;
    uint8_t*  terminal_types      = nullptr;
    uint8_t*  active_player       = nullptr;
    uint32_t* children            = nullptr;
    uint8_t*  child_action_types  = nullptr;
    // Phase 2 additions: needed by per-runout terminal eval and chance
    // enumeration. parent_indices + bet_into power the fold-value fix
    // ((pot - bet_into[parent]) / 2). runout_weight is the orbit size of a
    // chance child. matchup_idx selects which per-runout matchup table to
    // use at a terminal.
    uint32_t* parent_indices      = nullptr;
    float*    bet_into            = nullptr;
    uint8_t*  runout_weight       = nullptr;
    int32_t*  matchup_idx         = nullptr;
    uint32_t  num_nodes           = 0;
    uint32_t  num_edges           = 0;
};

/// Precomputed showdown matchup matrix + canonical weights, on device.
/// Phase 2 stores ALL per-runout tables in one big concat buffer so kernels
/// can index by `matchup_idx[node]` without per-table pointer chasing.
///   matchup_ev[i, c, cj] = matchup_ev_concat[i * nc * nc + c * nc + cj]
struct DeviceMatchup {
    float*   matchup_ev          = nullptr;  // [num_runouts * nc * nc]
    float*   matchup_valid       = nullptr;  // [num_runouts * nc * nc]
    float*   canonical_weights   = nullptr;  // [nc] (float)
    uint16_t num_canonical       = 0;
    uint32_t num_runouts         = 1;        // 1 for legacy single-board

    // Rank-blocker metadata: O(nc·~92) showdown/fold replacement for the dense
    // O(nc²) terminal kernel. Only built for singleton-isomorphism boards
    // (every canonical = 1 original, weight 1). When rb_valid is false the
    // pointers are null and the backend falls back to terminal_level_kernel.
    uint16_t* rb_combo_bucket    = nullptr;  // [num_runouts * nc] per-runout rank bucket (0xFFFF = invalid)
    uint16_t* rb_bucket_count    = nullptr;  // [num_runouts] distinct-rank count per runout
    uint8_t*  rb_combo_card0     = nullptr;  // [nc] runout-independent
    uint8_t*  rb_combo_card1     = nullptr;  // [nc] runout-independent
    uint32_t* rb_card_off        = nullptr;  // [NUM_CARDS+1] CSR offsets
    uint16_t* rb_card_list       = nullptr;  // [2*nc] canonical combos using each card
    uint16_t  rb_max_bucket_count = 0;       // max over runouts (shared-mem sizing)
    bool      rb_valid           = false;

    // 2026-09-09 audit P0: partial-board showdown equity tables, packed
    // [num_equity_tables × nc × nc], with equity_slot[mi] ∈ {slot, −1}.
    // Uploaded on EVERY plan — the rank blocker cannot represent a showdown
    // with cards still to come.
    float*    equity             = nullptr;
    int32_t*  equity_slot        = nullptr;  // [num_runouts]
    uint32_t  num_equity_tables  = 0;
    // Host copy of equity_slot so prepare() can split the equity showdowns
    // out of the per-terminal launch (see DeviceEquityBatch).
    std::vector<int32_t> host_equity_slot;

    // 2026-09-11: per-runout int8 signed pair-count tables, packed
    // [num_runouts x nc x nc], on SignedCount boards. Feeds the batched
    // full-board showdown GEMM (signed_count_showdown_gemm_kernel); null on
    // every other plan.
    int8_t*   signed_count       = nullptr;
    bool      signed_count_valid = false;

    // 2026-09-11: iso fold blocker (iso_fold_terminal_kernel): every
    // canonical's originals as a CSR of card pairs, its orbit size, and one
    // board mask per runout. Built on SignedCount boards.
    uint32_t*           iso_orig_off   = nullptr;  // [nc + 1]
    uint8_t*            iso_orig_card0 = nullptr;  // [total originals]
    uint8_t*            iso_orig_card1 = nullptr;  // [total originals]
    float*              iso_denom      = nullptr;  // [nc]
    unsigned long long* iso_board_mask = nullptr;  // [num_runouts]
    bool                iso_fold_valid = false;
};

/// Per-player root-level reach probabilities, on device.
struct DeviceReach {
    float* ip_reach   = nullptr;  // [nc]
    float* oop_reach  = nullptr;  // [nc]

    // B1b inc 1: the canonical combos each player actually holds — root reach
    // strictly positive — in ASCENDING order. A hand with zero reach at the
    // root has zero reach everywhere (reach is a product of strategy
    // probabilities), so this is a STATIC property of the ranges, not a
    // per-iteration one.
    //
    // The terminal kernels sum `reach_opp[cj] * ...` over every opponent combo.
    // A zero-reach term contributes exactly ±0.0 and `x + 0.0 == x` bit-for-bit,
    // so iterating this list instead of [0, nc) is bit-identical while cutting
    // the inner loop to the opponent's real range. Measured across the app's 26
    // shipped matchups on a monotone board: 15.7%-61.0% of nc per player
    // (median ~23%), so this is a 1.6x-6.4x cut on the kernel that dominates
    // GPU time on iso boards.
    //
    // ASCENDING matters: the retained terms are then added in the same relative
    // order as the dense loop, which is what makes it bit-exact rather than
    // merely equivalent.
    uint16_t* live_oop     = nullptr;  // [num_live_oop]
    uint16_t* live_ip      = nullptr;  // [num_live_ip]
    uint16_t  num_live_oop = 0;
    uint16_t  num_live_ip  = 0;
};

/// Node locks on device — sparse list of forced strategies at (node, combo) pairs.
struct DeviceNodeLocks {
    uint32_t* node_indices     = nullptr;  // [num_locks]
    uint16_t* combo_indices    = nullptr;  // [num_locks]
    float*    strategies_flat  = nullptr;  // [sum of per-lock strategy sizes]
    uint32_t* strategy_offsets = nullptr;  // [num_locks + 1]
    uint32_t  num_locks        = 0;
};

/// Per-iteration solver state, on device. Allocated once in prepare.
///
/// B1a compact layout: the strat-shaped buffers hold state ONLY for
/// player-node actions that exist — [total_slots * nc] where total_slots =
/// Σ num_children over player nodes and node_offset[n] is each player node's
/// first slot (prefix sum; 0 sentinel for chance/terminal, never
/// dereferenced). Down from [N * MAX_ACTIONS * nc], which paid 6 action
/// rows for every node including chance/terminal — the measured 76 GB on
/// multi-sizing monotone flops.
///
/// Increment 2: action_values is GONE — a parent's per-action value is its
/// child's node_values row, gathered in-kernel by aggregate/update_regrets.
struct DeviceSolverState {
    float* regrets           = nullptr;  // [total_slots * nc] compact
    float* strategy_sum      = nullptr;  // [total_slots * nc] compact
    float* current_strategy  = nullptr;  // [total_slots * nc] compact
    // 2026-11-04 (review item 6): reach for BOTH players in one buffer of
    // reach_rows = total_slots + 2 rows, not two [N * nc] buffers. A player's
    // reach only changes on its own action edges, so a node's row for that
    // player is the row of the last such edge above it (the edge's slot), or
    // the player's root row. reach_row_oop/_ip map every node to that row;
    // see build_reach_rows. Same floats as before, fewer copies of them.
    float*    reach          = nullptr;  // [reach_rows * nc]
    uint32_t* reach_row_oop  = nullptr;  // [N] node -> OOP reach row
    uint32_t* reach_row_ip   = nullptr;  // [N] node -> IP reach row
    size_t    reach_rows     = 0;
    uint32_t  reach_root_oop = 0;        // host copies of the root rows,
    uint32_t  reach_root_ip  = 0;        // seeded from DeviceReach each pass
    // B3 inc 1: [value_rows * nc], NOT [N * nc] — compacted terminal rows plus
    // a 2-level non-terminal window. Index through value_row[n], never by n.
    //
    // Traverser fusion: TWO such regions back to back, one per traverser, so
    // both backward passes can be in flight in a single grid. The passes write
    // different values to the same rows, so sharing one region is what forced
    // them to be serialized into 2× the launches. Region t starts at
    // `node_values + t * value_span`. The postsolve path is mutex-serialized
    // and only ever uses region 0.
    float* node_values       = nullptr;
    uint32_t* value_row      = nullptr;  // [N] node index → value buffer row
    size_t    value_rows     = 0;
    size_t    value_span     = 0;        // value_rows * nc — one region
    // 2026-10-07: regions allocated — 1 under alternating updates (the two
    // backward passes run one after the other and share region 0), 2 under
    // the simultaneous schedule's fused grid (memory_budget::gpu_value_regions).
    size_t    value_regions  = 0;

    uint32_t* node_offset    = nullptr;  // [N] device slot table
    size_t    total_slots    = 0;        // Σ na over player nodes
    size_t    state_stride   = 0;        // total_slots * nc

    // Host copy of the slot table for finalize()'s download repack.
    std::vector<uint32_t> host_node_offset;
};

/// Topologically sorted level schedule: node indices grouped by DEPTH FROM
/// ROOT. Level 0 = root; level max_depth = the deepest leaves. Forward
/// (reach) runs 0 → max_depth, backward (values) runs max_depth → 0.
/// Every child sits exactly one level below its parent — see
/// compute_depth_from_root for why that property is the whole point.
/// Terminals are spread across levels rather than all sitting at level 0.
///
/// Layout:
///   node_order[level_offsets[L] .. level_offsets[L+1]) = node indices at level L
struct DeviceLevels {
    uint32_t* node_order    = nullptr;  // [num_nodes]
    uint32_t* level_offsets = nullptr;  // [max_depth + 2] (prefix-sum, +1 sentinel)
    uint32_t  max_depth     = 0;
    uint32_t  num_levels    = 0;        // max_depth + 1

    // B3: every terminal node index, ascending. Under the old HEIGHT-keyed
    // schedule all terminals sat at level 0, so one launch over that level
    // covered them; depth keying scatters them across levels, and launching
    // the terminal kernel once per level cost 65% of throughput on small trees
    // (549-node tree, 9 levels, 2 traversers — pure launch overhead). A
    // terminal's value depends only on REACH, never on another node's value,
    // so the whole set is still evaluable in ONE launch once the forward pass
    // has finished. That also moves the last reach reader out of the backward
    // pass, which is what the reach buffers need before they can be windowed.
    uint32_t* terminal_order = nullptr;  // [num_terminals]
    uint32_t  num_terminals  = 0;

    // 2026-09-10: on rank-blocker boards the FOLD terminals leave
    // terminal_order for fold_blocker_terminal_kernel (eval_kernel.cu); on dense-
    // plan boards this list is empty and the dense kernel keeps them.
    uint32_t* fold_order = nullptr;      // [num_folds]
    uint32_t  num_folds  = 0;
};

/// 2026-09-10: batched partial-board (equity) showdowns. Every SHOWDOWN
/// terminal whose table still has cards to come is pulled OUT of
/// levels.terminal_order and settled by ONE GEMM launch per traverser pass
/// (eval_kernel.cu::equity_showdown_gemm_kernel) instead of streaming the
/// nc² equity table once per terminal. `terminal_order` lists them grouped
/// by equity table; `tiles` cuts each group into ≤64-terminal spans.
struct DeviceEquityBatch {
    uint32_t*        terminal_order = nullptr;  // [num_terminals]
    uint32_t         num_terminals  = 0;
    gpu::EquityTile* tiles          = nullptr;  // [num_tiles]
    uint32_t         num_tiles      = 0;
};

// ---- Generic upload helpers ----

// 2026-11-08: device allocations still held, and a fault hook to test that a
// failed prepare gives every one of them back. DEEPSOLVER_GPU_FAIL_ALLOC=N
// fails the N-th device allocation of the process; "N,copy" lets it succeed
// and fails the fill (memset / memcpy) right after it instead.
static std::atomic<long long> g_device_allocs_held{0};
static std::atomic<long long> g_device_alloc_seq{0};
static std::atomic<bool>      g_fail_next_fill{false};

struct AllocFault { long long at = 0; bool fill = false; };
static AllocFault alloc_fault() {
    static const AllocFault f = [] {
        AllocFault r;
        if (const char* e = std::getenv("DEEPSOLVER_GPU_FAIL_ALLOC")) {
            r.at   = std::atoll(e);
            r.fill = std::strstr(e, ",copy") != nullptr;
        }
        return r;
    }();
    return f;
}

static cudaError_t device_malloc(void** p, size_t bytes) {
    const AllocFault f = alloc_fault();
    if (f.at > 0 && ++g_device_alloc_seq == f.at) {
        if (!f.fill) return cudaErrorMemoryAllocation;
        g_fail_next_fill = true;
    }
    const cudaError_t err = cudaMalloc(p, bytes);
    if (err == cudaSuccess) ++g_device_allocs_held;
    return err;
}

/// The fill after a device_malloc (memset / memcpy), failing on the hook.
static cudaError_t device_fill(cudaError_t err) {
    if (g_fail_next_fill.exchange(false)) return cudaErrorInvalidValue;
    return err;
}

/// Unchecked like every teardown free (it runs from ~Impl()).
static void release_device(void* p) {
    if (p == nullptr) return;
    cudaFree(p);
    --g_device_allocs_held;
}

/// A helper that builds a multi-buffer device struct is all-or-nothing: on
/// a throw before `dismiss()`, what it already allocated is freed (the
/// caller's own rollback only sees the struct once it is returned).
template <typename T>
struct PartialAllocGuard {
    T& obj;
    void (*release)(T&);
    bool armed = true;
    void dismiss() { armed = false; }
    ~PartialAllocGuard() { if (armed) release(obj); }
};

template <typename T>
static T* upload_vector(const std::vector<T>& host) {
    if (host.empty()) return nullptr;
    T* d = nullptr;
    CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&d), host.size() * sizeof(T)));
    const cudaError_t err = device_fill(cudaMemcpy(
        d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    if (err != cudaSuccess) {
        release_device(d);
        throw ::deepsolver::gpu::CudaError(__FILE__, __LINE__, err);
    }
    return d;
}

template <typename T>
static T* alloc_device_zero(size_t count) {
    if (count == 0) return nullptr;
    T* d = nullptr;
    CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&d), count * sizeof(T)));
    const cudaError_t err = device_fill(cudaMemset(d, 0, count * sizeof(T)));
    if (err != cudaSuccess) {
        release_device(d);
        throw ::deepsolver::gpu::CudaError(__FILE__, __LINE__, err);
    }
    return d;
}

template <typename T>
static void free_device(T*& ptr) {
    if (ptr) {
        release_device(ptr);
        ptr = nullptr;
    }
}

// Defined further down; the PartialAllocGuards below need them first.
static void free_tree(DeviceTree& dt);
static void free_matchup(DeviceMatchup& dm);
static void free_reach(DeviceReach& dr);
static void free_locks(DeviceNodeLocks& dl);
static void free_solver_state(DeviceSolverState& ds);

// ---- Tree upload ----

// ---- Exact-isomorphism runout maps (2026-10-06) ----

struct DeviceRunoutMapsOwned {
    uint16_t* node_set  = nullptr;
    uint32_t* set_first = nullptr;
    uint8_t*  set_count = nullptr;
    uint16_t* maps      = nullptr;
    gpu::DeviceRunoutMaps view() const { return {node_set, set_first, set_count, maps}; }
};

static void free_runout_maps(DeviceRunoutMapsOwned& m) {
    free_device(m.node_set);
    free_device(m.set_first);
    free_device(m.set_count);
    free_device(m.maps);
}

/// Nothing is uploaded when no chance child needs remapping (Fast
/// isomorphism, or no merged runouts): the kernels then see null pointers
/// and keep the plain weight × value sum.
static DeviceRunoutMapsOwned upload_runout_maps(const RunoutClassMaps* m) {
    DeviceRunoutMapsOwned d;
    if (m == nullptr || m->set_first.empty()) return d;
    PartialAllocGuard<DeviceRunoutMapsOwned> guard{d, free_runout_maps};
    d.node_set  = upload_vector(m->node_set);
    d.set_first = upload_vector(m->set_first);
    d.set_count = upload_vector(m->set_count);
    d.maps      = upload_vector(m->maps);
    guard.dismiss();
    return d;
}

static DeviceTree upload_tree(const FlatGameTree& tree) {
    DeviceTree dt;
    PartialAllocGuard<DeviceTree> guard{dt, free_tree};
    dt.num_nodes = tree.total_nodes;
    dt.num_edges = tree.total_edges;

    dt.node_types         = upload_vector(tree.node_types);
    dt.pots               = upload_vector(tree.pots);
    dt.children_offset    = upload_vector(tree.children_offset);
    dt.num_children       = upload_vector(tree.num_children);
    dt.terminal_types     = upload_vector(tree.terminal_types);
    dt.active_player      = upload_vector(tree.active_player);
    dt.children           = upload_vector(tree.children);
    dt.child_action_types = upload_vector(tree.child_action_types);

    // Phase 2 additions. Assert sizes — kernels index by node id, so a
    // short array would silently OOB into adjacent device memory.
    if (tree.parent_indices.size() != tree.total_nodes ||
        tree.bet_into.size()       != tree.total_nodes ||
        tree.runout_weight.size()  != tree.total_nodes ||
        tree.matchup_idx.size()    != tree.total_nodes) {
        throw std::runtime_error(
            "GpuBackend::upload_tree: per-node array size mismatch — "
            "FlatGameTree.flatten() must populate parent_indices/bet_into/"
            "runout_weight/matchup_idx for every node.");
    }
    dt.parent_indices     = upload_vector(tree.parent_indices);
    dt.bet_into           = upload_vector(tree.bet_into);
    dt.runout_weight      = upload_vector(tree.runout_weight);
    dt.matchup_idx        = upload_vector(tree.matchup_idx);
    guard.dismiss();
    return dt;
}

static void free_tree(DeviceTree& dt) {
    free_device(dt.node_types);
    free_device(dt.pots);
    free_device(dt.children_offset);
    free_device(dt.num_children);
    free_device(dt.terminal_types);
    free_device(dt.active_player);
    free_device(dt.children);
    free_device(dt.child_action_types);
    free_device(dt.parent_indices);
    free_device(dt.bet_into);
    free_device(dt.runout_weight);
    free_device(dt.matchup_idx);
    dt.num_nodes = dt.num_edges = 0;
}

// ---- Matchup upload ----

/// Upload one or many per-runout matchup tables into a single concat buffer.
/// `ev_per_runout[r]` is a vector of nc*nc floats (FlatGameTree convention).
static DeviceMatchup upload_matchup(
    const std::vector<std::vector<float>>& ev_per_runout,
    const std::vector<std::vector<float>>& valid_per_runout,
    const std::vector<uint16_t>& weights,
    bool materialize_dense,
    const std::vector<std::vector<float>>* equity_per_runout = nullptr,
    const std::vector<std::vector<int8_t>>* count_per_runout = nullptr)
{
    DeviceMatchup dm;
    PartialAllocGuard<DeviceMatchup> guard{dm, free_matchup};
    dm.num_canonical = static_cast<uint16_t>(weights.size());
    dm.num_runouts   = static_cast<uint32_t>(std::max<size_t>(1, ev_per_runout.size()));

    size_t per_table = static_cast<size_t>(dm.num_canonical) * dm.num_canonical;
    size_t total     = per_table * dm.num_runouts;

    // 2026-09-11: the int8 signed pair-count tables (SignedCount plan). All
    // runouts or nothing: the GEMM indexes by mi, so a missing table would
    // read another runout's counts.
    if (count_per_runout != nullptr && per_table > 0 &&
        count_per_runout->size() >= dm.num_runouts) {
        bool complete = true;
        for (uint32_t r = 0; r < dm.num_runouts && complete; ++r) {
            complete = (*count_per_runout)[r].size() >= per_table;
        }
        if (complete) {
            CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&dm.signed_count), total * sizeof(int8_t)));
            for (uint32_t r = 0; r < dm.num_runouts; ++r) {
                CUDA_CHECK(device_fill(cudaMemcpy(
                    dm.signed_count + static_cast<size_t>(r) * per_table,
                    (*count_per_runout)[r].data(), per_table * sizeof(int8_t),
                    cudaMemcpyHostToDevice)));
            }
            dm.signed_count_valid = true;
        }
    }

    // 2026-09-09 audit P0: equity tables for partial-board showdowns. Packed
    // by slot so only the tables that exist cost VRAM; independent of the
    // dense-upload decision.
    if (equity_per_runout != nullptr && per_table > 0) {
        std::vector<int32_t> slot(dm.num_runouts, -1);
        std::vector<uint32_t> tables;
        for (uint32_t r = 0; r < dm.num_runouts; ++r) {
            if (r < equity_per_runout->size() &&
                (*equity_per_runout)[r].size() == per_table) {
                slot[r] = static_cast<int32_t>(tables.size());
                tables.push_back(r);
            }
        }
        if (!tables.empty()) {
            dm.num_equity_tables = static_cast<uint32_t>(tables.size());
            const size_t bytes = per_table * sizeof(float) * tables.size();
            CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&dm.equity), bytes));
            for (size_t t = 0; t < tables.size(); ++t) {
                CUDA_CHECK(device_fill(cudaMemcpy(
                    dm.equity + t * per_table,
                    (*equity_per_runout)[tables[t]].data(),
                    per_table * sizeof(float),
                    cudaMemcpyHostToDevice)));
            }
            dm.equity_slot = upload_vector(slot);
        }
        dm.host_equity_slot = std::move(slot);
    }

    // On rank-blocker boards the dense EV/valid tables are never read (CFR and
    // postsolve both branch to the rank-blocker kernel when rb_valid), so the
    // caller passes materialize_dense=false to skip both the nc^2 VRAM and the
    // H2D upload -- the single biggest per-subgame prepare cost. The rb pointers
    // stay null and free_matchup tolerates that.
    if (total > 0 && materialize_dense) {
        // ----------------------------------------------------------------
        // Sprint 4 (resource policy guide): chunked device upload.
        //
        // OLD: build `flat_ev` / `flat_valid` on host (total*4 B each),
        // memcpy device-once. Peak host memory at this point was the
        // ORIGINAL per-runout vectors PLUS the flattened copies, i.e.
        // double the matchup table size. On a rainbow flop with nc=1300,
        // 2000 leaves, that's 1.3 GB × 2 buffers × 2 copies = ~10 GB peak.
        //
        // NEW: allocate the device buffers up-front, cudaMemset them to
        // zero (handles missing/short tables), then loop runout-by-runout
        // copying directly from `ev_per_runout[r].data()` into the device
        // offset. Peak host = original tables only. Peak device unchanged.
        // ----------------------------------------------------------------
        size_t bytes_per_buffer = total * sizeof(float);
        size_t total_required   = bytes_per_buffer * 2;  // ev + valid

        // OOM pre-flight unchanged — still want a structured error before
        // we commit to a multi-GB allocation Rust can't recover from.
        size_t free_dev = 0, total_dev = 0;
        if (cudaMemGetInfo(&free_dev, &total_dev) == cudaSuccess) {
            // Need device room for both buffers plus headroom for tree,
            // state, scratch (~few hundred MB). Cap at 60% of free memory.
            if (total_required > static_cast<size_t>(free_dev * 0.6)) {
                std::ostringstream oss;
                oss << "GpuBackend: matchup tables would require "
                    << (total_required >> 20) << " MB but only "
                    << (free_dev >> 20) << " MB free on device — out of memory. "
                    << "Re-run with --backend cpu.";
                throw std::runtime_error(oss.str());
            }
        }

        // Allocate device buffers once. cudaMemset clears the missing-table
        // slices so partial inputs land on zero EV / zero valid (CFR treats
        // those as "no equity contribution", same as the old explicit fill).
        CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&dm.matchup_ev),    bytes_per_buffer));
        CUDA_CHECK(device_malloc(reinterpret_cast<void**>(&dm.matchup_valid), bytes_per_buffer));
        CUDA_CHECK(device_fill(cudaMemset(dm.matchup_ev,    0, bytes_per_buffer)));
        CUDA_CHECK(device_fill(cudaMemset(dm.matchup_valid, 0, bytes_per_buffer)));

        // Per-runout direct copy. No host flattened buffer.
        const size_t per_table_bytes = per_table * sizeof(float);
        for (uint32_t r = 0; r < dm.num_runouts; ++r) {
            if (r < ev_per_runout.size() && ev_per_runout[r].size() == per_table) {
                CUDA_CHECK(cudaMemcpy(
                    dm.matchup_ev + static_cast<size_t>(r) * per_table,
                    ev_per_runout[r].data(),
                    per_table_bytes,
                    cudaMemcpyHostToDevice));
            }
            // else: leave zeros from the cudaMemset above. Same effect as
            // the old "skip the std::copy" branch in the flatten loop.
            if (r < valid_per_runout.size() && valid_per_runout[r].size() == per_table) {
                CUDA_CHECK(cudaMemcpy(
                    dm.matchup_valid + static_cast<size_t>(r) * per_table,
                    valid_per_runout[r].data(),
                    per_table_bytes,
                    cudaMemcpyHostToDevice));
            }
        }
    }

    std::vector<float> weights_f(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        weights_f[i] = static_cast<float>(weights[i]);
    }
    dm.canonical_weights = upload_vector(weights_f);
    guard.dismiss();
    return dm;
}

/// Build + upload rank-blocker metadata into an already-populated DeviceMatchup.
/// No-op (leaves rb_valid=false → dense-kernel fallback) unless the board has
/// singleton isomorphism and at least one runout produced a valid rank table.
static void upload_rank_blocker(
    DeviceMatchup& dm,
    const IsomorphismMapping& iso,
    const std::vector<std::vector<uint16_t>>& ranks_per_runout)
{
    const uint16_t nc = iso.num_canonical;
    if (nc == 0) return;
    if (!showdown_rank_blocker::supports_singleton_iso(iso)) return;
    // The kernel indexes combo_bucket by matchup_idx ∈ [0, num_runouts); the
    // per-runout rank tables must cover exactly that range or we fall back.
    if (ranks_per_runout.size() != dm.num_runouts) return;

    const uint32_t R = dm.num_runouts;
    constexpr uint16_t kNoBucket = showdown_rank_blocker::Scratch::kNoBucket;

    std::vector<uint16_t> combo_bucket(static_cast<size_t>(R) * nc, kNoBucket);
    std::vector<uint16_t> bucket_count(R, 0);
    uint16_t max_bucket = 0;
    bool any_valid = false;
    for (uint32_t r = 0; r < R; ++r) {
        auto meta = showdown_rank_blocker::build_metadata(iso, ranks_per_runout[r]);
        if (!meta.valid) continue;
        any_valid = true;
        bucket_count[r] = static_cast<uint16_t>(meta.bucket_count);
        if (bucket_count[r] > max_bucket) max_bucket = bucket_count[r];
        std::copy(meta.combo_bucket.begin(), meta.combo_bucket.end(),
                  combo_bucket.begin() + static_cast<size_t>(r) * nc);
    }
    if (!any_valid || max_bucket == 0) return;

    // Runout-independent: each canonical's two cards + per-card combo CSR.
    // (The canonical set and its card assignment are fixed by the config board's
    // isomorphism; only ranks/buckets vary per runout.)
    const auto& combo_table = get_combo_table();
    std::vector<uint8_t> card0(nc), card1(nc);
    std::vector<std::vector<uint16_t>> per_card(NUM_CARDS);
    for (uint16_t c = 0; c < nc; ++c) {
        const uint16_t oi = iso.canonical_to_originals[c][0];
        const Card a = combo_table[oi].cards[0];
        const Card b = combo_table[oi].cards[1];
        card0[c] = a;
        card1[c] = b;
        per_card[a].push_back(c);
        per_card[b].push_back(c);
    }
    std::vector<uint32_t> card_off(NUM_CARDS + 1, 0);
    std::vector<uint16_t> card_list;
    card_list.reserve(static_cast<size_t>(2) * nc);
    for (int card = 0; card < NUM_CARDS; ++card) {
        card_off[card] = static_cast<uint32_t>(card_list.size());
        for (uint16_t c : per_card[card]) card_list.push_back(c);
    }
    card_off[NUM_CARDS] = static_cast<uint32_t>(card_list.size());

    dm.rb_combo_bucket = upload_vector(combo_bucket);
    dm.rb_bucket_count = upload_vector(bucket_count);
    dm.rb_combo_card0  = upload_vector(card0);
    dm.rb_combo_card1  = upload_vector(card1);
    dm.rb_card_off     = upload_vector(card_off);
    dm.rb_card_list    = upload_vector(card_list);
    dm.rb_max_bucket_count = max_bucket;
    dm.rb_valid = true;
}

/// 2026-09-11: per-original card data for iso_fold_terminal_kernel. Mirrors
/// fold_blocker::build_metadata minus the per-runout board filtering, which
/// the kernel does itself against `board_masks[mi]`.
static void upload_iso_fold(
    DeviceMatchup& dm,
    const IsomorphismMapping& iso,
    const std::vector<CardMask>& board_masks)
{
    const uint16_t nc = iso.num_canonical;
    if (nc == 0 || board_masks.size() != dm.num_runouts) return;
    const auto& combo_table = get_combo_table();
    std::vector<uint32_t> off(static_cast<size_t>(nc) + 1u, 0u);
    std::vector<uint8_t> card0, card1;
    std::vector<float> denom(nc, 1.0f);
    for (uint16_t c = 0; c < nc; ++c) {
        off[c] = static_cast<uint32_t>(card0.size());
        const auto& originals = iso.canonical_to_originals[c];
        denom[c] = static_cast<float>(std::max<size_t>(size_t{1}, originals.size()));
        for (uint16_t oi : originals) {
            card0.push_back(static_cast<uint8_t>(combo_table[oi].cards[0]));
            card1.push_back(static_cast<uint8_t>(combo_table[oi].cards[1]));
        }
    }
    off[nc] = static_cast<uint32_t>(card0.size());
    if (card0.empty()) return;
    std::vector<unsigned long long> masks(board_masks.size());
    for (size_t r = 0; r < board_masks.size(); ++r) {
        masks[r] = static_cast<unsigned long long>(board_masks[r]);
    }
    dm.iso_orig_off   = upload_vector(off);
    dm.iso_orig_card0 = upload_vector(card0);
    dm.iso_orig_card1 = upload_vector(card1);
    dm.iso_denom      = upload_vector(denom);
    dm.iso_board_mask = upload_vector(masks);
    dm.iso_fold_valid = true;
}

/// Predict, before the dense upload, whether upload_rank_blocker() will end up
/// setting rb_valid=true. Must mirror its early-returns EXACTLY (same iso check,
/// same size match, same "at least one valid runout") -- if this says yes but
/// upload_rank_blocker bails, we'd skip the dense tables and then the dense
/// fallback kernel would deref null device pointers. build_metadata is re-run
/// here, but only once per prepare(), so the cost is negligible next to the
/// nc^2 upload it lets us skip.
static bool rank_blocker_activatable(
    const IsomorphismMapping& iso,
    const std::vector<std::vector<uint16_t>>& ranks_per_runout,
    uint32_t num_runouts)
{
    if (iso.num_canonical == 0) return false;
    if (!showdown_rank_blocker::supports_singleton_iso(iso)) return false;
    if (ranks_per_runout.size() != num_runouts) return false;
    for (const auto& ranks : ranks_per_runout) {
        auto meta = showdown_rank_blocker::build_metadata(iso, ranks);
        if (meta.valid && meta.bucket_count > 0) return true;
    }
    return false;
}

static void free_matchup(DeviceMatchup& dm) {
    free_device(dm.matchup_ev);
    free_device(dm.matchup_valid);
    free_device(dm.canonical_weights);
    free_device(dm.rb_combo_bucket);
    free_device(dm.rb_bucket_count);
    free_device(dm.rb_combo_card0);
    free_device(dm.rb_combo_card1);
    free_device(dm.rb_card_off);
    free_device(dm.rb_card_list);
    free_device(dm.equity);
    free_device(dm.equity_slot);
    free_device(dm.signed_count);
    dm.signed_count_valid = false;
    free_device(dm.iso_orig_off);
    free_device(dm.iso_orig_card0);
    free_device(dm.iso_orig_card1);
    free_device(dm.iso_denom);
    free_device(dm.iso_board_mask);
    dm.iso_fold_valid = false;
    dm.num_equity_tables = 0;
    dm.host_equity_slot.clear();
    dm.rb_max_bucket_count = 0;
    dm.rb_valid = false;
    dm.num_canonical = 0;
    dm.num_runouts   = 1;
}

// ---- Reach upload ----

static DeviceReach upload_reach(const std::vector<float>& ip_reach,
                                 const std::vector<float>& oop_reach)
{
    DeviceReach dr;
    PartialAllocGuard<DeviceReach> guard{dr, free_reach};
    dr.ip_reach  = upload_vector(ip_reach);
    dr.oop_reach = upload_vector(oop_reach);

    auto live_list = [](const std::vector<float>& reach) {
        std::vector<uint16_t> live;
        live.reserve(reach.size());
        for (std::size_t c = 0; c < reach.size(); ++c) {
            if (reach[c] > 0.0f) live.push_back(static_cast<uint16_t>(c));
        }
        return live;
    };
    const std::vector<uint16_t> lo = live_list(oop_reach);
    const std::vector<uint16_t> li = live_list(ip_reach);
    dr.live_oop     = upload_vector(lo);
    dr.live_ip      = upload_vector(li);
    dr.num_live_oop = static_cast<uint16_t>(lo.size());
    dr.num_live_ip  = static_cast<uint16_t>(li.size());
    guard.dismiss();
    return dr;
}

static void free_reach(DeviceReach& dr) {
    free_device(dr.ip_reach);
    free_device(dr.oop_reach);
    free_device(dr.live_oop);
    free_device(dr.live_ip);
    dr.num_live_oop = 0;
    dr.num_live_ip  = 0;
}

// ---- Node lock upload ----

static DeviceNodeLocks upload_locks(
    const std::map<std::pair<uint32_t, uint16_t>, std::vector<float>>& resolved_locks)
{
    DeviceNodeLocks dl;
    dl.num_locks = static_cast<uint32_t>(resolved_locks.size());
    if (dl.num_locks == 0) return dl;

    std::vector<uint32_t> node_idx;   node_idx.reserve(dl.num_locks);
    std::vector<uint16_t> combo_idx;  combo_idx.reserve(dl.num_locks);
    std::vector<float>    flat;
    std::vector<uint32_t> offsets(dl.num_locks + 1, 0);

    uint32_t i = 0;
    for (const auto& [key, strat] : resolved_locks) {
        node_idx.push_back(key.first);
        combo_idx.push_back(key.second);
        offsets[i + 1] = offsets[i] + static_cast<uint32_t>(strat.size());
        flat.insert(flat.end(), strat.begin(), strat.end());
        ++i;
    }

    PartialAllocGuard<DeviceNodeLocks> guard{dl, free_locks};
    dl.node_indices     = upload_vector(node_idx);
    dl.combo_indices    = upload_vector(combo_idx);
    dl.strategies_flat  = upload_vector(flat);
    dl.strategy_offsets = upload_vector(offsets);
    guard.dismiss();
    return dl;
}

static void free_locks(DeviceNodeLocks& dl) {
    free_device(dl.node_indices);
    free_device(dl.combo_indices);
    free_device(dl.strategies_flat);
    free_device(dl.strategy_offsets);
    dl.num_locks = 0;
}

// Kernel: override current_strategy at locked (node, combo) cells.
// Launches num_locks threads — one per lock entry. Lock targets are player
// decision nodes by construction (Solver::resolve_node_locks navigates the
// betting tree), so node_offset[node] is always a real slot here.
__global__ void apply_locks_kernel(
    float* __restrict__ current_strategy,         // [total_slots * nc] compact
    const uint32_t* __restrict__ node_indices,
    const uint16_t* __restrict__ combo_indices,
    const float*    __restrict__ strategies_flat,
    const uint32_t* __restrict__ strategy_offsets,
    const uint32_t* __restrict__ node_offset,     // [N] per-node slot index
    uint32_t num_locks,
    uint16_t nc,
    const uint8_t*  __restrict__ num_children)   // [N]
{
    uint32_t lock_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (lock_id >= num_locks) return;

    uint32_t node   = node_indices[lock_id];
    uint16_t combo  = combo_indices[lock_id];
    uint32_t off    = strategy_offsets[lock_id];
    uint32_t count  = strategy_offsets[lock_id + 1] - off;

    size_t base = static_cast<size_t>(node_offset[node]) * nc + combo;
    size_t stride = nc;
    // Clamped by the node's own action count (2026-10-06 audit): in the
    // compact layout a longer vector would write into the next node's slots.
    for (uint32_t a = 0; a < count && a < num_children[node]; ++a) {
        current_strategy[base + a * stride] = strategies_flat[off + a];
    }
}

// ---- Topological level sort ----

/// Compute each node's DEPTH FROM ROOT (root = 0, every child = parent + 1).
///
/// B3: this schedule used to key on HEIGHT (`1 + max child height`). Under
/// height keying a node's children can sit ANY number of levels below it, so a
/// node's reach — written by its PARENT, read when the node itself is
/// processed — has an unbounded live window, and all three full-tree buffers
/// (reach_scratch_oop/_ip, node_values) must be N×nc. Depth keying puts every
/// child exactly one level below its parent, which is what lets those buffers
/// become 2-level rolling windows.
///
/// Both passes stay correctly ordered under the new key: forward runs 0 →
/// max_depth (a level's reach is written before that level propagates), and
/// backward runs max_depth → 0 (a node's children are evaluated before it
/// aggregates them). The one behavioral difference is that terminals no longer
/// all live at one level — under height keying every terminal was at level 0,
/// under depth keying they scatter, so the terminal kernel runs per level. Same
/// total work, more launches (9-13 levels on real trees).
///
/// Requires the BFS-flattened tree (child index > parent index) — the same
/// assumption the height version made, and guaranteed by GameTreeBuilder.
static std::vector<uint32_t> compute_depth_from_root(const FlatGameTree& tree) {
    const uint32_t N = tree.total_nodes;
    std::vector<uint32_t> depth(N, 0);
    if (N == 0) return depth;

    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t na = tree.num_children[n];
        for (uint8_t a = 0; a < na; ++a) {
            const uint32_t child = tree.children[tree.children_offset[n] + a];
            if (child < N) depth[child] = depth[n] + 1;
        }
    }
    return depth;
}

static void free_levels(DeviceLevels& dl) {
    free_device(dl.node_order);
    free_device(dl.level_offsets);
    free_device(dl.terminal_order);
    free_device(dl.fold_order);
    dl.num_folds = 0;
    dl.max_depth = 0;
    dl.num_levels = 0;
    dl.num_terminals = 0;
}

static void free_equity_batch(DeviceEquityBatch& eb) {
    free_device(eb.terminal_order);
    // Not free_device(): ADL on gpu::EquityTile* also finds util.cuh's
    // template and the call becomes ambiguous. Unchecked like every other
    // teardown free (2026-10-06 audit): this runs from ~Impl(), and a sticky
    // CUDA error rethrown from a destructor called std::terminate — the
    // process died without its JSON error and the app never retried on CPU.
    if (eb.tiles != nullptr) {
        release_device(eb.tiles);
        eb.tiles = nullptr;
    }
    eb.num_terminals = 0;
    eb.num_tiles = 0;
}

/// Settle every equity showdown of one traverser pass into `nv` (that
/// traverser's value region). Raked solves add B·compat: card lists on
/// rank-blocker boards, a second GEMM against the per-runout `valid` table
/// on dense boards. Exactly one of those is resident by construction (the
/// plan check in prepare()); neither is a bug worth guessing around.
static void run_equity_batch(const DeviceTree& tree,
                             const DeviceMatchup& mu,
                             const DeviceEquityBatch& eb,
                             const uint32_t* d_value_row,
                             const float* reach_opp_base,
                             const uint32_t* reach_row_opp,
                             uint16_t nc,
                             const SolverConfig& cfg,
                             float* nv)
{
    using namespace deepsolver::gpu;
    if (eb.num_tiles == 0) return;
    launch_equity_showdown_gemm(
        eb.tiles, eb.num_tiles, eb.terminal_order, tree.pots, d_value_row,
        mu.equity, /*index_by_runout=*/0, mu.canonical_weights,
        reach_opp_base, reach_row_opp, nc, cfg.rake_rate, cfg.rake_cap,
        /*coef_kind=*/0, /*accumulate=*/0, nv);
    if (cfg.rake_rate > 0.0f && cfg.rake_cap > 0.0f) {
        if (mu.rb_valid) {
            launch_equity_rb_compat_add(
                eb.terminal_order, eb.num_terminals, tree.pots,
                tree.matchup_idx, d_value_row,
                mu.rb_combo_bucket, mu.rb_combo_card0, mu.rb_combo_card1,
                mu.rb_card_off, mu.rb_card_list, mu.num_runouts,
                reach_opp_base, reach_row_opp, nc, cfg.rake_rate, cfg.rake_cap, nv);
        } else if (mu.matchup_valid != nullptr) {
            launch_equity_showdown_gemm(
                eb.tiles, eb.num_tiles, eb.terminal_order, tree.pots,
                d_value_row, mu.matchup_valid, /*index_by_runout=*/1,
                mu.canonical_weights, reach_opp_base, reach_row_opp, nc,
                cfg.rake_rate, cfg.rake_cap,
                /*coef_kind=*/1, /*accumulate=*/1, nv);
        } else {
            throw std::runtime_error(
                "GpuBackend: raked equity showdowns need the rank-blocker "
                "card lists or the dense valid tables on device; neither "
                "is resident.");
        }
    }
}

/// The terminal launches of ONE traverser pass: rank-blocker showdowns plus
/// the fold kernel on rank-blocker boards, the dense kernel otherwise, then
/// the batched equity GEMM. CFR, postsolve and the RB self-check all call this
/// ONE body. The self-check exists to catch a production launch that drifted,
/// which it can only do if it runs the production launches: on 2026-09-10 a
/// fold launch nested inside `if (num_terminals > 0)` never ran on collapsed
/// trees (their plain list is empty — every showdown is an equity terminal)
/// while the self-check's private copy of the launches ran, and passed.
static void run_terminal_pass(const DeviceTree& tree,
                              const DeviceMatchup& mu,
                              const DeviceLevels& lv,
                              const DeviceEquityBatch& eb,
                              const DeviceEquityBatch& scb,
                              const DeviceReach& reach,
                              const uint32_t* d_value_row,
                              const float* reach_opp_base,
                              const uint32_t* reach_row_opp,
                              uint16_t nc,
                              int traverser,
                              const SolverConfig& cfg,
                              float* nv)
{
    using namespace deepsolver::gpu;
    // [diag] DEEPSOLVER_GPU_PASS_TIMING: split of the terminal pass.
    static const bool kTiming = (std::getenv("DEEPSOLVER_GPU_PASS_TIMING") != nullptr);
    static cudaEvent_t tev[4] = {};
    static double tsum[4] = {};
    static int tcalls = 0;
    auto tmark = [&](int k) {
        if (!kTiming) return;
        if (!tev[k]) cudaEventCreate(&tev[k]);
        cudaEventRecord(tev[k]);
    };
    tmark(0);
    if (lv.num_terminals > 0) {
        if (mu.rb_valid) {
            launch_rank_blocker_terminal_level(
                tree.node_types, tree.terminal_types, tree.pots,
                tree.parent_indices, tree.bet_into, tree.matchup_idx,
                d_value_row, lv.terminal_order, lv.num_terminals,
                mu.rb_combo_bucket, mu.rb_bucket_count,
                mu.rb_combo_card0, mu.rb_combo_card1,
                mu.rb_card_off, mu.rb_card_list,
                mu.num_runouts, reach_opp_base, reach_row_opp, nc,
                mu.rb_max_bucket_count, traverser,
                cfg.rake_rate, cfg.rake_cap,
                mu.equity, mu.equity_slot, nv);
        } else {
            // B1b inc 1: whichever reach the terminals read, walk THAT
            // player's live list. Getting these two out of step would
            // silently drop or double-count opponent hands.
            const uint16_t* opp_live = (traverser == 0) ? reach.live_ip
                                                       : reach.live_oop;
            const uint16_t  num_opp_live = (traverser == 0) ? reach.num_live_ip
                                                           : reach.num_live_oop;
            launch_terminal_level(
                tree.node_types, tree.terminal_types, tree.pots,
                tree.parent_indices, tree.bet_into, tree.matchup_idx,
                d_value_row, lv.terminal_order, lv.num_terminals,
                mu.matchup_ev, mu.matchup_valid, mu.canonical_weights,
                mu.num_runouts, reach_opp_base, reach_row_opp, opp_live, num_opp_live,
                nc, traverser, cfg.rake_rate, cfg.rake_cap,
                mu.equity, mu.equity_slot, nv);
        }
    }
    tmark(1);
    if (mu.rb_valid && lv.num_folds > 0) {
        launch_fold_blocker_terminals(
            tree.terminal_types, tree.pots, tree.parent_indices,
            tree.bet_into, tree.matchup_idx, d_value_row,
            lv.fold_order, lv.num_folds,
            mu.rb_combo_bucket, mu.rb_combo_card0, mu.rb_combo_card1,
            mu.num_runouts, reach_opp_base, reach_row_opp, nc, traverser,
            cfg.rake_rate, cfg.rake_cap, nv);
    } else if (mu.iso_fold_valid && lv.num_folds > 0) {
        // 2026-09-11: iso (SignedCount) boards
        launch_iso_fold_terminals(
            tree.terminal_types, tree.pots, tree.parent_indices,
            tree.bet_into, tree.matchup_idx, d_value_row,
            lv.fold_order, lv.num_folds,
            mu.iso_orig_off, mu.iso_orig_card0, mu.iso_orig_card1,
            mu.iso_denom, mu.iso_board_mask, mu.num_runouts,
            reach_opp_base, reach_row_opp, nc, traverser, cfg.rake_rate, cfg.rake_cap, nv);
    }
    tmark(2);
    run_equity_batch(tree, mu, eb, d_value_row, reach_opp_base, reach_row_opp, nc, cfg, nv);
    // 2026-09-11: full-board showdowns on SignedCount boards, one GEMM.
    if (scb.num_tiles > 0 && mu.signed_count_valid) {
        launch_signed_count_showdown_gemm(
            scb.tiles, scb.num_tiles, scb.terminal_order, tree.pots,
            d_value_row, mu.signed_count, mu.canonical_weights,
            reach_opp_base, reach_row_opp, nc, cfg.rake_rate, cfg.rake_cap, nv);
    }
    tmark(3);
    if (kTiming) {
        cudaEventSynchronize(tev[3]);
        for (int k = 1; k < 4; ++k) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, tev[k - 1], tev[k]);
            tsum[k] += ms;
        }
        if (++tcalls % 20 == 0) {
            std::fprintf(stderr,
                "[terminal-timing] %d passes: showdown=%.2fms folds=%.2fms "
                "equity+sc=%.2fms (terminals=%u folds=%u eq=%u sc_tiles=%u rb=%d)\n",
                tcalls, tsum[1] / tcalls, tsum[2] / tcalls, tsum[3] / tcalls,
                lv.num_terminals, lv.num_folds, eb.num_terminals, scb.num_tiles,
                mu.rb_valid ? 1 : 0);
        }
    }
}

// ---- Solver state allocation ----

/// 2026-11-04: every node's reach row for each player. Root rows are
/// total_slots (OOP) and total_slots + 1 (IP). On an edge the ACTING player
/// moves to the edge's slot (node_offset[n] + a) — the row
/// propagate_reach_forward_kernel writes — and the waiting player keeps its
/// row; chance edges keep both. Requires the BFS-flattened tree (child index >
/// parent index), like every other per-node table built here.
static void build_reach_rows(const FlatGameTree& tree,
                             const std::vector<uint32_t>& node_offset,
                             size_t total_slots,
                             std::vector<uint32_t>& row_oop,
                             std::vector<uint32_t>& row_ip)
{
    const uint32_t N = tree.total_nodes;
    row_oop.assign(N, 0u);
    row_ip.assign(N, 0u);
    if (N == 0) return;
    row_oop[0] = static_cast<uint32_t>(total_slots);
    row_ip[0]  = static_cast<uint32_t>(total_slots + 1);
    for (uint32_t n = 0; n < N; ++n) {
        const auto nt = static_cast<NodeType>(tree.node_types[n]);
        const uint8_t na = tree.num_children[n];
        const bool player = nt == NodeType::PLAYER_OOP || nt == NodeType::PLAYER_IP;
        const bool oop_acts = player && tree.active_player[n] == 0;
        for (uint8_t a = 0; a < na; ++a) {
            const uint32_t child = tree.children[tree.children_offset[n] + a];
            if (child <= n || child >= N) {
                throw std::runtime_error(
                    "GpuBackend: reach rows need a BFS-flattened tree");
            }
            const uint32_t slot = node_offset[n] + a;
            row_oop[child] = (player && oop_acts)  ? slot : row_oop[n];
            row_ip[child]  = (player && !oop_acts) ? slot : row_ip[n];
        }
    }
}

/// `materialize_strategy` (B1a inc 3): allocate the current_strategy buffer.
/// Only node-locked solves need it — the lock override is a WRITE into a
/// materialized strategy. Everything else derives the strategy from regrets
/// (mid-CFR) or strategy_sum (postsolve) on the fly, so the third
/// strat-shaped buffer simply does not exist.
static DeviceSolverState alloc_solver_state(uint32_t num_nodes,
                                              uint8_t max_actions,
                                              uint16_t num_canonical,
                                              const FlatGameTree& tree,
                                              bool materialize_strategy,
                                              const std::vector<uint32_t>& host_value_row,
                                              size_t value_rows,
                                              size_t value_regions,
                                              size_t gpu_budget_bytes)
{
    DeviceSolverState ds;
    PartialAllocGuard<DeviceSolverState> guard{ds, free_solver_state};
    size_t N  = num_nodes;
    size_t nc = num_canonical;

    // B1a: build the compact slot table — prefix sum of num_children over
    // PLAYER nodes only. Chance/terminal nodes keep the 0 sentinel (they own
    // no strat-shaped state; every kernel returns on them before touching
    // it). Mirrors CPU levelized's node_state_offset_, but stores a SLOT
    // index (multiplied by nc in-kernel) instead of a float offset.
    ds.host_node_offset.assign(N, 0u);
    size_t total_slots = 0;
    for (uint32_t n = 0; n < num_nodes; ++n) {
        auto nt = static_cast<NodeType>(tree.node_types[n]);
        uint8_t na = tree.num_children[n];
        if ((nt == NodeType::PLAYER_OOP || nt == NodeType::PLAYER_IP) && na > 0) {
            ds.host_node_offset[n] = static_cast<uint32_t>(total_slots);
            total_slots += na;
        }
    }
    ds.total_slots = total_slots;
    size_t strat_stride = total_slots * nc;

    // OOM pre-flight: state buffers dominate device memory on multi-bet-size
    // monotone-flop trees. Fail with a structured message before cudaMalloc
    // returns OOM, so engine.rs's CPU-fallback detector can trigger.
    //   strat-shaped buffers (regrets, strategy_sum, + current_strategy only
    //     on node-locked solves) = 2 or 3 buffers of total_slots*nc floats
    //     (compact; inc 2 dropped action_values, inc 3 dropped
    //     current_strategy — keep bytes_for_gpu_state_compact in sync)
    //   reach = ONE buffer of (total_slots + 2) * nc floats for both
    //     players (2026-11-04; was 2 buffers of N*nc) + two [N] row maps
    //   node_values = value_regions × value_rows*nc floats — B3 inc 1 split
    //     it into compacted terminal rows + a 2-level non-terminal window, so
    //     one region is smaller than N*nc (83.9% on the 4.65M-node target);
    //     a second region only under the simultaneous schedule, whose two
    //     backward passes share one grid (gpu_value_regions)
    const size_t strat_buffers = materialize_strategy ? 3u : 2u;
    size_t bytes_strat = strat_stride * sizeof(float);
    const size_t reach_rows = memory_budget::gpu_reach_rows(total_slots);
    size_t bytes_reach = reach_rows * nc * sizeof(float);
    size_t bytes_values = value_regions * value_rows * nc * sizeof(float);
    size_t state_bytes_required = bytes_strat * strat_buffers
                                + bytes_reach + bytes_values;
    {
        size_t free_dev = 0, total_dev = 0;
        if (cudaMemGetInfo(&free_dev, &total_dev) == cudaSuccess) {
            if (state_bytes_required >
                memory_budget::gpu_state_alloc_cap(gpu_budget_bytes, free_dev)) {
                std::ostringstream oss;
                oss << "GpuBackend: solver state would require "
                    << (state_bytes_required >> 20) << " MB but only "
                    << (free_dev >> 20) << " MB free on device — out of memory. "
                    << "Tree has " << num_nodes << " nodes ("
                    << total_slots << " action slots), nc=" << nc
                    << ". Reduce flop bet sizes or run with --backend cpu.";
                throw std::runtime_error(oss.str());
            }
        }
    }

    ds.state_stride       = strat_stride;
    ds.regrets            = alloc_device_zero<float>(strat_stride);
    ds.strategy_sum       = alloc_device_zero<float>(strat_stride);
    ds.current_strategy   = materialize_strategy
        ? alloc_device_zero<float>(strat_stride) : nullptr;
    {
        std::vector<uint32_t> row_oop, row_ip;
        build_reach_rows(tree, ds.host_node_offset, total_slots, row_oop, row_ip);
        ds.reach          = alloc_device_zero<float>(reach_rows * nc);
        ds.reach_rows     = reach_rows;
        ds.reach_root_oop = row_oop.empty() ? 0u : row_oop[0];
        ds.reach_root_ip  = row_ip.empty()  ? 0u : row_ip[0];
        ds.reach_row_oop  = upload_vector(row_oop);
        ds.reach_row_ip   = upload_vector(row_ip);
    }
    ds.node_values        = alloc_device_zero<float>(value_regions * value_rows * nc);
    ds.value_rows         = value_rows;
    ds.value_span         = value_rows * nc;
    ds.value_regions      = value_regions;
    ds.value_row          = upload_vector(host_value_row);
    ds.node_offset        = upload_vector(ds.host_node_offset);

    // Initialize current_strategy to uniform 1/num_children per player node.
    // This mirrors CpuBackend::prepare(). We build on host then upload.
    // Compact layout: a player node's na action rows are contiguous starting
    // at slot host_node_offset[n], so the fill is one contiguous run.
    if (materialize_strategy && strat_stride > 0) {
        std::vector<float> host_strat(strat_stride, 0.0f);
        for (uint32_t n = 0; n < num_nodes; ++n) {
            uint8_t na = tree.num_children[n];
            auto nt = static_cast<NodeType>(tree.node_types[n]);
            if ((nt == NodeType::PLAYER_OOP || nt == NodeType::PLAYER_IP) && na > 0) {
                float u = 1.0f / static_cast<float>(na);
                size_t begin = static_cast<size_t>(ds.host_node_offset[n]) * nc;
                std::fill(host_strat.begin() + begin,
                          host_strat.begin() + begin + static_cast<size_t>(na) * nc,
                          u);
            }
        }
        CUDA_CHECK(cudaMemcpy(ds.current_strategy, host_strat.data(),
                               strat_stride * sizeof(float),
                               cudaMemcpyHostToDevice));
    }

    (void)max_actions;  // no longer part of state sizing (kept for signature stability)
    guard.dismiss();
    return ds;
}

static void free_solver_state(DeviceSolverState& ds) {
    free_device(ds.regrets);
    free_device(ds.strategy_sum);
    free_device(ds.current_strategy);
    free_device(ds.reach);
    free_device(ds.reach_row_oop);
    free_device(ds.reach_row_ip);
    ds.reach_rows = 0;
    free_device(ds.node_values);
    free_device(ds.value_row);
    free_device(ds.node_offset);
    ds.host_node_offset.clear();
    ds.total_slots = 0;
    ds.state_stride = 0;
    ds.value_rows = 0;
}

/// Build a GPU device-name string for the UI indicator
static std::string detect_device_name() {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return "CUDA";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "CUDA";
    std::ostringstream oss;
    oss << "CUDA (" << prop.name
        << ", " << (prop.totalGlobalMem / (1024ull * 1024ull)) << " MB, "
        << "CC " << prop.major << "." << prop.minor << ")";
    return oss.str();
}

} // anonymous namespace

// ============================================================================
// Impl struct: owns all device memory
// ============================================================================

struct GpuBackend::Impl {
    DeviceTree        tree{};
    DeviceMatchup     matchup{};
    DeviceReach       reach{};
    DeviceSolverState state{};
    DeviceLevels      levels{};
    DeviceEquityBatch eqbatch{};
    DeviceEquityBatch scbatch{};   // 2026-09-11: full-board showdowns, SignedCount boards
    DeviceNodeLocks   locks{};
    DeviceRunoutMapsOwned runout_maps{};

    // Host-side copies of level schedule (for iterating on host to launch per-terminal kernels)
    std::vector<uint32_t> host_node_order;
    std::vector<uint32_t> host_level_offsets;

    // B3 inc 1: node index → row in the value buffer (see prepare()).
    std::vector<uint32_t> host_value_row;
    size_t value_rows = 0;


    // Cached host-side info for finalize() and bookkeeping
    const SolverConfig*       config = nullptr;
    const IsomorphismMapping* iso    = nullptr;
    const FlatGameTree*       host_tree = nullptr;
    bool prepared = false;
    bool finalized = false;  // true once finalize() has populated current_strategy with averaged
    // 2026-10-07: which players' reach rows match their CURRENT
    // strategy (bit 0 OOP, bit 1 IP). A player's reach depends on that
    // player's strategy alone, so after one traverser's regret update only
    // that side needs propagating again. Anything else that writes the rows
    // (prepare, the postsolve passes) clears it.
    int reach_fresh = 0;

    // The postsolve scratch buffers (reach, node_values) are
    // shared across run_postsolve_pass invocations. The
    // Solver's parallel-postsolve mode runs compute_combo_evs and
    // compute_exploitability concurrently, which means up to 3 passes can
    // contend for the same device memory. This mutex serializes them — the
    // GPU is fast enough that doing them sequentially is still significantly
    // ahead of CPU parallel. (Future: per-pass scratch allocation if mutex
    // serialization becomes the bottleneck.)
    std::mutex postsolve_mutex;

    // ---- Measured VRAM telemetry (benchmark-truth PR-1) ----
    // Free-VRAM samples via cudaMemGetInfo. Baseline is taken at the start
    // of each full prepare() AFTER prior allocations are released, so
    // baseline − min_free = this solve's device high-water mark, including
    // allocator granularity. Concurrent device users would inflate it; on a
    // benchmark box the solver is the only allocator, so the delta is truth.
    size_t vram_free_baseline    = 0;         // 0 = no sample yet
    size_t vram_min_free         = SIZE_MAX;
    uint64_t device_prepare_delta = 0;        // baseline − free after prepare()
    // Exact device SOLVER-STATE bytes, computed from the compact layout at
    // prepare (3 strat-shaped + 3 full-tree + node_offset). Distinct from
    // device_prepare_delta, which also swallows matchup/tree/levels/locks
    // and allocator granularity.
    uint64_t device_state_bytes_exact = 0;
    /// B1a inc 3: does this solve keep a materialized current_strategy?
    /// True only for node-locked solves. Mirrors state.current_strategy !=
    /// nullptr; kept as a named flag so the intent is greppable.
    bool     materialize_strategy = false;

    void sample_vram(bool reset_baseline = false) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        if (reset_baseline || vram_free_baseline == 0) {
            vram_free_baseline = free_b;
            vram_min_free      = free_b;
            return;
        }
        if (free_b < vram_min_free) vram_min_free = free_b;
    }
    uint64_t peak_vram_used() const {
        if (vram_free_baseline == 0 || vram_min_free == SIZE_MAX) return 0;
        return (vram_free_baseline > vram_min_free)
            ? static_cast<uint64_t>(vram_free_baseline - vram_min_free) : 0;
    }

    ~Impl() {
        free_solver_state(state);
        free_locks(locks);
        free_levels(levels);
        free_equity_batch(eqbatch);
        free_equity_batch(scbatch);
        free_reach(reach);
        free_matchup(matchup);
        free_tree(tree);
        free_runout_maps(runout_maps);
    }

    /// Run one postsolve traversal:
    ///   - Reset reach scratch from root reach
    ///   - Forward propagate reach using averaged strategy (= current_strategy
    ///     after finalize)
    ///   - Bottom-up: terminal eval at level 0, then lift + aggregate at every
    ///     level. `best_response` selects which aggregator (sum vs per-combo max
    ///     at traverser-acting nodes).
    ///   - Returns root node_values[0..nc] downloaded to host.
    /// Empty on failure (not finalized, OOM-safe).
    std::vector<float> run_postsolve_pass(int traverser, bool best_response);
};

// ============================================================================
// GpuBackend interface
// ============================================================================

GpuBackend::GpuBackend()
    : impl_(std::make_unique<Impl>()),
      name_(detect_device_name())
{}

GpuBackend::~GpuBackend() = default;

uint64_t GpuBackend::allocated_state_bytes() const {
    return impl_->device_state_bytes_exact;
}

uint64_t GpuBackend::allocated_device_total_bytes() const {
    return impl_->device_prepare_delta;
}

uint64_t GpuBackend::measured_peak_vram_bytes() const {
    return impl_->peak_vram_used();
}

void GpuBackend::prepare(const SolverContext& ctx) {
    if (!ctx.tree || !ctx.iso || !ctx.config ||
        !ctx.matchup_ev || !ctx.matchup_valid ||
        !ctx.ip_reach || !ctx.oop_reach) {
        throw std::runtime_error("GpuBackend::prepare: null pointers in SolverContext");
    }

    // Phase 2: GPU kernels handle iso runout enumeration. The tree may have
    // multi-child CHANCE nodes (one per canonical runout) and per-runout
    // matchup tables. Validated by parity testing vs CpuBackend.

    // Free any previous allocations (re-prepare supported)
    free_solver_state(impl_->state);
    free_locks(impl_->locks);
    free_levels(impl_->levels);
    free_equity_batch(impl_->eqbatch);
    free_equity_batch(impl_->scbatch);
    free_reach(impl_->reach);
    free_matchup(impl_->matchup);
    free_tree(impl_->tree);
    free_runout_maps(impl_->runout_maps);
    impl_->finalized = false;
    impl_->prepared = false;

    impl_->host_tree = ctx.tree;
    impl_->iso       = ctx.iso;
    impl_->config    = ctx.config;

    // Baseline free-VRAM sample AFTER the frees above: peak/delta then
    // measure THIS solve's footprint, not leftovers from a prior prepare.
    impl_->sample_vram(/*reset_baseline=*/true);

    // Maturity Phase 4: previously CUDA_CHECK exit'd the process on cudaMalloc
    // failure, leaking everything we'd already allocated. Now CUDA_CHECK throws,
    // so we must release partial allocations on the way out — otherwise a later
    // CPU-fallback retry on the same Solver instance would still hold the leaked
    // device pages and could cascade to a second OOM. Catch, free, rethrow.
    try {
        // Upload tree + matchup + reach + node locks
        impl_->tree    = upload_tree(*ctx.tree);
        impl_->runout_maps = upload_runout_maps(ctx.runout_maps);
        // Phase 2: prefer per-runout tables. Fall back to a single-table view
        // wrapping the legacy matchup_ev/_valid if the per-runout vectors are
        // empty (Phase 0/1 callers).
        // Skip dense EV/valid when the rank-blocker will serve every terminal.
        // The self-check needs both tables resident to diff them, so it forces
        // dense on. Must be decided BEFORE upload_matchup; rank_blocker_activatable
        // mirrors upload_rank_blocker's gate so the prediction can't disagree.
        if (ctx.matchup_ev_per_runout && !ctx.matchup_ev_per_runout->empty() &&
            ctx.matchup_valid_per_runout && !ctx.matchup_valid_per_runout->empty()) {
            const uint32_t num_runouts =
                static_cast<uint32_t>(ctx.matchup_ev_per_runout->size());
            const bool rb_activatable =
                ctx.matchup_original_ranks_per_runout &&
                rank_blocker_activatable(
                    *ctx.iso, *ctx.matchup_original_ranks_per_runout, num_runouts);
            const bool local_dense =
                terminal_selfcheck_forced() || !rb_activatable;
            // PR-4: the shared TerminalRepresentationPlan is the decision of
            // record — the memory gates already priced THIS choice. The local
            // derivation is kept as a hard consistency check: if plan and
            // backend ever disagree, the gate charged the wrong footprint, so
            // fail loudly instead of running past the user's budget.
            bool materialize_dense = local_dense;
            // A4-host inc 3: the host may have skipped building the dense
            // tables entirely. Uploading from them would read empty vectors —
            // catch it here, where the message can still name the cause.
            if (!ctx.matchup_dense_materialized && local_dense) {
                throw std::runtime_error(
                    "GpuBackend: dense matchup upload required but the host "
                    "skipped materializing the dense tables (A4-host inc 3 "
                    "predictor disagrees with the backend's rank-blocker "
                    "activation).");
            }
            if (ctx.terminal_plan && ctx.terminal_plan->refined_with_ranks) {
                materialize_dense = ctx.terminal_plan->device_dense_upload;
                if (materialize_dense != local_dense) {
                    throw std::runtime_error(
                        "TerminalRepresentationPlan disagrees with GPU dense-"
                        "upload derivation (plan says " +
                        std::string(materialize_dense ? "dense" : "skip") +
                        ", backend derived " +
                        std::string(local_dense ? "dense" : "skip") +
                        ") - the memory gates priced the wrong footprint.");
                }
            }
            // 2026-09-11: on SignedCount boards the full-board showdowns run
            // as a GEMM over the int8 count tables (DEEPSOLVER_GPU_SC_GEMM=0
            // keeps them on the per-terminal dense kernel for A/B).
            const std::vector<std::vector<int8_t>>* count_tables = nullptr;
            {
                const char* sc_env = std::getenv("DEEPSOLVER_GPU_SC_GEMM");
                const bool sc_enabled = !(sc_env != nullptr && sc_env[0] == '0');
                if (sc_enabled && ctx.terminal_plan != nullptr &&
                    ctx.terminal_plan->representation ==
                        TerminalRepresentation::SignedCount) {
                    count_tables = ctx.matchup_showdown_count_per_runout;
                    // The GEMM's one-coefficient payoff is exact only unraked.
                    if (ctx.config->rake_rate != 0.0f || ctx.config->rake_cap != 0.0f) {
                        throw std::runtime_error(
                            "GpuBackend::prepare: SignedCount plan on a raked solve");
                    }
                }
            }
            impl_->matchup = upload_matchup(
                *ctx.matchup_ev_per_runout, *ctx.matchup_valid_per_runout,
                ctx.iso->canonical_weights, materialize_dense,
                ctx.matchup_equity_per_runout, count_tables);
            // 2026-09-11: folds on SignedCount boards take the iso blocker
            // kernel (DEEPSOLVER_GPU_ISO_FOLD=0 keeps them on the dense kernel).
            {
                const char* if_env = std::getenv("DEEPSOLVER_GPU_ISO_FOLD");
                const bool if_enabled = !(if_env != nullptr && if_env[0] == '0');
                if (if_enabled && ctx.terminal_plan != nullptr &&
                    ctx.terminal_plan->representation ==
                        TerminalRepresentation::SignedCount &&
                    ctx.matchup_board_masks != nullptr) {
                    upload_iso_fold(impl_->matchup, *ctx.iso, *ctx.matchup_board_masks);
                }
            }
        } else {
            // Legacy single-table path (Phase 0/1 callers): no per-runout rank
            // tables, so the rank-blocker never activates -- keep dense.
            std::vector<std::vector<float>> ev_one  = { *ctx.matchup_ev };
            std::vector<std::vector<float>> val_one = { *ctx.matchup_valid };
            impl_->matchup = upload_matchup(ev_one, val_one,
                                            ctx.iso->canonical_weights, true);
        }
        // Rank-blocker fast path for singleton-isomorphism boards. Builds the
        // per-runout rank buckets + per-card combo CSR; leaves rb_valid=false
        // (dense-kernel fallback) for iso boards or missing rank tables.
        if (ctx.matchup_original_ranks_per_runout &&
            !ctx.matchup_original_ranks_per_runout->empty()) {
            upload_rank_blocker(impl_->matchup, *ctx.iso,
                                *ctx.matchup_original_ranks_per_runout);
        }
        impl_->reach   = upload_reach(*ctx.ip_reach, *ctx.oop_reach);
        impl_->locks   = upload_locks(*ctx.resolved_locks);

        // Compute level schedule, keep host copies + upload device copies
        {
            const uint32_t N = ctx.tree->total_nodes;
            std::vector<uint32_t> depth = compute_depth_from_root(*ctx.tree);
            uint32_t max_d = 0;
            for (uint32_t d : depth) if (d > max_d) max_d = d;
            const uint32_t num_levels = max_d + 1;

            std::vector<uint32_t> count(num_levels, 0);
            for (uint32_t d : depth) count[d]++;
            std::vector<uint32_t> offsets(num_levels + 1, 0);
            for (uint32_t L = 0; L < num_levels; ++L) offsets[L + 1] = offsets[L] + count[L];

            std::vector<uint32_t> order(N, 0);
            std::vector<uint32_t> cursor(offsets);
            for (uint32_t n = 0; n < N; ++n) order[cursor[depth[n]]++] = n;

            // DEEPSOLVER_LEVEL_HISTOGRAM=1 — B3 sizing instrument. The three
            // full-tree buffers (reach_scratch_oop/_ip, node_values) can be
            // windowed to the widest ADJACENT PAIR of depth levels, because a
            // node's row is written one level above it and read on its own
            // level. That pair width, not N, is what those buffers must hold —
            // so this is the number that says whether a given tree fits.
            // Costs nothing when the env var is unset.
            if (std::getenv("DEEPSOLVER_LEVEL_HISTOGRAM") != nullptr) {
                uint32_t n_term = 0, n_player = 0, n_chance = 0;
                for (uint32_t n = 0; n < N; ++n) {
                    auto nt = static_cast<NodeType>(ctx.tree->node_types[n]);
                    if (nt == NodeType::TERMINAL) ++n_term;
                    else if (nt == NodeType::CHANCE) ++n_chance;
                    else ++n_player;
                }
                // Non-terminal counts are tracked separately because the value
                // buffer can drop terminal rows into a compacted side table
                // (terminals are evaluated in the forward descent, where their
                // reach is live), leaving only non-terminal rows to window.
                // Whether that split beats one full N×nc buffer depends
                // entirely on these widths, so print both.
                std::vector<uint32_t> nonterm(num_levels, 0);
                for (uint32_t n = 0; n < N; ++n) {
                    if (static_cast<NodeType>(ctx.tree->node_types[n]) !=
                        NodeType::TERMINAL) nonterm[depth[n]]++;
                }
                uint32_t widest = 0, widest_pair = 0, widest_nt_pair = 0;
                for (uint32_t L = 0; L < num_levels; ++L) {
                    widest = std::max(widest, count[L]);
                    const uint32_t pair =
                        count[L] + (L + 1 < num_levels ? count[L + 1] : 0u);
                    widest_pair = std::max(widest_pair, pair);
                    const uint32_t nt_pair =
                        nonterm[L] + (L + 1 < num_levels ? nonterm[L + 1] : 0u);
                    widest_nt_pair = std::max(widest_nt_pair, nt_pair);
                }
                std::fprintf(stderr,
                    "[levels] N=%u player=%u chance=%u terminal=%u | depth-levels=%u "
                    "widest=%u (%.1f%% of N) widest-2-level-window=%u (%.1f%% of N) "
                    "| nonterm-2-level-window=%u (%.1f%% of N) "
                    "value-split=%.1f%% of N vs 100%% whole\n",
                    N, n_player, n_chance, n_term, num_levels, widest,
                    100.0 * widest / static_cast<double>(N),
                    widest_pair, 100.0 * widest_pair / static_cast<double>(N),
                    widest_nt_pair, 100.0 * widest_nt_pair / static_cast<double>(N),
                    100.0 * (n_term + widest_nt_pair) / static_cast<double>(N));
                std::fprintf(stderr, "[levels] depth widths:");
                for (uint32_t L = 0; L < num_levels; ++L) std::fprintf(stderr, " %u", count[L]);
                std::fprintf(stderr, "\n[levels] nonterm widths:");
                for (uint32_t L = 0; L < num_levels; ++L) std::fprintf(stderr, " %u", nonterm[L]);
                std::fprintf(stderr, "\n");

                // B1b sizing: every nc-factored buffer is sized to the GLOBAL
                // canonical count, but a buffer only ever holds rows for one
                // player's hands — regrets/strategy_sum at an OOP-acting node
                // only index OOP hands, reach_oop only OOP hands. A hand with
                // zero reach at the ROOT is zero everywhere (reach is a product
                // of strategy probabilities), so per-player live counts are a
                // STATIC bound, not a per-iteration one. Print the ratio the
                // per-player dimension would buy.
                uint32_t live_oop = 0, live_ip = 0, live_union = 0;
                for (uint16_t c = 0; c < ctx.iso->num_canonical; ++c) {
                    const bool o = (*ctx.oop_reach)[c] > 0.0f;
                    const bool i = (*ctx.ip_reach)[c]  > 0.0f;
                    if (o) ++live_oop;
                    if (i) ++live_ip;
                    if (o || i) ++live_union;
                }
                const uint32_t ncu = ctx.iso->num_canonical;
                std::fprintf(stderr,
                    "[b1b] nc=%u live_oop=%u (%.1f%%) live_ip=%u (%.1f%%) "
                    "per-player mean=%.1f%% union=%u (%.1f%%) of nc\n",
                    ncu, live_oop, 100.0 * live_oop / ncu,
                    live_ip, 100.0 * live_ip / ncu,
                    100.0 * 0.5 * (live_oop + live_ip) / ncu,
                    live_union, 100.0 * live_union / ncu);
            }

            std::vector<uint32_t> terminals;
            terminals.reserve(N);
            for (uint32_t n = 0; n < N; ++n) {
                if (static_cast<NodeType>(ctx.tree->node_types[n]) ==
                    NodeType::TERMINAL) {
                    terminals.push_back(n);
                }
            }
            // 2026-09-10: the partial-board (equity) showdowns leave the
            // per-terminal launch and go to the batched GEMM — grouped by
            // equity table, cut into ≤64-terminal tiles (DeviceEquityBatch).
            // Same `mi` clamp the terminal kernels apply.
            struct EqTerm { int32_t slot; int32_t mi; uint32_t n; };
            std::vector<uint32_t> plain_terminals;
            std::vector<uint32_t> fold_terminals;   // rb boards only
            std::vector<EqTerm> eq_terms;
            // 2026-09-11: full-board showdowns on SignedCount boards, grouped
            // by runout for signed_count_showdown_gemm_kernel.
            std::vector<EqTerm> sc_terms;
            plain_terminals.reserve(terminals.size());
            for (uint32_t n : terminals) {
                int32_t slot = -1;
                int32_t mi = 0;
                if (static_cast<TerminalType>(ctx.tree->terminal_types[n]) ==
                        TerminalType::SHOWDOWN &&
                    n < ctx.tree->matchup_idx.size()) {
                    mi = ctx.tree->matchup_idx[n];
                    if (mi < 0 || static_cast<uint32_t>(mi) >=
                                      impl_->matchup.num_runouts) {
                        mi = 0;
                    }
                    const auto& hslot = impl_->matchup.host_equity_slot;
                    if (static_cast<size_t>(mi) < hslot.size()) {
                        slot = hslot[static_cast<size_t>(mi)];
                    }
                    // 2026-10-06 audit: a showdown with cards still to come
                    // can only be settled on its equity table; without one
                    // it used to fall to the current-board kernels.
                    if (slot < 0 && ctx.matchup_board_masks != nullptr &&
                        static_cast<size_t>(mi) < ctx.matchup_board_masks->size()) {
                        const CardMask bm = (*ctx.matchup_board_masks)[static_cast<size_t>(mi)];
                        int cards = 0;
                        for (CardMask m = bm; m != 0; m &= (m - 1)) ++cards;
                        if (cards < 5) {
                            throw std::runtime_error(
                                "GpuBackend::prepare: a partial-board showdown has no "
                                "equity table");
                        }
                    }
                }
                if (slot >= 0) {
                    eq_terms.push_back({slot, mi, n});
                } else if (impl_->matchup.signed_count_valid &&
                           static_cast<TerminalType>(ctx.tree->terminal_types[n]) ==
                               TerminalType::SHOWDOWN) {
                    sc_terms.push_back({mi, mi, n});
                } else if ((impl_->matchup.rb_valid || impl_->matchup.iso_fold_valid) &&
                           static_cast<TerminalType>(ctx.tree->terminal_types[n]) !=
                               TerminalType::SHOWDOWN) {
                    fold_terminals.push_back(n);   // fold_blocker_terminal_kernel / iso_fold_terminal_kernel
                } else {
                    plain_terminals.push_back(n);
                }
            }
            std::stable_sort(eq_terms.begin(), eq_terms.end(),
                             [](const EqTerm& a, const EqTerm& b) {
                                 return a.slot < b.slot;
                             });
            std::vector<uint32_t> eq_order;
            std::vector<gpu::EquityTile> eq_tiles;
            eq_order.reserve(eq_terms.size());
            for (const EqTerm& t : eq_terms) eq_order.push_back(t.n);
            for (size_t i = 0; i < eq_terms.size();) {
                size_t j = i;
                while (j < eq_terms.size() && j - i < 64 &&
                       eq_terms[j].slot == eq_terms[i].slot) {
                    ++j;
                }
                eq_tiles.push_back({eq_terms[i].slot, eq_terms[i].mi,
                                    static_cast<uint32_t>(i),
                                    static_cast<uint32_t>(j)});
                i = j;
            }
            impl_->levels.terminal_order = upload_vector(plain_terminals);
            impl_->levels.num_terminals  =
                static_cast<uint32_t>(plain_terminals.size());
            impl_->levels.fold_order = upload_vector(fold_terminals);
            impl_->levels.num_folds  =
                static_cast<uint32_t>(fold_terminals.size());
            impl_->eqbatch.terminal_order = upload_vector(eq_order);
            impl_->eqbatch.num_terminals  =
                static_cast<uint32_t>(eq_order.size());
            impl_->eqbatch.tiles          = upload_vector(eq_tiles);
            impl_->eqbatch.num_tiles      =
                static_cast<uint32_t>(eq_tiles.size());
            std::stable_sort(sc_terms.begin(), sc_terms.end(),
                             [](const EqTerm& a, const EqTerm& b) {
                                 return a.mi < b.mi;
                             });
            std::vector<uint32_t> sc_order;
            std::vector<gpu::EquityTile> sc_tiles;
            sc_order.reserve(sc_terms.size());
            for (const EqTerm& t : sc_terms) sc_order.push_back(t.n);
            for (size_t i = 0; i < sc_terms.size();) {
                size_t j = i;
                while (j < sc_terms.size() && j - i < 64 &&
                       sc_terms[j].mi == sc_terms[i].mi) {
                    ++j;
                }
                sc_tiles.push_back({sc_terms[i].mi, sc_terms[i].mi,
                                    static_cast<uint32_t>(i),
                                    static_cast<uint32_t>(j)});
                i = j;
            }
            impl_->scbatch.terminal_order = upload_vector(sc_order);
            impl_->scbatch.num_terminals  =
                static_cast<uint32_t>(sc_order.size());
            impl_->scbatch.tiles          = upload_vector(sc_tiles);
            impl_->scbatch.num_tiles      =
                static_cast<uint32_t>(sc_tiles.size());
            // DEEPSOLVER_GPU_TERMINAL_STATS=1: how the terminals were routed.
            if (std::getenv("DEEPSOLVER_GPU_TERMINAL_STATS") != nullptr) {
                std::fprintf(stderr,
                    "[GPU-TERMINALS] total=%zu plain=%zu rb_folds=%zu equity_gemm=%zu (%zu tiles) "
                    "signed_count_gemm=%zu (%zu tiles) rb_valid=%d signed_count_valid=%d iso_fold_valid=%d plan=%s\n",
                    terminals.size(), plain_terminals.size(), fold_terminals.size(),
                    eq_order.size(), eq_tiles.size(), sc_order.size(), sc_tiles.size(),
                    impl_->matchup.rb_valid ? 1 : 0,
                    impl_->matchup.signed_count_valid ? 1 : 0,
                    impl_->matchup.iso_fold_valid ? 1 : 0,
                    ctx.terminal_plan ? ctx.terminal_plan->label() : "none");
            }

            // B3 inc 1: the value buffer's row map. node_values was [N][nc];
            // it is now a two-region buffer and every consumer indexes through
            // this table instead of by node index.
            //
            //   TERMINAL rows  — one per terminal, packed in node order. A
            //     terminal's value is written once per traverser pass (all of
            //     them in a single launch, since it depends only on reach) and
            //     read by its parent during the backward ascent. That span is
            //     the whole ascent, so these rows cannot be windowed.
            //   NON-TERMINAL rows — a 2-level rolling window, addressed by
            //     (depth parity, slot within level). A non-terminal's value is
            //     written when its level is aggregated and read one level up,
            //     so level L and L+1 must coexist and nothing else must. Level
            //     L-1 has the same parity as L+1 and overwrites exactly the
            //     rows that just went dead.
            //
            // Measured on the 4.65M-node target: 63.4% terminal + a 20.5%
            // non-terminal window = 83.9% of a full N×nc buffer.
            std::vector<uint32_t> nt_slot(N, 0);
            std::vector<uint32_t> nt_width(num_levels, 0);
            for (uint32_t n = 0; n < N; ++n) {
                if (static_cast<NodeType>(ctx.tree->node_types[n]) !=
                    NodeType::TERMINAL) {
                    nt_slot[n] = nt_width[depth[n]]++;
                }
            }
            uint32_t nt_parity_width[2] = {0, 0};
            for (uint32_t L = 0; L < num_levels; ++L) {
                nt_parity_width[L & 1u] =
                    std::max(nt_parity_width[L & 1u], nt_width[L]);
            }
            const uint32_t nt_base[2] = {
                static_cast<uint32_t>(terminals.size()),
                static_cast<uint32_t>(terminals.size()) + nt_parity_width[0]
            };
            std::vector<uint32_t> value_row(N, 0);
            uint32_t term_ordinal = 0;
            for (uint32_t n = 0; n < N; ++n) {
                if (static_cast<NodeType>(ctx.tree->node_types[n]) ==
                    NodeType::TERMINAL) {
                    value_row[n] = term_ordinal++;
                } else {
                    value_row[n] = nt_base[depth[n] & 1u] + nt_slot[n];
                }
            }
            impl_->host_value_row = std::move(value_row);
            impl_->value_rows = static_cast<size_t>(terminals.size())
                              + nt_parity_width[0] + nt_parity_width[1];

            // The estimator sizes the VRAM gate from gpu_value_rows(tree); if
            // that ever disagrees with the table actually built here, the gate
            // is deciding on a footprint the solve does not have. Same
            // hard-check discipline the TerminalRepresentationPlan uses.
            const uint64_t predicted = gpu_value_rows(*ctx.tree);
            if (predicted != impl_->value_rows) {
                std::ostringstream oss;
                oss << "GpuBackend: value-row layout disagrees with the "
                       "estimator — gpu_value_rows() says " << predicted
                    << " but prepare() built " << impl_->value_rows
                    << ". The VRAM gate would be pricing the wrong footprint.";
                throw std::runtime_error(oss.str());
            }

            impl_->host_node_order    = order;
            impl_->host_level_offsets = offsets;
            impl_->levels.node_order    = upload_vector(order);
            impl_->levels.level_offsets = upload_vector(offsets);
            impl_->levels.max_depth     = max_d;
            impl_->levels.num_levels    = num_levels;
        }

        // Allocate per-iteration state. B1a inc 3: the current_strategy
        // buffer exists only when node locks do (they override it); the locks
        // are already uploaded above, so this is the authoritative answer.
        impl_->materialize_strategy = (impl_->locks.num_locks > 0);
        impl_->state = alloc_solver_state(ctx.tree->total_nodes,
                                           MAX_ACTIONS,
                                           ctx.iso->num_canonical,
                                           *ctx.tree,
                                           impl_->materialize_strategy,
                                           impl_->host_value_row,
                                           impl_->value_rows,
                                           memory_budget::gpu_value_regions(
                                               ctx.config->alternating_updates),
                                           ctx.config->memory_budget.gpu_bytes);
        {
            const uint64_t nc64 = ctx.iso->num_canonical;
            const uint64_t n64  = ctx.tree->total_nodes;
            const uint64_t strat_buffers = impl_->materialize_strategy ? 3ULL : 2ULL;
            impl_->device_state_bytes_exact =
                strat_buffers * impl_->state.state_stride * sizeof(float)
              + static_cast<uint64_t>(impl_->state.reach_rows)     // reach,
                    * nc64 * sizeof(float)                         // both players
              + impl_->state.value_regions                         // B3 inc 1 +
                    * static_cast<uint64_t>(impl_->value_rows)     // regions
                    * nc64 * sizeof(float)
              + 4ULL * n64 * sizeof(uint32_t);   // node_offset, value_row,
                                                 // reach_row_oop/_ip
        }

        // Post-allocation sample: prepare() holds every buffer the CFR loop
        // uses, so baseline − now = the device bytes this solve allocated.
        impl_->sample_vram();
        if (impl_->vram_free_baseline > 0 &&
            impl_->vram_min_free != SIZE_MAX &&
            impl_->vram_free_baseline > impl_->vram_min_free) {
            impl_->device_prepare_delta = static_cast<uint64_t>(
                impl_->vram_free_baseline - impl_->vram_min_free);
        }

        impl_->prepared = true;
        impl_->reach_fresh = 0;
    } catch (...) {
        // Partial allocation rollback. Each free_* is safe on a half-populated
        // struct because they only free non-null members. Reset prepared so a
        // subsequent call to iterate() throws cleanly instead of UB-touching
        // freed pointers.
        free_solver_state(impl_->state);
        free_locks(impl_->locks);
        free_levels(impl_->levels);
        free_equity_batch(impl_->eqbatch);
        free_equity_batch(impl_->scbatch);
        free_reach(impl_->reach);
        free_matchup(impl_->matchup);
        free_tree(impl_->tree);
        free_runout_maps(impl_->runout_maps);
        impl_->host_node_order.clear();
        impl_->host_level_offsets.clear();
        // 2026-10-06 audit: forget the board too, so a retry cannot take the
        // keep-board path over the device data freed just above.
        impl_->host_tree = nullptr;
        impl_->prepared = false;
        impl_->finalized = false;
        if (alloc_fault().at > 0) {
            std::fprintf(stderr, "[gpu-alloc-fault] prepare failed; device allocations still held: %lld\n",
                         static_cast<long long>(g_device_allocs_held.load()));
        }
        throw;
    }
}

void GpuBackend::reprepare_keep_board(const SolverContext& ctx) {
    if (!ctx.tree || !ctx.iso || !ctx.config ||
        !ctx.ip_reach || !ctx.oop_reach) {
        throw std::runtime_error("GpuBackend::reprepare_keep_board: null pointers in SolverContext");
    }
    // First prepare on this backend, or a board whose tree differs from the
    // resident one → full prepare (uploads tree + matchup + levels). Only when
    // the board matches do we keep them. tree node count is a cheap, sufficient
    // signature here: the decomposition pins ONE board per backend, so the tree
    // (hence matchup) never changes across re-solves of a pinned leaf.
    if (!impl_->host_tree || ctx.tree != impl_->host_tree ||
        ctx.tree->total_nodes != impl_->tree.num_nodes) {
        prepare(ctx);
        return;
    }

    // Keep board-fixed device data (tree, matchup + rank-blocker, levels). Re-do
    // only the range-dependent parts. alloc_solver_state re-zeros regrets/
    // strategy_sum and re-uniforms current_strategy EXACTLY as prepare() does,
    // and the kept tree/matchup bytes are identical to a re-upload — so the
    // ensuing CFR is bit-identical to a full prepare() for this board.
    free_solver_state(impl_->state);
    free_locks(impl_->locks);
    free_reach(impl_->reach);
    impl_->finalized = false;
    impl_->prepared  = false;
    impl_->config    = ctx.config;   // iso / host_tree are board-fixed; keep.

    try {
        impl_->reach = upload_reach(*ctx.ip_reach, *ctx.oop_reach);
        impl_->locks = upload_locks(*ctx.resolved_locks);
        impl_->materialize_strategy = (impl_->locks.num_locks > 0);
        impl_->state = alloc_solver_state(impl_->host_tree->total_nodes,
                                          MAX_ACTIONS,
                                          impl_->iso->num_canonical,
                                          *impl_->host_tree,
                                          impl_->materialize_strategy,
                                          impl_->host_value_row,
                                          impl_->value_rows,
                                          memory_budget::gpu_value_regions(
                                              ctx.config->alternating_updates),
                                          ctx.config->memory_budget.gpu_bytes);
        impl_->sample_vram();  // keep-board path: track min-free vs the
                               // original prepare()'s baseline
        impl_->prepared = true;
        impl_->reach_fresh = 0;
    } catch (...) {
        free_solver_state(impl_->state);
        free_locks(impl_->locks);
        free_reach(impl_->reach);
        impl_->prepared = false;
        impl_->finalized = false;
        throw;
    }
}

void GpuBackend::reprepare_keep_state(const SolverContext& ctx) {
    if (!ctx.tree || !ctx.iso || !ctx.config ||
        !ctx.ip_reach || !ctx.oop_reach) {
        throw std::runtime_error("GpuBackend::reprepare_keep_state: null pointers in SolverContext");
    }
    // Nothing resident to continue from (first solve on this backend, or a
    // different board) → cold path, which handles both cases correctly.
    if (!impl_->prepared || !impl_->host_tree || !impl_->state.regrets ||
        ctx.tree->total_nodes != impl_->host_tree->total_nodes) {
        reprepare_keep_board(ctx);
        return;
    }
    // B1a inc 3: whether a current_strategy buffer exists is decided at
    // ALLOCATION time from the lock set. If this re-solve's locks disagree
    // with the resident state's, keeping that state would either write locks
    // into a null buffer or read a stale one — reallocate instead.
    if ((!ctx.resolved_locks->empty()) != impl_->materialize_strategy) {
        reprepare_keep_board(ctx);
        return;
    }

    // Keep board-fixed device data (tree, matchup, levels) AND the solver
    // state (regrets, strategy_sum). The regret-matched strategy is derived
    // per iteration (inc 3) and finalize() normalizes on the host, so no
    // strategy state needs restoring here. Refresh only the range-dependent
    // uploads.
    free_locks(impl_->locks);
    free_reach(impl_->reach);
    impl_->finalized = false;
    impl_->config    = ctx.config;   // iso / host_tree are board-fixed; keep.

    try {
        impl_->reach = upload_reach(*ctx.ip_reach, *ctx.oop_reach);
        impl_->locks = upload_locks(*ctx.resolved_locks);
        impl_->reach_fresh = 0;   // new root reach: every row is stale
    } catch (...) {
        // Reach/locks are gone but state is intact and unusable without them:
        // drop the whole prepare so the next call rebuilds from scratch.
        free_solver_state(impl_->state);
        free_locks(impl_->locks);
        free_reach(impl_->reach);
        impl_->prepared  = false;
        impl_->finalized = false;
        throw;
    }
}

// ============================================================================
// iterate: one DCFR iteration
//   1. Regret matching → current_strategy
//   2. Forward reach propagation (root → leaves)
//   3. Backward pass for OOP traverser: max_depth → level 0 (root)
//      - At terminals: launch showdown/fold kernel
//      - At player/chance: lift children values + aggregate
//   4. Update OOP regrets + strategy_sum
//   5. Repeat 3-4 for IP traverser
// ============================================================================

void GpuBackend::iterate(int iteration) {
    if (!impl_->prepared) {
        throw std::runtime_error("GpuBackend::iterate called before prepare()");
    }
    using namespace deepsolver::gpu;  // resolve launch_* symbols
    auto& I = *impl_;
    uint16_t nc = I.iso->num_canonical;
    uint32_t N  = I.tree.num_nodes;

    // Compute DCFR discount factors per the configured schedule. Branches on
    // STANDARD vs POSTFLOP_STYLE — see solver_backend.h for formulas.
    float pos_disc, neg_disc, strat_weight;
    compute_dcfr_factors(iteration, *I.config, pos_disc, neg_disc, strat_weight);
    const int ss_mode = dcfr_strategy_sum_mode(*I.config);

    // [diag] DEEPSOLVER_GPU_PASS_TIMING: device time per pass (CUDA events),
    // summed over the run and printed to stderr every 10 iterations. Nsight
    // cannot inject into this process on every setup; this needs nothing.
    static const bool kPassTiming =
        (std::getenv("DEEPSOLVER_GPU_PASS_TIMING") != nullptr);
    struct PassTimer {
        enum { kMarks = 12 };
        cudaEvent_t ev[kMarks] = {};
        const char* name[kMarks] = {};
        double total_ms[kMarks] = {};
        int used = 0, iters = 0;
    };
    static PassTimer ptimer;
    auto mark = [&](const char* label) {
        if (!kPassTiming || ptimer.used >= PassTimer::kMarks) return;
        if (!ptimer.ev[ptimer.used]) cudaEventCreate(&ptimer.ev[ptimer.used]);
        ptimer.name[ptimer.used] = label;
        cudaEventRecord(ptimer.ev[ptimer.used++]);
    };
    if (kPassTiming) ptimer.used = 0;
    mark("start");

    // [diag] DEEPSOLVER_GPU_ITERHASH: per-phase FNV-1a hashes of device state,
    // printed to stderr, for localizing run-to-run divergence between two runs
    // of the same solve. Diagnostic only.
    static const bool kIterHash =
        (std::getenv("DEEPSOLVER_GPU_ITERHASH") != nullptr);
    auto hash_dev = [](const float* dptr, size_t count) -> unsigned long long {
        if (!dptr || count == 0) return 0ull;
        std::vector<float> host(count);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(host.data(), dptr, count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        unsigned long long h = 1469598103934665603ull;
        const unsigned char* b =
            reinterpret_cast<const unsigned char*>(host.data());
        for (size_t i = 0; i < count * sizeof(float); ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
        return h;
    };

    // 1) Strategy source for this iteration (B1a inc 3).
    //    Locked solves materialize it (regret matching + the lock override
    //    written on top); everything else regret-matches inside each reader,
    //    which removes the third strat-shaped buffer entirely.
    const int   strat_src_mode = I.materialize_strategy
        ? kStratSrcMaterialized : kStratSrcRegrets;
    const float* strat_src = I.materialize_strategy
        ? I.state.current_strategy : I.state.regrets;

    // Steps 1-2 as a callable: the alternating schedule (2026-09-12) runs
    // them again between the two traversers, on the regrets the first
    // traverser just updated.
    auto run_forward = [&](int players) {
    if (I.materialize_strategy) {
        launch_compute_strategy(
            I.state.regrets, I.state.current_strategy,
            I.tree.num_children, I.tree.node_types,
            I.state.node_offset,
            N, nc);
    }

    // 1b) Apply node locks: override current_strategy at locked (node, combo) pairs.
    //     Matches CpuBackend::compute_strategy which inlines the lock check.
    if (I.locks.num_locks > 0) {
        int block = 128;
        int grid = (I.locks.num_locks + block - 1) / block;
        apply_locks_kernel<<<grid, block>>>(
            I.state.current_strategy,
            I.locks.node_indices, I.locks.combo_indices,
            I.locks.strategies_flat, I.locks.strategy_offsets,
            I.state.node_offset,
            I.locks.num_locks, nc, I.tree.num_children);
        CUDA_CHECK(cudaGetLastError());
    }
    if (kIterHash) {
        // inc 3: hash the SOURCE the readers will use (mode 0 = materialized
        // buffer, 1 = regrets). Hashing a now-nullptr current_strategy would
        // have silently reported 0 on every default-path solve.
        std::fprintf(stderr, "[ih] it=%d strat_src(mode=%d)=%016llx\n",
                     iteration, strat_src_mode,
                     hash_dev(strat_src, I.state.state_stride));
    }

    // 2) Forward reach propagation.
    //    Initialize root reach (node 0) from the uploaded range weights.
    if (players & 1) {
        CUDA_CHECK(cudaMemcpy(I.state.reach
                                   + static_cast<size_t>(I.state.reach_root_oop) * nc,
                               I.reach.oop_reach,
                               static_cast<size_t>(nc) * sizeof(float),
                               cudaMemcpyDeviceToDevice));
    }
    if (players & 2) {
        CUDA_CHECK(cudaMemcpy(I.state.reach
                                   + static_cast<size_t>(I.state.reach_root_ip) * nc,
                               I.reach.ip_reach,
                               static_cast<size_t>(nc) * sizeof(float),
                               cudaMemcpyDeviceToDevice));
    }

    // Depth-keyed schedule: level 0 = root, max_depth = deepest leaves.
    // Reach propagates parents→children, so iterate ROOT-DOWN and launch on the
    // PARENT level. The deepest level has no children by construction, so it is
    // skipped rather than launched on.
    const auto& offsets = I.host_level_offsets;
    for (uint32_t L = 0; L < I.levels.max_depth; ++L) {
        uint32_t start = offsets[L];
        uint32_t end   = offsets[L + 1];
        uint32_t count = end - start;
        if (count == 0) continue;
        const uint32_t* d_level = I.levels.node_order + start;
        launch_propagate_reach(
            I.tree.node_types, I.tree.active_player, I.tree.num_children,
            I.state.node_offset,
            d_level, count,
            strat_src, strat_src_mode,
            I.state.reach, I.state.reach_row_oop, I.state.reach_row_ip,
            nc, players);
    }
    if (kIterHash) {
        // One buffer for both players since 2026-11-04 (layout changed, so
        // this hash is not comparable with pre-change builds; nv/reg/ss are).
        std::fprintf(stderr, "[ih] it=%d reach=%016llx\n",
                     iteration,
                     hash_dev(I.state.reach, I.state.reach_rows * nc));
    }
    };
    // Refresh only the stale side: after an alternating iteration that is the
    // player updated last (IP); after prepare or a postsolve pass, both.
    {
        const int stale = 3 & ~I.reach_fresh;
        if (stale) run_forward(stale);
        I.reach_fresh = 3;
    }
    mark("forward");

    // 3-5) Backward pass + regret/strategy_sum updates for each traverser.
    // Lambda since Impl is private and can't be accessed from a free function.
    auto run_traverser = [&](int traverser) {
        const auto& offsets = I.host_level_offsets;
        const uint32_t num_levels = I.levels.num_levels;

        // This traverser's own value region. Both passes write the same ROWS
        // with different values, so separate regions are what makes them
        // independent — and independence is what lets them share a grid.
        // Alternating updates run them in turn: one region, region 0.
        const size_t region = (I.state.value_regions > 1)
                            ? static_cast<size_t>(traverser) : 0;
        float* nv = I.state.node_values + region * I.state.value_span;

        const float* reach_opp_base = I.state.reach;
        const uint32_t* reach_row_opp = (traverser == 0) ? I.state.reach_row_ip
                                                         : I.state.reach_row_oop;
        // All terminals in a handful of launches (rank-blocker showdowns,
        // folds, equity GEMM — see run_terminal_pass). Their value depends
        // only on reach, which the forward pass has already finished, so
        // they do not need to be interleaved with the level sweep, and
        // keeping them out of it is what keeps the depth-keyed schedule
        // from paying 9-13× the launch overhead on small trees.
        run_terminal_pass(I.tree, I.matchup, I.levels, I.eqbatch, I.scbatch, I.reach,
                          I.state.value_row, reach_opp_base, reach_row_opp, nc, traverser,
                          *I.config, nv);
        mark("terminals");

        // The strategy_sum update runs inside the backward pass since
        // 2026-10-07 (aggregate_node_values_kernel, ahead of each node's
        // regret update — it must read the iteration-start strategy).
    };

    // Backward: deepest level → root, BOTH traversers in one grid. Every child
    // sits exactly one level below its parent, so a level's children are all
    // evaluated before it.
    //
    // Traverser fusion (ROADMAP §2(4)): this used to run once per traverser,
    // which made 26 of the 42 launches per iteration 13 depth levels × 2. The
    // two passes are independent — the opponent-acting branch reads no
    // strategy at all ("absorbed into reach"), regret writes are partitioned by
    // active_player, and each traverser now owns its own value region — so the
    // only thing that ever coupled them was sharing one node_values buffer.
    // Measured launch cost: the kernel averages 2.6 µs to RUN and 3.26 µs to
    // ISSUE.
    // `first` / `count`: which traversers this pass covers (0,2 = both fused
    // on one grid; t,1 = one traverser, its own value region).
    auto run_backward = [&](int first, int count) {
        const auto& offsets = I.host_level_offsets;
        const uint32_t num_levels = I.levels.num_levels;
        for (int L = static_cast<int>(num_levels) - 1; L >= 0; --L) {
            uint32_t start = offsets[L];
            uint32_t end   = offsets[L + 1];
            uint32_t count_nodes = end - start;
            if (count_nodes == 0) continue;
            const uint32_t* d_level = I.levels.node_order + start;

            launch_aggregate_node_values(
                I.tree.node_types, I.tree.active_player, I.tree.num_children,
                I.tree.children_offset, I.tree.children,
                I.tree.runout_weight,
                I.state.node_offset, I.state.value_row,
                d_level, count_nodes,
                strat_src, strat_src_mode,
                I.state.node_values
                    + ((I.state.value_regions > 1) ? static_cast<size_t>(first) : 0)
                      * I.state.value_span,
                nc, first,
                // Regret update for THIS level, fused. It used to be one sweep
                // over all N nodes after the pass, which only worked while
                // every value row stayed live; the window forces it per level,
                // and a separate launch per level cost 23% of small-tree
                // throughput. Fused it is launch-free and re-reads nothing.
                I.state.regrets, pos_disc, neg_disc,
                count,
                I.state.value_span,
                I.runout_maps.view(),
                I.state.strategy_sum,
                I.state.reach, I.state.reach_row_oop, I.state.reach_row_ip,
                strat_weight, ss_mode);
        }
    };

    // Deterministic kernel-vs-kernel self-check (env DEEPSOLVER_RB_SELFCHECK).
    // Runs the dense terminal kernel and the PRODUCTION terminal pass on the
    // SAME reach into separate buffers and reports the max divergence. Their
    // only legitimate difference is FP summation order (~ULP); a large diff
    // means a structural bug (indexing / category / per-runout slice).
    // One-shot. 2026-09-11: also covers SignedCount boards, whose production
    // pass is the signed-count GEMM + the iso fold kernel.
    static const bool kRbSelfCheck =
        (std::getenv("DEEPSOLVER_RB_SELFCHECK") != nullptr);
    if (kRbSelfCheck && iteration == 0 && I.levels.num_levels > 0 &&
        (I.matchup.rb_valid || I.matchup.signed_count_valid ||
         I.matchup.iso_fold_valid)) {
        // B3 inc 1: these mirror node_values, so they are value-row shaped.
        const size_t span = I.state.value_rows * nc;
        float* d_dense = alloc_device_zero<float>(span);
        float* d_rb    = alloc_device_zero<float>(span);
        // Under height keying level 0 held EVERY terminal, so the check swept
        // that one level. Depth keying scatters terminals across levels, so it
        // sweeps the whole node list instead — both kernels filter by node
        // type, and this is a one-shot debug path.
        const uint32_t start = 0;
        const uint32_t count = N;
        const uint32_t* d_level = I.levels.node_order + start;
        for (int trav = 0; trav < 2; ++trav) {
            const float* reach_opp = I.state.reach;
            const uint32_t* reach_row_opp = (trav == 0) ? I.state.reach_row_ip
                                                        : I.state.reach_row_oop;
            launch_terminal_level(
                I.tree.node_types, I.tree.terminal_types, I.tree.pots,
                I.tree.parent_indices, I.tree.bet_into, I.tree.matchup_idx,
                I.state.value_row, d_level, count,
                I.matchup.matchup_ev, I.matchup.matchup_valid,
                I.matchup.canonical_weights, I.matchup.num_runouts,
                reach_opp, reach_row_opp,
                (trav == 0) ? I.reach.live_ip : I.reach.live_oop,
                (trav == 0) ? I.reach.num_live_ip : I.reach.num_live_oop,
                nc, trav,
                I.config->rake_rate, I.config->rake_cap,
                I.matchup.equity, I.matchup.equity_slot, d_dense);
            // The other side is the PRODUCTION terminal pass (rank-blocker
            // showdowns + fold kernel + equity GEMM over the production
            // lists), so a drifted production launch shows up here.
            run_terminal_pass(I.tree, I.matchup, I.levels, I.eqbatch, I.scbatch, I.reach,
                              I.state.value_row, reach_opp, reach_row_opp, nc, trav,
                              *I.config, d_rb);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hd(span), hr(span);
            CUDA_CHECK(cudaMemcpy(hd.data(), d_dense, span * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hr.data(), d_rb, span * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            double max_abs = 0.0, sum_ref = 0.0, max_dense = 0.0;
            uint32_t worst_node = 0; uint16_t worst_c = 0;
            for (uint32_t k = start; k < start + count; ++k) {
                uint32_t n2 = I.host_node_order[k];
                if (static_cast<NodeType>(I.host_tree->node_types[n2]) !=
                    NodeType::TERMINAL) continue;
                for (uint16_t c = 0; c < nc; ++c) {
                    size_t idx =
                        static_cast<size_t>(I.host_value_row[n2]) * nc + c;
                    double d = std::fabs(static_cast<double>(hd[idx]) - hr[idx]);
                    sum_ref += std::fabs(static_cast<double>(hd[idx]));
                    if (d > max_abs) { max_abs = d; worst_node = n2; worst_c = c; }
                    const double ad = std::fabs(static_cast<double>(hd[idx]));
                    if (ad > max_dense) max_dense = ad;
                }
            }
            std::fprintf(stderr,
                "[RB-SELFCHECK] trav=%d nc=%u runouts=%u maxB=%u terminals=%u "
                "eq_gemm=%u sc_gemm=%u folds=%u "
                "max_abs_diff=%.6g (node=%u combo=%u dense=%.6g rb=%.6g) "
                "max_abs_diff_rel=%.3g sum|dense|=%.6g\n",
                trav, static_cast<unsigned>(nc),
                static_cast<unsigned>(I.matchup.num_runouts),
                static_cast<unsigned>(I.matchup.rb_max_bucket_count),
                static_cast<unsigned>(count),
                static_cast<unsigned>(I.eqbatch.num_terminals),
                static_cast<unsigned>(I.scbatch.num_terminals),
                static_cast<unsigned>(I.levels.num_folds), max_abs,
                static_cast<unsigned>(worst_node),
                static_cast<unsigned>(worst_c),
                static_cast<double>(
                    hd[static_cast<size_t>(I.host_value_row[worst_node]) * nc + worst_c]),
                static_cast<double>(
                    hr[static_cast<size_t>(I.host_value_row[worst_node]) * nc + worst_c]),
                // relative to the largest dense value of the pass: a lane near
                // zero is a cancellation of O(max) terms, so its own ratio
                // says nothing; a structural bug is O(1) on this scale.
                max_abs / std::max(1.0, max_dense), sum_ref);
        }
        release_device(d_dense);
        release_device(d_rb);
    }

    auto dump_traverser_hashes = [&](const char* tag) {
        // Every allocated region (2 under the fused grid, 1 when alternating).
        const size_t nvspan = I.state.value_regions * I.state.value_span;
        std::fprintf(stderr,
                     "[ih] it=%d %s nv=%016llx reg=%016llx "
                     "ss=%016llx\n",
                     iteration, tag,
                     hash_dev(I.state.node_values, nvspan),
                     hash_dev(I.state.regrets, I.state.state_stride),
                     hash_dev(I.state.strategy_sum, I.state.state_stride));
    };

    // Prologue per traverser (terminal values into its own region, then the
    // strategy_sum update that must read iteration-start regrets), then ONE
    // fused backward pass. Both strategy_sum launches stay ahead of every
    // regret write, which is the same ordering the serialized version had:
    // traverser 1's update only ever reads its own player's slots, so
    // traverser 0's regret writes never reached it.
    if (I.config->alternating_updates) {
        // 2026-09-12 alternating updates: OOP's terminals + strategy_sum +
        // backward (regret update), then the forward pass again so IP's
        // reach and values use OOP's new strategy, then IP's half.
        run_traverser(0);
        run_backward(0, 1);
        mark("backward");
        run_forward(/*players=*/1);   // only OOP's strategy changed
        mark("forward");
        run_traverser(1);
        run_backward(1, 1);
        mark("backward");
        I.reach_fresh = 1;             // IP's regrets just changed
        if (kIterHash) dump_traverser_hashes("alternating");
    } else {
        run_traverser(0);  // OOP prologue
        run_traverser(1);  // IP prologue
        run_backward(0, static_cast<int>(I.state.value_regions));
        I.reach_fresh = 0;  // both players' regrets changed
        if (kIterHash) dump_traverser_hashes("fused");
    }

    if (kPassTiming && ptimer.used > 1) {
        cudaEventSynchronize(ptimer.ev[ptimer.used - 1]);
        for (int k = 1; k < ptimer.used; ++k) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ptimer.ev[k - 1], ptimer.ev[k]);
            ptimer.total_ms[k] += ms;
        }
        if (++ptimer.iters % 10 == 0) {
            std::fprintf(stderr, "[pass-timing] %d iters:", ptimer.iters);
            double sum = 0.0;
            for (int k = 1; k < ptimer.used; ++k) sum += ptimer.total_ms[k];
            for (int k = 1; k < ptimer.used; ++k) {
                std::fprintf(stderr, " %d.%s=%.2fms(%.0f%%)", k, ptimer.name[k],
                             ptimer.total_ms[k] / ptimer.iters,
                             100.0 * ptimer.total_ms[k] / std::max(sum, 1e-9));
            }
            std::fprintf(stderr, " | %.2f ms/iter\n", sum / ptimer.iters);
        }
    }

    // 2026-09-10: no per-iteration device sync. Measured on the collapsed
    // full-menu rainbow, A/B against the synchronizing build with identical
    // outputs: 0.474 -> 0.459 ms/iter on the app's real ranges (live union
    // 261), 2.52 -> 2.50 ms at nc 1176 - a small stall, not the 10 ms a
    // first profile showed (that was another process hogging the GPU).
    // The stream keeps iterations ordered, the launch queue bounds how far
    // the host can run ahead, probes and finalize() synchronize on their
    // own, and Solver::solve() calls synchronize() after the loop so the
    // timing stays honest. cudaStreamQuery is the non-blocking way to make
    // the driver submit what is queued instead of waiting for its buffer
    // to fill; cudaErrorNotReady is its normal answer, not an error.
    {
        const cudaError_t q = cudaStreamQuery(0);
        if (q != cudaSuccess && q != cudaErrorNotReady) CUDA_CHECK(q);
        (void)cudaGetLastError();
    }
}

void GpuBackend::synchronize() {
    if (!impl_->prepared) return;
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ============================================================================
// finalize: strategy_sum → normalized strategy (on device, then download)
// ============================================================================

namespace {

// B1a inc 3: normalize_strategy_kernel is gone — finalize() normalizes the
// downloaded strategy_sum on the host (it needs the values host-side anyway)
// and the postsolve passes derive the same average on the fly via
// StrategyRow<STRAT_SRC_SUM>. Neither needs a device buffer to write into.

} // anonymous namespace

void GpuBackend::finalize() {
    if (!impl_->prepared) {
        throw std::runtime_error("GpuBackend::finalize called before prepare()");
    }
    auto& I = *impl_;
    uint16_t nc = I.iso->num_canonical;
    uint32_t N  = I.tree.num_nodes;

    // B1a inc 3: download strategy_sum and normalize on the HOST. The device
    // buffer this used to normalize into is gone, and allocating a scratch one
    // here would put the peak straight back (finalize can be called mid-loop
    // for the exploitability probe, so regrets and strategy_sum must both stay
    // live). The arithmetic below is normalize_strategy_kernel line for line —
    // same summation order over actions, same FLT_MIN threshold, same
    // multiply-by-reciprocal — so the result is bit-identical.
    //
    // 2026-10-07: streamed. The rows land straight in their per-node vectors
    // through a bounded staging buffer; the whole strategy_sum used to be
    // downloaded into one flat buffer first, so finalize briefly held two
    // full copies on the host. Slots are assigned in node order, so the
    // staging window only ever moves forward.
    strategy_.assign(N, {});
    CUDA_CHECK(cudaDeviceSynchronize());
    constexpr size_t kStagingFloats = size_t(16) << 20;   // 64 MB
    std::vector<float> staging;
    size_t win_begin = 0, win_end = 0;   // strategy_sum floats held in staging
    for (uint32_t n = 0; n < N; ++n) {
        auto nt = static_cast<NodeType>(I.host_tree->node_types[n]);
        const uint8_t na = I.host_tree->num_children[n];
        if ((nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) || na == 0) {
            continue;   // chance / terminal: no strategy, the row stays empty
        }
        const size_t src = static_cast<size_t>(I.state.host_node_offset[n]) * nc;
        const size_t len = static_cast<size_t>(na) * nc;
        if (src < win_begin || src + len > win_end) {
            win_begin = src;
            win_end = std::min(static_cast<size_t>(I.state.state_stride),
                               src + std::max(kStagingFloats, len));
            staging.resize(win_end - win_begin);
            CUDA_CHECK(cudaMemcpy(staging.data(), I.state.strategy_sum + win_begin,
                                  staging.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<float>& row = strategy_[n];
        row.assign(staging.begin() + (src - win_begin),
                   staging.begin() + (src - win_begin) + len);
        const size_t stride = nc;
        for (uint16_t combo = 0; combo < nc; ++combo) {
            float total_sum = 0.0f;
            for (int a = 0; a < na; ++a) total_sum += row[combo + a * stride];
            if (total_sum >= gpu::kGpuMinNormalSum) {
                const float inv = 1.0f / total_sum;
                for (int a = 0; a < na; ++a) {
                    row[combo + a * stride] = row[combo + a * stride] * inv;
                }
            } else {
                const float u = 1.0f / static_cast<float>(na);
                for (int a = 0; a < na; ++a) row[combo + a * stride] = u;
            }
        }
    }

    // Peak-VRAM honesty (P2 review): finalize allocates nothing device-side
    // today, but sample anyway so the high-water mark provably covers the
    // whole finalize path, not just prepare.
    impl_->sample_vram();

    // current_strategy on device now holds the averaged strategy. Mark
    // postsolve-ready so compute_combo_evs_gpu / compute_best_response_gpu
    // can reuse it without re-uploading.
    impl_->finalized = true;
}

bool GpuBackend::finalize_for_probe() {
    if (!impl_->prepared) {
        throw std::runtime_error(
            "GpuBackend::finalize_for_probe called before prepare()");
    }
    // run_postsolve_pass() normalizes strategy_sum on the device
    // (kStratSrcSum); the host strategy that finalize() downloads and
    // normalizes is only needed by CPU consumers. Marking the state
    // postsolve-ready is the whole job.
    impl_->finalized = true;
    return true;
}

// ============================================================================
// GPU postsolve: per-combo EV and best response at root.
//
// Reuses the device buffers populated by iterate()+finalize(): tree, matchup
// tables, root reach, averaged strategy (in current_strategy). One forward
// reach pass + one bottom-up value pass per call. No host↔device copies
// except the final root-vector download.
// ============================================================================

std::vector<float> GpuBackend::Impl::run_postsolve_pass(int traverser, bool best_response) {
    if (!prepared || !finalized) return {};
    if (traverser != 0 && traverser != 1) return {};

    // Serialize against any other concurrent postsolve pass — the
    // reach/value/action scratch buffers are shared across passes.
    std::lock_guard<std::mutex> lock(postsolve_mutex);

    using namespace deepsolver::gpu;
    uint16_t nc = iso->num_canonical;

    // 1) Reset per-node reach scratch by seeding the root from the upload.
    //    All subsequent levels are written by propagate_reach_forward_kernel.
    CUDA_CHECK(cudaMemcpy(state.reach + static_cast<size_t>(state.reach_root_oop) * nc,
                          reach.oop_reach,
                          static_cast<size_t>(nc) * sizeof(float),
                          cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(state.reach + static_cast<size_t>(state.reach_root_ip) * nc,
                          reach.ip_reach,
                          static_cast<size_t>(nc) * sizeof(float),
                          cudaMemcpyDeviceToDevice));

    // B1a inc 3: the averaged strategy is normalized out of strategy_sum on
    // the fly — same arithmetic normalize_strategy_kernel used to write into
    // current_strategy, minus the buffer. Node locks make no difference here:
    // finalize never re-applied them either (they are already baked into
    // strategy_sum by the iterations that ran under them).
    const int    ps_src_mode = kStratSrcSum;
    const float* ps_src      = state.strategy_sum;

    // 2) Forward reach propagation, root → leaves, using averaged strategy.
    //    The kernel only multiplies the acting player's reach by their
    //    strategy, so opponent-of-traverser reach absorbs the population
    //    strategy correctly for both EV and BR variants.
    const auto& offsets = host_level_offsets;
    for (uint32_t L = 0; L < levels.max_depth; ++L) {
        uint32_t start = offsets[L];
        uint32_t end   = offsets[L + 1];
        uint32_t count = end - start;
        if (count == 0) continue;
        const uint32_t* d_level = levels.node_order + start;
        launch_propagate_reach(
            tree.node_types, tree.active_player, tree.num_children,
            state.node_offset,
            d_level, count,
            ps_src, ps_src_mode,
            state.reach, state.reach_row_oop, state.reach_row_ip,
            nc, /*players=*/3);
    }
    // The CFR loop's reach rows are gone (averaged-strategy reach now).
    reach_fresh = 0;

    // 3) Terminals in ONE launch (their value depends only on reach, which the
    //    forward pass above has already finished), then the backward value
    //    pass deepest level → root, where aggregate gathers children's
    //    node_values directly (sum-mode for EV, max-at-traverser for BR).
    const float* reach_opp_base = state.reach;
    const uint32_t* reach_row_opp = (traverser == 0) ? state.reach_row_ip
                                                     : state.reach_row_oop;
    run_terminal_pass(tree, matchup, levels, eqbatch, scbatch, reach, state.value_row,
                      reach_opp_base, reach_row_opp, nc, traverser, *config, state.node_values);

    const uint32_t num_levels = levels.num_levels;
    for (int L = static_cast<int>(num_levels) - 1; L >= 0; --L) {
        uint32_t start = offsets[L];
        uint32_t end   = offsets[L + 1];
        uint32_t count = end - start;
        if (count == 0) continue;
        const uint32_t* d_level = levels.node_order + start;

        if (best_response) {
            launch_aggregate_node_values_br(
                tree.node_types, tree.active_player, tree.num_children,
                tree.children_offset, tree.children,
                tree.runout_weight,
                state.node_offset, state.value_row,
                d_level, count,
                ps_src, ps_src_mode,
                state.node_values,
                nc, traverser, runout_maps.view());
        } else {
            launch_aggregate_node_values(
                tree.node_types, tree.active_player, tree.num_children,
                tree.children_offset, tree.children,
                tree.runout_weight,
                state.node_offset, state.value_row,
                d_level, count,
                ps_src, ps_src_mode,
                state.node_values,
                nc, traverser,
                /*regrets=*/nullptr, 0.0f, 0.0f, 1, 0, runout_maps.view());
        }
    }

    // 4) Download root node_values → host. B3 inc 1: the root is node 0 but
    //    its row is wherever value_row puts it (depth 0, non-terminal, so the
    //    first slot of the even-parity window), NOT the start of the buffer.
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> root_values(nc, 0.0f);
    const size_t root_row = host_value_row.empty()
        ? 0u : static_cast<size_t>(host_value_row[0]);
    CUDA_CHECK(cudaMemcpy(root_values.data(),
                          state.node_values + root_row * nc,
                          static_cast<size_t>(nc) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    // Peak-VRAM honesty (P2 review): cover the postsolve path in the
    // high-water mark, not just prepare.
    sample_vram();
    return root_values;
}

std::vector<float> GpuBackend::compute_combo_evs_gpu(int perspective) {
    if (!impl_->prepared || !impl_->finalized) return {};
    if (perspective != 0 && perspective != 1) return {};
    return impl_->run_postsolve_pass(perspective, /*best_response=*/false);
}

std::vector<float> GpuBackend::compute_best_response_gpu(int player) {
    if (!impl_->prepared || !impl_->finalized) return {};
    if (player != 0 && player != 1) return {};
    return impl_->run_postsolve_pass(player, /*best_response=*/true);
}

} // namespace deepsolver
