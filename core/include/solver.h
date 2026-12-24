/**
 * @file solver.h
 * @brief Host-side solver orchestrator.
 *
 * The Solver class:
 *   1. Builds the game tree and computes suit isomorphism
 *   2. Precomputes the showdown matchup matrix
 *   3. Initializes per-combo reach probabilities
 *   4. Resolves node locks
 *   5. Delegates DCFR iteration to an ISolverBackend (CPU or GPU)
 *   6. Runs post-solve CPU passes: per-combo EV and exploitability (BR)
 *   7. Extracts and returns results
 *
 * The backend surface is intentionally small — only the DCFR iteration
 * hot path goes through it. EV and BR post-passes are always CPU-side
 * (cheap compared to hundreds of iterations).
 */

#pragma once

#include "types.h"
#include "card.h"
#include "hand_evaluator.h"
#include "game_tree_builder.h"
#include "isomorphism.h"
#include "solver_backend.h"
#include "street_backend.h"
#include "cpu_backend.h"
#include "cpu_backend_levelized.h"
#include "showdown_rank_blocker.h"
#include "fold_blocker.h"
#include "terminal_plan.h"
#include "gpu_value_layout.h"

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

namespace deepsolver {

// ============================================================================
// Progress callback
// ============================================================================

using ProgressCallback = std::function<void(int iteration, float exploitability, float elapsed_ms)>;

namespace detail {

inline uint32_t effective_postsolve_threads(uint32_t requested) {
    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 2;
    uint32_t limit = (requested == 0) ? hw : requested;
    return std::max<uint32_t>(1, std::min<uint32_t>(limit, hw));
}

class PostsolveThreadPool {
public:
    explicit PostsolveThreadPool(uint32_t thread_count) {
        thread_count = std::max<uint32_t>(1, thread_count);
        workers_.reserve(thread_count);
        for (uint32_t i = 0; i < thread_count; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~PostsolveThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    PostsolveThreadPool(const PostsolveThreadPool&) = delete;
    PostsolveThreadPool& operator=(const PostsolveThreadPool&) = delete;

    uint32_t thread_count() const {
        return static_cast<uint32_t>(workers_.size());
    }

    template <typename F>
    auto enqueue(F&& f) -> std::future<std::invoke_result_t<F>> {
        using ReturnT = std::invoke_result_t<F>;
        auto task = std::make_shared<std::packaged_task<ReturnT()>>(std::forward<F>(f));
        auto fut = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_) throw std::runtime_error("postsolve thread pool is stopping");
            tasks_.emplace([task]() { (*task)(); });
        }
        cv_.notify_one();
        return fut;
    }

private:
    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&]() { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            task();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::queue<std::function<void()>> tasks_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
};

inline PostsolveThreadPool& postsolve_pool() {
    static PostsolveThreadPool pool(effective_postsolve_threads(0));
    return pool;
}

template <typename Fn>
inline void postsolve_parallel_for(
    uint32_t total,
    bool enabled,
    uint32_t requested_threads,
    Fn&& fn)
{
    if (!enabled || total < 32) {
        for (uint32_t i = 0; i < total; ++i) fn(i);
        return;
    }

    auto& pool = postsolve_pool();
    uint32_t threads = effective_postsolve_threads(requested_threads);
    threads = std::min<uint32_t>(threads, pool.thread_count());
    threads = std::min<uint32_t>(threads, total);
    if (threads <= 1) {
        for (uint32_t i = 0; i < total; ++i) fn(i);
        return;
    }

    uint32_t chunk = (total + threads - 1) / threads;
    std::vector<std::future<void>> futures;
    futures.reserve(threads);
    for (uint32_t begin = 0; begin < total; begin += chunk) {
        uint32_t end = std::min<uint32_t>(total, begin + chunk);
        futures.emplace_back(pool.enqueue([begin, end, &fn]() {
            for (uint32_t i = begin; i < end; ++i) fn(i);
        }));
    }
    for (auto& fut : futures) fut.get();
}

} // namespace detail

// AUTO backend size heuristic. Tuned 2026-06-26 after the rank-blocker GPU
// port (eval_kernel.cu) flipped the GPU from "slower at every size" to winning
// on flop/turn. Measured end-to-end wall clock on an RTX 5090 (each solve is a
// fresh process, so the GPU pays its full fixed cost every time):
//
//   board  nodes  GPU prepare  GPU/iter  CPU/iter   verdict
//   river   33      128 ms      0.33 ms   0.16 ms   CPU 3.6× (GPU never wins)
//   flop    549     129 ms      0.58 ms   1.04 ms   GPU above ~280 iters
//   turn   3633     188 ms      1.04 ms   8.86 ms   GPU above ~20 iters
//
// The GPU carries a ~130 ms fixed prepare cost (CUDA context init + tree /
// matchup upload) that the CPU does not. It only pays off when there is enough
// total work — wide enough trees AND enough iterations — to amortize it. A
// single `nodes × iterations` work estimate captures both axes; a hard
// node floor catches tiny single-street (river) trees, where the GPU is slower
// even per-iter so no iteration count rescues it.
constexpr uint32_t kGpuAutoMinNodes = 256;        // below this → CPU (rivers, tiny spots)
constexpr uint64_t kGpuAutoMinWork  = 150000;     // nodes × iters to amortize ~130ms prepare
// 2026-12-24: nodes × live combos × iterations (200 at most: a targeted solve
// rarely needs more) from which --gpu-kernel auto takes the street kernel.
// Whole solves to 0.5% on the RTX 5090, classic / street / street the first
// time (its kernels are compiled, then cached): 3.5e9 0.7 / 0.9 / 1.5 s, 7.2e9
// 1.4 / 1.0 / 2.0 s, 1.1e10 1.4 / 1.1 / 1.8 s, 1.9e10 2.5 / 1.2 / 2.5 s, 4.3e10
// 5.6 / 1.6 / 3.2 s, 3.0e11 44 / 5.2 / 8.5 s.
constexpr double kStreetAutoMinWork = 1e10;
// Compiling takes 1-5 s for menus with one or two sizes, half a minute for
// many. So auto also asks that the solve would take the classic kernel (this
// much work per second) at least half as long. Where that kernel cannot hold
// the enumerated tree there is only the upper limit.
constexpr double kClassicWorkPerSecond    = 1.3e10;
constexpr double kStreetMaxCompileSeconds = 120.0;

/// Node-count form: the projected ① gate (Solver::project_enumerated_tree)
/// asks this before the enumerated tree exists.
inline bool should_auto_select_gpu(
    const SolverConfig& config,
    uint64_t total_nodes,
    size_t matchup_table_count)
{
    if (!GPU_BACKEND_FUNCTIONAL || !has_cuda_gpu()) return false;

    (void)matchup_table_count;  // runout count is already reflected in total_nodes

    // Estimate-only / diagnostic calls: GPU upload would be pure fixed overhead.
    if (config.max_iterations <= 0) return false;

    // Tiny trees (single-street river spots ~33 nodes): the GPU is slower even
    // per-iteration here and the prepare cost dwarfs the whole solve. No
    // iteration count makes GPU win, so floor it to CPU.
    if (total_nodes < kGpuAutoMinNodes) return false;

    // Otherwise GPU wins once nodes × iterations clears the fixed prepare cost.
    const uint64_t work =
        total_nodes * static_cast<uint64_t>(config.max_iterations);
    return work >= kGpuAutoMinWork;
}

inline bool should_auto_select_gpu(
    const SolverConfig& config,
    const FlatGameTree& tree,
    size_t matchup_table_count)
{
    return should_auto_select_gpu(
        config, static_cast<uint64_t>(tree.total_nodes), matchup_table_count);
}

// PR-4: both of these now DELEGATE to the shared terminal plan — they are
// kept as call-site conveniences, but the decision lives in terminal_plan.h
// so builder, gates, estimators, precompute and backends cannot disagree.
inline bool should_build_signed_showdown_coeff(
    const SolverConfig& config,
    const IsomorphismMapping& iso)
{
    return plan_terminal_representation(config, iso).representation
        == TerminalRepresentation::SignedCount;
}

inline uint64_t matchup_bytes_per_cell(
    const SolverConfig& config,
    const IsomorphismMapping& iso)
{
    return plan_terminal_representation(config, iso).host_bytes_per_cell;
}

// ============================================================================
// Solver (orchestrator)
// ============================================================================

class Solver {
public:
    explicit Solver(const SolverConfig& config,
                    BackendType backend_type = BackendType::AUTO);
    ~Solver() = default;

    /// Run the full solve. Returns final result.
    SolverResult solve(ProgressCallback progress_cb = nullptr);

    /// v1.2.2: estimate solve cost without actually running iterations.
    /// Builds the game tree + iso enumeration (fast — milliseconds), computes
    /// SolveFootprintEstimate (memory) + ops_per_iter (time), then returns
    /// without ever allocating matchup tables or per-iter regret state.
    /// The returned SolveResources has all fields populated for the UI to
    /// show "ETA: X minutes, Y MB host RAM, Z MB GPU VRAM" as a pre-solve
    /// preview. Cheap enough to call on every solve request before the
    /// actual solve fires (tree build is the only non-trivial cost; on
    /// monotone iso-engaged spots ~100ms, on rainbow ~10ms).
    SolveResources estimate_only();

    /// Analyze a specific target combo after solve()
    /// One combo's strategy and conditional EV at `node_idx` (the root by
    /// default). 2026-10-06 audit: --target used to report the ROOT for any
    /// --history.
    ComboAnalysis analyze_combo(const std::string& combo_str,
                                uint32_t node_idx = 0) const;

    uint32_t tree_node_count() const { return tree_.total_nodes; }
    /// Read-only view of the built game tree. Exposed for diagnostic tools
    /// that need terminal-by-matchup_idx histograms (Phase 2 batching ROI).
    const FlatGameTree& tree() const { return tree_; }
    /// The node a history string names, or kInvalidNode when any step does
    /// not match (2026-10-06 audit: an unmatched step used to return the
    /// deepest node reached so far — a lock for "Check,Raise_100" landed on
    /// the "Check" node, and an unknown label silently meant Check).
    /// `stop_at_final_chance`: a history whose last action ends a street,
    /// with no "#card" on it, names the CHANCE node itself (the UI then
    /// offers the runout cards) instead of the lex-min runout's first node.
    ///
    /// `view` (2026-10-07): when given, a runout card that is not its orbit's
    /// representative ("#2s" where the 2c child stands for 2c and 2s) is
    /// accepted: the history lands on the representative's node and `*view`
    /// receives the suit permutation that maps that node's world onto the
    /// dealt cards' (identity when every card named was a representative).
    /// Without it such a card is invalid - locks and --history stay strict.
    using SuitPerm = std::array<uint8_t, 4>;
    uint32_t navigate_to_node(const std::string& history,
                              bool stop_at_final_chance = false,
                              SuitPerm* view = nullptr) const;
    static constexpr uint32_t kInvalidNode = UINT32_MAX;
    std::vector<std::pair<std::string, float>> extract_global_strategy_at(uint32_t node_idx) const;
    std::vector<std::string> get_action_labels_at(uint32_t node_idx) const;

    /// Per-grid-label strategy (e.g. "AA" → {"Check": 0.62, "Bet_33": 0.38}).
    /// Aggregates all canonical combos that share a grid label, weighted by the
    /// acting player's reach so hands outside the range (weight 0) are ignored.
    /// Each action frequency is in [0, 1] (NOT a percentage, matching the UI's
    /// ComboStrategy = Record<string, number> contract).
    std::vector<std::pair<std::string,
        std::vector<std::pair<std::string, float>>>>
        extract_combo_strategies_at(uint32_t node_idx) const;

    /// Extract the opponent's (non-acting player's) range at a given decision
    /// node, computed as reach probability propagated from root through the
    /// path taken to reach node_idx.
    /// Returns list of (grid_label, weight) pairs where weight is the max
    /// reach across the label's canonical slots, normalized to the largest
    /// label weight at this node (so the heaviest label = 1.0).
    /// Also returns who the "opponent" is so the UI can label it.
    struct OpponentRangeResult {
        std::string opponent;  // "OOP" or "IP"
        std::vector<std::pair<std::string, float>> labels;  // sorted by weight desc
    };
    OpponentRangeResult extract_opponent_range_at(uint32_t node_idx) const;

    /// Which player is acting at this node ("OOP" | "IP" | "" if not a
    /// player-decision node).
    std::string acting_player_at(uint32_t node_idx) const;

    /// One canonical runout representative for the runout-selector UI.
    struct RunoutOption {
        uint8_t card;     // 0..51 (rank * 4 + suit)
        uint8_t weight;   // orbit size (sum across reps = undealt card count)
    };

    /// 2026-10-06 (engine-driven navigation): everything the UI needs to
    /// render a node, so it never re-derives the betting tree itself (it used
    /// to — one shared stack for both players, its own raise formula, a Deal
    /// step that counted as a check — and showed other nodes than the ones
    /// solved).
    struct NodeAction {
        std::string label;
        ActionType  type = ActionType::CHECK;
        float amount   = 0.0f;   ///< chips this action puts in
        float raise_to = 0.0f;   ///< the actor's street total afterwards
        NodeType next  = NodeType::TERMINAL;   ///< what the action leads to
    };
    struct NodeInfo {
        NodeType type = NodeType::TERMINAL;
        uint8_t  street = 0;                     ///< 0 flop, 1 turn, 2 river
        float    pot = 0.0f;
        float    stack_oop = 0.0f;               ///< chips behind
        float    stack_ip  = 0.0f;
        float    to_call = 0.0f;
        TerminalType terminal = TerminalType::SHOWDOWN;
        std::vector<NodeAction> actions;         ///< player nodes
        std::vector<RunoutOption> runouts;       ///< chance nodes; empty when collapsed
        std::vector<uint8_t> board;              ///< board cards at this node
    };
    NodeInfo node_info(uint32_t node_idx) const;
    /// The same for any flat tree (the decomposition trunk too): `labels`
    /// are the node's action labels, `board` the cards on the board there.
    static NodeInfo node_info_of(const FlatGameTree& t, uint32_t node_idx,
                                 const std::vector<std::string>& labels, CardMask board);
    /// Per-grid-label conditional EVs of the acting player at a player node,
    /// from a traversal of that node's subtree alone.
    std::vector<std::pair<std::string, float>> node_combo_evs(uint32_t node_idx) const;
    /// Per-combo weights both players hold at a node: the root weight times
    /// that player's own action probabilities along the path, 0 for combos
    /// the board at the node blocks. The ranges a later-street re-solve
    /// starts from.
    std::array<std::array<float, NUM_COMBOS>, 2> combo_ranges_at(uint32_t node_idx) const;
    /// The last bettor/raiser of the street that `node_idx` sits on (for a
    /// chance node: the street that just ended): 0 OOP, 1 IP, 2 none.
    uint8_t street_aggressor_at(uint32_t node_idx) const;
    /// Frees the CFR backend (CPU state / GPU VRAM) once the host strategy is
    /// final. A --serve session keeps only what node queries read — for a
    /// strategy that views the backend's sums, those sums.
    void release_backend() {
        if (backend_) backend_->release_into(strategy_);
        backend_.reset();
    }
    /// Drops the backend of a solve that threw: a backend that prepared
    /// fully before the failure would otherwise hold its CPU state / VRAM
    /// through the decomposed fallback. Nothing is read back from it.
    void discard_backend() { backend_.reset(); }

    /// One node entry in the cached strategy tree. Mirrors the per-node
    /// fields of SolverResult so the frontend can render a node from this
    /// alone, no extra solve required.
    struct StrategyTreeEntry {
        std::string acting;                                  // "OOP" | "IP"
        std::vector<std::string> action_labels;
        std::vector<std::pair<std::string, float>> global_strategy;
        // Per-grid-label only (not per-specific-combo); keeps cache size
        // manageable. If the UI needs per-variant strategy at some node it
        // can still trigger an explicit solve.
        std::vector<std::pair<std::string,
            std::vector<std::pair<std::string, float>>>> combo_strategies;
        std::string opponent_side;                           // "OOP" | "IP"
        std::vector<std::pair<std::string, float>> opponent_range;

        // Per-grid-label EV (in chips, from acting player's perspective)
        // at THIS node. Aggregated across canonical slots weighted by reach.
        // Empty for terminal/chance fallthrough nodes.
        std::vector<std::pair<std::string, float>> combo_evs;

        // Path B (per-runout cache):
        // Cumulative cards dealt from root to this node via the path's
        // chance-skip jumps. Empty if no chance preceded this node. Lets the
        // UI display "Strategies for runout: 2♣" instead of silently showing
        // lex-min canonical's strategies.
        std::vector<uint8_t> dealt_cards;
        // If the IMMEDIATE PRIOR chance (the chance step that produced this
        // sub-tree's root) had multiple canonical runouts, list them all so
        // the UI can render a runout picker. Empty means no choice was
        // available (rainbow degraded, terminal, or no chance preceded).
        // The currently-selected runout is the LAST entry of `dealt_cards`.
        std::vector<RunoutOption> runout_options;
        /// 2026-10-06: pot, stacks, to-call and per-action amounts.
        NodeInfo info;
    };

    /// DFS the solved tree from root, keyed by player-action history (the
    /// same string format `navigate_to_node` accepts). Auto-skips CHANCE to
    /// first child (lex-min canonical runout) so paths only contain player
    /// actions, matching what the UI sends back. Limited to
    /// `max_player_depth` consecutive player decisions to bound output size.
    ///
    /// **CACHE-HONESTY CAVEAT**: when iso enumeration is engaged (typically
    /// monotone/two-tone/3-of-suit boards), the chance auto-skip lands on
    /// the SMALLEST canonical card (e.g. 2♣ over 2♦ over 2♥ over 2♠). The
    /// strategies cached for any post-chance node are therefore the
    /// strategies on THAT specific runout, not an average over the orbit.
    /// On rainbow boards (single-child fallback) the cached strategies use
    /// the root board (no per-runout equity) — the same as before Phase 2.
    /// UI consumers that show a board image with the cached strategies must
    /// either (a) display the actual lex-min runout cards, or (b) trigger a
    /// fresh solve when the user wants strategies for a specific runout.
    ///
    /// Phase 3 (10-point plan) — `StrategyTreeEvMode` controls how much memory
    /// the EV cache spends. `VISIBLE` (recommended default) only computes EVs
    /// for the nodes actually emitted in the strategy tree, instead of every
    /// inner node. `NONE` skips EV computation entirely. `FULL` is the legacy
    /// behavior — caches every visited node × 2 perspectives, which can blow
    /// host RAM on deep multi-bet trees (this is the `solver.h:1739-1745` flag
    /// the maturity plan called out).
    enum class StrategyTreeEvMode : uint8_t {
        NONE    = 0, ///< Don't compute combo EVs. Smallest response.
        VISIBLE = 1, ///< Compute EVs only for emitted nodes (default).
        FULL    = 2, ///< Cache every visited node (legacy behavior).
    };

    /// Sprint 1 (market-beating plan): `max_nodes` caps the emitted set.
    /// 0 = use `config.memory_budget.strategy_tree_max_nodes`. When the cap
    /// is hit, the walker returns without descending deeper into the
    /// remaining branches and `*out_truncated` (if non-null) is set to true
    /// so the caller can surface the truncation in the response payload.
    /// `initial_chance_levels_seen` lets a caller treat the first chance the
    /// walk encounters as if earlier chance levels were already consumed.
    /// Decomposition uses this (=1) when building a turn subgame's tree so the
    /// subgame's river is auto-skipped to lex-min (a "subsequent" chance)
    /// instead of enumerated — matching the full-game contract where only the
    /// FIRST chance (the turn, dealt by the trunk) is enumerated. Default 0 =
    /// existing behavior (the first chance is enumerated).
    /// `first_street_chances` (2026-10-07, presolve packs): when non-null the
    /// walk stops at the first chance of every line — only the root street's
    /// decisions are emitted — and each (path, chance node) it stopped at is
    /// appended.
    std::map<std::string, StrategyTreeEntry>
        build_strategy_tree(int max_player_depth = 8,
                            StrategyTreeEvMode ev_mode = StrategyTreeEvMode::VISIBLE,
                            uint32_t max_nodes = 0,
                            bool* out_truncated = nullptr,
                            int initial_chance_levels_seen = 0,
                            std::vector<std::pair<std::string, uint32_t>>*
                                first_street_chances = nullptr) const;

    /// Backward-compat overload — `include_combo_evs=true` ⇒ VISIBLE,
    /// `false` ⇒ NONE. Existing call sites keep working.
    std::map<std::string, StrategyTreeEntry>
        build_strategy_tree(int max_player_depth, bool include_combo_evs) const {
        return build_strategy_tree(max_player_depth,
            include_combo_evs ? StrategyTreeEvMode::VISIBLE
                              : StrategyTreeEvMode::NONE);
    }

    /// Name of the active backend (for logging / UI indicator)
    const char* backend_name() const { return backend_ ? backend_->name() : "none"; }

    /// Host-RAM footprint of the cached matchup tables (the dominant, reusable
    /// precompute). Used by decomposition Stage 3.5 to size a host cache of
    /// per-leaf precompute (which is kept across GPU eviction so re-solves skip
    /// the CPU matchup precompute, the rainbow bottleneck). Sums the per-runout
    /// tables + the legacy base tables; the tree/iso are comparatively small.
    uint64_t matchup_host_bytes() const {
        uint64_t b = 0;
        auto add_vv_f = [&](const std::vector<std::vector<float>>& vv) {
            for (const auto& v : vv) b += v.size() * sizeof(float); };
        auto add_vv_u8 = [&](const std::vector<std::vector<uint8_t>>& vv) {
            for (const auto& v : vv) b += v.size(); };
        auto add_vv_i8 = [&](const std::vector<std::vector<int8_t>>& vv) {
            for (const auto& v : vv) b += v.size(); };
        auto add_vv_u16 = [&](const std::vector<std::vector<uint16_t>>& vv) {
            for (const auto& v : vv) b += v.size() * sizeof(uint16_t); };
        add_vv_f(matchup_ev_per_runout_);
        add_vv_f(matchup_ev_valid_per_runout_);
        add_vv_f(matchup_valid_per_runout_);
        add_vv_u8(matchup_category_per_runout_);
        add_vv_f(matchup_showdown_coeff_per_runout_);
        add_vv_i8(matchup_showdown_count_per_runout_);
        add_vv_u16(matchup_original_ranks_per_runout_);
        b += matchup_ev_.size() * sizeof(float);
        b += matchup_valid_.size() * sizeof(float);
        b += matchup_category_.size();
        b += matchup_showdown_coeff_.size() * sizeof(float);
        b += matchup_showdown_count_.size();
        b += matchup_original_ranks_.size() * sizeof(uint16_t);
        return b;
    }

    /// Streaming/subgame decomposition (opt-in): force solve() to use an
    /// externally-provided isomorphism instead of computing one from this
    /// solver's board. Used so a turn subgame can be solved in the PARENT
    /// flop's canonical space — exactly mirroring how the monolithic tree
    /// keeps a single (flop) iso across all per-runout boards. The pointer is
    /// borrowed; the caller must keep it alive across solve(). nullptr (the
    /// default) restores the normal "compute iso from my own board" behavior.
    void set_forced_iso(const IsomorphismMapping* iso) { forced_iso_ = iso; }

    /// Install a peak-RSS probe (bytes) for per-phase host-memory telemetry.
    /// The CLI passes its OS-specific query; unset ⇒ phase RSS fields stay 0.
    void set_rss_probe(std::function<uint64_t()> probe) {
        rss_probe_ = std::move(probe);
    }

    /// Post-solve per-combo counterfactual root value for `perspective`
    /// (0 = OOP, 1 = IP), seeded with this solve's entering reach. This is the
    /// raw "EV-out-of-subgame" primitive the decomposition feeds back into the
    /// trunk (same convention a terminal returns: opponent reach folded in,
    /// own reach not). Length = num_canonical. Empty if not yet solved.
    std::vector<float> root_values(int perspective) const {
        if (!solved_ || strategy_.empty()) return {};
        auto r_oop = oop_reach_;
        auto r_ip  = ip_reach_;
        return cpu_ev_traverse(0, perspective, r_oop, r_ip);
    }

    /// Post-solve per-combo best-response value at the root for `player`
    /// (0 = OOP, 1 = IP), against this solve's fixed strategy and entering
    /// reach. The decomposition uses this as the subgame's contribution when
    /// best-responding over the trunk to measure full-game exploitability —
    /// root EV alone is insufficient (a zero-sum game's value is identical for
    /// every equilibrium, so matching values doesn't prove low exploitability).
    /// Length = num_canonical. Empty if not yet solved.
    std::vector<float> root_br_values(int player) const {
        if (!solved_ || strategy_.empty()) return {};
        auto r_oop = oop_reach_;
        auto r_ip  = ip_reach_;
        return cpu_best_response_traverse(0, player, r_oop, r_ip);
    }

    /// Streaming/subgame decomposition (opt-in): replace the entering ranges
    /// without rebuilding. Pair with resolve() to re-solve the SAME board
    /// (tree + matchup tables cached) against new ranges — the per-outer-iter
    /// fast path that skips the dominant precompute cost.
    void set_ranges(const std::array<float, NUM_COMBOS>& oop,
                    const std::array<float, NUM_COMBOS>& ip) {
        config_.oop_range_weights = oop;
        config_.ip_range_weights  = ip;
        config_.has_custom_ranges = true;
    }

    /// Re-solve reusing the cached tree / iso / matchup tables / backend from a
    /// prior solve() (model-B from-scratch CFR with the current ranges). Falls
    /// back to a full solve() if called before any solve(). CPU-only path; used
    /// by solver_decomposed.h. ~O(precompute) cheaper than solve() because the
    /// tree build and matchup precompute are skipped.
    void resolve() {
        if (!backend_ || tree_.total_nodes == 0 ||
            !ranges_fit_index_space()) { solve(); return; }
        initialize_reach_probs();
        ensure_host_dense_for_current_reach();
        if (!config_.node_locks.empty()) resolve_node_locks();
        SolverContext ctx = make_context();
        strategy_ = {};   // may view the state prepare() replaces
        backend_->prepare(ctx);
        const int iters = std::max(1, config_.max_iterations);
        for (int t = 0; t < iters; ++t) backend_->iterate(t);
        backend_->finalize();
        strategy_ = backend_->take_final_strategy();
        apply_node_locks();
        solved_ = true;
    }

    /// Like resolve(), but for re-solving the SAME board with new ranges across
    /// many outer iterations: keeps board-fixed device data resident (GPU tree +
    /// matchup + level schedule) via reprepare_keep_board(), skipping the
    /// dominant matchup re-upload. Bit-identical to resolve() for the same
    /// board. Used by the decomposition pinned-leaf fast path (Stage 3.5).
    void resolve_keep_board() {
        if (!backend_ || tree_.total_nodes == 0 ||
            !ranges_fit_index_space()) { solve(); return; }
        initialize_reach_probs();
        ensure_host_dense_for_current_reach();
        if (!config_.node_locks.empty()) resolve_node_locks();
        SolverContext ctx = make_context();
        strategy_ = {};
        backend_->reprepare_keep_board(ctx);
        const int iters = std::max(1, config_.max_iterations);
        for (int t = 0; t < iters; ++t) backend_->iterate(t);
        backend_->finalize();
        strategy_ = backend_->take_final_strategy();
        apply_node_locks();
        solved_ = true;
    }

    /// Re-solve the SAME board CONTINUING the prior CFR run: regrets and
    /// strategy_sum are kept, and iterations are indexed from `iter_offset`
    /// so the DCFR discount schedule carries on rather than restarting.
    ///
    /// Used by the runout decomposition's warm-start: without this, every
    /// outer sweep restarts each turn subgame from zero regrets, capping the
    /// subgame at `max_iterations` of depth no matter how many sweeps run.
    /// Pass `iter_offset = sweep_index * max_iterations` for a continuous
    /// schedule. Backends that can't keep state fall back to a cold restart
    /// (still correct — just no warm-start benefit); check
    /// `backend_supports_warm_start()` to know which happened.
    void resolve_keep_state(int iter_offset) {
        if (!backend_ || tree_.total_nodes == 0 ||
            !ranges_fit_index_space()) { solve(); return; }
        initialize_reach_probs();
        ensure_host_dense_for_current_reach();
        if (!config_.node_locks.empty()) resolve_node_locks();
        SolverContext ctx = make_context();
        strategy_ = {};
        backend_->reprepare_keep_state(ctx);
        const int iters = std::max(1, config_.max_iterations);
        for (int t = 0; t < iters; ++t) backend_->iterate(iter_offset + t);
        backend_->finalize();
        strategy_ = backend_->take_final_strategy();
        apply_node_locks();
        solved_ = true;
    }

    bool backend_supports_warm_start() const {
        return backend_ && backend_->supports_warm_start();
    }

    /// 2026-10-06 audit: a re-solve with new ranges can engage the CPU
    /// backends' narrow-range terminal kernels, which have no blocker route,
    /// so the dense tables the first solve skipped (its ranges were wide) are
    /// needed now. Without this the decomposition's second CPU sweep died in
    /// prepare() ("dense matchup tables were not materialized but traverser
    /// OOP routes terminals through the dense kernels").
    void ensure_host_dense_for_current_reach() {
        if (matchup_dense_materialized_ || !backend_ ||
            std::strncmp(backend_->name(), "CPU", 3) != 0) return;
        if (!host_dense_matchup_required(terminal_plan_, iso_,
                                         oop_reach_, ip_reach_)) return;
        precompute_matchups(/*force_dense=*/true);
        build_equity_tables();
    }

private:
    SolverConfig config_;
    BackendType  backend_type_;
    /// Set by the constructor when an explicit GPU request found no usable
    /// CUDA device and the solve was moved to the CPU (fallback_reason).
    std::string  gpu_downgrade_reason_;
    FlatGameTree tree_;
    IsomorphismMapping iso_;
    /// Built from tree_ + iso_ whenever either changes (build_runout_maps()).
    RunoutClassMaps runout_maps_;
    /// Borrowed override for iso_ (see set_forced_iso). nullptr ⇒ compute it.
    const IsomorphismMapping* forced_iso_ = nullptr;
    bool solved_ = false;
    /// 2026-10-08: this solve keeps its CFR state in 16 bits — the resolved
    /// SolverConfig::state_precision (fit_enumerated / the host hard gate).
    bool state_q16_ = false;
    /// 2026-10-15: --backend auto sent this enumerated flop to the CPU: it
    /// fits the host there but not the GPU (fit_enumerated_auto). The backend
    /// resolution follows it; the reason becomes fallback_reason.
    bool auto_cpu_exact_ = false;
    std::string auto_cpu_exact_reason_;
    /// 2026-12-24: this solve runs on the street kernel (street_backend.h);
    /// else why not (resources.gpu_kernel_reason). See plan_street().
    bool street_ = false;
    std::string street_reject_;
    int actual_iterations_run_ = 0;
    /// T0/0b: exploitability-probe samples for the current solve. Filled only
    /// when config_.record_convergence is set; moved into the result and
    /// cleared at the start of every solve (decomposition re-solves reuse
    /// the same Solver).
    std::vector<ConvergenceProbe> convergence_probes_;

    /// Optional peak-RSS probe installed by the CLI (P1-1 phase-lifetime
    /// telemetry). Lives here as a callback so this header never includes
    /// windows.h/psapi. Unset ⇒ the per-phase RSS fields stay 0.
    std::function<uint64_t()> rss_probe_;
    uint64_t rss_after_prepare_bytes_    = 0;
    uint64_t rss_after_iterations_bytes_ = 0;
    uint64_t rss_after_finalize_bytes_   = 0;

    // Final results (populated after solve)
    FinalStrategy strategy_;
    std::vector<float> ev_;
    float exploitability_pct_ = 0.0f;

    // Precomputed (shared between backend and post-solve passes)
    std::vector<float> ip_reach_;
    std::vector<float> oop_reach_;
    /// Legacy single matchup table — kept as the table for `matchup_idx == 0`
    /// (i.e. the root board). All other runouts live in matchup_ev_per_runout_.
    std::vector<float> matchup_ev_;
    std::vector<float> matchup_valid_;
    std::vector<uint16_t> matchup_original_ranks_;
    /// v1.8.2 A2 encoding: pre-thresholded category matrix used by the CPU
    /// showdown kernels. Built alongside ev/valid in precompute_matchups().
    /// 1 byte/cell vs ev's 4. See SolverContext::matchup_category for rationale.
    std::vector<uint8_t> matchup_category_;
    /// Zero-rake CPU showdown fast path coefficient: +valid / -valid / 0
    /// after category bucketing. Empty for raked solves.
    std::vector<float> matchup_showdown_coeff_;
    /// Signed valid-pair counts for the zero-rake showdown fast path. Flop+
    /// suit-isomorphism buckets produce small counts, so int8 keeps the hot
    /// terminal matrix at one byte/cell.
    std::vector<int8_t> matchup_showdown_count_;
    /// Phase 1 chance-enumeration: per-runout matchup tables. Indexed by
    /// FlatGameTree.matchup_idx[node]. Entry [0] mirrors matchup_ev_.
    std::vector<std::vector<float>> matchup_ev_per_runout_;

    /// CPU-postsolve-only fused product ev·valid (4B/cell), built in
    /// precompute_matchups when a postsolve pass will run and the host budget
    /// allows. Empty ⇒ fall back to reading matchup_ev × matchup_valid (8B).
    /// Halves showdown read bandwidth on the bandwidth-bound best-response
    /// probe path. NOT uploaded to GPU and never read by the CFR matchup_ev
    /// path (which sign-thresholds ev) — so it can't perturb iteration or GPU
    /// results; parity is value-based and still holds.
    std::vector<std::vector<float>> matchup_ev_valid_per_runout_;
    std::vector<std::vector<float>> matchup_valid_per_runout_;
    std::vector<std::vector<uint8_t>> matchup_category_per_runout_;
    std::vector<std::vector<float>> matchup_showdown_coeff_per_runout_;
    std::vector<std::vector<int8_t>> matchup_showdown_count_per_runout_;
    std::vector<std::vector<uint16_t>> matchup_original_ranks_per_runout_;
    std::vector<CardMask> matchup_board_masks_;
    /// 2026-09-09 audit P0: per-table equity matrix for partial-board
    /// showdowns (empty for full boards / fold-only tables). See
    /// SolverContext::matchup_equity_per_runout and
    /// compute_equity_matchup_for_board.
    std::vector<std::vector<float>> matchup_equity_per_runout_;
    /// Which tables NEED an equity matrix (partial board + a showdown
    /// terminal). Marked by precompute_matchups(); the matrices themselves
    /// are built by build_equity_tables() only after every memory gate has
    /// accepted the tree, so a gate that collapses or rejects never pays for
    /// them (and its own message is the one the user sees). The estimators
    /// price the NEEDED count, which is why it is kept separately.
    std::vector<uint8_t> matchup_equity_needed_;
    /// Board card count per runout table (3/4/5), parallel to the tables.
    std::vector<uint8_t> matchup_board_size_per_runout_;
    uint32_t matchup_equity_count() const {
        uint32_t n = 0;
        for (uint8_t need : matchup_equity_needed_) if (need) ++n;
        return n;
    }
    /// Materialize the equity matrices precompute_matchups() marked as
    /// needed (idempotent — already-built tables are kept).
    void build_equity_tables();
    std::map<std::pair<uint32_t, uint16_t>, std::vector<float>> resolved_locks_;

    /// PR-4: the ONE terminal-representation decision for this solve.
    /// Static plan at construction/estimate time; refined with the real
    /// per-runout rank tables right after precompute_matchups(). Gates,
    /// estimators, resources telemetry and make_context() all read THIS.
    TerminalRepresentationPlan terminal_plan_;

    /// A4-host inc 3: did precompute_matchups() actually build the dense nc²
    /// EV/valid/category tables? False ⇒ the per-runout outer vectors are
    /// sized (table count is still meaningful) but every inner table is
    /// empty, and only the rank tables + board masks exist. Mirrored into
    /// SolverContext so the backends can hard-check it.
    bool matchup_dense_materialized_ = true;

    // Backend (CPU or GPU) handles DCFR iteration
    std::unique_ptr<ISolverBackend> backend_;

    // ---- Setup (CPU, shared by any backend) ----
    void initialize_reach_probs();
    void resolve_node_locks();
    void apply_node_locks();
    /// Build the per-runout matchup tables. `force_dense` overrides the A4
    /// inc-3 skip decision — solve() uses it on the rare path where the plan
    /// demotes to dense AFTER precompute already skipped the tables.
    void precompute_matchups(bool force_dense = false);
    /// Assemble the borrowed-pointer SolverContext for backend prepare().
    /// Shared by solve() and resolve() so the two never drift.
    SolverContext make_context();

    // ---- Post-solve CPU passes (operate on strategy_) ----
    float compute_exploitability();
    std::vector<float> cpu_best_response_traverse(uint32_t node_idx, int player,
                                                   std::vector<float>& reach_oop,
                                                   std::vector<float>& reach_ip) const;

    /// A4-host increments 1+2: postsolve terminal evaluation via the
    /// rank/fold blockers instead of the dense nc² tables.
    ///
    /// Increment 2 made the PLAN the default driver: any refined
    /// RankBlockerOnly solve takes the blocker postsolve (measured ~19×
    /// faster, exploitability diff 0 micro-pct on the selfcheck fixture,
    /// ≤ tolerance everywhere — singleton iso means every canonical weight
    /// is 1 so the blockers' reach conventions coincide with the dense
    /// loops up to float summation order). Escape hatches:
    ///   DEEPSOLVER_POSTSOLVE_DENSE=1 — force the legacy dense sweeps
    ///     (debug oracle; also the "off" side of CliPostsolveRbSelfcheck).
    ///   DEEPSOLVER_POSTSOLVE_RB — increment-1 opt-in, now redundant
    ///     (kept accepted so existing scripts don't break; it never widens
    ///     the gate beyond the plan).
    /// This is the port that lets A4-host later stop materializing the
    /// dense host tables at all.
    bool postsolve_blocker_enabled() const {
        static const bool env_force_dense =
            (std::getenv("DEEPSOLVER_POSTSOLVE_DENSE") != nullptr);
        return !env_force_dense
            && terminal_plan_.refined_with_ranks
            && terminal_plan_.representation ==
                   TerminalRepresentation::RankBlockerOnly
            && !matchup_original_ranks_per_runout_.empty()
            && !matchup_board_masks_.empty();
    }

    /// B1b inc 2: may this solve restrict the canonical index space to the
    /// hands the players actually hold? On by default; DEEPSOLVER_B1B_COMPACT=0
    /// forces the board's full space, which is the oracle side of the
    /// compact-vs-full self-check (the default-range fixtures cannot show the
    /// difference — they are 100% live, so the mapping is the identity there).
    ///
    /// Never engages under a FORCED iso: decomposition hands the trunk's
    /// mapping to every subgame precisely so they share one index space, and
    /// `TrunkDecomposition::read_subgame_values` zero-fills on a size
    /// mismatch — a subgame that renumbered itself would report all-zero
    /// values silently. Compacting the decomposed path needs an explicit
    /// expand-on-read step; it is a later increment.
    bool b1b_compaction_enabled() const {
        static const bool env_off = [] {
            const char* v = std::getenv("DEEPSOLVER_B1B_COMPACT");
            return v != nullptr && v[0] == '0';
        }();
        return !env_off && forced_iso_ == nullptr;
    }

    /// A re-solve reuses the tree, the matchup tables and the index space the
    /// last solve() pinned. If the new ranges reach a canonical slot that
    /// compaction dropped, that slot has no rows anywhere and the hand would
    /// vanish silently — so rebuild from scratch instead. One pass over the
    /// 1326 originals, and it can only fire on a compacted mapping (which
    /// decomposition, the only caller of the re-solve entry points today,
    /// never has: a forced iso is never compacted).
    bool ranges_fit_index_space() const {
        if (street_) return false;   // its kernels and tables are made for one pair of ranges
        if (iso_.board_canonical == 0 ||
            iso_.num_canonical >= iso_.board_canonical) return true;
        const auto& combo_table = get_combo_table();
        const CardMask dead =
            board_to_mask(config_.board.data(), config_.board_size);
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            if (iso_.original_to_canonical[i] != UINT16_MAX) continue;
            if (combo_table[i].conflicts_with(dead)) continue;
            if (config_.oop_range_weights[i] != 0.0f ||
                config_.ip_range_weights[i]  != 0.0f) return false;
        }
        return true;
    }

    /// The board's canonical count regardless of compaction. `board_canonical`
    /// is zero on a mapping built before B1b inc 2 (or by a test that fills the
    /// struct by hand), so fall back to the live count there.
    uint32_t board_canonical_combos() const {
        return iso_.board_canonical ? iso_.board_canonical : iso_.num_canonical;
    }

    /// Compact `iso_` to the union live set and rebuild the reaches in the new
    /// index space. No-op when every slot is live or when the gate is off.
    /// Must run AFTER initialize_reach_probs() (it needs the reaches to decide
    /// liveness) and BEFORE the tree builder, the terminal plan and precompute,
    /// all of which are sized or routed by nc.
    void compact_index_space() {
        if (!b1b_compaction_enabled()) return;
        IsomorphismMapping compact =
            compact_isomorphism(iso_, oop_reach_, ip_reach_);
        if (compact.num_canonical == iso_.num_canonical) return;
        iso_ = std::move(compact);
        initialize_reach_probs();
    }

    /// Result of the "does the ENUMERATED tree fit?" question.
    struct EnumeratedFit {
        bool        fits   = true;
        uint64_t    needed = 0;    ///< the binding requirement
        uint64_t    budget = 0;
        const char* label  = "";   ///< "VRAM" | "host RAM"
    };

    /// The tree-shaped inputs of check_enumerated_fit(), passed explicitly
    /// (2026-09-10) so the gate can price a tree that does not exist yet —
    /// project_enumerated_tree() — instead of reading `tree_`.
    struct TreeStats {
        uint64_t total_nodes = 0;
        uint64_t total_edges = 0;
        uint64_t value_rows  = 0;   ///< gpu_value_rows() of that tree
        /// LevelizedCpuBackend::dfs_scratch_rows() of that tree (2026-10-08)
        uint64_t dfs_scratch_rows = 0;
    };
    TreeStats tree_stats(const FlatGameTree& t) const {
        return {static_cast<uint64_t>(t.total_nodes),
                static_cast<uint64_t>(t.total_edges),
                gpu_value_rows(t),
                LevelizedCpuBackend::dfs_scratch_rows(t, planned_cpu_threads())};
    }

    /// The ONE formula behind solve()'s ① collapse gate and
    /// estimate_only()'s preview. A4-host inc 4 made sharing it mandatory:
    /// the builder no longer collapses rainbow flops on its matchup
    /// projection, so this check is what decides them — and if the estimate
    /// answered differently from the solve, the UI would price a tree the
    /// solve never builds.
    ///
    /// Charges the host PEAK exactly as the pre-backend hard gate does
    /// (matchup + CPU state on CPU backends + finalized-strategy copies +
    /// process/CUDA overhead + flat tree + output caches) and, on GPU, the
    /// device total. Since 2026-09-10 the two gates price the same terms:
    /// a tree this gate passes cannot be thrown out by the hard gate.
    EnumeratedFit check_enumerated_fit(
        BackendType planned, uint64_t tables, uint64_t player_nodes,
        uint64_t player_slots, uint64_t host_matchup,
        bool device_dense_upload, uint64_t equity_tables,
        uint64_t signed_count_tables, const TreeStats& stats,
        bool q16, const StreetBackend* street = nullptr) const;

    /// 2026-10-08: check_enumerated_fit() at the state precision the solve
    /// will run with — the configured one, or under AUTO float when that
    /// fits and 16 bits when only that does (and is supported). Sets
    /// state_q16_ to the answer.
    EnumeratedFit fit_enumerated(
        BackendType planned, uint64_t tables, uint64_t player_nodes,
        uint64_t player_slots, uint64_t host_matchup,
        bool device_dense_upload, uint64_t equity_tables,
        uint64_t signed_count_tables, const TreeStats& stats) {
        state_q16_ = config_.state_precision == SolverConfig::StatePrecision::INT16;
        EnumeratedFit fit = check_enumerated_fit(
            planned, tables, player_nodes, player_slots, host_matchup,
            device_dense_upload, equity_tables, signed_count_tables, stats, state_q16_);
        if (!fit.fits &&
            config_.state_precision == SolverConfig::StatePrecision::AUTO &&
            state_q16_supported(planned)) {
            const EnumeratedFit fit16 = check_enumerated_fit(
                planned, tables, player_nodes, player_slots, host_matchup,
                device_dense_upload, equity_tables, signed_count_tables, stats, true);
            if (fit16.fits) {
                state_q16_ = true;
                return fit16;
            }
        }
        return fit;
    }

    /// 2026-10-15: fit_enumerated() for the ① gates under --backend auto.
    /// The size heuristic picks the GPU by work alone; an enumerated tree
    /// that does not fit there but fits on the CPU (16-bit state included)
    /// is solved exactly on the CPU instead of collapsing its runouts. Sets
    /// auto_cpu_exact_; when neither fits, returns the GPU's answer as before.
    EnumeratedFit fit_enumerated_auto(
        BackendType planned, uint64_t tables, uint64_t player_nodes,
        uint64_t player_slots, uint64_t host_matchup,
        bool device_dense_upload, uint64_t equity_tables,
        uint64_t signed_count_tables, const TreeStats& stats) {
        auto_cpu_exact_ = false;
        const EnumeratedFit fit = fit_enumerated(
            planned, tables, player_nodes, player_slots, host_matchup,
            device_dense_upload, equity_tables, signed_count_tables, stats);
        if (fit.fits || backend_type_ != BackendType::AUTO ||
            planned != BackendType::GPU) {
            return fit;
        }
        const EnumeratedFit cpu = fit_enumerated(
            BackendType::CPU, tables, player_nodes, player_slots, host_matchup,
            device_dense_upload, equity_tables, signed_count_tables, stats);
        if (!cpu.fits) return fit;
        auto_cpu_exact_ = true;
        char buf[320];
        snprintf(buf, sizeof(buf),
            "The enumerated runout tree does not fit the GPU (needs ~%.2f GB %s, "
            "%.2f GB available); AUTO solves it exactly on the CPU instead%s.",
            static_cast<double>(fit.needed) / (1024.0 * 1024.0 * 1024.0),
            fit.label,
            static_cast<double>(fit.budget) / (1024.0 * 1024.0 * 1024.0),
            state_q16_ ? " with 16-bit state" : "");
        auto_cpu_exact_reason_ = buf;
        return cpu;
    }

    /// 2026-10-08: can this solve keep its CFR state in 16 bits? Only the
    /// levelized backend's depth-first visit re-encodes a node's block, so:
    /// the levelized CPU backend on its depth-first path (no node locks, a
    /// POSTFLOP-family schedule, --cpu-traversal dfs).
    bool state_q16_supported(BackendType backend) const {
        return final_strategy_is_view(backend) && !cpu_uses_level_flats();
    }

    /// --state-precision 16 on a solve that cannot run it is an error, not a
    /// silent fall back to float.
    void check_state_precision_supported(BackendType backend) const {
        if (config_.state_precision == SolverConfig::StatePrecision::INT16 &&
            !state_q16_supported(backend)) {
            throw std::invalid_argument(
                "--state-precision 16 needs the levelized CPU backend's "
                "depth-first path: --backend cpu, no node locks, a POSTFLOP "
                "dcfr schedule and --cpu-traversal dfs");
        }
    }

    /// Does a mid-loop exploitability probe materialize a HOST strategy
    /// copy on this backend? Since 2026-09-10 the GPU answers probes from
    /// device state (ISolverBackend::finalize_for_probe), so on a GPU solve
    /// only a CPU-routed probe (force_cpu_postsolve) still pays finalize()'s
    /// copy. The ① collapse gate, build_footprint() and estimate_only()
    /// all charge the probe copy through THIS predicate — the first two
    /// used to disagree (1.5× vs 2.5× copies), which let a 2.08M-node lite
    /// rainbow enumerate past the collapse gate and then die at the host
    /// hard gate (2026-09-10 regen).
    bool host_probe_copies(BackendType backend) const {
        return config_.compute_exploitability
            && config_.target_exploitability > 0.0f
            && (backend != BackendType::GPU || config_.force_cpu_postsolve);
    }

    /// 2026-10-08: does the averaged strategy live as a view of the CPU
    /// backend's strategy sums (FinalStrategy) rather than a materialized
    /// copy? The levelized backend hands over a view; the reference backend
    /// and the GPU's host download still materialize one copy. Every
    /// host-peak site charges the final strategy through this.
    bool final_strategy_is_view(BackendType backend) const {
        return backend != BackendType::GPU
            && config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED;
    }

    /// LevelizedCpuBackend's host memory beyond the CFR state
    /// (bytes_for_cpu_levelized_host); 0 on the other backends. The
    /// depth-first scratch only exists when the depth-first visit runs.
    uint64_t cpu_backend_host_bytes(BackendType backend, uint64_t nodes,
                                    uint64_t tables, uint64_t dfs_rows) const {
        if (!final_strategy_is_view(backend)) return 0;
        return bytes_for_cpu_levelized_host(
            nodes, tables, iso_.num_canonical,
            cpu_uses_level_flats() ? 0 : dfs_rows);
    }

    /// The CPU team a solve of this config runs (resolve_cpu_threads).
    uint32_t planned_cpu_threads() const {
        uint32_t hw = 1u;
#ifdef _OPENMP
        hw = static_cast<uint32_t>(omp_get_max_threads());
#endif
        return resolve_cpu_threads(config_.cpu_threads, hw);
    }

    /// 2026-09-10: the ENUMERATED flop tree's exact size, derived from the
    /// COLLAPSED tree without building it. Betting subtrees do not depend on
    /// the cards dealt, so with chance depth d = number of chance nodes above
    /// a node (0 flop part, 1 turn part, 2 river part):
    ///     N_enum = N_0 + K_t·N_1 + K_tr·N_2
    /// where K_t is the canonical turn-card count and K_tr the sum over turn
    /// cards of the canonical river-card counts, both enumerated with the
    /// builder's own permutation set. Same for player nodes and action slots.
    /// Tables follow precompute_matchups()'s dedup rule (sorted board
    /// signature); equity tables are the partial-board tables that carry a
    /// showdown terminal. Verified equal to the built tree on AsKd7c
    /// (1,105,818 / 1,225 tables), AsKsQs (309,753) and AsKs7c (648,102).
    struct EnumeratedProjection {
        uint64_t nodes         = 0;
        uint64_t player_nodes  = 0;
        uint64_t player_slots  = 0;
        uint64_t tables        = 0;
        uint64_t equity_tables = 0;
        TreeStats stats;   ///< nodes / edges / value rows of the enumerated tree
    };
    EnumeratedProjection project_enumerated_tree(
        const FlatGameTree& collapsed,
        const std::vector<std::array<uint8_t, 4>>& range_perms) const;

    /// 2026-12-24: the street kernel for this flop, planned but not started,
    /// when SolverConfig::gpu_kernel, the spot and the budgets allow it; else
    /// null, with the reason in street_reject_. `classic_exact`: the classic
    /// GPU kernel can hold the enumerated tree.
    std::unique_ptr<StreetBackend> plan_street(
        const EnumeratedProjection& proj, BackendType planned, bool classic_exact);
    /// Where node values come from: the strategy's own source, or null for
    /// the CPU traversal.
    const StrategySource* value_source() const {
        return config_.force_cpu_postsolve ? nullptr : strategy_.source();
    }

    /// B1a inc 3: does a GPU solve of this config keep a materialized
    /// current_strategy buffer? Only node-locked solves do — GpuBackend
    /// decides from the RESOLVED locks, which are a subset of the configured
    /// ones, so keying the estimate off the config is conservative (it can
    /// over-charge a solve whose locks all resolve away, never under-charge).
    bool gpu_materializes_strategy() const {
        return !config_.node_locks.empty();
    }

    /// Same question for the CPU. MUST agree with
    /// LevelizedCpuBackend::materialize_strategy_ exactly — the CPU state
    /// estimate is contractually equal to the allocation (Phase 0), not merely
    /// an upper bound, so a mismatch here is a broken contract rather than a
    /// conservative rounding. Both terms are config-only for that reason.
    ///
    /// The reference backend still keeps its third array; only the levelized
    /// one derives.
    bool cpu_materializes_strategy() const {
        if (config_.cpu_backend_kind != SolverConfig::CpuBackendKind::LEVELIZED) {
            return true;
        }
        return !config_.node_locks.empty()
            || dcfr_materializes_strategy(config_);
    }

    /// Does the CPU backend allocate the three N x nc level-sweep flats
    /// (reach_oop_, reach_ip_, value_)? Only the levelized backend has them,
    /// and only when it actually runs the level sweeps: the depth-first
    /// traversal (config.cpu_dfs_traversal, derived-strategy path) keeps those
    /// rows on per-thread stacks. Mirrors LevelizedCpuBackend::dfs_configure().
    /// 2026-09-11: on SignedCount boards the GPU also uploads the int8 signed
    /// pair-count tables (signed_count_showdown_gemm_kernel), one per matchup
    /// table at nc*nc bytes; on every other plan that upload does not exist.
    static uint64_t signed_count_device_tables(
        const TerminalRepresentationPlan& plan, uint64_t tables) {
        return plan.representation == TerminalRepresentation::SignedCount ? tables : 0;
    }

    bool cpu_uses_level_flats() const {
        if (config_.cpu_backend_kind != SolverConfig::CpuBackendKind::LEVELIZED) {
            return false;
        }
        return !(config_.cpu_dfs_traversal && !cpu_materializes_strategy());
    }

    /// 2026-09-24 ETA: the GPU iteration model's inputs, read off `tree_`
    /// (memory_budget.h::GpuIterationShape). One O(N) walk; only GPU
    /// estimates call it.
    GpuIterationShape gpu_iteration_shape(const TerminalRepresentationPlan& plan) const;
    /// 2026-09-24 ETA: the CPU iteration model's inputs
    /// (memory_budget.h::CpuIterationShape) — the tree's per-iteration work
    /// and the routes the CPU backend takes through it. Two O(N) walks.
    CpuIterationShape cpu_iteration_shape(const std::string& backend_label_lc,
                                          uint32_t cpu_threads_effective) const;
    /// Seconds per CFR iteration on the named backend. solve()'s resources
    /// block and estimate_only() both price through here, so the preview and
    /// the solve cannot disagree about the same tree.
    double estimated_iteration_seconds(const std::string& backend_label_lc,
                                       int cuda_compute_capability,
                                       uint32_t cpu_threads_effective,
                                       const TerminalRepresentationPlan& plan) const;

    /// Same accounting as host_matchup_bytes() but for a PREDICTED table
    /// count / materialization decision (estimate_only, which never runs
    /// precompute). One body so the preview and the solve price the matchup
    /// family identically.
    uint64_t estimated_host_matchup_bytes(uint64_t tables,
                                          bool host_dense,
                                          uint64_t equity_tables) const {
        const uint64_t nc = iso_.num_canonical;
        // 2026-09-09 audit: the partial-board equity tables are built on
        // every plan (the blockers cannot represent them).
        const uint64_t equity = bytes_for_equity_tables(equity_tables, nc);
        if (!host_dense) return bytes_for_matchup_rank_tables(tables) + equity;
        const uint64_t dense = bytes_for_matchup_tables(
            tables, nc, matchup_bytes_per_cell(config_, iso_)) + equity;
        const bool postsolve_will_run =
            config_.compute_exploitability || config_.compute_combo_evs;
        if (!postsolve_will_run || tables == 0) return dense;
        const uint64_t fused = tables * nc * nc * sizeof(float);
        const uint64_t cap = (config_.memory_budget.host_bytes > 0)
            ? (config_.memory_budget.host_bytes / 2ULL)
            : (3ULL * 1024 * 1024 * 1024);
        return (dense + fused <= cap) ? (dense + fused) : dense;
    }

    /// Host bytes the matchup family ACTUALLY costs this solve: the dense
    /// nc² tables (or, on a blocker solve, just the per-runout rank vectors
    /// + board masks) PLUS the fused ev·valid postsolve matrix when
    /// precompute will build it.
    ///
    /// The fused table was invisible to the model until 2026-07-27 and it is
    /// not small — 446 tables × 344² × 4 B = 211 MB on AsKsQs, which is the
    /// whole of that spot's −9.6% under-estimate. Its build condition is
    /// mirrored from precompute_matchups(): dense tables, a postsolve pass,
    /// and both fitting the same half-host cap.
    uint64_t host_matchup_bytes() const {
        return estimated_host_matchup_bytes(matchup_ev_per_runout_.size(),
                                            matchup_dense_materialized_,
                                            all_in_tables_used() ? matchup_equity_count() : 0);
    }

    /// 2026-12-24: the street kernel deals the cards of an all-in instead of
    /// reading its equity table, so only the CPU postsolve needs the tables.
    bool all_in_tables_used() const {
        return !street_ || config_.force_cpu_postsolve;
    }

    /// Blocker-path terminal evaluation shared by the BR and EV sweeps
    /// (their dense terminal blocks are line-for-line identical). Returns
    /// false when this runout lacks blocker inputs — caller falls back to
    /// the dense path.
    /// 2026-09-09 audit: ONE terminal evaluator for both postsolve sweeps
    /// (EV and best response). Uses the CFR kernels' payoff model — raked
    /// showdowns, matched-pot fold rake, equity tables for partial-board
    /// showdowns — so the reported exploitability measures the game that was
    /// actually solved. Routes to the rank/fold blockers when the plan allows
    /// and to the dense tables otherwise.
    void postsolve_terminal_values(uint32_t node_idx, int self_player,
                                   const std::vector<float>& reach_oop,
                                   const std::vector<float>& reach_ip,
                                   std::vector<float>& values) const;
    /// Board mask of the runout table a node evaluates on (root board when
    /// the table has no mask, e.g. before precompute).
    CardMask board_mask_at(uint32_t node_idx) const;
    /// `player`'s per-class reach AT `node_idx`: the root reach times that
    /// player's own action probabilities along the path (chance and opponent
    /// actions leave it unchanged). 2026-10-06 audit: the per-node strategy,
    /// frequency and EV outputs weighted every node by the ROOT reach, so a
    /// node's aggregate counted hands that never get there.
    std::vector<float> player_reach_at(uint32_t node_idx, int player) const;
    /// 2026-09-09 audit P0: the symmetry the canonical hand space may use is
    /// the one the BOARD, both RANGES and the node LOCKS all share. Returned
    /// by value-into-member so the pointers stay valid for the call.
    const IsoConstraints& iso_constraints() const {
        iso_constraints_.oop_weights = &config_.oop_range_weights;
        iso_constraints_.ip_weights  = &config_.ip_range_weights;
        iso_constraints_.node_locks  = &config_.node_locks;
        return iso_constraints_;
    }
    mutable IsoConstraints iso_constraints_;
    /// Σ over card-compatible ORIGINAL hand pairs of oop × ip reach on the
    /// root board — the mass every conditional expectation divides by.
    double legal_joint_mass() const;
    std::vector<float> cpu_ev_traverse(uint32_t node_idx, int perspective,
                                        std::vector<float>& reach_oop,
                                        std::vector<float>& reach_ip,
                                        std::map<uint32_t, std::vector<float>>* out_node_values = nullptr,
                                        const std::set<uint32_t>* visible_filter = nullptr,
                                        std::map<uint32_t, std::vector<float>>* out_node_opp_compat = nullptr) const;
    void compute_combo_evs();

    // ---- Helpers ----
    uint16_t evaluate_combo(const Combo& combo) const;
public:
    /// Public so the decomposition stitch (solver_decomposed.h) formats trunk
    /// action labels with the SAME canonical strings the nav cache keys use.
    /// Stateless pure function — exposing it adds no coupling.
    /// "Bet_N": N% of the pot. "Raise_N" (2026-10-07): the raise on top of
    /// the call as N% of the pot after calling - the menus' "N%" (Pio's) -
    /// where it used to be the chips put in as a share of the pot (a 50%
    /// raise read "Raise_100"). `to_call` = what the actor faces.
    static std::string action_to_label(ActionType type, float amount, float pot,
                                       float to_call = 0.0f);
    static float action_size_pct(ActionType type, float amount, float pot, float to_call);
};

// ============================================================================
// Constructor / helpers
// ============================================================================

inline Solver::Solver(const SolverConfig& config, BackendType backend_type)
    : config_(config), backend_type_(backend_type) {
    // 2026-10-06 audit: an explicit GPU request without a usable CUDA device
    // fell through to the REFERENCE CPU backend after every gate had priced
    // a GPU solve (the CPU state was never checked against the host budget).
    // Resolve it here so the collapse gate, the budgets, the estimate and the
    // levelized-backend swap all see the CPU solve that will really run.
    if (backend_type_ == BackendType::GPU) {
        // Queried once per process: decomposition builds hundreds of solvers.
        static const std::string r = cuda_gpu_reject_reason();
        if (!r.empty()) {
            backend_type_ = BackendType::CPU;
            gpu_downgrade_reason_ = "GPU backend unavailable (" + r + "); running on CPU.";
        }
    }
    auto& eval = get_evaluator();
    if (!eval.is_initialized()) eval.initialize();
}

inline float Solver::action_size_pct(ActionType type, float amount, float pot, float to_call) {
    if (type == ActionType::RAISE) {
        const float after_call = pot + to_call;
        return (after_call > 0) ? ((amount - to_call) / after_call * 100.0f) : 0.0f;
    }
    return (pot > 0) ? (amount / pot * 100.0f) : 0.0f;
}

inline std::string Solver::action_to_label(ActionType type, float amount, float pot,
                                           float to_call) {
    switch (type) {
        case ActionType::FOLD:  return "Fold";
        case ActionType::CHECK: return "Check";
        case ActionType::CALL:  return "Call";
        case ActionType::ALLIN: return "All-in";
        case ActionType::BET:
        case ActionType::RAISE: {
            // Rounded, not truncated (2026-10-06): 0.75 of a 13.33 pot read
            // "Bet_74". get_action_labels_at() adds decimals on a collision.
            std::ostringstream oss;
            oss << ((type == ActionType::BET) ? "Bet_" : "Raise_")
                << std::lround(action_size_pct(type, amount, pot, to_call));
            return oss.str();
        }
        default: return "Unknown";
    }
}

inline uint16_t Solver::evaluate_combo(const Combo& combo) const {
    auto& eval = get_evaluator();
    Card c0 = combo.cards[0], c1 = combo.cards[1];
    if (config_.board_size == 5) {
        return eval.evaluate(c0, c1, config_.board[0], config_.board[1],
                             config_.board[2], config_.board[3], config_.board[4]);
    } else if (config_.board_size == 4) {
        Card cards[6] = {c0, c1, config_.board[0], config_.board[1],
                         config_.board[2], config_.board[3]};
        uint16_t best = UINT16_MAX;
        for (int skip = 0; skip < 6; ++skip) {
            Card h[5]; int idx = 0;
            for (int j = 0; j < 6; ++j) if (j != skip) h[idx++] = cards[j];
            best = std::min(best, eval.evaluate5(h[0], h[1], h[2], h[3], h[4]));
        }
        return best;
    } else {
        return eval.evaluate5(c0, c1, config_.board[0], config_.board[1], config_.board[2]);
    }
}

inline SolverContext Solver::make_context() {
    SolverContext ctx;
    ctx.state_q16 = state_q16_;
    // Exact isomorphism: how chance nodes fold merged runouts (cheap: a few
    // nc-length maps); rebuilt here because every caller passes the final tree.
    runout_maps_ = build_runout_class_maps(tree_, iso_);
    ctx.runout_maps = &runout_maps_;
    ctx.tree                       = &tree_;
    ctx.iso                        = &iso_;
    ctx.config                     = &config_;
    ctx.matchup_dense_materialized = matchup_dense_materialized_;
    ctx.matchup_ev                 = &matchup_ev_;
    ctx.matchup_valid              = &matchup_valid_;
    ctx.matchup_original_ranks     = &matchup_original_ranks_;
    ctx.matchup_category           = &matchup_category_;
    ctx.matchup_showdown_coeff     = &matchup_showdown_coeff_;
    ctx.matchup_showdown_count     = &matchup_showdown_count_;
    ctx.matchup_ev_per_runout      = &matchup_ev_per_runout_;
    ctx.matchup_valid_per_runout   = &matchup_valid_per_runout_;
    ctx.matchup_category_per_runout = &matchup_category_per_runout_;
    ctx.matchup_showdown_coeff_per_runout = &matchup_showdown_coeff_per_runout_;
    ctx.matchup_showdown_count_per_runout = &matchup_showdown_count_per_runout_;
    ctx.matchup_original_ranks_per_runout = &matchup_original_ranks_per_runout_;
    ctx.matchup_board_masks        = &matchup_board_masks_;
    ctx.matchup_equity_per_runout  = &matchup_equity_per_runout_;
    ctx.ip_reach                   = &ip_reach_;
    ctx.oop_reach                  = &oop_reach_;
    ctx.resolved_locks             = &resolved_locks_;
    // PR-4: hand backends the refined terminal plan. solve() refines it
    // right after precompute_matchups(), before any make_context() caller
    // reaches a backend prepare.
    ctx.terminal_plan              = &terminal_plan_;
    return ctx;
}

// ============================================================================
// Solve entry point
// ============================================================================

inline Solver::EnumeratedProjection Solver::project_enumerated_tree(
    const FlatGameTree& collapsed,
    const std::vector<std::array<uint8_t, 4>>& range_perms) const
{
    EnumeratedProjection p;
    const uint32_t N = collapsed.total_nodes;
    if (N == 0) return p;

    // Canonical runouts exactly as GameTreeBuilder enumerates them (same
    // board-fixing ∩ range/lock-preserving permutation set): K_t turn cards,
    // K_tr = Σ over the turn cards of that turn board's canonical river cards.
    const CanonicalRunouts turns = enumerate_canonical_runouts(
        config_.board.data(), config_.board_size, &range_perms);
    const uint64_t K_t = turns.reps.size();
    uint64_t K_tr = 0;
    std::set<std::vector<uint8_t>> river_sigs;
    for (const auto& t : turns.reps) {
        Card b4[MAX_BOARD_CARDS];
        for (uint8_t i = 0; i < config_.board_size; ++i) b4[i] = config_.board[i];
        b4[config_.board_size] = t.card;
        const uint8_t bs4 = static_cast<uint8_t>(config_.board_size + 1);
        const CanonicalRunouts rivers =
            enumerate_canonical_runouts(b4, bs4, &range_perms);
        K_tr += rivers.reps.size();
        for (const auto& r : rivers.reps) {
            std::vector<uint8_t> sig(b4, b4 + bs4);
            sig.push_back(r.card);
            std::sort(sig.begin(), sig.end());
            river_sigs.insert(std::move(sig));
        }
    }

    // Multiplicity of a collapsed node in the enumerated tree, by chance depth
    // (chance nodes above it): the flop part appears once, the turn part once
    // per canonical turn card, the river part once per canonical (turn, river)
    // pair. A chance node sits at its parent's depth and is one node in either
    // tree — only its child count changes (1 → K_t at the turn chance; summed
    // over the turn cards a river chance is reached under, K_tr).
    const uint64_t mult[3] = {1u, K_t, K_tr};

    std::vector<uint8_t>  cdepth(N, 0);   // chance depth
    std::vector<uint32_t> level(N, 0);    // depth from root (value-row layout)
    std::vector<uint64_t> nt_width;       // enumerated non-terminals per level
    uint64_t terminals = 0;
    bool showdown_d[3] = {false, false, false};
    std::vector<uint32_t> stack;
    stack.reserve(64);
    stack.push_back(0u);
    while (!stack.empty()) {
        const uint32_t n = stack.back();
        stack.pop_back();
        const auto nt = static_cast<NodeType>(collapsed.node_types[n]);
        const uint8_t d = cdepth[n] > 2 ? 2 : cdepth[n];
        const uint64_t m = mult[d];
        const uint8_t na = collapsed.num_children[n];
        p.nodes += m;
        if (level[n] >= nt_width.size()) nt_width.resize(level[n] + 1, 0);
        if (nt == NodeType::TERMINAL) {
            terminals += m;
            if (static_cast<TerminalType>(collapsed.terminal_types[n]) ==
                TerminalType::SHOWDOWN) {
                showdown_d[d] = true;
            }
        } else {
            nt_width[level[n]] += m;
        }
        if (nt == NodeType::PLAYER_OOP || nt == NodeType::PLAYER_IP) {
            p.player_nodes += m;
            p.player_slots += m * na;
            p.stats.total_edges += m * na;
        } else if (nt == NodeType::CHANCE) {
            p.stats.total_edges += (d == 0) ? K_t : (d == 1 ? K_tr : m * na);
        } else {
            p.stats.total_edges += m * na;
        }
        const uint32_t off = collapsed.children_offset[n];
        for (uint8_t a = 0; a < na; ++a) {
            const uint32_t ch = collapsed.children[off + a];
            cdepth[ch] = static_cast<uint8_t>(
                cdepth[n] + (nt == NodeType::CHANCE ? 1 : 0));
            level[ch] = level[n] + 1;
            stack.push_back(ch);
        }
    }
    p.stats.total_nodes = p.nodes;
    p.stats.value_rows  = gpu_value_rows_from_widths(terminals, nt_width);
    // The collapsed tree's: the same betting lines with narrower chance
    // frames — low, which only lets the measured gate decide (see there).
    p.stats.dfs_scratch_rows =
        LevelizedCpuBackend::dfs_scratch_rows(collapsed, planned_cpu_threads());
    // Root board + one per canonical turn board + distinct 5-card boards
    // (turn A / river B and turn B / river A share a signature).
    p.tables = 1 + K_t + static_cast<uint64_t>(river_sigs.size());
    // Partial-board tables carrying a showdown: the flop table when a flop
    // all-in can be called, every turn table when a turn all-in can.
    p.equity_tables = (showdown_d[0] ? 1u : 0u) + (showdown_d[1] ? K_t : 0u);
    return p;
}

inline Solver::EnumeratedFit Solver::check_enumerated_fit(
    BackendType planned, uint64_t tables, uint64_t player_nodes,
    uint64_t player_slots, uint64_t host_matchup,
    bool device_dense_upload, uint64_t equity_tables,
    uint64_t signed_count_tables, const TreeStats& stats, bool q16,
    const StreetBackend* street) const
{
    const uint64_t nc      = iso_.num_canonical;
    const uint64_t total_n = stats.total_nodes;

    // Host PEAK core (P1-1), charged on BOTH backends: the matchup tables
    // and the 2× finalized strategy live in host RAM even when CFR runs on
    // the device. A4-host inc 4 made the host term load-bearing on the GPU
    // branch too: with the builder's matchup over-charge gone a rainbow flop
    // enumerates to ~628k nodes, whose 2× finalized strategy alone (~5.9 GB)
    // busts the 6 GB default host budget. The pre-backend hard gate would
    // then THROW; collapsing instead keeps the solve alive with approximated
    // runouts, which is what this gate exists to do.
    uint64_t host_needed = host_matchup
        + (final_strategy_is_view(planned)
               ? 0
               : memory_budget::bytes_for_live_final_strategy(
                     street ? street->host_bytes
                            : bytes_for_final_strategy(player_slots, nc, player_nodes),
                     planned == BackendType::GPU,
                     host_probe_copies(planned)))
        + memory_budget::kHostProcessOverheadBytes;
    // 2026-09-10: the same flat-tree and output-cache terms the pre-backend
    // hard gate charges (build_footprint / total_host_bytes). Without them
    // this gate said "fits" up to ~230 MB past the budget and the hard gate
    // then threw instead of collapsing — 7 bundle spots at 6.05–6.12 GB vs
    // the 6.00 GB default died that way. The cache estimate mirrors
    // build_footprint exactly (same cap rule, same floor).
    host_needed += memory_budget::bytes_for_flat_tree(stats.total_nodes, stats.total_edges)
        + ((planned == BackendType::GPU)
               ? memory_budget::bytes_for_gpu_host_index_tables(stats.total_nodes)
               : 0);
    if (config_.emit_strategy_tree) {
        const uint64_t ev_cache_cap =
            config_.memory_budget.strategy_tree_max_nodes > 0
                ? std::min<uint64_t>(player_nodes,
                                     config_.memory_budget.strategy_tree_max_nodes)
                : player_nodes;
        host_needed += bytes_for_strategy_tree_ev_cache(ev_cache_cap, nc)
            + bytes_for_json_response(std::min<uint64_t>(
                  player_nodes, config_.memory_budget.strategy_tree_max_nodes));
    } else {
        host_needed += memory_budget::kNoTreeJsonFloorBytes;
    }

    uint64_t device_needed = 0, device_budget = 0;
    if (planned == BackendType::GPU) {
        // Device TOTAL, not state alone: tree metadata, level schedule and
        // allocator granularity are real VRAM the prepare claims (review
        // round 2 P1-3 — same formula as the pre-backend VRAM ceiling, so
        // the two gates cannot disagree). PR-4: the dense-upload term
        // follows the terminal plan. Budget: explicit --gpu-memory-mb, else
        // probe free VRAM with the same 0.80 headroom GpuBackend applies; a
        // 0 probe (no device / driver failure) skips the device check and
        // leaves it to the existing prepare error paths.
        device_needed = street ? street->device_bytes : bytes_for_gpu_device_total(
            total_n, stats.total_edges, player_slots, tables, nc,
            device_dense_upload, gpu_materializes_strategy(),
            stats.value_rows, memory_budget::gpu_value_regions(config_.alternating_updates),
            equity_tables, signed_count_tables);
        device_budget = config_.memory_budget.gpu_bytes > 0
            ? config_.memory_budget.gpu_bytes
            : static_cast<uint64_t>(
                  static_cast<double>(gpu_free_bytes()) * 0.80);
        host_needed +=
            memory_budget::bytes_for_gpu_host_overhead(device_needed);
    } else {
        host_needed += bytes_for_cpu_state_compact(
            player_slots, nc, cpu_materializes_strategy(), q16, total_n)
            + cpu_backend_host_bytes(planned, total_n, tables, stats.dfs_scratch_rows);
        if (cpu_uses_level_flats()) {
            host_needed += bytes_for_levelized_cpu_extra(total_n, nc);
        }
    }

    const uint64_t host_budget = config_.memory_budget.host_bytes;
    EnumeratedFit f;
    if (device_budget > 0 && device_needed > device_budget) {
        f.fits = false; f.needed = device_needed; f.budget = device_budget;
        f.label = "VRAM";
    } else if (host_budget > 0 && host_needed > host_budget) {
        f.fits = false; f.needed = host_needed; f.budget = host_budget;
        f.label = "host RAM";
    }
    return f;
}

inline std::unique_ptr<StreetBackend> Solver::plan_street(
    const EnumeratedProjection& proj, BackendType planned, bool classic_exact)
{
    using Kernel = SolverConfig::GpuKernel;
    const bool forced = config_.gpu_kernel == Kernel::STREET;
    const double work = static_cast<double>(proj.nodes) * iso_.num_canonical
        * std::min(config_.max_iterations, 200);
    std::unique_ptr<StreetBackend> street;
    std::string why;
    if (planned != BackendType::GPU) {
        why = "not a GPU solve";
    } else if (config_.gpu_kernel == Kernel::CLASSIC) {
        why = "--gpu-kernel classic";
    } else if (config_.iso_mode != IsoMode::Exact || forced_iso_ != nullptr) {
        why = "merged hand classes";
    } else if (!config_.node_locks.empty()) {
        why = "node locks";
    } else if (config_.dcfr_schedule != SolverConfig::DcfrSchedule::POSTFLOP_STYLE ||
               !config_.alternating_updates) {
        why = "not the default CFR schedule";
    } else if (config_.state_precision != SolverConfig::StatePrecision::AUTO) {
        why = "--state-precision";
    } else if (!forced && classic_exact && work < kStreetAutoMinWork) {
        why = "a small spot";
    } else {
        try {
            street = plan_street_backend(config_);
            if (street->nodes != proj.nodes) {
                throw std::logic_error("its tree has " + std::to_string(street->nodes) +
                    " nodes, not " + std::to_string(proj.nodes));
            }
            if (!forced && ((classic_exact && work / kClassicWorkPerSecond < 0.5 * street->compile_seconds) ||
                            street->compile_seconds > kStreetMaxCompileSeconds)) {
                throw std::runtime_error("compiling for this menu takes about " +
                    std::to_string(std::lround(street->compile_seconds)) + " s");
            }
            const EnumeratedFit fit = check_enumerated_fit(
                planned, proj.tables, proj.player_nodes, proj.player_slots,
                estimated_host_matchup_bytes(proj.tables, terminal_dense_forced(),
                    config_.force_cpu_postsolve ? proj.equity_tables : 0),
                false, 0, 0, proj.stats, false, street.get());
            if (!fit.fits) {
                throw std::runtime_error("needs " + std::to_string(fit.needed >> 20) +
                    " MB of " + fit.label + ", " + std::to_string(fit.budget >> 20) +
                    " MB available");
            }
        } catch (const std::exception& e) {
            why = e.what();
        }
    }
    if (why.empty()) return street;
    if (forced) throw std::invalid_argument("--gpu-kernel street: " + why);
    street_reject_ = why;
    return nullptr;
}

inline SolverResult Solver::solve(ProgressCallback progress_cb) {
    using Clock = std::chrono::high_resolution_clock;

    auto start_time = Clock::now();
    auto stage_start = start_time;
    SolverTiming timing;
    timing.postsolve_threads = config_.parallel_postsolve
        ? detail::effective_postsolve_threads(config_.postsolve_threads)
        : 1;
    actual_iterations_run_ = 0;
    convergence_probes_.clear();
    strategy_ = {};   // may view the backend this solve replaces
    state_q16_ = config_.state_precision == SolverConfig::StatePrecision::INT16;
    auto_cpu_exact_ = false;
    street_ = false;
    street_reject_ = "not a flop";

    auto elapsed_since = [](Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<float, std::milli>(end - begin).count();
    };

    // Phase 2 (10-point plan): isomorphism first, so the tree builder can
    // make a byte-based runout-enumeration decision (needs nc to estimate
    // matchup table size). compute_isomorphism is pure and only reads the
    // flop/turn/river board cards already in config_, so reordering is safe.
    stage_start = Clock::now();
    iso_ = forced_iso_ ? *forced_iso_
                       : compute_isomorphism(config_.board.data(), config_.board_size,
                                             &iso_constraints(), config_.iso_mode);
    auto stage_end = Clock::now();
    timing.isomorphism_ms = elapsed_since(stage_start, stage_end);

    // Step 1: reach probabilities. Runs before the BUILDER (A4-host inc 4)
    // and therefore before precompute (inc 3): both price the matchup tables,
    // and whether those tables are dense or rank-only depends on the root
    // ranges — the CPU backends' narrow-range terminal kernels have no
    // blocker route. Pure function of iso_ + config_ ranges, so the move is
    // order-independent.
    stage_start = Clock::now();
    initialize_reach_probs();
    // B1b inc 2: drop the canonical slots neither player holds. Every
    // nc-factored buffer and the nc² matchup tables shrink with the index
    // space. Placed between the reaches (which decide liveness) and the
    // builder (which prices bytes from nc).
    compact_index_space();
    stage_end = Clock::now();
    timing.reach_init_ms = elapsed_since(stage_start, stage_end);
    // 2026-09-09 audit: a solve with no card-compatible hand pair would
    // report every EV as 0/0 and a perfectly "converged" 0% exploitability.
    // Refuse it up front (decomposition subgames opt out — see the flag).
    if (!config_.allow_unreachable_ranges && legal_joint_mass() <= 0.0) {
        throw std::runtime_error(
            "No card-compatible matchup between the OOP and IP ranges on this "
            "board (every OOP hand shares a card with every IP hand, or a "
            "range is empty). Nothing to solve.");
    }

    // Step 2: tree (now with memory-budget-aware runout cap)
    stage_start = Clock::now();
    const TerminalRepresentationPlan step2_plan =
        plan_terminal_representation(config_, iso_);
    const bool step2_host_dense = host_dense_matchup_required(
        step2_plan, iso_, oop_reach_, ip_reach_);
    GameTreeBuilder builder(config_);
    builder.set_runout_group(iso_.runout_perms);
    builder.set_memory_policy(
        iso_.num_canonical,
        config_.memory_budget,
        matchup_bytes_per_cell(config_, iso_),
        step2_host_dense);
    // ① collapse gate, PROJECTED (2026-09-10). The measured gate further
    // down needs the ENUMERATED tree built first — 1.1M–27.6M nodes (5–6 s)
    // plus precompute over ~1,225 rank tables (3 s) on a rainbow flop that
    // is then thrown away: ~90% of a Fast-mode solve's wall time once the
    // GPU iterations take 0.6 s. The collapsed tree costs milliseconds and
    // determines the enumerated one exactly (project_enumerated_tree), so
    // price that first and skip the enumerated build when it cannot fit.
    // The measured gate stays the authority on every tree that IS built —
    // it also sees the REFINED terminal plan, whose only possible move
    // (RankBlockerOnly → dense) adds bytes, so this pre-check can only
    // ever skip a build the measured gate would have collapsed anyway.
    std::string state_gate_diag;
    bool projected_collapse = false;
    std::unique_ptr<StreetBackend> street;
    float street_start_ms = 0.0f;
    if (config_.board_size == 3) {
        GameTreeBuilder probe(config_);
        probe.set_runout_group(iso_.runout_perms);
        probe.set_memory_policy(
            iso_.num_canonical,
            config_.memory_budget,
            matchup_bytes_per_cell(config_, iso_),
            step2_host_dense);
        probe.set_force_runout_collapse(true);
        FlatGameTree collapsed = probe.build();
        const EnumeratedProjection proj =
            project_enumerated_tree(collapsed, probe.range_perms());
        BackendType planned = backend_type_;
        if (planned == BackendType::AUTO) {
            planned = should_auto_select_gpu(config_, proj.nodes, proj.tables)
                      ? BackendType::GPU : BackendType::CPU;
        }
        const EnumeratedFit fit = fit_enumerated_auto(
            planned, proj.tables, proj.player_nodes, proj.player_slots,
            estimated_host_matchup_bytes(proj.tables, step2_host_dense,
                                         proj.equity_tables),
            step2_plan.device_dense_upload, proj.equity_tables,
            signed_count_device_tables(step2_plan, proj.tables), proj.stats);
        street = plan_street(proj, planned, fit.fits && !auto_cpu_exact_);
        if (street) {
            const auto street_start = Clock::now();
            backend_.reset();   // the device memory of a previous solve
            try {
                street->start();
            } catch (const std::exception& e) {
                if (config_.gpu_kernel == SolverConfig::GpuKernel::STREET) throw;
                street_reject_ = e.what();
                street.reset();
            }
            street_start_ms = elapsed_since(street_start, Clock::now());
        }
        if (street) {
            street_ = true;
            state_q16_ = auto_cpu_exact_ = false;   // the classic kernel's answers
            builder.set_memory_policy(iso_.num_canonical, config_.memory_budget,
                                      matchup_bytes_per_cell(config_, iso_),
                                      /*host_dense_matchup=*/false);
        } else if (!fit.fits) {
            char buf[320];
            snprintf(buf, sizeof(buf),
                "Enumerated runout tree needs ~%.2f GB %s "
                "(N=%llu nodes, nc=%u, tables=%llu) but only %.2f GB is available - "
                "collapsed runouts instead (turn/river equity approximated).",
                static_cast<double>(fit.needed) / (1024.0 * 1024.0 * 1024.0),
                fit.label,
                static_cast<unsigned long long>(proj.nodes),
                static_cast<unsigned>(iso_.num_canonical),
                static_cast<unsigned long long>(proj.tables),
                static_cast<double>(fit.budget) / (1024.0 * 1024.0 * 1024.0));
            state_gate_diag = buf;
            tree_ = std::move(collapsed);
            projected_collapse = true;
        }
    } else if (config_.gpu_kernel == SolverConfig::GpuKernel::STREET) {
        throw std::invalid_argument("--gpu-kernel street: " + street_reject_);
    }
    if (!projected_collapse) tree_ = builder.build();
    // A collapsed tree (the projection above or the builder's own runout
    // gate) is small: its state precision is decided afresh (AUTO from float),
    // and AUTO picks its backend by size again.
    if (tree_.runout_approximated) {
        state_q16_ = config_.state_precision == SolverConfig::StatePrecision::INT16;
        auto_cpu_exact_ = false;
    }
    stage_end = Clock::now();
    timing.tree_build_ms = elapsed_since(stage_start, stage_end) - street_start_ms;
    timing.tree_nodes = tree_.total_nodes;
    timing.tree_edges = tree_.total_edges;

    // Step 3: precompute matchup matrix + node locks
    stage_start = Clock::now();
    precompute_matchups();

    // PR-4: refine the terminal plan with the REAL per-runout rank tables.
    // Every consumer below — the ① state gate, the pre-backend footprint,
    // make_context() and the resources telemetry — reads this one decision.
    // A4-host inc 3 hangs the "were the tables we skipped actually needed?"
    // re-check off the same call, so the two can never be done separately.
    auto refine_plan_and_ensure_tables = [&]() {
        terminal_plan_ = refine_terminal_plan(
            plan_terminal_representation(config_, iso_),
            iso_, matchup_original_ranks_per_runout_,
            static_cast<uint32_t>(matchup_ev_per_runout_.size()));
        // ORDERING TRAP: precompute had to decide on the STATIC plan because
        // refinement needs the rank tables it builds. If refinement demoted
        // RankBlockerOnly → dense (the rare "no runout produced valid blocker
        // metadata" edge) the skipped tables ARE needed — rebuild them here
        // rather than run on tables that were never built.
        if (!matchup_dense_materialized_ &&
            terminal_plan_.representation !=
                TerminalRepresentation::RankBlockerOnly) {
            precompute_matchups(/*force_dense=*/true);
            terminal_plan_ = refine_terminal_plan(
                plan_terminal_representation(config_, iso_),
                iso_, matchup_original_ranks_per_runout_,
                static_cast<uint32_t>(matchup_ev_per_runout_.size()));
        }
        // Invariant: without the dense tables the postsolve sweeps must take
        // the blocker path (A4 inc 1+2). Fail loudly — a silent fallback here
        // would read empty tables.
        if (!matchup_dense_materialized_ && !postsolve_blocker_enabled()) {
            throw std::runtime_error(
                std::string("internal: dense matchup tables were skipped but "
                            "postsolve would read them (terminal plan ") +
                terminal_plan_.label() + ")");
        }
    };
    refine_plan_and_ensure_tables();

    // ── Post-v1.9.0 roadmap ①: state-aware collapse gate ─────────────────
    // The builder's runout gate models MATCHUP bytes only. A monotone flop's
    // tiny nc (~344) sneaks its matchup projection under that cap, the tree
    // fully enumerates, and the un-modeled per-node CFR state (scales with
    // total_nodes × nc) can land at 61-145 GB — which no backend can
    // allocate: GPU throws at prepare (the app then retries on CPU), CPU
    // trips the host gate and rejects. Rainbow flops were only ever
    // protected coincidentally (their matchup projection is also huge).
    // Measure the ENUMERATED tree's real footprint against the planned
    // backend's budget while collapsing is still possible, and rebuild
    // collapsed when it cannot fit. Flop boards only — the collapse
    // fallback exists at flop-level chance gates.
    //
    // Runs AFTER precompute_matchups on purpose: the table count must be
    // the deduplicated matchup_ev_per_runout_.size() — a chance-children
    // proxy over-counts ~30× on iso-engaged boards (every betting line
    // re-lists the same canonical runouts) and would collapse boards that
    // actually fit. The wasted precompute on a gated board is bounded by
    // the builder's own matchup cap (≤ host_bytes/2).
    if (!street && !tree_.runout_approximated && config_.board_size == 3) {
        const uint64_t nc      = iso_.num_canonical;
        const uint64_t tables  = std::max<uint64_t>(matchup_ev_per_runout_.size(), 1);
        uint64_t player_n = 0;
        uint64_t player_slots = 0;  // Σ num_children over player nodes (B1a compact)
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            auto t = static_cast<NodeType>(tree_.node_types[n]);
            if (t == NodeType::PLAYER_OOP || t == NodeType::PLAYER_IP) {
                ++player_n;
                player_slots += tree_.num_children[n];
            }
        }

        // Which backend would this solve actually run on? Same call the
        // real AUTO resolution below makes, so the answer cannot diverge.
        BackendType planned = backend_type_;
        if (planned == BackendType::AUTO) {
            planned = should_auto_select_gpu(
                          config_, tree_, matchup_ev_per_runout_.size())
                      ? BackendType::GPU : BackendType::CPU;
        }

        const EnumeratedFit fit = fit_enumerated_auto(
            planned, tables, player_n, player_slots, host_matchup_bytes(),
            terminal_plan_.device_dense_upload, matchup_equity_count(),
            signed_count_device_tables(terminal_plan_, tables),
            tree_stats(tree_));
        if (!fit.fits) {
            const uint64_t shown_needed = fit.needed;
            const uint64_t shown_budget = fit.budget;
            const char* shown_label = fit.label;
            char buf[320];
            snprintf(buf, sizeof(buf),
                "Enumerated runout tree needs ~%.2f GB %s "
                "(N=%u nodes, nc=%u, tables=%u) but only %.2f GB is available - "
                "collapsed runouts instead (turn/river equity approximated).",
                static_cast<double>(shown_needed) / (1024.0 * 1024.0 * 1024.0),
                shown_label,
                tree_.total_nodes, static_cast<unsigned>(nc),
                static_cast<unsigned>(tables),
                static_cast<double>(shown_budget) / (1024.0 * 1024.0 * 1024.0));
            state_gate_diag = buf;

            GameTreeBuilder collapsed_builder(config_);
            collapsed_builder.set_memory_policy(
                iso_.num_canonical,
                config_.memory_budget,
                matchup_bytes_per_cell(config_, iso_),
                host_dense_matchup_required(
                    plan_terminal_representation(config_, iso_),
                    iso_, oop_reach_, ip_reach_));
            collapsed_builder.set_force_runout_collapse(true);
            tree_ = collapsed_builder.build();
            timing.tree_nodes = tree_.total_nodes;
            timing.tree_edges = tree_.total_edges;
            precompute_matchups();  // re-key matchup_idx for the new tree
            // Re-refine the terminal plan against the COLLAPSED tree's
            // runout tables (the representation can't flip — iso is
            // board-level — but the blocker-metadata validity term scans
            // the freshly rebuilt rank tables).
            refine_plan_and_ensure_tables();
        }
    }

    stage_end = Clock::now();
    timing.precompute_matchups_ms = elapsed_since(stage_start, stage_end);
    timing.matchup_tables = static_cast<uint32_t>(matchup_ev_per_runout_.size());

    stage_start = Clock::now();
    resolve_node_locks();
    stage_end = Clock::now();
    timing.node_locks_ms = elapsed_since(stage_start, stage_end);

    // ----------------------------------------------------------------
    // Sprint 1 (resource policy guide): pre-backend budget gate.
    // This is the single point where we say "we will / won't / can't"
    // BEFORE the backend allocates the regrets / strategy_sum / device
    // arrays that dominate per-iteration memory. Three outcomes:
    //   - OK         → keep selected_backend, proceed to prepare()
    //   - downgrade  → AUTO+GPU → CPU, record fallback_reason
    //   - reject     → throw structured runtime_error (main.cpp emits JSON)
    // ----------------------------------------------------------------
    SolveFootprintEstimate gate_est;
    uint32_t gate_player_nodes = 0;  // reused below for the JSON-cap auto-action
    // Raw footprint components, backend-independent. The final footprint is
    // assembled by build_footprint() below AFTER backend resolution and all
    // fallbacks (review round 2 P1-2).
    uint64_t comp_matchup = 0, comp_cpu_state = 0, comp_cpu_state_q16 = 0, comp_gpu_state = 0;
    uint64_t comp_device_total = 0, comp_final_strategy = 0;
    uint64_t comp_tree_ev = 0, comp_json = 0;
    {
        const uint64_t nc      = iso_.num_canonical;
        const uint64_t total_n = tree_.total_nodes;
        uint64_t gate_player_slots = 0;  // Σ num_children over player nodes
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            auto t = static_cast<NodeType>(tree_.node_types[n]);
            if (t == NodeType::PLAYER_OOP || t == NodeType::PLAYER_IP) {
                ++gate_player_nodes;
                gate_player_slots += tree_.num_children[n];
            }
        }
        // A4-host inc 3: the honest host cost of the tables as built.
        comp_matchup = host_matchup_bytes();
        comp_cpu_state = bytes_for_cpu_state_compact(
            gate_player_slots, nc, cpu_materializes_strategy());
        // 2026-10-08: the same state in 16 bits (state_q16_ picks; 16 bits
        // runs only where the level flats below do not exist).
        comp_cpu_state_q16 = bytes_for_cpu_state_compact(
            gate_player_slots, nc, cpu_materializes_strategy(), true, total_n);
        // v1.7.0: levelized backend pre-allocates 3 × total_nodes × nc
        // floats (reach_oop_, reach_ip_, value_) on top of the reference
        // state. Only counted into the final footprint on CPU backends.
        if (cpu_uses_level_flats()) {
            comp_cpu_state += bytes_for_levelized_cpu_extra(total_n, nc);
        }
        const uint64_t gpu_value_rows_est = gpu_value_rows(tree_);
        comp_gpu_state = bytes_for_gpu_state_compact(
            total_n, gate_player_slots, nc, gpu_materializes_strategy(),
            gpu_value_rows_est, memory_budget::gpu_value_regions(config_.alternating_updates));
        // Review round 2 P1-3: the VRAM ceiling gates on the device TOTAL
        // (state + matchup upload + tree metadata + levels + reserve), not
        // state alone — a dense turn solve measurably exceeded the user's
        // --gpu-memory-mb while the state-only check said "ok". PR-4: the
        // upload term follows the refined terminal plan (singleton-iso
        // boards skip the dense upload entirely).
        comp_device_total = bytes_for_gpu_device_total(
            total_n, tree_.total_edges, gate_player_slots,
            matchup_ev_per_runout_.size(), nc,
            terminal_plan_.device_dense_upload, gpu_materializes_strategy(),
            gpu_value_rows_est, memory_budget::gpu_value_regions(config_.alternating_updates),
            matchup_equity_count(),
            signed_count_device_tables(terminal_plan_, matchup_ev_per_runout_.size()));
        // Peak-host lifetime terms (P1-1): the materialized final strategy
        // (one copy since 2026-10-07).
        comp_final_strategy = bytes_for_final_strategy(
            gate_player_slots, nc, gate_player_nodes);
        if (street) {
            comp_gpu_state      = street->state_bytes;
            comp_device_total   = street->device_bytes;
            comp_final_strategy = street->host_bytes;
        }

        // Output plan (review round 2): only price the navigation cache +
        // full JSON when the caller will emit them. A --no-strategy-tree
        // solve still produces a small result JSON — floor it instead.
        if (config_.emit_strategy_tree) {
            // EV cache estimate must use the SAME cap as build_strategy_tree
            // applies in VISIBLE mode (cap=0 means "use full count").
            const uint64_t ev_cache_cap =
                config_.memory_budget.strategy_tree_max_nodes > 0
                    ? std::min<uint64_t>(gate_player_nodes,
                                         config_.memory_budget.strategy_tree_max_nodes)
                    : gate_player_nodes;
            comp_tree_ev = bytes_for_strategy_tree_ev_cache(ev_cache_cap, nc);
            comp_json    = bytes_for_json_response(
                std::min<uint64_t>(gate_player_nodes,
                                   config_.memory_budget.strategy_tree_max_nodes));
        } else {
            comp_json = memory_budget::kNoTreeJsonFloorBytes;
        }
    }

    const uint64_t tree_dfs_rows =
        LevelizedCpuBackend::dfs_scratch_rows(tree_, planned_cpu_threads());

    // Assemble the footprint for a given EXECUTING backend. Review round 2
    // P1-2: the footprint must be (re)built from the FINAL backend after
    // AUTO resolution and every fallback — pricing against a predicted
    // backend that later changed left a downgraded CPU solve gated (and
    // reported) with cpu_state = 0 and budget_decision = "gpu_oom_likely".
    auto build_footprint = [&](BackendType final_be) {
        SolveFootprintEstimate e;
        e.matchup_tables_bytes   = comp_matchup;
        e.cpu_state_bytes        = (final_be == BackendType::GPU) ? 0
                                 : (state_q16_ ? comp_cpu_state_q16 : comp_cpu_state);
        e.gpu_state_bytes        = (final_be == BackendType::GPU) ? comp_gpu_state : 0;
        e.device_total_bytes     = (final_be == BackendType::GPU) ? comp_device_total : 0;
        e.final_strategy_bytes   = final_strategy_is_view(final_be) ? 0 : comp_final_strategy;
        e.gpu_backend            = (final_be == BackendType::GPU);
        // A HOST-side probe calls finalize(), which materializes a whole
        // extra strategy copy well before the real finalize does; GPU
        // probes are device-only since 2026-09-10 (see host_probe_copies).
        e.exploit_probe_runs     = host_probe_copies(final_be);
        e.flat_tree_bytes        = memory_budget::bytes_for_flat_tree(
            tree_.total_nodes, tree_.total_edges)
            + ((final_be == BackendType::GPU)
                   ? memory_budget::bytes_for_gpu_host_index_tables(
                         tree_.total_nodes)
                   : 0);
        // A4-host inc 4: the CUDA host overhead scales with the device
        // footprint (WDDM backing store), so it is derived from the same
        // device total this footprint carries — not a flat constant.
        e.process_overhead_bytes = memory_budget::kHostProcessOverheadBytes
            + (final_be == BackendType::GPU
                   ? memory_budget::bytes_for_gpu_host_overhead(comp_device_total)
                   : cpu_backend_host_bytes(final_be, tree_.total_nodes,
                                            matchup_ev_per_runout_.size(),
                                            tree_dfs_rows));
        e.strategy_tree_ev_bytes = comp_tree_ev;
        e.json_response_bytes    = comp_json;
        return e;
    };

    std::string fallback_reason = gpu_downgrade_reason_;  // surfaced into result.resources below.

    // Polish #4: JSON cap as ACTION (not just diagnostic).
    //   If the estimated JSON response would exceed json_bytes, lower
    //   strategy_tree_max_nodes BEFORE the gate runs so we never fail the
    //   budget check on a problem we can solve by emitting fewer cached
    //   nodes. The runtime solve quality is unchanged — only the size of
    //   the navigation cache shrinks.
    //
    //   Formula matches the per-node estimate in bytes_for_json_response()
    //   (256 path overhead + 169×32 opp range + 169×64 strategy+EV ≈ 16 KB).
    //   We multiply by 0.75 to leave headroom for the schema fields not
    //   captured by the estimate (action_labels, dealt_cards, runout_options).
    //
    //   Floor at 50 nodes — anything less makes the navigation cache
    //   useless. If the budget can't even fit 50 nodes the existing gate
    //   will reject anyway with a clear "JSON budget too small" diagnostic.
    std::string auto_reduce_diag;
    if (config_.emit_strategy_tree &&
        config_.memory_budget.json_bytes > 0 &&
        comp_json > config_.memory_budget.json_bytes) {
        constexpr uint64_t kPerNodeBytes = 256 + 169 * 32 + 169 * 32 * 2;  // ≈ 16,480
        constexpr double   kSafetyFactor = 0.75;
        const uint64_t safe_nodes_64 = static_cast<uint64_t>(
            static_cast<double>(config_.memory_budget.json_bytes)
            / static_cast<double>(kPerNodeBytes)
            * kSafetyFactor);
        const uint32_t old_cap = config_.memory_budget.strategy_tree_max_nodes;
        const uint32_t safe_cap = static_cast<uint32_t>(
            std::max<uint64_t>(safe_nodes_64, 50ULL));
        const uint32_t new_cap = std::min(old_cap, safe_cap);
        if (new_cap < old_cap) {
            config_.memory_budget.strategy_tree_max_nodes = new_cap;
            config_.strategy_tree_max_nodes               = new_cap;
            // Re-estimate BOTH output terms so the budget check + resources
            // block see the reduced cap.
            comp_json = bytes_for_json_response(
                std::min<uint64_t>(gate_player_nodes, new_cap));
            comp_tree_ev = bytes_for_strategy_tree_ev_cache(
                std::min<uint64_t>(gate_player_nodes, new_cap),
                iso_.num_canonical);

            char buf[256];
            snprintf(buf, sizeof(buf),
                "Auto-reduced strategy tree from %u to %u nodes for %llu MB JSON budget.",
                old_cap, new_cap,
                static_cast<unsigned long long>(
                    config_.memory_budget.json_bytes / (1024ULL * 1024ULL)));
            auto_reduce_diag = buf;
        }
    }

    // Step 4: create backend. AUTO uses a size-aware heuristic because the
    // CUDA path has a meaningful fixed cost on small/medium solves.
    stage_start = Clock::now();
    BackendType selected_backend = backend_type_;
    if (backend_type_ == BackendType::AUTO) {
        // 2026-10-15: an enumerated flop the ① gate sent to the CPU stays there.
        const bool want_gpu = street || (!auto_cpu_exact_ && should_auto_select_gpu(
            config_, tree_, matchup_ev_per_runout_.size()));
        selected_backend = want_gpu ? BackendType::GPU : BackendType::CPU;
        if (auto_cpu_exact_) fallback_reason = auto_cpu_exact_reason_;

        // v1.2.2: when AUTO falls back to CPU because GPU is rejected
        // (no device / CC too low / driver issue), surface the actual
        // reason in fallback_reason. Without this, users with eg a
        // GTX 1070 (CC 6.1, fully capable) would silently end up on CPU
        // for a deep turn solve and wonder why it takes 30 minutes.
        // Empty reason means "GPU was usable, just picked CPU due to
        // size heuristic" — don't mislead the user with that case.
        if (!want_gpu && !auto_cpu_exact_) {
            std::string r = cuda_gpu_reject_reason();
            if (!r.empty()) {
                fallback_reason = std::move(r);
            }
        }
    }

    // GPU budget check. `gpu_bytes == 0` means "let backend probe at
    // runtime" — we don't reject in that case (host can't predict free
    // VRAM accurately for arbitrary devices). When a budget IS set, the
    // ceiling compares the device TOTAL (state + matchup upload + tree
    // metadata + levels + reserve — review round 2 P1-3; the old
    // state-only check let dense turn solves exceed the user's ceiling):
    //   - Explicit `--backend gpu` + over budget → reject hard.
    //   - AUTO + over budget → downgrade to CPU, record reason.
    if (selected_backend == BackendType::GPU &&
        config_.memory_budget.gpu_bytes > 0 &&
        comp_device_total > config_.memory_budget.gpu_bytes) {
        char msg[448];
        snprintf(msg, sizeof(msg),
            "GPU device-total estimate %.2f GB exceeds VRAM budget %.2f GB "
            "(state=%.1f MB, non-state=%.1f MB, N=%u nodes, nc=%u). ",
            static_cast<double>(comp_device_total) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(config_.memory_budget.gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(comp_gpu_state) / (1024.0 * 1024.0),
            static_cast<double>(comp_device_total - comp_gpu_state) / (1024.0 * 1024.0),
            tree_.total_nodes, static_cast<unsigned>(iso_.num_canonical));

        if (backend_type_ == BackendType::AUTO) {
            // Downgrade. Don't fail the solve.
            selected_backend = BackendType::CPU;
            fallback_reason = std::string(msg) + "Auto-downgraded to CPU.";
        } else {
            // Explicit --backend gpu. Refuse so the user can decide.
            throw std::runtime_error(std::string(msg) +
                "Use --backend cpu, --backend auto, or raise --gpu-memory-mb.");
        }
    }

    // Backend is FINAL from here — assemble the execution footprint from it
    // (review round 2 P1-2: any earlier footprint priced a PREDICTED
    // backend; after an AUTO downgrade that left the CPU solve gated with
    // cpu_state=0 and reported budget_decision="gpu_oom_likely").
    check_state_precision_supported(selected_backend);
    if (!state_q16_supported(selected_backend)) state_q16_ = false;
    gate_est = build_footprint(selected_backend);
    // 2026-10-08: AUTO state precision on the trees the ① gate does not see
    // (turn and river roots, collapsed flops): 16 bits when float does not
    // fit the host budget. If neither fits, the error below prices 16 bits.
    if (config_.state_precision == SolverConfig::StatePrecision::AUTO &&
        !state_q16_ && state_q16_supported(selected_backend) &&
        config_.memory_budget.host_bytes > 0 &&
        gate_est.total_host_bytes() > config_.memory_budget.host_bytes) {
        state_q16_ = true;
        gate_est = build_footprint(selected_backend);
    }

    // Host PEAK hard gate (review round 2 P1-1: the peak model previously
    // fed only the post-hoc budget_decision diagnostic while the actual
    // throw summed old subtotals — a solve could exceed its host budget and
    // still exit 0/success). One check, on the full lifetime peak:
    // matchup + CPU state (CPU backends) + 2× finalized strategy + process/
    // CUDA-context overhead + output caches.
    if (config_.memory_budget.host_bytes > 0 &&
        gate_est.total_host_bytes() > config_.memory_budget.host_bytes) {
        const bool gpu_final = (selected_backend == BackendType::GPU);
        char msg[768];
        snprintf(msg, sizeof(msg),
            "Estimated peak host RAM %.2f GB exceeds budget %.2f GB "
            "(matchup=%.1f MB, cpu_state=%.1f MB, final_strategy=%.1fx%.1f MB, "
            "overhead=%.1f MB, strategy_tree_ev=%.1f MB, json=%.1f MB). %s",
            static_cast<double>(gate_est.total_host_bytes()) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(config_.memory_budget.host_bytes) / (1024.0 * 1024.0 * 1024.0),
            static_cast<double>(gate_est.matchup_tables_bytes) / (1024.0 * 1024.0),
            static_cast<double>(gate_est.cpu_state_bytes) / (1024.0 * 1024.0),
            gpu_final ? memory_budget::kFinalStrategyCopiesGpu
                      : memory_budget::kFinalStrategyCopiesCpu,
            static_cast<double>(gate_est.final_strategy_bytes) / (1024.0 * 1024.0),
            static_cast<double>(gate_est.process_overhead_bytes) / (1024.0 * 1024.0),
            static_cast<double>(gate_est.strategy_tree_ev_bytes) / (1024.0 * 1024.0),
            static_cast<double>(gate_est.json_response_bytes) / (1024.0 * 1024.0),
            gpu_final
                ? "These buffers are host-side even on a GPU solve - raise "
                  "--host-memory-mb, reduce bet sizes, or lower "
                  "--strategy-tree-max-nodes."
                : "Try --backend gpu to move CFR state to VRAM, raise "
                  "--host-memory-mb, or reduce bet sizes.");
        throw std::runtime_error(msg);
    }

    const double street_iteration_s = street ? street->iteration_seconds : 0.0;
    if (street) backend_ = std::move(street);
    else backend_ = create_backend(selected_backend);
    if (!backend_) backend_ = std::make_unique<CpuBackend>();

    // v1.5.0 Phase 4: if AUTO/CPU resolved to a CPU backend AND user picked
    // the levelized variant, swap in LevelizedCpuBackend instead. The factory
    // doesn't know about cpu_backend_kind (it's a per-solve config detail
    // separate from BackendType selection), so we patch here.
    if (selected_backend != BackendType::GPU &&
        config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED)
    {
        const std::string nm = backend_->name();
        if (nm.find("CPU") != std::string::npos &&
            nm.find("Levelized") == std::string::npos)
        {
            backend_ = std::make_unique<LevelizedCpuBackend>();
        }
    }

    // 2026-09-09 audit P0: build the partial-board equity tables now — after
    // every gate has accepted THIS tree (a collapsed rebuild or a budget
    // reject must never pay for them, and its message must be the one the
    // user sees) and before the backend uploads them.
    {
        const auto eq_start = Clock::now();
        if (all_in_tables_used()) build_equity_tables();
        timing.precompute_matchups_ms += elapsed_since(eq_start, Clock::now());
    }

    stage_start = Clock::now();
    SolverContext ctx = make_context();
    backend_->prepare(ctx);
    stage_end = Clock::now();
    timing.backend_prepare_ms = elapsed_since(stage_start, stage_end) + street_start_ms;
    if (rss_probe_) rss_after_prepare_bytes_ = rss_probe_();

    // Step 5: run DCFR iterations through backend
    //
    // Stop conditions, in priority order each iteration:
    //   1. time_budget     — wall-clock exceeds time_budget_seconds
    //   2. exploit_target  — running-average exploitability <= target,
    //                        sampled every exploitability_check_interval iters
    //                        (only when target_exploitability > 0)
    //   3. iter_cap        — hit max_iterations
    //
    // The exploit_target check finalizes a NON-DESTRUCTIVE snapshot of the
    // running-average strategy and runs best-response on it: CpuBackend
    // finalize() writes only the separate strategy_ buffer (regrets_ /
    // strategy_sum_ / current_strategy_ untouched), and GpuBackend regenerates
    // current_strategy from regrets at the start of every iterate(), so
    // sampling mid-loop never perturbs CFR state. Gated on
    // target_exploitability > 0 — parity tests set it to 0 to force a fixed
    // iteration count and disable interim checks.
    //
    // CFR is anytime — the strategy at any iter N is the running average,
    // useful even if we stop early. So time_budget=300 gives the user
    // "whatever fits in 5 minutes" rather than the previous behavior
    // ("estimated 5 hours, just sit there waiting").
    stage_start = Clock::now();
    std::string early_stop_reason;
    const int exp_check_interval = std::max(1, config_.exploitability_check_interval);
    const bool exploit_early_stop =
        config_.compute_exploitability && config_.target_exploitability > 0.0f;
    // Adaptive cadence: each exploitability check pays a full best-response
    // postsolve pass (hundreds of ms on turn/river trees — measured 352ms on
    // an 8-core box, ~167 CFR iters' worth). A fixed every-N-iters cadence
    // over-probes: when one probe costs as much as ~167 iterations, probing
    // every 50 iters spends most of the solve inside best-response passes, and
    // overshooting the target by a few dozen iters (cheap, and yields a
    // *better* strategy) is far cheaper than an extra probe.
    //
    // So the cadence self-calibrates: first probe at `exp_check_interval` to
    // measure the probe cost, then the next probe is scheduled no sooner than
    // ~2× the probe-cost-in-iters away (and coarser still while far from
    // target). This is bounded below by `exp_check_interval`, so it can never
    // probe MORE often than the old fixed cadence — on slow-per-iter spots
    // (deep river) where a probe is cheap relative to an iteration, it falls
    // back to the base interval automatically. We still only ever STOP on a
    // measured cross, so coarser probing never stops early — it just stops
    // *checking* so wastefully. next_exp_check holds the 1-based iteration
    // (== t+1) at which the next probe is allowed to fire.
    int next_exp_check = exp_check_interval;
    double exploit_probe_overhead_ms = 0.0;  // cumulative probe cost, to back
                                             // it out of the per-iter estimate
    const auto iter_start = Clock::now();
    // 2026-10-06 audit: the GPU backend enqueues iterations asynchronously, so
    // host time runs up to a launch queue's worth of iterations behind the
    // device. The time budget and the progress report are checked on a
    // ~50 ms host tick (the first iteration always reports); on that tick the
    // queue is drained first, so the budget compares DEVICE time — a 2 s
    // budget had run a 4.56 s iteration phase. Checking every iteration is
    // not needed for the budget's accuracy and the per-iteration stderr line
    // cost short GPU iterations up to ~45% of their throughput.
    constexpr float kTickMs = 50.0f;
    auto last_tick = iter_start;
    for (int t = 0; t < config_.max_iterations; ++t) {
        backend_->iterate(t);
        actual_iterations_run_ = t + 1;

        auto tick_now = Clock::now();
        const bool tick = (t == 0) ||
            elapsed_since(last_tick, tick_now) >= kTickMs ||
            (t + 1) == config_.max_iterations;
        if (tick) {
            if (config_.time_budget_seconds > 0) {
                backend_->synchronize();
                tick_now = Clock::now();
            }
            last_tick = tick_now;
            if (config_.time_budget_seconds > 0) {
                const float iter_elapsed_s =
                    elapsed_since(iter_start, tick_now) / 1000.0f;
                if (iter_elapsed_s >= static_cast<float>(config_.time_budget_seconds)) {
                    early_stop_reason = "time_budget";
                    if (progress_cb) {
                        progress_cb(t + 1, 0.0f, elapsed_since(start_time, tick_now));
                    }
                    break;
                }
            }
            if (progress_cb) {
                progress_cb(t + 1, 0.0f, elapsed_since(start_time, tick_now));
            }
        }

        // Exploit-target early-stop: sample running-average exploitability
        // every check interval and stop once it meets the declared target.
        // Skipped on the final iteration (the postsolve pass computes it
        // anyway). finalize() here is a measurement-only snapshot — see the
        // non-destructiveness note above the loop.
        if (exploit_early_stop &&
            (t + 1) >= next_exp_check &&
            (t + 1) < config_.max_iterations) {
            // 2026-10-06 audit: drain the queued GPU iterations BEFORE the
            // probe clock starts. Draining inside it charged up to ~40 queued
            // iterations to probe_ms (982 ms measured for an 82 ms best
            // response), which inflated the adaptive stride to its 16× cap and
            // ran ~5× the needed iterations past the target.
            backend_->synchronize();
            const auto probe_start = Clock::now();
            // 2026-09-10: a GPU probe is answered from device state (see
            // ISolverBackend::finalize_for_probe) — no 75 MB strategy
            // download, no host normalize. strategy_ is cleared so the CPU
            // fallbacks inside compute_exploitability() can never read a
            // stale copy; the real finalize() after the loop rebuilds it.
            // force_cpu_postsolve routes the probe through the CPU traversals,
            // which need the host strategy: the full finalize() + copy then.
            bool device_probe = false;
            strategy_ = {};   // the previous probe's copy: never two alive
            if (!config_.force_cpu_postsolve) {
                device_probe = backend_->finalize_for_probe();
            } else {
                backend_->finalize();
            }
            if (!device_probe) strategy_ = backend_->take_final_strategy();
            solved_ = true;
            const float exploit_pct = compute_exploitability();
            const auto probe_end = Clock::now();
            const double probe_ms = elapsed_since(probe_start, probe_end);
            // Accumulated BEFORE the crossing test: the probe that stops the
            // solve costs real time too, and a time-to-target number that
            // hides its own last measurement is not honest.
            exploit_probe_overhead_ms += probe_ms;
            const float target_pct = config_.target_exploitability * 100.0f;
            // T0/0b: keep the sample. Recorded BEFORE the crossing test so the
            // curve always ends on the point that actually met the target.
            if (config_.record_convergence) {
                ConvergenceProbe probe;
                probe.iteration          = t + 1;
                probe.exploitability_pct = exploit_pct;
                probe.elapsed_ms         = elapsed_since(start_time, probe_end);
                probe.probe_ms           = elapsed_since(probe_start, probe_end);
                convergence_probes_.push_back(probe);
            }
            if (exploit_pct <= target_pct) {
                early_stop_reason = "exploit_target";
                exploitability_pct_ = exploit_pct;
                if (progress_cb) {
                    progress_cb(t + 1, exploit_pct,
                                elapsed_since(start_time, Clock::now()));
                }
                break;
            }
            // Self-calibrating cadence. probe_ms is what this best-response
            // pass cost; per_iter_ms is the clean CFR cost (total iteration
            // wall-time so far minus the probe overhead we've accumulated,
            // divided by iters done). Schedule the next probe ~2× the
            // probe-cost-in-iters out, so probe overhead stays a modest
            // fraction of the segment it covers, and coarsen further while far
            // from target (we clearly aren't about to stop). Floored at the
            // base interval, capped at 16× to keep latency bounded.
            //
            // T0/0b: a benchmark run pins the cadence to the base interval
            // instead, so the overshoot past the target is bounded and the
            // measured time-to-target is reproducible.
            const double clean_iter_ms = std::max(1e-3,
                static_cast<double>(elapsed_since(iter_start, probe_end))
                    - exploit_probe_overhead_ms);
            const double per_iter_ms =
                clean_iter_ms / static_cast<double>(t + 1);
            int stride = static_cast<int>(2.0 * probe_ms / per_iter_ms);
            const float ratio = (target_pct > 0.0f)
                ? (exploit_pct / target_pct) : 1.0f;
            if (ratio > 4.0f) stride *= 2;
            stride = std::min(std::max(stride, exp_check_interval),
                              exp_check_interval * 16);
            if (config_.exploitability_fixed_cadence) stride = exp_check_interval;
            next_exp_check = (t + 1) + stride;
        }

    }
    // The GPU backend no longer waits per iteration; drain the queue here
    // so iterations_ms is the device's time, not the host's enqueue time.
    backend_->synchronize();
    if (early_stop_reason.empty() &&
        actual_iterations_run_ >= config_.max_iterations) {
        early_stop_reason = "iter_cap";
    }
    stage_end = Clock::now();
    timing.iterations_ms = elapsed_since(stage_start, stage_end);
    if (rss_probe_) rss_after_iterations_bytes_ = rss_probe_();

    // v1.8.1+: pull per-phase timing from the backend (defaults to 0.0
    // on backends that don't instrument). Useful for "where does the
    // time go inside iterate()" analysis without re-running with a
    // profiler attached.
    timing.phase_compute_strategy_ms    =
        static_cast<float>(backend_->phase_compute_strategy_ms());
    timing.phase_apply_discount_ms      =
        static_cast<float>(backend_->phase_apply_discount_ms());
    timing.phase_forward_pass_ms        =
        static_cast<float>(backend_->phase_forward_pass_ms());
    timing.phase_backward_pass_oop_ms   =
        static_cast<float>(backend_->phase_backward_pass_oop_ms());
    timing.phase_backward_pass_ip_ms    =
        static_cast<float>(backend_->phase_backward_pass_ip_ms());
    timing.phase_backward_showdown_cpu_ms =
        static_cast<float>(backend_->phase_backward_showdown_cpu_ms());
    timing.phase_backward_fold_cpu_ms     =
        static_cast<float>(backend_->phase_backward_fold_cpu_ms());
    CpuBackendDiagnostics cpu_diag = backend_->cpu_diagnostics();

    // Step 6: finalize (normalize strategy_sum → strategy). A probe's copy
    // is released first and the backend's is taken over, not copied: one
    // finalized strategy is alive here, never two (2026-10-07) — and on the
    // levelized CPU backend none at all, it is read off strategy_sum
    // (2026-10-08, FinalStrategy).
    stage_start = Clock::now();
    strategy_ = {};
    backend_->finalize();
    strategy_ = backend_->take_final_strategy();
    apply_node_locks();
    solved_ = true;
    stage_end = Clock::now();
    timing.finalize_ms = elapsed_since(stage_start, stage_end);
    // Peak-host model checkpoint: the one strategy copy and the backend
    // state are both alive here.
    if (rss_probe_) rss_after_finalize_bytes_ = rss_probe_();

    // When the solve early-stopped on the exploitability target, the final
    // interim probe already computed the exact best-response exploitability on
    // THIS strategy: no iterate() runs after the probe, finalize() is
    // deterministic, and apply_node_locks() — the only post-probe step that can
    // perturb strategy_ — is a no-op without resolved locks. So in the
    // lock-free target-reached case the final best-response pass would just
    // recompute a number we already hold. Skip it (and let combo_evs run
    // uncontended), reusing the probe's exploitability_pct_. Saves a full
    // best-response pass (~150-300ms on turn/river) on every such solve.
    // Not on the street kernel: its finalize() evens out hands that differ
    // only in suits the board does not tell apart, and measuring is ~10 ms.
    const bool exploit_from_probe =
        (early_stop_reason == "exploit_target") && resolved_locks_.empty() && !street_;
    const bool need_final_exploit =
        config_.compute_exploitability && !exploit_from_probe;

    // Step 7: optional post-solve CPU passes (EV + exploitability)
    stage_start = Clock::now();
    if (config_.parallel_postsolve &&
        config_.compute_combo_evs &&
        need_final_exploit) {
        auto ev_future = std::async(std::launch::async, [&]() {
            auto pass_start = Clock::now();
            compute_combo_evs();
            auto pass_end = Clock::now();
            return elapsed_since(pass_start, pass_end);
        });
        auto exploit_future = std::async(std::launch::async, [&]() {
            auto pass_start = Clock::now();
            float exploit = compute_exploitability();
            auto pass_end = Clock::now();
            return std::make_pair(exploit, elapsed_since(pass_start, pass_end));
        });

        timing.combo_evs_ms = ev_future.get();
        auto exploit_result = exploit_future.get();
        exploitability_pct_ = exploit_result.first;
        timing.exploitability_ms = exploit_result.second;
    } else {
        if (config_.compute_combo_evs) {
            auto pass_start = Clock::now();
            compute_combo_evs();
            auto pass_end = Clock::now();
            timing.combo_evs_ms = elapsed_since(pass_start, pass_end);
        } else {
            ev_.assign(iso_.num_canonical, 0.0f);
        }

        if (need_final_exploit) {
            auto pass_start = Clock::now();
            exploitability_pct_ = compute_exploitability();
            auto pass_end = Clock::now();
            timing.exploitability_ms = elapsed_since(pass_start, pass_end);
        } else if (!config_.compute_exploitability) {
            exploitability_pct_ = 0.0f;
        }
        // else: exploit_from_probe — keep the probe's exploitability_pct_;
        // timing.exploitability_ms stays 0 (no recompute happened).
    }
    stage_end = Clock::now();
    timing.postsolve_ms = elapsed_since(stage_start, stage_end);
    timing.total_ms = elapsed_since(start_time, stage_end);

    SolverResult result;
    result.iterations_run      = actual_iterations_run_;
    result.exploitability_pct  = exploitability_pct_;
    result.combo_evs_computed  = config_.compute_combo_evs;
    result.exploitability_computed = config_.compute_exploitability;
    result.runout_approximated = tree_.runout_approximated;
    result.early_stop_reason   = early_stop_reason;
    result.convergence         = std::move(convergence_probes_);
    result.exploit_probe_overhead_ms =
        static_cast<float>(exploit_probe_overhead_ms);
    result.action_labels       = get_action_labels_at(0);
    result.global_strategy     = extract_global_strategy_at(0);
    result.combo_strategies    = extract_combo_strategies_at(0);
    if (config_.compute_combo_evs) {
        result.ev_vector = ev_;  // expose per-canonical-combo OOP EVs
    }
    result.timing              = timing;
    result.cpu_diagnostics     = cpu_diag;

    // Sprint 1 (market-beating plan): every solve fills the resources block
    // with byte estimates and the budget decision so the UI / benchmark can
    // diagnose "where did the RAM go" without re-running with profiling.
    // Reuses gate_est computed before backend allocation.
    {
        SolveResources r;
        r.canonical_combos = board_canonical_combos();
        r.live_combos      = iso_.num_canonical;
        uint32_t player_nodes = 0;
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            auto t = static_cast<NodeType>(tree_.node_types[n]);
            if (t == NodeType::PLAYER_OOP || t == NodeType::PLAYER_IP) ++player_nodes;
        }
        r.player_nodes = player_nodes;
        r.tree_nodes   = tree_.total_nodes;

        r.estimated_matchup_bytes        = gate_est.matchup_tables_bytes;
        r.estimated_cpu_state_bytes      = gate_est.cpu_state_bytes;
        r.estimated_gpu_state_bytes      = gate_est.gpu_state_bytes;
        // Device-side dense matchup upload (EV + valid float matrices) —
        // 8 bytes/cell, vs matchup_bytes_per_cell() which prices the host
        // copy (adds the category byte and, under signed compression, the
        // int8 count matrix). PR-4: zero when the refined plan says the
        // rank-blocker serves every terminal (no dense upload happens).
        r.estimated_gpu_matchup_bytes    = street_ ? 0 : (terminal_plan_.device_dense_upload
            ? bytes_for_matchup_tables(
                  matchup_ev_per_runout_.size(), iso_.num_canonical,
                  2ULL * sizeof(float))
            : 0)
            + bytes_for_equity_tables(matchup_equity_count(), iso_.num_canonical)
            + signed_count_device_tables(terminal_plan_, matchup_ev_per_runout_.size())
                  * static_cast<uint64_t>(iso_.num_canonical) * iso_.num_canonical;
        r.matchup_equity_tables          = all_in_tables_used() ? matchup_equity_count() : 0;
        r.terminal_representation        = terminal_plan_.label();
        r.host_dense_matchup             = matchup_dense_materialized_;
        r.estimated_strategy_tree_bytes  = gate_est.strategy_tree_ev_bytes;
        r.estimated_json_bytes           = gate_est.json_response_bytes;
        r.estimated_peak_host_bytes      = gate_est.total_host_bytes();
        r.estimated_device_total_bytes   = gate_est.device_total_bytes;
        r.estimated_overhead_bytes       = gate_est.process_overhead_bytes;
        // Measured (not estimated) numbers from the backend that actually
        // ran. 0 when the backend doesn't instrument them.
        if (backend_ != nullptr) {
            r.allocated_state_bytes        = backend_->allocated_state_bytes();
            r.allocated_device_total_bytes = backend_->allocated_device_total_bytes();
            r.measured_peak_vram_bytes     = backend_->measured_peak_vram_bytes();
        }
        r.measured_rss_after_prepare_bytes    = rss_after_prepare_bytes_;
        r.measured_rss_after_iterations_bytes = rss_after_iterations_bytes_;
        r.measured_rss_after_finalize_bytes   = rss_after_finalize_bytes_;

        r.host_budget_bytes        = config_.memory_budget.host_bytes;
        r.gpu_budget_bytes         = config_.memory_budget.gpu_bytes;
        r.strategy_tree_max_nodes  = config_.memory_budget.strategy_tree_max_nodes;

        BudgetDecision d = evaluate_budget(gate_est, config_.memory_budget);
        r.budget_decision            = budget_decision_str(d);
        if (d != BudgetDecision::OK) {
            r.diagnostic = format_budget_failure(d, gate_est, config_.memory_budget);
        }
        // Polish #4: when the JSON cap auto-reduced strategy_tree_max_nodes,
        // surface that as a diagnostic so the UI can show "tree capped to N
        // nodes for budget" instead of silently emitting a smaller tree.
        // Prepend so the auto-reduce note shows first when there's also a
        // budget failure (the user wants to know what we DID first).
        if (!auto_reduce_diag.empty()) {
            r.diagnostic = r.diagnostic.empty()
                ? auto_reduce_diag
                : auto_reduce_diag + " " + r.diagnostic;
        }
        // Roadmap ①: surface the state-gate collapse (tree rebuilt with
        // collapsed runouts because enumerated CFR state couldn't fit the
        // planned backend). Prepend for the same reason as auto_reduce_diag.
        if (!state_gate_diag.empty()) {
            r.diagnostic = r.diagnostic.empty()
                ? state_gate_diag
                : state_gate_diag + " " + r.diagnostic;
        }
        // Sprint 1: surface the AUTO→CPU downgrade reason recorded by the
        // pre-backend gate. Empty string means no fallback happened.
        r.fallback_reason = fallback_reason;

        // v1.2.2: pre-iteration ETA — seconds per iteration × the iteration
        // cap (CPU and GPU: the measured 2026-09-24 models; ops_per_iteration
        // stays the v1.7.1 nc² count the Exact estimator prices). Goal is distinguishing
        // "30 seconds" from "30 minutes" — that's the wait-cliff users
        // actually need warned about. Detail comments live in
        // memory_budget.h beside the formulas.
        r.ops_per_iteration = ops_per_solve_iteration(
            player_nodes, kOpsModelActions, iso_.num_canonical);
        std::string backend_label;
        if (backend_) {
            backend_label = backend_->name();
        }
        r.backend_for_estimate = backend_label;
        std::string backend_label_lc = backend_label;
        for (auto& ch : backend_label_lc) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        const int cc = (selected_backend == BackendType::GPU)
                       ? cuda_compute_capability() : 0;

        // v1.7.1: resolve cpu_threads_effective BEFORE the ETA estimate so
        // the CPU model prices the team that actually runs (--cpu-threads N).
        uint32_t cpu_eff = 0u;
        if (selected_backend != BackendType::GPU) {
            cpu_eff = (backend_ != nullptr) ? backend_->cpu_threads_effective() : 0u;
            if (cpu_eff == 0u) {
                uint32_t hw = 1u;
#ifdef _OPENMP
                hw = static_cast<uint32_t>(omp_get_max_threads());
#endif
                cpu_eff = resolve_cpu_threads(config_.cpu_threads, hw);
            }
        }

        const double iteration_s = street_ ? street_iteration_s : estimated_iteration_seconds(
            backend_label_lc, cc, cpu_eff, terminal_plan_);
        r.estimated_iteration_ms  = iteration_s * 1000.0;
        r.estimated_solve_seconds =
            estimate_solve_seconds(iteration_s, config_.max_iterations);

        // v1.4.0 Phase 2: CPU mode diagnostics. Empty / 0 on GPU solves so
        // the UI can suppress the CPU-only label there.
        if (selected_backend != BackendType::GPU) {
            r.cpu_simd = cpu_simd::mode_label();
            r.cpu_backend_kind =
                (config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED)
                ? "levelized" : "reference";
            r.cpu_threads_effective = cpu_eff;
        }
        r.state_precision = (state_q16_ || street_) ? "int16" : "f32";
        if (selected_backend == BackendType::GPU) {
            r.gpu_kernel = street_ ? "street" : "classic";
        }
        if (!street_ && (selected_backend == BackendType::GPU || auto_cpu_exact_)) {
            r.gpu_kernel_reason = street_reject_;
        }

        result.resources = std::move(r);
    }
    return result;
}

inline GpuIterationShape Solver::gpu_iteration_shape(
    const TerminalRepresentationPlan& plan) const
{
    GpuIterationShape s;
    s.nodes = tree_.total_nodes;
    s.lanes = iso_.num_canonical;
    if (tree_.total_nodes == 0) return s;
    const bool dense =
        plan.representation == TerminalRepresentation::DenseCategoryValid;
    // Depth-first from the root, carrying the depth (the GPU launches once
    // per depth level) and the cards dealt so far: the dense kernel takes the
    // folds and the COMPLETE-board showdowns, while a showdown short of the
    // river settles in the equity GEMM — the same board-signature rule
    // precompute_matchups() uses.
    struct Visit { uint32_t node; uint32_t depth; uint32_t dealt; };
    std::vector<Visit> stack;
    stack.push_back({0u, 0u, 0u});
    while (!stack.empty()) {
        const Visit v = stack.back();
        stack.pop_back();
        s.depth = std::max(s.depth, v.depth);
        if (static_cast<NodeType>(tree_.node_types[v.node]) == NodeType::TERMINAL) {
            if (dense &&
                (static_cast<TerminalType>(tree_.terminal_types[v.node]) !=
                     TerminalType::SHOWDOWN ||
                 config_.board_size + v.dealt >= 5)) {
                ++s.dense_terminal_rows;
            }
            continue;
        }
        const uint32_t off = tree_.children_offset[v.node];
        for (uint32_t k = 0; k < tree_.num_children[v.node]; ++k) {
            const uint32_t c = tree_.children[off + k];
            const bool dealt_here =
                c < tree_.dealt_card.size() && tree_.dealt_card[c] != 0xFFu;
            stack.push_back({c, v.depth + 1u, v.dealt + (dealt_here ? 1u : 0u)});
        }
    }
    if (dense) {
        // Each traverser walks the OPPONENT's live list (upload_reach).
        for (uint32_t c = 0; c < iso_.num_canonical; ++c) {
            if (c < oop_reach_.size() && oop_reach_[c] > 0.0f) ++s.dense_opponent_lanes;
            if (c < ip_reach_.size()  && ip_reach_[c]  > 0.0f) ++s.dense_opponent_lanes;
        }
    }
    return s;
}

inline CpuIterationShape Solver::cpu_iteration_shape(
    const std::string& backend_label_lc, uint32_t cpu_threads_effective) const
{
    CpuIterationShape s;
    s.nodes = tree_.total_nodes;
    s.lanes = iso_.num_canonical;
    s.threads = std::max(1u, cpu_threads_effective);
    // LevelizedCpuBackend::prepare()'s showdown route.
    const bool zero_rake = config_.rake_rate == 0.0f && config_.rake_cap == 0.0f;
    s.rank_blocker = showdown_rank_blocker::supports_singleton_iso(iso_) || !zero_rake
        || iso_.num_canonical >= kCpuRankBlockerIsoMinCanonical;
    s.level_sweeps = cpu_uses_level_flats();
    s.materialized = cpu_materializes_strategy();
    s.reference = backend_label_lc.find("levelized") == std::string::npos;
    s.scalar = backend_label_lc.find("avx2") == std::string::npos;
    uint64_t live_oop = 0, live_ip = 0;
    for (uint32_t c = 0; c < iso_.num_canonical; ++c) {
        if (c < oop_reach_.size() && oop_reach_[c] > 0.0f) ++live_oop;
        if (c < ip_reach_.size()  && ip_reach_[c]  > 0.0f) ++live_ip;
        if (c < iso_.canonical_to_originals.size()) {
            s.originals += iso_.canonical_to_originals[c].size();
        }
    }
    // evaluate_terminal()'s dot-product rows: OOP skips its dead lanes (or
    // walks its active list); IP runs every lane unless its active list
    // engages; the equity route skips only without an active list.
    const bool oop_active = terminal_active_list_engaged(iso_.num_canonical, oop_reach_);
    const bool ip_active  = terminal_active_list_engaged(iso_.num_canonical, ip_reach_);
    s.board_dot_rows  = live_oop + (ip_active ? live_ip : s.lanes);
    s.equity_dot_rows = (oop_active ? s.lanes : live_oop) + s.lanes;
    const uint32_t N = tree_.total_nodes;
    if (N == 0) return s;
    // Pre-order from the root carrying the cards dealt so far: a showdown
    // short of the river settles on an equity table (the rule
    // precompute_matchups() and gpu_iteration_shape() use).
    struct Visit { uint32_t node; uint32_t dealt; };
    std::vector<Visit> stack;
    std::vector<uint32_t> order;
    order.reserve(N);
    stack.push_back({0u, 0u});
    while (!stack.empty()) {
        const Visit v = stack.back();
        stack.pop_back();
        order.push_back(v.node);
        const auto nt = static_cast<NodeType>(tree_.node_types[v.node]);
        if (nt == NodeType::TERMINAL) {
            if (static_cast<TerminalType>(tree_.terminal_types[v.node]) !=
                TerminalType::SHOWDOWN) {
                ++s.folds;
            } else if (config_.board_size + v.dealt >= 5) {
                ++s.board_showdowns;
            } else {
                ++s.equity_showdowns;
            }
            continue;
        }
        const uint32_t nch = tree_.num_children[v.node];
        if (nt != NodeType::CHANCE) s.action_slots += nch;
        const uint32_t off = tree_.children_offset[v.node];
        for (uint32_t k = 0; k < nch; ++k) {
            const uint32_t c = tree_.children[off + k];
            const bool dealt_here =
                c < tree_.dealt_card.size() && tree_.dealt_card[c] != 0xFFu;
            stack.push_back({c, v.dealt + (dealt_here ? 1u : 0u)});
        }
    }
    if (s.threads > 1) {
        // LevelizedCpuBackend::dfs_configure()'s cut: descend from the root
        // while a subtree holds more than N / (32 x threads) nodes; those
        // trunk nodes run on one thread, everything below them in parallel.
        std::vector<uint32_t> sub(N, 1u);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const uint32_t n = *it;
            if (static_cast<NodeType>(tree_.node_types[n]) == NodeType::TERMINAL) continue;
            const uint32_t off = tree_.children_offset[n];
            for (uint32_t k = 0; k < tree_.num_children[n]; ++k) {
                sub[n] += sub[tree_.children[off + k]];
            }
        }
        const uint32_t target = std::max<uint32_t>(1u, N / (32u * s.threads));
        stack.push_back({0u, 0u});
        while (!stack.empty()) {
            const Visit v = stack.back();
            stack.pop_back();
            const auto nt = static_cast<NodeType>(tree_.node_types[v.node]);
            const uint32_t nch = tree_.num_children[v.node];
            if (nt == NodeType::TERMINAL || nch == 0 || sub[v.node] <= target) continue;
            if (nt != NodeType::CHANCE) s.trunk_slots += nch;
            const uint32_t off = tree_.children_offset[v.node];
            for (uint32_t k = 0; k < nch; ++k) {
                stack.push_back({tree_.children[off + k], 0u});
            }
        }
    }
    // The model's inputs, for recalibrating its constants on another machine
    // (ROADMAP "ETA recalibration", CPU).
    if (std::getenv("DEEPSOLVER_ETA_DEBUG")) {
        std::fprintf(stderr,
            "[eta-cpu] nodes=%llu slots=%llu folds=%llu board_sd=%llu equity_sd=%llu "
            "lanes=%llu originals=%llu board_rows=%llu equity_rows=%llu "
            "threads=%u trunk_slots=%llu rank_blocker=%d level=%d materialized=%d "
            "reference=%d scalar=%d\n",
            (unsigned long long)s.nodes, (unsigned long long)s.action_slots,
            (unsigned long long)s.folds, (unsigned long long)s.board_showdowns,
            (unsigned long long)s.equity_showdowns, (unsigned long long)s.lanes,
            (unsigned long long)s.originals, (unsigned long long)s.board_dot_rows,
            (unsigned long long)s.equity_dot_rows, s.threads,
            (unsigned long long)s.trunk_slots, s.rank_blocker ? 1 : 0,
            s.level_sweeps ? 1 : 0, s.materialized ? 1 : 0, s.reference ? 1 : 0,
            s.scalar ? 1 : 0);
    }
    return s;
}

inline double Solver::estimated_iteration_seconds(
    const std::string& backend_label_lc,
    int cuda_compute_capability, uint32_t cpu_threads_effective,
    const TerminalRepresentationPlan& plan) const
{
    if (backend_label_lc.rfind("cuda", 0) == 0) {
        return estimate_gpu_iteration_seconds(gpu_iteration_shape(plan),
                                              cuda_compute_capability);
    }
    return estimate_cpu_iteration_seconds(
        cpu_iteration_shape(backend_label_lc, cpu_threads_effective));
}

// ============================================================================
// v1.2.2: estimate_only — pre-solve cost preview without running iterations
// ============================================================================
//
// Runs ONLY iso enumeration + tree build (typically <100ms even on monotone
// boards, vs. the full solve which takes seconds-to-minutes). Skips
// precompute_matchups, reach init, and the iteration loop entirely.
//
// Memory estimates: same formulas as solve()'s gate_est. Matchup table
// count uses the chance-child count from the built tree as a proxy — exact
// for non-iso boards, slight under-count on iso-engaged boards because we
// don't actually walk the matchup precompute. The difference doesn't change
// the order of magnitude of the byte estimate, which is what the UI cares
// about for the "X MB host" banner.
//
// Time estimate: same estimated_iteration_seconds() the post-solve path
// uses (memory_budget.h models). Picks the GPU model when AUTO would select
// GPU (so the user sees the right number BEFORE backend allocation).
inline SolveResources Solver::estimate_only() {
    state_q16_ = config_.state_precision == SolverConfig::StatePrecision::INT16;
    auto_cpu_exact_ = false;
    street_ = false;
    street_reject_ = "not a flop";
    iso_ = compute_isomorphism(config_.board.data(), config_.board_size,
                               &iso_constraints(), config_.iso_mode);

    // A4-host inc 3/4: the reaches decide whether the matchup tables are
    // dense or rank-only, which both the builder's runout gate and the byte
    // estimate below need. Same order as solve(), so the estimate describes
    // the tree the solve would actually build.
    initialize_reach_probs();
    // B1b inc 2: same order as solve(), so the preview prices the index space
    // the solve will actually allocate.
    compact_index_space();
    if (!config_.allow_unreachable_ranges && legal_joint_mass() <= 0.0) {
        throw std::runtime_error(
            "No card-compatible matchup between the OOP and IP ranges on this "
            "board (every OOP hand shares a card with every IP hand, or a "
            "range is empty). Nothing to solve.");
    }
    const TerminalRepresentationPlan est_plan =
        plan_terminal_representation(config_, iso_);
    bool est_host_dense =
        host_dense_matchup_required(est_plan, iso_, oop_reach_, ip_reach_);

    GameTreeBuilder builder(config_);
    builder.set_runout_group(iso_.runout_perms);
    builder.set_memory_policy(
        iso_.num_canonical,
        config_.memory_budget,
        matchup_bytes_per_cell(config_, iso_),
        est_host_dense);
    // Projected ① gate — same pre-check as solve() Step 2, so the preview
    // skips the same enumerated builds the solve skips (and prices the
    // same collapsed tree). See project_enumerated_tree().
    bool projected_collapse = false;
    std::unique_ptr<StreetBackend> street;
    if (config_.board_size == 3) {
        GameTreeBuilder probe(config_);
        probe.set_runout_group(iso_.runout_perms);
        probe.set_memory_policy(
            iso_.num_canonical,
            config_.memory_budget,
            matchup_bytes_per_cell(config_, iso_),
            est_host_dense);
        probe.set_force_runout_collapse(true);
        FlatGameTree collapsed = probe.build();
        const EnumeratedProjection proj =
            project_enumerated_tree(collapsed, probe.range_perms());
        BackendType planned = backend_type_;
        if (planned == BackendType::AUTO) {
            planned = should_auto_select_gpu(config_, proj.nodes, proj.tables)
                      ? BackendType::GPU : BackendType::CPU;
        }
        const EnumeratedFit fit = fit_enumerated_auto(
            planned, proj.tables, proj.player_nodes, proj.player_slots,
            estimated_host_matchup_bytes(proj.tables, est_host_dense,
                                         proj.equity_tables),
            est_plan.device_dense_upload, proj.equity_tables,
            signed_count_device_tables(est_plan, proj.tables), proj.stats);
        street = plan_street(proj, planned, fit.fits && !auto_cpu_exact_);
        if (street) {   // as in solve()
            street_ = true;
            state_q16_ = auto_cpu_exact_ = est_host_dense = false;
            builder.set_memory_policy(iso_.num_canonical, config_.memory_budget,
                                      matchup_bytes_per_cell(config_, iso_),
                                      est_host_dense);
        } else if (!fit.fits) {
            tree_ = std::move(collapsed);
            projected_collapse = true;
        }
    } else if (config_.gpu_kernel == SolverConfig::GpuKernel::STREET) {
        throw std::invalid_argument("--gpu-kernel street: " + street_reject_);
    }
    if (!projected_collapse) tree_ = builder.build();
    // A collapsed tree (the projection above or the builder's own runout
    // gate) is small: its state precision is decided afresh (AUTO from float),
    // and AUTO picks its backend by size again.
    if (tree_.runout_approximated) {
        state_q16_ = config_.state_precision == SolverConfig::StatePrecision::INT16;
        auto_cpu_exact_ = false;
    }

    SolveResources r;
    r.canonical_combos = board_canonical_combos();
    r.live_combos      = iso_.num_canonical;

    uint32_t player_nodes = 0;
    uint64_t player_slots = 0;   // Σ num_children over player nodes (B1a compact)
    uint64_t matchup_tables_exact = 1;
    uint64_t equity_tables_exact  = 0;

    // Counting is a lambda because the ① mirror below may rebuild the tree
    // collapsed and everything downstream must describe THAT tree.
    //
    // Matchup tables are counted exactly the way precompute_matchups() dedups
    // them: one per unique sorted (config board ∪ accumulated runout cards)
    // signature. Every non-root signature first appears at a node whose
    // incoming edge dealt a card, so registering those nodes (runouts
    // recovered by walking the parent chain) plus the root covers the set.
    // The previous proxy counted every dealt chance CHILD once per betting
    // line, over-counting ~30× on iso-engaged boards — which made the
    // estimated matchup bytes (and main.cpp's --estimate-only decompose
    // would_engage mirror of the ① state gate) wildly pessimistic on
    // exactly the monotone boards that gate governs. Pure tree walk, no
    // table computation: ~ms even on 100k-node enumerated trees.
    auto recount_tree = [&]() {
        player_nodes = 0;
        player_slots = 0;
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            auto t = static_cast<NodeType>(tree_.node_types[n]);
            if (t == NodeType::PLAYER_OOP || t == NodeType::PLAYER_IP) {
                ++player_nodes;
                player_slots += tree_.num_children[n];
            }
        }
        matchup_tables_exact = 1;  // the root board's own table
        std::set<std::vector<uint8_t>> sigs;
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            if (n >= tree_.dealt_card.size() || tree_.dealt_card[n] == 0xFFu) {
                continue;
            }
            std::vector<uint8_t> sig;
            sig.reserve(static_cast<size_t>(config_.board_size) + 2);
            for (uint8_t i = 0; i < config_.board_size; ++i) {
                sig.push_back(config_.board[i]);
            }
            for (uint32_t a = n; a != 0u; a = tree_.parent_indices[a]) {
                uint8_t dc = tree_.dealt_card[a];
                if (dc != 0xFFu) sig.push_back(dc);
            }
            std::sort(sig.begin(), sig.end());
            sigs.insert(std::move(sig));
        }
        matchup_tables_exact += static_cast<uint64_t>(sigs.size());

        // 2026-09-09 audit: equity tables — one per distinct board signature
        // that is short of the river AND has a showdown terminal (called
        // pre-river all-ins; every showdown of a collapsed tree). Same
        // signature rule precompute_matchups() uses.
        std::set<std::vector<uint8_t>> eq_sigs;
        for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
            if (static_cast<NodeType>(tree_.node_types[n]) != NodeType::TERMINAL) continue;
            if (static_cast<TerminalType>(tree_.terminal_types[n]) != TerminalType::SHOWDOWN) continue;
            std::vector<uint8_t> sig;
            sig.reserve(static_cast<size_t>(config_.board_size) + 2);
            for (uint8_t i = 0; i < config_.board_size; ++i) sig.push_back(config_.board[i]);
            for (uint32_t a = n; a != 0u; a = tree_.parent_indices[a]) {
                uint8_t dc = tree_.dealt_card[a];
                if (dc != 0xFFu) sig.push_back(dc);
            }
            if (sig.size() >= 5) continue;
            std::sort(sig.begin(), sig.end());
            eq_sigs.insert(std::move(sig));
        }
        equity_tables_exact = all_in_tables_used() ? static_cast<uint64_t>(eq_sigs.size()) : 0;
    };
    recount_tree();

    // A4-host inc 4: mirror solve()'s ① collapse gate. The builder no longer
    // collapses a rainbow flop on its matchup projection, so without this the
    // preview would price a 628k-node enumerated tree that the solve then
    // collapses — "host_oom_likely" on every rainbow board. Same
    // check_enumerated_fit() the solve uses, so the two cannot disagree.
    // No precompute here: the table count comes from the walk above.
    if (!street && !tree_.runout_approximated && config_.board_size == 3) {
        BackendType planned = backend_type_;
        if (planned == BackendType::AUTO) {
            planned = should_auto_select_gpu(config_, tree_, matchup_tables_exact)
                      ? BackendType::GPU : BackendType::CPU;
        }
        const uint64_t est_matchup_host =
            estimated_host_matchup_bytes(matchup_tables_exact, est_host_dense,
                                         equity_tables_exact);
        const EnumeratedFit fit = fit_enumerated_auto(
            planned, matchup_tables_exact, player_nodes, player_slots,
            est_matchup_host, est_plan.device_dense_upload, equity_tables_exact,
            signed_count_device_tables(est_plan, matchup_tables_exact),
            tree_stats(tree_));
        if (!fit.fits) {
            GameTreeBuilder collapsed_builder(config_);
            collapsed_builder.set_memory_policy(
                iso_.num_canonical,
                config_.memory_budget,
                matchup_bytes_per_cell(config_, iso_),
                est_host_dense);
            collapsed_builder.set_force_runout_collapse(true);
            tree_ = collapsed_builder.build();
            recount_tree();
        }
    }
    r.player_nodes = player_nodes;
    // The estimate has built the tree, so it knows its size — and "how big is
    // the tree" is the first question asked of any cross-solver comparison
    // (§0-pre cause 4). The solve path reports this as timing.tree_nodes;
    // without it here, an estimate could not be compared to anything.
    r.tree_nodes   = tree_.total_nodes;

    const uint64_t nc      = iso_.num_canonical;
    const uint64_t total_n = tree_.total_nodes;
    const uint64_t matchup_count_est = matchup_tables_exact;

    // PR-4: the estimate-time STATIC terminal plan + the A4 inc-3
    // materialization decision were both taken above (they gate the builder
    // too); the static plan can only be optimistic on the rare
    // no-valid-blocker-metadata edge, which the backend pre-flight guards.
    r.host_dense_matchup             = est_host_dense;
    r.matchup_equity_tables          = static_cast<uint32_t>(equity_tables_exact);
    r.estimated_matchup_bytes        =
        estimated_host_matchup_bytes(matchup_count_est, est_host_dense,
                                     equity_tables_exact);
    // v1.7.0: include the levelized backend's extra reach/value buffers in
    // the pre-solve estimate too, so the UI's ETA banner doesn't say "this
    // fits in 4 GB" right before the host gate rejects on the real solve.
    // 2026-10-08: at the state precision (16 bits never has the flats).
    auto cpu_state_at = [&](bool q16) {
        return bytes_for_cpu_state_compact(player_slots, nc,
                                           cpu_materializes_strategy(), q16, total_n)
             + (cpu_uses_level_flats() ? bytes_for_levelized_cpu_extra(total_n, nc) : 0);
    };
    r.estimated_cpu_state_bytes      = cpu_state_at(state_q16_);
    r.terminal_representation        = est_plan.label();
    const uint64_t gpu_value_rows_est = gpu_value_rows(tree_);
    r.estimated_gpu_state_bytes      = bytes_for_gpu_state_compact(
        total_n, player_slots, nc, gpu_materializes_strategy(),
        gpu_value_rows_est, memory_budget::gpu_value_regions(config_.alternating_updates));
    r.estimated_gpu_matchup_bytes    = (est_plan.device_dense_upload
        ? bytes_for_matchup_tables(matchup_count_est, nc, 2ULL * sizeof(float))
        : 0) + bytes_for_equity_tables(equity_tables_exact, nc)
        + signed_count_device_tables(est_plan, matchup_count_est) * nc * nc;
    r.estimated_device_total_bytes   = bytes_for_gpu_device_total(
        total_n, tree_.total_edges, player_slots, matchup_count_est, nc,
        est_plan.device_dense_upload, gpu_materializes_strategy(),
        gpu_value_rows_est, memory_budget::gpu_value_regions(config_.alternating_updates),
        equity_tables_exact,
        signed_count_device_tables(est_plan, matchup_count_est));
    if (street) {
        r.estimated_gpu_state_bytes    = street->state_bytes;
        r.estimated_gpu_matchup_bytes  = 0;
        r.estimated_device_total_bytes = street->device_bytes;
    }

    // Output plan (review round 2): only price the navigation cache + full
    // JSON when the caller will emit them.
    if (config_.emit_strategy_tree) {
        const uint64_t ev_cache_cap = config_.memory_budget.strategy_tree_max_nodes > 0
            ? std::min<uint64_t>(player_nodes, config_.memory_budget.strategy_tree_max_nodes)
            : player_nodes;
        r.estimated_strategy_tree_bytes  = bytes_for_strategy_tree_ev_cache(ev_cache_cap, nc);
        r.estimated_json_bytes           = bytes_for_json_response(
            std::min<uint64_t>(player_nodes,
                               config_.memory_budget.strategy_tree_max_nodes));
    } else {
        r.estimated_strategy_tree_bytes  = 0;
        r.estimated_json_bytes           = memory_budget::kNoTreeJsonFloorBytes;
    }

    r.host_budget_bytes        = config_.memory_budget.host_bytes;
    r.gpu_budget_bytes         = config_.memory_budget.gpu_bytes;
    r.strategy_tree_max_nodes  = config_.memory_budget.strategy_tree_max_nodes;

    // Predict which backend AUTO would pick — same heuristic solve() uses.
    BackendType predicted_backend = backend_type_;
    if (!gpu_downgrade_reason_.empty()) r.fallback_reason = gpu_downgrade_reason_;
    if (backend_type_ == BackendType::AUTO) {
        // 2026-10-15: same routing as solve() step 4.
        const bool want_gpu = street || (!auto_cpu_exact_ &&
            should_auto_select_gpu(config_, tree_, matchup_count_est));
        predicted_backend = want_gpu ? BackendType::GPU : BackendType::CPU;
        if (auto_cpu_exact_) {
            r.fallback_reason = auto_cpu_exact_reason_;
        } else if (!want_gpu) {
            std::string why = cuda_gpu_reject_reason();
            if (!why.empty()) r.fallback_reason = std::move(why);
        }
    }
    // Mirror solve()'s VRAM-ceiling downgrade (review round 2 P1-2): AUTO
    // over an explicit GPU budget lands on CPU — the estimate must predict
    // the backend that will actually run, or ETA/threads/labels all lie.
    if (predicted_backend == BackendType::GPU &&
        backend_type_ == BackendType::AUTO &&
        config_.memory_budget.gpu_bytes > 0 &&
        r.estimated_device_total_bytes > config_.memory_budget.gpu_bytes) {
        predicted_backend = BackendType::CPU;
        r.fallback_reason =
            "GPU device-total estimate exceeds VRAM budget; "
            "auto-downgrades to CPU.";
    }

    // Backend label without actually allocating the backend — synthesize.
    // v1.7.1: the synthesized CPU label must mirror what the real backend's
    // name() will return (e.g. "CPU-Levelized-AVX2") so the throughput model
    // in memory_budget.h can pick the right rate. The pre-v1.7.1 code
    // hardcoded "CPU-DCFR" here, which made estimate-only always price as
    // reference scalar regardless of the user's --cpu-backend choice.
    std::string backend_label;
    if (predicted_backend == BackendType::GPU) {
        std::string desc = describe_cuda_gpu();
        backend_label = std::string("CUDA (") + (desc.empty() ? "no device" : desc) + ")";
    } else {
        backend_label =
            (config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED)
                ? "CPU-Levelized" : "CPU-DCFR";
        backend_label += (cpu_simd::active_mode() == cpu_simd::SimdMode::Avx2)
                ? "-AVX2" : "-scalar";
    }
    r.backend_for_estimate = backend_label;
    std::string lc = backend_label;
    for (auto& ch : lc) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    const int cc = (predicted_backend == BackendType::GPU) ? cuda_compute_capability() : 0;

    // Resolve threads BEFORE the estimate so the rate model can use it.
    uint32_t cpu_eff = 0u;
    if (predicted_backend != BackendType::GPU) {
        if (config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED) {
            uint32_t hw = 1u;
#ifdef _OPENMP
            hw = static_cast<uint32_t>(omp_get_max_threads());
#endif
            cpu_eff = resolve_cpu_threads(config_.cpu_threads, hw);
        } else {
            cpu_eff = (config_.cpu_threads == 1) ? 1u : 2u;
        }
    }

    r.ops_per_iteration = ops_per_solve_iteration(player_nodes, kOpsModelActions, nc);
    const double iteration_s = street
        ? street->iteration_seconds
        : estimated_iteration_seconds(lc, cc, cpu_eff, est_plan);
    r.estimated_iteration_ms  = iteration_s * 1000.0;
    r.estimated_solve_seconds =
        estimate_solve_seconds(iteration_s, config_.max_iterations);
    // The street kernel iterates so fast that the rest counts: compiling (the
    // first solve of a menu), building the tree, start and output.
    if (street) {
        r.estimated_solve_seconds += street->compile_seconds + 1.3 +
            0.4e-6 * static_cast<double>(total_n);
    }

    // v1.4.0 Phase 2: same CPU mode diagnostics on the estimate-only path.
    if (predicted_backend != BackendType::GPU) {
        r.cpu_simd = cpu_simd::mode_label();
        r.cpu_threads_effective = cpu_eff;
        r.cpu_backend_kind =
            (config_.cpu_backend_kind == SolverConfig::CpuBackendKind::LEVELIZED)
                ? "levelized" : "reference";
    }

    // Roadmap ④: surface the builder-level collapse so the estimate path can
    // predict whether "--decompose-runouts auto" would engage (rainbow/huge
    // boards collapse right here at build time — the common Exact case).
    r.runout_approximated = tree_.runout_approximated;

    // Lightweight budget-decision label so the UI can flag "this will fail
    // the gate" before the user commits. Mirrors solve()'s pre-backend gate
    // exactly: the footprint describes the FINAL predicted backend (after
    // the AUTO VRAM downgrade above), is backend-aware (GPU solves allocate
    // no CPU CFR state on the host; CPU solves claim no device memory) and
    // peak-lifetime-aware (2× final strategy + process/context overhead) —
    // estimate and gate must never answer differently.
    const bool gpu_final = (predicted_backend == BackendType::GPU);
    // 2026-10-08: the state precision as solve() resolves it on that backend.
    check_state_precision_supported(predicted_backend);
    if (state_q16_ && !state_q16_supported(predicted_backend)) {
        state_q16_ = false;
        r.estimated_cpu_state_bytes = cpu_state_at(false);
    }
    SolveFootprintEstimate gate_est;
    gate_est.matchup_tables_bytes   = r.estimated_matchup_bytes;
    gate_est.cpu_state_bytes        = gpu_final ? 0 : r.estimated_cpu_state_bytes;
    gate_est.gpu_state_bytes        = gpu_final ? r.estimated_gpu_state_bytes : 0;
    gate_est.device_total_bytes     = gpu_final ? r.estimated_device_total_bytes : 0;
    gate_est.final_strategy_bytes   =
        final_strategy_is_view(gpu_final ? BackendType::GPU : BackendType::CPU)
            ? 0 : street ? street->host_bytes
                         : bytes_for_final_strategy(player_slots, nc, player_nodes);
    gate_est.gpu_backend            = gpu_final;
    // Mirrors build_footprint() in solve() — see the note there.
    gate_est.exploit_probe_runs     = host_probe_copies(
        gpu_final ? BackendType::GPU : BackendType::CPU);
    gate_est.flat_tree_bytes        = memory_budget::bytes_for_flat_tree(
        tree_.total_nodes, tree_.total_edges)
        + (gpu_final ? memory_budget::bytes_for_gpu_host_index_tables(
                           tree_.total_nodes)
                     : 0);
    gate_est.process_overhead_bytes = memory_budget::kHostProcessOverheadBytes
        + (gpu_final ? memory_budget::bytes_for_gpu_host_overhead(
                           gate_est.device_total_bytes)
                     : cpu_backend_host_bytes(BackendType::CPU, tree_.total_nodes,
                                              matchup_count_est,
                                              tree_stats(tree_).dfs_scratch_rows));
    gate_est.strategy_tree_ev_bytes = r.estimated_strategy_tree_bytes;
    gate_est.json_response_bytes    = r.estimated_json_bytes;
    // AUTO: 16 bits when float does not fit the host budget (solve() does
    // the same right before its host hard gate).
    if (config_.state_precision == SolverConfig::StatePrecision::AUTO &&
        !state_q16_ && state_q16_supported(predicted_backend) &&
        config_.memory_budget.host_bytes > 0 &&
        gate_est.total_host_bytes() > config_.memory_budget.host_bytes) {
        state_q16_ = true;
        r.estimated_cpu_state_bytes = cpu_state_at(true);
        gate_est.cpu_state_bytes = r.estimated_cpu_state_bytes;
    }
    r.state_precision               = (state_q16_ || street_) ? "int16" : "f32";
    if (gpu_final) r.gpu_kernel = street_ ? "street" : "classic";
    if (!street_ && (gpu_final || auto_cpu_exact_)) r.gpu_kernel_reason = street_reject_;
    r.estimated_peak_host_bytes     = gate_est.total_host_bytes();
    r.estimated_overhead_bytes      = gate_est.process_overhead_bytes;
    BudgetDecision d = evaluate_budget(gate_est, config_.memory_budget);
    r.budget_decision = budget_decision_str(d);
    if (d != BudgetDecision::OK) {
        r.diagnostic = format_budget_failure(d, gate_est, config_.memory_budget);
    }

    return r;
}

// ============================================================================
// Precompute: reach probabilities and showdown matchup matrix
// ============================================================================

inline void Solver::initialize_reach_probs() {
    ip_reach_.assign(iso_.num_canonical, 0.0f);
    oop_reach_.assign(iso_.num_canonical, 0.0f);

    const auto& combo_table = get_combo_table();
    CardMask dead = board_to_mask(config_.board.data(), config_.board_size);

    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        uint16_t ci = iso_.original_to_canonical[i];
        if (ci == UINT16_MAX) continue;
        if (combo_table[i].conflicts_with(dead)) continue;
        ip_reach_[ci]  = std::max(ip_reach_[ci],  config_.ip_range_weights[i]);
        oop_reach_[ci] = std::max(oop_reach_[ci], config_.oop_range_weights[i]);
    }
}

/// Helper: compute one (matchup_ev, matchup_valid) pair for a specific board.
/// `board_cards` is the FULL board to evaluate at this terminal (config flop +
/// any runout cards dealt from chance nodes along the path).
inline void compute_matchup_for_board(
    const Solver& solver_unused,
    const IsomorphismMapping& iso,
    const Card* board_cards,
    uint8_t board_size,
    std::function<uint16_t(const Combo&)> eval_for_board,
    std::vector<float>& out_ev,
    std::vector<float>& out_valid,
    std::vector<uint8_t>& out_category,
    std::vector<float>& out_showdown_coeff,
    std::vector<int8_t>& out_showdown_count,
    bool build_showdown_coeff,
    std::vector<uint16_t>& out_original_ranks,
    bool build_dense)
{
    (void)solver_unused;
    uint16_t nc = iso.num_canonical;
    if (build_dense) {
        out_ev.assign(static_cast<size_t>(nc) * nc, 0.0f);
        out_valid.assign(static_cast<size_t>(nc) * nc, 0.0f);
        // v1.8.2 A2 encoding: pre-thresholded {0=invalid, 1=win, 2=lose, 3=tie}
        // matrix used by the CPU showdown hot loop. Initialized to 0 (CAT_INVALID)
        // so any cell we don't touch (no valid pair found) stays invalid.
        out_category.assign(static_cast<size_t>(nc) * nc, 0u);
        out_showdown_coeff.clear();
        if (build_showdown_coeff) {
            // +8 bytes of zero slack: the AVX2 signed-count kernels load each
            // row's tail with one 8-byte load (cpu_kernels_avx2.cpp,
            // sc_load_tail), so the last row must be readable 8 bytes past nc*nc.
            out_showdown_count.assign(static_cast<size_t>(nc) * nc + 8, 0);
        } else {
            out_showdown_count.clear();
        }
    } else {
        // A4-host inc 3: RankBlockerOnly solve — nothing reads the nc²
        // matrices, so neither allocate nor fill them. `ranks` below is the
        // blockers' only input from this function (the caller keeps the board
        // mask). Skipping the nc² sweep is also the bulk of precompute's wall
        // time on multi-table trees. build_showdown_coeff cannot be set here:
        // SignedCount and RankBlockerOnly are different plan branches.
        out_ev.clear();
        out_valid.clear();
        out_category.clear();
        out_showdown_coeff.clear();
        out_showdown_count.clear();
    }

    const auto& combo_table = get_combo_table();
    CardMask board_mask = board_to_mask(board_cards, board_size);

    std::array<CardMask, NUM_COMBOS> combo_masks{};
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        combo_masks[i] = card_to_mask(combo_table[i].cards[0])
                       | card_to_mask(combo_table[i].cards[1]);
    }

    std::vector<uint16_t> ranks(NUM_COMBOS, UINT16_MAX);
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (combo_table[i].conflicts_with(board_mask)) continue;
        ranks[i] = eval_for_board(combo_table[i]);
    }
    out_original_ranks = ranks;
    if (!build_dense) return;

    // v1.4.1 Phase 3: row-parallel matchup precompute. Each ci writes a
    // disjoint row of out_ev/out_valid (idx = ci*nc+cj is unique per ci),
    // and ranks/combo_masks/iso are read-only — no synchronization needed.
    //
    // Parity guarantee: per-row sums use a fixed (ci, cj, oi, oj) iteration
    // order, so the result is bit-exact regardless of thread count. We do
    // NOT introduce cross-row reductions here for that reason.
    //
    // Speeds up both CPU and GPU solves: GPU's `prepare()` waits for these
    // tables before the device upload starts, so faster precompute = lower
    // backend_prepare_ms across the board.
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(dynamic, 4)
    #endif
    for (int ci_signed = 0; ci_signed < static_cast<int>(nc); ++ci_signed) {
        uint16_t ci = static_cast<uint16_t>(ci_signed);
        const auto& originals_i = iso.canonical_to_originals[ci];
        for (uint16_t cj = 0; cj < nc; ++cj) {
            const auto& originals_j = iso.canonical_to_originals[cj];
            int oop_wins = 0, ip_wins = 0, valid = 0;
            for (uint16_t oi : originals_i) {
                if (ranks[oi] == UINT16_MAX) continue;
                CardMask mask_i = combo_masks[oi];
                for (uint16_t oj : originals_j) {
                    if (ranks[oj] == UINT16_MAX) continue;
                    CardMask mask_j = combo_masks[oj];
                    if (mask_i & mask_j) continue;
                    ++valid;
                    if (ranks[oi] < ranks[oj]) ++oop_wins;
                    else if (ranks[oi] > ranks[oj]) ++ip_wins;
                }
            }
            size_t idx = static_cast<size_t>(ci) * nc + cj;
            if (valid > 0) {
                const float ev_val = static_cast<float>(oop_wins - ip_wins) / valid;
                const float valid_val = static_cast<float>(valid)
                    / std::max(1u, static_cast<unsigned>(originals_i.size() * originals_j.size()));
                out_ev[idx]    = ev_val;
                out_valid[idx] = valid_val;
                // Match the showdown kernel's bucketing: ev > 0.5 → win,
                // ev < -0.5 → lose, otherwise tie. Cells where valid == 0
                // stay at the default CAT_INVALID = 0 from the initial assign.
                uint8_t cat;
                if      (ev_val >  0.5f) cat = 1;   // CAT_WIN
                else if (ev_val < -0.5f) cat = 2;   // CAT_LOSE
                else                     cat = 3;   // CAT_TIE
                out_category[idx] = cat;
                if (build_showdown_coeff) {
                    if (cat == 1u) {
                        out_showdown_count[idx] = static_cast<int8_t>(valid);
                    } else if (cat == 2u) {
                        out_showdown_count[idx] = static_cast<int8_t>(-valid);
                    }
                }
            }
        }
    }
}

/// 2026-09-09 audit P0: the EQUITY matrix for a showdown that happens BEFORE
/// the river — a called all-in on the flop or turn, or every showdown of a
/// collapsed tree (whose "river" is still the flop board).
///
/// Every other showdown representation (category/valid, signed count, rank
/// blocker) is built from the CURRENT board's best-5 ranks, which settles a
/// flop all-in as if no more cards were dealt — a flush draw is scored as a
/// pure loser. This table instead scores every pair of ORIGINAL hands over
/// every completion of the board that neither hand blocks:
///
///   eq[ci, cj] = Σ_{oi∈ci, oj∈cj, oi∩oj=∅} Σ_{completions r ∌ oi,oj} sign(oi, oj | board ∪ r)
///                ───────────────────────────────────────────────────────────
///                              |ci| · |cj| · C(52 − board − 4, to_come)
///
/// i.e. exactly ev·valid in the dense tables' convention (ev = expected
/// win − lose over the runouts the pair can actually see, valid = fraction of
/// the canonical pair's original pairs that are card-compatible on the current
/// board), because every base-compatible pair sees the same number of legal
/// completions, C(R − 4, k). The terminal kernels consume it as a plain
/// coefficient · reach dot product scaled by (half_pot − rake/2), plus the
/// fold blocker's compatibility sum × (−rake/2) on raked solves; see
/// SolverContext::matchup_equity_per_runout.
///
/// Cost: (#live originals)² pair comparisons per completion — 1,176
/// completions on a flop, 44–45 on a turn — parallelized over completions with
/// per-thread accumulators. Antisymmetry halves the pair loop.
inline void compute_equity_matchup_for_board(
    const IsomorphismMapping& iso,
    const Card* board_cards,
    uint8_t board_size,
    std::vector<float>& out_equity)
{
    const uint16_t nc = iso.num_canonical;
    const std::size_t cells = static_cast<std::size_t>(nc) * nc;
    out_equity.assign(cells, 0.0f);
    if (nc == 0 || board_size >= 5 || board_size < 3) return;

    auto& eval = get_evaluator();
    const auto& combo_table = get_combo_table();
    const CardMask board_mask = board_to_mask(board_cards, board_size);
    const int to_come = 5 - static_cast<int>(board_size);

    // Live originals: compaction already dropped the classes nobody holds;
    // within a class, an original blocked by THIS board contributes nothing
    // (and still counts in |ci| — the same convention as the dense `valid`).
    struct Orig { uint16_t ci; CardMask mask; Card c0, c1; };
    std::vector<Orig> live;
    live.reserve(NUM_COMBOS);
    for (uint16_t c = 0; c < nc; ++c) {
        for (uint16_t oi : iso.canonical_to_originals[c]) {
            const Combo& cb = combo_table[oi];
            if (cb.conflicts_with(board_mask)) continue;
            live.push_back({c, card_to_mask(cb.cards[0]) | card_to_mask(cb.cards[1]),
                            cb.cards[0], cb.cards[1]});
        }
    }
    const std::size_t n = live.size();
    if (n == 0) return;

    // Every completion of the board (1 or 2 cards; 0xFF = no second card).
    std::vector<std::array<Card, 2>> completions;
    for (Card r1 = 0; r1 < NUM_CARDS; ++r1) {
        if (board_mask & card_to_mask(r1)) continue;
        if (to_come == 1) { completions.push_back({r1, 0xFFu}); continue; }
        for (Card r2 = static_cast<Card>(r1 + 1); r2 < NUM_CARDS; ++r2) {
            if (board_mask & card_to_mask(r2)) continue;
            completions.push_back({r1, r2});
        }
    }

    // 2026-09-10: per completion, hand a's sign against every b > a is
    // accumulated over ORIGINAL pairs in int16 by
    // cpu_simd::equity_sign_accumulate (16 lanes per step). Integer
    // arithmetic, so the table is bit-identical to the scalar pair loop this
    // replaces — which scattered two int32 adds per (a, b) into canonical cells
    // and cost ~1.9 s per rainbow flop. Card compatibility does not depend on
    // the completion, so it is applied once in the reduction below. Rows are
    // padded to 16 lanes; padded lanes are never alive.
    const std::size_t n_pad = (n + 15) & ~static_cast<std::size_t>(15);
    std::vector<int32_t> pair_acc(n * n, 0);   // upper triangle, all threads
    #if defined(_OPENMP)
    #pragma omp parallel
    #endif
    {
        std::vector<int16_t> local(n * n_pad, 0);
        std::vector<int16_t> ranks(n_pad, 0);
        std::vector<int16_t> alive(n_pad, 0);
        #if defined(_OPENMP)
        #pragma omp for schedule(dynamic, 4)
        #endif
        for (int64_t k = 0; k < static_cast<int64_t>(completions.size()); ++k) {
            const Card r1 = completions[static_cast<std::size_t>(k)][0];
            const Card r2 = completions[static_cast<std::size_t>(k)][1];
            CardMask cmask = card_to_mask(r1);
            Card full[5];
            for (uint8_t i = 0; i < board_size; ++i) full[i] = board_cards[i];
            full[board_size] = r1;
            if (r2 != 0xFFu) { full[board_size + 1] = r2; cmask |= card_to_mask(r2); }
            for (std::size_t i = 0; i < n; ++i) {
                if (live[i].mask & cmask) { alive[i] = 0; ranks[i] = 0; continue; }
                alive[i] = static_cast<int16_t>(-1);
                // Ranks are [1, 7462] (hand_evaluator.h): exact in int16.
                ranks[i] = static_cast<int16_t>(eval.evaluate(
                    live[i].c0, live[i].c1, full[0], full[1], full[2], full[3], full[4]));
            }
            for (std::size_t a = 0; a + 1 < n; ++a) {
                if (!alive[a]) continue;
                cpu_simd::equity_sign_accumulate(
                    ranks.data(), alive.data(), local.data() + a * n_pad,
                    a + 1, n, ranks[a]);
            }
        }
        #if defined(_OPENMP)
        #pragma omp critical
        #endif
        {
            for (std::size_t a = 0; a + 1 < n; ++a) {
                const int16_t* row = local.data() + a * n_pad;
                int32_t* dst = pair_acc.data() + a * n;
                for (std::size_t b = a + 1; b < n; ++b) dst[b] += row[b];
            }
        }
    }

    // Reduce original pairs into canonical cells (antisymmetric), dropping
    // card-incompatible pairs.
    std::vector<int32_t> acc(cells, 0);
    for (std::size_t a = 0; a + 1 < n; ++a) {
        const int32_t* row = pair_acc.data() + a * n;
        const CardMask ma = live[a].mask;
        const std::size_t row_a = static_cast<std::size_t>(live[a].ci) * nc;
        for (std::size_t b = a + 1; b < n; ++b) {
            const int32_t s = row[b];
            if (s == 0 || (ma & live[b].mask)) continue;
            acc[row_a + live[b].ci] += s;
            acc[static_cast<std::size_t>(live[b].ci) * nc + live[a].ci] -= s;
        }
    }

    // Normalize by the canonical pair's original-pair count and the number of
    // completions every base-compatible pair sees.
    const double remaining = static_cast<double>(52 - board_size);
    const double completions_per_pair = (to_come == 1)
        ? (remaining - 4.0)
        : (remaining - 4.0) * (remaining - 5.0) * 0.5;
    for (uint16_t ci = 0; ci < nc; ++ci) {
        const double wi = static_cast<double>(iso.canonical_weights[ci]);
        for (uint16_t cj = 0; cj < nc; ++cj) {
            const std::size_t idx = static_cast<std::size_t>(ci) * nc + cj;
            if (acc[idx] == 0) continue;
            const double denom = wi * static_cast<double>(iso.canonical_weights[cj])
                               * completions_per_pair;
            out_equity[idx] = static_cast<float>(static_cast<double>(acc[idx]) / denom);
        }
    }
}

inline void Solver::precompute_matchups(bool force_dense) {
    uint16_t nc = iso_.num_canonical;
    auto& eval = get_evaluator();

    // Build a hand-evaluator closure for an arbitrary board. Uses the same
    // evaluate_combo logic but for a runtime board (not config_.board).
    auto make_eval_for = [&eval](const Card* bd, uint8_t bs) {
        return [&eval, bd, bs](const Combo& combo) -> uint16_t {
            Card c0 = combo.cards[0], c1 = combo.cards[1];
            if (bs == 5) {
                return eval.evaluate(c0, c1, bd[0], bd[1], bd[2], bd[3], bd[4]);
            } else if (bs == 4) {
                Card cards[6] = {c0, c1, bd[0], bd[1], bd[2], bd[3]};
                uint16_t best = UINT16_MAX;
                for (int skip = 0; skip < 6; ++skip) {
                    Card h[5]; int idx = 0;
                    for (int j = 0; j < 6; ++j) if (j != skip) h[idx++] = cards[j];
                    best = std::min(best, eval.evaluate5(h[0], h[1], h[2], h[3], h[4]));
                }
                return best;
            } else {
                return eval.evaluate5(c0, c1, bd[0], bd[1], bd[2]);
            }
        };
    };

    // ---- Walk the tree to discover every distinct board reachable at any
    // node. Use DFS, accumulating runout cards from chance children.
    // Board signature = sorted tuple of (config.board ∪ runout_cards).
    matchup_ev_per_runout_.clear();
    matchup_valid_per_runout_.clear();
    matchup_category_per_runout_.clear();
    matchup_showdown_coeff_per_runout_.clear();
    matchup_showdown_count_per_runout_.clear();
    matchup_original_ranks_per_runout_.clear();
    matchup_board_masks_.clear();
    matchup_equity_per_runout_.clear();
    matchup_board_size_per_runout_.clear();
    std::map<std::vector<uint8_t>, int32_t> sig_to_idx;

    std::vector<int32_t>& matchup_idx = tree_.matchup_idx;
    matchup_idx.assign(tree_.total_nodes, 0);

    // DFS with explicit stack: (node, runout_cards_so_far).
    std::vector<std::pair<uint32_t, std::vector<uint8_t>>> stk;
    {
        std::vector<uint8_t> empty;
        stk.push_back({0u, empty});
    }

    auto signature_for = [&](const std::vector<uint8_t>& runouts) {
        std::vector<uint8_t> sig;
        sig.reserve(config_.board_size + runouts.size());
        for (uint8_t i = 0; i < config_.board_size; ++i) sig.push_back(config_.board[i]);
        for (uint8_t c : runouts) sig.push_back(c);
        std::sort(sig.begin(), sig.end());
        return sig;
    };
    // Sprint 1 (market-beating plan): hard byte cap at the actual allocation
    // site. The tree builder's gate is the FIRST line of defence (refuses to
    // enumerate runouts that wouldn't fit). This is the SECOND — even if the
    // tree somehow ends up with more matchup signatures than budgeted, refuse
    // to allocate. Throws a structured runtime_error which main.cpp formats
    // as JSON for the UI.
    const bool build_showdown_coeff =
        should_build_signed_showdown_coeff(config_, iso_);
    // A4-host inc 3: decide ONCE whether the dense nc² tables get built at
    // all. Two inputs the plan alone can't supply:
    //   - reach: the CPU backends' narrow-range terminal kernels have no
    //     blocker route (host_dense_matchup_required documents which).
    //     initialize_reach_probs() runs BEFORE precompute for exactly this.
    //   - the ORDERING TRAP: the refined plan does not exist yet, so this
    //     consults the STATIC plan. solve() re-checks after refinement and
    //     rebuilds (force_dense) on the rare demote-to-dense edge.
    //   - the street kernel reads none of them, whatever the ranges.
    matchup_dense_materialized_ = force_dense
        || (street_ ? terminal_dense_forced()
                    : host_dense_matchup_required(
                          plan_terminal_representation(config_, iso_),
                          iso_, oop_reach_, ip_reach_));
    const bool build_dense = matchup_dense_materialized_;
    const uint64_t bytes_per_matchup_cell =
        matchup_bytes_per_cell(config_, iso_);
    // Price the cap against what is actually allocated: under the blocker
    // path a "table" is the per-original rank vector plus its board mask,
    // not an nc² matrix.
    const uint64_t per_table_bytes = build_dense
        ? bytes_for_matchup_tables(1, nc, bytes_per_matchup_cell)
        : bytes_for_matchup_rank_tables(1);
    // Reserve half the host budget for matchup tables (same split as the
    // tree builder gate). Floor of 3 GB matches the builder's safety floor.
    const uint64_t matchup_byte_cap = (config_.memory_budget.host_bytes > 0)
        ? (config_.memory_budget.host_bytes / 2ULL)
        : (3ULL * 1024 * 1024 * 1024);

    auto register_signature = [&](const std::vector<uint8_t>& runouts) -> int32_t {
        auto sig = signature_for(runouts);
        auto it = sig_to_idx.find(sig);
        if (it != sig_to_idx.end()) return it->second;
        int32_t new_idx = static_cast<int32_t>(matchup_ev_per_runout_.size());

        // Bytes already allocated + this new table. Refuse before push_back
        // so a mid-allocation bad_alloc can't kill the process.
        const uint64_t cur_bytes  = static_cast<uint64_t>(new_idx) * per_table_bytes;
        const uint64_t next_bytes = cur_bytes + per_table_bytes;
        if (next_bytes > matchup_byte_cap) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                "precompute_matchups would allocate %.2f GB (cap %.2f GB, "
                "%d tables × %u canonical² × 8 B). Reduce flop runout enumeration, "
                "use --strategy-tree-evs none, or raise --host-memory-mb.",
                static_cast<double>(next_bytes)  / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(matchup_byte_cap) / (1024.0 * 1024.0 * 1024.0),
                new_idx + 1, static_cast<unsigned>(nc));
            if (build_dense) {
                snprintf(buf, sizeof(buf),
                    "precompute_matchups would allocate %.2f GB (cap %.2f GB, "
                    "%d tables x %u canonical^2 x %llu B). Reduce flop runout "
                    "enumeration, use --strategy-tree-evs none, or raise "
                    "--host-memory-mb.",
                    static_cast<double>(next_bytes)  / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(matchup_byte_cap) / (1024.0 * 1024.0 * 1024.0),
                    new_idx + 1, static_cast<unsigned>(nc),
                    static_cast<unsigned long long>(bytes_per_matchup_cell));
            } else {
                // A4-host inc 3: no dense tables here — the cap is being hit
                // by the rank tables alone, which is a budget far too small
                // for the solve rather than a runout-enumeration problem.
                snprintf(buf, sizeof(buf),
                    "precompute_matchups would allocate %.2f GB of rank tables "
                    "(cap %.2f GB, %d tables x %llu B). Raise --host-memory-mb.",
                    static_cast<double>(next_bytes)  / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(matchup_byte_cap) / (1024.0 * 1024.0 * 1024.0),
                    new_idx + 1,
                    static_cast<unsigned long long>(per_table_bytes));
            }
            throw std::runtime_error(buf);
        }

        sig_to_idx[sig] = new_idx;
        // Compute matchup table for this board signature.
        std::vector<float> ev, valid;
        std::vector<uint8_t> category;
        std::vector<float> showdown_coeff;
        std::vector<int8_t> showdown_count;
        std::vector<uint16_t> original_ranks;
        uint8_t bs = static_cast<uint8_t>(sig.size());
        compute_matchup_for_board(*this, iso_, sig.data(), bs,
            make_eval_for(sig.data(), bs), ev, valid, category,
            showdown_coeff, showdown_count, build_showdown_coeff, original_ranks,
            build_dense);
        matchup_board_masks_.push_back(board_to_mask(sig.data(), bs));
        matchup_board_size_per_runout_.push_back(bs);
        matchup_equity_per_runout_.emplace_back();   // filled after the walk
        // Under the blocker path these three stay EMPTY, but an entry is
        // still pushed per table: matchup_ev_per_runout_.size() is the
        // deduplicated table COUNT that estimators, gates, telemetry and the
        // GPU's runout indexing all read.
        matchup_ev_per_runout_.push_back(std::move(ev));
        matchup_valid_per_runout_.push_back(std::move(valid));
        matchup_category_per_runout_.push_back(std::move(category));
        if (build_showdown_coeff) {
            matchup_showdown_coeff_per_runout_.push_back(
                std::move(showdown_coeff));
            matchup_showdown_count_per_runout_.push_back(
                std::move(showdown_count));
        }
        matchup_original_ranks_per_runout_.push_back(std::move(original_ranks));
        return new_idx;
    };

    while (!stk.empty()) {
        auto [node, runouts] = std::move(stk.back());
        stk.pop_back();

        // Tag this node with the matchup index for its current board.
        matchup_idx[node] = register_signature(runouts);

        auto nt = static_cast<NodeType>(tree_.node_types[node]);
        if (nt == NodeType::TERMINAL) continue;

        uint32_t off = tree_.children_offset[node];
        uint8_t nch = tree_.num_children[node];
        for (uint8_t k = 0; k < nch; ++k) {
            uint32_t child = tree_.children[off + k];
            std::vector<uint8_t> child_runouts = runouts;
            // If the child was produced by a chance deal, append the dealt card.
            if (tree_.dealt_card[child] != 0xFFu) {
                child_runouts.push_back(tree_.dealt_card[child]);
            }
            stk.push_back({child, std::move(child_runouts)});
        }
    }

    // 2026-09-09 audit P0: MARK every partial-board table that carries a
    // SHOWDOWN terminal — a called pre-river all-in, or every showdown of a
    // collapsed tree — as needing an equity matrix. None of the other
    // showdown representations can express "cards still to come". The
    // matrices are built by build_equity_tables() once the gates have
    // accepted the tree; here only the count is fixed, for the estimators.
    matchup_equity_needed_.assign(matchup_ev_per_runout_.size(), 0);
    for (uint32_t n = 0; n < tree_.total_nodes; ++n) {
        if (static_cast<NodeType>(tree_.node_types[n]) != NodeType::TERMINAL) continue;
        if (static_cast<TerminalType>(tree_.terminal_types[n]) != TerminalType::SHOWDOWN) continue;
        const int32_t mi = matchup_idx[n];
        if (mi < 0 || static_cast<std::size_t>(mi) >= matchup_equity_needed_.size()) continue;
        if (matchup_board_size_per_runout_[static_cast<std::size_t>(mi)] < 5) {
            matchup_equity_needed_[static_cast<std::size_t>(mi)] = 1;
        }
    }

    // Keep matchup_ev_/_valid_ pointing at the root board (idx 0) for
    // backward-compat with code paths that haven't been migrated yet.
    if (!matchup_ev_per_runout_.empty()) {
        matchup_ev_       = matchup_ev_per_runout_[0];
        matchup_valid_    = matchup_valid_per_runout_[0];
        matchup_category_ = matchup_category_per_runout_[0];
        matchup_showdown_coeff_ = !matchup_showdown_coeff_per_runout_.empty()
            ? matchup_showdown_coeff_per_runout_[0]
            : std::vector<float>{};
        matchup_showdown_count_ = !matchup_showdown_count_per_runout_.empty()
            ? matchup_showdown_count_per_runout_[0]
            : std::vector<int8_t>{};
        matchup_original_ranks_ = matchup_original_ranks_per_runout_[0];
    } else if (build_dense) {
        matchup_ev_.assign(static_cast<size_t>(nc) * nc, 0.0f);
        matchup_valid_.assign(static_cast<size_t>(nc) * nc, 0.0f);
        matchup_category_.assign(static_cast<size_t>(nc) * nc, 0u);
        matchup_showdown_coeff_.clear();
        matchup_showdown_count_.clear();
        matchup_original_ranks_.assign(NUM_COMBOS, UINT16_MAX);
    }

    // Fused ev·valid for the CPU best-response showdown (see member doc). Built
    // only when a postsolve pass will run and the extra fused bytes fit inside
    // the same host budget that already bounds the matchup tables; otherwise
    // left empty so postsolve transparently falls back to the unfused read.
    matchup_ev_valid_per_runout_.clear();
    const bool postsolve_will_run =
        config_.compute_exploitability || config_.compute_combo_evs;
    if (build_dense && postsolve_will_run && !matchup_ev_per_runout_.empty()) {
        const size_t ntab = matchup_ev_per_runout_.size();
        const uint64_t fused_total =
            static_cast<uint64_t>(ntab) * nc * nc * sizeof(float);
        const uint64_t tables_total =
            static_cast<uint64_t>(ntab) * per_table_bytes;
        if (tables_total + fused_total <= matchup_byte_cap) {
            matchup_ev_valid_per_runout_.resize(ntab);
            #if defined(_OPENMP)
            #pragma omp parallel for schedule(dynamic, 1)
            #endif
            for (int64_t t = 0; t < static_cast<int64_t>(ntab); ++t) {
                const auto& ev = matchup_ev_per_runout_[static_cast<size_t>(t)];
                const auto& va = matchup_valid_per_runout_[static_cast<size_t>(t)];
                auto& evxv = matchup_ev_valid_per_runout_[static_cast<size_t>(t)];
                evxv.resize(ev.size());
                for (size_t i = 0; i < ev.size(); ++i) evxv[i] = ev[i] * va[i];
            }
        }
    }
}

inline void Solver::build_equity_tables() {
    const uint16_t nc = iso_.num_canonical;
    const std::size_t cells = static_cast<std::size_t>(nc) * nc;
    if (matchup_equity_per_runout_.size() != matchup_equity_needed_.size()) {
        matchup_equity_per_runout_.assign(matchup_equity_needed_.size(), {});
    }
    // Second line of defence behind the peak-host gate (which already prices
    // the needed count): never allocate past the matchup share of the budget.
    const uint64_t per_table_bytes = matchup_dense_materialized_
        ? bytes_for_matchup_tables(1, nc, matchup_bytes_per_cell(config_, iso_))
        : bytes_for_matchup_rank_tables(1);
    const uint64_t matchup_byte_cap = (config_.memory_budget.host_bytes > 0)
        ? (config_.memory_budget.host_bytes / 2ULL)
        : (3ULL * 1024 * 1024 * 1024);
    const uint64_t already =
        static_cast<uint64_t>(matchup_ev_per_runout_.size()) * per_table_bytes;
    uint64_t equity_bytes = 0;
    for (std::size_t t = 0; t < matchup_equity_needed_.size(); ++t) {
        if (!matchup_equity_needed_[t]) continue;
        equity_bytes += bytes_for_equity_tables(1, nc);
        if (matchup_equity_per_runout_[t].size() == cells) continue;  // built earlier
        if (already + equity_bytes > matchup_byte_cap) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                "precompute_matchups would allocate %.2f GB including the "
                "all-in equity tables (cap %.2f GB, nc=%u). Raise "
                "--host-memory-mb.",
                static_cast<double>(already + equity_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(matchup_byte_cap) / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned>(nc));
            throw std::runtime_error(buf);
        }
        // Recover the board from its mask (sorted card order, same as sig).
        const CardMask mask = matchup_board_masks_[t];
        Card board[MAX_BOARD_CARDS];
        uint8_t bs = 0;
        for (Card c = 0; c < NUM_CARDS && bs < MAX_BOARD_CARDS; ++c) {
            if (mask & card_to_mask(c)) board[bs++] = c;
        }
        compute_equity_matchup_for_board(iso_, board, bs, matchup_equity_per_runout_[t]);
    }
}

// ============================================================================
// Node locks
// ============================================================================

inline void Solver::resolve_node_locks() {
    resolved_locks_.clear();
    // 2026-10-06 audit: a lock that does not fit the tree is an error. It
    // used to be dropped (unmatched history), applied to the wrong node (the
    // deepest node an unmatched history reached) or applied unnormalized (a
    // [1] lock on a 3-action node).
    for (const auto& lock : config_.node_locks) {
        const uint32_t node_idx = navigate_to_node(lock.history);
        if (node_idx >= tree_.total_nodes) {
            throw std::invalid_argument("Node lock: history '" + lock.history +
                                        "' is not a node of this tree");
        }
        const auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
        if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) {
            throw std::invalid_argument("Node lock: history '" + lock.history +
                                        "' is not a decision node");
        }
        uint16_t ci = UINT16_MAX;
        if (lock.combo_idx < NUM_COMBOS) {
            ci = iso_.original_to_canonical[lock.combo_idx];
        }
        if (ci == UINT16_MAX) continue;   // blocked by the board / not in a range
        // One frequency per action. A longer vector is accepted only when its
        // tail is all zeros (callers that size by an upper bound). The compact
        // GPU layout allocates exactly num_children rows per node, so a longer
        // array would also spill into the NEXT node's slots on device.
        std::vector<float> strat = lock.strategy;
        const uint8_t n_act = tree_.num_children[node_idx];
        bool tail_zero = true;
        for (std::size_t a = n_act; a < strat.size(); ++a) tail_zero = tail_zero && strat[a] == 0.0f;
        if (strat.size() < n_act || !tail_zero) {
            std::string labels;
            for (const auto& l : get_action_labels_at(node_idx)) {
                if (!labels.empty()) labels += ", ";
                labels += l;
            }
            throw std::invalid_argument(
                "Node lock at '" + lock.history + "' gives " +
                std::to_string(strat.size()) + " frequencies but the node has " +
                std::to_string(n_act) + " actions (" + labels + ")");
        }
        strat.resize(n_act);
        float sum = 0.0f;
        for (float v : strat) sum += v;
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
            throw std::invalid_argument("Node lock at '" + lock.history +
                                        "' has no positive frequency");
        }
        for (float& v : strat) v /= sum;
        resolved_locks_[{node_idx, ci}] = std::move(strat);
    }
}

inline void Solver::apply_node_locks() {
    if (resolved_locks_.empty()) return;
    strategy_.apply_locks(resolved_locks_, iso_.num_canonical);
}

// ============================================================================
// EV forward pass (post-solve, CPU, operates on final strategy_)
// ============================================================================

inline std::vector<float> Solver::cpu_ev_traverse(
    uint32_t node_idx, int perspective,
    std::vector<float>& reach_oop, std::vector<float>& reach_ip,
    std::map<uint32_t, std::vector<float>>* out_node_values,
    const std::set<uint32_t>* visible_filter,
    std::map<uint32_t, std::vector<float>>* out_node_opp_compat) const
{
    // Helper: write the per-combo values to the out-map (if requested) and
    // then return them. Used at every return point so the map records every
    // visited node's values during a single root traversal.
    //
    // Phase 3 (10-point plan): when `visible_filter` is non-null we only
    // record nodes the strategy tree will actually emit. The traversal still
    // recurses through every node — we need their EVs to compute parents
    // correctly — but we drop the per-combo vector once we've used it,
    // saving O(visited_nodes × nc × 4 B) of host RAM for the typical
    // 8-deep tree where only a few hundred nodes get emitted.
    uint16_t nc = iso_.num_canonical;
    auto record = [&](std::vector<float>&& vals) -> std::vector<float> {
        if (out_node_values || out_node_opp_compat) {
            const bool keep = (visible_filter == nullptr) ||
                              (visible_filter->find(node_idx) != visible_filter->end());
            if (keep && out_node_values) (*out_node_values)[node_idx] = vals;
            // Capture, PER HAND, the opponent reach mass at this node that is
            // card-compatible with that hand on this node's board, so the
            // caller can normalize the (counterfactual) values into conditional
            // "chips per hand" — EV given the node is reached AND given the
            // hands can both be dealt, the PIO convention. A scalar mass over
            // the whole opponent range (pre-2026-09) understated every hand by
            // its blocker share (~8% on a flop) and did so unevenly across hands.
            if (keep && out_node_opp_compat) {
                const auto& opp = (perspective == 0) ? reach_ip : reach_oop;
                std::vector<float> compat(nc, 0.0f);
                fold_blocker::compatible_opponent_mass(
                    iso_, board_mask_at(node_idx), opp.data(), compat.data());
                (*out_node_opp_compat)[node_idx] = std::move(compat);
            }
        }
        return std::move(vals);
    };
    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);

    if (nt == NodeType::TERMINAL) {
        std::vector<float> values;
        postsolve_terminal_values(node_idx, perspective, reach_oop, reach_ip, values);
        return record(std::move(values));
    }

    if (nt == NodeType::CHANCE) {
        // Enumerate runouts: weighted average over all chance children.
        // weight==0 should never occur (TreeNode default is 1); treat as 1
        // rather than silently dropping the child, which would bias the
        // average toward survivors.
        uint8_t nch = tree_.num_children[node_idx];
        if (nch == 0) return record(std::vector<float>(nc, 0.0f));
        std::vector<float> avg(nc, 0.0f);
        uint32_t total_weight = 0;
        uint32_t off = tree_.children_offset[node_idx];
        for (uint8_t k = 0; k < nch; ++k) {
            uint32_t child = tree_.children[off + k];
            uint32_t weight = (child < tree_.runout_weight.size())
                                ? tree_.runout_weight[child] : 1;
            if (weight == 0) weight = 1;
            std::vector<float> child_vals = cpu_ev_traverse(
                child, perspective, reach_oop, reach_ip, out_node_values,
                visible_filter, out_node_opp_compat);
            for_runout_orbit(&runout_maps_, child, weight,
                [&](float w) { for (uint16_t c = 0; c < nc; ++c) avg[c] += w * child_vals[c]; },
                [&](uint32_t map) {
                    const uint16_t* m = runout_maps_.maps.data() + static_cast<std::size_t>(map) * nc;
                    for (uint16_t c = 0; c < nc; ++c) avg[c] += child_vals[m[c]];
                });
            total_weight += weight;
        }
        if (total_weight > 0) {
            // Conditional on both players' hole cards — see types.h.
            float inv = 1.0f / static_cast<float>(chance_runout_denominator(total_weight));
            for (uint16_t c = 0; c < nc; ++c) avg[c] *= inv;
        }
        return record(std::move(avg));
    }

    int acting = tree_.active_player[node_idx];
    uint8_t na = tree_.num_children[node_idx];
    std::vector<float> strat_scratch;
    const float* strat = strategy_.row(node_idx, strat_scratch);
    if (strat == nullptr) {
        return record(std::vector<float>(nc, 0.0f));
    }

    std::vector<float> node_vals(nc, 0.0f);
    uint32_t action_offset = tree_.children_offset[node_idx];
    if (acting == perspective) {
        for (uint8_t a = 0; a < na; ++a) {
            uint32_t child = tree_.children[action_offset + a];
            std::vector<float> child_vals =
                cpu_ev_traverse(child, perspective, reach_oop, reach_ip,
                                out_node_values, visible_filter, out_node_opp_compat);
            for (uint16_t c = 0; c < nc; ++c) {
                node_vals[c] += strat[a * nc + c] * child_vals[c];
            }
        }
    } else {
        auto& acting_reach = (acting == 0) ? reach_oop : reach_ip;
        std::vector<float> saved(nc);
        for (uint8_t a = 0; a < na; ++a) {
            uint32_t child = tree_.children[action_offset + a];
            for (uint16_t c = 0; c < nc; ++c) {
                saved[c] = acting_reach[c];
                acting_reach[c] *= strat[a * nc + c];
            }
            std::vector<float> child_vals =
                cpu_ev_traverse(child, perspective, reach_oop, reach_ip,
                                out_node_values, visible_filter, out_node_opp_compat);
            for (uint16_t c = 0; c < nc; ++c) acting_reach[c] = saved[c];
            for (uint16_t c = 0; c < nc; ++c) node_vals[c] += child_vals[c];
        }
    }
    return record(std::move(node_vals));
}

inline void Solver::compute_combo_evs() {
    uint16_t nc = iso_.num_canonical;
    ev_.assign(nc, 0.0f);
    if (strategy_.empty() || nc == 0) return;

    // Prefer GPU postsolve when the backend supports it. Falls back to CPU
    // traversal on empty / size-mismatched return (treated as "not supported").
    std::vector<float> oop_evs_raw;
    if (!config_.force_cpu_postsolve &&
        backend_ && backend_->supports_gpu_postsolve()) {
        oop_evs_raw = backend_->compute_combo_evs_gpu(/*perspective=*/0);
    }
    if (oop_evs_raw.size() != nc) {
        auto r_oop = oop_reach_;
        auto r_ip  = ip_reach_;
        oop_evs_raw = cpu_ev_traverse(0, 0, r_oop, r_ip);
    }

    // Conditional EV per hand (PIO convention): the raw value is a sum over
    // the IP hands that can be dealt alongside c, so divide by THAT mass —
    // not by the whole IP range, which counts hands sharing a card with c
    // and so understated every EV by the hand's blocker share (~8% on a
    // flop, unevenly across hands). 2026-09-09 audit P0.
    std::vector<float> compat(nc, 0.0f);
    fold_blocker::compatible_opponent_mass(
        iso_, board_to_mask(config_.board.data(), config_.board_size),
        ip_reach_.data(), compat.data());
    for (uint16_t c = 0; c < nc; ++c) {
        const float v = (compat[c] > 0.0f) ? (oop_evs_raw[c] / compat[c]) : 0.0f;
        // The GPU postsolve path can hand back non-finite raw values on
        // run-to-run noise; keep ev_ finite so downstream consumers
        // (analyze_combo, JSON) never see inf/nan.
        ev_[c] = std::isfinite(v) ? v : 0.0f;
    }
}

// ============================================================================
// Exploitability via per-combo Best Response
// ============================================================================

inline CardMask Solver::board_mask_at(uint32_t node_idx) const {
    const int32_t mi = (node_idx < tree_.matchup_idx.size()) ? tree_.matchup_idx[node_idx] : 0;
    if (mi >= 0 && static_cast<std::size_t>(mi) < matchup_board_masks_.size()) {
        return matchup_board_masks_[static_cast<std::size_t>(mi)];
    }
    return board_to_mask(config_.board.data(), config_.board_size);
}

inline std::vector<float> Solver::player_reach_at(uint32_t node_idx, int player) const {
    std::vector<float> reach = (player == 0) ? oop_reach_ : ip_reach_;
    if (node_idx == 0 || node_idx >= tree_.total_nodes || strategy_.empty()) return reach;
    // Path root → node as (parent, child slot) pairs.
    std::vector<std::pair<uint32_t, uint8_t>> path;
    for (uint32_t cur = node_idx; cur != 0;) {
        const uint32_t parent = tree_.parent_indices[cur];
        const uint32_t off = tree_.children_offset[parent];
        uint8_t slot = 0xFF;
        for (uint8_t k = 0; k < tree_.num_children[parent]; ++k) {
            if (tree_.children[off + k] == cur) { slot = k; break; }
        }
        if (slot == 0xFF) break;   // inconsistent tree
        path.push_back({parent, slot});
        cur = parent;
    }
    const uint16_t nc = iso_.num_canonical;
    const auto own = (player == 0) ? NodeType::PLAYER_OOP : NodeType::PLAYER_IP;
    std::vector<float> strat_scratch;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        const uint32_t n = it->first;
        if (static_cast<NodeType>(tree_.node_types[n]) != own) continue;
        const float* strat = strategy_.row(n, strat_scratch);
        if (strat == nullptr) continue;
        const std::size_t base = static_cast<std::size_t>(it->second) * nc;
        for (uint16_t c = 0; c < nc && c < reach.size(); ++c) {
            reach[c] *= strat[base + c];
        }
    }
    return reach;
}

inline double Solver::legal_joint_mass() const {
    return fold_blocker::legal_joint_mass(
        iso_, board_to_mask(config_.board.data(), config_.board_size),
        oop_reach_, ip_reach_);
}

// ============================================================================
// Postsolve terminal evaluation — shared by the EV and best-response sweeps
// ============================================================================
//
// One body for both sweeps. Their terminal blocks used to be line-for-line
// duplicates, and the 2026-09-09 audit found the same defects in both: payoffs
// were UNRAKED while the CFR kernels solved the raked game (so the "best
// response" was measured against a different game than the strategy), and
// the fold rake base was the whole pot instead of the matched pot. The payoff
// model here is the one every CFR kernel uses (types.h: terminal_rake;
// cpu_backend.h / cpu_backend_levelized.h / eval_kernel.cu compute the same
// numbers), so BR and CFR now agree on the game.
//
// Showdown, in the linear form the fractional-equity tables need:
//
//   payoff_self(ev) = A·ev_self + B,   A = half_pot − rake/2,  B = −rake/2
//
// reproduces win = half_pot − rake, lose = −half_pot, tie = −rake/2 at
// ev ∈ {+1, −1, 0} exactly; rake == 0 gives A = half_pot, B = 0 and the
// pre-audit arithmetic bit-for-bit. `ev` is OOP-oriented in every table, so
// ev_self = −ev from the IP perspective.
inline void Solver::postsolve_terminal_values(
    uint32_t node_idx, int self_player,
    const std::vector<float>& reach_oop, const std::vector<float>& reach_ip,
    std::vector<float>& values) const
{
    const uint16_t nc = iso_.num_canonical;
    values.assign(nc, 0.0f);
    const auto tt = static_cast<TerminalType>(tree_.terminal_types[node_idx]);
    const float pot_total = tree_.pots[node_idx];
    const float half_pot  = pot_total * 0.5f;

    const int32_t mi = (node_idx < tree_.matchup_idx.size()) ? tree_.matchup_idx[node_idx] : 0;
    const std::size_t m = (mi >= 0) ? static_cast<std::size_t>(mi) : 0u;
    const bool have_board_mask = m < matchup_board_masks_.size();
    const bool have_rank_table = m < matchup_original_ranks_per_runout_.size();
    const bool have_dense = matchup_dense_materialized_
        && m < matchup_valid_per_runout_.size()
        && matchup_valid_per_runout_[m].size() == static_cast<std::size_t>(nc) * nc;

    const auto& opp_reach = (self_player == 0) ? reach_ip : reach_oop;
    // Dense tables hold per-canonical-PAIR fractions, so the opponent side is
    // weighted by its orbit size. The blockers weight each original
    // themselves and take the RAW reach.
    std::vector<float> opp_w(nc);
    for (uint16_t j = 0; j < nc; ++j) {
        opp_w[j] = opp_reach[j] * static_cast<float>(iso_.canonical_weights[j]);
    }

    if (tt != TerminalType::SHOWDOWN) {
        // Fold: the winner collects only the MATCHED pot — the uncalled bet
        // goes back to the bettor — and pays the rake on that matched pot.
        const uint32_t parent = tree_.parent_indices[node_idx];
        const float unmatched_bet =
            (parent < tree_.total_nodes) ? tree_.bet_into[parent] : 0.0f;
        const float matched_pot = pot_total - unmatched_bet;
        const float fold_rake =
            terminal_rake(matched_pot, config_.rake_rate, config_.rake_cap);
        const float gain = matched_pot * 0.5f;
        const bool self_wins = (self_player == 0)
            ? (tt == TerminalType::FOLD_IP)
            : (tt == TerminalType::FOLD_OOP);
        const float self_payoff = self_wins ? (gain - fold_rake) : -gain;

        // valid is pure card compatibility, so the fold blocker computes the
        // identical reduction from the board mask alone (any iso, any range).
        if (have_board_mask) {
            fold_blocker::fold_dense(
                iso_, matchup_board_masks_[m], opp_reach.data(),
                /*skip_mask=*/nullptr, self_payoff, values.data(), nc);
            return;
        }
        if (!have_dense) {
            throw std::runtime_error(
                "postsolve fold terminal has neither a board mask nor dense "
                "tables (matchup table " + std::to_string(m) + ")");
        }
        const auto& m_valid = matchup_valid_per_runout_[m];
        if (self_player == 0) {
            detail::postsolve_parallel_for(
                static_cast<uint32_t>(nc),
                config_.parallel_postsolve,
                config_.postsolve_threads,
                [&](uint32_t cidx) {
                    const uint16_t c = static_cast<uint16_t>(cidx);
                    const size_t base = static_cast<size_t>(c) * nc;
                    float opp_total = 0.0f;
                    for (uint16_t cj = 0; cj < nc; ++cj)
                        opp_total += opp_w[cj] * m_valid[base + cj];
                    values[c] = self_payoff * opp_total;
                });
        } else {
            for (uint16_t ci = 0; ci < nc; ++ci) {
                const float sc = opp_w[ci] * self_payoff;
                if (sc == 0.0f) continue;
                const float* va_row = &m_valid[static_cast<size_t>(ci) * nc];
                for (uint16_t c = 0; c < nc; ++c) values[c] += sc * va_row[c];
            }
        }
        return;
    }

    // ---- Showdown ----
    const float rake   = terminal_rake(pot_total, config_.rake_rate, config_.rake_cap);
    const float win_p  = half_pot - rake;
    const float lose_p = -half_pot;
    const float tie_p  = -0.5f * rake;
    const float A      = half_pot - 0.5f * rake;   // (win − lose) / 2
    const float B      = -0.5f * rake;             // (win + lose) / 2 == tie

    // 2026-09-09 audit P0: a showdown with cards still to come is settled on
    // the equity table — never on the current board's ranks. Same linear
    // payoff, eq already carries the compatibility fraction; the B term needs
    // the plain compatibility sum, which the fold blocker provides.
    if (!all_in_tables_used() && m < matchup_equity_needed_.size() && matchup_equity_needed_[m]) {
        throw std::logic_error("the CPU postsolve of a street kernel solve needs force_cpu_postsolve");
    }
    if (m < matchup_equity_per_runout_.size() &&
        matchup_equity_per_runout_[m].size() == static_cast<std::size_t>(nc) * nc) {
        const float* eq = matchup_equity_per_runout_[m].data();
        if (self_player == 0) {
            detail::postsolve_parallel_for(
                static_cast<uint32_t>(nc),
                config_.parallel_postsolve,
                config_.postsolve_threads,
                [&](uint32_t cidx) {
                    const uint16_t c = static_cast<uint16_t>(cidx);
                    const float* row = eq + static_cast<size_t>(c) * nc;
                    float s1 = 0.0f;
                    for (uint16_t cj = 0; cj < nc; ++cj) s1 += opp_w[cj] * row[cj];
                    values[c] = s1 * A;
                });
        } else {
            for (uint16_t ci = 0; ci < nc; ++ci) {
                const float w = opp_w[ci];
                if (w == 0.0f) continue;
                const float sa = w * A;
                const float* row = eq + static_cast<size_t>(ci) * nc;
                for (uint16_t c = 0; c < nc; ++c) values[c] -= sa * row[c];
            }
        }
        if (B != 0.0f && have_board_mask) {
            std::vector<float> compat(nc, 0.0f);
            fold_blocker::fold_dense(iso_, matchup_board_masks_[m], opp_reach.data(),
                                     /*skip_mask=*/nullptr, B, compat.data(), nc);
            for (uint16_t c = 0; c < nc; ++c) values[c] += compat[c];
        }
        return;
    }

    // A4-host inc 1/2: rank-blocker showdown on RankBlockerOnly plans (its
    // payoffs are the raked ones now, same as the CFR kernels).
    if (postsolve_blocker_enabled() && have_rank_table) {
        static thread_local showdown_rank_blocker::Scratch scratch;
        showdown_rank_blocker::showdown_dense_singleton(
            iso_, matchup_original_ranks_per_runout_[m], opp_w.data(),
            /*skip_mask=*/nullptr, values.data(), nc,
            win_p, lose_p, tie_p, scratch);
        return;
    }
    if (!have_dense) {
        // inc 3: the dense fallback would read tables that were never built.
        throw std::runtime_error(
            "postsolve showdown fell back to the dense tables, which this "
            "solve never materialized (A4-host inc 3; matchup table "
            + std::to_string(m) + ")");
    }

    const auto& m_ev    = matchup_ev_per_runout_[m];
    const auto& m_valid = matchup_valid_per_runout_[m];
    // Fused ev·valid fast path (half the showdown read bytes). nullptr ⇒
    // multiply on the fly.
    const float* evxv = (m < matchup_ev_valid_per_runout_.size() &&
                         matchup_ev_valid_per_runout_[m].size() == m_ev.size())
        ? matchup_ev_valid_per_runout_[m].data() : nullptr;
    const bool raked = (B != 0.0f);

    if (self_player == 0) {
        // values[c] = A·Σ_j opp_w[j]·ev[c,j]·valid[c,j] + B·Σ_j opp_w[j]·valid[c,j]
        detail::postsolve_parallel_for(
            static_cast<uint32_t>(nc),
            config_.parallel_postsolve,
            config_.postsolve_threads,
            [&](uint32_t cidx) {
                const uint16_t c = static_cast<uint16_t>(cidx);
                const size_t base = static_cast<size_t>(c) * nc;
                float s1 = 0.0f;
                if (evxv) {
                    const float* row = evxv + base;
                    for (uint16_t cj = 0; cj < nc; ++cj) s1 += opp_w[cj] * row[cj];
                } else {
                    for (uint16_t cj = 0; cj < nc; ++cj)
                        s1 += opp_w[cj] * m_ev[base + cj] * m_valid[base + cj];
                }
                float v = s1 * A;
                if (raked) {
                    float s2 = 0.0f;
                    for (uint16_t cj = 0; cj < nc; ++cj) s2 += opp_w[cj] * m_valid[base + cj];
                    v += s2 * B;
                }
                values[c] = v;
            });
    } else {
        // IP: values[c] = −A·Σ_ci opp_w[ci]·ev[ci,c]·valid[ci,c] + B·Σ_ci opp_w[ci]·valid[ci,c].
        // The natural loop fixes c and sweeps ci, so ev[ci*nc + c] is
        // COLUMN-strided. Restructure into a row-major accumulate: stream each
        // matrix row ci contiguously, scaled by its reach, into the output.
        // Parallelize over disjoint output blocks (writes never collide) and
        // skip zero-reach rows (sparse ranges).
        constexpr uint32_t blk = 32;
        const uint32_t nblocks = (static_cast<uint32_t>(nc) + blk - 1) / blk;
        detail::postsolve_parallel_for(
            nblocks,
            config_.parallel_postsolve,
            config_.postsolve_threads,
            [&](uint32_t b) {
                const uint32_t c0 = b * blk;
                const uint32_t c1 = std::min<uint32_t>(nc, c0 + blk);
                for (uint16_t ci = 0; ci < nc; ++ci) {
                    const float w = opp_w[ci];
                    if (w == 0.0f) continue;
                    const float sa = w * A;
                    const size_t base = static_cast<size_t>(ci) * nc;
                    if (evxv) {
                        const float* row = evxv + base;
                        for (uint32_t c = c0; c < c1; ++c) values[c] -= sa * row[c];
                    } else {
                        const float* ev_row = &m_ev[base];
                        const float* va_row = &m_valid[base];
                        for (uint32_t c = c0; c < c1; ++c)
                            values[c] -= sa * ev_row[c] * va_row[c];
                    }
                    if (raked) {
                        const float sb = w * B;
                        const float* va_row = &m_valid[base];
                        for (uint32_t c = c0; c < c1; ++c) values[c] += sb * va_row[c];
                    }
                }
            });
    }
}

inline std::vector<float> Solver::cpu_best_response_traverse(
    uint32_t node_idx, int player,
    std::vector<float>& reach_oop, std::vector<float>& reach_ip) const
{
    uint16_t nc = iso_.num_canonical;
    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);

    if (nt == NodeType::TERMINAL) {
        std::vector<float> values;
        postsolve_terminal_values(node_idx, player, reach_oop, reach_ip, values);
        return values;
    }

    if (nt == NodeType::CHANCE) {
        // Enumerate runouts: weighted average over all chance children.
        // weight==0 should never occur; treat as 1 (see cpu_ev_traverse).
        uint8_t nch = tree_.num_children[node_idx];
        if (nch == 0) return std::vector<float>(nc, 0.0f);
        std::vector<float> avg(nc, 0.0f);
        uint32_t total_weight = 0;
        uint32_t off = tree_.children_offset[node_idx];
        for (uint8_t k = 0; k < nch; ++k) {
            uint32_t child = tree_.children[off + k];
            uint32_t weight = (child < tree_.runout_weight.size())
                                ? tree_.runout_weight[child] : 1;
            if (weight == 0) weight = 1;
            std::vector<float> child_vals = cpu_best_response_traverse(
                child, player, reach_oop, reach_ip);
            for_runout_orbit(&runout_maps_, child, weight,
                [&](float w) { for (uint16_t c = 0; c < nc; ++c) avg[c] += w * child_vals[c]; },
                [&](uint32_t map) {
                    const uint16_t* m = runout_maps_.maps.data() + static_cast<std::size_t>(map) * nc;
                    for (uint16_t c = 0; c < nc; ++c) avg[c] += child_vals[m[c]];
                });
            total_weight += weight;
        }
        if (total_weight > 0) {
            // Conditional on both players' hole cards — see types.h.
            float inv = 1.0f / static_cast<float>(chance_runout_denominator(total_weight));
            for (uint16_t c = 0; c < nc; ++c) avg[c] *= inv;
        }
        return avg;
    }

    int acting = tree_.active_player[node_idx];
    uint8_t na = tree_.num_children[node_idx];
    if (na == 0) return std::vector<float>(nc, 0.0f);

    if (acting == player) {
        // BR: each combo picks its best action independently
        uint32_t action_offset = tree_.children_offset[node_idx];
        uint32_t first_child = tree_.children[action_offset];
        std::vector<float> best =
            cpu_best_response_traverse(first_child, player, reach_oop, reach_ip);
        for (uint8_t a = 1; a < na; ++a) {
            uint32_t child = tree_.children[action_offset + a];
            std::vector<float> child_vals =
                cpu_best_response_traverse(child, player, reach_oop, reach_ip);
            for (uint16_t c = 0; c < nc; ++c) {
                best[c] = std::max(best[c], child_vals[c]);
            }
        }
        return best;
    }

    // Opponent: play averaged strategy, absorbed into reach, then sum children
    std::vector<float> strat_scratch;
    const float* strat = strategy_.row(node_idx, strat_scratch);
    std::vector<float> node_vals(nc, 0.0f);
    uint32_t action_offset = tree_.children_offset[node_idx];
    auto& acting_reach = (acting == 0) ? reach_oop : reach_ip;
    std::vector<float> saved(nc);
    for (uint8_t a = 0; a < na; ++a) {
        uint32_t child = tree_.children[action_offset + a];
        for (uint16_t c = 0; c < nc; ++c) {
            saved[c] = acting_reach[c];
            if (strat != nullptr) {
                acting_reach[c] *= strat[a * nc + c];
            }
        }
        std::vector<float> child_vals =
            cpu_best_response_traverse(child, player, reach_oop, reach_ip);
        for (uint16_t c = 0; c < nc; ++c) acting_reach[c] = saved[c];
        for (uint16_t c = 0; c < nc; ++c) {
            node_vals[c] += child_vals[c];
        }
    }
    return node_vals;
}

inline float Solver::compute_exploitability() {
    if (!solved_) return 0.0f;
    uint16_t nc = iso_.num_canonical;
    // A GPU probe (finalize_for_probe) leaves strategy_ empty on purpose:
    // the device passes need no host strategy. Only the CPU traversals
    // below do, and they materialize it on demand.
    const bool gpu_postsolve = !config_.force_cpu_postsolve &&
        backend_ && backend_->supports_gpu_postsolve();
    auto ensure_host_strategy = [&]() {
        if (strategy_.empty() && backend_) {
            backend_->finalize();
            strategy_ = backend_->take_final_strategy();
        }
    };
    // Never answer 0 for want of a host strategy: a probe reads 0 as
    // "target met" and stops the solve (GpuPostsolveParity caught exactly
    // that with force_cpu_postsolve on a GPU solve, 2026-09-10).
    if (strategy_.empty()) {
        if (!backend_) return 0.0f;
        if (!gpu_postsolve) ensure_host_strategy();
        if (strategy_.empty() && !gpu_postsolve) return 0.0f;
    }

    std::vector<float> br_oop_per_combo;
    std::vector<float> br_ip_per_combo;

    // Prefer GPU postsolve. Both BR vectors must be size==nc to count as a
    // success — anything else falls back to CPU traversal.
    if (gpu_postsolve) {
        br_oop_per_combo = backend_->compute_best_response_gpu(0);
        br_ip_per_combo  = backend_->compute_best_response_gpu(1);
    }
    bool gpu_ok = (br_oop_per_combo.size() == nc &&
                   br_ip_per_combo.size()  == nc);

    if (!gpu_ok) {
        ensure_host_strategy();
        if (config_.parallel_postsolve) {
            auto oop_future = std::async(std::launch::async, [&]() {
                auto r_oop = oop_reach_;
                auto r_ip  = ip_reach_;
                return cpu_best_response_traverse(0, 0, r_oop, r_ip);
            });
            auto ip_future = std::async(std::launch::async, [&]() {
                auto r_oop = oop_reach_;
                auto r_ip  = ip_reach_;
                return cpu_best_response_traverse(0, 1, r_oop, r_ip);
            });
            br_oop_per_combo = oop_future.get();
            br_ip_per_combo = ip_future.get();
        } else {
            auto r_oop = oop_reach_;
            auto r_ip  = ip_reach_;
            br_oop_per_combo = cpu_best_response_traverse(0, 0, r_oop, r_ip);

            r_oop = oop_reach_;
            r_ip  = ip_reach_;
            br_ip_per_combo = cpu_best_response_traverse(0, 1, r_oop, r_ip);
        }
    }

    // Exploitability = ½ Σ_p (BR_p − EV_p), every term an expectation over
    // the LEGAL joint deal (card-compatible hand pairs). The per-combo BR /
    // EV values are counterfactual sums over the opponent's compatible
    // hands, so Σ_c reach·w·value is a sum over legal pairs and the right
    // denominator is the legal joint mass — not the product of the two
    // unconditional range masses, which counts pairs that share a card and
    // understated the number by ~8-9% (2026-09-09 audit P0).
    //
    // Rake: EV_OOP + EV_IP = −E[rake] ≠ 0, so the zero-sum shortcut
    // (BR_OOP + BR_IP)/2 is only valid unraked. With rake the EV terms are
    // computed under the SAME raked payoff model as the BR sweep.
    const double mass = legal_joint_mass();
    if (mass <= 0.0) {
        if (config_.allow_unreachable_ranges) return 0.0f;
        throw std::runtime_error(
            "exploitability is undefined: the OOP and IP ranges have no "
            "card-compatible hand pair on this board");
    }
    double br_oop_total = 0.0, br_ip_total = 0.0;
    for (uint16_t c = 0; c < nc; ++c) {
        const double w = static_cast<double>(iso_.canonical_weights[c]);
        br_oop_total += static_cast<double>(oop_reach_[c]) * w * br_oop_per_combo[c];
        br_ip_total  += static_cast<double>(ip_reach_[c])  * w * br_ip_per_combo[c];
    }
    double ev_total = 0.0;
    const bool raked = config_.rake_rate > 0.0f && config_.rake_cap > 0.0f;
    if (raked) {
        for (int p = 0; p < 2; ++p) {
            std::vector<float> ev_raw;
            if (gpu_ok) ev_raw = backend_->compute_combo_evs_gpu(p);
            if (ev_raw.size() != nc) {
                ensure_host_strategy();
                auto r_oop = oop_reach_;
                auto r_ip  = ip_reach_;
                ev_raw = cpu_ev_traverse(0, p, r_oop, r_ip);
            }
            const auto& reach = (p == 0) ? oop_reach_ : ip_reach_;
            for (uint16_t c = 0; c < nc; ++c) {
                ev_total += static_cast<double>(reach[c])
                          * static_cast<double>(iso_.canonical_weights[c])
                          * ev_raw[c];
            }
        }
    }
    const double exploit_chips = (br_oop_total + br_ip_total - ev_total) / (2.0 * mass);
    const float exploit = static_cast<float>(
        exploit_chips / std::max(static_cast<double>(config_.pot), 1e-9) * 100.0);
    // 2026-10-06 audit: std::max(0, NaN) is 0, so a NaN solve used to read
    // as "converged" and stop at the next probe. Non-finite is an error.
    if (!std::isfinite(exploit)) {
        throw std::runtime_error(
            "The solve produced non-finite values (NaN/Inf) - its strategies "
            "are not usable. Check the range weights and bet sizes.");
    }
    return std::max(0.0f, exploit);
}

// ============================================================================
// Tree navigation & result extraction
// ============================================================================

inline std::vector<std::string> Solver::get_action_labels_at(uint32_t node_idx) const {
    std::vector<std::string> labels;
    if (node_idx >= tree_.total_nodes) return labels;
    uint32_t offset = tree_.children_offset[node_idx];
    uint8_t num_children = tree_.num_children[node_idx];
    float pot = tree_.pots[node_idx];
    const float to_call = tree_.bet_into[node_idx];
    for (uint8_t i = 0; i < num_children; ++i) {
        auto at = static_cast<ActionType>(tree_.child_action_types[offset + i]);
        float amt = tree_.child_action_amts[offset + i];
        labels.push_back(action_to_label(at, amt, pot, to_call));
    }
    // 2026-10-06 audit: two sizes that round to one percentage (0.5 and
    // 0.505 → "Bet_50" twice) gave duplicate JSON keys, and the second child
    // could never be navigated to. Labels are unique per node: colliding
    // ones are re-printed with 1, 2, 3 decimals until they differ.
    auto collides = [&](std::size_t i) {
        for (std::size_t j = 0; j < labels.size(); ++j)
            if (j != i && labels[j] == labels[i]) return true;
        return false;
    };
    for (int decimals = 1; decimals <= 3; ++decimals) {
        std::vector<std::size_t> dup;
        for (std::size_t i = 0; i < labels.size(); ++i)
            if (collides(i)) dup.push_back(i);
        if (dup.empty()) break;
        for (std::size_t i : dup) {
            auto at = static_cast<ActionType>(tree_.child_action_types[offset + i]);
            float amt = tree_.child_action_amts[offset + i];
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(decimals)
                << action_size_pct(at, amt, pot, to_call);
            std::string num = oss.str();
            while (!num.empty() && num.back() == '0') num.pop_back();
            if (!num.empty() && num.back() == '.') num.pop_back();
            labels[i] = std::string(at == ActionType::BET ? "Bet_" : "Raise_") + num;
        }
    }
    return labels;
}

inline std::vector<std::pair<std::string, float>> Solver::extract_global_strategy_at(uint32_t node_idx) const {
    std::vector<std::pair<std::string, float>> global_strat;
    std::vector<float> strat_scratch;
    const float* strat = (!solved_ || node_idx >= tree_.total_nodes || strategy_.empty())
        ? nullptr : strategy_.row(node_idx, strat_scratch);
    if (strat == nullptr) {
        return global_strat;
    }
    uint8_t n_act = tree_.num_children[node_idx];
    if (n_act == 0) return global_strat;

    std::vector<float> totals(n_act, 0.0f);
    float grand_total = 0;
    auto labels = get_action_labels_at(node_idx);

    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    bool is_ip = (nt == NodeType::PLAYER_IP);
    const std::vector<float> reach = player_reach_at(node_idx, is_ip ? 1 : 0);
    // Members of a class a turn/river card blocks cannot be dealt here.
    const CardMask dead = board_mask_at(node_idx);
    const auto& combo_table = get_combo_table();

    for (uint16_t c = 0; c < iso_.num_canonical; ++c) {
        uint32_t live_members = 0;
        for (uint16_t o : iso_.canonical_to_originals[c]) {
            if (!combo_table[o].conflicts_with(dead)) ++live_members;
        }
        float weight = static_cast<float>(live_members);
        float reach_w = (c < reach.size()) ? reach[c] : 1.0f;
        weight *= reach_w;
        for (uint8_t a = 0; a < n_act; ++a) {
            size_t idx = a * iso_.num_canonical + c;
            float val = strat[idx] * weight;
            totals[a] += val;
            grand_total += val;
        }
    }

    for (uint8_t a = 0; a < n_act; ++a) {
        float pct = (grand_total > 0) ? (totals[a] / grand_total * 100.0f) : 0;
        global_strat.push_back({labels[a], pct});
    }
    return global_strat;
}

inline std::vector<std::pair<std::string,
    std::vector<std::pair<std::string, float>>>>
    Solver::extract_combo_strategies_at(uint32_t node_idx) const
{
    std::vector<std::pair<std::string,
        std::vector<std::pair<std::string, float>>>> out;
    std::vector<float> strat_scratch;
    const float* strat = (!solved_ || node_idx >= tree_.total_nodes || strategy_.empty())
        ? nullptr : strategy_.row(node_idx, strat_scratch);
    if (strat == nullptr) {
        return out;
    }
    uint8_t n_act = tree_.num_children[node_idx];
    if (n_act == 0) return out;

    auto labels = get_action_labels_at(node_idx);
    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    bool is_ip = (nt == NodeType::PLAYER_IP);
    const std::vector<float> reach = player_reach_at(node_idx, is_ip ? 1 : 0);
    const CardMask dead = board_mask_at(node_idx);

    const auto& combo_table = get_combo_table();

    // Per-grid-label aggregation. Each grid label (e.g. "AKs") can map to
    // multiple canonical slots (different suit orientations post-flop). We
    // sum action * reach across those slots, then normalize per label.
    std::map<std::string, std::vector<float>> totals;  // label → per-action sum
    std::map<std::string, float> weights;              // label → summed reach

    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        uint16_t ci = iso_.original_to_canonical[i];
        if (ci == UINT16_MAX) continue;
        if (combo_table[i].conflicts_with(dead)) continue;
        std::string label = combo_to_grid_label(combo_table[i]);
        float reach_w = (ci < reach.size()) ? reach[ci] : 0.0f;
        if (reach_w <= 0.0f) continue;  // not in the range at this node

        auto& arr = totals[label];
        if (arr.empty()) arr.assign(n_act, 0.0f);
        for (uint8_t a = 0; a < n_act; ++a) {
            size_t idx = a * iso_.num_canonical + ci;
            arr[a] += strat[idx] * reach_w;
        }
        weights[label] += reach_w;
    }

    for (auto& [label, arr] : totals) {
        float w = weights[label];
        if (w <= 0.0f) continue;
        std::vector<std::pair<std::string, float>> entry;
        entry.reserve(n_act);
        for (uint8_t a = 0; a < n_act; ++a) {
            entry.push_back({labels[a], arr[a] / w});  // [0, 1]
        }
        out.push_back({label, std::move(entry)});
    }

    // Also emit per-specific-combo strategies (e.g. "AhKs", "AsKh") so the
    // UI's combo-variants panel can show per-variant frequencies. Different
    // suit orientations may land in different canonical slots post-flop
    // (e.g. flush-draw vs no-FD vs board-blocker), so the strategy can
    // legitimately differ between variants of the same grid label.
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        uint16_t ci = iso_.original_to_canonical[i];
        if (ci == UINT16_MAX) continue;
        if (combo_table[i].conflicts_with(dead)) continue;
        float reach_w = (ci < reach.size()) ? reach[ci] : 0.0f;
        if (reach_w <= 0.0f) continue;

        const Combo& cb = combo_table[i];
        // Build combo string like "AhKs" — cards sorted by descending rank
        // to match the UI's canonical form.
        auto card_str = [](Card c) -> std::string {
            static const char ranks[] = "23456789TJQKA";
            static const char suits[] = "cdhs";
            std::string r;
            r += ranks[card_rank(c)];
            r += suits[card_suit(c)];
            return r;
        };
        Card c0 = cb.cards[0], c1 = cb.cards[1];
        if (card_rank(c1) > card_rank(c0) ||
            (card_rank(c1) == card_rank(c0) && card_suit(c1) > card_suit(c0))) {
            std::swap(c0, c1);
        }
        std::string combo_key = card_str(c0) + card_str(c1);

        std::vector<std::pair<std::string, float>> entry;
        entry.reserve(n_act);
        for (uint8_t a = 0; a < n_act; ++a) {
            size_t idx = a * iso_.num_canonical + ci;
            entry.push_back({labels[a], strat[idx]});
        }
        out.push_back({std::move(combo_key), std::move(entry)});
    }
    return out;
}

inline uint32_t Solver::navigate_to_node(const std::string& history,
                                         bool stop_at_final_chance,
                                         SuitPerm* view) const {
    if (view != nullptr) *view = {0, 1, 2, 3};
    if (history.empty()) return 0;
    std::vector<std::string> steps;
    size_t start = 0, comma;
    while ((comma = history.find(',', start)) != std::string::npos) {
        if (comma > start) steps.push_back(history.substr(start, comma - start));
        start = comma + 1;
    }
    if (start < history.length()) steps.push_back(history.substr(start));

    // --- Fuzzy step parser ---
    // The frontend may send labels in formats that don't exactly match our
    // internal action_to_label() output — e.g. "Bet 75%" vs "Bet_75" (space
    // vs underscore), or "Raise 3x" (multiplier of facing bet) when our
    // tree has "Raise_N" with N as fraction-of-pot. We parse each step into
    // (ActionType, optional target amount) and then match to the closest
    // child of the right action type. This is robust to label-format drift.
    struct ParsedStep {
        ActionType type;
        bool has_amount;
        float target_amount;  // absolute bet/raise-to amount in chips
        bool valid = true;
    };
    auto parse_step = [&](const std::string& raw, float node_pot,
                          float node_bet_into) -> ParsedStep {
        ParsedStep ps{ActionType::CHECK, false, 0.0f};
        // Normalize: trim whitespace
        std::string s = raw;
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();

        // Prefix-based action type detection (case-sensitive, matches labels
        // we generate: Check, Fold, Call, All-in, Bet, Raise).
        auto starts_with = [&](const std::string& prefix) {
            return s.size() >= prefix.size() &&
                   s.compare(0, prefix.size(), prefix) == 0;
        };
        if (starts_with("Check")) { ps.type = ActionType::CHECK; return ps; }
        if (starts_with("Fold"))  { ps.type = ActionType::FOLD;  return ps; }
        if (starts_with("Call"))  { ps.type = ActionType::CALL;  return ps; }
        if (starts_with("All-in") || starts_with("Allin")) {
            ps.type = ActionType::ALLIN;
            return ps;
        }

        bool is_bet   = starts_with("Bet");
        bool is_raise = starts_with("Raise");
        if (!is_bet && !is_raise) {
            ps.valid = false;   // unknown label: no fuzzy match
            return ps;
        }
        ps.type = is_bet ? ActionType::BET : ActionType::RAISE;

        // Extract the numeric payload (could be "33", "75%", "3x", " 33 "…)
        std::string tail = s.substr(is_bet ? 3 : 5);
        // Strip separators
        for (char& c : tail) if (c == '_' || c == ' ' || c == '\t') c = ' ';
        // Find first digit
        size_t i = 0;
        while (i < tail.size() && (tail[i] < '0' || tail[i] > '9')) ++i;
        if (i >= tail.size()) { ps.valid = false; return ps; }
        float num = 0.0f;
        bool has_dot = false;
        float frac = 0.1f;
        for (; i < tail.size(); ++i) {
            char c = tail[i];
            if (c >= '0' && c <= '9') {
                if (!has_dot) num = num * 10.0f + (c - '0');
                else          { num += (c - '0') * frac; frac *= 0.1f; }
            } else if (c == '.') {
                has_dot = true;
            } else {
                break;
            }
        }
        // Figure out the suffix ("%" / "x" / neither) to interpret the unit.
        char suffix = 0;
        while (i < tail.size() && (tail[i] == ' ' || tail[i] == '\t')) ++i;
        if (i < tail.size()) suffix = tail[i];

        if (is_bet) {
            // Bet X or Bet X% → X percent of node_pot
            ps.target_amount = node_pot * (num / 100.0f);
            ps.has_amount = true;
        } else {
            // Raise X / Raise X% → the call plus X percent of the pot after
            // calling (the label's meaning, action_size_pct).
            // Raise Xx → X multiplied by the facing bet (frontend convention)
            if (suffix == 'x' || suffix == 'X') {
                ps.target_amount = node_bet_into * num;
            } else {
                ps.target_amount = node_bet_into + (node_pot + node_bet_into) * (num / 100.0f);
            }
            ps.has_amount = true;
        }
        return ps;
    };

    // Path B: parse optional "#<card>" runout token off each step. The card
    // tells us which canonical chance child to descend into when we cross a
    // chance node. Without it, we fall back to lex-min (legacy behavior).
    auto parse_card_token = [](const std::string& tok) -> int {
        if (tok.size() < 2) return -1;
        static const char RANK_CH[] = "23456789TJQKA";
        static const char SUIT_CH[] = "cdhs";
        int r = -1, s = -1;
        for (int i = 0; i < 13; ++i) if (tok[0] == RANK_CH[i]) { r = i; break; }
        for (int i = 0; i < 4;  ++i) if (tok[1] == SUIT_CH[i]) { s = i; break; }
        if (r < 0 || s < 0) return -1;
        return r * 4 + s;
    };

    // pending_runout_card carries a runout choice from the PREVIOUS step
    // through the next chance-skip. -1 = use lex-min default.
    // Returns false when the requested runout card is not a child here — a
    // non-representative card of an iso orbit (or a card already on the
    // board) used to fall back to the lex-min runout without a word.
    auto skip_chance_with_runout = [&](uint32_t& node, int runout_card) -> bool {
        while (static_cast<NodeType>(tree_.node_types[node]) == NodeType::CHANCE) {
            uint8_t nch = tree_.num_children[node];
            if (nch == 0) break;
            uint32_t off = tree_.children_offset[node];
            uint32_t pick = tree_.children[off];  // lex-min default
            if (runout_card >= 0) {
                // The card names the dealt world; under a view permutation
                // P that is P(canonical card), so look up P^-1(card).
                Card want = static_cast<Card>(runout_card);
                if (view != nullptr) {
                    uint8_t inv[4];
                    for (uint8_t s = 0; s < 4; ++s) inv[(*view)[s]] = s;
                    want = make_card(card_rank(want),
                                     static_cast<Suit>(inv[card_suit(want)]));
                }
                bool found = false;
                for (uint8_t k = 0; k < nch; ++k) {
                    uint32_t child = tree_.children[off + k];
                    uint8_t dc = (child < tree_.dealt_card.size())
                        ? tree_.dealt_card[child] : 0xFFu;
                    if (dc == want) {
                        pick = child;
                        found = true;
                        break;
                    }
                }
                // Another member of a representative's orbit: member =
                // g(rep), so that world is the representative's seen
                // through g, and P becomes P o g.
                for (uint8_t k = 0; !found && view != nullptr && k < nch; ++k) {
                    const uint32_t child = tree_.children[off + k];
                    const uint8_t dc = tree_.dealt_card[child];
                    const uint16_t set = tree_.runout_perm_set.empty()
                        ? kNoRunoutPerms : tree_.runout_perm_set[child];
                    if (dc == 0xFFu || set == kNoRunoutPerms) continue;
                    for (const auto& g : tree_.runout_perm_sets[set]) {
                        if (permute_card(dc, g) != want) continue;
                        SuitPerm composed;
                        for (uint8_t s = 0; s < 4; ++s) composed[s] = (*view)[g[s]];
                        *view = composed;
                        pick = child;
                        found = true;
                        break;
                    }
                }
                // A collapsed chance node deals no card: any choice is moot.
                const uint8_t first_dc = tree_.dealt_card[tree_.children[off]];
                if (!found && first_dc != 0xFFu) return false;
                runout_card = -1;  // consume the choice on the first chance level only
            }
            node = pick;
        }
        return runout_card < 0;
    };

    uint32_t current_node = 0;
    int pending_runout_card = -1;
    for (const std::string& step_raw : steps) {
        // Split off "#<card>" suffix if present. The card applies to the
        // NEXT chance-skip (which happens at the top of the NEXT iteration
        // when current_node is CHANCE), so save it as `pending_runout_card`.
        std::string step = step_raw;
        int step_runout_card = -1;
        size_t hash = step_raw.find('#');
        if (hash != std::string::npos) {
            step = step_raw.substr(0, hash);
            step_runout_card = parse_card_token(step_raw.substr(hash + 1));
            if (step_runout_card < 0) return kInvalidNode;
        }

        // A step after a terminal names nothing.
        if (static_cast<NodeType>(tree_.node_types[current_node]) == NodeType::TERMINAL) {
            return kInvalidNode;
        }
        // Skip any CHANCE nodes here, applying the pending runout choice from
        // the PRIOR step (if it carried "#<card>"). On the first chance level
        // we use the choice; subsequent chance levels still go lex-min.
        if (!skip_chance_with_runout(current_node, pending_runout_card)) return kInvalidNode;
        pending_runout_card = step_runout_card;
        auto labels = get_action_labels_at(current_node);

        // Attempt 1: exact string match (preserves compat with history strings
        // we ourselves generate, e.g. from node locks).
        bool found = false;
        for (uint8_t i = 0; i < labels.size(); ++i) {
            if (labels[i] == step) {
                current_node = tree_.children[tree_.children_offset[current_node] + i];
                found = true;
                break;
            }
        }
        if (found) continue;

        // Attempt 2: fuzzy match by parsed (action_type, amount). Walk all
        // children of the current node and pick the one whose action type
        // matches and whose amount is closest to the parsed target.
        float node_pot      = tree_.pots[current_node];
        float node_bet_into = tree_.bet_into[current_node];
        ParsedStep ps = parse_step(step, node_pot, node_bet_into);
        if (!ps.valid) return kInvalidNode;

        uint8_t nc = tree_.num_children[current_node];
        uint32_t offset = tree_.children_offset[current_node];
        int best_i = -1;
        float best_diff = 0.0f;
        for (uint8_t i = 0; i < nc; ++i) {
            auto ct = static_cast<ActionType>(tree_.child_action_types[offset + i]);
            if (ct != ps.type) {
                // For non-amount actions we require the type to match exactly.
                // For Bet/Raise mismatches (e.g. "Bet 75%" sent, only Raise
                // options here because we're facing a bet), skip.
                continue;
            }
            float amt = tree_.child_action_amts[offset + i];
            float diff = std::fabs(amt - ps.target_amount);
            if (best_i < 0 || diff < best_diff) {
                best_i = i;
                best_diff = diff;
            }
        }
        // A fuzzy size must be close: within 1% of the pot ("Bet_50" used to
        // land on the 75% child when that was the nearest one).
        if (best_i >= 0 && ps.has_amount &&
            best_diff > std::max(0.01f * node_pot, 0.05f)) {
            best_i = -1;
        }
        if (best_i >= 0) {
            current_node = tree_.children[offset + best_i];
            continue;
        }

        return kInvalidNode;
    }
    // Final chance-skip — consume any trailing pending_runout_card.
    if (stop_at_final_chance && pending_runout_card < 0 &&
        static_cast<NodeType>(tree_.node_types[current_node]) == NodeType::CHANCE) {
        return current_node;
    }
    if (!skip_chance_with_runout(current_node, pending_runout_card)) return kInvalidNode;
    return current_node;
}

inline uint8_t Solver::street_aggressor_at(uint32_t node_idx) const {
    for (uint32_t cur = node_idx; cur != 0;) {
        const uint32_t parent = tree_.parent_indices[cur];
        if (static_cast<NodeType>(tree_.node_types[parent]) == NodeType::CHANCE) break;
        const uint32_t off = tree_.children_offset[parent];
        for (uint8_t k = 0; k < tree_.num_children[parent]; ++k) {
            if (tree_.children[off + k] != cur) continue;
            const auto at = static_cast<ActionType>(tree_.child_action_types[off + k]);
            if (at == ActionType::BET || at == ActionType::RAISE || at == ActionType::ALLIN) {
                return tree_.active_player[parent];
            }
            break;
        }
        cur = parent;
    }
    return 2;
}

inline Solver::NodeInfo Solver::node_info(uint32_t node_idx) const {
    if (node_idx >= tree_.total_nodes) return NodeInfo{};
    const auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    const bool player = nt == NodeType::PLAYER_OOP || nt == NodeType::PLAYER_IP;
    return node_info_of(tree_, node_idx,
                        player ? get_action_labels_at(node_idx) : std::vector<std::string>{},
                        board_mask_at(node_idx));
}

inline Solver::NodeInfo Solver::node_info_of(const FlatGameTree& t, uint32_t node_idx,
                                             const std::vector<std::string>& labels,
                                             CardMask board) {
    NodeInfo info;
    if (node_idx >= t.total_nodes) return info;
    info.type   = static_cast<NodeType>(t.node_types[node_idx]);
    info.street = t.street[node_idx];
    info.pot    = t.pots[node_idx];
    for (Card c = 0; c < NUM_CARDS; ++c) {
        if (board & card_to_mask(c)) info.board.push_back(c);
    }
    if (info.type == NodeType::TERMINAL) {
        info.terminal  = static_cast<TerminalType>(t.terminal_types[node_idx]);
        info.stack_oop = info.stack_ip = t.stacks[node_idx];
        return info;
    }
    if (info.type == NodeType::CHANCE) {
        // Both players have matched: one stack.
        info.stack_oop = info.stack_ip = t.stacks[node_idx];
        const uint32_t off = t.children_offset[node_idx];
        for (uint8_t k = 0; k < t.num_children[node_idx]; ++k) {
            const uint32_t child = t.children[off + k];
            const uint8_t dc = t.dealt_card[child];
            if (dc != 0xFFu) info.runouts.push_back({dc, t.runout_weight[child]});
        }
        return info;
    }
    const int actor = t.active_player[node_idx];
    info.to_call = t.bet_into[node_idx];
    const float mine = t.stacks[node_idx];
    const float theirs = mine - info.to_call;
    info.stack_oop = (actor == 0) ? mine : theirs;
    info.stack_ip  = (actor == 0) ? theirs : mine;
    // Chips each player has put in on this street: the path back to the
    // street's first node.
    float contrib[2] = {0.0f, 0.0f};
    for (uint32_t cur = node_idx; cur != 0;) {
        const uint32_t parent = t.parent_indices[cur];
        if (static_cast<NodeType>(t.node_types[parent]) == NodeType::CHANCE) break;
        const uint32_t off = t.children_offset[parent];
        for (uint8_t k = 0; k < t.num_children[parent]; ++k) {
            if (t.children[off + k] == cur) {
                contrib[t.active_player[parent]] += t.child_action_amts[off + k];
                break;
            }
        }
        cur = parent;
    }
    const uint32_t off = t.children_offset[node_idx];
    for (uint8_t k = 0; k < t.num_children[node_idx]; ++k) {
        NodeAction a;
        a.label  = (k < labels.size()) ? labels[k] : std::to_string(k);
        a.type   = static_cast<ActionType>(t.child_action_types[off + k]);
        a.amount = (a.type == ActionType::CHECK || a.type == ActionType::FOLD)
                       ? 0.0f : t.child_action_amts[off + k];
        a.raise_to = contrib[actor] + a.amount;
        a.next = static_cast<NodeType>(t.node_types[t.children[off + k]]);
        info.actions.push_back(std::move(a));
    }
    return info;
}

inline std::array<std::array<float, NUM_COMBOS>, 2>
Solver::combo_ranges_at(uint32_t node_idx) const {
    std::array<std::array<float, NUM_COMBOS>, 2> out{};
    const CardMask dead = board_mask_at(node_idx);
    const auto& combos = get_combo_table();
    for (int p = 0; p < 2; ++p) {
        const std::vector<float> reach = player_reach_at(node_idx, p);
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            const uint16_t c = iso_.original_to_canonical[i];
            if (c == UINT16_MAX || c >= reach.size() || combos[i].conflicts_with(dead)) continue;
            out[p][i] = reach[c];
        }
    }
    return out;
}

inline std::vector<std::pair<std::string, float>>
Solver::node_combo_evs(uint32_t node_idx) const {
    std::vector<std::pair<std::string, float>> out;
    if (!solved_ || strategy_.empty() || node_idx >= tree_.total_nodes) return out;
    const auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) return out;
    const int persp = (nt == NodeType::PLAYER_IP) ? 1 : 0;
    std::vector<float> roop = player_reach_at(node_idx, 0);
    std::vector<float> rip  = player_reach_at(node_idx, 1);
    const std::vector<float> acting_reach = (persp == 0) ? roop : rip;
    std::map<uint32_t, std::vector<float>> vals, opp;
    const std::set<uint32_t> only{node_idx};
    if (const StrategySource* s = value_source()) s->values(persp, only, vals, opp);
    else cpu_ev_traverse(node_idx, persp, roop, rip, &vals, &only, &opp);
    const auto v = vals.find(node_idx);
    const auto m = opp.find(node_idx);
    if (v == vals.end() || m == opp.end()) return out;
    const CardMask dead = board_mask_at(node_idx);
    const auto& combo_table = get_combo_table();
    std::map<std::string, double> sum_wv, sum_w;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        const uint16_t ci = iso_.original_to_canonical[i];
        if (ci == UINT16_MAX || combo_table[i].conflicts_with(dead)) continue;
        const float r = (ci < acting_reach.size()) ? acting_reach[ci] : 0.0f;
        const float mass = (ci < m->second.size()) ? m->second[ci] : 0.0f;
        if (r <= 0.0f || mass <= 0.0f) continue;
        const std::string label = combo_to_grid_label(combo_table[i]);
        sum_wv[label] += static_cast<double>(r) * (v->second[ci] / mass);
        sum_w[label]  += r;
    }
    for (const auto& [label, w] : sum_w) {
        if (w <= 0.0) continue;
        const double ev = sum_wv[label] / w;
        if (std::isfinite(ev)) out.push_back({label, static_cast<float>(ev)});
    }
    return out;
}

inline std::string Solver::acting_player_at(uint32_t node_idx) const {
    if (node_idx >= tree_.total_nodes) return "";
    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    if (nt == NodeType::PLAYER_OOP) return "OOP";
    if (nt == NodeType::PLAYER_IP)  return "IP";
    return "";
}

inline Solver::OpponentRangeResult
Solver::extract_opponent_range_at(uint32_t node_idx) const
{
    OpponentRangeResult out{};
    if (!solved_ || node_idx >= tree_.total_nodes) return out;
    auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) return out;

    // Opponent = the non-acting player
    bool acting_is_ip = (nt == NodeType::PLAYER_IP);
    int opponent = acting_is_ip ? 0 : 1;  // 0=OOP, 1=IP
    out.opponent = acting_is_ip ? "OOP" : "IP";

    // Reconstruct path from root to node_idx via parent_indices.
    // Each entry = (parent_node, child_index_at_parent).
    std::vector<std::pair<uint32_t, uint8_t>> path;
    uint32_t cur = node_idx;
    while (cur != 0) {
        uint32_t parent = tree_.parent_indices[cur];
        if (parent >= tree_.total_nodes) break;
        uint8_t nchild = tree_.num_children[parent];
        uint32_t off   = tree_.children_offset[parent];
        uint8_t found_i = 0xFF;
        for (uint8_t i = 0; i < nchild; ++i) {
            if (tree_.children[off + i] == cur) { found_i = i; break; }
        }
        if (found_i == 0xFF) break;  // tree inconsistency — bail
        path.push_back({parent, found_i});
        cur = parent;
    }
    std::reverse(path.begin(), path.end());

    // Walk forward from root, compounding each player's reach according to
    // their strategy at their own nodes (opponent's strategy shapes opponent's
    // reach; traverser's strategy shapes traverser's reach — see CFR convention).
    uint16_t nc = iso_.num_canonical;
    std::vector<float> roop = oop_reach_;  // prior
    std::vector<float> rip  = ip_reach_;
    std::vector<float> strat_scratch;
    for (auto& [n, a] : path) {
        auto ntn = static_cast<NodeType>(tree_.node_types[n]);
        if (ntn == NodeType::CHANCE) continue;
        if (ntn != NodeType::PLAYER_OOP && ntn != NodeType::PLAYER_IP) continue;
        bool is_ip_node = (ntn == NodeType::PLAYER_IP);
        auto& reach = is_ip_node ? rip : roop;
        const float* strat = strategy_.row(n, strat_scratch);
        if (strat == nullptr) continue;
        for (uint16_t c = 0; c < nc; ++c) {
            size_t idx = static_cast<size_t>(a) * nc + c;
            reach[c] *= strat[idx];
        }
    }

    const auto& reach = (opponent == 0) ? roop : rip;

    // Aggregate per grid-label: max reach across that label's canonical slots.
    // Using max (not mean) keeps the display intuitive — a label shows full
    // color if ANY of its suited/offsuit variants still reaches.
    const auto& combo_table = get_combo_table();
    const CardMask dead = board_mask_at(node_idx);
    std::map<std::string, float> label_w;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        uint16_t ci = iso_.original_to_canonical[i];
        if (ci == UINT16_MAX) continue;
        if (combo_table[i].conflicts_with(dead)) continue;
        float w = (ci < reach.size()) ? reach[ci] : 0.0f;
        if (w <= 0.0f) continue;
        std::string label = combo_to_grid_label(combo_table[i]);
        auto it = label_w.find(label);
        if (it == label_w.end() || w > it->second) label_w[label] = w;
    }

    // Normalize to the heaviest label at this node so the UI always has a
    // clear strongest color = 1.0.
    float max_w = 0.0f;
    for (auto& [l, w] : label_w) if (w > max_w) max_w = w;
    if (max_w <= 0.0f) return out;

    out.labels.reserve(label_w.size());
    for (auto& [l, w] : label_w) {
        out.labels.push_back({l, w / max_w});
    }
    std::sort(out.labels.begin(), out.labels.end(),
              [](const auto& a, const auto& b){ return a.second > b.second; });
    return out;
}

inline ComboAnalysis Solver::analyze_combo(const std::string& combo_str,
                                           uint32_t node_idx) const {
    ComboAnalysis analysis;
    analysis.combo_str = combo_str;
    if (!solved_ || node_idx >= tree_.total_nodes) return analysis;
    const auto nt = static_cast<NodeType>(tree_.node_types[node_idx]);
    if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) return analysis;

    // 2026-10-07: a grid label ("AKs") as well as a specific combo - the UI
    // sends labels, which used to return an empty analysis. The members are
    // averaged by the acting player's reach at the node; a hand that never
    // reaches it (reach 0 on every member) gets no strategy rather than the
    // meaningless average of a zero-reach lane.
    const auto& combo_table = get_combo_table();
    std::vector<uint16_t> members;
    if (combo_str.size() == 4) {
        try {
            const Card c0 = parse_card(combo_str.substr(0, 2));
            const Card c1 = parse_card(combo_str.substr(2, 2));
            if (c0 == c1) return analysis;
            members.push_back(Combo(c0, c1).index());
            analysis.combo = {c0, c1};
        } catch (const std::invalid_argument&) {
            return analysis;
        }
    } else {
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            if (combo_to_grid_label(combo_table[i]) == combo_str) members.push_back(i);
        }
    }
    if (members.empty()) return analysis;

    const int persp = (nt == NodeType::PLAYER_IP) ? 1 : 0;
    const std::vector<float> reach = player_reach_at(node_idx, persp);
    const CardMask dead = board_mask_at(node_idx);
    // Conditional EVs: at the root the postsolve's (OOP, the root's actor);
    // elsewhere the acting player's counterfactual value at this node divided
    // by the opponent mass dealt alongside the hand - as in the strategy tree.
    std::map<uint32_t, std::vector<float>> vals, opp;
    if (node_idx != 0) {
        const std::set<uint32_t> only{node_idx};
        auto r_oop = oop_reach_;
        auto r_ip  = ip_reach_;
        if (const StrategySource* s = value_source()) s->values(persp, only, vals, opp);
        else cpu_ev_traverse(0, persp, r_oop, r_ip, &vals, &only, &opp);
    }
    const auto v = vals.find(node_idx);
    const auto m = opp.find(node_idx);

    const uint8_t n_act = tree_.num_children[node_idx];
    std::vector<double> mix(n_act, 0.0);
    double w_sum = 0.0, ev_sum = 0.0, ev_w = 0.0;
    std::vector<float> strat_scratch;
    const float* strat = strategy_.row(node_idx, strat_scratch);
    for (uint16_t idx : members) {
        if (combo_table[idx].conflicts_with(dead)) continue;
        const uint16_t ci = iso_.original_to_canonical[idx];
        if (ci == UINT16_MAX || ci >= reach.size() || !(reach[ci] > 0.0f)) continue;
        const double w = reach[ci];
        for (uint8_t a = 0; a < n_act; ++a) {
            const size_t k = static_cast<size_t>(a) * iso_.num_canonical + ci;
            if (strat != nullptr) mix[a] += w * strat[k];
        }
        w_sum += w;
        if (node_idx == 0) {
            if (ci < ev_.size()) { ev_sum += w * ev_[ci]; ev_w += w; }
        } else if (v != vals.end() && m != opp.end() && ci < v->second.size() &&
                   ci < m->second.size() && m->second[ci] > 0.0f) {
            ev_sum += w * (v->second[ci] / m->second[ci]);
            ev_w += w;
        }
    }
    if (!(w_sum > 0.0)) return analysis;

    const auto labels = get_action_labels_at(node_idx);
    double best = -1.0;
    for (uint8_t a = 0; a < n_act; ++a) {
        const double freq = mix[a] / w_sum;
        analysis.strategy_mix.push_back({labels[a], static_cast<float>(freq * 100.0)});
        if (freq > best) {
            best = freq;
            analysis.best_action = labels[a];
        }
    }
    if (ev_w > 0.0) analysis.ev = static_cast<float>(ev_sum / ev_w);
    return analysis;
}

// ============================================================================
// build_strategy_tree: cache full per-node strategies for client-side nav
// ============================================================================

inline std::map<std::string, Solver::StrategyTreeEntry>
Solver::build_strategy_tree(int max_player_depth, StrategyTreeEvMode ev_mode,
                             uint32_t max_nodes, bool* out_truncated,
                             int initial_chance_levels_seen,
                             std::vector<std::pair<std::string, uint32_t>>*
                                 first_street_chances) const {
    std::map<std::string, StrategyTreeEntry> out;
    if (out_truncated) *out_truncated = false;
    if (!solved_) return out;

    const bool need_evs = (ev_mode != StrategyTreeEvMode::NONE);

    // Sprint 1: resolve the emitted-node cap. 0 = inherit from config.
    // Final 0 = unlimited (legacy behavior). We compare against `out.size()`
    // inside the walk lambda below.
    uint32_t effective_max_nodes = max_nodes;
    if (effective_max_nodes == 0) {
        effective_max_nodes = config_.memory_budget.strategy_tree_max_nodes;
    }
    bool truncated = false;

    // Path token formatter: cards encode as "<rank><suit>" lowercase
    // (e.g. card 0 = "2c"). Used in the cache key for runout selection.
    static const char RANK_CH[] = "23456789TJQKA";
    static const char SUIT_CH[] = "cdhs";
    auto card_token = [](uint8_t c) -> std::string {
        std::string s; s += RANK_CH[c / 4]; s += SUIT_CH[c % 4]; return s;
    };

    // For a CHANCE node, the canonical runout options the UI can present
    // (dealt_card + runout_weight from the builder's iso enumeration). The
    // legacy single-child fallback (dealt_card == 0xFF) offers none.
    auto chance_options = [&](uint32_t chance_node) -> std::vector<RunoutOption> {
        std::vector<RunoutOption> opts;
        uint8_t nch = tree_.num_children[chance_node];
        uint32_t off = tree_.children_offset[chance_node];
        for (uint8_t k = 0; k < nch; ++k) {
            uint32_t child = tree_.children[off + k];
            uint8_t dc = (child < tree_.dealt_card.size()) ? tree_.dealt_card[child] : 0xFFu;
            if (dc == 0xFFu) continue;
            uint8_t w  = (child < tree_.runout_weight.size()) ? tree_.runout_weight[child] : 1;
            opts.push_back({dc, w});
        }
        return opts;
    };

    // 2026-10-06 audit: BREADTH-first, so the emitted-node cap covers every
    // early branch. The depth-first walk spent the whole cap on the first
    // action's subtree (1999 of 2000 entries under "Check" on a turn spot;
    // the root's bets and "Check,Bet_33" were never cached).
    //
    // Keys: comma-separated player-action labels; at the FIRST chance level
    // every canonical runout is enumerated (the lex-min one at the
    // no-suffix key, the others with "#<card>" on the action that ended the
    // street); later chance levels auto-skip to the lex-min runout.
    struct Pending {
        uint32_t node;
        std::string path;
        std::vector<uint8_t> dealt;
        std::vector<RunoutOption> runouts;
        int depth;
        int chance_seen;
    };
    struct Emitted {
        uint32_t node;
        std::string path;
        std::vector<uint8_t> dealt;
        std::vector<RunoutOption> runouts;
    };
    std::deque<Pending> queue;
    std::vector<Emitted> emitted;
    std::set<std::string> emitted_paths;
    queue.push_back({0u, std::string(), {}, {}, 0, initial_chance_levels_seen});
    while (!queue.empty()) {
        Pending it = std::move(queue.front());
        queue.pop_front();
        uint32_t node = it.node;
        if (first_street_chances != nullptr && node < tree_.total_nodes &&
            static_cast<NodeType>(tree_.node_types[node]) == NodeType::CHANCE) {
            first_street_chances->push_back({it.path, node});
            continue;
        }
        bool fanned_out = false;
        while (node < tree_.total_nodes &&
               static_cast<NodeType>(tree_.node_types[node]) == NodeType::CHANCE) {
            const uint8_t nch = tree_.num_children[node];
            if (nch == 0) { node = tree_.total_nodes; break; }
            const uint32_t off = tree_.children_offset[node];
            if (it.chance_seen == 0) {
                auto opts = chance_options(node);
                if (opts.size() > 1) {
                    bool lex_min = true;   // first child in tree order
                    for (uint8_t k = 0; k < nch; ++k) {
                        const uint32_t child = tree_.children[off + k];
                        const uint8_t dc = tree_.dealt_card[child];
                        if (dc == 0xFFu) continue;
                        Pending next{child,
                                     lex_min ? it.path : (it.path + "#" + card_token(dc)),
                                     it.dealt, opts, it.depth, it.chance_seen + 1};
                        next.dealt.push_back(dc);
                        queue.push_back(std::move(next));
                        lex_min = false;
                    }
                    fanned_out = true;
                    break;
                }
            }
            // Single option, or a later chance level: the first child.
            const uint32_t child = tree_.children[off];
            const uint8_t dc = tree_.dealt_card[child];
            if (dc != 0xFFu) it.dealt.push_back(dc);
            node = child;
            ++it.chance_seen;
        }
        if (fanned_out || node >= tree_.total_nodes) continue;
        const auto nt = static_cast<NodeType>(tree_.node_types[node]);
        if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) continue;
        if (emitted_paths.count(it.path)) continue;
        if (effective_max_nodes > 0 && emitted.size() >= effective_max_nodes) {
            truncated = true;
            break;
        }
        emitted_paths.insert(it.path);
        emitted.push_back({node, it.path, it.dealt, it.runouts});
        if (it.depth >= max_player_depth) continue;
        const auto labels = get_action_labels_at(node);
        const uint32_t off = tree_.children_offset[node];
        for (uint8_t a = 0; a < tree_.num_children[node] && a < labels.size(); ++a) {
            queue.push_back({tree_.children[off + a],
                             it.path.empty() ? labels[a] : (it.path + "," + labels[a]),
                             it.dealt, it.runouts, it.depth + 1, it.chance_seen});
        }
    }

    // Per-node EVs from each player's perspective: one cpu_ev_traverse from
    // the root per perspective, recording exactly the emitted nodes
    // (VISIBLE) or every visited node (FULL, the legacy escape hatch).
    std::set<uint32_t> visible_nodes;
    for (const auto& e : emitted) visible_nodes.insert(e.node);
    std::map<uint32_t, std::vector<float>> node_vals_oop;
    std::map<uint32_t, std::vector<float>> node_vals_ip;
    // Per-hand card-compatible opponent reach mass at each recorded node, per
    // perspective. Used to normalize EVs into conditional "chips per hand"
    // (PIO convention) rather than counterfactual values that shrink with
    // depth and with the hand's blocker share.
    std::map<uint32_t, std::vector<float>> node_opp_oop;  // OOP-acting nodes → IP compat mass there
    std::map<uint32_t, std::vector<float>> node_opp_ip;   // IP-acting nodes  → OOP compat mass there
    if (const StrategySource* s = need_evs ? value_source() : nullptr) {
        s->values(0, visible_nodes, node_vals_oop, node_opp_oop);
        s->values(1, visible_nodes, node_vals_ip, node_opp_ip);
    } else if (need_evs) {
        const std::set<uint32_t>* filter =
            (ev_mode == StrategyTreeEvMode::VISIBLE) ? &visible_nodes : nullptr;
        auto roop = oop_reach_, rip = ip_reach_;
        cpu_ev_traverse(0, 0, roop, rip, &node_vals_oop, filter, &node_opp_oop);
        roop = oop_reach_; rip = ip_reach_;
        cpu_ev_traverse(0, 1, roop, rip, &node_vals_ip, filter, &node_opp_ip);
    }

    // Aggregate per-canonical-combo values into per-grid-label EVs at one
    // node. Uses the acting player's reach as weights so labels with no
    // reach at this node contribute zero (rather than skewing the mean).
    // cpu_ev_traverse values are counterfactual: scaled by the OPPONENT's reach
    // mass AT THIS NODE. Divide by that per-node mass to get conditional "chips
    // per hand" (EV given the node is reached — the PIO convention). The old
    // code divided by the ROOT opponent reach, which made EVs at deep nodes
    // shrink by P(opponent reaches node) — e.g. a set facing an all-in showed
    // ~+41 instead of the true +112 because IP only jams ~1/3 of its range.
    auto evs_at = [&](uint32_t node) -> std::vector<std::pair<std::string, float>> {
        if (!need_evs) return {};
        auto nt = static_cast<NodeType>(tree_.node_types[node]);
        if (nt != NodeType::PLAYER_OOP && nt != NodeType::PLAYER_IP) return {};
        bool acting_is_ip = (nt == NodeType::PLAYER_IP);
        const auto& vals_map = acting_is_ip ? node_vals_ip : node_vals_oop;
        auto it = vals_map.find(node);
        if (it == vals_map.end()) return {};
        const std::vector<float>& vals = it->second;
        const auto& opp_map = acting_is_ip ? node_opp_ip : node_opp_oop;
        auto oit = opp_map.find(node);
        const std::vector<float>* compat =
            (oit != opp_map.end()) ? &oit->second : nullptr;

        const std::vector<float> reach = player_reach_at(node, acting_is_ip ? 1 : 0);
        const CardMask dead = board_mask_at(node);
        const auto& combo_table = get_combo_table();
        std::map<std::string, float> sum_w_val;
        std::map<std::string, float> sum_w;
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            uint16_t ci = iso_.original_to_canonical[i];
            if (ci == UINT16_MAX) continue;
            if (combo_table[i].conflicts_with(dead)) continue;
            float r = (ci < reach.size()) ? reach[ci] : 0.0f;
            if (r <= 0.0f) continue;
            // Per-hand conditional normalizer: the opponent mass that can be
            // dealt alongside THIS hand at this node. A hand no opponent hand
            // is compatible with has no conditional EV — skip it.
            const float mass = (compat && ci < compat->size()) ? (*compat)[ci] : 0.0f;
            if (mass <= 0.0f) continue;
            std::string label = combo_to_grid_label(combo_table[i]);
            float v = (ci < vals.size()) ? vals[ci] : 0.0f;
            sum_w_val[label] += r * (v / mass);
            sum_w[label]     += r;
        }
        std::vector<std::pair<std::string, float>> out_pairs;
        for (auto& [label, sw] : sum_w) {
            if (sw <= 0.0f) continue;
            const float v = sum_w_val[label] / sw;
            // GPU run-to-run noise can land a non-finite value here (seen
            // once in a bulk run: "98s":inf). Skip the label — "no data" is
            // honest where a fabricated 0.0 EV would not be.
            if (!std::isfinite(v)) continue;
            out_pairs.push_back({label, v});
        }
        return out_pairs;
    };

    for (const auto& e : emitted) {
        StrategyTreeEntry entry;
        entry.acting          = acting_player_at(e.node);
        entry.action_labels   = get_action_labels_at(e.node);
        entry.global_strategy = extract_global_strategy_at(e.node);
        auto all_combo = extract_combo_strategies_at(e.node);
        for (auto& [label, mix] : all_combo) {
            if (label.size() <= 3) {
                entry.combo_strategies.push_back({label, mix});
            }
        }
        auto opp = extract_opponent_range_at(e.node);
        entry.opponent_side  = opp.opponent;
        entry.opponent_range = std::move(opp.labels);
        entry.combo_evs      = evs_at(e.node);
        entry.dealt_cards    = e.dealt;
        entry.runout_options = e.runouts;
        entry.info           = node_info(e.node);
        out[e.path] = std::move(entry);
    }

    if (out_truncated) *out_truncated = truncated;
    return out;
}

} // namespace deepsolver
