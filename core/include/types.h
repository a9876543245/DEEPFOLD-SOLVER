/**
 * @file types.h
 * @brief Core type definitions and SoA data structures for DeepSolver.
 *
 * Clean-room design. All types used across the engine are defined here
 * to ensure consistency between CPU and GPU code paths.
 */

#pragma once

#include "memory_budget.h"

#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>
#include <string>

namespace deepsolver {

// ============================================================================
// Card Representation
// ============================================================================

/// Card is a uint8_t in [0, 51]. rank = card / 4, suit = card % 4.
using Card = uint8_t;

/// Rank constants (0-based: 2=0, 3=1, ..., A=12)
enum Rank : uint8_t {
    RANK_2 = 0, RANK_3, RANK_4, RANK_5, RANK_6,
    RANK_7, RANK_8, RANK_9, RANK_T, RANK_J,
    RANK_Q, RANK_K, RANK_A,
    NUM_RANKS = 13
};

/// Suit constants
enum Suit : uint8_t {
    CLUBS = 0, DIAMONDS = 1, HEARTS = 2, SPADES = 3,
    NUM_SUITS = 4
};

/// Total cards in a standard deck
constexpr uint8_t NUM_CARDS = 52;

/// Total starting hand combinations for Hold'em (52 choose 2)
constexpr uint16_t NUM_COMBOS = 1326;

/// Maximum board cards (flop=3, turn=4, river=5)
constexpr uint8_t MAX_BOARD_CARDS = 5;

/// 2026-10-06: how hands and runouts are merged.
///   Exact (the solver's default) — Pio-style. Hands are never merged while
///     cards are still to come; runouts that are images of each other under a
///     symmetry of the WHOLE game (board, ranges, locks) share one solved
///     child, and the chance node maps that child's per-hand values to the
///     other members through the suit permutation. Exact on every board.
///   Fast — hands that differ only in suits which can never flush share one
///     strategy row too (hand_class_suit_group). Exact with suit-uniform
///     ranges; with realistic ranges (suited ≠ offsuit weights) hands that
///     block different cards are forced onto one strategy below the chance
///     card (measured up to ~0.1% of pot per hand, aggregate ~0).
enum class IsoMode : uint8_t { Exact = 0, Fast = 1 };

/// FlatGameTree::runout_perm_set value of a node that is not a merged
/// runout child (or whose members need no remapping).
constexpr uint16_t kNoRunoutPerms = 0xFFFF;

/// Maximum actions per node. 2026-10-06: 6 → 9 so a custom menu of up to
/// kMaxSizesPerMenu sizes plus fold/call/all-in always fits (the old cap
/// silently cut the trailing all-in off a 5-size menu). The CPU and CUDA
/// kernels size everything from the tree's real child counts.
constexpr uint8_t MAX_ACTIONS = 9;

/// Most sizes one bet / raise / donk menu may hold (validated at parse).
constexpr uint8_t kMaxSizesPerMenu = 6;

/// The action count the v1.7.1 ops model (ops_per_solve_iteration) and the
/// Exact estimator were calibrated with. A calibration constant, not a tree
/// limit — kept at 6 when MAX_ACTIONS grew.
constexpr uint8_t kOpsModelActions = 6;

/// Inline card construction
constexpr Card make_card(Rank r, Suit s) { return static_cast<Card>(r * 4 + s); }

/// Extract rank from card
constexpr Rank card_rank(Card c) { return static_cast<Rank>(c / 4); }

/// Extract suit from card
constexpr Suit card_suit(Card c) { return static_cast<Suit>(c % 4); }

/// 64-bit bitmask for card sets (bits 0-51 used)
using CardMask = uint64_t;

/// Set a card in a bitmask
constexpr CardMask card_to_mask(Card c) { return 1ULL << c; }

// ============================================================================
// Game-model conventions shared by EVERY backend and EVERY postsolve sweep
// (CPU reference, CPU levelized, CUDA, Solver postsolve, decomposition trunk).
// One definition each, so the CFR kernels and the exploitability / EV sweeps
// can never disagree about the game they are playing.
// ============================================================================

/// Chance nodes: the children's runout weights sum to the number of cards
/// still in the deck GIVEN THE BOARD (49 at flop→turn, 48 at turn→river).
/// But every legal matchup also removes both players' hole cards, so for any
/// pair of hands only (total − 4) of those cards can actually be dealt. The
/// terminals already zero the pairs a runout conflicts with (valid = 0 when
/// either hand shares a card with the runout), so dividing the weighted sum
/// by (total − 4) instead of by total is exactly the conditional expectation
/// over the runouts that can happen — for every pair at once, because every
/// pair removes the same four cards. Dividing by the full total (pre-2026-09)
/// multiplied every continuation value by 45/49 (flop→turn) and 44/48
/// (turn→river) relative to the fold value it competes with: a systematic
/// bias toward whichever action has the smaller |EV|.
///
/// The collapsed single-child fallback deals nothing (one child, weight 1)
/// and keeps 1/1. A real deal always totals ≥ 44, so the threshold cannot
/// confuse the two cases. cfr_kernel.cu mirrors this rule on the device.
constexpr uint32_t kChanceHoleCardsExcluded = 4;
inline uint32_t chance_runout_denominator(uint32_t total_weight) {
    if (total_weight > kChanceHoleCardsExcluded) {
        return total_weight - kChanceHoleCardsExcluded;
    }
    return total_weight == 0 ? 1u : total_weight;
}

/// Rake taken out of `raked_pot`: min(raked_pot × rate, cap), never negative.
/// The BASE differs by terminal type — see SolverConfig::rake_rate: the full
/// pot at a showdown, the MATCHED pot at a fold (the uncalled bet is returned
/// before the rake is taken, exactly as a live room does it).
inline float terminal_rake(float raked_pot, float rake_rate, float rake_cap) {
    const float rake = std::min(raked_pot * rake_rate, rake_cap);
    return rake < 0.0f ? 0.0f : rake;
}

// ============================================================================
// Game Tree Node Types
// ============================================================================

/// Node type enumeration for game tree
enum class NodeType : uint8_t {
    PLAYER_OOP = 0,   ///< Out-of-position player decision
    PLAYER_IP  = 1,   ///< In-position player decision
    CHANCE     = 2,   ///< Deal card (turn/river)
    TERMINAL   = 3,   ///< Showdown or fold
};

/// Action type enumeration
enum class ActionType : uint8_t {
    FOLD    = 0,
    CHECK   = 1,
    CALL    = 2,
    BET     = 3,   ///< Opening bet (no prior bet in this round)
    RAISE   = 4,   ///< Raise over existing bet
    ALLIN   = 5,
};

/// Represents a single action edge in the game tree
struct Action {
    ActionType type;
    float amount;       ///< Bet/raise amount (0 for fold/check/call)

    bool operator==(const Action& o) const {
        return type == o.type && amount == o.amount;
    }
};

// ============================================================================
// Terminal node types
// ============================================================================

enum class TerminalType : uint8_t {
    FOLD_OOP = 0,     ///< OOP player folded → IP wins
    FOLD_IP  = 1,     ///< IP player folded → OOP wins
    SHOWDOWN = 2,     ///< Both players go to showdown
};

// ============================================================================
// Flattened Game Tree (SoA layout for GPU)
// ============================================================================

/**
 * @brief BFS-flattened game tree in Structure-of-Arrays format.
 *
 * Absolutely NO pointers inside. All node relationships are expressed
 * via integer indices. This is the format uploaded to GPU global memory.
 */
struct FlatGameTree {
    // Per-node arrays (indexed by node_id)
    std::vector<uint8_t>   node_types;        ///< NodeType enum value
    std::vector<float>     pots;              ///< Pot size at this node
    std::vector<float>     stacks;            ///< At decisions: remaining stack of active_player
    std::vector<uint32_t>  parent_indices;    ///< Index of parent node (0 = root)
    std::vector<uint32_t>  children_offset;   ///< Start index in children[] array
    std::vector<uint8_t>   num_children;      ///< Number of child actions
    std::vector<uint8_t>   street;            ///< 0=flop, 1=turn, 2=river
    std::vector<uint8_t>   terminal_types;    ///< TerminalType for TERMINAL nodes
    std::vector<uint8_t>   active_player;     ///< 0=OOP, 1=IP for player nodes
    std::vector<float>     bet_into;          ///< Outstanding amount to call, not the last total investment

    // ---- Runout enumeration (Phase 1: chance-node enumeration) ----
    /// Card dealt by the chance node that produced THIS node (only meaningful
    /// for nodes whose parent is CHANCE; UINT8_MAX = "no card / not a runout
    /// child"). Used to reconstruct the full board at terminal evaluation.
    std::vector<uint8_t>   dealt_card;
    /// How many physical cards this iso-runout child represents (default 1).
    /// Allows the chance handler to weight children correctly when later we
    /// add suit isomorphism that collapses equivalent runouts.
    std::vector<uint8_t>   runout_weight;
    /// Index into matchup_ev_per_runout for terminal evaluation. -1 / 0 means
    /// "use the root matchup" (legacy behavior). Populated during precompute.
    std::vector<int32_t>   matchup_idx;
    /// 2026-10-06 (exact isomorphism): for a chance child whose runout orbit
    /// has more than one card, the index into runout_perm_sets of the suit
    /// permutations mapping its card onto the OTHER orbit members;
    /// kNoRunoutPerms on every other node.
    std::vector<uint16_t>  runout_perm_set;
    std::vector<std::vector<std::array<uint8_t, 4>>> runout_perm_sets;

    // Flattened child indices (indexed by children_offset + child_idx)
    std::vector<uint32_t>  children;          ///< Child node indices
    std::vector<uint8_t>   child_action_types;///< ActionType for each child edge
    std::vector<float>     child_action_amts; ///< Bet amounts for each child edge

    uint32_t total_nodes = 0;
    uint32_t total_edges = 0;

    /// True when a flop chance node hit the single-child runout fallback
    /// (memory gate): turn/river were solved on the stale flop matchup, so
    /// per-runout equity is approximated. Surfaced to the result/UI as a
    /// warning instead of degrading silently.
    bool runout_approximated = false;

    void reserve(uint32_t est_nodes, uint32_t est_edges) {
        node_types.reserve(est_nodes);
        pots.reserve(est_nodes);
        stacks.reserve(est_nodes);
        parent_indices.reserve(est_nodes);
        children_offset.reserve(est_nodes);
        num_children.reserve(est_nodes);
        street.reserve(est_nodes);
        terminal_types.reserve(est_nodes);
        active_player.reserve(est_nodes);
        bet_into.reserve(est_nodes);
        dealt_card.reserve(est_nodes);
        runout_weight.reserve(est_nodes);
        matchup_idx.reserve(est_nodes);
        runout_perm_set.reserve(est_nodes);
        children.reserve(est_edges);
        child_action_types.reserve(est_edges);
        child_action_amts.reserve(est_edges);
    }
};

// ============================================================================
// Solver Configuration
// ============================================================================

/// One bet / raise size option (2026-10-06, custom bet sizing).
struct BetSize {
    enum class Kind : uint8_t {
        PotFraction = 0,   ///< bet: fraction of the pot; raise: the raise on top of the call
                           ///< as a fraction of the pot after calling (Pio's "% pot raise")
        Multiplier  = 1,   ///< raise only: raise TO `value` times the opponent's street wager
    };
    Kind  kind  = Kind::PotFraction;
    float value = 0.0f;
};

/// One player's menu on one street (Pio-style).
struct StreetSizing {
    std::vector<BetSize> bet;    ///< the first bet of the street
    std::vector<BetSize> raise;  ///< facing a bet or raise
    /// OOP only: leading into the player who was the last aggressor of the
    /// previous street (on the root street: OOP without initiative). An
    /// empty menu means OOP can only check there.
    std::vector<BetSize> donk;
    bool allin = true;           ///< all-in is offered on this street
};

/// Bet sizing preset
struct BetSizingConfig {
    std::vector<float> flop_sizes  = {0.33f, 0.75f};    ///< Fraction of pot
    std::vector<float> turn_sizes  = {0.75f};
    std::vector<float> river_sizes = {0.75f};
    bool flop_allin  = true;
    bool turn_allin  = true;
    bool river_allin = true;

    /// 2026-10-06: per-player, per-street menus (--bet-sizing). When `custom`
    /// is false the tree builder derives them from the legacy lists above
    /// (one list per street for bets AND raises of both players), which
    /// reproduces the legacy trees.
    bool custom = false;
    StreetSizing player[2][3];   ///< [0 = OOP, 1 = IP][0 = flop, 1 = turn, 2 = river]
};

/// Node lock entry: force strategy at a specific node for a specific combo
struct NodeLockEntry {
    std::string history;               ///< Action path to the target node, e.g. "Check,Bet_33"
    uint16_t combo_idx = UINT16_MAX;   ///< Index into 1326 combos (populated after parsing)
    std::string combo_str;             ///< Original combo string, e.g. "Ad4s"
    std::vector<float> strategy;       ///< Forced action frequencies, size = num_actions at node
};

/// Full solver configuration
struct SolverConfig {
    float pot = 0.0f;
    float effective_stack = 0.0f;

    std::array<Card, MAX_BOARD_CARDS> board = {};
    uint8_t board_size = 0;    ///< 3=flop, 4=turn, 5=river

    BetSizingConfig bet_sizing;

    /// 2026-10-06: suit isomorphism mode (isomorphism.h IsoMode). Exact by
    /// default; Fast keeps the older merged hand classes (--iso fast).
    IsoMode iso_mode = IsoMode::Exact;

    int max_iterations = 500;
    float target_exploitability = 0.005f;   ///< 0.5%
    int exploitability_check_interval = 50;
    /// Benchmark knob (T0/0b): pin the probe cadence to exactly
    /// `exploitability_check_interval` instead of letting it self-calibrate.
    /// The adaptive cadence is the right PRODUCT behavior (a probe costs a
    /// full best-response pass), but it overshoots the target by an unbounded
    /// margin, which makes "time to reach X%" unreproducible. Default false
    /// keeps the shipped behavior.
    bool exploitability_fixed_cadence = false;
    /// Benchmark knob (T0/0b): keep every probe's (iteration, exploitability,
    /// elapsed) sample instead of discarding all but the crossing one. One
    /// solve to the TIGHTEST target then yields time-to-accuracy for every
    /// looser threshold, which is the currency a PioSOLVER comparison is
    /// quoted in. Default false = nothing recorded, output unchanged.
    bool record_convergence = false;

    /// Output plan (review round 2): whether the caller will emit the
    /// navigation strategy tree. The memory gates price the strategy-tree
    /// EV cache + JSON response only when this is true — pricing them on a
    /// --no-strategy-tree solve made small-solve peak estimates ~2.6×
    /// measured. The CLI sets this from its output flags.
    bool emit_strategy_tree = true;
    /// v1.3.0: hard wall-clock cap on the iteration phase. The loop stops
    /// at min(time_budget, max_iter, exploit_target). Default 0 = no time
    /// cap (legacy behavior). UI presets:
    ///   Quick = 60, Standard = 300, Deep = 900.
    /// Goal: keep "estimated 5 hours on CPU" from being the ACTUAL wait —
    /// stop at the budget, surface what we got. CFR is anytime: any
    /// strategy at iter N is the running average and is usable.
    int time_budget_seconds = 0;

    // Tree pruning
    int raise_cap = 3;                      ///< Max raises per street
    float allin_threshold = 0.12f;          ///< SPR below this → force all-in
    bool allow_donk_bet = false;            ///< Allow OOP donk bets
    float donk_bet_size = 0.20f;            ///< If donk allowed, this size
    /// Whether OOP is assumed to have initiative at the root (flop).
    /// True  → OOP can bet/donk at root (e.g. 3-bet pot, OOP was preflop aggressor).
    /// False → OOP can only check at root (e.g. SRP, IP was preflop raiser).
    /// The engine defaults to true so the root offers meaningful action to the UI.
    bool oop_has_initiative = true;

    // DCFR hyperparameters (used when dcfr_schedule == STANDARD)
    float dcfr_alpha = 1.5f;
    float dcfr_beta  = 0.5f;
    float dcfr_gamma = 2.0f;

    // DCFR discount schedule selector. STANDARD uses (t/(t+1))^alpha-style
    // exponent decay + accumulative reach-weighted strategy_sum (textbook
    // DCFR). POSTFLOP_STYLE matches wasm-postflop / postflop-solver:
    //   alpha_t = t^1.5 / (t^1.5 + 1), beta_t = 0.5 (constant), gamma_t
    //   resets every power-of-4 iteration. strategy_sum is decay-and-add
    //   (no reach weighting), giving an "average over recent iterations of
    //   the current epoch" instead of "average over all iterations". This
    //   converges to less-mixed equilibria on deep trees, which appears to
    //   match published Pio outputs better than our STANDARD schedule on
    //   over-checking-prone spots.
    enum class DcfrSchedule : uint8_t {
        STANDARD = 0,
        POSTFLOP_STYLE = 1,
        // 2026-09-12 schedule sweep (ROADMAP Next work 1). Every value below
        // takes POSTFLOP_STYLE's structural path (derived strategy, dense
        // derivation); they differ only in compute_dcfr_factors() and in the
        // strategy_sum update mode (dcfr_strategy_sum_mode()).
        DCFR = 2,              // Brown & Sandholm DCFR(1.5, 0, 2): reach-weighted decayed average
        POSTFLOP_NORESET = 3,  // POSTFLOP_STYLE without the pow-4 average resets
        POSTFLOP_REACH = 4,    // POSTFLOP_STYLE with reach weighting in the decay-and-add
        DCFR_NOREACH = 5,      // DCFR discounts, decay-and-add average without reach
        LINEAR = 6,            // LCFR: regrets and average all discounted by t/(t+1)
        CFRPLUS = 7,           // CFR+: regret matching+ (negatives clamped), linear average
    };
    // Default POSTFLOP_STYLE (2026-06-25): converges ~3-4× faster to a given
    // exploitability than STANDARD (flop reaches 0.5% in ~900 iters vs STANDARD
    // ~4000) and to less-mixed, more PIO-like equilibria. The cross-backend
    // parity "failure" that looked like a blocker was diagnosed (bisection) as
    // BENIGN: POSTFLOP's sharp convergence is float-sensitive in the early
    // iterations, so on sparse ranges the reference and levelized backends take
    // transiently-different trajectories that RECONVERGE (medium-sparse AhKh EV
    // 86.0/78.6 at 60 iters → 60.0/60.2 at 2000, both exploit ~0.3%). Not a
    // logic bug — both backends are correct CFR implementations. The strict
    // bit-exact parity fixtures are pinned to STANDARD (where exact match is the
    // right gate); test_parity_postflop_convergence covers POSTFLOP. Pass
    // --dcfr-schedule standard to restore textbook accumulative DCFR.
    DcfrSchedule dcfr_schedule = DcfrSchedule::POSTFLOP_STYLE;

    // Cash-game rake. Applied at every fold/showdown terminal:
    //   rake = min(raked_pot * rake_rate, rake_cap)     (see terminal_rake)
    // Winner takes (raked_pot - rake), losers take pot's share unchanged. On
    // a showdown tie each player loses rake/2 (split rake equally).
    //
    // Rake base (2026-09-09 audit, "define whether the uncalled bet is
    // raked"): at a SHOWDOWN the whole pot is matched, so the base is the
    // pot. At a FOLD the last bet was never called; the uncalled portion is
    // returned to the bettor BEFORE the rake is taken, so the base is the
    // MATCHED pot (pot minus the outstanding bet_into of the folding node).
    // Every CFR kernel and every postsolve sweep uses this same rule.
    // Default 0/0 = rake-free (matches solver-textbook / Pio cash mode).
    // NL25 typical: 0.05 / 2.0 (5% capped at 2bb). NL100+: lower cap usually.
    float rake_rate = 0.0f;
    float rake_cap  = 0.0f;

    // Preflop range weights: [1326] floats, 0.0 = not in range, 1.0 = full weight
    // Default: all 1.0 (no filtering)
    std::array<float, NUM_COMBOS> ip_range_weights;
    std::array<float, NUM_COMBOS> oop_range_weights;
    bool has_custom_ranges = false;    ///< True if user provided custom ranges

    /// A solve whose two ranges have NO card-compatible hand pair (or an
    /// empty range) has nothing to solve: every EV and the exploitability
    /// would be 0/0. solve() rejects it with an error instead of reporting a
    /// perfectly "converged" 0% (2026-09-09 audit). The runout decomposition
    /// sets this for its turn subgames: a betting line nobody takes hands the
    /// subgame an all-zero entering reach, which is legitimate there and must
    /// solve to zeros rather than throw.
    bool allow_unreachable_ranges = false;

    // Node locks: force strategy at specific (node, combo) pairs
    std::vector<NodeLockEntry> node_locks;

    // Post-solve reporting passes. Full UI solves keep both enabled; batch
    // benchmarks can disable them to isolate pure CFR iteration throughput.
    bool compute_combo_evs = true;
    bool compute_exploitability = true;
    bool parallel_postsolve = true;
    // 0 = auto (hardware concurrency). Used by the CPU postsolve thread pool.
    uint32_t postsolve_threads = 0;
    // Skip the GPU-postsolve fast path even if the backend supports it.
    // Used by tests that want to validate CPU postsolve on a GPU-solved
    // strategy (or vice-versa).
    bool force_cpu_postsolve = false;

    /// v1.4.0 Phase 2: CPU CFR thread count (independent of postsolve_threads).
    ///   0 = auto: today this caps at 2 (the only intra-iter parallelism is
    ///   the 2-traverser OMP parallel sections in cpu_backend.h). Phase 4
    ///   levelized backend will let higher values do something useful.
    /// Surfaced as `--cpu-threads <N>`. Surfaced in SolveResources so the UI
    /// can label "CPU (AVX2 · 2 threads)".
    uint32_t cpu_threads = 0;

    /// v1.5.0 Phase 4: which CPU CFR backend to use.
    ///   REFERENCE = recursive scratch-arena CpuBackend. Kept as the parity
    ///               oracle and `--cpu-backend reference` debug escape hatch.
    ///               Caps at 2 threads (parallel-sections OOP||IP).
    ///   LEVELIZED = BFS-flat traversal LevelizedCpuBackend. Production CPU
    ///               path — scales linearly to all available cores.
    /// Surfaced as `--cpu-backend reference|levelized`.
    /// v1.8.0 Sprint 1.1: LEVELIZED is now the default. Reference backend
    /// is selectable via the CLI flag for parity testing / debugging only.
    /// The flip is gated by the parity suite (test_parity, test_cpu_kernels)
    /// which proves the two backends produce bit-identical results on
    /// AsKd2c flop / AsKd7c2h5d river / limited-sizing flop fixtures.
    enum class CpuBackendKind {
        REFERENCE = 0,
        LEVELIZED = 1,
    };
    CpuBackendKind cpu_backend_kind = CpuBackendKind::LEVELIZED;

    /// v1.8.0 Sprint 3 (no-precision-loss guide): opt-in persistent OpenMP
    /// team for the levelized backend's forward / backward passes. Default
    /// off — the existing per-level `parallel for` path stays the safe
    /// baseline. When set, each pass runs inside a single `#pragma omp
    /// parallel` region with `#pragma omp for` on each level loop;
    /// implicit barriers keep the level-by-level dependency intact while
    /// avoiding the K parallel-region creations per iteration.
    /// Surfaced as `--cpu-persistent-omp 0|1`. Reverted to default if
    /// paired-benchmark measurement doesn't show a clean win.
    bool cpu_persistent_omp = true;  ///< Production default; CLI can pass 0 for A/B.

    /// Experimental: force the persistent-OMP backend to batch OOP level-0
    /// showdown terminals through the full category/valid matrix kernel.
    /// Default off because rank-blocker / signed-count terminal shortcuts are
    /// usually faster when available; this exists for controlled A/B profiling.
    bool cpu_showdown_batch = false;

    /// 2026-09-11 CPU B3: depth-first traversal for the levelized backend.
    /// One subtree-local visit per iteration replaces the three level sweeps
    /// (forward + two backward), so reach and value rows live on a per-thread
    /// stack instead of streaming through the N x nc flats. Bit-identical to
    /// the sweeps (same kernels, same per-node operation order). Engages only
    /// on the derived-strategy path with dense traversal; otherwise the backend
    /// keeps the level sweeps. Default on (2.7-3.4x on enumerated trees, and
    /// the three N x nc flats are gone); `--cpu-traversal level` is the A/B
    /// escape hatch, DEEPSOLVER_CPU_TRAVERSAL=dfs|level overrides at the CLI.
    bool cpu_dfs_traversal = true;

    /// 2026-10-08: precision of the CFR state (regrets, strategy sums).
    /// FLOAT32 is the reference. INT16 keeps them in 16 bits with one scale
    /// per node, as postflop-solver does — half the bytes of the largest
    /// object, at a small cost in accuracy (A/B in ROADMAP §0-oct). AUTO, the
    /// default, uses 16 bits only when the float state would not fit the
    /// memory budget, so a solve that fits stays bit-identical. Only the
    /// levelized CPU backend's depth-first path supports INT16 so far.
    enum class StatePrecision { AUTO, FLOAT32, INT16 };
    StatePrecision state_precision = StatePrecision::AUTO;

    /// 2026-12-24: which GPU kernel solves a flop. CLASSIC is GpuBackend,
    /// STREET the street kernel (street_backend.h; an error when it cannot
    /// solve the spot). AUTO takes STREET when it can and the spot is large
    /// enough to pay for compiling it, or does not fit CLASSIC.
    enum class GpuKernel { AUTO, CLASSIC, STREET };
    GpuKernel gpu_kernel = GpuKernel::AUTO;

    /// 2026-09-12 (ROADMAP Next work 1): alternating (Gauss-Seidel) regret
    /// updates — the IP traversal re-derives every strategy after the OOP
    /// update instead of both traversers reading the iteration-start
    /// strategies. This is what wasm-postflop does; POSTFLOP_STYLE copied its
    /// discounts but ran simultaneous updates. Measured on the 3M-node 3bet
    /// anchor: 0.5% exploitability at iteration 300 instead of 1400, for +34%
    /// per iteration on the CPU. Every backend implements it; `--cfr-updates
    /// simultaneous` is the A/B escape hatch.
    bool alternating_updates = true;

    /// Sprint 1 (market-beating plan): the host RAM / GPU VRAM / JSON /
    /// strategy-tree budget that gates every large allocation in the solve
    /// pipeline. Defaults are sane (6 GB host, 100 MB JSON, 2000 emitted
    /// nodes); CLI flags override per-solve.
    MemoryBudget memory_budget = MemoryBudget::defaults();

    /// Hard cap on emitted strategy-tree nodes. 0 = use memory_budget value.
    /// Surfaced as `--strategy-tree-max-nodes`. When tree generation hits
    /// this cap, remaining branches are pruned and SolverResult.resources
    /// records `strategy_tree_truncated=true`.
    uint32_t strategy_tree_max_nodes = 0;

    SolverConfig() {
        ip_range_weights.fill(1.0f);
        oop_range_weights.fill(1.0f);
    }
};

// ============================================================================
// Solver Result
// ============================================================================

/// Per-combo strategy analysis
struct ComboAnalysis {
    std::array<Card, 2> combo;
    std::string combo_str;
    std::string best_action;
    float ev = 0.0f;
    std::vector<std::pair<std::string, float>> strategy_mix;
};

struct SolverTiming {
    float tree_build_ms = 0.0f;
    float isomorphism_ms = 0.0f;
    float precompute_matchups_ms = 0.0f;
    float reach_init_ms = 0.0f;
    float node_locks_ms = 0.0f;
    float backend_prepare_ms = 0.0f;
    float iterations_ms = 0.0f;
    float finalize_ms = 0.0f;
    float combo_evs_ms = 0.0f;
    float exploitability_ms = 0.0f;
    float postsolve_ms = 0.0f;
    float total_ms = 0.0f;

    /// v1.8.1+ iteration-phase breakdown for the levelized CPU backend.
    /// Sums across the whole iteration loop; expressed in ms.
    /// Reference backend leaves these at 0 (it doesn't have the phases
    /// in the same shape). Used to pick where the next optimization pass
    /// actually pays off — Sprint 5 (flat aligned pools) only matters if
    /// player-node phases dominate; Sprint 5 is wasted effort if 80% of
    /// time is in terminal evaluation.
    float phase_compute_strategy_ms    = 0.0f;
    float phase_apply_discount_ms      = 0.0f;
    float phase_forward_pass_ms        = 0.0f;
    float phase_backward_pass_oop_ms   = 0.0f;
    float phase_backward_pass_ip_ms    = 0.0f;

    /// POST_OPTIMIZATION_REVIEW Sec 4.2: split terminal evaluation into
    /// showdown vs fold buckets so the next optimization pass knows which
    /// branch dominates. CPU-milliseconds (sum across threads) so the
    /// absolute number maps to total work — it can legitimately EXCEED the
    /// iteration wall time on multi-threaded runs, which is why the field
    /// (and its JSON key) carries the `_cpu_ms` suffix: the plain `_ms`
    /// name kept being read as wall time. Both buckets together cover all
    /// of evaluate_terminal(); the levelized backward wall phases above
    /// include player-node work plus terminal work.
    float phase_backward_showdown_cpu_ms = 0.0f;
    float phase_backward_fold_cpu_ms     = 0.0f;

    uint32_t tree_nodes = 0;
    uint32_t tree_edges = 0;
    uint32_t matchup_tables = 0;
    uint32_t postsolve_threads = 1;
};

/// CPU backend runtime choices for sparse/combo traversal. These counters are
/// intentionally cheap and per-solve, not per-iteration, so benchmark JSON can
/// explain which gates actually fired without needing a profiler attached.
struct CpuBackendDiagnostics {
    bool available = false;
    uint32_t canonical_combos = 0;

    uint32_t oop_active_count = 0;
    uint32_t ip_active_count = 0;
    uint32_t oop_active_run_count = 0;
    uint32_t ip_active_run_count = 0;
    uint32_t oop_active_block_count = 0;
    uint32_t ip_active_block_count = 0;
    uint32_t oop_active_block_span = 0;
    uint32_t ip_active_block_span = 0;

    float oop_active_density = 0.0f;
    float ip_active_density = 0.0f;
    float oop_avg_run_length = 0.0f;
    float ip_avg_run_length = 0.0f;

    bool oop_terminal_active_list = false;
    bool ip_terminal_active_list = false;
    bool oop_active_runs = false;
    bool ip_active_runs = false;
    bool oop_active_blocks = false;
    bool ip_active_blocks = false;
    bool oop_sparse_traversal = false;
    bool ip_sparse_traversal = false;
    bool oop_block_strategy = false;
    bool ip_block_strategy = false;
    bool oop_block_strategy_sum = false;
    bool ip_block_strategy_sum = false;
    bool oop_block_traversal = false;
    bool ip_block_traversal = false;
    bool oop_terminal_active2 = false;
    bool ip_terminal_active2 = false;
    bool ip_terminal_output_skip = false;
    bool oop_sparse_opp_reach_build = false;
    bool ip_sparse_opp_reach_build = false;
    bool fold_blocker_shortcut = false;
    bool fold_blocker_precomputed = false;
    bool showdown_rank_blocker_shortcut = false;
    bool showdown_signed_coeff_shortcut = false;
    bool sparse_terminal_no_full_clear_enabled = false;

    uint32_t matchup_category_table_count = 0;
    uint32_t matchup_category_rows = 0;
    uint64_t matchup_category_cells = 0;
    uint64_t matchup_category_invalid_cells = 0;
    uint64_t matchup_category_win_cells = 0;
    uint64_t matchup_category_lose_cells = 0;
    uint64_t matchup_category_tie_cells = 0;
    uint64_t matchup_zero_rake_payoff_cells = 0;
    float matchup_category_invalid_density = 0.0f;
    float matchup_category_win_density = 0.0f;
    float matchup_category_lose_density = 0.0f;
    float matchup_category_tie_density = 0.0f;
    float matchup_zero_rake_payoff_density = 0.0f;
    uint32_t matchup_payoff_row_nonzero_min = 0;
    uint32_t matchup_payoff_row_nonzero_p50 = 0;
    uint32_t matchup_payoff_row_nonzero_p95 = 0;
    uint32_t matchup_payoff_row_nonzero_max = 0;
    float matchup_payoff_row_nonzero_avg = 0.0f;
    float matchup_payoff_row_density_avg = 0.0f;
};

inline void populate_matchup_category_diagnostics(
    CpuBackendDiagnostics& d,
    const std::vector<std::vector<uint8_t>>* per_runout_tables,
    const std::vector<uint8_t>* root_table,
    uint32_t nc)
{
    if (nc == 0u) return;

    std::vector<const std::vector<uint8_t>*> tables;
    if (per_runout_tables != nullptr && !per_runout_tables->empty()) {
        tables.reserve(per_runout_tables->size());
        for (const auto& table : *per_runout_tables) {
            tables.push_back(&table);
        }
    } else if (root_table != nullptr && !root_table->empty()) {
        tables.push_back(root_table);
    }

    d.matchup_category_table_count = static_cast<uint32_t>(tables.size());
    if (tables.empty()) return;

    std::vector<uint32_t> row_nonzero_counts;
    uint64_t nonzero_sum = 0;
    uint32_t min_row = UINT32_MAX;
    uint32_t max_row = 0;

    for (const auto* table_ptr : tables) {
        if (table_ptr == nullptr) continue;
        const auto& table = *table_ptr;
        const std::size_t rows = table.size() / nc;
        row_nonzero_counts.reserve(row_nonzero_counts.size() + rows);
        for (std::size_t r = 0; r < rows; ++r) {
            uint32_t row_nonzero = 0;
            const std::size_t row_off = r * static_cast<std::size_t>(nc);
            for (uint32_t c = 0; c < nc; ++c) {
                const uint8_t cat = table[row_off + c];
                ++d.matchup_category_cells;
                if (cat == 1u) {
                    ++d.matchup_category_win_cells;
                    ++d.matchup_zero_rake_payoff_cells;
                    ++row_nonzero;
                } else if (cat == 2u) {
                    ++d.matchup_category_lose_cells;
                    ++d.matchup_zero_rake_payoff_cells;
                    ++row_nonzero;
                } else if (cat == 3u) {
                    ++d.matchup_category_tie_cells;
                } else {
                    ++d.matchup_category_invalid_cells;
                }
            }
            row_nonzero_counts.push_back(row_nonzero);
            nonzero_sum += row_nonzero;
            min_row = std::min(min_row, row_nonzero);
            max_row = std::max(max_row, row_nonzero);
        }
    }

    d.matchup_category_rows =
        static_cast<uint32_t>(row_nonzero_counts.size());
    if (d.matchup_category_cells != 0u) {
        const float inv_cells =
            1.0f / static_cast<float>(d.matchup_category_cells);
        d.matchup_category_invalid_density =
            static_cast<float>(d.matchup_category_invalid_cells) * inv_cells;
        d.matchup_category_win_density =
            static_cast<float>(d.matchup_category_win_cells) * inv_cells;
        d.matchup_category_lose_density =
            static_cast<float>(d.matchup_category_lose_cells) * inv_cells;
        d.matchup_category_tie_density =
            static_cast<float>(d.matchup_category_tie_cells) * inv_cells;
        d.matchup_zero_rake_payoff_density =
            static_cast<float>(d.matchup_zero_rake_payoff_cells) * inv_cells;
    }

    if (!row_nonzero_counts.empty()) {
        std::sort(row_nonzero_counts.begin(), row_nonzero_counts.end());
        const std::size_t p50_idx = row_nonzero_counts.size() / 2u;
        const std::size_t p95_idx =
            ((row_nonzero_counts.size() - 1u) * 95u) / 100u;
        d.matchup_payoff_row_nonzero_min = min_row;
        d.matchup_payoff_row_nonzero_p50 = row_nonzero_counts[p50_idx];
        d.matchup_payoff_row_nonzero_p95 = row_nonzero_counts[p95_idx];
        d.matchup_payoff_row_nonzero_max = max_row;
        d.matchup_payoff_row_nonzero_avg =
            static_cast<float>(nonzero_sum)
            / static_cast<float>(row_nonzero_counts.size());
        d.matchup_payoff_row_density_avg =
            d.matchup_payoff_row_nonzero_avg / static_cast<float>(nc);
    }
}

/// Sprint 1 (market-beating plan): per-solve resource report. Every solve
/// fills this with byte-level estimates and the budget decision so the UI
/// (and benchmark harness) can show "this run cost X MB host, Y MB GPU,
/// Z MB JSON; reduced runouts? truncated tree? fell back to CPU?".
struct SolveResources {
    /// The canonical combo count of the symmetry the board, both ranges and
    /// the node locks SHARE (2026-09-09 audit: an asymmetric range breaks a
    /// suit symmetry and must not be bucketed). Equals the board-only count
    /// for suit-symmetric inputs — every preset range — so it is unchanged
    /// there since v1.x.
    uint32_t canonical_combos          = 0;
    /// B1b inc 2: the index space the solve actually allocated, after the
    /// canonical slots neither player holds were dropped. Equal to
    /// `canonical_combos` on a full-range solve (and whenever compaction is
    /// disabled); every nc-factored buffer and the nc² matchup tables are
    /// sized by THIS number, not by the one above.
    uint32_t live_combos               = 0;
    uint32_t player_nodes              = 0;
    /// Total nodes in the tree this footprint describes. The solve path also
    /// reports it as `timing.tree_nodes`; this field is what makes an
    /// ESTIMATE self-describing, which any cross-solver comparison needs.
    uint32_t tree_nodes                = 0;
    /// 2026-09-09 audit: runout tables whose board is short of the river and
    /// carries a showdown terminal, each holding an nc² equity matrix (see
    /// SolverContext::matchup_equity_per_runout). Their bytes are inside
    /// estimated_matchup_bytes / estimated_gpu_matchup_bytes.
    uint32_t matchup_equity_tables     = 0;
    uint64_t estimated_matchup_bytes   = 0;
    uint64_t estimated_cpu_state_bytes = 0;
    uint64_t estimated_gpu_state_bytes = 0;
    /// Dense matchup upload the GPU backend would push to the device
    /// (tables × nc² × 2 float matrices — EV + valid). Distinct from
    /// `estimated_matchup_bytes`, which prices the HOST-side tables (EV +
    /// valid + category byte per cell). Singleton-iso boards skip this
    /// upload entirely (A4-GPU rank-blocker path); the estimate stays the
    /// dense formula — compare against `measured_peak_vram_bytes` for truth.
    uint64_t estimated_gpu_matchup_bytes = 0;
    uint64_t estimated_strategy_tree_bytes = 0;
    uint64_t estimated_json_bytes      = 0;
    /// Peak host bytes across the whole solve lifetime (prepare → iterate →
    /// finalize → serialize): matchup + CPU state + 2× materialized final
    /// strategy + process/CUDA-context overhead + output caches. This is
    /// the number the host HARD gate compares against the budget (review
    /// round 2 P1-1: previously the hard gate summed old subtotals and this
    /// model was diagnostic-only). Describes the FINAL executing backend —
    /// rebuilt after any AUTO downgrade.
    uint64_t estimated_peak_host_bytes = 0;
    /// Device TOTAL a GPU solve claims (state + matchup upload + tree
    /// metadata + levels + reserve) — what the VRAM ceiling gates on.
    /// 0 on CPU-final solves.
    uint64_t estimated_device_total_bytes = 0;
    /// The safety-reserve portion of estimated_peak_host_bytes (process
    /// baseline + CUDA context when GPU) — split out so telemetry can
    /// separate "estimated allocation" from "reserve" (review round 2).
    uint64_t estimated_overhead_bytes  = 0;
    /// PR-4: the shared TerminalRepresentationPlan's decision for this
    /// solve/estimate ("rank_blocker_only" | "signed_count" |
    /// "dense_category_valid" | "debug_dense_selfcheck"). Report §12
    /// requires every benchmark record to carry it; the estimators' dense-
    /// upload terms follow it.
    std::string terminal_representation;
    /// A4-host inc 3: did the HOST materialize the dense nc² EV/valid/
    /// category tables? False ⇒ only the per-runout rank tables + board masks
    /// exist and `estimated_matchup_bytes` prices those instead. Distinct
    /// from `terminal_representation`: a RankBlockerOnly solve still keeps
    /// the dense tables when a player's range is narrow enough to engage the
    /// CPU backends' active-list terminal kernels (no blocker route there).
    bool host_dense_matchup = true;
    // ---- Measured (not estimated) memory. 0 = not measured. ----
    /// OS-reported peak working set of THIS process, captured by the CLI
    /// right before serializing output. Covers everything: state, matchup,
    /// tree, allocator slack — the number to trust over any estimate.
    uint64_t measured_peak_rss_bytes   = 0;
    /// Phase-lifetime RSS checkpoints (peak-so-far at each boundary), 0 when
    /// no probe installed. Lets estimator drift be localized to the phase
    /// that caused it instead of showing up as one end-of-run surprise.
    uint64_t measured_rss_after_prepare_bytes    = 0;
    uint64_t measured_rss_after_iterations_bytes = 0;
    uint64_t measured_rss_after_finalize_bytes   = 0;
    /// GPU device-memory high-water mark measured via cudaMemGetInfo deltas
    /// (free-at-prepare-start minus min-free-seen). Includes allocator
    /// granularity and any concurrent device users; 0 on CPU backends.
    uint64_t measured_peak_vram_bytes  = 0;
    /// Backend-reported bytes actually allocated for SOLVER STATE — uniform
    /// semantics across backends (P2 review fix): levelized CPU = exact sum
    /// of the 3 compact strategy-shaped buffers + 3 full-tree reach/value
    /// buffers; GPU = exact 3 compact + 3 full-tree + node_offset device
    /// buffers. Compare with estimated_*_state_bytes to audit the estimator
    /// (target ≤5% error).
    uint64_t allocated_state_bytes     = 0;
    /// GPU only: TOTAL device-memory delta across prepare() — state PLUS
    /// matchup upload, tree metadata, levels, locks, and allocator
    /// granularity. This is what `allocated_state_bytes` used to (mis)hold;
    /// split out so state-vs-estimate audits stay apples-to-apples.
    uint64_t allocated_device_total_bytes = 0;
    uint64_t host_budget_bytes         = 0;
    uint64_t gpu_budget_bytes          = 0;
    uint32_t strategy_tree_max_nodes   = 0;
    uint32_t strategy_tree_emitted_nodes = 0;
    bool     strategy_tree_truncated   = false;
    /// Stringified BudgetDecision (see memory_budget.h).
    std::string budget_decision        = "ok";
    /// Free-text describing why we fell back / downgraded, if any.
    std::string fallback_reason;
    /// Human-readable diagnostic when budget_decision != "ok".
    std::string diagnostic;
    /// Roadmap ④ (estimate-only path): true when the BUILDER already
    /// collapsed the runout enumeration at estimate time — the same tree the
    /// real solve would start from, so "auto" decomposition would engage.
    /// (The post-precompute state gate is NOT mirrored here; the estimate's
    /// decompose pre-flight adds a state-bytes check on top.)
    bool runout_approximated           = false;
    /// Benchmark-contract tree provenance: "enumerated" | "collapsed" |
    /// "decomposed". Filled by the CLI at output time (it knows whether the
    /// decomposition route replaced the monolithic result). Fixtures declare
    /// an expected_tree_mode and the harness hard-fails on mismatch so
    /// iteration rates from different tree shapes can never be compared.
    std::string tree_mode;

    // ---- v1.2.2: pre-iteration solve-time estimate ----
    // Populated post-gate, pre-iteration so the UI can show users an ETA
    // before they commit to a long solve. Useful for the "5-minute CPU
    // turn solve still no result" wait-cliff problem.
    //
    // Calculation (memory_budget.h): seconds per iteration × max_iterations,
    // from measured per-backend models (2026-09-24). GPU: the tree's nodes ×
    // live lanes, launches per depth level and the raked dense-terminal work.
    // CPU: action slots × lanes, each terminal priced by the kernel it takes
    // (fold, rank-blocker, signed-count or equity dot product), the serial
    // depth-first trunk and the thread count. ops_per_iteration
    // (player_nodes × MAX_ACTIONS × nc², the v1.7.1 model the Exact estimator
    // still prices) feeds neither. Not accurate to 10%, but accurate enough
    // to distinguish "30 seconds" from "30 minutes" which is what the user
    // actually needs.
    uint64_t ops_per_iteration         = 0;
    /// Selected backend for THIS solve, used in UI to label the estimate.
    /// E.g., "CPU-DCFR", "CUDA (NVIDIA GeForce GTX 1070, ...)".
    std::string backend_for_estimate;
    /// Estimated wall-clock seconds to complete the configured iterations.
    /// 0 if estimation isn't possible (e.g. no iterations requested).
    double   estimated_solve_seconds   = 0.0;
    /// 2026-09-24: the per-iteration cost behind estimated_solve_seconds, so
    /// the estimate can be checked against timing.iterations_ms /
    /// iterations_run of the same solve (bench-matrix, CliGpuEtaWithin2x,
    /// CliCpuEtaWithin2x).
    double   estimated_iteration_ms    = 0.0;

    // ---- v1.4.0 Phase 2: CPU mode diagnostics (empty/0 on GPU solves) ----
    /// "avx2" or "scalar". Mirrors `cpu_simd::mode_label()`.
    std::string cpu_simd;
    /// Effective CFR thread count. 1 = serial traversers, 2 = OOP||IP via OMP.
    /// Phase 4 will allow values > 2 once levelized backend lands.
    uint32_t cpu_threads_effective = 0;
    /// v1.5.0 Phase 4: CPU backend variant — "reference" or "levelized".
    /// Reference is the recursive scratch-arena CpuBackend (capped at 2
    /// threads). Levelized is BFS-flat with per-level OMP and scales to
    /// all available cores.
    std::string cpu_backend_kind;
    /// 2026-10-08: "f32" or "int16" — the CFR state precision the solve ran
    /// with, or (--estimate-only) would run with (SolverConfig::state_precision).
    std::string state_precision = "f32";
    /// 2026-12-24: "classic" or "street" (SolverConfig::gpu_kernel), empty on
    /// CPU solves; and why a solve on the GPU, or one that AUTO moved from it
    /// to the CPU, did not take the street kernel.
    std::string gpu_kernel;
    std::string gpu_kernel_reason;
};

/// One exploitability probe taken during the iteration loop (T0/0b).
/// Recorded only when SolverConfig::record_convergence is set.
struct ConvergenceProbe {
    int iteration = 0;              ///< 1-based iteration the probe ran after
    float exploitability_pct = 0.0f;///< best-response exploitability, % of pot
    float elapsed_ms = 0.0f;        ///< wall-clock since solve start, probe
                                    ///< overhead INCLUDED (it is real time the
                                    ///< user waits)
    float probe_ms = 0.0f;          ///< what this best-response pass itself cost
};

/// Full solver result
struct SolverResult {
    int iterations_run = 0;
    float exploitability_pct = 0.0f;
    bool combo_evs_computed = false;
    bool exploitability_computed = false;

    /// True when the flop runout enumeration collapsed to the single-child
    /// fallback (memory gate) → turn/river equity is approximated from the
    /// stale flop matchup. The UI shows a warning so the solve isn't trusted
    /// as exact on later streets.
    bool runout_approximated = false;

    /// v1.3.0: why did the iteration loop stop?
    ///   "iter_cap"        — hit max_iterations (full run)
    ///   "time_budget"     — wall-clock exceeded time_budget_seconds
    ///   "exploit_target"  — exploitability < target (early convergence)
    /// Used by the UI Quality badge to label the result honestly:
    /// time-budgeted runs may have higher exploit% than usual and the
    /// strategy is "what we got in the budget", not "fully converged".
    std::string early_stop_reason;

    /// T0/0b: the exploitability-probe samples, in iteration order. Empty
    /// unless SolverConfig::record_convergence was set.
    std::vector<ConvergenceProbe> convergence;
    /// Cumulative cost of all probes, so a time-to-target number can be
    /// quoted both as measured and net of its own instrumentation.
    float exploit_probe_overhead_ms = 0.0f;

    /// Action labels for the current node (e.g., "Check", "Bet_33", "Bet_75")
    std::vector<std::string> action_labels;

    /// Global strategy: aggregated action frequencies across all combos
    std::vector<std::pair<std::string, float>> global_strategy;

    /// Per-grid-label strategy (label → list of (action, frequency_0_to_1)).
    /// Populated by Solver::extract_combo_strategies_at. Powers the UI grid.
    std::vector<std::pair<std::string,
        std::vector<std::pair<std::string, float>>>> combo_strategies;

    /// Per-combo strategy matrix: strategy[combo_idx][action_idx] = frequency
    /// Only populated for full solve, NOT for API responses (context protection)
    std::vector<std::vector<float>> strategy_matrix;

    /// Per-combo EV
    std::vector<float> ev_vector;

    /// Optional: targeted combo analysis
    ComboAnalysis target_analysis;
    bool has_target = false;

    /// Acting player at the current node ("OOP" | "IP" | ""). UI uses this
    /// for the "當前行動者" header so it doesn't have to re-derive from the
    /// action_path.
    std::string acting_player;

    /// Opponent's reach-weighted range at the current node. Keyed by grid
    /// label (e.g. "AKs"), values normalized to [0, 1] where 1.0 is the
    /// heaviest label at this node. Used for the "view opponent" toggle.
    std::string opponent_side;  // "OOP" | "IP" (who the opponent is)
    std::vector<std::pair<std::string, float>> opponent_range;

    SolverTiming timing;

    /// Sprint 1: per-solve resource estimate + budget decision.
    SolveResources resources;

    /// CPU-only sparse traversal / terminal gate diagnostics. Empty for GPU
    /// backends and older backends that do not expose these choices.
    CpuBackendDiagnostics cpu_diagnostics;
};

} // namespace deepsolver
