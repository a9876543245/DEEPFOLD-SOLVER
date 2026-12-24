/**
 * @file main.cpp
 * @brief CLI entry point for DeepSolver core engine.
 *
 * Usage:
 *   deepsolver_core.exe --pot 100 --stack 500 --board AsKd7c
 *                       [--history "Check,Bet33"]
 *                       [--target AhKh]
 *                       [--iterations 300]
 *                       [--exploitability 0.5]
 *
 * Output: JSON result to stdout.
 */

#include "types.h"
#include "card.h"
#include "hand_evaluator.h"
#include "solver.h"
#include "solver_backend.h"
#include "solver_decomposed.h"   // Stage 5: runout decomposition (opt-in route)
#include "cpu_simd.h"
#include "json_lite.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <sstream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
// PSAPI_VERSION 2 maps GetProcessMemoryInfo → K32GetProcessMemoryInfo
// (kernel32), so no psapi.lib link dependency.
#define PSAPI_VERSION 2
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using namespace deepsolver;

/// OS-reported peak working set (resident) of this process, in bytes.
/// Measured, not estimated — the ground truth every memory estimate in the
/// benchmark JSON is audited against. 0 if the query fails.
static uint64_t query_peak_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.PeakWorkingSetSize);
    }
    return 0;
#else
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;  // KB → bytes
    }
    return 0;
#endif
}

// ============================================================================
// Argument Parsing
// ============================================================================

struct CLIArgs {
    float pot = 0;
    float stack = 0;
    std::string board_str;
    std::string history;
    std::string target_combo;
    /// 2026-10-07: "oop" | "ip" - the player whose range --target joins
    /// (weight 1e-3 on its combos the range leaves out) so the solve plays
    /// the hand; without it an out-of-range hand only has a zero-reach lane.
    std::string target_player;
    int iterations = 500;
    float exploitability = 0.5f;    // percentage
    /// T0/0b: base exploitability-probe interval. -1 = unset (solver default
    /// 50 + its self-calibrating cadence). Naming an interval also PINS the
    /// cadence to it — an explicit request that the adaptive stride then
    /// silently overrode would be a lie, and a reproducible time-to-target
    /// measurement needs a bounded overshoot past the target.
    int exploitability_interval = -1;
    /// T0/0b: record every probe (iteration, exploitability, elapsed) and emit
    /// a "convergence" block. Off by default so solve output is unchanged.
    bool convergence_log = false;
    /// v1.3.0: hard wall-clock cap on the iteration phase. 0 = no cap.
    /// UI presets: Quick=60, Standard=300, Deep=900.
    int time_budget_seconds = 0;
    bool help = false;
    bool gpu_info = false;

    // Polish #2: benchmark mode. Empty = normal solve. Recognized presets:
    //   "standard" — AsKd7c rainbow, full ranges, 100 iter. Emits benchmark JSON
    //                 instead of normal solver JSON. Useful for perf regression
    //                 tracking and CI smoke timing.
    std::string benchmark;

    // v1.2.2: --estimate-only runs iso + tree build only, then emits a
    // SolveResources JSON block (memory + ETA estimates) and exits. Frontend
    // calls this before kicking off the real solve so the UI can show
    // "Estimated 12 minutes on CPU" before the user commits.
    bool estimate_only = false;

    /// Quiet benchmark mode (P2 review): suppress the per-iteration stderr
    /// progress callback on NORMAL solves. --benchmark presets already run
    /// silent (the logging sits inside the timed loop and measurably
    /// depressed short fixtures); harness fixtures pass this explicitly.
    bool no_progress = false;

    /// 2026-10-06: keep the solved spot in memory after the result and answer
    /// node / range queries on stdin (one JSON request per line; each reply
    /// and the initial result end with a kServeEnd line).
    bool serve = false;
    /// 2026-10-07 (presolve packs): the strategy tree holds only the root
    /// street's decisions (no node cap) and the output adds `chance_ranges`.
    bool flop_pack = false;

    /// 2026-10-06: the app's process id. A watchdog thread ends this engine
    /// as soon as that process is gone, so a solve or session can never
    /// outlive the app (closing it or a crash used to leave a solve running
    /// for up to hours).
    uint32_t parent_pid = 0;

    // Backend selection: "auto" | "cpu" | "gpu"
    std::string backend = "auto";

    // Bet sizing
    std::vector<float> flop_sizes = {0.33f, 0.75f};
    std::vector<float> turn_sizes = {0.75f};
    std::vector<float> river_sizes = {0.75f};
    /// 2026-10-06: Pio-style per-player menus (JSON, see apply_bet_sizing_json).
    std::string bet_sizing_json;
    /// 2026-10-06: suit isomorphism mode, "exact" (default) or "fast".
    std::string iso_mode = "exact";
    int   raise_cap = -1;               ///< --raise-cap (-1 = SolverConfig default)
    float allin_threshold_pct = -1.0f;  ///< --allin-threshold in % (-1 = default)

    // Custom ranges (range-string format)
    std::string ip_range_str;
    std::string oop_range_str;

    // Node locks (JSON string)
    std::string node_locks_str;
    bool emit_strategy_tree = true;
    bool emit_strategy_tree_evs = true;
    /// Phase 3 (10-point plan): "visible" caches EVs only for emitted nodes
    /// (typical: hundreds of MB → few MB). "none" skips EV computation
    /// entirely. "full" is the legacy behavior (cache everything). Set via
    /// --strategy-tree-evs <mode>; the older --no-strategy-tree-evs flag
    /// still works and maps to "none".
    std::string strategy_tree_ev_mode = "visible";
    std::string postsolve = "full";  // full | ev | exploitability | none
    bool parallel_postsolve = true;
    uint32_t postsolve_threads = 0;
    bool force_cpu_postsolve = false;  // skip GPU postsolve fast path
    std::string dcfr_schedule = "postflop";  // "standard" | "postflop" — postflop
                                             // converges ~3-4× faster (2026-06-25)
    /// Stage 5: runout decomposition route. "off" (default) = legacy behavior.
    /// "auto" = decompose only when the builder would collapse the turn
    /// (rainbow/huge) → real turn/river under bounded memory, runout_approximated
    /// becomes false. "on" = always decompose (turn subgames) even on enumerable
    /// boards. Default off until the full UI slice + a rainbow end-to-end is green.
    std::string decompose_runouts = "off";   // off | auto | on
    /// Roadmap ④ (post-v1.9.0): decomposition iteration presets, promoted
    /// from the DEEPSOLVER_DECOMP_* env knobs to CLI flags so the UI's
    /// solveMode presets (poker.ts DECOMPOSE_PRESETS) can drive them.
    /// 0 / -1 = unset → keep the engine's dev defaults; env still wins over
    /// CLI as the dev override.
    int decompose_outer       = 0;    // --decompose-outer <sweeps>
    int decompose_inner       = 0;    // --decompose-inner <per-subgame iters>
    int decompose_trunk_iters = 0;    // --decompose-trunk-iters <K per sweep>
    int decompose_warmstart   = -1;   // --decompose-warmstart 0|1
    float rake_rate = 0.0f;
    float rake_cap  = 0.0f;
    bool  rake_cap_set = false;   ///< --rake-cap / --rake-nl25 given

    // CPU SIMD policy + thread count overrides.
    //   --cpu-simd auto|scalar|avx2  default auto (CPUID picks)
    //   --cpu-threads N              default 0 (auto = hardware concurrency for
    //                                levelized backend; reference still caps at 2)
    std::string cpu_simd = "auto";
    uint32_t cpu_threads = 0;

    // v1.5.0 Phase 4: CPU CFR backend variant.
    //   levelized (default, v1.8.0+) — BFS-flat traversal, scales past 2 threads
    //   reference                    — recursive scratch-arena CpuBackend
    //                                  kept as parity oracle / debug escape hatch
    std::string cpu_backend_kind = "levelized";

    // v1.8.0 Sprint 3: persistent OpenMP team for the levelized backend's
    // forward / backward passes. Default 1 for production CPU solves; pass
    // 0 to A/B against the old per-level parallel-region path.
    int cpu_persistent_omp = 1;
    int cpu_showdown_batch = 0;
    std::string cpu_traversal = "dfs";
    std::string cfr_updates = "alternating";
    std::string state_precision = "auto";
    std::string gpu_kernel = "auto";

    // Sprint 1 (market-beating plan): per-solve memory budget overrides.
    // Default 0 = use the SolverConfig defaults (6 GB host, 100 MB JSON,
    // 2000 emitted strategy-tree nodes). Any non-zero value supersedes
    // memory_budget.h defaults for THIS solve only.
    uint64_t host_memory_mb        = 0;
    uint64_t gpu_memory_mb         = 0;
    uint64_t json_memory_mb        = 0;
    uint32_t strategy_tree_max_nodes = 0;

    // Tree construction flags (expose SolverConfig defaults)
    int  oop_has_initiative = 1;     // 0/1 (default 1: OOP can bet at root)
    int  allow_donk_bet     = 0;     // 0/1 (adds an extra small donk size when OOP has no initiative)

    // v1.8.0 paired benchmark mode (`--benchmark paired`):
    //   --benchmark-case standard | monotone   (which fixture)
    //   --runs N                                (paired N-of-each, BCBC...)
    //   --benchmark-threads N                   (cpu_threads override; 0=auto)
    std::string benchmark_case = "standard";
    int benchmark_runs = 3;
    int benchmark_threads_override = -1;   // -1 = use args.cpu_threads / 0=auto

    // v1.8.0 P3-9 — `--benchmark matrix --include-scalar` adds scalar-SIMD
    // rows (otherwise we only emit the AVX2 ones since shipping binaries
    // pick AVX2 by default).
    int  include_scalar = 0;
};

CLIArgs parse_args(int argc, char* argv[]) {
    CLIArgs args;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            args.help = true;
        } else if (arg == "--pot" && i + 1 < argc) {
            args.pot = std::stof(argv[++i]);
        } else if (arg == "--stack" && i + 1 < argc) {
            args.stack = std::stof(argv[++i]);
        } else if (arg == "--board" && i + 1 < argc) {
            args.board_str = argv[++i];
        } else if (arg == "--history" && i + 1 < argc) {
            args.history = argv[++i];
        } else if (arg == "--target-player" && i + 1 < argc) {
            args.target_player = argv[++i];
        } else if (arg == "--target" && i + 1 < argc) {
            args.target_combo = argv[++i];
        } else if (arg == "--iterations" && i + 1 < argc) {
            args.iterations = std::stoi(argv[++i]);
        } else if (arg == "--exploitability" && i + 1 < argc) {
            args.exploitability = std::stof(argv[++i]);
        } else if (arg == "--exploitability-interval" && i + 1 < argc) {
            args.exploitability_interval = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--convergence-log") {
            args.convergence_log = true;
        } else if (arg == "--ip-range" && i + 1 < argc) {
            args.ip_range_str = argv[++i];
        } else if (arg == "--oop-range" && i + 1 < argc) {
            args.oop_range_str = argv[++i];
        } else if (arg == "--node-locks" && i + 1 < argc) {
            args.node_locks_str = argv[++i];
        } else if (arg == "--no-strategy-tree") {
            args.emit_strategy_tree = false;
        } else if (arg == "--no-strategy-tree-evs") {
            args.emit_strategy_tree_evs = false;
            args.strategy_tree_ev_mode = "none";
        } else if (arg == "--strategy-tree-evs" && i + 1 < argc) {
            args.strategy_tree_ev_mode = argv[++i];
            if (args.strategy_tree_ev_mode == "none") {
                args.emit_strategy_tree_evs = false;
            } else {
                args.emit_strategy_tree_evs = true;
            }
        } else if (arg == "--postsolve" && i + 1 < argc) {
            args.postsolve = argv[++i];
        } else if (arg == "--fast-postsolve") {
            args.postsolve = "none";
        } else if (arg == "--no-progress") {
            args.no_progress = true;
        } else if (arg == "--flop-pack") {
            args.flop_pack = true;
        } else if (arg == "--serve") {
            args.serve = true;
        } else if (arg == "--parent-pid" && i + 1 < argc) {
            args.parent_pid = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--single-thread-postsolve") {
            args.parallel_postsolve = false;
        } else if (arg == "--parallel-postsolve") {
            args.parallel_postsolve = true;
        } else if (arg == "--postsolve-threads" && i + 1 < argc) {
            int v = std::stoi(argv[++i]);
            args.postsolve_threads = static_cast<uint32_t>(std::max(0, v));
        } else if (arg == "--force-cpu-postsolve") {
            args.force_cpu_postsolve = true;
        } else if (arg == "--gpu-postsolve") {
            args.force_cpu_postsolve = false;
        } else if (arg == "--dcfr-schedule" && i + 1 < argc) {
            args.dcfr_schedule = argv[++i];
        } else if (arg == "--decompose-runouts" && i + 1 < argc) {
            args.decompose_runouts = argv[++i];
        } else if (arg == "--decompose-outer" && i + 1 < argc) {
            args.decompose_outer = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--decompose-inner" && i + 1 < argc) {
            args.decompose_inner = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--decompose-trunk-iters" && i + 1 < argc) {
            args.decompose_trunk_iters = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--decompose-warmstart" && i + 1 < argc) {
            std::string v = argv[++i];
            args.decompose_warmstart = (v == "1" || v == "true" || v == "True") ? 1 : 0;
        } else if (arg == "--rake-rate" && i + 1 < argc) {
            args.rake_rate = std::stof(argv[++i]);
        } else if (arg == "--rake-cap" && i + 1 < argc) {
            args.rake_cap = std::stof(argv[++i]);
            args.rake_cap_set = true;
        } else if (arg == "--rake-nl25") {
            // NL25 standard: 5% capped at 2bb. Caller is expected to use
            // pot/stack in the SAME unit (e.g. 1bb=1 → cap=2.0,
            // 1bb=10 → cap=20, 1bb=100 → cap=200).
            args.rake_rate = 0.05f;
            args.rake_cap  = 2.0f;
            args.rake_cap_set = true;
        } else if (arg == "--host-memory-mb" && i + 1 < argc) {
            args.host_memory_mb = static_cast<uint64_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--gpu-memory-mb" && i + 1 < argc) {
            args.gpu_memory_mb = static_cast<uint64_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--json-memory-mb" && i + 1 < argc) {
            args.json_memory_mb = static_cast<uint64_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--strategy-tree-max-nodes" && i + 1 < argc) {
            args.strategy_tree_max_nodes = static_cast<uint32_t>(std::max(0, std::stoi(argv[++i])));
        } else if (arg == "--backend" && i + 1 < argc) {
            args.backend = argv[++i];
        } else if (arg == "--oop-initiative" && i + 1 < argc) {
            std::string v = argv[++i];
            args.oop_has_initiative = (v == "1" || v == "true" || v == "True") ? 1 : 0;
        } else if (arg == "--allow-donk-bet" && i + 1 < argc) {
            std::string v = argv[++i];
            args.allow_donk_bet = (v == "1" || v == "true" || v == "True") ? 1 : 0;
        } else if (arg == "--flop-sizes" && i + 1 < argc) {
            args.flop_sizes.clear();
            std::string s = argv[++i];
            std::stringstream ss(s); std::string tok;
            while (std::getline(ss, tok, ',')) {
                // 2026-10-06 audit: a bad token used to vanish silently.
                args.flop_sizes.push_back(std::stof(tok));
            }
        } else if (arg == "--turn-sizes" && i + 1 < argc) {
            args.turn_sizes.clear();
            std::string s = argv[++i];
            std::stringstream ss(s); std::string tok;
            while (std::getline(ss, tok, ',')) {
                // 2026-10-06 audit: a bad token used to vanish silently.
                args.turn_sizes.push_back(std::stof(tok));
            }
        } else if (arg == "--river-sizes" && i + 1 < argc) {
            args.river_sizes.clear();
            std::string s = argv[++i];
            std::stringstream ss(s); std::string tok;
            while (std::getline(ss, tok, ',')) {
                // 2026-10-06 audit: a bad token used to vanish silently.
                args.river_sizes.push_back(std::stof(tok));
            }
        } else if (arg == "--iso" && i + 1 < argc) {
            args.iso_mode = argv[++i];
        } else if (arg == "--bet-sizing" && i + 1 < argc) {
            args.bet_sizing_json = argv[++i];
        } else if (arg == "--raise-cap" && i + 1 < argc) {
            args.raise_cap = std::stoi(argv[++i]);
        } else if (arg == "--allin-threshold" && i + 1 < argc) {
            args.allin_threshold_pct = std::stof(argv[++i]);
        } else if (arg == "--gpu-info") {
            args.gpu_info = true;
        } else if (arg == "--benchmark" && i + 1 < argc) {
            args.benchmark = argv[++i];
        } else if (arg == "--estimate-only") {
            args.estimate_only = true;
        } else if (arg == "--time-budget-seconds" && i + 1 < argc) {
            args.time_budget_seconds = std::max(0, std::stoi(argv[++i]));
        } else if (arg == "--cpu-simd" && i + 1 < argc) {
            args.cpu_simd = argv[++i];
        } else if (arg == "--cpu-threads" && i + 1 < argc) {
            int v = std::stoi(argv[++i]);
            args.cpu_threads = static_cast<uint32_t>(std::max(0, v));
        } else if (arg == "--cpu-backend" && i + 1 < argc) {
            args.cpu_backend_kind = argv[++i];
        } else if (arg == "--cpu-persistent-omp" && i + 1 < argc) {
            std::string v = argv[++i];
            args.cpu_persistent_omp = (v == "1" || v == "true" || v == "True") ? 1 : 0;
        } else if (arg == "--cpu-showdown-batch" && i + 1 < argc) {
            std::string v = argv[++i];
            args.cpu_showdown_batch = (v == "1" || v == "true" || v == "True") ? 1 : 0;
        } else if (arg == "--cpu-traversal" && i + 1 < argc) {
            args.cpu_traversal = argv[++i];
        } else if (arg == "--cfr-updates" && i + 1 < argc) {
            args.cfr_updates = argv[++i];
        } else if (arg == "--state-precision" && i + 1 < argc) {
            args.state_precision = argv[++i];
        } else if (arg == "--gpu-kernel" && i + 1 < argc) {
            args.gpu_kernel = argv[++i];
        } else if (arg == "--include-scalar") {
            args.include_scalar = 1;
        } else if (arg == "--benchmark-case" && i + 1 < argc) {
            args.benchmark_case = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            args.benchmark_runs = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--benchmark-threads" && i + 1 < argc) {
            args.benchmark_threads_override = std::max(0, std::stoi(argv[++i]));
        }
    }

    return args;
}

void print_help() {
    std::cerr << R"(
DeepSolver Core Engine — GPU-Accelerated GTO Poker Solver
=========================================================

Usage:
  deepsolver_core.exe --pot <pot_size> --stack <effective_stack> --board <board_cards>
                      [--history <action_history>]
                      [--target <combo>]
                      [--iterations <max_iterations>]
                      [--exploitability <target_pct>]

Arguments:
  --pot <float>            Pot size (required)
  --stack <float>          Effective stack size (required)
  --board <string>         Board cards, e.g. "AsKd7c" (required)
  --history <string>       Action history, e.g. "Check,Bet33" (optional)
  --target <string>        Combo or grid label to analyze at the --history
                           node, e.g. "AhKh" or "AKs" (optional)
  --iterations <int>       Max DCFR iterations (default: 500)
  --exploitability <float> Target exploitability % of pot; the solve stops early
                           once the running-average reaches it (default: 0.5,
                           checked every 50 iters; 0 = run all iterations)
  --exploitability-interval <int>
                           Probe every N iterations and PIN that cadence (the
                           default cadence self-calibrates against probe cost,
                           which overshoots the target by an unbounded margin).
                           Use for reproducible time-to-target measurement.
  --convergence-log        Record every exploitability probe and emit a
                           "convergence" block (probe curve + probe overhead).
                           Off by default; solve output is otherwise unchanged.
  --backend <string>       Execution backend: auto | cpu | gpu (default: auto)
  --postsolve <string>     Reporting pass: full | ev | exploitability | none
  --fast-postsolve         Alias for --postsolve none
  --no-progress            Suppress per-iteration stderr progress (quiet
                           benchmark mode; the logging sits inside the timed
                           loop and depresses short-fixture iteration rates)
  --single-thread-postsolve Disable parallel postsolve passes
  --postsolve-threads <int> CPU postsolve worker cap (0 = auto)
  --force-cpu-postsolve    Skip the GPU postsolve fast path (CPU traversal)
  --gpu-postsolve          Re-enable GPU postsolve (default when supported)
  --no-strategy-tree       Omit the client navigation cache from JSON output
  --flop-pack              Presolve bundles: the strategy tree holds every
                           decision of the root street (no node cap) and the
                           output adds "chance_ranges" - for each line that
                           ends the street, the "ranges" reply of --serve
                           (exact per-combo ranges, pot, stack, initiative)
  --no-strategy-tree-evs   Keep strategy tree but omit per-node EV cache
  --gpu-info               Print detected GPU info and exit
  --benchmark <preset>     Run a fixed scenario for perf tracking, emit benchmark JSON.
                           Presets:
                             narrow   - AsKd7c, AA/KK/QQ/AK only, 100 iter
                             medium_sparse - AsKd7c, 169 combos/player, 100 iter
                             monotone - AsKsQs monotone, full ranges, 20 iter
                             standard — AsKd7c rainbow, full ranges, 100 iter
                             matrix   — sweep (scenario × backend × threads),
                                        emits aggregated JSON. Add --include-scalar
                                        to also benchmark scalar-SIMD variants.
  --estimate-only          Build tree + estimate solve time/memory, emit JSON, exit.
                           Skips precompute_matchups + iterations. Sub-second on most
                           spots — used by the UI to show ETA before committing.
                           With --decompose-runouts auto|on the JSON also carries a
                           "decompose" block (leaves, per-sweep/total seconds, SPR-keyed
                           expected-accuracy band) so the UI can price Exact mode.
  --decompose-runouts <m>  off (default) | auto | on. auto re-solves collapsed/
                           rainbow boards via flop-trunk + per-turn-card subgames
                           (real runout equity); on forces it (debug).
  --decompose-outer <n>    Outer sweeps (leaf value refreshes). Unset = engine default.
  --decompose-inner <n>    Per-subgame CFR iterations per solve. Unset = engine default.
  --decompose-trunk-iters <k>
                           Trunk CFR iterations per sweep (K). Unset = engine default.
  --decompose-warmstart <0|1>
                           Warm-start persistent subgames across sweeps.
                           DEEPSOLVER_DECOMP_* env vars override all four (dev knob).
  --time-budget-seconds <s> Hard wall-clock cap on the iteration phase. Stops at
                           min(iter cap, time budget). 0 = no time cap (default).
                           UI presets: Quick=60, Standard=300, Deep=900.
  --cpu-simd <mode>        SIMD mode for CPU CFR kernels: auto | scalar | avx2.
                           auto (default) picks AVX2 when CPUID + OS support it,
                           else scalar. Use "scalar" for parity tests / debugging.
  --cpu-threads <int>      CPU CFR thread count. 0 = auto (hardware concurrency
                           for levelized; capped at 2 for reference, the only
                           limit the recursive backend can use). Use 1 to force
                           serial. Larger values are honored on levelized via
                           num_threads(...) on each parallel-for.
  --cpu-backend <kind>     CPU CFR variant: levelized | reference.
                           levelized (default, v1.8.0+): BFS-flat traversal,
                             scales linearly to physical cores; production CPU.
                           reference: recursive scratch-arena; kept as parity
                             oracle and CLI-only debug escape hatch.
  --cpu-persistent-omp <0|1>
                           Levelized only. Wraps forward_pass / backward_pass in
                           a single `omp parallel` region per pass instead of
                           one per level. Default 1; use 0 only for A/B profiling.
  --cpu-showdown-batch <0|1>
                           Experimental levelized CPU A/B knob. Default 0.
                           Forces OOP level-0 showdown group batching when 1.
  --cpu-traversal <dfs|level>
                           Levelized only. dfs (default) = one depth-first
                           visit per iteration with reach/value rows on a
                           per-thread stack (bit-identical to the level
                           sweeps, 2.7-3.4x faster on enumerated trees, no
                           N x nc flats); level = the three level sweeps.
                           DEEPSOLVER_CPU_TRAVERSAL=dfs|level overrides.
  --cfr-updates <alternating|simultaneous>
                           alternating (default): the IP traversal runs on the
                           strategies the OOP update just produced (Gauss-
                           Seidel) - ~4.7x fewer iterations to 0.5% on the 3bet
                           anchor; simultaneous: both traversers read the
                           iteration-start strategies (pre-3.2 behaviour).
                           DEEPSOLVER_CFR_UPDATES overrides.
  --state-precision <auto|32|16>
                           CFR state (regrets, strategy sums) in 32-bit floats
                           or 16 bits with one scale per node (half the
                           memory, a small accuracy cost). auto (default): 16
                           bits only when 32 would not fit the memory budget.
                           16 needs the levelized CPU backend's depth-first
                           path (no node locks, a POSTFLOP schedule).
  --gpu-kernel <auto|classic|street>
                           GPU kernel for flops. street compiles its code for
                           the spot (seconds for a new menu or range size, then
                           cached), runs about ten times as fast and keeps
                           16-bit state; it needs the CUDA run-time compiler,
                           exact iso and no node locks. auto (default): street
                           when the spot is large enough to gain from it, or
                           does not fit the old one; classic: always the old one.
  --bet-sizing <json>      Pio-style menus per player and street, e.g.
                           {"oop":{"flop":{"bet":["33%","75%"],"raise":["2.5x"],
                           "donk":[],"allin":true},...},"ip":{...},
                           "raise_cap":3,"allin_threshold":12}
                           "N%" = N percent of the pot (a raise: the raise on top
                           of the call as a share of the pot after calling);
                           "Nx" (raises only) = raise TO N times the bet faced.
                           Overrides --flop/turn/river-sizes.
  --iso <exact|fast>       Suit isomorphism. exact (default): Pio-style - hands
                           are never merged while cards are to come; runouts
                           that mirror each other share one solved child and
                           are mapped back per hand. fast: hands differing only
                           in never-flush suits share one strategy too - fewer
                           lanes on monotone/two-tone flops, but with suited !=
                           offsuit range weights such hands block differently
                           and get one strategy below the turn/river card.
  --target-player <oop|ip> With --target: the hand joins this player's range
                           (weight 0.001 where the range leaves it out) so an
                           out-of-range hand gets a solved strategy.
  --raise-cap <n>          Max raises per street (default 3).
  --allin-threshold <pct>  A bet or raise that leaves less than this share of
                           the pot behind once called is played as all-in
                           (default 12).
  --serve                  After the result, keep the solve in memory and
                           answer one JSON request per stdin line:
                           {"cmd":"node","history":"Check,Bet_75"} (node view;
                           a history ending a street without "#card" names the
                           chance node), {"cmd":"combos","history":...}
                           (only the node's combo strategies, no EVs - cheap),
                           {"cmd":"ranges","history":...}
                           (per-combo ranges for a later-street re-solve),
                           {"cmd":"quit"}. Every reply, and the result itself,
                           is followed by a line @@DEEPSOLVER_END@@.
  --help, -h               Show this help message

Output:
  JSON result to stdout.

Example:
  deepsolver_core.exe --pot 100 --stack 500 --board AsKd7c --target AhKh
)"  << std::endl;
}

// ============================================================================
// Range Parsing: range-string format -> 1326-float weight array
// ============================================================================

/// 2026-10-06 audit: the combos one hand token names — a specific combo
/// ("AhKh"), a grid label ("AKs", "AKo", "AA") or both shapes of a non-pair
/// ("AK"). Ranks are case-insensitive. Empty when the token is not a hand.
std::vector<uint16_t> hand_token_combos(const std::string& raw) {
    std::string t;
    for (char ch : raw) if (ch != ' ' && ch != '\t') t += ch;
    std::vector<uint16_t> out;
    auto upper = [](char c) { return static_cast<char>((c >= 'a' && c <= 'z') ? c - 32 : c); };
    auto is_rank = [&](char c) { return std::string("23456789TJQKA").find(upper(c)) != std::string::npos; };
    auto is_suit = [](char c) { return c == 'c' || c == 'd' || c == 'h' || c == 's'; };
    if (t.size() == 4 && is_rank(t[0]) && is_suit(t[1]) && is_rank(t[2]) && is_suit(t[3])) {
        const std::string a{upper(t[0]), t[1]}, b{upper(t[2]), t[3]};
        const Card c0 = parse_card(a), c1 = parse_card(b);
        if (c0 == c1) return out;   // "AhAh" is not a hand
        out.push_back(Combo(c0, c1).index());
        return out;
    }
    if ((t.size() == 2 || t.size() == 3) && is_rank(t[0]) && is_rank(t[1])) {
        const std::string label{upper(t[0]), upper(t[1])};
        const char shape = (t.size() == 3) ? static_cast<char>(t[2] | 0x20) : 0;   // s / o
        if (t.size() == 3 && shape != 's' && shape != 'o') return out;
        if (label[0] == label[1] && shape != 0) return out;   // "AAs"
        const auto& combos = get_combo_table();
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            const std::string g = combo_to_grid_label(combos[i]);
            const bool same_ranks = g.compare(0, 2, label) == 0 ||
                (g[0] == label[1] && g[1] == label[0]);
            if (!same_ranks) continue;
            if (shape == 0 || (g.size() == 3 && g[2] == shape)) out.push_back(i);
        }
    }
    return out;
}

/// Parse range string, e.g. "AA:1.0,AKs:0.5,A4o:1.0"
/// 2026-10-06 audit: unknown tokens used to be skipped silently ("AK",
/// "AhKh", lowercase, a weight-less "AA") and any weight accepted ("AA:50%"
/// became 50). Now: tokens are hand_token_combos() shapes, the weight is
/// optional (1.0), may be a percentage ("50%"), and must lie in [0, 1];
/// anything else is an error that names the token.
void apply_range_string(const std::string& range_str, std::array<float, NUM_COMBOS>& weights) {
    if (range_str.empty()) return;

    // First, set all weights to 0 (custom range mode)
    weights.fill(0.0f);

    std::istringstream iss(range_str);
    std::string token;
    while (std::getline(iss, token, ',')) {
        size_t start = token.find_first_not_of(" \t");
        size_t end = token.find_last_not_of(" \t");
        if (start == std::string::npos) continue;
        token = token.substr(start, end - start + 1);

        const size_t colon = token.find(':');
        const std::string hand = token.substr(0, colon);
        float freq = 1.0f;
        if (colon != std::string::npos) {
            std::string w = token.substr(colon + 1);
            const bool pct = !w.empty() && w.back() == '%';
            if (pct) w.pop_back();
            char* endp = nullptr;
            const double v = std::strtod(w.c_str(), &endp);
            if (w.empty() || endp == nullptr || *endp != '\0' || !std::isfinite(v)) {
                throw std::invalid_argument("range: bad weight in '" + token + "'");
            }
            freq = static_cast<float>(pct ? v / 100.0 : v);
        }
        if (!(freq >= 0.0f && freq <= 1.0f)) {
            throw std::invalid_argument("range: weight outside [0, 1] in '" + token + "'");
        }
        const std::vector<uint16_t> combos = hand_token_combos(hand);
        if (combos.empty()) {
            throw std::invalid_argument("range: unknown hand '" + hand + "'");
        }
        for (uint16_t idx : combos) weights[idx] = freq;
    }
}

/// Parse node locks from JSON.
/// Format: [{"history":"Check,Bet_33","combo":"Ad4s","strategy":[0,1,0,0]}, ...]
/// 2026-10-06 audit: a real JSON reader (the old substring scanner read an
/// empty history — the ROOT — when the JSON had a space after a colon, and
/// silently dropped locks it could not read). `combo` may be a specific combo
/// or a grid label (every combo of it). The strategy must be finite,
/// non-negative with a positive sum; it is normalized here. Its length is
/// checked against the node when the lock is resolved.
std::vector<NodeLockEntry> parse_node_locks(const std::string& json_str) {
    std::vector<NodeLockEntry> locks;
    if (json_str.empty()) return locks;
    const json::Value root = json::parse(json_str);
    if (!root.is_array()) {
        throw std::invalid_argument("--node-locks must be a JSON array of "
                                    "{history, combo, strategy} objects");
    }
    for (std::size_t k = 0; k < root.array.size(); ++k) {
        const json::Value& o = root.array[k];
        auto bad = [&](const std::string& why) {
            throw std::invalid_argument("--node-locks entry " + std::to_string(k) + ": " + why);
        };
        if (!o.is_object()) bad("not an object");
        const json::Value* h = o.find("history");
        const json::Value* c = o.find("combo");
        const json::Value* st = o.find("strategy");
        if (h != nullptr && !h->is_string()) bad("history must be a string");
        if (c == nullptr || !c->is_string()) bad("missing combo");
        if (st == nullptr || !st->is_array() || st->array.empty()) bad("missing strategy");
        std::vector<float> strategy;
        double sum = 0.0;
        for (const auto& x : st->array) {
            if (!x.is_number() || !std::isfinite(x.number) || x.number < 0.0) {
                bad("strategy values must be finite and >= 0");
            }
            strategy.push_back(static_cast<float>(x.number));
            sum += x.number;
        }
        if (!(sum > 0.0)) bad("strategy must have a positive sum");
        for (float& v : strategy) v = static_cast<float>(v / sum);
        const std::vector<uint16_t> combos = hand_token_combos(c->string);
        if (combos.empty()) bad("unknown combo '" + c->string + "'");
        for (uint16_t idx : combos) {
            NodeLockEntry entry;
            entry.history = (h != nullptr) ? h->string : std::string();
            entry.combo_idx = idx;
            entry.combo_str = get_combo_table()[idx].to_string();
            entry.strategy = strategy;
            locks.push_back(std::move(entry));
        }
    }
    return locks;
}

// ============================================================================
// Bet sizing (2026-10-06, Pio-style custom menus)
// ============================================================================

/// One size token: "33" / "33%" / "33.3%" (percent of the pot) or, in a raise
/// menu, "2.5x" (raise TO 2.5 times the opponent's street wager). JSON numbers
/// are percentages too.
BetSize parse_size_token(const json::Value& v, bool raise_menu, const std::string& where) {
    std::string t;
    if (v.is_number()) {
        std::ostringstream oss;
        oss << v.number;
        t = oss.str();
    } else if (v.is_string()) {
        for (char ch : v.string) if (ch != ' ' && ch != '\t') t += ch;
    } else {
        throw std::invalid_argument(where + ": sizes must be strings like \"75%\" or \"2.5x\"");
    }
    const std::string shown = v.is_string() ? v.string : t;
    BetSize b;
    const bool mult = !t.empty() && (t.back() == 'x' || t.back() == 'X');
    if (mult || (!t.empty() && t.back() == '%')) t.pop_back();
    char* endp = nullptr;
    const double num = std::strtod(t.c_str(), &endp);
    if (t.empty() || endp == nullptr || *endp != '\0' || !std::isfinite(num)) {
        throw std::invalid_argument(where + ": bad size '" + shown + "'");
    }
    if (mult) {
        if (!raise_menu) {
            throw std::invalid_argument(where + ": an \"x\" size only applies to raises");
        }
        if (!(num > 1.0 && num <= 100.0)) {
            throw std::invalid_argument(where + ": a raise multiple must be in (1, 100]");
        }
        b.kind = BetSize::Kind::Multiplier;
        b.value = static_cast<float>(num);
    } else {
        if (!(num > 0.0 && num <= 1000.0)) {
            throw std::invalid_argument(where + ": a pot percentage must be in (0, 1000]");
        }
        b.kind = BetSize::Kind::PotFraction;
        b.value = static_cast<float>(num / 100.0);
    }
    return b;
}

std::vector<BetSize> parse_size_menu(const json::Value* v, bool raise_menu,
                                     const std::string& where) {
    std::vector<BetSize> out;
    if (v == nullptr || v->kind == json::Value::Kind::Null) return out;
    if (!v->is_array()) throw std::invalid_argument(where + " must be an array");
    if (v->array.size() > kMaxSizesPerMenu) {
        throw std::invalid_argument(where + ": at most " +
                                    std::to_string(kMaxSizesPerMenu) + " sizes");
    }
    for (const auto& item : v->array) out.push_back(parse_size_token(item, raise_menu, where));
    return out;
}

/// --bet-sizing JSON:
///   {"oop": {"flop": {"bet": [...], "raise": [...], "donk": [...], "allin": true},
///            "turn": {...}, "river": {...}},
///    "ip":  {"flop": {"bet": [...], "raise": [...], "allin": true}, ...},
///    "raise_cap": 3, "allin_threshold": 12}
/// allin_threshold is a percentage: a bet or raise that would leave less
/// than that share of the pot behind once called is played as all-in.
void apply_bet_sizing_json(const std::string& text, SolverConfig& cfg) {
    const json::Value root = json::parse(text);
    if (!root.is_object()) throw std::invalid_argument("--bet-sizing must be a JSON object");
    static const char* kPlayers[2] = {"oop", "ip"};
    static const char* kStreets[3] = {"flop", "turn", "river"};
    cfg.bet_sizing.custom = true;
    for (int p = 0; p < 2; ++p) {
        const json::Value* pv = root.find(kPlayers[p]);
        for (int st = 0; st < 3; ++st) {
            StreetSizing menu;
            const json::Value* sv = (pv != nullptr) ? pv->find(kStreets[st]) : nullptr;
            const std::string where = std::string("--bet-sizing ") + kPlayers[p] + "." + kStreets[st];
            if (sv != nullptr) {
                if (!sv->is_object()) throw std::invalid_argument(where + " must be an object");
                menu.bet   = parse_size_menu(sv->find("bet"),   false, where + ".bet");
                menu.raise = parse_size_menu(sv->find("raise"), true,  where + ".raise");
                menu.donk  = parse_size_menu(sv->find("donk"),  false, where + ".donk");
                if (p == 1 && !menu.donk.empty()) {
                    throw std::invalid_argument(where + ".donk: only OOP has donk bets");
                }
                if (const json::Value* a = sv->find("allin")) {
                    if (!a->is_bool()) throw std::invalid_argument(where + ".allin must be true/false");
                    menu.allin = a->boolean;
                }
            }
            cfg.bet_sizing.player[p][st] = std::move(menu);
        }
    }
    if (const json::Value* rc = root.find("raise_cap")) {
        if (!rc->is_number() || rc->number < 0 || rc->number > 10 ||
            rc->number != static_cast<double>(static_cast<int>(rc->number))) {
            throw std::invalid_argument("--bet-sizing raise_cap must be an integer in [0, 10]");
        }
        cfg.raise_cap = static_cast<int>(rc->number);
    }
    if (const json::Value* th = root.find("allin_threshold")) {
        if (!th->is_number() || !(th->number >= 0.0 && th->number <= 100.0)) {
            throw std::invalid_argument("--bet-sizing allin_threshold must be a percentage in [0, 100]");
        }
        cfg.allin_threshold = static_cast<float>(th->number / 100.0);
    }
}

/// Legacy per-street size lists (--flop-sizes etc., pot fractions).
void validate_legacy_sizes(const std::vector<float>& sizes, const char* flag) {
    if (sizes.size() > kMaxSizesPerMenu) {
        throw std::invalid_argument(std::string(flag) + ": at most " +
                                    std::to_string(kMaxSizesPerMenu) + " sizes");
    }
    for (float f : sizes) {
        if (!(std::isfinite(f) && f > 0.0f && f <= 10.0f)) {
            throw std::invalid_argument(std::string(flag) +
                                        ": sizes are pot fractions in (0, 10]");
        }
    }
}

// ============================================================================
// JSON Output
// ============================================================================

std::string escape_json(const std::string& s) {
    std::string result;
    result.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                // 2026-10-06 audit: other control characters are not legal
                // inside a JSON string either.
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    result += buf;
                } else {
                    result += c;
                }
                break;
        }
    }
    return result;
}

const char* json_bool(bool value) {
    return value ? "true" : "false";
}

// JSON has no inf/nan tokens — a single non-finite float invalidates the
// whole response and wastes an otherwise-successful solve (seen once in a
// bulk run: `"98s":inf` inside a combo_evs map, GPU run-to-run noise).
// Sources guard their divisions; this is the emit-boundary backstop for
// every solver-derived float.
double jsafe(double v) {
    return std::isfinite(v) ? v : 0.0;
}

// Roadmap ④: one resolver for the decomposition iteration budget, shared by
// the solve route and the --estimate-only pre-flight so the ETA prices
// exactly the run the user would get. Precedence: engine dev defaults →
// CLI presets (--decompose-*) → DEEPSOLVER_DECOMP_* env (dev override wins).
deepsolver::DecompositionOptions resolve_decomposition_options(const CLIArgs& args) {
    deepsolver::DecompositionOptions o;
    // Dev defaults, unchanged from the pre-preset era (keeps the existing
    // test surface byte-identical when no flag/env is present).
    o.outer_iterations = 20;
    o.inner_iterations = 120;

    if (args.decompose_outer > 0)       o.outer_iterations = args.decompose_outer;
    if (args.decompose_inner > 0)       o.inner_iterations = args.decompose_inner;
    if (args.decompose_trunk_iters > 0) o.trunk_iterations_per_sweep = args.decompose_trunk_iters;
    if (args.decompose_warmstart >= 0)  o.warm_start_subgames = (args.decompose_warmstart != 0);

    if (const char* e = std::getenv("DEEPSOLVER_DECOMP_OUTER")) o.outer_iterations = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("DEEPSOLVER_DECOMP_INNER")) o.inner_iterations = std::max(1, std::atoi(e));
    if (const char* e = std::getenv("DEEPSOLVER_DECOMP_WARMSTART"))
        o.warm_start_subgames = (std::atoi(e) != 0);
    if (const char* e = std::getenv("DEEPSOLVER_DECOMP_TRUNK_ITERS"))
        o.trunk_iterations_per_sweep = std::max(1, std::atoi(e));
    return o;
}

void write_cpu_diagnostics_json(
    std::ostream& out,
    const CpuBackendDiagnostics& d,
    const std::string& indent) {
    const std::ios::fmtflags old_flags = out.flags();
    const std::streamsize old_precision = out.precision();
    const std::string inner = indent + "  ";

    out << std::fixed << std::setprecision(4);
    out << indent << "{\n";
    out << inner << "\"available\": " << json_bool(d.available) << ",\n";
    out << inner << "\"canonical_combos\": " << d.canonical_combos << ",\n";
    out << inner << "\"oop_active_count\": " << d.oop_active_count << ",\n";
    out << inner << "\"ip_active_count\": " << d.ip_active_count << ",\n";
    out << inner << "\"oop_active_density\": " << d.oop_active_density << ",\n";
    out << inner << "\"ip_active_density\": " << d.ip_active_density << ",\n";
    out << inner << "\"oop_active_run_count\": "
        << d.oop_active_run_count << ",\n";
    out << inner << "\"ip_active_run_count\": "
        << d.ip_active_run_count << ",\n";
    out << inner << "\"oop_active_block_count\": "
        << d.oop_active_block_count << ",\n";
    out << inner << "\"ip_active_block_count\": "
        << d.ip_active_block_count << ",\n";
    out << inner << "\"oop_active_block_span\": "
        << d.oop_active_block_span << ",\n";
    out << inner << "\"ip_active_block_span\": "
        << d.ip_active_block_span << ",\n";
    out << inner << "\"oop_avg_run_length\": "
        << d.oop_avg_run_length << ",\n";
    out << inner << "\"ip_avg_run_length\": "
        << d.ip_avg_run_length << ",\n";
    out << inner << "\"oop_terminal_active_list\": "
        << json_bool(d.oop_terminal_active_list) << ",\n";
    out << inner << "\"ip_terminal_active_list\": "
        << json_bool(d.ip_terminal_active_list) << ",\n";
    out << inner << "\"oop_active_runs\": "
        << json_bool(d.oop_active_runs) << ",\n";
    out << inner << "\"ip_active_runs\": "
        << json_bool(d.ip_active_runs) << ",\n";
    out << inner << "\"oop_active_blocks\": "
        << json_bool(d.oop_active_blocks) << ",\n";
    out << inner << "\"ip_active_blocks\": "
        << json_bool(d.ip_active_blocks) << ",\n";
    out << inner << "\"oop_sparse_traversal\": "
        << json_bool(d.oop_sparse_traversal) << ",\n";
    out << inner << "\"ip_sparse_traversal\": "
        << json_bool(d.ip_sparse_traversal) << ",\n";
    out << inner << "\"oop_block_strategy\": "
        << json_bool(d.oop_block_strategy) << ",\n";
    out << inner << "\"ip_block_strategy\": "
        << json_bool(d.ip_block_strategy) << ",\n";
    out << inner << "\"oop_block_strategy_sum\": "
        << json_bool(d.oop_block_strategy_sum) << ",\n";
    out << inner << "\"ip_block_strategy_sum\": "
        << json_bool(d.ip_block_strategy_sum) << ",\n";
    out << inner << "\"oop_block_traversal\": "
        << json_bool(d.oop_block_traversal) << ",\n";
    out << inner << "\"ip_block_traversal\": "
        << json_bool(d.ip_block_traversal) << ",\n";
    out << inner << "\"oop_terminal_active2\": "
        << json_bool(d.oop_terminal_active2) << ",\n";
    out << inner << "\"ip_terminal_active2\": "
        << json_bool(d.ip_terminal_active2) << ",\n";
    out << inner << "\"ip_terminal_output_skip\": "
        << json_bool(d.ip_terminal_output_skip) << ",\n";
    out << inner << "\"oop_sparse_opp_reach_build\": "
        << json_bool(d.oop_sparse_opp_reach_build) << ",\n";
    out << inner << "\"ip_sparse_opp_reach_build\": "
        << json_bool(d.ip_sparse_opp_reach_build) << ",\n";
    out << inner << "\"fold_blocker_shortcut\": "
        << json_bool(d.fold_blocker_shortcut) << ",\n";
    out << inner << "\"fold_blocker_precomputed\": "
        << json_bool(d.fold_blocker_precomputed) << ",\n";
    out << inner << "\"showdown_rank_blocker_shortcut\": "
        << json_bool(d.showdown_rank_blocker_shortcut) << ",\n";
    out << inner << "\"showdown_signed_coeff_shortcut\": "
        << json_bool(d.showdown_signed_coeff_shortcut) << ",\n";
    out << inner << "\"sparse_terminal_no_full_clear_enabled\": "
        << json_bool(d.sparse_terminal_no_full_clear_enabled) << ",\n";
    out << inner << "\"matchup_category\": {\n";
    out << inner << "  \"tables\": "
        << d.matchup_category_table_count << ",\n";
    out << inner << "  \"rows\": "
        << d.matchup_category_rows << ",\n";
    out << inner << "  \"cells\": "
        << d.matchup_category_cells << ",\n";
    out << inner << "  \"invalid_cells\": "
        << d.matchup_category_invalid_cells << ",\n";
    out << inner << "  \"win_cells\": "
        << d.matchup_category_win_cells << ",\n";
    out << inner << "  \"lose_cells\": "
        << d.matchup_category_lose_cells << ",\n";
    out << inner << "  \"tie_cells\": "
        << d.matchup_category_tie_cells << ",\n";
    out << inner << "  \"zero_rake_payoff_cells\": "
        << d.matchup_zero_rake_payoff_cells << ",\n";
    out << inner << "  \"invalid_density\": "
        << d.matchup_category_invalid_density << ",\n";
    out << inner << "  \"win_density\": "
        << d.matchup_category_win_density << ",\n";
    out << inner << "  \"lose_density\": "
        << d.matchup_category_lose_density << ",\n";
    out << inner << "  \"tie_density\": "
        << d.matchup_category_tie_density << ",\n";
    out << inner << "  \"zero_rake_payoff_density\": "
        << d.matchup_zero_rake_payoff_density << ",\n";
    out << inner << "  \"row_payoff_nonzero_min\": "
        << d.matchup_payoff_row_nonzero_min << ",\n";
    out << inner << "  \"row_payoff_nonzero_p50\": "
        << d.matchup_payoff_row_nonzero_p50 << ",\n";
    out << inner << "  \"row_payoff_nonzero_p95\": "
        << d.matchup_payoff_row_nonzero_p95 << ",\n";
    out << inner << "  \"row_payoff_nonzero_max\": "
        << d.matchup_payoff_row_nonzero_max << ",\n";
    out << inner << "  \"row_payoff_nonzero_avg\": "
        << d.matchup_payoff_row_nonzero_avg << ",\n";
    out << inner << "  \"row_payoff_density_avg\": "
        << d.matchup_payoff_row_density_avg << "\n";
    out << inner << "}\n";
    out << indent << "}";

    out.flags(old_flags);
    out.precision(old_precision);
}

// ============================================================================
// Node views (2026-10-06, engine-driven navigation)
// ============================================================================

constexpr const char* kServeEnd = "@@DEEPSOLVER_END@@";

std::string card_name(uint8_t c) {
    static const char RANK_CH[] = "23456789TJQKA";
    static const char SUIT_CH[] = "cdhs";
    std::string s;
    s += RANK_CH[c / 4];
    s += SUIT_CH[c % 4];
    return s;
}

const char* node_kind_name(NodeType t) {
    switch (t) {
        case NodeType::PLAYER_OOP:
        case NodeType::PLAYER_IP: return "player";
        case NodeType::CHANCE:    return "chance";
        default:                  return "terminal";
    }
}

const char* action_type_name(ActionType t) {
    switch (t) {
        case ActionType::FOLD:  return "fold";
        case ActionType::CHECK: return "check";
        case ActionType::CALL:  return "call";
        case ActionType::BET:   return "bet";
        case ActionType::RAISE: return "raise";
        default:                return "allin";
    }
}

/// The NodeInfo members as JSON fields (no surrounding braces).
void write_node_info_fields(std::ostream& json, const deepsolver::Solver::NodeInfo& info) {
    const auto old_flags = json.flags();
    const auto old_prec = json.precision();
    json << std::fixed << std::setprecision(2);
    json << "\"kind\":\"" << node_kind_name(info.type) << "\""
         << ",\"street\":" << static_cast<int>(info.street)
         << ",\"pot\":" << jsafe(info.pot)
         << ",\"stack_oop\":" << jsafe(info.stack_oop)
         << ",\"stack_ip\":" << jsafe(info.stack_ip)
         << ",\"to_call\":" << jsafe(info.to_call);
    json << ",\"board\":[";
    for (size_t i = 0; i < info.board.size(); ++i) {
        json << (i ? "," : "") << "\"" << card_name(info.board[i]) << "\"";
    }
    json << "]";
    if (info.type == NodeType::TERMINAL) {
        const char* t = info.terminal == TerminalType::FOLD_OOP ? "fold_oop"
                      : info.terminal == TerminalType::FOLD_IP  ? "fold_ip" : "showdown";
        json << ",\"terminal\":\"" << t << "\"";
    }
    json << ",\"actions\":[";
    for (size_t i = 0; i < info.actions.size(); ++i) {
        const auto& a = info.actions[i];
        json << (i ? "," : "") << "{\"label\":\"" << escape_json(a.label)
             << "\",\"type\":\"" << action_type_name(a.type)
             << "\",\"amount\":" << jsafe(a.amount)
             << ",\"raise_to\":" << jsafe(a.raise_to)
             << ",\"next\":\"" << node_kind_name(a.next) << "\"}";
    }
    json << "],\"runouts\":[";
    for (size_t i = 0; i < info.runouts.size(); ++i) {
        json << (i ? "," : "") << "{\"card\":\"" << card_name(info.runouts[i].card)
             << "\",\"weight\":" << static_cast<int>(info.runouts[i].weight) << "}";
    }
    json << "]";
    json.flags(old_flags);
    json.precision(old_prec);
}

using SuitPerm = deepsolver::Solver::SuitPerm;

bool is_identity(const SuitPerm& p) {
    return p[0] == 0 && p[1] == 1 && p[2] == 2 && p[3] == 3;
}

/// A specific-combo key ("AhKs": higher rank first, then higher suit) seen
/// through `p`; grid labels ("AKs") come back unchanged.
std::string permute_combo_key(const std::string& key, const SuitPerm& p) {
    if (key.size() != 4) return key;
    try {
        Card c0 = permute_card(parse_card(key.substr(0, 2)), p);
        Card c1 = permute_card(parse_card(key.substr(2, 2)), p);
        if (card_rank(c1) > card_rank(c0) ||
            (card_rank(c1) == card_rank(c0) && card_suit(c1) > card_suit(c0))) {
            std::swap(c0, c1);
        }
        return card_name(c0) + card_name(c1);
    } catch (const std::invalid_argument&) {
        return key;
    }
}

/// The node's cards seen through `p` (navigate_to_node's view).
void permute_node_info(deepsolver::Solver::NodeInfo& info, const SuitPerm& p) {
    for (auto& c : info.board) c = permute_card(c, p);
    std::sort(info.board.begin(), info.board.end());
    for (auto& r : info.runouts) r.card = permute_card(r.card, p);
    std::sort(info.runouts.begin(), info.runouts.end(),
              [](const auto& a, const auto& b) { return a.card < b.card; });
}

/// `"combo_strategies":{...}` of a player node: grid labels AND specific
/// combos (the per-variant panel), keys seen through `view`.
void write_combo_strategies(std::ostringstream& json, const deepsolver::Solver& solver,
                            uint32_t node, const SuitPerm& view) {
    const bool relabel = !is_identity(view);
    json << "\"combo_strategies\":{";
    const auto cs = solver.extract_combo_strategies_at(node);
    for (size_t i = 0; i < cs.size(); ++i) {
        const std::string key = relabel ? permute_combo_key(cs[i].first, view) : cs[i].first;
        json << (i ? "," : "") << "\"" << escape_json(key) << "\":{";
        for (size_t j = 0; j < cs[i].second.size(); ++j) {
            json << (j ? "," : "") << "\"" << escape_json(cs[i].second[j].first)
                 << "\":" << jsafe(cs[i].second[j].second);
        }
        json << "}";
    }
    json << "}";
}

/// --serve `combos`: only the node's combo strategies. The strategy-tree
/// cache keeps grid labels only, and a full `node` reply also walks the
/// subtree for EVs (seconds at a big flop root) - this is the cheap way to
/// fill the per-variant panel of a cached node.
std::string combos_json(const deepsolver::Solver& solver, uint32_t node,
                        const SuitPerm& view) {
    std::ostringstream json;
    json << "{\"status\":\"ok\"," << std::fixed << std::setprecision(4);
    write_combo_strategies(json, solver, node, view);
    json << "}";
    return json.str();
}

/// --serve: everything the UI shows for one node.
std::string node_view_json(const deepsolver::Solver& solver, uint32_t node,
                           const std::string& history, const SuitPerm& view) {
    const bool relabel = !is_identity(view);
    std::ostringstream json;
    json << "{\"status\":\"ok\",\"history\":\"" << escape_json(history) << "\",";
    auto info = solver.node_info(node);
    if (relabel) permute_node_info(info, view);
    write_node_info_fields(json, info);
    if (info.type == NodeType::PLAYER_OOP || info.type == NodeType::PLAYER_IP) {
        json << ",\"acting\":\"" << solver.acting_player_at(node) << "\"";
        json << std::fixed << std::setprecision(1);
        json << ",\"global_strategy\":{";
        const auto gs = solver.extract_global_strategy_at(node);
        for (size_t i = 0; i < gs.size(); ++i) {
            json << (i ? "," : "") << "\"" << escape_json(gs[i].first) << "\":\""
                 << jsafe(gs[i].second) << "%\"";
        }
        json << "}" << std::setprecision(4) << ",";
        write_combo_strategies(json, solver, node, view);
        const auto opp = solver.extract_opponent_range_at(node);
        json << ",\"opponent_side\":\"" << opp.opponent << "\",\"opponent_range\":{";
        for (size_t i = 0; i < opp.labels.size(); ++i) {
            json << (i ? "," : "") << "\"" << escape_json(opp.labels[i].first) << "\":"
                 << jsafe(opp.labels[i].second);
        }
        json << "}" << std::setprecision(2);
        json << ",\"combo_evs\":{";
        const auto evs = solver.node_combo_evs(node);
        for (size_t i = 0; i < evs.size(); ++i) {
            json << (i ? "," : "") << "\"" << escape_json(evs[i].first) << "\":"
                 << jsafe(evs[i].second);
        }
        json << "}";
    }
    json << "}";
    return json.str();
}

/// --serve: the per-combo ranges at a node plus what a later-street
/// re-solve from there needs (board, pot, stack, initiative).
std::string ranges_json(const deepsolver::Solver& solver, uint32_t node,
                        const SuitPerm& view) {
    auto info = solver.node_info(node);
    auto ranges = solver.combo_ranges_at(node);
    const auto& combos = get_combo_table();
    if (!is_identity(view)) {
        permute_node_info(info, view);
        for (auto& r : ranges) {
            std::array<float, NUM_COMBOS> moved{};
            for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
                const uint16_t j = Combo(permute_card(combos[i].cards[0], view),
                                         permute_card(combos[i].cards[1], view)).index();
                moved[j] = r[i];
            }
            r = moved;
        }
    }
    std::ostringstream json;
    json << "{\"status\":\"ok\",\"pot\":" << std::fixed << std::setprecision(4)
         << jsafe(info.pot) << ",\"stack\":" << jsafe(std::min(info.stack_oop, info.stack_ip))
         << ",\"board\":\"";
    for (uint8_t c : info.board) json << card_name(c);
    // OOP's next-street lead is a donk bet when IP was this street's last
    // aggressor; that is what --oop-initiative 0 means at a new root.
    json << "\",\"oop_has_initiative\":"
         << (solver.street_aggressor_at(node) == 1 ? "false" : "true");
    json << std::defaultfloat << std::setprecision(6);
    for (int p = 0; p < 2; ++p) {
        json << (p == 0 ? ",\"oop\":\"" : ",\"ip\":\"");
        bool first = true;
        for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
            if (!(ranges[p][i] > 0.0f)) continue;
            json << (first ? "" : ",") << combos[i].to_string() << ":" << ranges[p][i];
            first = false;
        }
        json << "\"";
    }
    json << "}";
    return json.str();
}

/// --serve request loop. One JSON request per line; malformed requests get
/// an error reply, never end the session.
void serve_loop(const deepsolver::Solver& solver) {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::string reply;
        try {
            const json::Value req = json::parse(line);
            const json::Value* cmd = req.find("cmd");
            const std::string c = (cmd != nullptr && cmd->is_string()) ? cmd->string : "";
            if (c == "quit") break;
            const json::Value* h = req.find("history");
            const std::string history = (h != nullptr && h->is_string()) ? h->string : "";
            SuitPerm view;
            const uint32_t node = solver.navigate_to_node(history, /*stop_at_final_chance=*/true, &view);
            if (node == deepsolver::Solver::kInvalidNode) {
                throw std::invalid_argument("history '" + history + "' is not a node of this tree");
            }
            if (c == "node") {
                reply = node_view_json(solver, node, history, view);
            } else if (c == "combos") {
                reply = combos_json(solver, node, view);
            } else if (c == "ranges") {
                reply = ranges_json(solver, node, view);
            } else {
                throw std::invalid_argument("unknown cmd '" + c + "'");
            }
        } catch (const std::exception& e) {
            reply = std::string("{\"status\":\"error\",\"message\":\"") +
                    escape_json(e.what()) + "\"}";
        }
        std::cout << reply << "\n" << kServeEnd << "\n" << std::flush;
    }
}

std::string result_to_json(
    const SolverResult& result, const CLIArgs& args,
    const std::string& backend_name,
    const std::map<std::string, deepsolver::Solver::StrategyTreeEntry>*
        strategy_tree = nullptr,
    const deepsolver::Solver::NodeInfo* node_info = nullptr) {
    (void)args;
    std::ostringstream json;
    json << std::fixed << std::setprecision(2);

    json << "{\n";
    json << "  \"status\": \"success\",\n";
    // Bumped to 2 when phase_backward_* keys gained the _cpu_ms suffix and
    // the measured-memory block landed (2026-07). Consumers should key on
    // this instead of sniffing field names.
    json << "  \"schema_version\": 2,\n";
    json << "  \"tree_mode\": \"" << escape_json(result.resources.tree_mode) << "\",\n";
    json << "  \"backend\": \"" << escape_json(backend_name) << "\",\n";
    json << "  \"postsolve_mode\": \"" << escape_json(args.postsolve) << "\",\n";
    json << "  \"parallel_postsolve\": "
         << (args.parallel_postsolve ? "true" : "false") << ",\n";
    json << "  \"postsolve_threads_requested\": " << args.postsolve_threads << ",\n";
    json << "  \"force_cpu_postsolve\": "
         << (args.force_cpu_postsolve ? "true" : "false") << ",\n";
    json << "  \"dcfr_schedule\": \"" << escape_json(args.dcfr_schedule) << "\",\n";
    json << "  \"decompose_runouts\": \"" << escape_json(args.decompose_runouts) << "\",\n";
    json << "  \"isomorphism\": \"" << escape_json(args.iso_mode) << "\",\n";
    json << "  \"rake_rate\": " << args.rake_rate << ",\n";
    json << "  \"rake_cap\": " << args.rake_cap << ",\n";
    json << "  \"iterations_run\": " << result.iterations_run << ",\n";
    json << "  \"exploitability_pct\": " << jsafe(result.exploitability_pct) << ",\n";
    // v1.3.0: which stop condition fired ("iter_cap" / "time_budget").
    json << "  \"early_stop_reason\": \"" << escape_json(result.early_stop_reason) << "\",\n";
    json << "  \"combo_evs_computed\": "
         << (result.combo_evs_computed ? "true" : "false") << ",\n";
    json << "  \"exploitability_computed\": "
         << (result.exploitability_computed ? "true" : "false") << ",\n";
    // Loud warning: flop runout collapsed to the stale-equity fallback, so
    // turn/river equity is approximated. UI surfaces this so the solve isn't
    // trusted as exact on later streets.
    json << "  \"runout_approximated\": "
         << (result.runout_approximated ? "true" : "false") << ",\n";
    // T0/0b: the exploitability curve, emitted only under --convergence-log so
    // that a default solve's JSON is byte-identical to previous builds (the
    // bit-exact A/B in ROADMAP §5 is the method this project verifies with).
    // One solve to the tightest target yields time-to-accuracy for every looser
    // threshold, which is how PioSOLVER's own benchmarks are quoted.
    if (args.convergence_log) {
        // 4 decimals, not the file-wide 2: a 0.05%-of-pot target rounds to
        // "0.05" at 2 dp, so the crossing points the harness reads off this
        // curve would quantize away exactly where they matter most.
        json << std::setprecision(4);
        json << "  \"convergence\": {\n";
        json << "    \"probe_overhead_ms\": "
             << jsafe(result.exploit_probe_overhead_ms) << ",\n";
        json << "    \"probe_interval\": "
             << (args.exploitability_interval > 0
                     ? args.exploitability_interval : 0) << ",\n";
        json << "    \"probes\": [";
        for (std::size_t i = 0; i < result.convergence.size(); ++i) {
            const auto& p = result.convergence[i];
            json << (i ? ",\n      " : "\n      ")
                 << "{\"iteration\": " << p.iteration
                 << ", \"exploitability_pct\": " << jsafe(p.exploitability_pct)
                 << ", \"elapsed_ms\": " << jsafe(p.elapsed_ms)
                 << ", \"probe_ms\": " << jsafe(p.probe_ms) << "}";
        }
        json << (result.convergence.empty() ? "]\n" : "\n    ]\n");
        json << "  },\n";
        json << std::setprecision(2);
    }
    json << "  \"timing\": {\n";
    json << std::setprecision(3);
    json << "    \"tree_build_ms\": " << result.timing.tree_build_ms << ",\n";
    json << "    \"isomorphism_ms\": " << result.timing.isomorphism_ms << ",\n";
    json << "    \"precompute_matchups_ms\": " << result.timing.precompute_matchups_ms << ",\n";
    json << "    \"reach_init_ms\": " << result.timing.reach_init_ms << ",\n";
    json << "    \"node_locks_ms\": " << result.timing.node_locks_ms << ",\n";
    json << "    \"backend_prepare_ms\": " << result.timing.backend_prepare_ms << ",\n";
    json << "    \"iterations_ms\": " << result.timing.iterations_ms << ",\n";
    json << "    \"phase_compute_strategy_ms\": "
         << result.timing.phase_compute_strategy_ms << ",\n";
    json << "    \"phase_apply_discount_ms\": "
         << result.timing.phase_apply_discount_ms << ",\n";
    json << "    \"phase_forward_pass_ms\": "
         << result.timing.phase_forward_pass_ms << ",\n";
    json << "    \"phase_backward_pass_oop_ms\": "
         << result.timing.phase_backward_pass_oop_ms << ",\n";
    json << "    \"phase_backward_pass_ip_ms\": "
         << result.timing.phase_backward_pass_ip_ms << ",\n";
    // _cpu_ms: CPU-time summed across worker threads, NOT wall time — can
    // exceed iterations_ms on multi-threaded solves.
    json << "    \"phase_backward_showdown_cpu_ms\": "
         << result.timing.phase_backward_showdown_cpu_ms << ",\n";
    json << "    \"phase_backward_fold_cpu_ms\": "
         << result.timing.phase_backward_fold_cpu_ms << ",\n";
    json << "    \"finalize_ms\": " << result.timing.finalize_ms << ",\n";
    json << "    \"combo_evs_ms\": " << result.timing.combo_evs_ms << ",\n";
    json << "    \"exploitability_ms\": " << result.timing.exploitability_ms << ",\n";
    json << "    \"postsolve_ms\": " << result.timing.postsolve_ms << ",\n";
    json << "    \"total_ms\": " << result.timing.total_ms << ",\n";
    json << "    \"tree_nodes\": " << result.timing.tree_nodes << ",\n";
    json << "    \"tree_edges\": " << result.timing.tree_edges << ",\n";
    json << "    \"matchup_tables\": " << result.timing.matchup_tables << ",\n";
    json << "    \"postsolve_threads\": " << result.timing.postsolve_threads << "\n";
    json << "  },\n";
    json << std::setprecision(2);

    json << "  \"cpu_diagnostics\": ";
    write_cpu_diagnostics_json(json, result.cpu_diagnostics, "  ");
    json << ",\n";

    // Sprint 1 (market-beating plan): per-solve resource estimate. Lets the
    // UI / benchmark show "this run was 12 MB host, 4 MB JSON, tree truncated
    // at 2000 nodes, fell back to CPU because of …" without re-running.
    {
        const auto& r = result.resources;
        json << "  \"resources\": {\n";
        json << "    \"canonical_combos\": " << r.canonical_combos << ",\n";
        json << "    \"live_combos\": " << r.live_combos << ",\n";
        json << "    \"tree_nodes\": " << r.tree_nodes << ",\n";
        json << "    \"player_nodes\": " << r.player_nodes << ",\n";
        json << "    \"matchup_equity_tables\": " << r.matchup_equity_tables << ",\n";
        json << "    \"estimated_matchup_bytes\": " << r.estimated_matchup_bytes << ",\n";
        json << "    \"estimated_cpu_state_bytes\": " << r.estimated_cpu_state_bytes << ",\n";
        json << "    \"estimated_gpu_state_bytes\": " << r.estimated_gpu_state_bytes << ",\n";
        json << "    \"estimated_gpu_matchup_bytes\": " << r.estimated_gpu_matchup_bytes << ",\n";
        json << "    \"estimated_strategy_tree_bytes\": " << r.estimated_strategy_tree_bytes << ",\n";
        json << "    \"estimated_json_bytes\": " << r.estimated_json_bytes << ",\n";
        json << "    \"estimated_peak_host_bytes\": " << r.estimated_peak_host_bytes << ",\n";
        json << "    \"estimated_device_total_bytes\": " << r.estimated_device_total_bytes << ",\n";
        json << "    \"estimated_overhead_bytes\": " << r.estimated_overhead_bytes << ",\n";
        json << "    \"terminal_representation\": \""
             << escape_json(r.terminal_representation) << "\",\n";
        // A4-host inc 3: false ⇒ the dense nc² tables were never built and
        // estimated_matchup_bytes prices the rank tables instead.
        json << "    \"host_dense_matchup\": "
             << json_bool(r.host_dense_matchup) << ",\n";
        // Decomposed runs keep the monolithic PREFIX solve's timing/resources
        // (aggregation unbuilt) — consumers must not read these numbers as
        // describing the decomposition.
        json << "    \"telemetry_scope\": \""
             << (r.tree_mode == "decomposed" ? "monolithic_prefix" : "solve")
             << "\",\n";
        json << "    \"measured_peak_rss_bytes\": " << r.measured_peak_rss_bytes << ",\n";
        json << "    \"measured_rss_after_prepare_bytes\": " << r.measured_rss_after_prepare_bytes << ",\n";
        json << "    \"measured_rss_after_iterations_bytes\": " << r.measured_rss_after_iterations_bytes << ",\n";
        json << "    \"measured_rss_after_finalize_bytes\": " << r.measured_rss_after_finalize_bytes << ",\n";
        json << "    \"measured_peak_vram_bytes\": " << r.measured_peak_vram_bytes << ",\n";
        json << "    \"allocated_state_bytes\": " << r.allocated_state_bytes << ",\n";
        json << "    \"allocated_device_total_bytes\": " << r.allocated_device_total_bytes << ",\n";
        json << "    \"host_budget_bytes\": " << r.host_budget_bytes << ",\n";
        json << "    \"gpu_budget_bytes\": " << r.gpu_budget_bytes << ",\n";
        json << "    \"strategy_tree_max_nodes\": " << r.strategy_tree_max_nodes << ",\n";
        json << "    \"strategy_tree_emitted_nodes\": " << r.strategy_tree_emitted_nodes << ",\n";
        json << "    \"strategy_tree_truncated\": " << (r.strategy_tree_truncated ? "true" : "false") << ",\n";
        json << "    \"budget_decision\": \"" << escape_json(r.budget_decision) << "\",\n";
        json << "    \"diagnostic\": \"" << escape_json(r.diagnostic) << "\",\n";
        json << "    \"fallback_reason\": \"" << escape_json(r.fallback_reason) << "\",\n";
        // v1.2.2: pre-iteration solve-time estimate
        json << "    \"ops_per_iteration\": " << r.ops_per_iteration << ",\n";
        json << "    \"backend_for_estimate\": \"" << escape_json(r.backend_for_estimate) << "\",\n";
        json << "    \"estimated_solve_seconds\": " << r.estimated_solve_seconds << ",\n";
        json << "    \"estimated_iteration_ms\": " << r.estimated_iteration_ms << ",\n";
        // v1.4.0 Phase 2: CPU mode diagnostics (empty/0 on GPU solves).
        json << "    \"cpu_simd\": \"" << escape_json(r.cpu_simd) << "\",\n";
        json << "    \"cpu_threads_effective\": " << r.cpu_threads_effective << ",\n";
        json << "    \"cpu_backend_kind\": \"" << escape_json(r.cpu_backend_kind) << "\",\n";
        json << "    \"state_precision\": \"" << escape_json(r.state_precision) << "\",\n";
        json << "    \"gpu_kernel\": \"" << escape_json(r.gpu_kernel) << "\",\n";
        json << "    \"gpu_kernel_reason\": \"" << escape_json(r.gpu_kernel_reason) << "\"\n";
        json << "  },\n";
    }

    // Global strategy
    json << "  \"global_strategy\": {\n";
    for (size_t i = 0; i < result.global_strategy.size(); ++i) {
        json << "    \"" << escape_json(result.global_strategy[i].first) << "\": \""
             << std::setprecision(1) << jsafe(result.global_strategy[i].second) << "%\"";
        if (i + 1 < result.global_strategy.size()) json << ",";
        json << "\n";
    }
    json << "  }";

    // Per-combo strategies keyed by grid label. Frontend's ComboStrategy is
    // Record<string, number> with frequencies in [0, 1] — emit as floats, not %.
    if (!result.combo_strategies.empty()) {
        json << ",\n  \"combo_strategies\": {\n";
        for (size_t i = 0; i < result.combo_strategies.size(); ++i) {
            const auto& [label, mix] = result.combo_strategies[i];
            json << "    \"" << escape_json(label) << "\": {";
            for (size_t j = 0; j < mix.size(); ++j) {
                json << "\"" << escape_json(mix[j].first) << "\": "
                     << std::setprecision(4) << jsafe(mix[j].second);
                if (j + 1 < mix.size()) json << ", ";
            }
            json << "}";
            if (i + 1 < result.combo_strategies.size()) json << ",";
            json << "\n";
        }
        json << "  }";
        // Restore precision for downstream fields.
        json << std::setprecision(2);
    }

    // 2026-10-06: the displayed node's pot, stacks and action amounts.
    if (node_info != nullptr) {
        json << ",\n  \"node\": {";
        write_node_info_fields(json, *node_info);
        json << "}";
    }

    // Acting player (for UI header "當前行動者")
    if (!result.acting_player.empty()) {
        json << ",\n  \"acting_player\": \"" << escape_json(result.acting_player) << "\"";
    }

    // Opponent's reach-weighted range at this node (for "view opponent" toggle).
    // Values in [0, 1] normalized to the heaviest label.
    if (!result.opponent_range.empty()) {
        json << ",\n  \"opponent_side\": \"" << escape_json(result.opponent_side) << "\"";
        json << ",\n  \"opponent_range\": {\n";
        json << std::setprecision(4);
        for (size_t i = 0; i < result.opponent_range.size(); ++i) {
            json << "    \"" << escape_json(result.opponent_range[i].first)
                 << "\": " << jsafe(result.opponent_range[i].second);
            if (i + 1 < result.opponent_range.size()) json << ",";
            json << "\n";
        }
        json << "  }";
        json << std::setprecision(2);
    }

    // Target combo analysis
    if (result.has_target) {
        json << ",\n  \"target_combo_analysis\": {\n";
        json << "    \"combo\": \"" << escape_json(result.target_analysis.combo_str) << "\",\n";
        json << "    \"best_action\": \"" << escape_json(result.target_analysis.best_action)
             << "\",\n";
        json << "    \"ev\": " << std::setprecision(2) << jsafe(result.target_analysis.ev) << ",\n";
        json << "    \"strategy_mix\": {\n";
        for (size_t i = 0; i < result.target_analysis.strategy_mix.size(); ++i) {
            json << "      \"" << escape_json(result.target_analysis.strategy_mix[i].first)
                 << "\": \"" << std::setprecision(0)
                 << jsafe(result.target_analysis.strategy_mix[i].second) << "%\"";
            if (i + 1 < result.target_analysis.strategy_mix.size()) json << ",";
            json << "\n";
        }
        json << "    }\n";
        json << "  }";
    }

    // Strategy tree (Route A: client-side navigation cache).
    // Format: { "<history_path>": { acting, action_labels[], global_strategy{},
    //                                combo_strategies{label:{action:freq}},
    //                                opponent_side, opponent_range{} } }
    // history_path uses comma-separated player action labels, "" for root.
    if (strategy_tree && !strategy_tree->empty()) {
        json << ",\n  \"strategy_tree\": {\n";
        size_t entry_i = 0;
        for (const auto& [path, entry] : *strategy_tree) {
            json << "    \"" << escape_json(path) << "\": {";
            json << "\"acting\":\"" << escape_json(entry.acting) << "\",";

            // action_labels
            json << "\"action_labels\":[";
            for (size_t i = 0; i < entry.action_labels.size(); ++i) {
                json << "\"" << escape_json(entry.action_labels[i]) << "\"";
                if (i + 1 < entry.action_labels.size()) json << ",";
            }
            json << "],";

            // global_strategy: action -> "%" string (matches existing schema)
            json << "\"global_strategy\":{";
            for (size_t i = 0; i < entry.global_strategy.size(); ++i) {
                json << "\"" << escape_json(entry.global_strategy[i].first) << "\":\""
                     << std::setprecision(1) << std::fixed
                     << jsafe(entry.global_strategy[i].second) << "%\"";
                if (i + 1 < entry.global_strategy.size()) json << ",";
            }
            json << "},";

            // combo_strategies: label -> {action -> freq}
            json << "\"combo_strategies\":{";
            for (size_t i = 0; i < entry.combo_strategies.size(); ++i) {
                const auto& [label, mix] = entry.combo_strategies[i];
                json << "\"" << escape_json(label) << "\":{";
                for (size_t j = 0; j < mix.size(); ++j) {
                    json << "\"" << escape_json(mix[j].first) << "\":"
                         << std::setprecision(4) << jsafe(mix[j].second);
                    if (j + 1 < mix.size()) json << ",";
                }
                json << "}";
                if (i + 1 < entry.combo_strategies.size()) json << ",";
            }
            json << "},";

            // opponent_side + opponent_range
            json << "\"opponent_side\":\"" << escape_json(entry.opponent_side) << "\",";
            json << "\"opponent_range\":{";
            for (size_t i = 0; i < entry.opponent_range.size(); ++i) {
                json << "\"" << escape_json(entry.opponent_range[i].first) << "\":"
                     << std::setprecision(4) << jsafe(entry.opponent_range[i].second);
                if (i + 1 < entry.opponent_range.size()) json << ",";
            }
            json << "}";

            // Per-grid-label EV (chips, from acting player's perspective).
            json << ",\"combo_evs\":{";
            for (size_t i = 0; i < entry.combo_evs.size(); ++i) {
                json << "\"" << escape_json(entry.combo_evs[i].first) << "\":"
                     << std::setprecision(2) << jsafe(entry.combo_evs[i].second);
                if (i + 1 < entry.combo_evs.size()) json << ",";
            }
            json << "}";

            // Path B fields: dealt_cards + runout_options. dealt_cards is the
            // cumulative card string for UI disclosure ("2c,Jd"). runout_options
            // lists every canonical card the immediate prior chance had (so
            // the UI can render a runout picker).
            static const char RANK_CH[] = "23456789TJQKA";
            static const char SUIT_CH[] = "cdhs";
            auto card_str = [&](uint8_t c) -> std::string {
                std::string s; s += RANK_CH[c / 4]; s += SUIT_CH[c % 4]; return s;
            };
            json << ",\"dealt_cards\":[";
            for (size_t i = 0; i < entry.dealt_cards.size(); ++i) {
                json << "\"" << card_str(entry.dealt_cards[i]) << "\"";
                if (i + 1 < entry.dealt_cards.size()) json << ",";
            }
            json << "],";
            json << "\"runout_options\":[";
            for (size_t i = 0; i < entry.runout_options.size(); ++i) {
                json << "{\"card\":\"" << card_str(entry.runout_options[i].card)
                     << "\",\"weight\":" << int(entry.runout_options[i].weight) << "}";
                if (i + 1 < entry.runout_options.size()) json << ",";
            }
            json << "],";
            // 2026-10-06: pot, stacks, to-call and per-action amounts.
            write_node_info_fields(json, entry.info);

            json << "}";
            if (entry_i + 1 < strategy_tree->size()) json << ",";
            json << "\n";
            ++entry_i;
        }
        json << "  }";
        json << std::setprecision(2);  // restore
    }

    json << "\n}\n";
    return json.str();
}

// ============================================================================
// v1.8.0 P3-9: --benchmark matrix
//
// Sweeps a fixed cross-product of (scenario × backend × simd × threads) and
// emits one consolidated JSON document with throughput/timing metrics per
// row. Goal is regression detection — "v1.8 was 137 iter/s on AsKd7c
// levelized 8T, v1.9 is 142, that's a 4% gain we can ship" — without
// repeatedly re-running the single-solve binary by hand.
//
// Design choices:
//   * Single binary, single process: a Python wrapper that calls
//     deepsolver_core 60 times pays ~50ms × 60 = 3s of process overhead and
//     re-builds the tree every time. Doing it in-process amortizes the
//     setup cost when iter counts are small.
//   * Skip turn / river by default: those scenarios add 30-60s each and
//     mostly characterize the same kernels as flop spots. Add a flag if the
//     caller wants them.
//   * Force CPU backend only: GPU benchmarks are a separate question (need
//     to enumerate the device, handle missing CUDA gracefully).
//   * Fresh Solver per row: Solver doesn't expose a `reset()` and resetting
//     SIMD policy mid-process is supported by cpu_simd::set_policy. Tree
//     build is fast (<10ms on flop, <100ms on monotone iso-engaged).
// ============================================================================

namespace {

struct MatrixScenario {
    const char* name;
    const char* board;
    int iterations;     // small enough to keep the whole matrix under ~3 min
};

struct MatrixConfig {
    const char* backend;   // "reference" or "levelized"
    const char* simd;      // "scalar" or "avx2"
    uint32_t threads;
};

// POST_OPTIMIZATION_REVIEW Sec 4.3 Phase 2: collect terminal-by-matchup_idx
// reuse statistics. The Phase 2 ROI question is: when many terminals share
// the same matchup table, can we batch their showdown calls so the table
// streams from DRAM once per group instead of once per call? This function
// just measures the reuse pattern; it does not change any solver behavior.
struct TerminalReuseStats {
    std::uint64_t total_terminals    = 0;
    std::uint64_t distinct_tables    = 0;
    std::uint64_t max_per_table      = 0;
    double        mean_per_table     = 0.0;
    std::uint64_t p50_per_table      = 0;
    std::uint64_t p95_per_table      = 0;
};

static TerminalReuseStats compute_terminal_reuse(const deepsolver::FlatGameTree& tree) {
    TerminalReuseStats s;
    std::map<std::int32_t, std::uint64_t> counts;
    for (std::uint32_t n = 0; n < tree.total_nodes; ++n) {
        if (static_cast<deepsolver::NodeType>(tree.node_types[n])
                != deepsolver::NodeType::TERMINAL) continue;
        ++s.total_terminals;
        std::int32_t mi = (n < tree.matchup_idx.size()) ? tree.matchup_idx[n] : 0;
        counts[mi]++;
    }
    s.distinct_tables = counts.size();
    if (counts.empty()) return s;
    std::vector<std::uint64_t> per_table;
    per_table.reserve(counts.size());
    for (auto& kv : counts) per_table.push_back(kv.second);
    std::sort(per_table.begin(), per_table.end());
    s.max_per_table = per_table.back();
    s.mean_per_table = static_cast<double>(s.total_terminals)
                     / static_cast<double>(s.distinct_tables);
    auto pct = [&](double p) {
        const std::size_t idx = std::min(per_table.size() - 1,
            static_cast<std::size_t>(p * per_table.size()));
        return per_table[idx];
    };
    s.p50_per_table = pct(0.50);
    s.p95_per_table = pct(0.95);
    return s;
}

void run_benchmark_matrix(std::ostream& out, bool include_scalar) {
    // (deepsolver:: is already brought in by the file-level `using namespace
    // deepsolver` at the top of this TU.)

    // Scenarios chosen to cover the dominant code paths:
    //   rainbow_flop: hits the no-iso fast path (matchup table per runout = 1)
    //   two_tone_flop: 2 chance-suit symmetries collapse → smaller iso
    //   monotone_flop: most aggressive iso — heavy precompute, tiny trees
    static const MatrixScenario kScenarios[] = {
        { "rainbow_flop",  "AsKd7c", 100 },
        { "two_tone_flop", "AsKs7c",  60 },
        { "monotone_flop", "AsKsQs",  20 },  // huge tree, fewer iters
    };

    // Configs cover the (backend × thread) cross-product. SIMD is "avx2" by
    // default; --include-scalar adds scalar variants to validate the dispatch
    // table on the same machine. Reference backend tops out at 2 threads
    // (parallel-sections cap), so we don't bother running it at 4/8 — they
    // produce the same throughput.
    std::vector<MatrixConfig> configs = {
        { "reference", "avx2", 1 },
        { "reference", "avx2", 2 },
        { "levelized", "avx2", 1 },
        { "levelized", "avx2", 2 },
        { "levelized", "avx2", 4 },
        { "levelized", "avx2", 8 },
    };
    if (include_scalar) {
        configs.push_back({ "reference", "scalar", 1 });
        configs.push_back({ "reference", "scalar", 2 });
        configs.push_back({ "levelized", "scalar", 1 });
        configs.push_back({ "levelized", "scalar", 8 });
    }

    out << "{\n";
    out << "  \"benchmark\": \"matrix\",\n";
    out << "  \"hardware_concurrency\": "
        << std::thread::hardware_concurrency() << ",\n";
    out << "  \"results\": [\n";

    bool first_row = true;
    for (const auto& scen : kScenarios) {
        for (const auto& cfg : configs) {
            // Apply SIMD policy. Skip silently if the host can't service
            // ForceAvx2 — the parity test already covers that case, and
            // adding scalar fallback rows here would muddy the JSON.
            if (std::string(cfg.simd) == "avx2") {
                if (!cpu_simd::cpuid_supports_avx2_fma_os()) continue;
                cpu_simd::set_policy(cpu_simd::SimdPolicy::ForceAvx2);
            } else {
                cpu_simd::set_policy(cpu_simd::SimdPolicy::ForceScalar);
            }

            // Build config for this row.
            SolverConfig sc;
            auto board = parse_board(scen.board);
            sc.board_size = static_cast<uint8_t>(board.size());
            for (size_t i = 0; i < board.size() && i < MAX_BOARD_CARDS; ++i) {
                sc.board[i] = board[i];
            }
            sc.pot = 100.0f;
            sc.effective_stack = 500.0f;
            sc.max_iterations = scen.iterations;
            sc.target_exploitability = 0.0f;        // run all iters
            sc.exploitability_check_interval = 100000;  // disable interim checks
            sc.cpu_threads = cfg.threads;
            sc.cpu_backend_kind = (std::string(cfg.backend) == "levelized")
                ? SolverConfig::CpuBackendKind::LEVELIZED
                : SolverConfig::CpuBackendKind::REFERENCE;
            // Skip strategy_tree + postsolve to isolate solve throughput.
            sc.compute_combo_evs = false;
            sc.compute_exploitability = false;
            sc.parallel_postsolve = false;

            Solver solver(sc, BackendType::CPU);
            SolverResult res;
            try {
                res = solver.solve();
            } catch (const std::exception& e) {
                std::cerr << "matrix row failed: " << scen.name << " "
                          << cfg.backend << " " << cfg.simd << " " << cfg.threads
                          << ": " << e.what() << "\n";
                continue;
            }

            const double iter_ms = res.timing.iterations_ms;
            const double iter_per_sec = (iter_ms > 0.0)
                ? (static_cast<double>(res.iterations_run) * 1000.0 / iter_ms)
                : 0.0;
            const double nodes_per_sec = iter_per_sec
                * static_cast<double>(solver.tree_node_count());

            if (!first_row) out << ",\n";
            first_row = false;
            out << std::fixed << std::setprecision(3);
            out << "    {\n";
            out << "      \"scenario\": \""           << scen.name  << "\",\n";
            out << "      \"board\": \""              << scen.board << "\",\n";
            out << "      \"backend\": \""            << cfg.backend << "\",\n";
            out << "      \"simd\": \""               << cfg.simd << "\",\n";
            out << "      \"threads_requested\": "    << cfg.threads << ",\n";
            out << "      \"threads_effective\": "
                << res.resources.cpu_threads_effective << ",\n";
            out << "      \"iterations\": "           << res.iterations_run << ",\n";
            out << "      \"tree_nodes\": "           << solver.tree_node_count() << ",\n";
            out << "      \"matchup_tables\": "       << res.timing.matchup_tables << ",\n";
            // Phase 2 ROI signal: how often does each matchup table get reused
            // across distinct terminal nodes? High mean/p50 means a batching
            // pass (group terminals by matchup_idx) could amortize matrix
            // streaming across many calls.
            {
                const auto rs = compute_terminal_reuse(solver.tree());
                out << "      \"reuse_stats\": {\n";
                out << "        \"total_terminals\": "    << rs.total_terminals << ",\n";
                out << "        \"distinct_tables\": "    << rs.distinct_tables << ",\n";
                out << "        \"max_per_table\": "      << rs.max_per_table << ",\n";
                out << "        \"mean_per_table\": "     << rs.mean_per_table << ",\n";
                out << "        \"p50_per_table\": "      << rs.p50_per_table << ",\n";
                out << "        \"p95_per_table\": "      << rs.p95_per_table << "\n";
                out << "      },\n";
            }
            out << "      \"timing_ms\": {\n";
            out << "        \"tree_build\": "         << res.timing.tree_build_ms << ",\n";
            out << "        \"precompute_matchups\": " << res.timing.precompute_matchups_ms << ",\n";
            out << "        \"backend_prepare\": "    << res.timing.backend_prepare_ms << ",\n";
            out << "        \"iterations\": "         << res.timing.iterations_ms << ",\n";
            out << "        \"phase_compute_strategy\": "
                << res.timing.phase_compute_strategy_ms << ",\n";
            out << "        \"phase_apply_discount\": "
                << res.timing.phase_apply_discount_ms << ",\n";
            out << "        \"phase_forward_pass\": "
                << res.timing.phase_forward_pass_ms << ",\n";
            out << "        \"phase_backward_pass_oop\": "
                << res.timing.phase_backward_pass_oop_ms << ",\n";
            out << "        \"phase_backward_pass_ip\": "
                << res.timing.phase_backward_pass_ip_ms << ",\n";
            out << "        \"phase_backward_showdown_cpu\": "
                << res.timing.phase_backward_showdown_cpu_ms << ",\n";
            out << "        \"phase_backward_fold_cpu\": "
                << res.timing.phase_backward_fold_cpu_ms << ",\n";
            out << "        \"total\": "              << res.timing.total_ms << "\n";
            out << "      },\n";
            out << "      \"iterations_per_sec\": "   << iter_per_sec << ",\n";
            out << "      \"nodes_per_sec\": "        << nodes_per_sec << ",\n";
            out << "      \"memory_estimate_mb\": "
                << (res.resources.estimated_cpu_state_bytes / (1024.0 * 1024.0)) << "\n";
            out << "    }";
        }
    }

    out << "\n  ]\n";
    out << "}\n";

    // Reset policy for any subsequent code paths.
    cpu_simd::set_policy(cpu_simd::SimdPolicy::Auto);
}

}  // anonymous namespace (matrix)

// ============================================================================
// v1.8.0 paired benchmark
//
// Runs `baseline` and `candidate` solves in alternating order so thermal
// drift hits both labels equally instead of stacking on whichever gets
// run last. Reports best/median per label and the candidate/baseline
// ratio. Designed for comparing one boolean knob at a time (currently
// `cpu_persistent_omp` 0 vs 1) on the same fixture × thread count.
//
// Why alternation matters on a laptop:
//   The matrix benchmark runs 18 configs sequentially over 2-3 minutes
//   on a thermally-constrained laptop. CPU base clock can drop 15-20%
//   over that window, so the LAST config measured has lower
//   throughput regardless of code quality. A fixed-order baseline-then-
//   candidate run hands the candidate a "hot CPU" handicap that swamps
//   any 5% real difference. Alternating BCBC... interleaves them so
//   any monotonic thermal trend cancels in the ratio.
// ============================================================================

namespace {

struct PairedScenario {
    const char* name;
    const char* board;
    int iterations;
    const char* range;
};

static constexpr const char* kMediumSparseRange =
    "AA:1,KK:1,QQ:1,JJ:1,TT:1,99:1,88:1,77:1,66:1,55:1,44:1,33:1,22:1,"
    "AKs:1,AQs:1,AJs:1,ATs:1,A9s:1,A8s:1,A7s:1,A6s:1,A5s:1,A4s:1,A3s:1,A2s:1,"
    "KQs:1,KJs:1,KTs:1,QJs:1,QTs:1,JTs:1,T9s:1,98s:1,87s:1,"
    "AKo:1,AQo:1,AJo:1,KQo:1";

static const PairedScenario* lookup_paired_case(const std::string& name) {
    static const PairedScenario kStandard = { "standard", "AsKd7c", 100, "" };
    static const PairedScenario kMonotone = { "monotone", "AsKsQs",  20, "" };
    static const PairedScenario kNarrow   = {
        "narrow", "AsKd7c", 100, "AA:1,KK:1,QQ:1,AKs:1,AKo:1"
    };
    static const PairedScenario kMediumSparse = {
        "medium_sparse", "AsKd7c", 100, kMediumSparseRange
    };
    if (name == "standard") return &kStandard;
    if (name == "monotone") return &kMonotone;
    if (name == "narrow")   return &kNarrow;
    if (name == "medium_sparse") return &kMediumSparse;
    return nullptr;
}

// Run one solve with the requested config, return iter/s.
struct PairedRun {
    double iter_per_sec;
    double iterations_ms;
    double total_ms;
    int iterations_run;
};
static PairedRun run_one_paired(const PairedScenario& scen,
                                  uint32_t threads,
                                  bool persistent_omp)
{
    using namespace deepsolver;
    SolverConfig sc;
    auto board = parse_board(scen.board);
    sc.board_size = static_cast<uint8_t>(board.size());
    for (size_t i = 0; i < board.size() && i < MAX_BOARD_CARDS; ++i) {
        sc.board[i] = board[i];
    }
    sc.pot = 100.0f;
    sc.effective_stack = 500.0f;
    sc.max_iterations = scen.iterations;
    sc.target_exploitability = 0.0f;
    sc.exploitability_check_interval = 100000;
    sc.cpu_threads = threads;
    sc.cpu_backend_kind = SolverConfig::CpuBackendKind::LEVELIZED;
    sc.cpu_persistent_omp = persistent_omp;
    sc.compute_combo_evs = false;
    sc.compute_exploitability = false;
    sc.parallel_postsolve = false;
    if (scen.range != nullptr && scen.range[0] != '\0') {
        apply_range_string(scen.range, sc.ip_range_weights);
        apply_range_string(scen.range, sc.oop_range_weights);
        sc.has_custom_ranges = true;
    }

    Solver solver(sc, BackendType::CPU);
    auto result = solver.solve();
    PairedRun out{};
    out.iterations_run = result.iterations_run;
    out.iterations_ms = result.timing.iterations_ms;
    out.total_ms      = result.timing.total_ms;
    out.iter_per_sec  = (out.iterations_ms > 0.0)
        ? static_cast<double>(out.iterations_run) * 1000.0 / out.iterations_ms
        : 0.0;
    return out;
}

// Returns false on invalid input so main() can surface a non-zero exit code
// (POST_OPTIMIZATION_REVIEW Finding 4: invalid --benchmark-case used to print
// an error and return success, hiding bad invocations from automation).
bool run_benchmark_paired(std::ostream& out,
                           const std::string& case_name,
                           int runs_per_label,
                           int threads_override)
{
    using namespace deepsolver;
    const PairedScenario* scen = lookup_paired_case(case_name);
    if (!scen) {
        std::cerr << "{\"status\":\"error\",\"message\":\"unknown --benchmark-case: "
                  << case_name
                  << " (valid: standard | monotone | narrow | medium_sparse)\"}\n";
        return false;
    }
    const uint32_t threads = (threads_override >= 0)
        ? static_cast<uint32_t>(threads_override)
        : 0u;   // 0 = backend auto

    cpu_simd::set_policy(cpu_simd::SimdPolicy::Auto);

    // Warmup — paid once per label before measurement so neither run's first
    // measured iteration eats the OS-page-fault / first-touch tax. Both
    // baseline AND candidate get warmed so the candidate's first measured run
    // doesn't carry persistent-OMP team-spawn cost (POST_OPTIMIZATION_REVIEW
    // Finding 3: previously only baseline was warmed).
    (void)run_one_paired(*scen, threads, /*persistent_omp=*/false);
    (void)run_one_paired(*scen, threads, /*persistent_omp=*/true);

    // Alternating BCBC... order. With runs_per_label=3 we do 6 total runs:
    // B C B C B C. Stops thermal drift from hitting only one label.
    std::vector<PairedRun> baseline_runs, candidate_runs;
    baseline_runs.reserve(runs_per_label);
    candidate_runs.reserve(runs_per_label);
    for (int k = 0; k < runs_per_label; ++k) {
        baseline_runs.push_back(run_one_paired(*scen, threads, false));
        candidate_runs.push_back(run_one_paired(*scen, threads, true));
    }

    auto best = [](const std::vector<PairedRun>& v) {
        double m = 0.0;
        for (auto& r : v) if (r.iter_per_sec > m) m = r.iter_per_sec;
        return m;
    };
    auto worst = [](const std::vector<PairedRun>& v) {
        double m = 1e18;
        for (auto& r : v) if (r.iter_per_sec < m) m = r.iter_per_sec;
        return m;
    };
    auto median = [](std::vector<PairedRun> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end(),
                  [](const PairedRun& a, const PairedRun& b){
                      return a.iter_per_sec < b.iter_per_sec;
                  });
        const std::size_t mid = v.size() / 2;
        return (v.size() % 2 == 1)
            ? v[mid].iter_per_sec
            : (v[mid - 1].iter_per_sec + v[mid].iter_per_sec) * 0.5;
    };

    const double base_best = best(baseline_runs);
    const double cand_best = best(candidate_runs);
    const double base_med  = median(baseline_runs);
    const double cand_med  = median(candidate_runs);
    const double ratio_best = (base_best > 0.0) ? (cand_best / base_best) : 0.0;
    const double ratio_med  = (base_med  > 0.0) ? (cand_med  / base_med ) : 0.0;

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"benchmark\": \"paired\",\n";
    out << "  \"case\": \""               << scen->name  << "\",\n";
    out << "  \"board\": \""              << scen->board << "\",\n";
    out << "  \"range\": \""              << scen->range << "\",\n";
    out << "  \"iterations\": "           << scen->iterations << ",\n";
    out << "  \"runs_per_label\": "       << runs_per_label << ",\n";
    out << "  \"order\": \"alternating BCBC\",\n";
    out << "  \"threads_requested\": "    << threads << ",\n";
    out << "  \"hardware_concurrency\": " << std::thread::hardware_concurrency() << ",\n";

    auto emit_label = [&](const char* label, const std::vector<PairedRun>& v,
                           bool persistent) {
        out << "  \"" << label << "\": {\n";
        out << "    \"cpu_persistent_omp\": " << (persistent ? "true" : "false") << ",\n";
        out << "    \"runs_iter_per_sec\": [";
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (i) out << ", ";
            out << v[i].iter_per_sec;
        }
        out << "],\n";
        out << "    \"best\": "   << best(v)   << ",\n";
        out << "    \"median\": " << median(v) << ",\n";
        out << "    \"min\": "    << worst(v)  << "\n";
        out << "  },\n";
    };
    emit_label("baseline",  baseline_runs,  false);
    emit_label("candidate", candidate_runs, true);

    out << "  \"ratio_best\": "   << ratio_best << ",\n";
    out << "  \"ratio_median\": " << ratio_med  << "\n";
    out << "}\n";

    cpu_simd::set_policy(cpu_simd::SimdPolicy::Auto);
    return true;
}

}  // anonymous namespace

// ============================================================================
// Main
// ============================================================================

/// --parent-pid: end this process when the parent exits (see CLIArgs).
static void watch_parent(uint32_t pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (h == nullptr) return;   // already gone or not ours to watch
    std::thread([h]() {
        WaitForSingleObject(h, INFINITE);
        TerminateProcess(GetCurrentProcess(), 3);
    }).detach();
#else
    (void)pid;
#endif
}

static int run_main(int argc, char* argv[]);

// 2026-11-05: write stdout out before returning to the CRT. Once CUDA has
// been initialized, a short-lived run (--estimate-only, --gpu-info) that
// leaves its JSON in the stdout buffer loses all of it in ~1-3% of runs: the
// process ends with rc=0 before the CRT's exit-time flush, even when stdout
// is a plain file. Reproduced without our code (cudaGetDeviceCount + print
// + return); an explicit flush before return was 0/1500.
int main(int argc, char* argv[]) {
    const int rc = run_main(argc, argv);
    std::cout.flush();
    return rc;
}

static int run_main(int argc, char* argv[]) {
    // 2026-10-06 audit: argument parsing used to run outside every try block
    // ("--iterations abc" aborted with nothing on stdout or stderr).
    CLIArgs args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "{\"status\": \"error\", \"message\": \"Invalid arguments: "
                  << escape_json(e.what()) << "\"}\n";
        return 1;
    }
    if (args.parent_pid != 0) watch_parent(args.parent_pid);

    if (args.help) {
        print_help();
        return 0;
    }

    // v1.8.0 P3-9: --benchmark matrix runs an independent multi-row sweep and
    // exits before the single-solve path takes over. Handled before "standard"
    // because matrix mode emits its own JSON and doesn't share state with the
    // post-solve writer.
    if (args.benchmark == "matrix") {
        run_benchmark_matrix(std::cout, args.include_scalar != 0);
        return 0;
    }

    // v1.8.0: --benchmark paired runs alternating baseline-vs-candidate
    // iterations on a single fixture × thread count, reporting best / median
    // / ratio. Use this for A/B comparing one knob (currently
    // cpu_persistent_omp) without thermal drift contaminating the result.
    if (args.benchmark == "paired") {
        const bool ok = run_benchmark_paired(std::cout,
                                              args.benchmark_case,
                                              args.benchmark_runs,
                                              args.benchmark_threads_override);
        return ok ? 0 : 1;
    }

    // Polish #2: --benchmark <preset> overrides scenario inputs with a known
    // fixed setup so perf regression tracking is reproducible across runs.
    // Output is replaced with a benchmark-only JSON (see end of main).
    bool benchmark_mode = false;
    if (!args.benchmark.empty()) {
        benchmark_mode = true;
        if (args.benchmark == "standard") {
            // AsKd7c rainbow flop, both players defaulting to full 1326 range,
            // standard bet sizing, 100 DCFR iterations. Picked because:
            //  - rainbow flop hits the default (no-iso-fallback) code path;
            //  - 100 iter is enough to measure throughput without dominating
            //    setup costs (tree build / matchups).
            args.board_str = "AsKd7c";
            args.pot       = 100.0f;
            args.stack     = 500.0f;
            args.iterations = 100;
            args.ip_range_str.clear();   // empty = default full range
            args.oop_range_str.clear();
            // Keep postsolve full so combo_evs + exploitability are measured too.
        } else if (args.benchmark == "narrow") {
            args.board_str = "AsKd7c";
            args.pot       = 100.0f;
            args.stack     = 500.0f;
            args.iterations = 100;
            args.ip_range_str  = "AA:1,KK:1,QQ:1,AKs:1,AKo:1";
            args.oop_range_str = "AA:1,KK:1,QQ:1,AKs:1,AKo:1";
        } else if (args.benchmark == "medium_sparse") {
            args.board_str = "AsKd7c";
            args.pot       = 100.0f;
            args.stack     = 500.0f;
            args.iterations = 100;
            args.ip_range_str  = kMediumSparseRange;
            args.oop_range_str = kMediumSparseRange;
        } else if (args.benchmark == "monotone") {
            // AsKsQs exercises canonical-compressed matchup tables and
            // chance-runout grouping; keep it shorter than standard.
            args.board_str = "AsKsQs";
            args.pot       = 100.0f;
            args.stack     = 500.0f;
            args.iterations = 20;
            args.ip_range_str.clear();
            args.oop_range_str.clear();
        } else {
            std::cerr << "{\"status\":\"error\",\"message\":\"unknown --benchmark preset: "
                      << args.benchmark
                      << " (valid: standard | monotone | narrow | medium_sparse | matrix)\"}\n";
            return 1;
        }
    }

    // Handle --gpu-info: print detected GPU info and exit (for Tauri diagnostics)
    if (args.gpu_info) {
        bool has = has_cuda_gpu();
        std::string desc = describe_cuda_gpu();
        std::cout << "{\n"
                  << "  \"has_cuda_gpu\": " << (has ? "true" : "false") << ",\n"
                  << "  \"gpu_description\": \"" << escape_json(desc) << "\",\n"
                  << "  \"gpu_backend_functional\": "
                  << (GPU_BACKEND_FUNCTIONAL ? "true" : "false") << "\n"
                  << "}\n";
        return 0;
    }

    // Validate required arguments
    if (!(std::isfinite(args.pot) && args.pot > 0) ||
        !(std::isfinite(args.stack) && args.stack > 0) || args.board_str.empty()) {
        std::cerr << "{\"status\": \"error\", \"message\": \"Missing required arguments: --pot, --stack, --board\"}\n";
        return 1;
    }

    try {
        // Parse board
        auto board_cards = parse_board(args.board_str);

        // Build solver config
        SolverConfig config;
        config.pot = args.pot;
        config.effective_stack = args.stack;
        config.board_size = static_cast<uint8_t>(board_cards.size());
        for (size_t i = 0; i < board_cards.size() && i < MAX_BOARD_CARDS; ++i) {
            config.board[i] = board_cards[i];
        }
        config.max_iterations = args.iterations;
        config.target_exploitability = args.exploitability / 100.0f;
        if (args.exploitability_interval > 0) {
            config.exploitability_check_interval = args.exploitability_interval;
            config.exploitability_fixed_cadence = true;
        }
        config.record_convergence = args.convergence_log;
        config.time_budget_seconds = args.time_budget_seconds;
        validate_legacy_sizes(args.flop_sizes, "--flop-sizes");
        validate_legacy_sizes(args.turn_sizes, "--turn-sizes");
        validate_legacy_sizes(args.river_sizes, "--river-sizes");
        config.bet_sizing.flop_sizes = args.flop_sizes;
        config.bet_sizing.turn_sizes = args.turn_sizes;
        config.bet_sizing.river_sizes = args.river_sizes;
        if (!args.bet_sizing_json.empty()) {
            apply_bet_sizing_json(args.bet_sizing_json, config);
        }
        if (args.iso_mode == "exact") {
            config.iso_mode = IsoMode::Exact;
        } else if (args.iso_mode == "fast") {
            config.iso_mode = IsoMode::Fast;
        } else {
            throw std::invalid_argument("Invalid --iso value: " + args.iso_mode);
        }
        if (args.raise_cap >= 0) {
            if (args.raise_cap > 10) throw std::invalid_argument("--raise-cap must be in [0, 10]");
            config.raise_cap = args.raise_cap;
        }
        if (args.allin_threshold_pct >= 0.0f) {
            if (!(args.allin_threshold_pct <= 100.0f)) {
                throw std::invalid_argument("--allin-threshold must be a percentage in [0, 100]");
            }
            config.allin_threshold = args.allin_threshold_pct / 100.0f;
        }
        if (!(std::isfinite(args.rake_rate) && args.rake_rate >= 0.0f && args.rake_rate < 1.0f) ||
            !(std::isfinite(args.rake_cap) && args.rake_cap >= 0.0f)) {
            throw std::invalid_argument("--rake-rate must be in [0, 1) and --rake-cap >= 0");
        }
        // 2026-10-06 audit: a rate without a cap meant min(rate·pot, 0) = no
        // rake at all. No cap given now means uncapped.
        if (args.rake_rate > 0.0f && !args.rake_cap_set) {
            args.rake_cap = 1e30f;
        }
        config.oop_has_initiative = (args.oop_has_initiative != 0);
        // Output plan (review round 2): the memory gates only price the
        // navigation cache + full JSON when we will actually emit them.
        config.emit_strategy_tree = args.emit_strategy_tree;
        config.allow_donk_bet = (args.allow_donk_bet != 0);
        config.parallel_postsolve = args.parallel_postsolve;
        config.postsolve_threads = args.postsolve_threads;
        config.force_cpu_postsolve = args.force_cpu_postsolve;
        config.cpu_threads = args.cpu_threads;

        // v1.5.0 Phase 4: --cpu-backend reference|levelized
        {
            std::string kind = args.cpu_backend_kind;
            for (char& ch : kind)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (kind == "levelized") {
                config.cpu_backend_kind = SolverConfig::CpuBackendKind::LEVELIZED;
            } else if (kind == "reference") {
                config.cpu_backend_kind = SolverConfig::CpuBackendKind::REFERENCE;
            } else {
                throw std::invalid_argument("Invalid --cpu-backend value: " + args.cpu_backend_kind);
            }
        }

        // v1.8.0 Sprint 3 gated rollout: forward the persistent-OMP request
        // to the backend. Field stays default-false in SolverConfig — only
        // explicit --cpu-persistent-omp 1 enables it.
        // Production default is on; --cpu-persistent-omp 0 keeps an A/B escape hatch.
        config.cpu_persistent_omp = (args.cpu_persistent_omp != 0);
        config.cpu_showdown_batch = (args.cpu_showdown_batch != 0);
        {
            std::string trav = args.cpu_traversal;
            for (char& ch : trav)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (trav != "dfs" && trav != "level") {
                throw std::invalid_argument("Invalid --cpu-traversal value: " + args.cpu_traversal);
            }
            config.cpu_dfs_traversal = (trav == "dfs");
            // Env override for A/B runs and test sweeps. Applied to the config
            // (not inside the backend) so the memory estimators see the same
            // decision the backend makes.
            if (const char* env = std::getenv("DEEPSOLVER_CPU_TRAVERSAL");
                env != nullptr && env[0] != '\0') {
                const std::string e(env);
                config.cpu_dfs_traversal = (e == "dfs" || e == "1");
            }
        }
        {
            std::string upd = args.cfr_updates;
            for (char& ch : upd)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (upd != "alternating" && upd != "simultaneous") {
                throw std::invalid_argument("Invalid --cfr-updates value: " + args.cfr_updates);
            }
            config.alternating_updates = (upd == "alternating");
            if (const char* env = std::getenv("DEEPSOLVER_CFR_UPDATES");
                env != nullptr && env[0] != '\0') {
                config.alternating_updates = (std::string(env) == "alternating");
            }
        }
        if (args.state_precision == "auto") {
            config.state_precision = SolverConfig::StatePrecision::AUTO;
        } else if (args.state_precision == "32") {
            config.state_precision = SolverConfig::StatePrecision::FLOAT32;
        } else if (args.state_precision == "16") {
            config.state_precision = SolverConfig::StatePrecision::INT16;
        } else {
            throw std::invalid_argument("Invalid --state-precision value: " + args.state_precision);
        }
        if (args.gpu_kernel == "auto") {
            config.gpu_kernel = SolverConfig::GpuKernel::AUTO;
        } else if (args.gpu_kernel == "classic") {
            config.gpu_kernel = SolverConfig::GpuKernel::CLASSIC;
        } else if (args.gpu_kernel == "street") {
            config.gpu_kernel = SolverConfig::GpuKernel::STREET;
        } else {
            throw std::invalid_argument("Invalid --gpu-kernel value: " + args.gpu_kernel);
        }

        // v1.4.0 Phase 2: apply --cpu-simd policy. set_policy() is idempotent
        // and re-resolves the kernel table on next call to kernels(). Done
        // before backend creation so the CpuBackend's first prepare() picks
        // up the right kernels.
        {
            std::string mode = args.cpu_simd;
            for (char& ch : mode)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (mode == "scalar") {
                cpu_simd::set_policy(cpu_simd::SimdPolicy::ForceScalar);
            } else if (mode == "avx2") {
                cpu_simd::set_policy(cpu_simd::SimdPolicy::ForceAvx2);
            } else if (mode == "auto") {
                cpu_simd::set_policy(cpu_simd::SimdPolicy::Auto);
            } else {
                throw std::invalid_argument("Invalid --cpu-simd value: " + args.cpu_simd);
            }
        }
        {
            std::string sched = args.dcfr_schedule;
            for (char& ch : sched) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (sched == "postflop" || sched == "postflop_style" || sched == "wasm") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::POSTFLOP_STYLE;
            } else if (sched == "standard") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::STANDARD;
            } else if (sched == "dcfr") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::DCFR;
            } else if (sched == "postflop_noreset") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::POSTFLOP_NORESET;
            } else if (sched == "postflop_reach") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::POSTFLOP_REACH;
            } else if (sched == "dcfr_noreach") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::DCFR_NOREACH;
            } else if (sched == "linear") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::LINEAR;
            } else if (sched == "cfrplus" || sched == "cfr+") {
                config.dcfr_schedule = SolverConfig::DcfrSchedule::CFRPLUS;
            } else {
                throw std::invalid_argument("Invalid --dcfr-schedule value: " + args.dcfr_schedule);
            }
        }
        config.rake_rate = args.rake_rate;
        config.rake_cap  = args.rake_cap;

        // Sprint 1: per-run memory budget overrides. Only apply non-zero values
        // so callers that don't care fall back to MemoryBudget defaults.
        if (args.host_memory_mb > 0) {
            config.memory_budget.host_bytes = args.host_memory_mb * 1024ULL * 1024ULL;
        }
        if (args.gpu_memory_mb > 0) {
            config.memory_budget.gpu_bytes = args.gpu_memory_mb * 1024ULL * 1024ULL;
        }
        if (args.json_memory_mb > 0) {
            config.memory_budget.json_bytes = args.json_memory_mb * 1024ULL * 1024ULL;
        }
        if (args.strategy_tree_max_nodes > 0) {
            config.memory_budget.strategy_tree_max_nodes = args.strategy_tree_max_nodes;
            config.strategy_tree_max_nodes = args.strategy_tree_max_nodes;
        }

        std::string postsolve_mode = args.postsolve;
        for (char& ch : postsolve_mode) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (postsolve_mode == "full") {
            config.compute_combo_evs = true;
            config.compute_exploitability = true;
        } else if (postsolve_mode == "ev" || postsolve_mode == "combo-evs") {
            config.compute_combo_evs = true;
            config.compute_exploitability = false;
        } else if (postsolve_mode == "exploitability") {
            config.compute_combo_evs = false;
            config.compute_exploitability = true;
        } else if (postsolve_mode == "none" || postsolve_mode == "off") {
            config.compute_combo_evs = false;
            config.compute_exploitability = false;
        } else {
            throw std::invalid_argument("Invalid --postsolve value: " + args.postsolve);
        }

        // Target combo analysis reads Solver::ev_, so keep the EV pass enabled
        // even when a batch caller requested a lighter postsolve mode.
        if (!args.target_combo.empty()) {
            config.compute_combo_evs = true;
        }

        // Apply custom ranges
        if (!args.ip_range_str.empty()) {
            apply_range_string(args.ip_range_str, config.ip_range_weights);
            config.has_custom_ranges = true;
        }
        if (!args.oop_range_str.empty()) {
            apply_range_string(args.oop_range_str, config.oop_range_weights);
            config.has_custom_ranges = true;
        }

        if (args.flop_pack && !args.emit_strategy_tree) {
            throw std::invalid_argument("--flop-pack needs the strategy tree (drop --no-strategy-tree)");
        }

        // --target-player: the target hand joins that player's range with a
        // small weight wherever the range leaves it out, so the solve plays it.
        if (!args.target_player.empty()) {
            if (args.target_player != "oop" && args.target_player != "ip") {
                throw std::invalid_argument("Invalid --target-player value: " + args.target_player);
            }
            if (args.target_combo.empty()) {
                throw std::invalid_argument("--target-player needs --target");
            }
            if (config.has_custom_ranges) {
                auto& w = (args.target_player == "ip") ? config.ip_range_weights
                                                       : config.oop_range_weights;
                const auto combos = hand_token_combos(args.target_combo);
                if (combos.empty()) {
                    throw std::invalid_argument("--target: unknown hand '" + args.target_combo + "'");
                }
                for (uint16_t idx : combos) {
                    if (!(w[idx] > 0.0f)) w[idx] = 1e-3f;
                }
            }
        }

        // Parse node locks
        if (!args.node_locks_str.empty()) {
            config.node_locks = parse_node_locks(args.node_locks_str);
        }

        // Progress callback: output to stderr
        auto progress = [](int iter, float exploit, float elapsed_ms) {
            std::cerr << "[Iter " << iter << "] Exploitability: "
                      << std::fixed << std::setprecision(2) << exploit << "%"
                      << " (" << elapsed_ms << "ms)\n";
        };

        // Initialize hand evaluator
        auto& eval = get_evaluator();
        eval.initialize();

        // Parse backend selection
        {
            std::string b = args.backend;
            for (char& ch : b) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (b != "auto" && b != "cpu" && b != "gpu" && b != "cuda") {
                throw std::invalid_argument("Invalid --backend value: " + args.backend);
            }
        }
        if (args.decompose_runouts != "off" && args.decompose_runouts != "auto" &&
            args.decompose_runouts != "on") {
            throw std::invalid_argument("Invalid --decompose-runouts value: " + args.decompose_runouts);
        }
        BackendType backend_type = parse_backend_type(args.backend);

        Solver solver(config, backend_type);
        // P1-1 phase-lifetime telemetry: let the solver sample peak RSS at
        // phase boundaries (prepare / iterations / finalize) without the
        // header ever touching OS APIs.
        solver.set_rss_probe(&query_peak_rss_bytes);

        // v1.2.2: --estimate-only — build tree + estimate, emit JSON, exit.
        // Used by frontend to show ETA banner before committing to the
        // real solve. Sub-second on most spots, ~100ms on monotone iso.
        if (args.estimate_only) {
            SolveResources r = solver.estimate_only();
            std::cout << "{\n"
                      << "  \"status\": \"estimate\",\n"
                      << "  \"schema_version\": 2,\n"
                      << "  \"resources\": {\n"
                      << "    \"canonical_combos\": " << r.canonical_combos << ",\n"
                      << "    \"live_combos\": " << r.live_combos << ",\n"
                      << "    \"tree_nodes\": " << r.tree_nodes << ",\n"
                      << "    \"player_nodes\": " << r.player_nodes << ",\n"
                      << "    \"matchup_equity_tables\": " << r.matchup_equity_tables << ",\n"
                      << "    \"estimated_matchup_bytes\": " << r.estimated_matchup_bytes << ",\n"
                      << "    \"estimated_cpu_state_bytes\": " << r.estimated_cpu_state_bytes << ",\n"
                      << "    \"estimated_gpu_state_bytes\": " << r.estimated_gpu_state_bytes << ",\n"
                      << "    \"estimated_gpu_matchup_bytes\": " << r.estimated_gpu_matchup_bytes << ",\n"
                      << "    \"estimated_peak_host_bytes\": " << r.estimated_peak_host_bytes << ",\n"
                      << "    \"estimated_device_total_bytes\": " << r.estimated_device_total_bytes << ",\n"
                      << "    \"estimated_overhead_bytes\": " << r.estimated_overhead_bytes << ",\n"
                      << "    \"terminal_representation\": \""
                      << escape_json(r.terminal_representation) << "\",\n"
                      << "    \"host_dense_matchup\": "
                      << json_bool(r.host_dense_matchup) << ",\n"
                      << "    \"estimated_strategy_tree_bytes\": " << r.estimated_strategy_tree_bytes << ",\n"
                      << "    \"estimated_json_bytes\": " << r.estimated_json_bytes << ",\n"
                      << "    \"host_budget_bytes\": " << r.host_budget_bytes << ",\n"
                      << "    \"gpu_budget_bytes\": " << r.gpu_budget_bytes << ",\n"
                      << "    \"strategy_tree_max_nodes\": " << r.strategy_tree_max_nodes << ",\n"
                      << "    \"budget_decision\": \"" << escape_json(r.budget_decision) << "\",\n"
                      << "    \"diagnostic\": \"" << escape_json(r.diagnostic) << "\",\n"
                      << "    \"fallback_reason\": \"" << escape_json(r.fallback_reason) << "\",\n"
                      << "    \"runout_approximated\": " << json_bool(r.runout_approximated) << ",\n"
                      << "    \"ops_per_iteration\": " << r.ops_per_iteration << ",\n"
                      << "    \"backend_for_estimate\": \"" << escape_json(r.backend_for_estimate) << "\",\n"
                      << "    \"estimated_solve_seconds\": " << r.estimated_solve_seconds << ",\n"
                      << "    \"estimated_iteration_ms\": " << r.estimated_iteration_ms << ",\n"
                      << "    \"cpu_simd\": \"" << escape_json(r.cpu_simd) << "\",\n"
                      << "    \"cpu_threads_effective\": " << r.cpu_threads_effective << ",\n"
                      << "    \"cpu_backend_kind\": \"" << escape_json(r.cpu_backend_kind) << "\",\n"
                      << "    \"state_precision\": \"" << escape_json(r.state_precision) << "\",\n"
                      << "    \"gpu_kernel\": \"" << escape_json(r.gpu_kernel) << "\",\n"
                      << "    \"gpu_kernel_reason\": \"" << escape_json(r.gpu_kernel_reason) << "\"\n"
                      << "  }";

            // Roadmap ④: Exact-mode feasibility pre-flight. When the caller
            // plans to decompose, price the decomposed run (trunk build +
            // per-line subgame sampling — sub-second) and predict whether
            // "auto" would actually engage, so the UI can show
            // "Exact ≈ N min, expected accuracy ~X" BEFORE the user commits.
            if (args.decompose_runouts == "auto" || args.decompose_runouts == "on") {
                // Would "auto" engage? Builder-level collapse is the common
                // Exact trigger (rainbow/huge boards) and is exact at
                // estimate time. On top, mirror the ① state gate with the
                // quantities the estimate has — since the compact-formula
                // recalibration both terms are exact matches of the gate:
                // gpu_state uses the same B1a compact formula, the matchup
                // count is the same dedup rule precompute_matchups applies
                // (the old chance-child proxy over-counted ~30× on iso
                // boards), and the GPU term now uses the device-upload
                // bytes-per-cell (estimated_gpu_matchup_bytes, 8 B/cell)
                // rather than the host 9 B/cell that used to bias this
                // toward false "will decompose" banners.
                bool engage_via_collapse = r.runout_approximated;
                if (!engage_via_collapse) {
                    const bool gpu_planned =
                        r.backend_for_estimate.rfind("CUDA", 0) == 0;
                    if (gpu_planned) {
                        uint64_t budget = r.gpu_budget_bytes > 0
                            ? r.gpu_budget_bytes
                            : static_cast<uint64_t>(
                                  static_cast<double>(gpu_free_bytes()) * 0.80);
                        // Same device-TOTAL formula as the ① state gate
                        // (review round 2 P1-3) — the two must not disagree.
                        engage_via_collapse = budget > 0 &&
                            r.estimated_device_total_bytes > budget;
                    } else {
                        // Mirror the state gate's CPU expression exactly:
                        // peak-host minus the output caches (tree/JSON) IS
                        // matchup + CPU state + 2× final strategy + process
                        // overhead, by construction in estimate_only().
                        const uint64_t gate_view =
                            r.estimated_peak_host_bytes
                          - r.estimated_strategy_tree_bytes
                          - r.estimated_json_bytes;
                        engage_via_collapse = r.host_budget_bytes > 0 &&
                            gate_view > r.host_budget_bytes;
                    }
                }
                const bool would_engage =
                    (args.decompose_runouts == "on") || engage_via_collapse;

                deepsolver::DecompositionOptions dopts =
                    resolve_decomposition_options(args);
                // Mirror the solve route's backend pick: collapse-driven
                // decomposition streams subgames on the GPU; forced-on-
                // enumerable runs parallel CPU subgames. (The estimator
                // itself falls back to CPU pricing when no CUDA device.)
                dopts.subgame_backend = engage_via_collapse
                    ? BackendType::GPU : BackendType::CPU;
                // Mirror the solve route's nav flag — extraction is a real
                // per-leaf cost the ETA must include for app solves.
                dopts.build_nav = args.emit_strategy_tree;
                deepsolver::DecompositionEstimate de =
                    deepsolver::estimate_decomposition(config, dopts);

                std::cout << ",\n  \"decompose\": {\n"
                          << "    \"ok\": " << json_bool(de.ok) << ",\n"
                          << "    \"would_engage\": " << json_bool(would_engage) << ",\n"
                          << "    \"leaves\": " << de.leaf_count << ",\n"
                          << "    \"lines\": " << de.line_count << ",\n"
                          << "    \"trunk_nodes\": " << de.trunk_nodes << ",\n"
                          << "    \"sweeps\": " << de.sweeps << ",\n"
                          << "    \"outer\": " << dopts.outer_iterations << ",\n"
                          << "    \"inner\": " << dopts.inner_iterations << ",\n"
                          << "    \"trunk_iters_per_sweep\": " << dopts.trunk_iterations_per_sweep << ",\n"
                          << "    \"warm_start\": " << json_bool(dopts.warm_start_subgames) << ",\n"
                          << "    \"per_sweep_seconds\": " << jsafe(de.per_sweep_seconds) << ",\n"
                          << "    \"pinned_leaves_predicted\": " << de.pinned_leaves_predicted << ",\n"
                          << "    \"total_seconds\": " << jsafe(de.total_seconds) << ",\n"
                          << "    \"spr\": " << jsafe(de.spr) << ",\n"
                          << "    \"quality_tier\": \"" << escape_json(de.quality_tier) << "\",\n"
                          << "    \"expected_exploit_lo_pct\": " << jsafe(de.expected_exploit_lo_pct) << ",\n"
                          << "    \"expected_exploit_hi_pct\": " << jsafe(de.expected_exploit_hi_pct) << ",\n"
                          << "    \"backend\": \"" << escape_json(de.backend_label) << "\"\n"
                          << "  }";
            }
            std::cout << "\n}\n";
            return 0;
        }

        // In --benchmark mode, suppress the per-iter stderr progress callback —
        // it sits inside the timed iteration loop and otherwise contaminates the
        // throughput measurement with logging overhead (POST_OPTIMIZATION_REVIEW
        // Finding 1: standard benchmark collapsed to ~60 iter/s vs ~110+ silent).
        SolverResult result;
        bool monolithic_ok = true;
        std::string monolithic_err;
        try {
            result = solver.solve((benchmark_mode || args.no_progress)
                                      ? ProgressCallback{} : progress);
        } catch (const std::exception& e) {
            // Roadmap ① (post-v1.9.0): a backend OOM on an enumerated tree
            // used to kill the whole run before --decompose-runouts could
            // engage (the routing below reads result.runout_approximated
            // AFTER the solve). The decomposed route manages its own bounded
            // memory, so let it recover spots the monolithic path cannot
            // allocate. Decompose off — or the decomposed solve also
            // failing — rethrows the original error unchanged.
            if (args.decompose_runouts != "auto" && args.decompose_runouts != "on") {
                throw;
            }
            monolithic_ok = false;
            monolithic_err = e.what();
            solver.discard_backend();
            std::cerr << "[decompose] monolithic solve failed ("
                      << monolithic_err << "); attempting decomposed fallback\n";
        }
        std::string backend_name = monolithic_ok ? solver.backend_name()
                                                 : std::string("none");

        uint32_t target_node = 0;
        // 2026-10-07: a runout card that is not its orbit's representative is
        // shown through the suit permutation, as --serve shows it.
        SuitPerm history_view = {0, 1, 2, 3};
        if (monolithic_ok) {
            // Process history navigation
            if (!args.history.empty()) {
                target_node = solver.navigate_to_node(args.history, false, &history_view);
                if (target_node == Solver::kInvalidNode) {
                    throw std::invalid_argument(
                        "--history '" + args.history + "' is not a node of this tree");
                }
                result.action_labels = solver.get_action_labels_at(target_node);
                result.global_strategy = solver.extract_global_strategy_at(target_node);
                result.combo_strategies = solver.extract_combo_strategies_at(target_node);
                if (!is_identity(history_view)) {
                    for (auto& cs : result.combo_strategies) {
                        cs.first = permute_combo_key(cs.first, history_view);
                    }
                }
            }

            // Acting player + opponent range (for UI view switcher)
            result.acting_player = solver.acting_player_at(target_node);
            auto opp = solver.extract_opponent_range_at(target_node);
            result.opponent_side = opp.opponent;
            result.opponent_range = std::move(opp.labels);

            // Target combo analysis (a specific combo names the dealt world:
            // look it up in the solved one).
            if (!args.target_combo.empty()) {
                std::string target = args.target_combo;
                if (target.size() == 4 && !is_identity(history_view)) {
                    SuitPerm inv;
                    for (uint8_t s = 0; s < 4; ++s) inv[history_view[s]] = s;
                    target = permute_combo_key(target, inv);
                }
                result.target_analysis = solver.analyze_combo(target, target_node);
                result.target_analysis.combo_str = args.target_combo;
                result.has_target = true;
            }
        }

        // ── Stage 5: runout decomposition route ──────────────────────────────
        // When the monolithic build collapsed the turn (rainbow/huge → the amber
        // "runout_approximated" path) OR the caller forced it, re-solve via the
        // flop trunk + per-turn-card subgames so turn/river get REAL equity under
        // bounded memory, and stitch the per-node strategies into the SAME nav
        // cache the UI already consumes. The collapsed solve above is cheap (it
        // collapsed to a tiny tree), so reading result.runout_approximated to
        // decide costs almost nothing. Default-off ⇒ legacy path byte-identical.
        deepsolver::DecomposedResult decomp;
        bool decomposed = false;
        // A failed monolithic solve counts as "approximated": the board could
        // not enumerate within budget, which is exactly the case decomposition
        // exists for (and the only way we reach here with !monolithic_ok).
        const bool treat_as_approximated =
            result.runout_approximated || !monolithic_ok;
        const bool want_decompose =
            (args.decompose_runouts == "on") ||
            (args.decompose_runouts == "auto" && treat_as_approximated);
        if (want_decompose) {
            // Roadmap ④: iteration budget resolved by the shared helper
            // (dev defaults → --decompose-* CLI presets → DEEPSOLVER_DECOMP_*
            // env). Same resolver the --estimate-only pre-flight prices.
            deepsolver::DecompositionOptions o = resolve_decomposition_options(args);
            o.build_nav            = args.emit_strategy_tree;
            o.nav_max_player_depth = 8;
            o.nav_max_nodes        = config.memory_budget.strategy_tree_max_nodes;  // 0 = unlimited
            if (treat_as_approximated) {
                // Rainbow/huge: adaptive GPU streaming. cap = -1 ⇒ pin as many
                // turn subgames resident as the user's FREE VRAM allows (measured
                // at runtime so it never OOMs — not every GPU has 32 GB), skipping
                // the matchup re-upload for pinned leaves; stream the rest. (No
                // CUDA → subgames fall back to CPU, still correct.)
                o.subgame_backend  = BackendType::GPU;
                o.gpu_resident_cap = -1;
            } else {
                // Forced on an enumerable board: parallel CPU subgames (better
                // quality, already fast — no GPU benefit there).
                o.subgame_backend = BackendType::CPU;
                o.cache_subgames  = true;
            }
            // Exception-guarded: a mid-decompose throw (typical: another app
            // claims VRAM mid-run and a streamed leaf's cudaMalloc fails) must
            // degrade to the monolithic result we already hold — not kill the
            // run. Leaving `decomposed=false` reuses the decomp.ok=false
            // handling below, including the !monolithic_ok rethrow.
            try {
                decomp = deepsolver::solve_decomposed(config, o);
            } catch (const std::exception& e) {
                decomp.ok = false;
                std::cerr << "[decompose] solve_decomposed threw ("
                          << e.what() << "); keeping the monolithic result.\n";
            }
            if (decomp.ok) {
                // Roadmap ③ instrumentation: which leaves actually warm-started
                // (streamed leaves past the VRAM pin budget stay cold), so a
                // partial warm-start never reads as a full one.
                std::cerr << "[decompose] outer=" << decomp.outer_iterations_run
                          << " inner=" << o.inner_iterations
                          << " trunk_iters=" << decomp.trunk_iterations_run
                          << " leaves=" << decomp.leaf_count
                          << " pinned=" << decomp.gpu_cap_used
                          << " warm_leaves=" << decomp.warm_start_leaves
                          << " warm_start=" << (o.warm_start_subgames ? "on" : "off")
                          << " exploit=" << decomp.exploitability_pct << "%\n";
                decomposed = true;
                result.runout_approximated     = false;  // the whole point.
                result.exploitability_pct      = decomp.exploitability_pct;
                result.exploitability_computed = true;
                // Roadmap ④ (desktop e2e finding): the UI badge read
                // "81.91% in 2 iter" — outer sweep count undersells the run.
                // trunk_iterations_run (outer × K) is the number comparable
                // to a monolithic solve's iteration count (see
                // DecomposedResult docs), so report that.
                result.iterations_run          = decomp.trunk_iterations_run;
                backend_name = (o.subgame_backend == BackendType::GPU)
                                   ? "decomposed-gpu" : "decomposed-cpu";
                // Align the top-level "current node" view with the stitched nav
                // cache (root unless a history path was requested).
                auto it = decomp.strategy_tree.find(args.history);
                if (it != decomp.strategy_tree.end()) {
                    const auto& e = it->second;
                    if (!e.acting.empty())           result.acting_player    = e.acting;
                    if (!e.action_labels.empty())    result.action_labels    = e.action_labels;
                    if (!e.global_strategy.empty())  result.global_strategy  = e.global_strategy;
                    if (!e.combo_strategies.empty()) result.combo_strategies = e.combo_strategies;
                    result.opponent_side  = e.opponent_side;
                    result.opponent_range = e.opponent_range;
                }
            } else {
                std::cerr << "[decompose] solve_decomposed failed (ok=false); "
                             "keeping the monolithic result.\n";
            }
        }

        // No monolithic result to fall back on: the solve threw and the
        // decomposed route didn't rescue it. Surface the original error.
        if (!monolithic_ok && !decomposed) {
            throw std::runtime_error(monolithic_err);
        }
        if (!monolithic_ok) {
            result.resources.fallback_reason =
                "Monolithic solve failed (" + monolithic_err +
                "); recovered via runout decomposition.";
        }

        // Build strategy tree for client-side navigation cache (Route A).
        // Benchmarks can disable this to avoid measuring large JSON output.
        std::map<std::string, deepsolver::Solver::StrategyTreeEntry> strategy_tree;
        const std::map<std::string, deepsolver::Solver::StrategyTreeEntry>* strategy_tree_ptr = nullptr;
        std::vector<std::pair<std::string, uint32_t>> pack_chances;   // --flop-pack
        if (decomposed && args.emit_strategy_tree) {
            // Stitched trunk + per-turn-card subgames (built in the route above).
            strategy_tree = std::move(decomp.strategy_tree);
            strategy_tree_ptr = &strategy_tree;
            result.resources.strategy_tree_emitted_nodes =
                static_cast<uint32_t>(strategy_tree.size());
            result.resources.strategy_tree_truncated = decomp.strategy_tree_truncated;
        } else if (args.emit_strategy_tree) {
            // Phase 3: pick the explicit mode if --strategy-tree-evs was set,
            // otherwise honor --no-strategy-tree-evs (NONE) or default to
            // VISIBLE (only emitted nodes cache an EV vector).
            using Mode = deepsolver::Solver::StrategyTreeEvMode;
            Mode ev_mode = Mode::VISIBLE;
            if (args.strategy_tree_ev_mode == "none" || !args.emit_strategy_tree_evs) {
                ev_mode = Mode::NONE;
            } else if (args.strategy_tree_ev_mode == "full") {
                ev_mode = Mode::FULL;
            } else {
                ev_mode = Mode::VISIBLE;
            }
            // Sprint 1: surface truncation back into result.resources so the
            // UI can show a "tree truncated" badge instead of silently
            // dropping branches.
            //
            // Polish #4: read max_nodes from result.resources (NOT args)
            // because the JSON-cap auto-action inside solver.solve() may
            // have lowered it. Using args here would build the full tree
            // and silently exceed the JSON budget the user set.
            bool tree_truncated = false;
            const uint32_t effective_max_nodes =
                result.resources.strategy_tree_max_nodes > 0
                    ? result.resources.strategy_tree_max_nodes
                    : args.strategy_tree_max_nodes;
            strategy_tree = args.flop_pack
                ? solver.build_strategy_tree(
                      /*max_player_depth=*/64, ev_mode, /*max_nodes=*/0,
                      &tree_truncated, 0, &pack_chances)
                : solver.build_strategy_tree(
                      /*max_player_depth=*/8, ev_mode,
                      /*max_nodes=*/effective_max_nodes, &tree_truncated);
            strategy_tree_ptr = &strategy_tree;
            result.resources.strategy_tree_emitted_nodes =
                static_cast<uint32_t>(strategy_tree.size());
            result.resources.strategy_tree_truncated = tree_truncated;
        }

        // Benchmark-truth PR-1: capture the OS-reported peak working set once,
        // right before serialization — every allocation phase (tree, matchup,
        // backend state, strategy tree) has already happened by now.
        result.resources.measured_peak_rss_bytes = query_peak_rss_bytes();
        // Benchmark contract: tree provenance as one enum-like string, so
        // no consumer ever has to reconstruct it from two booleans.
        result.resources.tree_mode = decomposed
            ? "decomposed"
            : (result.runout_approximated ? "collapsed" : "enumerated");

        // Polish #2: in --benchmark mode, replace the standard JSON output
        // with a compact benchmark report so callers can grep perf metrics
        // without parsing the full 24 MB strategy tree blob.
        if (benchmark_mode) {
            const double iter_ms  = static_cast<double>(result.timing.iterations_ms);
            const uint64_t tree_nodes = result.timing.tree_nodes;
            const double iters_per_sec = iter_ms > 0
                ? (static_cast<double>(result.iterations_run) / (iter_ms / 1000.0))
                : 0.0;
            const double nodes_per_sec = iter_ms > 0
                ? (static_cast<double>(tree_nodes) * static_cast<double>(result.iterations_run) / (iter_ms / 1000.0))
                : 0.0;
            // Backend-specific memory accounting (benchmark-truth PR-1).
            // Pre-change, this sum always charged estimated_cpu_state_bytes —
            // GPU benchmarks reported CPU state they never allocate and no
            // VRAM cost at all. Split by what the executing backend touches:
            //   CPU: host matchup + CPU state (incl. levelized extra) + output
            //   GPU: device state + device matchup upload (VRAM), plus the
            //        host-side matchup tables (still materialized by
            //        precompute_matchups — A4-host) + output (host aux).
            const auto& rr = result.resources;
            // GPT Phase-0 review P1-2: "decomposed-gpu"/"decomposed-cpu" do
            // NOT start with "CUDA" — classify decomposed runs as their own
            // backend_class instead of silently binning them as cpu. Their
            // timing/resources still describe the monolithic PREFIX solve
            // (the decomposition route only overwrites strategy/exploit/
            // iterations), so the memory block is flagged, not trusted.
            const bool is_gpu_backend = backend_name.rfind("CUDA", 0) == 0;
            const std::string backend_class = decomposed
                ? backend_name  // "decomposed-gpu" | "decomposed-cpu"
                : (is_gpu_backend ? "gpu" : "cpu");
            const uint64_t output_bytes =
                rr.estimated_strategy_tree_bytes + rr.estimated_json_bytes;
            // Device TOTAL (state + matchup upload + tree/levels + reserve)
            // — same number the VRAM ceiling gates on.
            const uint64_t est_vram_bytes = is_gpu_backend
                ? (rr.estimated_device_total_bytes > 0
                       ? rr.estimated_device_total_bytes
                       : rr.estimated_gpu_state_bytes + rr.estimated_gpu_matchup_bytes)
                : 0;
            const uint64_t est_host_bytes = is_gpu_backend
                ? (rr.estimated_matchup_bytes + output_bytes)
                : (rr.estimated_matchup_bytes + rr.estimated_cpu_state_bytes
                   + output_bytes);
            const double to_mb = 1.0 / (1024.0 * 1024.0);
            const double mem_est_mb =
                static_cast<double>(est_host_bytes + est_vram_bytes) * to_mb;
            const uint64_t peak_rss_bytes = rr.measured_peak_rss_bytes;

            std::cout << "{\n"
                      << "  \"schema_version\": 2,\n"
                      << "  \"benchmark\": \"" << escape_json(args.benchmark) << "\",\n"
                      << "  \"board\": \"" << escape_json(args.board_str) << "\",\n"
                      << "  \"backend\": \"" << escape_json(backend_name) << "\",\n"
                      << "  \"iterations_run\": " << result.iterations_run << ",\n"
                      << "  \"exploitability_pct\": " << result.exploitability_pct << ",\n"
                      << "  \"iterations_per_sec\": " << iters_per_sec << ",\n"
                      << "  \"nodes_per_sec\": " << nodes_per_sec << ",\n"
                      << "  \"memory_estimate_mb\": " << mem_est_mb << ",\n"
                      // Tree-state provenance (benchmark contract): a collapsed
                      // or decomposed run must never be read as an enumerated
                      // baseline.
                      << "  \"tree_mode\": \"" << escape_json(rr.tree_mode) << "\",\n"
                      << "  \"runout_approximated\": "
                      << (result.runout_approximated ? "true" : "false") << ",\n"
                      << "  \"decomposed\": " << (decomposed ? "true" : "false") << ",\n"
                      << "  \"terminal_representation\": \""
                      << escape_json(rr.terminal_representation) << "\",\n"
                      << "  \"host_dense_matchup\": "
                      << (rr.host_dense_matchup ? "true" : "false") << ",\n"
                      << "  \"canonical_combos\": " << rr.canonical_combos << ",\n"
                      << "  \"live_combos\": " << rr.live_combos << ",\n"
                      << "  \"player_nodes\": " << rr.player_nodes << ",\n"
                      << "  \"threads_requested\": " << args.cpu_threads << ",\n"
                      << "  \"memory\": {\n"
                      << "    \"backend_class\": \"" << escape_json(backend_class) << "\",\n"
                      // On decomposed runs every number below describes the
                      // monolithic prefix solve, NOT the decomposition.
                      << "    \"telemetry_scope\": \""
                      << (decomposed ? "monolithic_prefix" : "solve") << "\",\n"
                      << "    \"estimated_host_mb\": "
                      << static_cast<double>(est_host_bytes) * to_mb << ",\n"
                      << "    \"estimated_peak_host_mb\": "
                      << static_cast<double>(rr.estimated_peak_host_bytes) * to_mb << ",\n"
                      << "    \"estimated_vram_mb\": "
                      << static_cast<double>(est_vram_bytes) * to_mb << ",\n"
                      << "    \"estimated\": {\n"
                      << "      \"matchup_host_mb\": "
                      << static_cast<double>(rr.estimated_matchup_bytes) * to_mb << ",\n"
                      << "      \"cpu_state_mb\": "
                      << static_cast<double>(rr.estimated_cpu_state_bytes) * to_mb << ",\n"
                      << "      \"gpu_state_mb\": "
                      << static_cast<double>(rr.estimated_gpu_state_bytes) * to_mb << ",\n"
                      << "      \"gpu_matchup_mb\": "
                      << static_cast<double>(rr.estimated_gpu_matchup_bytes) * to_mb << ",\n"
                      << "      \"device_total_mb\": "
                      << static_cast<double>(rr.estimated_device_total_bytes) * to_mb << ",\n"
                      << "      \"overhead_mb\": "
                      << static_cast<double>(rr.estimated_overhead_bytes) * to_mb << ",\n"
                      << "      \"output_mb\": "
                      << static_cast<double>(output_bytes) * to_mb << "\n"
                      << "    },\n"
                      << "    \"measured\": {\n"
                      << "      \"peak_rss_mb\": "
                      << static_cast<double>(peak_rss_bytes) * to_mb << ",\n"
                      << "      \"rss_after_prepare_mb\": "
                      << static_cast<double>(rr.measured_rss_after_prepare_bytes) * to_mb << ",\n"
                      << "      \"rss_after_iterations_mb\": "
                      << static_cast<double>(rr.measured_rss_after_iterations_bytes) * to_mb << ",\n"
                      << "      \"rss_after_finalize_mb\": "
                      << static_cast<double>(rr.measured_rss_after_finalize_bytes) * to_mb << ",\n"
                      << "      \"peak_vram_mb\": "
                      << static_cast<double>(rr.measured_peak_vram_bytes) * to_mb << ",\n"
                      << "      \"backend_state_mb\": "
                      << static_cast<double>(rr.allocated_state_bytes) * to_mb << ",\n"
                      << "      \"device_total_mb\": "
                      << static_cast<double>(rr.allocated_device_total_bytes) * to_mb << "\n"
                      << "    }\n"
                      << "  },\n"
                      << "  \"tree_nodes\": " << tree_nodes << ",\n"
                      << "  \"cpu\": {\n"
                      << "    \"simd\": \"" << escape_json(result.resources.cpu_simd) << "\",\n"
                      << "    \"threads\": " << result.resources.cpu_threads_effective << ",\n"
                      << "    \"backend_kind\": \"" << escape_json(result.resources.cpu_backend_kind) << "\"\n"
                      << "  },\n";
            std::cout << "  \"cpu_diagnostics\": ";
            write_cpu_diagnostics_json(
                std::cout, result.cpu_diagnostics, "  ");
            std::cout << ",\n"
                      << "  \"timing\": {\n"
                      << "    \"total_ms\": " << result.timing.total_ms << ",\n"
                      << "    \"tree_build_ms\": " << result.timing.tree_build_ms << ",\n"
                      << "    \"backend_prepare_ms\": " << result.timing.backend_prepare_ms << ",\n"
                      << "    \"iterations_ms\": " << result.timing.iterations_ms << ",\n"
                      << "    \"phase_compute_strategy_ms\": "
                      << result.timing.phase_compute_strategy_ms << ",\n"
                      << "    \"phase_apply_discount_ms\": "
                      << result.timing.phase_apply_discount_ms << ",\n"
                      << "    \"phase_forward_pass_ms\": "
                      << result.timing.phase_forward_pass_ms << ",\n"
                      << "    \"phase_backward_pass_oop_ms\": "
                      << result.timing.phase_backward_pass_oop_ms << ",\n"
                      << "    \"phase_backward_pass_ip_ms\": "
                      << result.timing.phase_backward_pass_ip_ms << ",\n"
                      << "    \"phase_backward_showdown_cpu_ms\": "
                      << result.timing.phase_backward_showdown_cpu_ms << ",\n"
                      << "    \"phase_backward_fold_cpu_ms\": "
                      << result.timing.phase_backward_fold_cpu_ms << ",\n"
                      << "    \"finalize_ms\": " << result.timing.finalize_ms << ",\n"
                      << "    \"postsolve_ms\": " << result.timing.postsolve_ms << "\n"
                      << "  }\n"
                      << "}\n";
        } else {
            // Output JSON to stdout (with the strategy tree appended).
            deepsolver::Solver::NodeInfo shown_node;
            if (monolithic_ok) {
                shown_node = solver.node_info(target_node);
                if (!is_identity(history_view)) permute_node_info(shown_node, history_view);
            }
            std::string out_json =
                result_to_json(result, args, backend_name, strategy_tree_ptr,
                               monolithic_ok ? &shown_node : nullptr);
            // --serve on a decomposed result: the stitched tree lives in the
            // response only — node queries would read the collapsed prefix
            // solve, so no session is offered.
            const bool session = args.serve && monolithic_ok && !decomposed;
            if (args.serve) {
                const std::string head = "\"status\": \"success\",\n";
                const std::size_t pos = out_json.find(head);
                if (pos != std::string::npos) {
                    out_json.insert(pos + head.size(),
                        std::string("  \"session\": ") + (session ? "true" : "false") + ",\n");
                }
            }
            if (!pack_chances.empty()) {
                std::string ranges = "  \"chance_ranges\": {";
                for (std::size_t i = 0; i < pack_chances.size(); ++i) {
                    ranges += std::string(i ? ",\n    \"" : "\n    \"") +
                              escape_json(pack_chances[i].first) + "\": " +
                              ranges_json(solver, pack_chances[i].second, {0, 1, 2, 3});
                }
                ranges += "\n  },\n";
                const std::string head = "\"status\": \"success\",\n";
                const std::size_t pos = out_json.find(head);
                if (pos != std::string::npos) out_json.insert(pos + head.size(), ranges);
            }
            // Review round 2: serializing a large strategy tree into the
            // ostringstream above IS a real host-memory phase — re-sample
            // the peak after building the string and patch the token so
            // measured_peak_rss covers serialization too. The token is our
            // own fixed format, so first-occurrence replace is exact.
            const uint64_t rss_final = query_peak_rss_bytes();
            if (rss_final > result.resources.measured_peak_rss_bytes) {
                char oldtok[64], newtok[64];
                snprintf(oldtok, sizeof(oldtok),
                         "\"measured_peak_rss_bytes\": %llu",
                         static_cast<unsigned long long>(
                             result.resources.measured_peak_rss_bytes));
                snprintf(newtok, sizeof(newtok),
                         "\"measured_peak_rss_bytes\": %llu",
                         static_cast<unsigned long long>(rss_final));
                const std::size_t pos = out_json.find(oldtok);
                if (pos != std::string::npos) {
                    out_json.replace(pos, std::strlen(oldtok), newtok);
                }
            }
            std::cout << out_json;
            if (args.serve) {
                std::cout << "\n" << kServeEnd << "\n" << std::flush;
                if (session) {
                    solver.release_backend();   // CPU state / VRAM no longer needed
                    serve_loop(solver);
                }
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "{\"status\": \"error\", \"message\": \""
                  << escape_json(e.what()) << "\"}\n";
        return 1;
    }

    return 0;
}
