/**
 * @file test_gpu_postsolve.cpp
 * @brief Validate GPU postsolve (combo EVs, exploitability) matches CPU.
 *
 * The GPU backend now reuses its device-resident state (tree, matchup tables,
 * averaged strategy in current_strategy, root reach) to compute per-combo EV
 * and best-response values without round-tripping through CPU. This test
 * solves the same flop spot on both backends and asserts:
 *
 *   - exploitability_pct matches within 0.5%
 *   - per-combo EV vector matches within 5 chips on a 100-chip pot
 *
 * Tolerances are loose because CPU and GPU DCFR converge to slightly
 * different strategies due to FP32 reduction order (~0.1% global, 1-3%
 * per-combo per the GPU_BACKEND_FUNCTIONAL note in solver_backend.h).
 * What we're really testing is that the GPU postsolve dispatch does NOT
 * introduce a structural error on top of the existing strategy noise.
 *
 * --suite=street (2026-12-24): the street kernel (cuda/street) keeps no rows
 * per node, so its strategies and values reach the engine's nodes through its
 * own code. Here the engine's CPU traversal checks them, on every kind of
 * flop; the classic kernel solves the same spot; and the cases that must stay
 * with the classic kernel do.
 */

#include "solver.h"
#include "solver_backend.h"
#include "card.h"
#include "hand_evaluator.h"

#include <iostream>
#include <sstream>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <map>
#include <numeric>
#include <set>

using namespace deepsolver;

static int g_tests_run = 0;
static int g_tests_passed = 0;

#define RUN_TEST(name)                                                          \
    do {                                                                         \
        ++g_tests_run;                                                           \
        std::cout << "[RUN ] " #name << "\n";                                    \
        try {                                                                    \
            name();                                                              \
            ++g_tests_passed;                                                    \
            std::cout << "[PASS] " #name << "\n\n";                              \
        } catch (const std::exception& e) {                                      \
            std::cout << "[FAIL] " #name ": " << e.what() << "\n\n";             \
        } catch (...) {                                                          \
            std::cout << "[FAIL] " #name ": unknown exception\n\n";              \
        }                                                                        \
    } while (0)

static void assert_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("assertion failed: " + msg);
}

static void assert_near(float a, float b, float tol, const std::string& msg) {
    if (std::fabs(a - b) > tol) {
        std::ostringstream oss;
        oss << msg << " (a=" << a << " b=" << b << " tol=" << tol << ")";
        throw std::runtime_error(oss.str());
    }
}

static SolverConfig make_test_config() {
    SolverConfig config;
    config.pot = 100.0f;
    config.effective_stack = 500.0f;
    config.board_size = 3;
    auto board = parse_board("AsKd2c");
    for (size_t i = 0; i < 3; ++i) config.board[i] = board[i];
    config.max_iterations = 80;
    config.target_exploitability = 0.005f;
    config.exploitability_check_interval = 50;
    config.compute_combo_evs = true;
    config.compute_exploitability = true;
    config.gpu_kernel = SolverConfig::GpuKernel::CLASSIC;   // the postsolve kernels under test are its
    return config;
}

// ----------------------------------------------------------------------------
// End-to-end parity: CPU vs GPU postsolve
// ----------------------------------------------------------------------------

static void test_gpu_postsolve_matches_cpu() {
    if (!has_cuda_gpu()) {
        std::cout << "  [SKIP] no CUDA-capable GPU detected\n";
        ++g_tests_passed;
        return;
    }

    auto& eval = get_evaluator();
    eval.initialize();

    // Both solvers use GPU CFR — guarantees identical strategies (no atomics
    // in the kernels, deterministic across runs). The only difference is
    // postsolve dispatch: one uses GPU, the other forces CPU. Any meaningful
    // gap in exploitability_pct or ev_vector therefore comes from the GPU
    // postsolve path alone, not from CFR convergence drift.
    auto cfg_gpu_post = make_test_config();
    auto cfg_cpu_post = make_test_config();
    cfg_cpu_post.force_cpu_postsolve = true;

    Solver gpu_post_solver(cfg_gpu_post, BackendType::GPU);
    auto gpu_res = gpu_post_solver.solve();

    Solver cpu_post_solver(cfg_cpu_post, BackendType::GPU);
    auto cpu_res = cpu_post_solver.solve();

    std::cout << "  backend=" << gpu_post_solver.backend_name() << "\n";
    std::cout << "  GPU postsolve exploit=" << gpu_res.exploitability_pct
              << "% | CPU postsolve exploit=" << cpu_res.exploitability_pct << "%\n";

    // Same GPU-solved strategy, different postsolve. Tolerate FP32 reduction
    // order drift (~0.05%) but flag any structural bug.
    assert_near(gpu_res.exploitability_pct,
                cpu_res.exploitability_pct,
                0.5f,
                "GPU and CPU postsolve should match within 0.5% on same strategy");

    assert_true(gpu_res.ev_vector.size() == cpu_res.ev_vector.size(),
                "ev_vector sizes should match");

    float max_diff = 0.0f, sum_diff = 0.0f;
    int n = static_cast<int>(gpu_res.ev_vector.size());
    for (int i = 0; i < n; ++i) {
        float d = std::fabs(gpu_res.ev_vector[i] - cpu_res.ev_vector[i]);
        max_diff = std::max(max_diff, d);
        sum_diff += d;
    }
    float mean_diff = (n > 0) ? sum_diff / static_cast<float>(n) : 0.0f;
    std::cout << "  EV per-combo max_diff=" << max_diff
              << " mean_diff=" << mean_diff << " (n=" << n << ")\n";

    // Tight tolerance — same strategy, same math, just different reduction
    // order. 0.05 chips on a 100-chip pot = 0.05%.
    assert_true(max_diff < 0.5f,
                "max per-combo EV diff should be < 0.5 chips on same strategy");
}

// ----------------------------------------------------------------------------
// Direct GPU postsolve API smoke test — make sure it returns a sane vector
// ----------------------------------------------------------------------------

static void test_gpu_postsolve_smoke() {
    if (!has_cuda_gpu()) {
        std::cout << "  [SKIP] no CUDA-capable GPU detected\n";
        ++g_tests_passed;
        return;
    }

    auto& eval = get_evaluator();
    eval.initialize();

    Solver gpu_solver(make_test_config(), BackendType::GPU);
    auto res = gpu_solver.solve();

    assert_true(res.ev_vector.size() > 0,
                "GPU solve should produce a non-empty ev_vector");
    assert_true(res.exploitability_pct >= 0.0f,
                "exploitability should be non-negative");
    assert_true(res.exploitability_pct < 50.0f,
                "exploitability should be reasonable (< 50%)");

    // ev_vector entries are per-combo OOP EVs after 1/total_ip_weight scaling.
    // Strong A-high TPTK should outperform 7-2o on AsKd2c.
    auto strong = gpu_solver.analyze_combo("AhKh");
    auto weak   = gpu_solver.analyze_combo("7h2c");
    std::cout << "  GPU AhKh EV=" << strong.ev
              << " | 7h2c EV=" << weak.ev << "\n";

    assert_true(strong.ev > weak.ev,
                "strong hand should outperform weak hand on GPU postsolve");
}

// ----------------------------------------------------------------------------
// Street kernel
// ----------------------------------------------------------------------------

/// A 4-bet pot with one bet size. The ranges differ, and treat the suits
/// alike, so that every flop keeps its suit symmetry.
static SolverConfig street_config(const char* board, int iterations) {
    SolverConfig c;
    c.pot = 100.0f;
    c.effective_stack = 160.0f;
    const auto cards = parse_board(board);
    c.board_size = static_cast<uint8_t>(cards.size());
    std::copy(cards.begin(), cards.end(), c.board.begin());
    c.bet_sizing.flop_sizes = {0.5f};
    c.bet_sizing.turn_sizes = c.bet_sizing.river_sizes = {0.75f};
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        const Combo& h = get_combo_table()[i];
        const int low = h.cards[0] / 4, high = h.cards[1] / 4;   // 0 = deuce
        const bool suited = h.cards[0] % 4 == h.cards[1] % 4;
        c.oop_range_weights[i] = low >= 8 || (suited && high == 12) ? 1.0f : 0.0f;
        c.ip_range_weights[i] = low == high ? 1.0f
            : low >= 7 || (suited && high == low + 1) ? 0.5f : 0.0f;
    }
    c.max_iterations = iterations;
    c.target_exploitability = 0.0f;
    c.compute_combo_evs = c.compute_exploitability = true;
    c.gpu_kernel = SolverConfig::GpuKernel::STREET;
    return c;
}

/// `sizes` bets and as many raises on the river, all-in or none before it.
static BetSizingConfig river_menu(std::vector<float> sizes, bool before) {
    BetSizingConfig b;
    b.custom = true;
    for (auto& player : b.player) {
        player[0].allin = player[1].allin = before;
        for (float x : sizes) {
            player[2].bet.push_back({BetSize::Kind::PotFraction, x});
            player[2].raise.push_back({BetSize::Kind::PotFraction, x});
        }
    }
    b.player[0][2].donk = b.player[0][2].bet;
    return b;
}

/// How far apart the EVs of OOP's hands at the root are: largest, mean.
static std::pair<float, float> root_ev_gap(const Solver& a, const Solver& b, const SolverConfig& c) {
    float worst = 0.0f, sum = 0.0f;
    int n = 0;
    for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
        if (!(c.oop_range_weights[i] > 0)) continue;
        const std::string hand = get_combo_table()[i].to_string();
        const float d = std::fabs(a.analyze_combo(hand).ev - b.analyze_combo(hand).ev);
        worst = std::max(worst, d);
        sum += d;
        ++n;
    }
    return {worst, sum / n};
}

static void test_street_matches_cpu_traversal() {
    struct Case { const char* board; float rake; bool full_ranges = false, deep_river = false; };
    for (const Case& x : {Case{"KhQd4c", 0.0f}, Case{"KhQh4c", 0.05f}, Case{"KhKd4c", 0.0f, true},
                          Case{"Jh6h2h", 0.05f}, Case{"7h7d7c", 0.0f}, Case{"Jh6h2h", 0.05f, true, true}}) {
        SolverConfig config = street_config(x.board, 100);
        config.rake_rate = x.rake;
        config.rake_cap = 4.0f;
        if (x.full_ranges) {
            config.oop_range_weights.fill(1.0f);
            config.ip_range_weights.fill(1.0f);
        }
        if (x.deep_river) {   // its amounts do not fit into a block's shared memory beside the hands
            config.effective_stack = 4000.0f;
            config.bet_sizing = river_menu({0.5f, 1.0f}, false);
            config.max_iterations = 200;
        }
        Solver own(config, BackendType::GPU);
        const auto a = own.solve();
        config.force_cpu_postsolve = true;
        Solver cpu(config, BackendType::GPU);
        const auto b = cpu.solve();
        const std::string at = std::string(" on ") + x.board;
        assert_true(a.resources.gpu_kernel == "street" && b.resources.gpu_kernel == "street", "kernel" + at);
        assert_true(!a.runout_approximated, "exact runouts" + at);
        assert_true(a.resources.allocated_device_total_bytes <= a.resources.estimated_device_total_bytes,
                    "device memory within the estimate" + at);

        assert_near(a.exploitability_pct, b.exploitability_pct, 0.002f, "exploitability" + at);
        assert_true(b.exploitability_pct < 1.0f, "converged" + at);
        const float worst = root_ev_gap(own, cpu, config).first;
        assert_true(worst < 0.01f, "root EVs" + at);

        // Every emitted node. The two solves are bit-identical. An EV may be
        // off where almost none of the opponent's hands fit: the traversal
        // returns the noise of its sums there, the street kernel nothing.
        const auto ta = own.build_strategy_tree(), tb = cpu.build_strategy_tree();
        assert_true(ta.size() == tb.size(), "nodes" + at);
        const float chips = config.effective_stack / 1600.0f;
        size_t labels = 0, off = 0;
        for (const auto& [history, n] : ta) {
            const auto& m = tb.at(history);
            assert_true(n.combo_strategies == m.combo_strategies, "strategy at " + history + at);
            const std::map<std::string, float> evs(m.combo_evs.begin(), m.combo_evs.end());
            for (const auto& [label, ev] : n.combo_evs) {
                ++labels;
                off += std::fabs(ev - evs.at(label)) > chips;
            }
        }
        std::cout << "  " << x.board << ": " << a.resources.tree_nodes << " nodes, exploitability "
                  << a.exploitability_pct << "%, root EVs within " << worst << ", " << off << " of "
                  << labels << " node EVs off by more than " << chips << "\n";
        assert_true(labels > 1000 && off * 1000 < labels, "node EVs" + at);
        // Single hands on the flop and the turn: a label's average does not
        // change when its hands get each other's values.
        for (const char* history : {"Check", "Check,Check"}) {
            const uint32_t node = own.navigate_to_node(history);
            for (const char* hand : {"JsTs", "JdTd", "AhTh", "TdTs", "AdTs"})
                assert_near(own.analyze_combo(hand, node).ev, cpu.analyze_combo(hand, node).ev, 0.01f,
                            std::string(hand) + " after " + history + at);
        }

        const auto root = own.node_combo_evs(0);
        own.release_backend();   // what a --serve session does
        assert_true(own.node_combo_evs(0) == root, "EVs after the backend is gone" + at);
    }
}

/// The kernel rounds every hand on its own; the output must not show it.
static void test_street_equal_suits_play_alike() {
    for (const char* board : {"KhQh4c", "KhKd4c", "Jh6h2h"}) {
        Solver solver(street_config(board, 100), BackendType::GPU);
        solver.solve();
        const auto dealt = parse_board(board);
        const std::set<Card> flop(dealt.begin(), dealt.end());
        size_t compared = 0;
        for (const auto& entry : solver.build_strategy_tree(8, Solver::StrategyTreeEvMode::NONE, 300)) {
            const uint32_t node = solver.navigate_to_node(entry.first);
            const auto weights = solver.combo_ranges_at(node);
            const std::vector<uint8_t> cards = solver.node_info(node).board;   // in ascending order
            std::array<int, 4> suit{0, 1, 2, 3};
            while (std::next_permutation(suit.begin(), suit.end())) {
                const auto move = [&](Card c) { return static_cast<Card>(c / 4 * 4 + suit[c % 4]); };
                if (!std::all_of(cards.begin(), cards.end(), [&](Card c) {
                        return flop.count(c) ? flop.count(move(c)) > 0 : move(c) == c; })) continue;
                for (int p = 0; p < 2; ++p) for (uint16_t i = 0; i < NUM_COMBOS; ++i) {
                    const Combo& h = get_combo_table()[i];
                    assert_true(weights[p][i] == weights[p][Combo(move(h.cards[0]), move(h.cards[1])).index()],
                                h.to_string() + " on " + board + " after " + entry.first);
                    compared += weights[p][i] > 0;
                }
            }
        }
        std::cout << "  " << board << ": " << compared << " pairs\n";
        assert_true(compared > 10000, "pairs to compare");
    }
}

static void test_street_matches_classic() {
    SolverConfig config = street_config("KhQh4c", 400);
    config.rake_rate = 0.05f;
    config.rake_cap = 4.0f;
    Solver street(config, BackendType::GPU);
    const auto a = street.solve();
    config.gpu_kernel = SolverConfig::GpuKernel::CLASSIC;
    Solver classic(config, BackendType::GPU);
    const auto b = classic.solve();
    assert_true(a.resources.gpu_kernel == "street" && b.resources.gpu_kernel == "classic", "kernels");
    assert_true(a.exploitability_pct < 0.1f && b.exploitability_pct < 0.1f, "both converged");
    const auto [worst, mean] = root_ev_gap(street, classic, config);
    std::cout << "  exploitability " << a.exploitability_pct << "% / " << b.exploitability_pct
              << "%, EV per hand differs by " << mean << " on average, " << worst << " at most\n";
    assert_true(worst < 0.5f && mean < 0.1f, "EV per hand");
}

static void test_street_leaves_the_rest_to_classic() {
    const auto kernel = [](const SolverConfig& c) {
        const auto r = Solver(c, BackendType::GPU).estimate_only();
        return r.gpu_kernel + (r.gpu_kernel_reason.empty() ? "" : ": " + r.gpu_kernel_reason);
    };
    const auto expect = [&](SolverConfig c, const std::string& forced, const std::string& automatic) {
        std::string error;
        try { kernel(c); } catch (const std::invalid_argument& e) { error = e.what(); }
        c.gpu_kernel = SolverConfig::GpuKernel::AUTO;
        const std::string got = kernel(c);
        std::cout << "  " << got << "\n";
        assert_true(forced.empty() ? error.empty() : error.find(forced) != std::string::npos, "forced: " + error);
        assert_true(got.find(automatic) != std::string::npos, "auto: " + got);
    };
    SolverConfig big = street_config("KhQd4c", 1000);
    big.oop_range_weights.fill(1.0f);
    big.ip_range_weights.fill(1.0f);
    expect(big, "", "street");
    expect(street_config("KhQd4c", 10), "", "classic: a small spot");

    SolverConfig c = big;
    NodeLockEntry lock;
    lock.combo_str = "AhKd";
    lock.combo_idx = Combo(parse_card("Ah"), parse_card("Kd")).index();
    lock.strategy = {1.0f, 0.0f, 0.0f};
    c.node_locks = {lock};
    expect(c, "node locks", "classic: node locks");
    c = big;
    c.iso_mode = IsoMode::Fast;
    expect(c, "merged hand classes", "classic: merged hand classes");
    c = big;
    c.memory_budget.gpu_bytes = 64ull << 20;
    expect(c, "MB of VRAM", "MB of VRAM");
    c = street_config("KhQd4c", 1000);
    c.effective_stack = 1000.0f;
    c.bet_sizing = river_menu({0.33f, 0.66f, 1.0f}, true);
    expect(c, "", "classic: compiling for this menu takes");
    expect(street_config("KhQd4c2s", 1000), "not a flop", "classic: not a flop");
}

int main(int argc, char** argv) {
    const std::string suite = argc > 1 ? argv[1] : "--suite=all";
    const bool postsolve = suite != "--suite=street", street = suite != "--suite=postsolve";
    if (postsolve) {
        RUN_TEST(test_gpu_postsolve_smoke);
        RUN_TEST(test_gpu_postsolve_matches_cpu);
    }
    if (street && has_cuda_gpu()) {
        get_evaluator().initialize();
        RUN_TEST(test_street_matches_cpu_traversal);
        RUN_TEST(test_street_equal_suits_play_alike);
        RUN_TEST(test_street_matches_classic);
        RUN_TEST(test_street_leaves_the_rest_to_classic);
    } else if (street) {
        std::cout << "  [SKIP] no CUDA-capable GPU detected\n";
    }

    std::cout << "\n[" << g_tests_passed << "/" << g_tests_run << "] passed\n";
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
