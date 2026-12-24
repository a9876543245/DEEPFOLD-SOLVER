// The street kernel behind the engine's backend interface.
#include "street_backend.h"
#include "game_tree_builder.h"
#include "memory_budget.h"
#include <cuda_runtime.h>
#if CUDART_VERSION >= 12090            // code compiled at run time is loaded with cudaLibraryLoadData
#include "street_solver.h"

namespace deepsolver {
namespace {
using street::check_cuda, street::Compiler, street::Game, street::Solution, street::Spot, street::StreetSolver;
using Canon = std::array<std::vector<uint16_t>, 2>;    // per player: the engine's index of a hand

/// Strategies and values at the nodes of the engine's tree, which has one node per runout.
class Source final : public StrategySource {
public:
    Source(std::shared_ptr<const Game> game, Solution s, const FlatGameTree& t, Canon c, uint16_t n) : g(std::move(game)), sol(std::move(s)), tree(t), canon(std::move(c)), nc(n) {}

    bool row(uint32_t node, std::vector<float>& out) const override {
        const int p = actor(node);
        if (p < 0) return false;
        const Place x = place(node); const Solution::Vec v = sol.prob(x.street, x.line, x.unit, x.node);
        const size_t H = canon[p].size(), A = tree.num_children[node];
        out.assign(A * nc, 1.0f / float(A));           // hands he does not hold, or that are dead on this board
        for (size_t i = 0; i < H; ++i) if (!sol.dead(p, int(i), x.street, x.unit)) for (size_t a = 0; a < A; ++a) out[a * nc + canon[p][i]] = v[a * H + i];
        return true;
    }

    void values(int player, const std::set<uint32_t>& nodes, std::map<uint32_t, std::vector<float>>& vals, std::map<uint32_t, std::vector<float>>& opp) const override {
        struct Want { int node; std::vector<float>*value, *mass; };
        std::map<std::array<int, 3>, std::vector<Want>> units;      // the nodes of a street line on one board are worked out together
        for (uint32_t n : nodes) if (actor(n) == player) { const Place x = place(n); units[{x.street, x.line, x.unit}].push_back({x.node, &vals[n], &opp[n]}); }
        const std::vector<std::pair<std::array<int, 3>, std::vector<Want>>> list(units.begin(), units.end());
        street::parallel(int(list.size()), [&](int k) {
            const auto& [at, wants] = list[k]; const Solution::Unit u = sol.unit(at[0], at[1], at[2]);
            for (const Want& w : wants) {
                const Solution::Vec &reach = u.reach[1 - player][w.node], fits = sol.meet(player, reach); double total = 0;
                for (float r : reach) total += r;
                w.value->assign(nc, 0.0f); w.mass->assign(nc, 0.0f);
                for (size_t i = 0; i < fits.size(); ++i) if (!sol.dead(player, int(i), at[0], at[2]) && fits[i] > Solution::FIT * total) { (*w.value)[canon[player][i]] = u.value[player][w.node][i]; (*w.mass)[canon[player][i]] = fits[i]; }
            }
        });
    }

private:
    std::shared_ptr<const Game> g; Solution sol; const FlatGameTree& tree; Canon canon; uint16_t nc;

    int actor(uint32_t node) const { const auto t = static_cast<NodeType>(tree.node_types[node]); return t == NodeType::PLAYER_OOP ? 0 : t == NodeType::PLAYER_IP ? 1 : -1; }
    struct Place { int street = 0, line = 0, unit = 0, node = 0; };
    Place place(uint32_t node) const {                 // walks the engine's path from the root through the trees of the streets
        std::vector<uint32_t> path{node};
        while (path.back() != 0) path.push_back(tree.parent_indices[path.back()]);
        Place x;
        for (size_t i = path.size() - 1; i > 0; --i) {
            const uint32_t from = path[i], to = path[i - 1]; const street::Line& l = g->line[x.street][x.line]; const street::Tree& t = g->tree[l.tree];
            if (static_cast<NodeType>(tree.node_types[from]) != NodeType::CHANCE) {
                const uint32_t* child = &tree.children[tree.children_offset[from]];
                x.node = t.n[x.node].child.at(size_t(std::find(child, child + tree.num_children[from], to) - child));
                continue;
            }
            const int leaf = int(std::find(t.leaf.begin(), t.leaf.end(), x.node) - t.leaf.begin()); const Card c = tree.dealt_card[to];
            const auto same = [&](const auto& runout) { return runout.c == c; };
            if (x.street == 0) x.unit = int(std::find_if(g->turn.begin(), g->turn.end(), same) - g->turn.begin());
            else x.unit = int(std::find_if(g->board.begin() + g->board0[x.unit], g->board.begin() + g->board0[x.unit + 1], same) - g->board.begin());
            x.line = l.child0 + leaf; x.node = 0; ++x.street;
        }
        return x;
    }
};

class Backend final : public StreetBackend {
public:
    explicit Backend(const Spot& s) : game(std::make_shared<const Game>(s)), solver(*game), label("CUDA (" + describe_cuda_gpu() + ")") {
        nodes = game->engine_nodes(false); state_bytes = sizeof(street::u16) * (solver.nR + solver.nS); device_bytes = solver.device_bytes + (32ull << 20);      // code, rounding
        const StreetSolver::Cost compile = solver.compile_cost(); compile_seconds = compile.seconds;
        const uint64_t turns = game->line[1].size() * game->turn.size(), rivers = game->line[2].size() * game->turn.size(), H = game->hand[0].size() + game->hand[1].size();
        const uint64_t buffer = std::max<uint64_t>(turns, solver.value_rows) * std::max(game->RSF[0], game->RSF[1]);       // the values as they come from the device
        host_bytes = std::max<uint64_t>(compile.bytes, sizeof(street::u16) * solver.nS + sizeof(float) * ((turns + rivers) * H + buffer));
        iteration_seconds = estimate_street_iteration_seconds(solver.nR, cuda_compute_capability());
    }
    void start() override {
        solver.compile(Compiler());
        const uint64_t before = gpu_free_bytes();
        solver.start();
        const uint64_t after = gpu_free_bytes(); allocated = before > after ? before - after : 0;
    }
    void prepare(const SolverContext& ctx) override {
        tree = ctx.tree; nc = ctx.iso->num_canonical;
        for (int p = 0; p < 2; ++p) { canon[p].clear(); for (int h : game->hand[p]) canon[p].push_back(ctx.iso->original_to_canonical[h]); }
    }
    void iterate(int t) override { solver.iterate(t); }
    void synchronize() override { CU(cudaDeviceSynchronize()); }
    bool finalize_for_probe() override { return true; }
    void finalize() override { source = std::make_unique<Source>(game, solver.solution(3), *tree, canon, nc); }
    FinalStrategy take_final_strategy() override { return FinalStrategy(std::move(source)); }
    const std::vector<std::vector<float>>& strategy() const override { throw std::logic_error("the street kernel has no rows per node"); }
    const char* name() const override { return label.c_str(); }
    uint64_t allocated_state_bytes() const override { return state_bytes; }
    uint64_t allocated_device_total_bytes() const override { return allocated; }
    uint64_t measured_peak_vram_bytes() const override { return allocated; }
    bool supports_gpu_postsolve() const override { return true; }
    std::vector<float> compute_combo_evs_gpu(int player) override { return at_root(player, false); }
    std::vector<float> compute_best_response_gpu(int player) override { return at_root(player, true); }

private:
    std::shared_ptr<const Game> game; StreetSolver solver; std::string label; uint64_t allocated = 0;
    const FlatGameTree* tree = nullptr; Canon canon; uint16_t nc = 0;
    std::unique_ptr<const StrategySource> source; std::mutex device;       // the EV and the best response passes run at the same time

    std::vector<float> at_root(int player, bool best_response) {
        const std::lock_guard<std::mutex> lock(device);
        const std::vector<float> v = solver.values(player, best_response); std::vector<float> out(nc, 0.0f);
        for (size_t i = 0; i < v.size(); ++i) out[canon[player][i]] = v[i];
        return out;
    }
};
}  // namespace

std::unique_ptr<StreetBackend> plan_street_backend(const SolverConfig& c) {
    street::Nvrtc::get();                              // throws when there is no run-time compiler on this computer
    Spot s;
    s.pot = c.pot; s.stack = c.effective_stack; s.board.assign(c.board.begin(), c.board.begin() + c.board_size);
    s.range[0] = c.oop_range_weights; s.range[1] = c.ip_range_weights; s.menu = resolve_sizing_menus(c);
    s.raise_cap = c.raise_cap; s.allin_threshold = c.allin_threshold; s.rake_rate = c.rake_rate; s.rake_cap = c.rake_cap; s.oop_has_initiative = c.oop_has_initiative;
    return std::make_unique<Backend>(s);
}
}  // namespace deepsolver

#else
#include <stdexcept>
std::unique_ptr<deepsolver::StreetBackend> deepsolver::plan_street_backend(const SolverConfig&) { throw std::runtime_error("needs CUDA 12.9 or later"); }
#endif
