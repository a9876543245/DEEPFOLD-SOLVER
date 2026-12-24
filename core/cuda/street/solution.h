// Strategy and EV at every decision of a solved game, worked out on the CPU from what the kernels leave behind: the average
// strategies, and the values of both players at the root and at the end of every turn line (average against average).
//
// A value is what a hand wins against the opponent's reach. Divided by meet(reach) it is the hand's EV in chips, counted from
// half of the starting pot as the engine counts it: winning the pot without another chip is +pot / 2, giving it up -pot / 2.
#pragma once
#include "game.h"
#include "kargs.h"

namespace deepsolver::street {
class Solution {
public:
    using Vec = std::vector<float>;
    const Game& g; int streets = 0;                    // streets whose decisions can be asked for
    std::vector<LineInfo> info[3];
    std::vector<u16> avg;                              // average strategies in the layout of the kernels, fractions of 65535
    Vec turn[2], river[2];                             // per player: [turn line][turn class][hand], [river line][turn class][hand] (sum over the river cards)

    explicit Solution(const Game& game) : g(game) {
        for (int p = 0; p < 2; ++p) {
            std::array<int, 1326> at; at.fill(-1);
            for (size_t j = 0; j < g.hand[1 - p].size(); ++j) at[g.hand[1 - p][j]] = int(j);
            for (int h : g.hand[p]) same[p].push_back(at[h]);
        }
    }

    /// Everything at the nodes of one line of a street on one board (turn: a class, river: a board). Hands are in flop order; those
    /// that are dead on the board have reach and value 0.
    struct Unit {
        const Tree* t = nullptr;
        std::vector<Vec> prob;                         // [decision][action * hands + hand]: strategy of the player to act
        std::vector<Vec> reach[2], value[2];           // [player][node][hand]: weight in the range times own actions; value
    };
    static constexpr float FIT = 1e-4f;                // an EV is noise (single precision) when less than this share of the opponent's reach fits the hand
    Unit unit(int st, int line, int u) const {
        if (st >= streets) throw std::logic_error("this street was not read back");
        Unit x; x.t = &g.tree[g.line[st][line].tree];
        const Tree& t = *x.t; const int N = int(t.n.size());                          // a node comes before its children
        x.prob.resize(N);
        for (int p = 0; p < 2; ++p) { x.reach[p].resize(N); x.value[p].resize(N); x.reach[p][0] = root(p, st, line, u); }
        for (int n = 0; n < N; ++n) if (t.n[n].kind == DEC) {
            const int p = t.n[n].player; const size_t H = g.hand[p].size();
            x.prob[n] = prob(st, line, u, n);
            for (size_t a = 0; a < t.n[n].child.size(); ++a) {
                const int c = t.n[n].child[a];
                Vec r = x.reach[p][n]; for (size_t i = 0; i < H; ++i) r[i] *= x.prob[n][a * H + i];
                x.reach[p][c] = std::move(r); x.reach[1 - p][c] = x.reach[1 - p][n];
            }
        }
        for (int p = 0; p < 2; ++p) for (int n = N - 1; n >= 0; --n) {
            const Node& nd = t.n[n]; const size_t H = g.hand[p].size(); Vec& v = x.value[p][n]; const Vec& w = x.reach[1 - p][n];
            if (nd.kind == NEXT) v = below(p, st, line, u, int(std::find(t.leaf.begin(), t.leaf.end(), n) - t.leaf.begin()));
            else if (nd.kind == SHOW) { v = beat(p, u, w); const Vec m = meet(p, w); for (size_t i = 0; i < H; ++i) v[i] = dead(p, int(i), st, u) ? 0 : v[i] * (nd.amount - nd.rake / 2) - m[i] * nd.rake / 2; }
            else if (nd.kind == FOLD) { v = meet(p, w); for (size_t i = 0; i < H; ++i) v[i] *= dead(p, int(i), st, u) ? 0 : nd.player == p ? -nd.amount : nd.amount - nd.rake; }
            else {
                v.assign(H, 0.0f);
                for (size_t a = 0; a < nd.child.size(); ++a) { const Vec& c = x.value[p][nd.child[a]]; for (size_t i = 0; i < H; ++i) v[i] += nd.player == p ? x.prob[n][a * H + i] * c[i] : c[i]; }
            }
        }
        return x;
    }
    /// Per hand of player p: the sum of w over the opponent's hands that share no card with it.
    Vec meet(int p, const Vec& w) const {
        const int q = 1 - p; double total = 0, card[52]{};
        for (size_t j = 0; j < w.size(); ++j) { total += w[j]; for (Card c : g.cards[q][j]) card[c] += w[j]; }
        Vec r(g.hand[p].size());
        for (size_t i = 0; i < r.size(); ++i) { const auto c = g.cards[p][i]; const int s = same[p][i]; r[i] = float(total - card[c[0]] - card[c[1]] + (s < 0 ? 0.0 : double(w[s]))); }
        return r;
    }
    /// Does hand i of player p share a card with the board of a unit?
    bool dead(int p, int i, int st, int u) const {
        const auto h = g.cards[p][i]; const int t = st == 2 ? g.board[u].t : u;
        return (st > 0 && (h[0] == g.turn[t].c || h[1] == g.turn[t].c)) || (st == 2 && (h[0] == g.board[u].c || h[1] == g.board[u].c));
    }
    /// The strategy at decision n of a unit: [action * hands + hand]; the rows of hands that are dead on the board mean nothing.
    Vec prob(int st, int line, int u, int n) const {
        const Tree& t = g.tree[g.line[st][line].tree]; const LineInfo& l = info[st][line];
        const int p = t.n[n].player, A = int(t.n[n].child.size()); const size_t H = g.hand[p].size(), stride = st == 2 ? g.RT[p] : g.RSF[p];
        const u16* s = avg.data() + l.sb[p] + size_t(u) * l.sstep[p] + size_t(t.sslot[n]) * stride;
        Vec r(size_t(A) * H, 0.0f);
        for (size_t k = 0, m = st == 2 ? g.count[p][u] : H; k < m; ++k) {
            const size_t i = st == 2 ? g.order[p][u][k] : k; int rest = 65535;
            for (int a = 0; a < A - 1; ++a) { const int x = s[size_t(a) * stride + k]; r[size_t(a) * H + i] = x / 65535.0f; rest -= x; }
            r[size_t(A - 1) * H + i] = std::max(rest, 0) / 65535.0f;
        }
        return r;
    }

private:
    std::vector<int> same[2];                          // per hand of a player: the index of the same two cards in the opponent's range, or -1

    Vec root(int p, int st, int line, int u) const {   // the range of player p at the root of a line
        if (st == 0) return g.weight[p];
        const Line& l = g.line[st][line]; const Tree& t = g.tree[g.line[st - 1][l.parent].tree]; const int v = st == 2 ? g.board[u].t : 0;
        Vec r = root(p, st - 1, l.parent, v);
        for (int n = t.leaf[l.leaf]; t.n[n].parent >= 0; n = t.n[n].parent) if (const int d = t.n[n].parent; t.n[d].player == p) {
            const Vec s = prob(st - 1, l.parent, v, d);
            for (size_t i = 0; i < r.size(); ++i) r[i] *= s[size_t(t.n[n].pact) * r.size() + i];
        }
        for (size_t i = 0; i < r.size(); ++i) if (dead(p, int(i), st, u)) r[i] = 0;
        return r;
    }
    Vec below(int p, int st, int line, int u, int k) const {        // value of leaf k of a flop or turn line
        const size_t H = g.hand[p].size(), NT = g.turn.size(), next = size_t(g.line[st][line].child0) + k; Vec v(H, 0.0f);
        if (st == 1) { const float* s = &river[p][(next * NT + u) * H]; for (size_t i = 0; i < H; ++i) v[i] = s[i] / 44; return v; }
        for (size_t t = 0; t < NT; ++t) for (int m : g.turn[t].g) { const float* s = &turn[p][(next * NT + t) * H]; for (size_t i = 0; i < H; ++i) v[g.gmap[p][m][i]] += s[i] / 45; }
        return v;
    }
    Vec beat(int p, int b, const Vec& w) const {       // per hand of player p: weaker minus stronger opponent hands on river board b
        const auto &hp = g.order[p][b], &sp = g.strength[p][b], &hq = g.order[1 - p][b], &sq = g.strength[1 - p][b];
        const int n = int(hp.size()), m = int(hq.size()); Vec r(g.hand[p].size(), 0.0f);
        for (int side = 0; side < 2; ++side) {         // from below: the weaker hands; from above: the stronger ones
            double total = 0, card[52]{};
            for (int k = 0, j = 0; k < n; ++k) {
                const int i = side ? n - 1 - k : k;
                for (; j < m; ++j) {
                    const int o = side ? m - 1 - j : j;
                    if (side ? sq[o] <= sp[i] : sq[o] >= sp[i]) break;
                    const float x = w[hq[o]]; total += x; for (Card c : g.cards[1 - p][hq[o]]) card[c] += x;
                }
                const auto c = g.cards[p][hp[i]]; const double x = total - card[c[0]] - card[c[1]];
                r[hp[i]] += float(side ? -x : x);
            }
        }
        return r;
    }
};
}  // namespace deepsolver::street
