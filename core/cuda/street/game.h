// Host side of the street kernel: spot, betting trees, suit isomorphism, hand tables.
//
// The game is the engine's game (core/include/game_tree_builder.h): same bet sizes, same all-in rules, same chance
// weights, same exact suit isomorphism. What differs is the shape. The engine stores one node per runout; here the
// betting tree of a street is stored once and the runouts are a dimension of the arrays:
//
//   flop   1 tree                          x 1 board
//   turn   one tree per flop leaf ("line") x NT turn classes
//   river  one tree per turn leaf ("line") x NB (turn class, river class) boards
//
// A line that is all-in keeps going through the later streets as a tree without decisions, so every showdown is a
// five-card showdown and no equity tables are needed.
#pragma once
#include "card.h"
#include "hand_evaluator.h"
#include "types.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace deepsolver::street {
// ------------------------------------------------------------------ spot
struct Spot {
    float pot = 0, stack = 0;
    std::vector<Card> board;
    std::array<float, 1326> range[2]{};      // 0 = OOP, 1 = IP
    std::array<std::array<StreetSizing, 3>, 2> menu;      // [player][street]
    int raise_cap = 3;
    float allin_threshold = 0.12f;
    float rake_rate = 0, rake_cap = 0;       // the winner of a pot pays min(rate * pot, cap); tied hands share it
    bool oop_has_initiative = true;          // false: OOP opens the flop with the donk menu
    bool clamp = false;      // a size at or above the stack is played as all-in even when the menu has no all-in (the benchmark's rule)
};

// ------------------------------------------------------------------ betting trees
enum Kind : uint8_t { DEC, FOLD, SHOW, NEXT };
struct Node {
    Kind kind = DEC;
    int player = 0;            // DEC: who acts; FOLD: who folded
    float pot = 0, stack = 0, into = 0, contrib = 0;   // the actor's stack, the bet he faces, what he put in on this street
    int raises = 0, aggr = 2, prev = 2;
    bool allin = false;        // NEXT / SHOW reached with no chips behind
    float amount = 0, rake = 0;   // FOLD / SHOW: chips the loser loses, counted from half of the starting pot; what the winner pays
    int parent = -1, pact = -1;
    std::vector<int> child;
    std::vector<std::string> label; std::vector<float> adds;    // per action: name, chips it puts in
};
struct Tree {
    int street; float pot0; std::vector<Node> n; std::vector<int> leaf;     // leaf: the NEXT nodes
    // state rows: every decision node owns A regret rows and A - 1 average-strategy rows of its player
    std::vector<int> slot, sslot; int slots[2]{}, sslots[2]{}, nodes[2]{};
};

inline void grow(const Spot& s, Tree& t, int id) {
    const Node nd = t.n[id];
    if (nd.kind != DEC) return;
    const StreetSizing& m = s.menu[nd.player][t.street];
    struct Act { char kind; float amt; };
    std::vector<Act> acts;
    std::vector<float> sizes;
    bool allin = false;
    auto consider = [&](float add) {
        if (!(add > 0)) return;
        const float remaining = nd.stack - add, pot_after = nd.pot + 2.0f * add - nd.into;
        if (add >= nd.stack || remaining <= 0 || remaining / pot_after < s.allin_threshold) { if (m.allin || s.clamp) allin = true; return; }
        sizes.push_back(add);
    };
    char sized = 'b';
    if (nd.into > 0) {
        acts.push_back({'f', 0}); acts.push_back({'c', nd.into}); sized = 'r';
        if (nd.raises < s.raise_cap && nd.stack > nd.into) {
            const float theirs = nd.contrib + nd.into;
            for (const BetSize& b : m.raise) consider(std::max(b.kind == BetSize::Kind::Multiplier ? b.value * theirs - nd.contrib : nd.into + b.value * (nd.pot + nd.into), 2.0f * nd.into));
            if (m.allin) allin = true;
        }
    } else {
        acts.push_back({'k', 0});
        const bool donk = nd.player == 0 && nd.prev == 1;
        const auto& opens = donk ? m.donk : m.bet;
        if (!(donk && opens.empty())) { for (const BetSize& b : opens) if (b.kind == BetSize::Kind::PotFraction) consider(nd.pot * b.value); if (m.allin) allin = true; }
    }
    std::sort(sizes.begin(), sizes.end());
    float last = -1;
    for (float a : sizes) { if (last >= 0 && a - last <= 1e-4f * std::max(1.0f, a)) continue; acts.push_back({sized, a}); last = a; }
    if (allin) acts.push_back({'a', nd.stack});
    if (acts.size() > MAX_ACTIONS) throw std::runtime_error("more than " + std::to_string(MAX_ACTIONS) + " actions at a decision");

    for (size_t k = 0; k < acts.size(); ++k) {
        const Act& a = acts[k];
        Node c;
        c.pot = nd.pot; c.stack = nd.stack; c.raises = nd.raises; c.aggr = nd.aggr; c.prev = nd.prev;
        c.contrib = nd.contrib + nd.into; c.parent = id; c.pact = int(k);
        std::string lab;
        if (a.kind == 'f') { c.kind = FOLD; c.player = nd.player; c.amount = t.pot0 / 2 + nd.contrib; lab = "Fold"; }
        else if (a.kind == 'k') {
            lab = "Check";
            if (nd.player == 0) { c.kind = DEC; c.player = 1; }
            else if (t.street < 2) c.kind = NEXT;
            else { c.kind = SHOW; c.amount = t.pot0 / 2; }
        } else if (a.kind == 'c') {
            lab = "Call";
            c.pot = nd.pot + nd.into; c.stack = nd.stack - nd.into; c.allin = c.stack <= 0.01f;
            if (t.street < 2) { c.kind = NEXT; if (c.allin) c.stack = 0; }
            else { c.kind = SHOW; c.amount = t.pot0 / 2 + nd.contrib + nd.into; }
        } else {
            lab = (a.kind == 'a' ? "All-in " : a.kind == 'b' ? "Bet " : "Raise ") + std::to_string(int(std::lround(nd.contrib + a.amt)));
            c.kind = DEC; c.player = 1 - nd.player; c.pot = nd.pot + a.amt; c.stack = nd.stack - nd.into; c.into = a.amt - nd.into;
            c.aggr = nd.player; c.raises = a.kind == 'r' ? nd.raises + 1 : nd.raises;
            if (nd.stack - a.amt <= 0.01f) c.raises = s.raise_cap;
        }
        const int cid = int(t.n.size());
        t.n.push_back(c);
        t.n[id].child.push_back(cid); t.n[id].label.push_back(lab); t.n[id].adds.push_back(a.amt);
        grow(s, t, cid);
    }
}
inline Tree make_tree(const Spot& s, int street, float pot, float stack, int prev, bool allin) {
    Tree t; t.street = street; t.pot0 = pot;
    Node r;
    r.pot = pot; r.stack = stack; r.prev = prev; r.allin = allin;
    if (allin) { r.kind = street < 2 ? NEXT : SHOW; r.amount = pot / 2; }
    t.n.push_back(r);
    grow(s, t, 0);
    for (Node& x : t.n) if (x.kind == FOLD || x.kind == SHOW) x.rake = std::max(0.0f, std::min(2 * x.amount * s.rake_rate, s.rake_cap));
    t.slot.assign(t.n.size(), -1); t.sslot.assign(t.n.size(), -1);
    for (int i = 0; i < int(t.n.size()); ++i) {
        const Node& nd = t.n[i];
        if (nd.kind == NEXT) t.leaf.push_back(i);
        if (nd.kind != DEC) continue;
        const int p = nd.player, A = int(nd.child.size());
        t.slot[i] = t.slots[p]; t.sslot[i] = t.sslots[p]; t.slots[p] += A; t.sslots[p] += A - 1; ++t.nodes[p];
    }
    return t;
}

// ------------------------------------------------------------------ hand tables
/// Tables of one board for hero p against q (formats: scan() in lib.cuh). h: hands (flop indices) in row order, s: their strengths
/// (ascending), c: hole cards per flop index; cells: length of a row of q, entries: length of his list.
inline void fill_tables(const std::vector<int>& hp, const std::vector<int>& sp, const std::vector<std::array<Card, 2>>& cp, int cells_p, uint32_t* hero,
                        const std::vector<int>& hq, const std::vector<int>& sq, const std::vector<std::array<Card, 2>>& cq, int cells, int entries, uint16_t* list, uint16_t* seg) {
    // opponent side: every card's hands in row order, then one zero entry
    std::vector<int> bycard[52]; int start[52], k = 0;
    std::vector<char> head(entries, 0);
    for (int j = 0; j < int(hq.size()); ++j) for (int c : cq[hq[j]]) bycard[c].push_back(j);
    std::fill(list, list + entries, uint16_t(cells - 1));
    for (int c = 0; c < 52; ++c) if (!bycard[c].empty()) {
        start[c] = k; head.at(k) = 1;
        for (int j : bycard[c]) list[k++] = uint16_t(j);
        ++k;
    }
    // per thread (8 entries): bits 0..7 a card starts at the entry; bits 8..12: in step s of the sums over the threads the
    // value 2^s lanes to the left belongs to the same card; bit 13: no card starts in the lanes before this one
    auto starts = [&](int a, int b) { return std::find(head.begin() + 8 * a, head.begin() + 8 * b, 1) != head.begin() + 8 * b; };    // in threads [a, b)
    for (int i = 0; i < entries / 8; ++i) {
        const int lane = i % 32; uint32_t m = 0;
        for (int e = 0; e < 8; ++e) m |= uint32_t(head[8 * i + e]) << e;
        for (int x = 0; x < 5; ++x) if (lane >= 1 << x && !starts(i + 1 - (1 << x), i + 1)) m |= 256u << x;
        if (!starts(i - lane, i)) m |= 1u << 13;
        seg[i] = uint16_t(m);
    }
    // hero side
    std::map<std::pair<int, int>, int> at;
    for (int j = 0; j < int(hq.size()); ++j) at[{cq[hq[j]][0], cq[hq[j]][1]}] = j;
    for (int i = 0; i < cells_p; ++i) {
        uint32_t *w = hero + 3 * (i & ~3) + (i & 3), lo = 0, hi = 0, same = uint32_t(cells - 1), part[2] = {0, 0};
        if (i < int(hp.size())) {
            const int s = sp[i];
            lo = uint32_t(std::lower_bound(sq.begin(), sq.end(), s) - sq.begin()); hi = uint32_t(std::upper_bound(sq.begin(), sq.end(), s) - sq.begin());
            for (int x = 0; x < 2; ++x) if (const auto& v = bycard[cp[hp[i]][x]]; !v.empty()) {
                uint32_t weaker = 0, ties = 0;
                for (int j : v) { weaker += sq[j] < s; ties += sq[j] == s; }
                part[x] = (uint32_t(start[cp[hp[i]][x]]) + weaker) | ties << 12 | (uint32_t(v.size()) - weaker) << 18;
            }
            if (const auto it = at.find({cp[hp[i]][0], cp[hp[i]][1]}); it != at.end()) same = uint32_t(it->second);
        }
        w[0] = lo | hi << 11; w[4] = part[0] | (same & 255) << 24; w[8] = part[1] | (same >> 8) << 24;
    }
}

// ------------------------------------------------------------------ the whole game
struct Line { int tree, parent, leaf, child0; };              // child0: first line of the next street
struct TurnClass { Card c; std::vector<int> g; };             // representative card and the suit permutations that give the class (g[0] = identity)
struct Board { int t; Card c; std::vector<int> g; };

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }
/// fn(0) .. fn(n - 1), in this order, on all threads; the first exception is passed on.
template <class Fn> void parallel(int n, Fn&& fn) {
    std::atomic<int> next = 0; std::exception_ptr error; std::mutex m;
    auto work = [&] {
        for (int i; (i = next++) < n;) try { fn(i); } catch (...) { std::lock_guard<std::mutex> k(m); if (!error) error = std::current_exception(); next = n; }
    };
    std::vector<std::thread> th;
    for (int k = std::min(n, int(std::max(1u, std::thread::hardware_concurrency()))); k > 0; --k) th.emplace_back(work);
    for (auto& x : th) x.join();
    if (error) std::rethrow_exception(error);
}

struct Game {
    Spot spot;
    std::vector<int> hand[2]; std::vector<float> weight[2]; std::vector<std::array<Card, 2>> cards[2];     // flop order
    std::vector<std::array<int, 4>> perm; std::vector<int> inv; std::vector<std::vector<uint16_t>> gmap[2];
    std::vector<TurnClass> turn; std::vector<Board> board; std::vector<int> board0;     // boards of turn class t: [board0[t], board0[t + 1])
    std::vector<Tree> tree; std::vector<Line> line[3];
    std::vector<int> count[2];                                                          // live hands per river board
    std::vector<std::vector<int>> order[2], strength[2];                                // river hand order
    int most[2]{};                                                                      // hands of the range on any flop: at most (a multiple of 8)
    int RS[2], RSF[2], RT[2], LR[2], LF[2];                                             // row length: river, flop order; a state row of the river; list "hands by card": river, flop order
    double mass = 0;

    explicit Game(const Spot& s) : spot(s) { hands(); runouts(); lines(); river_order(); }

    size_t engine_nodes(bool decisions_only) const {   // nodes the engine would build: one per runout, all-in calls are terminal
        size_t n = 0;
        auto count_tree = [&](const Tree& t) { size_t k = 0; for (const Node& x : t.n) k += !decisions_only || x.kind == DEC; return k; };
        n += count_tree(tree[line[0][0].tree]);
        for (const Line& l : line[1]) if (!tree[l.tree].n[0].allin) n += turn.size() * count_tree(tree[l.tree]);
        for (const Line& l : line[2]) if (!tree[l.tree].n[0].allin) n += board.size() * count_tree(tree[l.tree]);
        return n;
    }
    /// Per hand of player p: the first hand that differs from it only in suits which the board of a unit does not tell apart.
    std::vector<uint16_t> like(int p, int st, int u) const {
        std::vector<uint16_t> r = gmap[p][0];          // the identity
        const auto keeps = [&](int k, Card c) { return perm[k][c % 4] == c % 4; };
        for (int k = 1; k < int(perm.size()); ++k) {
            if ((st > 0 && !keeps(k, turn[st == 2 ? board[u].t : u].c)) || (st == 2 && !keeps(k, board[u].c))) continue;
            for (size_t i = 0; i < r.size(); ++i) r[i] = std::min(r[i], gmap[p][k][i]);
        }
        return r;
    }

private:
    std::map<std::tuple<int, float, float, int, bool>, int> ids;
    int tree_id(int street, float pot, float stack, int prev, bool allin) {
        const auto key = std::make_tuple(street, pot, stack, prev, allin);
        const auto it = ids.find(key);
        if (it != ids.end()) return it->second;
        tree.push_back(make_tree(spot, street, pot, stack, prev, allin));
        return ids[key] = int(tree.size()) - 1;
    }
    void hands() {
        CardMask dead = 0;
        for (Card c : spot.board) dead |= card_to_mask(c);
        const auto& combos = get_combo_table();
        std::map<int, int> at[2];
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 1326; ++i) if (spot.range[p][i] > 0 && !combos[i].conflicts_with(dead)) {
                at[p][i] = int(hand[p].size());
                hand[p].push_back(i); weight[p].push_back(spot.range[p][i]); cards[p].push_back({combos[i].cards[0], combos[i].cards[1]});
            }
            most[p] = std::min(1176, round_up(int(std::count_if(spot.range[p].begin(), spot.range[p].end(), [](float w) { return w > 0; })), 8));
            RSF[p] = round_up(int(hand[p].size()) + 1, 4); LF[p] = round_up(2 * int(hand[p].size()) + 49, 8);
        }
        for (size_t i = 0; i < hand[0].size(); ++i) for (size_t j = 0; j < hand[1].size(); ++j) {
            const auto a = cards[0][i], b = cards[1][j];
            if (a[0] != b[0] && a[0] != b[1] && a[1] != b[0] && a[1] != b[1]) mass += double(weight[0][i]) * weight[1][j];
        }
        // suit permutations that keep the flop and both ranges; the first one is the identity
        std::array<int, 4> g{0, 1, 2, 3};
        auto move = [&](Card c) { return Card(c / 4 * 4 + g[c % 4]); };
        do {
            CardMask m = 0;
            for (Card c : spot.board) m |= card_to_mask(move(c));
            if (m != dead) continue;
            std::vector<uint16_t> mp[2]; bool ok = true;
            for (int p = 0; p < 2 && ok; ++p) for (size_t i = 0; i < hand[p].size() && ok; ++i) {
                const int to = Combo(move(cards[p][i][0]), move(cards[p][i][1])).index();
                ok = spot.range[p][to] == weight[p][i];
                if (ok) mp[p].push_back(uint16_t(at[p][to]));
            }
            if (!ok) continue;
            perm.push_back(g); for (int p = 0; p < 2; ++p) gmap[p].push_back(mp[p]);
        } while (std::next_permutation(g.begin(), g.end()));
        for (const auto& a : perm) for (size_t k = 0; k < perm.size(); ++k) {
            bool id = true; for (int s = 0; s < 4; ++s) id = id && perm[k][a[s]] == s;
            if (id) inv.push_back(int(k));
        }
    }
    void runouts() {
        auto move = [&](int g, Card c) { return Card(c / 4 * 4 + perm[g][c % 4]); };
        auto used = [&](Card c) { return std::find(spot.board.begin(), spot.board.end(), c) != spot.board.end(); };
        std::array<char, 52> seen{};
        for (Card c = 0; c < 52; ++c) if (!used(c) && !seen[c]) {
            TurnClass tc{c, {}}; std::vector<int> stab;
            for (int g = 0; g < int(perm.size()); ++g) {
                const Card d = move(g, c);
                if (d == c) stab.push_back(g);
                if (!seen[d]) { seen[d] = 1; tc.g.push_back(g); }
            }
            const int t = int(turn.size());
            turn.push_back(tc); board0.push_back(int(board.size()));
            std::array<char, 52> rs{};
            for (Card r = 0; r < 52; ++r) if (!used(r) && r != c && !rs[r]) {
                Board b{t, r, {}};
                for (int g : stab) { const Card d = move(g, r); if (!rs[d]) { rs[d] = 1; b.g.push_back(g); } }
                board.push_back(b);
            }
        }
        board0.push_back(int(board.size()));
    }
    void lines() {
        line[0].push_back({tree_id(0, spot.pot, spot.stack, spot.oop_has_initiative ? 0 : 1, false), -1, -1, 0});
        for (int st = 0; st < 2; ++st) for (size_t i = 0; i < line[st].size(); ++i) {
            line[st][i].child0 = int(line[st + 1].size());
            const int pt = line[st][i].tree;
            for (size_t k = 0; k < tree[pt].leaf.size(); ++k) {
                const Node nd = tree[pt].n[tree[pt].leaf[k]];
                line[st + 1].push_back({tree_id(st + 1, nd.pot, nd.stack, nd.aggr, nd.allin), int(i), int(k), 0});
            }
        }
    }
    void river_order() {
        const auto& ev = get_evaluator();
        const int NB = int(board.size());
        for (int p = 0; p < 2; ++p) { order[p].resize(NB); strength[p].resize(NB); count[p].resize(NB); }
        parallel(NB, [&](int b) {
            const Card t = turn[board[b].t].c, r = board[b].c;
            for (int p = 0; p < 2; ++p) {
                std::vector<std::pair<int, int>> v;
                for (int i = 0; i < int(hand[p].size()); ++i) {
                    const auto h = cards[p][i];
                    if (h[0] == t || h[1] == t || h[0] == r || h[1] == r) continue;
                    v.push_back({7463 - int(ev.evaluate(spot.board[0], spot.board[1], spot.board[2], t, r, h[0], h[1])), i});
                }
                std::sort(v.begin(), v.end());
                for (const auto& x : v) { order[p][b].push_back(x.second); strength[p][b].push_back(x.first); }
                count[p][b] = int(v.size());
            }
        });
        for (int p = 0; p < 2; ++p) {
            const int n = *std::max_element(count[p].begin(), count[p].end());
            RS[p] = round_up(n + 1, 4); RT[p] = round_up(n, 16); LR[p] = round_up(2 * n + 47, 8);
        }
    }
};
}  // namespace deepsolver::street
