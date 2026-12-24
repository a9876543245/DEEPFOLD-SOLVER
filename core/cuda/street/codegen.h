// Turns a betting tree into straight-line device code for one hero (the body of a case in tree(), see lib.cuh).
//
//   w<n>          the opponent's reach from node n on (n: the root, or a child of an opponent node)
//   D<n>, T<n>    terminal evaluation of that row: showdown and "all hands that do not collide" (scan() in lib.cuh)
//   v<n>          value of node n
// The rows are computed top-down, the values bottom-up: a row waits in registers (4 floats per thread) until the subtree
// below it is done, then it is evaluated together with the next row in line. On the river a fold of the opponent needs no row
// of its own: what he folds is what he had minus what he continues with, and T is linear.
// Loads of the state are moved up, ahead of the previous `lead` evaluations, which hide their latency.
#pragma once
#include "game.h"
#include "kargs.h"

namespace deepsolver::street {
/// The device library; the head of every program is KARGS_TEXT + LIB_TEXT.
inline constexpr const char* LIB_TEXT =
#include "lib.cuh"
;

class TreeCode {
public:
    std::string body; std::vector<float> amount; int scans = 0;     // amount[i]: the value of AMT(i) for this tree
    TreeCode(const Tree& tree, int hero, bool train_, int lead)
        : t(tree), p(hero), train(train_), river(tree.street == 2), row(tree.n.size()), used(tree.n.size()), defined(tree.n.size()), scanned(tree.n.size()) {
        for (size_t i = 1; i < t.n.size(); ++i) { const int up = t.n[i].parent; row[i] = t.n[up].player == p ? row[up] : int(i); }
        collect(0);
        for (int r : order) for (int x = r; !used[x]; x = row[t.n[x].parent]) { used[x] = 1; if (x == 0) break; }
        defined[0] = 1;
        const std::string v = value(0);
        add('c', "v = " + v + ";");
        for (size_t i = 0; i < items.size(); ++i) if (items[i].kind == 'l') {
            size_t to = i;
            for (int n = 0; n < lead && to > 0;) if (items[--to].kind == 's') ++n;
            if (lead) std::rotate(items.begin() + to, items.begin() + i, items.begin() + i + 1);
        }
        for (const Item& x : items) body += "        " + x.text + "\n";
    }

private:
    struct Item { char kind; std::string text; };                   // l: load of the state, s: scan, c: other code
    const Tree& t; const int p; const bool train, river;
    std::vector<int> row; std::vector<char> used, defined, scanned; std::vector<int> order; std::vector<Item> items;

    static std::string s(int x) { return std::to_string(x); }
    void add(char kind, std::string text) { items.push_back({kind, std::move(text)}); }
    std::string amt(float x) { amount.push_back(x); return "AMT(" + s(int(amount.size()) - 1) + ")"; }
    std::string fold_of(int id) { return amt(t.n[id].player == p ? t.n[id].amount : t.n[id].amount - t.n[id].rake); }      // what the hero loses or wins
    std::string show(int id, const std::string& r) {                // win: amount - rake, tie: -rake / 2, loss: -amount
        const Node& nd = t.n[id]; const std::string x = "D" + r + " * " + amt(nd.amount - nd.rake / 2);
        return nd.rake > 0 ? x + " - T" + r + " * " + amt(nd.rake / 2) : x;
    }
    static bool terminal(const Node& c) { return c.kind == FOLD || c.kind == SHOW; }
    void want(int r) { if (std::find(order.begin(), order.end(), r) == order.end()) order.push_back(r); }
    bool folds(int id) const { for (int c : t.n[id].child) if (t.n[c].kind == FOLD) return true; return false; }
    void collect(int id) {                                          // the rows to evaluate, in the order in which value() asks for them
        const Node& nd = t.n[id];
        if (nd.kind == SHOW) want(row[id]);
        if (nd.kind != DEC) return;
        for (int c : nd.child) if (!terminal(t.n[c])) collect(c);
        if (nd.player != p) { for (int c : nd.child) if (t.n[c].kind == SHOW || (t.n[c].kind == FOLD && !river)) want(c); }
        else for (int c : nd.child) if (terminal(t.n[c]) || (river && t.n[c].kind == DEC && folds(c))) want(row[id]);
    }
    void define(int r) {                                            // the strategy of the opponent node above row r, and its rows
        if (defined[r]) return;
        const int o = t.n[r].parent, A = int(t.n[o].child.size());
        define(row[o]);
        std::string load = "const Raw q" + s(o) + "[] = {", rows = "float4 s" + s(o) + "[" + s(A) + "]; sigma(q" + s(o) + ", s" + s(o) + ");";
        for (int a = 0; a < A; ++a) load += train ? "opp(b, Rq + " + s(t.slot[o] + a) + " * A.nq), " : a < A - 1 ? "opp(b, Sq + " + s(t.sslot[o] + a) + " * A.nq), " : "Raw()";
        for (int a = 0; a < A; ++a) if (const int c = t.n[o].child[a]; used[c]) { rows += " const float4 w" + s(c) + " = w" + s(row[o]) + " * s" + s(o) + "[" + s(a) + "];"; defined[c] = 1; }
        add('l', load + "};"); add('c', rows);
    }
    void need(int r) {
        if (scanned[r]) return;
        int mate = -1;
        for (size_t i = std::find(order.begin(), order.end(), r) - order.begin() + 1; i < order.size() && mate < 0; ++i) if (!scanned[order[i]]) mate = order[i];
        define(r); scanned[r] = 1; ++scans;
        const std::string a = s(r);
        if (mate < 0) { add('s', "float4 D" + a + ", T" + a + "; { const float4 x[] = {w" + a + "}; float4 d[1], u[1]; scan(b, x, d, u); D" + a + " = d[0]; T" + a + " = u[0]; }"); return; }
        define(mate); scanned[mate] = 1;
        const std::string m = s(mate);
        add('s', "float4 D" + a + ", T" + a + ", D" + m + ", T" + m + "; { const float4 x[] = {w" + a + ", w" + m + "}; float4 d[2], u[2]; scan(b, x, d, u); D" + a + " = d[0]; T" + a + " = u[0]; D" + m + " = d[1]; T" + m + " = u[1]; }");
    }
    std::map<int, std::string> lost;                                // opponent nodes of the river: the amount of his fold; the caller adds it times T of the row above
    std::string value(int id) {
        const Node& nd = t.n[id]; const std::string v = "v" + s(id), r = s(row[id]);
        if (nd.kind == SHOW) { need(row[id]); return show(id, r); }
        if (nd.kind == NEXT) { add('c', "const float4 " + v + " = leaf(A, job, L, b, " + s(int(std::find(t.leaf.begin(), t.leaf.end(), id) - t.leaf.begin())) + ");"); return v; }
        const int A = int(nd.child.size());
        if (nd.player == p) {
            std::vector<std::string> x(A); std::string rr, rs, val;
            for (int a = 0; a < A; ++a) if (const int c = nd.child[a]; !terminal(t.n[c])) {
                x[a] = value(c);
                if (lost.count(c)) x[a] += " + T" + r + " * " + lost[c];
            }
            for (int a = 0; a < A; ++a) if (const int c = nd.child[a]; terminal(t.n[c])) x[a] = t.n[c].kind == FOLD ? "T" + r + " * -" + fold_of(c) : show(c, r);
            for (int a = 0; a < A; ++a) if (x[a].find("T" + r + " ") != std::string::npos || x[a].find("D" + r + " ") != std::string::npos) need(row[id]);
            for (int a = 0; a < A; ++a) {
                rr += "F::load(Rp + " + s(t.slot[id] + a) + " * A.np), ";
                rs += a < A - 1 ? "F::load(Sp + " + s(t.sslot[id] + a) + " * A.np), " : "Raw()";
                val += (a ? ", " : "") + x[a];
            }
            add('l', (train ? "const Raw rr" + s(id) + "[] = {" + rr + "}; " : "") + "const Raw rs" + s(id) + "[] = {" + rs + "};");
            add('c', "const float4 " + v + " = " + (train ? "update(A, Rp + " + s(t.slot[id]) + " * A.np, Sp + " + s(t.sslot[id]) + " * A.np, rr" + s(id) + ", rs" + s(id) + ", {" + val + "}, mine, rng);"
                                                          : "evaluate(A.br, rs" + s(id) + ", {" + val + "});"));
            return v;
        }
        std::string sum, fold;                                      // fold: its amount, when it is taken as a difference
        if (river) for (int c : nd.child) if (t.n[c].kind == FOLD) fold = lost[id] = fold_of(c);
        for (int c : nd.child) if (!terminal(t.n[c])) {
            const std::string y = value(c) + (fold.empty() ? "" : " - T" + s(c) + " * " + fold);
            add('c', sum.empty() ? "float4 " + v + " = " + y + ";" : v + " = " + v + " + " + y + ";");
            sum = v;
        }
        for (int c : nd.child) if (terminal(t.n[c]) && !(river && t.n[c].kind == FOLD)) {
            need(c);
            std::string y = t.n[c].kind == FOLD ? "T" + s(c) + " * " + fold_of(c) : show(c, s(c)); if (!fold.empty()) y += " - T" + s(c) + " * " + fold;
            add('c', sum.empty() ? "float4 " + v + " = " + y + ";" : v + " = " + v + " + " + y + ";");
            sum = v;
        }
        return v;
    }
};

/// The whole program of a kernel for the given tree bodies (case i of the switch on LineInfo::shape).
inline std::string kernel_source(const std::vector<std::pair<int, const std::string*>>& cases) {
    std::string src = std::string(KARGS_TEXT) + "\n" + LIB_TEXT + "FI float4 tree(const KArgs& A, const Job& job, const LineInfo& L, const Block& b, float4 w0, T* Rp, T* Sp, const T* Rq, const T* Sq, bool mine, u32& rng)\n{\n    float4 v = f4(0);\n";
    if (cases.size() == 1) src += "    {\n" + *cases[0].second + "    }\n";
    else {
        src += "    switch (L.shape[P]) {\n";
        for (const auto& [id, body] : cases) src += "    case " + std::to_string(id) + ": {\n" + *body + "    } break;\n";
        src += "    }\n";
    }
    return src + "    return v;\n}\n";
}
}  // namespace deepsolver::street
