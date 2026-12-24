// Data shared by the host and the generated kernels. STREET_SHARED() makes code and text of its content; the text is the head
// of every program compiled at run time (so: plain types, no directives).
#pragma once

namespace deepsolver::street {
#define STREET_SHARED(...) __VA_ARGS__ inline constexpr const char* KARGS_TEXT = #__VA_ARGS__;
STREET_SHARED(
typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;

struct Step { u64 r, s; u32 rt, st; u16 A, a; u32 pad; };      // one action on the way to a line: state rows at r + t * rt, s + t * st
struct LineInfo {
    u64 rb[2], sb[2];                                          // first regret / average entry of the line, per player
    u32 rstep[2], sstep[2];                                    // entries per river board (earlier streets: per turn class)
    u32 amount[2], path0[2]; u16 npath[2];                     // per hero: amounts of the terminals; per player: actions on the way
    u32 shape[2];                                              // per hero: the case in tree()
    u32 child0, row0, nrow, pad;                               // first line of the next street; river: value rows, row0 + t * nrow + chunk
};
struct Job { u32 line, t, b0, b1, out, pad[3]; };

struct KArgs {
    // Hand tables of the street, per player; river: one block of tables per board (see scan() in lib.cuh)
    //   hero   3 words per hand, in groups of 4 hands;  list, seg: the player's hands by card;  order: flop index of each hand in row order
    const u32* hero[2]; const u16 *list[2], *seg[2], *order[2];
    const u32* board;                                          // [board][2]: live hands of both players; the river cards merged into this board
    const float *range[2], *alive[2];                          // [flop hand], [turn class][flop hand]
    const u16* gmap[2];                                        // [suit permutation][flop hand]
    const u16* deal;                                           // [turn card][2]: class, inverse permutation
    const LineInfo *line, *next; const Step* step; const Job* job; const float* amount;
    void *R, *S;                                               // state: regrets, average strategy
    float *cfvR, *cfvT, *root;                                 // values: [river row][flop hand], [turn line][turn class][flop hand], [flop hand]
    // lengths, hero P against Q:  cp, cq  cells of a row of hands (a multiple of 4; the last cell is never a hand and holds 0)
    //   cl  entries of the opponent's list (a multiple of 8);  np, nq  length of a state row;  fp, fq  cells of a row in flop order
    int cp, cq, cl, np, nq, fp, fq;
    int NT, ndeal, br; float pos, neg, beta, rscale; u32 seed;
};
)
#undef STREET_SHARED
}  // namespace deepsolver::street
