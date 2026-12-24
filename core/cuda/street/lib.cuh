R"CUDA(// Device library of the generated kernels (codegen.h writes tree()): the C++ text of this file is a string literal, compiled
// at run time after the text of kargs.h with these macros:
//   HERO, STREET (0 flop, 1 turn, 2 river), TRAIN, FMT (Q16 or F32), NW (warps per block)
//   CQ, CL, FP, FQ, NAMT   sizes of the arrays in shared memory. The lengths in use are arguments (KArgs), so that one kernel
//                          serves every flop of the same ranges and bet sizes
//
// One block = one line of a street x one turn class (river: x a range of river boards). Every thread owns 4 hero hands
// and 4 opponent hands; reach and values of its own hands stay in registers, shared memory is used only where threads
// need each other's numbers.

#if TRAIN
#define FI static __device__ __forceinline__
#else
#define FI static __device__ inline                              // compiles faster; for training it was up to 6% slower
#endif
#define EACH(r) _Pragma("unroll") for (int r = 0; r < R; ++r)
#define FOUR(k) _Pragma("unroll") for (int k = 0; k < 4; ++k)
#define SYNC() do { if (NW == 1) __syncwarp(); else __syncthreads(); } while (0)
constexpr int P = HERO, Q = 1 - HERO, NTH = 32 * NW;

FI float4 f4(float x) { return make_float4(x, x, x, x); }
FI float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
FI float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
FI float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
FI float4 operator*(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }
FI float4 max4(float4 a, float4 b) { return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); }
FI float at(const float4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
FI u32 at(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
FI float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
FI uint4 load4(const u32* p) { return *reinterpret_cast<const uint4*>(p); }
FI ushort4 load4(const u16* p) { return *reinterpret_cast<const ushort4*>(p); }
FI u32 draw(u32& s) { s = s * 1664525u + 1013904223u; return s; }

// ------------------------------------------------------------------ state formats
struct F32 {
    typedef float T; typedef float4 Raw; static constexpr float ONE = 1;
    FI Raw load(const T* p) { return load4(p); }
    FI float4 regret(Raw r) { return r; }
    FI float4 share(Raw r) { return r; }
    FI void put_regret(T* p, float4 v, u32&) { *reinterpret_cast<float4*>(p) = v; }
    FI void put_average(T* p, float4 v, u32&) { *reinterpret_cast<float4*>(p) = v; }
};
/// 16 bits: regrets as half floats, the average strategy as fractions of 65535, both rounded at random (unbiased), so
/// that updates smaller than the spacing are not lost.
struct Q16 {
    typedef u16 T; typedef uint2 Raw; static constexpr float ONE = 65535;
    FI Raw load(const T* p) { return *reinterpret_cast<const uint2*>(p); }
    FI float from_half(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
    FI u16 to_half(float f) { u16 h; asm("cvt.rz.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }      // cuts
    FI float4 regret(Raw r) { return make_float4(from_half(u16(r.x)), from_half(u16(r.x >> 16)), from_half(u16(r.y)), from_half(u16(r.y >> 16))); }
    FI float4 share(Raw r) { return make_float4(float(r.x & 0xffff), float(r.x >> 16), float(r.y & 0xffff), float(r.y >> 16)); }
    // a float has 13 more mantissa bits than a half: add 13 random bits, then cut
    FI u32 half_bits(float v, u32 r) { return to_half(__uint_as_float(__float_as_uint(v) + (r >> 19))); }
    FI void put_regret(T* p, float4 v, u32& s) {
        const u32 r = draw(s);
        *reinterpret_cast<uint2*>(p) = make_uint2(half_bits(v.x, r) | half_bits(v.y, r * 0x9E3779B1u) << 16, half_bits(v.z, r * 0x85EBCA77u) | half_bits(v.w, r * 0xC2B2AE3Du) << 16);
    }
    FI u32 unorm(float v, u32 r) { return min(u32(fmaxf(v, 0.0f) * 65535.0f + float(r >> 8) * (1.0f / 16777216.0f)), 65535u); }
    FI void put_average(T* p, float4 v, u32& s) {
        const u32 r = draw(s);
        *reinterpret_cast<uint2*>(p) = make_uint2(unorm(v.x, r) | unorm(v.y, r * 0x9E3779B1u) << 16, unorm(v.z, r * 0x85EBCA77u) | unorm(v.w, r * 0xC2B2AE3Du) << 16);
    }
};
typedef FMT F; typedef F::T T; typedef F::Raw Raw;

// ------------------------------------------------------------------ strategies
struct Match { float4 inv, uni; };              // regret matching for 4 hands: sigma(a) = positive(a) * inv + uni
FI Match match(float4 s, int n) {
    const float u = 1.0f / float(n), e = 1e-30f;
    Match m;
    m.inv = make_float4(s.x > e ? 1.0f / s.x : 0.0f, s.y > e ? 1.0f / s.y : 0.0f, s.z > e ? 1.0f / s.z : 0.0f, s.w > e ? 1.0f / s.w : 0.0f);
    m.uni = make_float4(s.x > e ? 0.0f : u, s.y > e ? 0.0f : u, s.z > e ? 0.0f : u, s.w > e ? 0.0f : u);
    return m;
}
FI float4 positive(Raw r) { return max4(F::regret(r), f4(0)); }
/// The average strategy: N - 1 stored shares (of ONE); the last action has the rest, which is exact because it is taken before the division.
FI float4 average(Raw r) { return F::share(r) * (1.0f / F::ONE); }
FI float4 rest(float4 shares) { return max4(f4(F::ONE) - shares, f4(0)); }

/// Opponent node: his strategy, from the regrets (TRAIN) or from the average (N - 1 rows, the last action is the rest).
template <int N> FI void sigma(const Raw (&q)[N], float4 (&s)[N]) {
    float4 sum = f4(0);
#if TRAIN
#pragma unroll
    for (int a = 0; a < N; ++a) { s[a] = positive(q[a]); sum = sum + s[a]; }
    const Match m = match(sum, N);
#pragma unroll
    for (int a = 0; a < N; ++a) s[a] = s[a] * m.inv + m.uni;
#else
#pragma unroll
    for (int a = 0; a < N; ++a) { const float4 x = a < N - 1 ? F::share(q[a]) : rest(sum); sum = sum + x; s[a] = x * (1.0f / F::ONE); }
#endif
}
/// The same for one action of a node of an earlier street.
FI float4 sigma_at(const KArgs& A, const Step& s, u32 t, int c) {
    const int n = s.A, a = s.a;
    float4 sum = f4(0), me = f4(0);
#if TRAIN
    const T* p = static_cast<const T*>(A.R) + s.r + u64(t) * s.rt + c;
    for (int k = 0; k < n; ++k) { const float4 x = positive(F::load(p + k * A.fq)); sum = sum + x; if (k == a) me = x; }
    const Match m = match(sum, n);
    return me * m.inv + m.uni;
#else
    const T* p = static_cast<const T*>(A.S) + s.s + u64(t) * s.st + c;
    for (int k = 0; k < n - 1; ++k) { const float4 x = F::share(F::load(p + k * A.fq)); sum = sum + x; if (k == a) me = x; }
    return (a < n - 1 ? me : rest(sum)) * (1.0f / F::ONE);
#endif
}

/// Hero node: node values of 4 hands, and the update of regrets and average strategy.
template <int N> FI float4 update(const KArgs& A, T* R, T* S, const Raw (&rr)[N], const Raw (&rs)[N], const float4 (&val)[N], bool mine, u32& rng) {
    float4 r[N], s[N], sum = f4(0), nv = f4(0);
#pragma unroll
    for (int a = 0; a < N; ++a) { r[a] = F::regret(rr[a]); s[a] = max4(r[a], f4(0)); sum = sum + s[a]; }
    const Match m = match(sum, N);
#pragma unroll
    for (int a = 0; a < N; ++a) { s[a] = s[a] * m.inv + m.uni; nv = nv + s[a] * val[a]; }
    if (mine) {
#pragma unroll
        for (int a = 0; a < N; ++a) {
            const float4 f = make_float4(r[a].x > 0 ? A.pos : A.neg, r[a].y > 0 ? A.pos : A.neg, r[a].z > 0 ? A.pos : A.neg, r[a].w > 0 ? A.pos : A.neg);
            F::put_regret(R + a * A.np, r[a] * f + (val[a] - nv) * A.rscale, rng);
            if (a < N - 1) { const float4 old = average(rs[a]); F::put_average(S + a * A.np, old + (s[a] - old) * A.beta, rng); }
        }
    }
    return nv;
}
/// Hero node without learning: value of his average strategy, or (br) of his best response.
template <int N> FI float4 evaluate(int br, const Raw (&rs)[N], const float4 (&val)[N]) {
    float4 best = val[0], mean = f4(0), sum = f4(0);
#pragma unroll
    for (int a = 0; a < N; ++a) {
        const float4 s = a < N - 1 ? F::share(rs[a]) : rest(sum);
        sum = sum + s; mean = mean + s * val[a]; if (a) best = max4(best, val[a]);
    }
    return br ? best : mean * (1.0f / F::ONE);
}

)CUDA" R"CUDA(// ------------------------------------------------------------------ one thread's view of its block
__shared__ float4 sW[CQ / 2], sX[CQ / 2], sPL[CL / 2], sWT[NW];  // terminal evaluation, up to 2 rows at once
#if 16 * CQ + 8 * CL + 16 * NW + 4 * NAMT + (STREET == 2) * (4 * (FQ + FP) + 384) <= 49152
#define AMOUNTS_SHARED
__shared__ float sAmt[NAMT];
#define AMT(i) sAmt[i]
#else                                                            // a block has 48 KB: too little for the amounts of a rich menu next to nearly all hands
#define AMT(i) A.amount[L.amount[P] + (i)]
#endif
#if STREET == 2
__shared__ float4 sReach[FQ / 4], sValue[FP / 4]; __shared__ uint2 sBoard[48];     // root of the line, flop order
#endif
struct Block {
    int tid, lane, warp, cell;
    bool on, listed, reached;           // the thread owns opponent hands; entries of the list; one of its hands reaches the line
    uint4 hx, hy, hz;                   // its 4 hero hands: lo | hi << 11, and per hole card first | ties << 12 | size << 18 | a byte of same << 24
    uint4 l; u32 seg;                   // its 8 entries of the list; bit k: entry k starts a card, bits 8..13: see scan()
};

// rows of the terminal evaluation: R numbers per cell
FI void get(const float4* X, int j, float (&o)[1]) { o[0] = reinterpret_cast<const float*>(X)[j]; }
FI void get(const float4* X, int j, float (&o)[2]) { const float2 v = reinterpret_cast<const float2*>(X)[j]; o[0] = v.x; o[1] = v.y; }
FI void put4(float4* X, int j4, const float (&a)[1], const float (&b)[1], const float (&c)[1], const float (&d)[1]) { X[j4] = make_float4(a[0], b[0], c[0], d[0]); }
FI void put4(float4* X, int j4, const float (&a)[2], const float (&b)[2], const float (&c)[2], const float (&d)[2]) { X[2 * j4] = make_float4(a[0], a[1], b[0], b[1]); X[2 * j4 + 1] = make_float4(c[0], c[1], d[0], d[1]); }

/// Terminal evaluation. x: R rows of opponent reach (every thread its own 4 hands). For the thread's 4 hero hands (a, b):
///   D = sum(weaker) - sum(stronger) over the opponent hands without a and b,   T = sum of the opponent hands without a and b.
/// Rows (W) are in ascending strength; X becomes their prefix sums. The list holds each card's opponent hands in ascending
/// strength plus one zero entry; PL becomes the prefix sums inside each card's part. lo / hi: opponent hands weaker / not
/// stronger than the hero hand; first, first + ties, first + size: the same two positions and the end in a card's part.
///   D = X[lo] + X[hi] - total - (PL[first] + PL[first + ties] - PL[first + size])(a) - (...)(b)
///   T = total - PL[first + size](a) - PL[first + size](b) + x(a, b)
/// No floating-point atomics, so the result does not depend on scheduling.
/// Not FI: the same machine code, but the compiler simplifies it once instead of at every call, which saves half the time on large trees.
template <int R> static __device__ inline void scan(const Block& b, const float4 (&x)[R], float4 (&D)[R], float4 (&T)[R])
{
    float g[4][R], e[8][R], same[4][R], tg[R], tl[R], total[R];
    FOUR(k) EACH(r) g[k][r] = at(x[r], k);
    if (b.on) put4(sW, b.tid, g[0], g[1], g[2], g[3]);
    SYNC();                                                         // from here on nobody reads X and PL of the previous call
    EACH(r) { g[0][r] = 0; g[1][r] = x[r].x; g[2][r] = g[1][r] + x[r].y; g[3][r] = g[2][r] + x[r].z; tg[r] = g[3][r] + x[r].w; tl[r] = 0; }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const u32 u = at(b.l, k >> 1); float v[R];
        get(sW, k & 1 ? u >> 16 : u & 0xffff, v);
        const bool head = b.seg & (1u << k);
        EACH(r) { e[k][r] = head ? 0.0f : tl[r]; tl[r] = e[k][r] + v[r]; }
    }
    FOUR(k) get(sW, at(b.hy, k) >> 24 | at(b.hz, k) >> 24 << 8, same[k]);
    // exclusive sums over the threads (the list: restarting at each card): by shuffles inside a warp, through WT across warps
#pragma unroll
    for (int s = 0; s < 5; ++s) EACH(r) {
        const float u = __shfl_up_sync(~0u, tg[r], 1 << s), w = __shfl_up_sync(~0u, tl[r], 1 << s);
        tg[r] += b.lane >= 1 << s ? u : 0.0f; tl[r] += b.seg & (256u << s) ? w : 0.0f;
    }
    if (NW > 1 && b.lane == 31) sWT[b.warp] = make_float4(tg[0], tl[0], tg[R - 1], tl[R - 1]);
    EACH(r) {
        if (NW == 1) total[r] = __shfl_sync(~0u, tg[r], 31);
        const float u = __shfl_up_sync(~0u, tg[r], 1), w = __shfl_up_sync(~0u, tl[r], 1);
        tg[r] = b.lane ? u : 0.0f; tl[r] = b.lane ? w : 0.0f;
    }
    if (NW > 1) {
        __syncthreads();
        EACH(r) total[r] = 0;
        const bool carry = b.seg & (1u << 13);                      // no card starts in the lanes before this one
#pragma unroll
        for (int k = 0; k < NW; ++k) {
            const float4 s = sWT[k]; const bool below = k < b.warp, last = carry && k + 1 == b.warp;
            total[0] += s.x; tg[0] += below ? s.x : 0.0f; tl[0] += last ? s.y : 0.0f;
            if (R > 1) { total[R - 1] += s.z; tg[R - 1] += below ? s.z : 0.0f; tl[R - 1] += last ? s.w : 0.0f; }
        }
    }
    FOUR(k) EACH(r) g[k][r] += tg[r];
#pragma unroll
    for (int k = 0; k < 8; ++k) { const bool open = !(b.seg & ((2u << k) - 1)); EACH(r) e[k][r] += open ? tl[r] : 0.0f; }
    if (b.on) put4(sX, b.tid, g[0], g[1], g[2], g[3]);
    if (b.listed) { put4(sPL, 2 * b.tid, e[0], e[1], e[2], e[3]); put4(sPL, 2 * b.tid + 1, e[4], e[5], e[6], e[7]); }
    SYNC();
    float d[4][R], t[4][R];
    FOUR(k) {
        const u32 hx = at(b.hx, k), hy = at(b.hy, k), hz = at(b.hz, k), pa = hy & 0xfff, pb = hz & 0xfff;
        float lo[R], hi[R], a0[R], a1[R], a2[R], b0[R], b1[R], b2[R];
        get(sX, hx & 0x7ff, lo); get(sX, hx >> 11, hi);
        get(sPL, pa, a0); get(sPL, pa + ((hy >> 12) & 63), a1); get(sPL, pa + ((hy >> 18) & 63), a2);
        get(sPL, pb, b0); get(sPL, pb + ((hz >> 12) & 63), b1); get(sPL, pb + ((hz >> 18) & 63), b2);
        EACH(r) {
            d[k][r] = (lo[r] + hi[r] - total[r]) - (a0[r] + a1[r] - a2[r]) - (b0[r] + b1[r] - b2[r]);
            t[k][r] = (total[r] - a2[r]) + (same[k][r] - b2[r]);
        }
    }
    EACH(r) { D[r] = make_float4(d[0][r], d[1][r], d[2][r], d[3][r]); T[r] = make_float4(t[0][r], t[1][r], t[2][r], t[3][r]); }
}

/// State of the opponent's hands. Hands that do not reach the line (reach 0) need no strategy.
FI Raw opp(const Block& b, const T* p) { Raw r = Raw(); if (b.reached) r = F::load(p); return r; }

// ------------------------------------------------------------------ the kernel
/// Value of a leaf of the flop or turn tree: the solved lines of the next street.
FI float4 leaf(const KArgs& A, const Job& job, const LineInfo& L, const Block& b, int k) {
    const int c = min(b.cell, A.fp - 4), FPN = A.fp;
    float4 v = f4(0);
    if (STREET == 1) {
        const u32 row0 = A.next[L.child0 + k].row0, n = A.next[L.child0 + k].nrow;
        for (u32 i = 0; i < n; ++i) v = v + load4(A.cfvR + size_t(row0 + job.t * n + i) * FPN + c);
        return v * (1.0f / 44.0f);
    }
    for (int d = 0; d < A.ndeal; ++d) {
        const float* s = A.cfvT + size_t((L.child0 + k) * A.NT + A.deal[2 * d]) * FPN;
        const int g = A.deal[2 * d + 1];
        if (g == 0) v = v + load4(s + c);
        else { const ushort4 j = load4(A.gmap[P] + g * FPN + c); v = v + make_float4(s[j.x], s[j.y], s[j.z], s[j.w]); }
    }
    return v * (1.0f / 45.0f);
}
/// Generated: the value of the tree of line L for the thread's hero hands. w0: the opponent's reach at its root.
FI float4 tree(const KArgs& A, const Job& job, const LineInfo& L, const Block& b, float4 w0, T* Rp, T* Sp, const T* Rq, const T* Sq, bool mine, u32& rng);

extern "C" __global__ void run(const KArgs A)
{
    const Job job = A.job[blockIdx.x]; const LineInfo L = A.line[job.line];
    Block b;
    b.tid = threadIdx.x; b.cell = 4 * b.tid; b.lane = b.tid & 31; b.warp = b.tid >> 5; b.on = b.cell < A.cq; b.listed = 8 * b.tid < A.cl;
    u32 rng = (A.seed + blockIdx.x * 0x9E3779B1u + b.tid) * 0x85EBCA6Bu; rng ^= rng >> 15;
#ifdef AMOUNTS_SHARED
    for (int i = b.tid; i < NAMT; i += NTH) sAmt[i] = A.amount[L.amount[P] + i];
#endif
    float4 w0 = f4(0);
    for (int c = b.cell; c < A.fq; c += 4 * NTH) {                    // the opponent's reach at the root of the line
        w0 = load4(A.range[Q] + c);
        if (STREET > 0) w0 = w0 * load4(A.alive[Q] + job.t * A.fq + c);
        for (int k = 0; k < L.npath[Q]; ++k) w0 = w0 * sigma_at(A, A.step[L.path0[Q] + k], job.t, c);
#if STREET == 2
        sReach[c / 4] = w0;
#endif
    }
    const int cp = min(b.cell, A.np - 4), cq = min(b.cell, A.nq - 4), hp = min(b.cell, A.cp - 4), hq = min(b.cell, A.cq - 4), lq = min(b.tid, A.cl / 8 - 1);
#if STREET == 2
    for (int c = b.cell; c < A.fp; c += 4 * NTH) sValue[c / 4] = f4(0);
    for (u32 i = b.tid; i < job.b1 - job.b0; i += NTH) sBoard[i] = reinterpret_cast<const uint2*>(A.board)[job.b0 + i];
#endif
    SYNC();
    for (u32 bd = job.b0; bd < job.b1; ++bd) {                      // turn: b0 = t; flop: b0 = 0
        const int tab = STREET == 2 ? bd : 0;
        const u32* h = A.hero[P] + size_t(tab) * (3 * A.cp) + 3 * hp;
        b.hx = load4(h); b.hy = load4(h + 4); b.hz = load4(h + 8);
        b.l = *reinterpret_cast<const uint4*>(A.list[Q] + size_t(tab) * A.cl + 8 * lq); b.seg = A.seg[Q][size_t(tab) * (A.cl / 8) + lq];
        if (!b.listed) { const u32 none = u32(A.cq - 1) * 0x10001u; b.l = make_uint4(none, none, none, none); b.seg = 0; }
        T* const Rp = static_cast<T*>(A.R) + L.rb[P] + u64(bd) * L.rstep[P] + cp; T* const Sp = static_cast<T*>(A.S) + L.sb[P] + u64(bd) * L.sstep[P] + cp;
        const T* const Rq = static_cast<const T*>(A.R) + L.rb[Q] + u64(bd) * L.rstep[Q] + cq; const T* const Sq = static_cast<const T*>(A.S) + L.sb[Q] + u64(bd) * L.sstep[Q] + cq;
#if STREET == 2
        const uint2 info = sBoard[bd - job.b0]; const bool mine = b.cell < int(P ? info.x >> 16 : info.x & 0xffff);
        const ushort4 op = load4(A.order[P] + size_t(bd) * A.cp + hp), oq = load4(A.order[Q] + size_t(bd) * A.cq + hq);
        const float* const reach = reinterpret_cast<const float*>(sReach); float* const value = reinterpret_cast<float*>(sValue);
        w0 = make_float4(reach[oq.x], reach[oq.y], reach[oq.z], reach[oq.w]);
        if (!b.on) w0 = f4(0);
#else
        const bool mine = b.cell < A.fp;
#endif
        b.reached = w0.x + w0.y + w0.z + w0.w > 0.0f;
        const float4 v = tree(A, job, L, b, w0, Rp, Sp, Rq, Sq, mine, rng);
#if STREET == 2
        for (u32 m = 0; m <= (info.y & 255); ++m) {                 // the river cards merged into this board
            ushort4 j = op;
            if (m) { SYNC(); const u16* g = A.gmap[P] + ((info.y >> (8 * m)) & 255) * A.fp; j = make_ushort4(g[op.x], g[op.y], g[op.z], g[op.w]); }
            if (mine) { value[j.x] += v.x; value[j.y] += v.y; value[j.z] += v.z; value[j.w] += v.w; }
        }
#else
        if (mine) *reinterpret_cast<float4*>((STREET == 1 ? A.cfvT + size_t(job.out) * A.fp : A.root) + b.cell) = STREET == 1 ? v * load4(A.alive[P] + job.t * A.fp + b.cell) : v;
#endif
    }
#if STREET == 2
    SYNC();
    for (int c = b.cell; c < A.fp; c += 4 * NTH) *reinterpret_cast<float4*>(A.cfvR + size_t(job.out) * A.fp + c) = sValue[c / 4];
#endif
}
)CUDA"
