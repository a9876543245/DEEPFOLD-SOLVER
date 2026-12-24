// Device side of the street kernel: run-time compiler and solver (DCFR with the engine's default schedule, alternating
// updates). The device code is generated from the betting trees (codegen.h, lib.cuh) and compiled at run time with NVRTC.
#pragma once
#include "codegen.h"
#include "solution.h"
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <nvrtc.h>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace deepsolver::street {
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
inline void check_cuda(cudaError_t e, const char* what) { if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e) + " in " + what); }
#define CU(x) check_cuda((x), #x)

/// NVRTC, loaded when it is first needed: a program that is linked to it does not start on a computer without it. It is taken
/// from the folder of the program or from the installed CUDA toolkit.
struct Nvrtc {
    decltype(&nvrtcCreateProgram) create; decltype(&nvrtcCompileProgram) compile; decltype(&nvrtcDestroyProgram) destroy;
    decltype(&nvrtcGetProgramLogSize) log_size; decltype(&nvrtcGetProgramLog) log; decltype(&nvrtcGetCUBINSize) cubin_size; decltype(&nvrtcGetCUBIN) cubin;
    static const Nvrtc& get() { static const Nvrtc lib; return lib; }

private:
    Nvrtc() {
        const std::string major = std::to_string(CUDART_VERSION / 1000);
#ifdef _WIN32
        const std::string name = "nvrtc64_" + major + "0_0.dll";
        wchar_t text[32768]; GetModuleFileNameW(nullptr, text, 32768);
        std::vector<std::filesystem::path> dirs{std::filesystem::path(text).parent_path()};
        if (GetEnvironmentVariableW(L"CUDA_PATH", text, 32768)) for (const char* d : {"bin/x64", "bin"}) dirs.push_back(std::filesystem::path(text) / d);
        HMODULE h = nullptr;
        auto load = [](std::filesystem::path p) { return LoadLibraryExW(p.make_preferred().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); };
        for (const auto& d : dirs) if (!h && (h = load(d / name)))
            for (const auto& f : std::filesystem::directory_iterator(d)) if (f.path().filename().wstring().rfind(L"nvrtc-builtins64_", 0) == 0) load(f.path());   // NVRTC asks for it by name, and Windows does not look for it in the folder of NVRTC
        auto find = [&](const char* f) { return reinterpret_cast<void*>(GetProcAddress(h, f)); };
#else
        const std::string name = "libnvrtc.so." + major;
        void* h = dlopen(name.c_str(), RTLD_NOW);
        auto find = [&](const char* f) { return dlsym(h, f); };
#endif
        if (!h) throw std::runtime_error("CUDA run-time compiler not found (" + name + ")");
        auto bind = [&](auto& f, const char* n) { f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(find(n)); if (!f) throw std::runtime_error("CUDA run-time compiler: no " + std::string(n)); };
        bind(create, "nvrtcCreateProgram"); bind(compile, "nvrtcCompileProgram"); bind(destroy, "nvrtcDestroyProgram");
        bind(log_size, "nvrtcGetProgramLogSize"); bind(log, "nvrtcGetProgramLog"); bind(cubin_size, "nvrtcGetCUBINSize"); bind(cubin, "nvrtcGetCUBIN");
    }
};

struct Compiler {
    std::string arch;                       // of the device that will run the kernels, e.g. "sm_120"
    std::filesystem::path cache;            // folder for finished binaries; without one only NVRTC's own cache is used, which needs 10 to 20 times as long

    Compiler() { int major = 0, minor = 0; CU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0)); CU(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0)); arch = "sm_" + std::to_string(10 * major + minor); }
    std::string get(const std::string& src, std::vector<std::string> opts) const {
        opts.insert(opts.end(), {"-arch=" + arch, "-std=c++17", "-use_fast_math", "--Ofast-compile=min"});      // min: a third of the compile time, and the kernels are no slower
        std::filesystem::path file;
        if (!cache.empty()) {
            std::string all = src; for (const auto& o : opts) all += o + '\n';
            uint64_t h = 1469598103934665603ull; for (unsigned char c : all) h = (h ^ c) * 1099511628211ull;
            std::ostringstream name; name << std::hex << h << ".cubin";
            file = cache / name.str();
            if (std::ifstream in(file, std::ios::binary); in) { std::stringstream s; s << in.rdbuf(); return s.str(); }
        }
        const Nvrtc& rtc = Nvrtc::get();
        nvrtcProgram prog; std::vector<const char*> o; for (const auto& x : opts) o.push_back(x.c_str());
        if (rtc.create(&prog, src.c_str(), "tree.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) throw std::runtime_error("CUDA run-time compiler: no program");
        const std::unique_ptr<nvrtcProgram, void (*)(nvrtcProgram*)> guard(&prog, [](nvrtcProgram* p) { Nvrtc::get().destroy(p); });
        if (rtc.compile(prog, int(o.size()), o.data()) != NVRTC_SUCCESS) {
            size_t n = 0; rtc.log_size(prog, &n); std::string log(n, 0); rtc.log(prog, log.data());
            if (!cache.empty()) std::ofstream(cache / "failed.cu") << src;
            throw std::runtime_error("CUDA run-time compiler: " + log.substr(0, 4000));
        }
        size_t n = 0; rtc.cubin_size(prog, &n); std::string bin(n, 0); rtc.cubin(prog, bin.data());
        if (!cache.empty()) std::ofstream(file, std::ios::binary).write(bin.data(), std::streamsize(bin.size()));
        return bin;
    }
};

struct Options {
    bool q16 = true, profile = false, timing = false; uint32_t seed = 0;
    int lead = 2, regs = 168, jobs = 1500;              // tuned on an RTX 5090: see TreeCode; registers per thread (two blocks per SM); blocks per launch, at least
};
constexpr double HEADROOM = 2;                          // of the half-float regrets, see tables()

struct Launch { const Job* jobs; int n, warps, part, lines, chunks, scans, code[2]; cudaKernel_t f[2]; int regs = 0, shared = 0; double ms = 0; };   // [2]: evaluate, train

/// The constructor works on the host only and tells what the solve needs (device_bytes, compile_cost()); start() goes to the device.
struct StreetSolver {
    const Game& g; const Options opt; KArgs a{};
    struct Shape { std::string body[2]; int amounts, scans; };
    std::vector<Shape> shapes[2][3]; std::vector<int> shape_of[2], amount_of[2]; std::vector<float> amounts;     // [hero][street], [hero][tree]
    std::vector<int> part[2][3];                                                                                 // the kernel of a shape
    std::vector<Step> steps; std::vector<LineInfo> info[3];
    std::vector<Launch> launches[2][3];                                                                          // [hero][street]
    std::vector<std::string> source; std::vector<std::vector<std::string>> options;                              // the programs and their macros
    struct Tables { const u32* hero[2]; const u16 *list[2], *seg[2]; } tab[2];                                   // flop order, river
    const LineInfo* dline[3]{};
    size_t nR = 0, nS = 0, device_bytes = 0, value_rows = 0; double spent[2][3]{}, compile_ms = 0;
    double Z = 0;                                                                                                // sum of the averaging weights

    explicit StreetSolver(const Game& game, const Options& o = {}) : g(game), opt(o) { trees(); layout(); plan(); programs(); tables(); }
    StreetSolver(const StreetSolver&) = delete;
    ~StreetSolver() { for (cudaLibrary_t l : libraries) cudaLibraryUnload(l); for (void* d : buffers) cudaFree(d); }

    /// What compiling the kernels takes the first time: seconds, and bytes of host memory (at most). Fitted to programs of 1 to 103
    /// scans, 8 at a time, on a Ryzen 9 9950X3D.
    struct Cost { double seconds; uint64_t bytes; };
    Cost compile_cost() const {
        std::vector<int> n; double all = 0, longest = 0;
        for (const auto& hero : launches) for (const auto& street : hero) for (const Launch& l : street) {
            const double x = l.scans, train = 0.07 + 0.073 * x + 0.0017 * x * x, evaluate = 0.08 + 0.057 * x + 0.0003 * x * x;
            all += train + evaluate; longest = std::max(longest, train); n.insert(n.end(), 2, l.scans);
        }
        const size_t threads = std::min<size_t>(n.size(), std::max(1u, std::thread::hardware_concurrency()));
        std::partial_sort(n.begin(), n.begin() + threads, n.end(), std::greater<>());
        return {std::max(longest, all / threads), (64 + 6 * std::accumulate(n.begin(), n.begin() + threads, uint64_t(0))) << 20};
    }

    void compile(const Compiler& cc) {
        need(device_bytes);
        const auto t0 = Clock::now();
        std::vector<int> order(source.size()); binary.resize(source.size());
        std::iota(order.begin(), order.end(), 0); std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return source[x].size() > source[y].size(); });
        parallel(int(source.size()), [&](int i) { binary[order[i]] = cc.get(source[order[i]], options[order[i]]); });       // the longest first
        compile_ms = ms_since(t0);
    }
    /// Fills the device with the compiled kernels and the tables. After an exception the destructor gives everything back.
    void start() {
        for (int p = 0; p < 2; ++p) for (int st = 0; st < 3; ++st) for (Launch& l : launches[p][st]) for (int train = opt.timing; train < 2; ++train) {
            cudaLibrary_t lib; CU(cudaLibraryLoadData(&lib, binary[l.code[train]].data(), nullptr, nullptr, 0, nullptr, nullptr, 0)); libraries.push_back(lib);
            CU(cudaLibraryGetKernel(&l.f[train], lib, "run"));
            if (train) { cudaFuncAttributes x{}; CU(cudaFuncGetAttributes(&x, l.f[1])); l.regs = x.numRegs; l.shared = int(x.sharedSizeBytes); }
        }
        binary.clear();
        for (auto& f : uploads) f();
        uploads.clear();
    }

    void iterate(int t) {
        const double x = std::pow(std::max(0, t - 1), 1.5);
        int r = 0; for (int k = 1; k <= t; k *= 4) r = k;       // the average starts over at every power of 4
        const double u = t - r, w = std::pow(u / (u + 1), 3.0);
        Z = w * Z + 1;
        a.pos = float(x / (x + 1)); a.neg = 0.5f; a.beta = float(1 / Z);
        for (int p = 0; p < 2; ++p) { a.seed = uint32_t(2 * t + p + 1) * 0x9E3779B1u + opt.seed * 0x7F4A7C15u; sweep(p, true, false); }
    }
    /// Counterfactual values per flop hand of the hero: his best response, or his average strategy, against the opponent's average.
    std::vector<float> values(int hero, bool br) {
        sweep(hero, false, br);
        std::vector<float> v(g.hand[hero].size());
        read(v.data(), a.root, v.size());
        return v;
    }
    double total(int hero, const std::vector<float>& v) const { double s = 0; for (size_t i = 0; i < v.size(); ++i) s += double(g.weight[hero][i]) * v[i]; return s / g.mass; }
    double exploitability() {                      // what the players would gain by a best response, on average; with rake the two EVs do not cancel
        double x = total(0, values(0, true)) + total(1, values(1, true));
        if (g.spot.rake_rate > 0) x -= total(0, values(0, false)) + total(1, values(1, false));
        return 100 * 0.5 * x / g.spot.pot;
    }
    /// The average strategies and values on the host: what is needed for the decisions of the first `streets` streets.
    Solution solution(int streets) {
        Solution s(g); s.streets = streets; for (int st = 0; st < 3; ++st) s.info[st] = info[st];
        const size_t n = streets < 3 ? size_t(info[streets][0].sb[0]) : nS, NT = g.turn.size();
        s.avg.resize(n);
        if (opt.q16) read(s.avg.data(), static_cast<const u16*>(a.S), n);
        else { std::vector<float> v(n); read(v.data(), static_cast<const float*>(a.S), n); for (size_t i = 0; i < n; ++i) s.avg[i] = u16(std::lround(v[i] * 65535)); }
        if (opt.q16 && g.perm.size() > 1) { even_out(s); CU(cudaMemcpy(a.S, s.avg.data(), n * sizeof(u16), cudaMemcpyHostToDevice)); }
        for (int p = 0; p < 2; ++p) {
            sweep(p, false, false);
            const size_t H = g.hand[p].size(), F = g.RSF[p];                                     // the rows of the device end in padding
            std::vector<float> d(g.line[1].size() * NT * F);
            read(d.data(), a.cfvT, d.size());
            s.turn[p].resize(g.line[1].size() * NT * H);
            for (size_t i = 0; i < g.line[1].size() * NT; ++i) std::copy_n(&d[i * F], H, &s.turn[p][i * H]);
            if (streets < 2) continue;
            d.resize(value_rows * F); read(d.data(), a.cfvR, d.size());
            s.river[p].assign(g.line[2].size() * NT * H, 0.0f);
            for (size_t l = 0; l < info[2].size(); ++l) for (size_t t = 0; t < NT; ++t) for (size_t c = 0; c < info[2][l].nrow; ++c) {
                const float* from = &d[(info[2][l].row0 + t * info[2][l].nrow + c) * F]; float* to = &s.river[p][(l * NT + t) * H];
                for (size_t i = 0; i < H; ++i) to[i] += from[i];
            }
        }
        return s;
    }

private:
    /// Hands that differ only in suits which the board does not tell apart get the same strategy, their mean: the random rounding let them drift apart.
    void even_out(Solution& s) const {
        for (int st = 0; st < s.streets; ++st) for (int p = 0; p < 2; ++p) parallel(st == 2 ? int(g.board.size()) : st == 1 ? int(g.turn.size()) : 1, [&](int u) {
            std::vector<uint16_t> like = g.like(p, st, u);
            if (like == g.gmap[p][0]) return;
            if (st == 2) { std::vector<uint16_t> row; for (int i : g.order[p][u]) row.push_back(like[i]); like = std::move(row); }
            std::vector<uint32_t> n(g.hand[p].size()), sum(n.size());
            for (uint16_t r : like) ++n[r];
            const size_t stride = st == 2 ? g.RT[p] : g.RSF[p];
            for (size_t l = 0; l < info[st].size(); ++l) for (int k = 0; k < g.tree[g.line[st][l].tree].sslots[p]; ++k) {
                u16* row = &s.avg[info[st][l].sb[p] + size_t(u) * info[st][l].sstep[p] + size_t(k) * stride];
                std::fill(sum.begin(), sum.end(), 0);
                for (size_t i = 0; i < like.size(); ++i) sum[like[i]] += row[i];
                for (size_t i = 0; i < like.size(); ++i) row[i] = u16(sum[like[i]] / n[like[i]]);
            }
        });
    }
    std::vector<std::vector<Job>> job_lists;
    std::vector<std::function<void()>> uploads;                                                                  // the device buffers to come, in order
    std::vector<void*> buffers; std::vector<cudaLibrary_t> libraries; std::vector<std::string> binary;           // binary: per source

    static void need(size_t bytes) {               // Windows does not refuse: it takes memory of the PC, which is much too slow
        size_t free = 0, total = 0; CU(cudaMemGetInfo(&free, &total));
        if (bytes > free) throw std::runtime_error("CUDA out of memory: needs " + std::to_string(bytes >> 20) + " MiB, " + std::to_string(free >> 20) + " MiB free");
    }
    void* alloc(size_t bytes) { void* d = nullptr; need(bytes); CU(cudaMalloc(&d, bytes)); buffers.push_back(d); CU(cudaMemset(d, 0, bytes)); return d; }
    template <class V> void upload(const V*& to, std::vector<V> v) {
        v.resize(std::max<size_t>(1, v.size())); device_bytes += v.size() * sizeof(V);
        uploads.push_back([this, &to, v = std::move(v)] { void* d = alloc(v.size() * sizeof(V)); CU(cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice)); to = static_cast<const V*>(d); });
    }
    template <class V> void reserve(V*& to, size_t bytes) { device_bytes += bytes; uploads.push_back([this, &to, bytes] { to = static_cast<V*>(alloc(bytes)); }); }
    template <class V> static void read(V* to, const V* from, size_t n) { CU(cudaMemcpy(to, from, n * sizeof(V), cudaMemcpyDeviceToHost)); }

    void trees() {                                 // code and amounts of every tree; trees with the same code share a shape
        for (int p = 0; p < 2; ++p) for (const Tree& t : g.tree) {
            const TreeCode ev(t, p, false, opt.lead), tr(t, p, true, opt.lead);
            auto& all = shapes[p][t.street];
            const auto it = std::find_if(all.begin(), all.end(), [&](const Shape& s) { return s.body[1] == tr.body; });
            shape_of[p].push_back(int(it - all.begin())); amount_of[p].push_back(int(amounts.size()));
            if (it == all.end()) all.push_back({{ev.body, tr.body}, int(tr.amount.size()), tr.scans});
            amounts.insert(amounts.end(), tr.amount.begin(), tr.amount.end());
        }
        amounts.insert(amounts.end(), 1024, 0.0f);  // a block reads as many amounts as the largest tree of its kernel has
    }
    void layout() {
        const int NT = int(g.turn.size()), NB = int(g.board.size());
        for (int st = 0; st < 3; ++st) for (size_t i = 0; i < g.line[st].size(); ++i) {
            const Line& l = g.line[st][i]; const Tree& t = g.tree[l.tree];
            LineInfo x{}; x.child0 = uint32_t(l.child0);
            for (int p = 0; p < 2; ++p) {
                const size_t hands = st == 2 ? g.RT[p] : g.RSF[p], units = st == 2 ? NB : st == 1 ? NT : 1;
                x.rb[p] = nR; x.sb[p] = nS; x.rstep[p] = uint32_t(hands * t.slots[p]); x.sstep[p] = uint32_t(hands * t.sslots[p]);
                nR += (units * x.rstep[p] + 63) / 64 * 64; nS += (units * x.sstep[p] + 63) / 64 * 64;
                x.shape[p] = uint32_t(shape_of[p][l.tree]); x.amount[p] = uint32_t(amount_of[p][l.tree]);
                x.path0[p] = uint32_t(steps.size()); path(st, int(i), p); x.npath[p] = uint16_t(steps.size() - x.path0[p]);
            }
            info[st].push_back(x);
        }
    }
    void path(int st, int i, int p) {              // the actions of player p on the way to line i of street st
        if (st == 0) return;
        const Line& l = g.line[st][i];
        path(st - 1, l.parent, p);
        const Tree& t = g.tree[g.line[st - 1][l.parent].tree]; const LineInfo& x = info[st - 1][l.parent];
        std::vector<Step> rev;
        for (int n = t.leaf[l.leaf]; t.n[n].parent >= 0; n = t.n[n].parent) {
            const int d = t.n[n].parent;
            if (t.n[d].player != p) continue;
            Step s{}; s.A = uint16_t(t.n[d].child.size()); s.a = uint16_t(t.n[n].pact);
            s.r = x.rb[p] + size_t(t.slot[d]) * g.RSF[p]; s.s = x.sb[p] + size_t(t.sslot[d]) * g.RSF[p];
            if (st == 2) { s.rt = x.rstep[p]; s.st = x.sstep[p]; }
            rev.push_back(s);
        }
        steps.insert(steps.end(), rev.rbegin(), rev.rend());
    }
    /// On the river every shape gets its own kernel, which runs faster. Before it small shapes share one, up to about 32 scans: the
    /// time to compile a kernel grows faster than its size.
    std::vector<int> split(const std::vector<Shape>& all, int st) const {
        std::vector<int> to(all.size()), order; std::iota(to.begin(), to.end(), 0);
        if (st == 2) return to;
        order = to; std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return all[x].scans > all[y].scans; });
        std::vector<int> load(std::accumulate(all.begin(), all.end(), 0, [](int n, const Shape& s) { return n + s.scans; }) / 32 + 1);
        for (int i : order) { const auto least = std::min_element(load.begin(), load.end()); to[i] = int(least - load.begin()); *least += all[i].scans; }
        return to;
    }
    int cells(int p, int st) const { return st == 2 ? g.RS[p] : g.RSF[p]; }
    int entries(int p, int st) const { return st == 2 ? g.LR[p] : g.LF[p]; }
    void plan() {                                  // one launch per kernel; blocks of about equal work
        const int NT = int(g.turn.size());
        std::map<std::pair<int, int>, int> lines;                       // river lines per pair of shapes
        for (const LineInfo& x : info[2]) ++lines[{x.shape[0], x.shape[1]}];
        for (LineInfo& x : info[2]) {
            x.nrow = uint32_t(std::clamp((opt.jobs + lines[{x.shape[0], x.shape[1]}] * NT - 1) / (lines[{x.shape[0], x.shape[1]}] * NT), 1, 24));
            x.row0 = uint32_t(value_rows); value_rows += size_t(x.nrow) * NT;
        }
        for (int p = 0; p < 2; ++p) for (int st = 0; st < 3; ++st) {
            part[p][st] = split(shapes[p][st], st);
            std::map<int, std::vector<int>> group;
            for (size_t i = 0; i < info[st].size(); ++i) group[part[p][st][info[st][i].shape[p]]].push_back(int(i));
            for (const auto& [kernel, ls] : group) {
                std::vector<Job> jobs; int most = 1;
                for (int t = 0; t < (st == 0 ? 1 : NT); ++t) for (int i : ls) for (uint32_t c = 0; c < (st == 2 ? info[2][i].nrow : 1); ++c) {
                    Job j{}; j.line = uint32_t(i); j.t = uint32_t(t); j.b0 = uint32_t(t); j.b1 = j.b0 + 1; j.out = uint32_t(i * NT + t);
                    if (st == 2) {
                        const int b0 = g.board0[t], n = g.board0[t + 1] - b0, k = int(info[2][i].nrow);
                        j.b0 = uint32_t(b0 + n * int(c) / k); j.b1 = uint32_t(b0 + n * (int(c) + 1) / k); j.out = info[2][i].row0 + uint32_t(t * k) + c;
                        most = std::max(most, int(j.b1 - j.b0));
                    }
                    jobs.push_back(j);
                }
                Launch l{}; l.n = int(jobs.size()); l.part = kernel; l.lines = int(ls.size()); l.chunks = most;
                for (size_t i = 0; i < shapes[p][st].size(); ++i) if (part[p][st][i] == kernel) l.scans += shapes[p][st][i].scans;
                l.warps = (std::max({cells(p, st) / 4, cells(1 - p, st) / 4, entries(1 - p, st) / 8}) + 31) / 32;
                job_lists.push_back(std::move(jobs)); launches[p][st].push_back(l);
            }
        }
    }
    void programs() {
        for (int p = 0; p < 2; ++p) for (int st = 0; st < 3; ++st) for (Launch& l : launches[p][st]) for (int train = opt.timing; train < 2; ++train) {
            std::vector<std::pair<int, const std::string*>> cases; int namt = 1;
            for (size_t i = 0; i < shapes[p][st].size(); ++i) if (part[p][st][i] == l.part) { cases.push_back({int(i), &shapes[p][st][i].body[train]}); namt = std::max(namt, shapes[p][st][i].amounts); }
            auto def = [](const char* n, int v) { return "-D" + std::string(n) + "=" + std::to_string(v); };
            std::vector<std::string> o{def("HERO", p), def("STREET", st), def("TRAIN", train), std::string("-DFMT=") + (opt.q16 ? "Q16" : "F32"), def("NW", l.warps), def("CQ", g.most[1 - p] + 4), def("CL", 2 * g.most[1 - p] + 56),
                def("FP", g.most[p] + 4), def("FQ", g.most[1 - p] + 4), def("NAMT", namt)};
            if (opt.regs) o.push_back("-maxrregcount=" + std::to_string(opt.regs));
            l.code[train] = int(source.size()); source.push_back(kernel_source(cases)); options.push_back(o);
        }
    }
    void tables() {
        const int NT = int(g.turn.size()), NB = int(g.board.size()), G = int(g.perm.size());
        std::vector<uint32_t> board(size_t(NB) * 2);
        for (int p = 0; p < 2; ++p) {
            const int q = 1 - p, F = g.RSF[p];
            for (int river = 0; river < 2; ++river) {
                const int n = river ? NB : 1, C = cells(p, 2 * river), Cq = cells(q, 2 * river), E = entries(q, 2 * river);
                std::vector<uint32_t> hero(size_t(n) * 3 * C); std::vector<uint16_t> list(size_t(n) * E), seg(size_t(n) * (E / 8));
                std::vector<int> ip(g.hand[p].size()), iq(g.hand[q].size()); std::iota(ip.begin(), ip.end(), 0); std::iota(iq.begin(), iq.end(), 0);
                const std::vector<int> zp(ip.size(), 0), zq(iq.size(), 0);                     // before the river all hands are equal
                parallel(n, [&](int b) {
                    fill_tables(river ? g.order[p][b] : ip, river ? g.strength[p][b] : zp, g.cards[p], C, &hero[size_t(b) * 3 * C],
                                river ? g.order[q][b] : iq, river ? g.strength[q][b] : zq, g.cards[q], Cq, E, &list[size_t(b) * E], &seg[size_t(b) * (E / 8)]);
                });
                upload(tab[river].hero[p], std::move(hero)); upload(tab[river].list[q], std::move(list)); upload(tab[river].seg[q], std::move(seg));
            }
            std::vector<uint16_t> order(size_t(NB) * g.RS[p], uint16_t(F - 1)), gm(size_t(G) * F, uint16_t(F - 1));
            for (int b = 0; b < NB; ++b) { for (int k = 0; k < g.count[p][b]; ++k) order[size_t(b) * g.RS[p] + k] = uint16_t(g.order[p][b][k]); board[2 * b] |= uint32_t(g.count[p][b]) << (16 * p); }
            for (int k = 0; k < G; ++k) std::copy(g.gmap[p][k].begin(), g.gmap[p][k].end(), gm.begin() + size_t(k) * F);
            std::vector<float> range(F, 0.0f), alive(size_t(NT) * F, 0.0f);
            std::copy(g.weight[p].begin(), g.weight[p].end(), range.begin());
            for (int t = 0; t < NT; ++t) for (size_t i = 0; i < g.hand[p].size(); ++i) alive[size_t(t) * F + i] = g.cards[p][i][0] != g.turn[t].c && g.cards[p][i][1] != g.turn[t].c;
            upload(a.order[p], std::move(order)); upload(a.gmap[p], std::move(gm)); upload(a.range[p], std::move(range)); upload(a.alive[p], std::move(alive));
        }
        for (int b = 0; b < NB; ++b) { const auto& m = g.board[b].g; board[2 * b + 1] = uint32_t(m.size() - 1); for (size_t k = 1; k < m.size(); ++k) board[2 * b + 1] |= uint32_t(m[k]) << (8 * k); }
        std::vector<uint16_t> deal;
        for (int t = 0; t < NT; ++t) for (int k : g.turn[t].g) { deal.push_back(uint16_t(t)); deal.push_back(uint16_t(g.inv[k])); }
        a.ndeal = int(deal.size()) / 2; a.NT = NT;
        upload(a.board, std::move(board)); upload(a.deal, std::move(deal));
        for (int st = 0; st < 3; ++st) upload(dline[st], info[st]);
        upload(a.step, steps); upload(a.amount, amounts);
        size_t k = 0; for (int p = 0; p < 2; ++p) for (int st = 0; st < 3; ++st) for (Launch& l : launches[p][st]) upload(l.jobs, std::move(job_lists[k++]));
        const size_t F = std::max(g.RSF[0], g.RSF[1]), w = opt.q16 ? 2 : 4;
        reserve(a.cfvR, value_rows * F * 4); reserve(a.cfvT, g.line[1].size() * NT * F * 4); reserve(a.root, F * 4);
        reserve(a.R, nR * w); reserve(a.S, nS * w);
        // regrets as half floats: the largest possible one-step regret is 1 / HEADROOM of the largest half
        double amax = 0, reach = 0;
        for (const Tree& t : g.tree) for (const Node& n : t.n) amax = std::max(amax, double(n.amount));
        for (const auto& v : g.weight) reach = std::max(reach, std::accumulate(v.begin(), v.end(), 0.0));
        a.rscale = opt.q16 ? float(65504.0 / HEADROOM / (amax * reach)) : 1.0f;
    }

    void sweep(int hero, bool train, bool br) {
        a.br = br;
        for (int st = 2; st >= 0; --st) {
            a.line = dline[st]; a.next = st < 2 ? dline[st + 1] : nullptr;
            const Tables& x = tab[st == 2];
            for (int p = 0; p < 2; ++p) { a.hero[p] = x.hero[p]; a.list[p] = x.list[p]; a.seg[p] = x.seg[p]; }
            const int q = 1 - hero;
            a.cp = cells(hero, st); a.cq = cells(q, st); a.cl = entries(q, st); a.fp = g.RSF[hero]; a.fq = g.RSF[q];
            a.np = st == 2 ? g.RT[hero] : a.fp; a.nq = st == 2 ? g.RT[q] : a.fq;
            for (Launch& l : launches[hero][st]) {
                a.job = l.jobs;
                const auto c = Clock::now(); void* par[] = {&a};
                CU(cudaLaunchKernel(l.f[train], dim3(l.n), dim3(32 * l.warps), par, 0, nullptr));
                if (opt.profile && train) { CU(cudaDeviceSynchronize()); const double d = ms_since(c); spent[hero][st] += d; l.ms += d; }
            }
        }
    }
};
}  // namespace deepsolver::street
