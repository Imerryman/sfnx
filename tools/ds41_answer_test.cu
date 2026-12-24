// How fast does the CPU pool's answer reach a stage's cards, and does it arrive whole? Without a model: threads on both sockets write their parts into a mailbox as the pool does (cpu_mailbox.hpp), the cards
// of one stage wait for the number and add the parts up, all at the same time. Every row is compared, bit for bit, with (x + part 0) + part 1.
//   ds41_answer_test [busy]     two or four visible cards of one socket, those behind one switch side by side; busy: ten more threads a node read the RAM all the time, as the pool does for the next request
// By turns: where the mailbox lies (the cards' own node or the other), how the writers store (through their caches, as the pool does, or streaming), and how the cards read:
//   today      tier::k_tier_wait_add's way: four blocks, uncached loads of 16 bytes, one part after the other
//   lines      plain loads behind the acquire of the number (whole lines), a few places' two parts on their way together, in so many blocks
//   halves     two cards behind one switch: each reads half of the columns and stores its sums on both (Astra's B6)
//   quarters   each reads a quarter and stores its sums on all four (O3 of the anatomy's second round)
//   one sum    the writers add the two parts up, whoever of the two sockets comes second to a band; a card reads one part. x + (part 0 + part 1), so the last bit may differ from today's; what that costs the
//              writers is printed beside it
//   ... rounded   the same with four rounded values a word (ds41_quads.hpp, FNX_DS41_ANSWER_QUADS), 10 KB a row: x + what the word carries
#include "../src/cpu_mailbox.hpp"
#include "../src/ds41_answer.cuh"
#include "../src/model.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <memory>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace fnx;
namespace {
constexpr int NODES = 2, SLOTS = 64, WRITERS = 6, REPS = 40, MOST_BLOCKS = 32, BAND = 160;   // BAND: columns of a job of the pool
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------- the cards' side
struct Read {
    const cpu::MbRespHead* a;
    const float* part;               // [2][MB_ROWS][row]
    size_t row, gap;                 // floats from a row to the next, from a part to the next
    const float* x;                  // what the cards have already, the same on each
    float* out[4];                   // [T][N] on this card, then on those that get this one's columns
    unsigned* there[4];              // each of them: [MOST_BLOCKS] words, the number once that block's columns are there
    unsigned* mine[4];               // this card's own, by who writes them
    int peers;                       // cards that share the columns, without this one
    unsigned seq;
    int T, first, columns;
    unsigned long long* t;           // [blocks][2] when the number was seen and when all was done, ns
};
__device__ __forceinline__ unsigned long long card_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned acquire(const unsigned* p) { unsigned v; asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
template <bool LINES> __device__ __forceinline__ float4 load(const float4* p) { if constexpr (LINES) return *p; else return __ldcv(p); }
// U: places of a thread whose loads are on their way together; 1: one part after the other, as today
template <bool LINES, int U, int PARTS>
__global__ void __launch_bounds__(256) k_read(Read a) {
    const int tid = threadIdx.x, b = blockIdx.x, step = gridDim.x * 256, nq = a.columns / 4, all = a.T * nq;
    if (!tid) {
        while (acquire(&a.a->seq) != a.seq) __nanosleep(64);
        a.t[2 * b] = card_ns();
    }
    __syncthreads();
    for (int at = b * 256 + tid; at < all; at += U * step) {
        float4 q[U][2], v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = min(at + u * step, all - 1), t = i / nq, j = a.first / 4 + i - t * nq;
            const float4* p = reinterpret_cast<const float4*>(a.part + t * a.row) + j;
            v[u] = reinterpret_cast<const float4*>(a.x + (size_t) t * N)[j];
            q[u][0] = load<LINES>(p);
            if constexpr (U == 1) v[u].x += q[u][0].x, v[u].y += q[u][0].y, v[u].z += q[u][0].z, v[u].w += q[u][0].w;
            if constexpr (PARTS == 2) q[u][1] = load<LINES>(p + a.gap / 4);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = at + u * step;
            if (i >= all) break;
            const int t = i / nq, j = a.first / 4 + i - t * nq;
            if constexpr (U > 1) v[u].x += q[u][0].x, v[u].y += q[u][0].y, v[u].z += q[u][0].z, v[u].w += q[u][0].w;
            if constexpr (PARTS == 2) v[u].x += q[u][1].x, v[u].y += q[u][1].y, v[u].z += q[u][1].z, v[u].w += q[u][1].w;
            for (int c = 0; c <= a.peers; ++c) reinterpret_cast<float4*>(a.out[c] + (size_t) t * N)[j] = v[u];
        }
    }
    if (a.peers) {
        __threadfence_system();
        __syncthreads();
        if (tid < a.peers) asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(a.there[tid + 1] + b), "r"(a.seq) : "memory");
        if (tid < a.peers) while (acquire(a.mine[tid + 1] + b) != a.seq);
    }
    __syncthreads();
    if (!tid) a.t[2 * b + 1] = card_ns();
}

// tier's four blocks over rounded words, two of them a load (k_answer_words, with the times that k_read takes)
__global__ void __launch_bounds__(256) k_read_words(Read a) {
    const int tid = threadIdx.x, b = blockIdx.x, nq = a.columns / 8, all = a.T * nq;
    if (!tid) {
        while (acquire(&a.a->seq) != a.seq) __nanosleep(64);
        a.t[2 * b] = card_ns();
    }
    __syncthreads();
    for (int at = b * 256 + tid; at < all; at += gridDim.x * 256) {
        const int t = at / nq, j = a.first / 8 + at - t * nq;
        const ulonglong2 q = __ldcv(reinterpret_cast<const ulonglong2*>(a.part + t * a.row) + j);
        const float4 x = ds41::quad_of(q.x), y = ds41::quad_of(q.y), *from = reinterpret_cast<const float4*>(a.x + (size_t) t * N) + 2 * j;
        float4 v = from[0], w = from[1];
        v.x += x.x, v.y += x.y, v.z += x.z, v.w += x.w, w.x += y.x, w.y += y.y, w.z += y.z, w.w += y.w;
        float4* to = reinterpret_cast<float4*>(a.out[0] + (size_t) t * N) + 2 * j;
        to[0] = v, to[1] = w;
    }
    __syncthreads();
    if (!tid) a.t[2 * b + 1] = card_ns();
}

// ---------------------------------------------------------------- the host's side
std::vector<int> cpus_of(int node) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string s, r;
    std::getline(f, s);
    std::vector<int> v;
    std::stringstream in(s);
    while (std::getline(in, r, ',')) { int a, b; const int n = std::sscanf(r.c_str(), "%d-%d", &a, &b); if (n >= 1) for (int c = a; c <= (n == 2 ? b : a); ++c) v.push_back(c); }
    if (v.empty()) throw std::runtime_error("no CPUs on node " + std::to_string(node));
    return v;
}
int node_of_card(int c) {
    char id[32];
    ck(cudaDeviceGetPCIBusId(id, sizeof id, c));
    std::string s(id);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char x) { return char(std::tolower(x)); });
    std::ifstream f("/sys/bus/pci/devices/" + s.substr(s.size() - 12) + "/numa_node");
    int n = 0;
    f >> n;
    return std::max(n, 0);
}
int node_of_page(void* p) { int n = -1; return syscall(SYS_get_mempolicy, &n, nullptr, 0, p, 3 /* MPOL_F_NODE | MPOL_F_ADDR */) ? -1 : n; }
struct Mailbox {   // of page-locked memory from one node, as cudaHostAlloc gives it to a thread that may take it from there alone
    cpu::MbLayout L;
    void* base = nullptr;
    int node;
    explicit Mailbox(int want) : node(want) {
        L.k_in = N, L.n_out = N, L.parts = NODES, L.max_ent = 192, L.slots = SLOTS;
        unsigned long mask = 1ul << want;
        const bool bound = !syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, &mask, sizeof mask * 8);
        ck(cudaHostAlloc(&base, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(base, 0, L.bytes());
        syscall(SYS_set_mempolicy, 0, nullptr, 0);
        const int is = node_of_page(static_cast<char*>(base) + L.bytes() / 2);
        if (!bound || is != want) std::printf("  (a mailbox asked for on node %d lies on node %d)\n", want, is), node = is;
    }
    ~Mailbox() { cudaFreeHost(base); }
};
float value(int p, int t, int j, int rep) { return float((j * 7 + t * 131 + rep * 29 + p * 517) % 4093 - 2046) * (p ? .0017f : .0031f); }
// WRITERS threads a node, each with its columns of every row of the node's part
class Pool {
    std::vector<std::thread> threads_;
    std::atomic<unsigned> go_{0}, done_{0};
    std::atomic<bool> stop_{false};
    std::function<void(int, int)> work_;

public:
    Pool() {
        for (int p = 0; p < NODES; ++p) {
            const auto cpus = cpus_of(p);
            for (int w = 0; w < WRITERS; ++w)
                threads_.emplace_back([this, p, w, cpu = cpus[size_t(w + 2) % cpus.size()]] {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpu, &set);
                    sched_setaffinity(0, sizeof set, &set);
                    unsigned seen = 0;
                    while (true) {
                        while (go_.load(std::memory_order_acquire) == seen) {
                            if (stop_.load()) return;
                            _mm_pause();
                        }
                        ++seen;
                        work_(p, w);
                        done_.fetch_add(1, std::memory_order_release);
                    }
                });
        }
    }
    ~Pool() { stop_ = true; for (auto& t : threads_) t.join(); }
    void run(std::function<void(int, int)> f) {
        work_ = std::move(f), done_ = 0, go_.fetch_add(1, std::memory_order_release);
        while (done_.load(std::memory_order_acquire) != threads_.size()) _mm_pause();
    }
};
// The RAM as busy as when the pool reads experts: threads that stream over memory of their own node
class Load {
    std::vector<std::thread> threads_;
    std::atomic<bool> stop_{false};
    std::atomic<long long> read_{0};

public:
    static constexpr int THREADS = 10;
    explicit Load(bool on) {
        for (int p = 0; on && p < NODES; ++p) {
            const auto cpus = cpus_of(p);
            for (int w = 0; w < THREADS; ++w)
                threads_.emplace_back([this, cpu = cpus[size_t(w + 2 + WRITERS) % cpus.size()]] {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpu, &set);
                    sched_setaffinity(0, sizeof set, &set);
                    constexpr size_t FLOATS = size_t(64) << 20;
                    std::unique_ptr<float, void (*)(void*)> mem(static_cast<float*>(std::aligned_alloc(4096, FLOATS * 4)), std::free);
                    std::memset(mem.get(), 1, FLOATS * 4);
                    __m128 keep = _mm_setzero_ps();
                    while (!stop_.load(std::memory_order_relaxed))
                        for (size_t at = 0; at < FLOATS && !stop_.load(std::memory_order_relaxed); at += 1 << 18) {
                            for (size_t i = at; i < at + (1 << 18); i += 16) keep = _mm_add_ps(keep, _mm_load_ps(mem.get() + i));
                            read_.fetch_add(1 << 20, std::memory_order_relaxed);
                        }
                    volatile float sink = _mm_cvtss_f32(keep);
                    (void) sink;
                });
        }
    }
    ~Load() { stop_ = true; for (auto& t : threads_) t.join(); }
    double gbs() {   // over a tenth of a second
        const long long a = read_.load();
        const double t0 = now_us();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        return double(read_.load() - a) / (now_us() - t0) / 1000;
    }
};
struct Card {
    float *x = nullptr, *out = nullptr;
    unsigned* words = nullptr;             // [4][MOST_BLOCKS], by who writes them
    unsigned long long* t = nullptr;
    cudaStream_t st = nullptr;
};
struct Way { const char* name; int blocks, share, parts; void (*launch)(const Read&, int, cudaStream_t); };   // share: cards that divide the columns among them; parts: 1 if the writers add them up
void launch_words(const Read& r, int blocks, cudaStream_t st) { k_read_words<<<blocks, 256, 0, st>>>(r); }
template <bool LINES, int U, int PARTS = 2> void launch(const Read& r, int blocks, cudaStream_t st) { k_read<LINES, U, PARTS><<<blocks, 256, 0, st>>>(r); }
// The writers' work on one request: every band of a node's part, T rows. joined[band]: how many nodes are done with it. Returns through ns what the stores took, the values being ready before
struct Writers {
    struct alignas(64) Line { std::atomic<int> nodes; };   // (a line each, as in the pool)
    Line joined[N / BAND];
    std::atomic<long long> ns{0};
    void begin() { for (auto& j : joined) j.nodes.store(0, std::memory_order_relaxed); }
    void write(const cpu::MbLayout& L, cpu::MbRespHead* a, int p, int w, int T, int rep, bool stream, bool one) {
        const auto put = [](float* to, __m128 v, bool past) { if (past) _mm_stream_ps(to, v); else _mm_store_ps(to, v); };
        alignas(64) float own[cpu::MB_ROWS][BAND];
        long long spent = 0;
        for (int k = w; k < N / BAND; k += WRITERS) {
            const int lo = k * BAND;
            for (int t = 0; t < T; ++t) for (int j = 0; j < BAND; ++j) own[t][j] = value(p, t, lo + j, rep);
            const double t0 = now_us();
            const auto add = [&](const float* mine, size_t pitch, int other) {   // into part 0, whoever does it
                for (int t = 0; t < T; ++t) {
                    float* to = L.part(a, 0, t) + lo; const float* from = L.part(a, other, t) + lo;
                    for (int j = 0; j < BAND; j += 4) put(to + j, _mm_add_ps(_mm_load_ps(mine + size_t(t) * pitch + j), _mm_load_ps(from + j)), stream);
                }
            };
            if (one && joined[k].nodes.load(std::memory_order_acquire)) add(own[0], BAND, 1 - p);
            else {
                for (int t = 0; t < T; ++t) for (int j = 0; j < BAND; j += 4) put(L.part(a, p, t) + lo + j, _mm_load_ps(own[t] + j), stream && !one);
                if (one && joined[k].nodes.fetch_add(1, std::memory_order_acq_rel)) add(L.part(a, p, 0) + lo, L.part_row(), 1 - p);   // (both at once)
            }
            _mm_sfence();
            spent += (long long) ((now_us() - t0) * 1000);
        }
        ns.fetch_add(spent, std::memory_order_relaxed);
    }
};

// The engine's own launches, tier::wait_add and answer_halves: three layers behind each other over one buffer, the answer in two parts and in one, a row without a cold expert, a layer without any, and one
// card whose sum of the layer comes 200 us after the answer: a neighbour that writes too early would lose its columns
__global__ void k_sum(const float* x, float* out, int T, float plus, unsigned wait_us) {
    for (const unsigned long long t0 = card_ns(); card_ns() - t0 < wait_us * 1000ull;);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < T * N; i += gridDim.x * 256) out[i] = x[i] + plus;
}
long engine_launches(std::vector<Card>& c, const std::vector<float>& x, int home) {
    constexpr int LAYERS = 3;
    const int n = int(c.size());
    Mailbox m(home);
    struct Mine { int* ctl; int* nent; unsigned* err; unsigned long long* words; float* kept; };
    std::vector<Mine> d(c.size());
    for (int k = 0; k < n; ++k) {
        auto& q = d[size_t(k)];
        ck(cudaSetDevice(k)), ck(cudaMalloc(&q.ctl, 8)), ck(cudaMalloc(&q.nent, 4 * LAYERS)), ck(cudaMalloc(&q.err, 4)), ck(cudaMalloc(&q.words, ds41::ANSWER_TURNS * ds41::TURN_PEERS * 8)), ck(cudaMalloc(&q.kept, size_t(LAYERS) * cpu::MB_ROWS * N * 4));
        ck(cudaMemset(q.err, 0, 4)), ck(cudaMemset(q.words, 0, ds41::ANSWER_TURNS * ds41::TURN_PEERS * 8)), ck(cudaDeviceSynchronize());
    }
    long rows = 0;
    int tag = 100;
    const auto value_at = [](int l, int p, int t, int j, int tag) { return value(p, t, j, tag * LAYERS + l); };
    enum { WHOLE = 0, HALVES = 1, WORDS = 2, OWN = 3, OWN_WORDS = 4 };   // OWN: each card its own columns alone, as the shared layers have it at one and two rows
    const auto window = [&](int way, int parts, int T, int late, int empty, bool abort, bool torn = false) {   // torn: a word of the second layer's answer that is none
        const bool halves = way == HALVES, words = way == WORDS || way == OWN_WORDS, own_columns = way == OWN || way == OWN_WORDS;
        const int columns = N / n;
        ++tag;
        const uint32_t mask = T > 2 ? ~2u : ~0u;   // (row 1 has nothing from the CPU)
        for (int k = 0; k < n; ++k) {
            auto& q = d[size_t(k)];
            const int ctl[2] = {0, tag}, nent[LAYERS] = {empty == 0 ? 0 : 1, empty == 1 ? 0 : 1, empty == 2 ? 0 : 1};
            ck(cudaSetDevice(k)), ck(cudaMemcpy(q.ctl, ctl, 8, cudaMemcpyHostToDevice)), ck(cudaMemcpy(q.nent, nent, sizeof nent, cudaMemcpyHostToDevice)), ck(cudaDeviceSynchronize());
            ds41::Turns turns;
            turns.in = q.words, turns.tag = reinterpret_cast<unsigned*>(q.ctl + 1);
            const int group = k & ~3;
            for (int j = 0; j < n; ++j) turns.peer[j] = d[size_t(group + j)].words;
            for (int l = 0; l < LAYERS; ++l) {
                k_sum<<<20, 256, 0, c[size_t(k)].st>>>(c[size_t(k)].x, c[size_t(k)].out, T, float(l), late == k ? 200u : 0u);
                tier::CallDev call;
                call.box = m.base, call.L = m.L, call.ctl = q.ctl, call.call = l, call.layer = l, call.nent = q.nent + l, call.parts = parts == 1 ? 1 : 0;
                if (words) ds41::answer_words(call, T, c[size_t(k)].out, q.err, 2000000000ull, c[size_t(k)].st, own_columns ? k * columns : 0, own_columns ? columns : 0);
                else if (halves) ds41::answer_halves(call, T, c[size_t(k)].out, c[size_t(k ^ 1)].out, q.err, 2000000000ull, turns, k, k ^ 1, l, c[size_t(k)].st);
                else tier::wait_add(call, T, c[size_t(k)].out, N, q.err, 2000000000ull, c[size_t(k)].st, own_columns ? k * columns : 0, own_columns ? columns : 0);
                ck(cudaGetLastError()), ck(cudaMemcpyAsync(q.kept + size_t(l) * cpu::MB_ROWS * N, c[size_t(k)].out, size_t(T) * N * 4, cudaMemcpyDeviceToDevice, c[size_t(k)].st));
            }
        }
        for (int l = 0; l < LAYERS; ++l) {
            if (l == empty) continue;
            const uint32_t seq = tier::call_seq(uint32_t(tag), l);
            cpu::MbRespHead* a = m.L.resp(m.base, m.L.slot_of(seq));
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < N; ++j) {
                    const float v0 = value_at(l, 0, t, j, tag), v1 = value_at(l, 1, t, j, tag);
                    m.L.part(a, 0, t)[j] = parts == 1 ? v0 + v1 : v0, m.L.part(a, 1, t)[j] = parts == 1 ? 1e9f : v1;
                }
            for (int t = 0; words && t < T; ++t) {   // (in place: a word is half of its values)
                std::vector<unsigned long long> w(N / 4);
                const float* v = m.L.part(a, 0, t);
                for (int j = 0; j < N; j += 4) w[size_t(j / 4)] = ds41::quad_word(v[j], v[j + 1], v[j + 2], v[j + 3]);
                if (torn && l == 1 && t == 0) w[77] = 0;
                std::memcpy(m.L.part(a, 0, t), w.data(), N * 2);
            }
            a->rows = mask, a->err = cpu::MB_ERR_LIMIT;
            __atomic_store_n(&a->seq, abort && l == 1 ? seq ^ cpu::MB_ABORT : seq, __ATOMIC_RELEASE);
        }
        const std::string what = std::string(halves ? "halves" : words ? "rounded words" : "whole rows") + (own_columns ? " of its own columns, " : ", ") + std::to_string(parts) + " parts, T=" + std::to_string(T) + ", card " + std::to_string(late) + " late, layer " + std::to_string(empty) + " empty";
        for (int k = 0; k < n; ++k) {
            unsigned err = 0;
            ck(cudaSetDevice(k)), ck(cudaStreamSynchronize(c[size_t(k)].st)), ck(cudaMemcpy(&err, d[size_t(k)].err, 4, cudaMemcpyDeviceToHost));
            if (abort) {
                if (!(err & unsigned(tier::ERR_ABORT))) throw std::runtime_error("engine's launches, " + what + ": card " + std::to_string(k) + " did not see the abort");
                continue;
            }
            if (torn) {
                if (err != 2u) throw std::runtime_error("engine's launches, " + what + ": a word that is none: card " + std::to_string(k) + " flagged " + std::to_string(err));
                ck(cudaMemset(d[size_t(k)].err, 0, 4)), ck(cudaDeviceSynchronize());
                continue;
            }
            if (err) throw std::runtime_error("engine's launches, " + what + ": card " + std::to_string(k) + " flagged " + std::to_string(err));
            std::vector<float> got(size_t(LAYERS) * cpu::MB_ROWS * N);
            ck(cudaMemcpy(got.data(), d[size_t(k)].kept, got.size() * 4, cudaMemcpyDeviceToHost));
            for (int l = 0; l < LAYERS; ++l)
                for (int t = 0; t < T; ++t, ++rows)
                    for (int j = 0; j < N; ++j) {
                        const float own = x[size_t(t) * N + size_t(j)] + float(l), v0 = value_at(l, 0, t, j, tag), v1 = value_at(l, 1, t, j, tag);
                        float all = v0 + v1;
                        if (words) {
                            float x4[4];
                            for (int i = 0; i < 4; ++i) x4[i] = value_at(l, 0, t, (j & ~3) + i, tag) + value_at(l, 1, t, (j & ~3) + i, tag);
                            const unsigned long long bits = ds41::quad_word(x4[0], x4[1], x4[2], x4[3]);
                            all = ds41::quad_value(bits, j & 3, ds41::quad_step(bits));
                        }
                        const float want = l == empty || !(mask >> t & 1u) || (own_columns && j / columns != k) ? own : parts == 1 ? own + all : (own + v0) + v1, is = got[(size_t(l) * cpu::MB_ROWS + size_t(t)) * N + size_t(j)];
                        if (std::memcmp(&want, &is, 4)) throw std::runtime_error("engine's launches, " + what + ": card " + std::to_string(k) + ", layer " + std::to_string(l) + ", row " + std::to_string(t) + ", column " + std::to_string(j) + " is " + std::to_string(is) + ", not " + std::to_string(want));
                    }
        }
    };
    for (const int way : {WHOLE, HALVES, WORDS, OWN, OWN_WORDS})
        for (const int parts : {2, 1}) {
            if ((way == WORDS || way == OWN_WORDS) && parts == 2) continue;
            for (const int T : {1, 2, 3, 6, 10, cpu::MB_ROWS})
                for (int late = -1; late < n; ++late) window(way, parts, T, late, late < 0 ? -1 : late % LAYERS, false);
        }
    for (int k = 0; k < 40; ++k) window(HALVES, 1, 6, -1, -1, false);
    window(WORDS, 1, 6, -1, -1, false, true);
    window(HALVES, 2, 6, -1, -1, true);   // (the last: it leaves the cards flagged)
    return rows;
}

void run(bool busy) {
    int n = 0;
    ck(cudaGetDeviceCount(&n));
    if (n != 2 && n != 4) throw std::runtime_error("two or four visible cards of one socket");
    const int home = node_of_card(0);
    std::printf("%d cards on node %d:", n, home);
    std::vector<Card> c(static_cast<size_t>(n));
    std::vector<float> x(size_t(cpu::MB_ROWS) * N);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float((i * 48271) % 9973) * .0007f - 3.f;
    for (int k = 0; k < n; ++k) {
        char id[32];
        ck(cudaSetDevice(k)), ck(cudaDeviceGetPCIBusId(id, sizeof id, k));
        std::printf(" %s", id);
        for (int p = 0; p < n; ++p) if (p != k) { const auto e = cudaDeviceEnablePeerAccess(p, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e); cudaGetLastError(); }
        auto& d = c[size_t(k)];
        ck(cudaMalloc(&d.x, x.size() * 4)), ck(cudaMalloc(&d.out, x.size() * 4)), ck(cudaMalloc(&d.words, 4 * MOST_BLOCKS * 4)), ck(cudaMalloc(&d.t, MOST_BLOCKS * 16));
        ck(cudaMemcpy(d.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice)), ck(cudaMemset(d.words, 0, 4 * MOST_BLOCKS * 4)), ck(cudaDeviceSynchronize());
        ck(cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking));
    }
    std::printf("\n");
    std::printf(" the engine's launches: %ld rows as they should be, and an abort is seen\n", engine_launches(c, x, home));
    std::fflush(stdout);
    Pool pool;
    Load load(busy);
    if (busy) std::this_thread::sleep_for(std::chrono::seconds(2)), std::printf(" the RAM is read at %.0f GB/s meanwhile\n", load.gbs());
    const Way ways[] = {{"today", 4, 1, 2, launch<false, 1>},       {"uncached, 16 blocks", 16, 1, 2, launch<false, 1>}, {"lines, 4 blocks", 4, 1, 2, launch<true, 1>},      {"lines, 4 blocks, 2 places", 4, 1, 2, launch<true, 2>},
                        {"lines, 16 blocks", 16, 1, 2, launch<true, 1>}, {"lines, 16 blocks, 2 places", 16, 1, 2, launch<true, 2>}, {"halves, today's loads", 4, 2, 2, launch<false, 1>}, {"halves, lines, 16 x 2", 16, 2, 2, launch<true, 2>},
                        {"quarters, today's loads", 4, 4, 2, launch<false, 1>}, {"quarters, lines, 16 x 2", 16, 4, 2, launch<true, 2>},
                        {"one sum, today's loads", 4, 1, 1, launch<false, 1, 1>}, {"one sum, halves", 4, 2, 1, launch<false, 1, 1>}, {"one sum, quarters", 4, 4, 1, launch<false, 1, 1>}, {"one sum, rounded words", 4, 1, 1, launch_words}};
    static Writers writers;
    unsigned seq = 0;
    long rows = 0;
    for (const int where : {home, 1 - home}) {
        Mailbox m(where);
        for (const bool stream : {false, true}) {
            std::printf(" the mailbox on %s node, the parts written %s: us from the number to the last column on the last card, at 1, 3, 6 and 10 rows\n", m.node == home ? "the cards'" : "the other", stream ? "with streaming stores" : "through the caches");
            for (const auto& way : ways) {
                if (way.share > n) continue;
                std::printf("  %-28s", way.name);
                double band[4] = {};
                int at = 0;
                for (const int T : {1, 3, 6, 10}) {
                    double sum = 0, worst = 0;
                    writers.ns = 0;
                    for (int rep = 0; rep < REPS + 4; ++rep) {
                        ++seq;
                        cpu::MbRespHead* a = m.L.resp(m.base, m.L.slot_of(seq));
                        writers.begin();
                        pool.run([&](int p, int w) { writers.write(m.L, a, p, w, T, rep, stream, way.parts == 1); });
                        const bool words = way.launch == launch_words;
                        for (int t = 0; words && t < T; ++t) {   // (outside the clock: the pool's own way to write them is cpu_pool.cpp's)
                            std::vector<unsigned long long> w(N / 4);
                            const float* v = m.L.part(a, 0, t);
                            for (int j = 0; j < N; j += 4) w[size_t(j / 4)] = ds41::quad_word(v[j], v[j + 1], v[j + 2], v[j + 3]);
                            std::memcpy(m.L.part(a, 0, t), w.data(), N * 2);
                        }
                        const int cols = N / way.share;
                        for (int k = 0; k < n; ++k) {
                            auto& d = c[size_t(k)];
                            const int group = k / way.share * way.share;
                            Read r{a, m.L.part(a, 0, 0), m.L.part_row(), size_t(m.L.part(a, 1, 0) - m.L.part(a, 0, 0)), d.x, {d.out}, {}, {}, way.share - 1, seq, T, (k - group) * cols, cols, d.t};
                            for (int i = 1; i < way.share; ++i) {
                                const int o = group + (k - group + i) % way.share;
                                r.out[i] = c[size_t(o)].out, r.there[i] = c[size_t(o)].words + k % 4 * MOST_BLOCKS, r.mine[i] = d.words + o % 4 * MOST_BLOCKS;
                            }
                            ck(cudaSetDevice(k)), way.launch(r, way.blocks, d.st), ck(cudaGetLastError());
                        }
                        for (const double t0 = now_us(); now_us() - t0 < 40;) _mm_pause();   // (all of them stand at the number by then)
                        __atomic_store_n(&a->seq, seq, __ATOMIC_RELEASE);
                        double most = 0;
                        for (int k = 0; k < n; ++k) {
                            unsigned long long t[2 * MOST_BLOCKS];
                            std::vector<float> got(size_t(T) * N);
                            auto& d = c[size_t(k)];
                            ck(cudaSetDevice(k)), ck(cudaStreamSynchronize(d.st)), ck(cudaMemcpy(t, d.t, size_t(way.blocks) * 16, cudaMemcpyDeviceToHost)), ck(cudaMemcpy(got.data(), d.out, got.size() * 4, cudaMemcpyDeviceToHost));
                            unsigned long long a0 = ~0ull, z = 0;
                            for (int b = 0; b < way.blocks; ++b) a0 = std::min(a0, t[2 * b]), z = std::max(z, t[2 * b + 1]);
                            most = std::max(most, double(z - a0) / 1000);
                            for (int i = 0; i < T * N; ++i) {
                                const float v0 = value(0, i / N, i % N, rep), v1 = value(1, i / N, i % N, rep);
                                float all = v0 + v1;
                                if (words) {
                                    float x4[4];
                                    for (int q = 0; q < 4; ++q) x4[q] = value(0, i / N, (i % N & ~3) + q, rep) + value(1, i / N, (i % N & ~3) + q, rep);
                                    const unsigned long long bits = ds41::quad_word(x4[0], x4[1], x4[2], x4[3]);
                                    all = ds41::quad_value(bits, i & 3, ds41::quad_step(bits));
                                }
                                const float want = way.parts == 1 ? x[size_t(i)] + all : (x[size_t(i)] + v0) + v1;
                                if (std::memcmp(&want, &got[size_t(i)], 4))
                                    throw std::runtime_error(std::string(way.name) + ", T=" + std::to_string(T) + ", card " + std::to_string(k) + ": row " + std::to_string(i / N) + ", column " + std::to_string(i % N) + " is " + std::to_string(got[size_t(i)]) + ", not " + std::to_string(want));
                            }
                            rows += T;
                        }
                        if (rep >= 4) sum += most, worst = std::max(worst, most);
                    }
                    std::printf(" %7.1f (%5.0f)", sum / REPS, worst);
                    band[at++] = double(writers.ns.load()) / 1000 / (REPS + 4) / (NODES * (N / BAND));
                }
                std::printf("   a band's stores %.2f %.2f %.2f %.2f us\n", band[0], band[1], band[2], band[3]);
                std::fflush(stdout);
            }
        }
    }
    std::printf("ds41_answer_test: PASS (%ld checks)\n", rows);
}
}  // namespace
int main(int argc, char** argv) {
    try {
        run(argc > 1 && !std::strcmp(argv[1], "busy"));
        return 0;
    } catch (const std::exception& e) {
        std::printf("ds41_answer_test: FAILED: %s\n", e.what());
        return 1;
    }
}
