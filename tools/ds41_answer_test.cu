// How fast does the CPU pool's answer reach a stage's cards, and does it arrive whole? Without a model: threads on both sockets write their parts into a mailbox as the pool does (cpu_mailbox.hpp), the cards
// of one stage wait for the number and add the parts up, all at the same time. Every row is compared, bit for bit, with (x + part 0) + part 1.
//   ds41_answer_test [busy]     two or four visible cards of one socket, those behind one switch side by side; busy: ten more threads a node read the RAM all the time, as the pool does for the next request
// By turns: where the mailbox lies (the cards' own node or the other), how the writers store (through their caches, as the pool does, or streaming), and how the cards read:
//   today      tier::k_tier_wait_add's way: four blocks, uncached loads of 16 bytes, one part after the other
//   lines      plain loads behind the acquire of the number (whole lines), a few places' two parts on their way together, in so many blocks
//   halves     two cards behind one switch: each reads half of the columns and stores its sums on both (Astra's B6)
//   quarters   each reads a quarter and stores its sums on all four (O3 of the anatomy's second round)
#include "../src/cpu_mailbox.hpp"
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
constexpr int NODES = 2, SLOTS = 64, WRITERS = 6, REPS = 40, MOST_BLOCKS = 32;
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
template <bool LINES, int U>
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
            q[u][1] = load<LINES>(p + a.gap / 4);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = at + u * step;
            if (i >= all) break;
            const int t = i / nq, j = a.first / 4 + i - t * nq;
            if constexpr (U > 1) v[u].x += q[u][0].x, v[u].y += q[u][0].y, v[u].z += q[u][0].z, v[u].w += q[u][0].w;
            v[u].x += q[u][1].x, v[u].y += q[u][1].y, v[u].z += q[u][1].z, v[u].w += q[u][1].w;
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
struct Way { const char* name; int blocks, share; void (*launch)(const Read&, int, cudaStream_t); };   // share: cards that divide the columns among them
template <bool LINES, int U> void launch(const Read& r, int blocks, cudaStream_t st) { k_read<LINES, U><<<blocks, 256, 0, st>>>(r); }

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
    Pool pool;
    Load load(busy);
    if (busy) std::this_thread::sleep_for(std::chrono::seconds(2)), std::printf(" the RAM is read at %.0f GB/s meanwhile\n", load.gbs());
    const Way ways[] = {{"today", 4, 1, launch<false, 1>},       {"uncached, 16 blocks", 16, 1, launch<false, 1>}, {"lines, 4 blocks", 4, 1, launch<true, 1>},      {"lines, 4 blocks, 2 places", 4, 1, launch<true, 2>},
                        {"lines, 16 blocks", 16, 1, launch<true, 1>}, {"lines, 16 blocks, 2 places", 16, 1, launch<true, 2>}, {"halves, today's loads", 4, 2, launch<false, 1>}, {"halves, lines, 16 x 2", 16, 2, launch<true, 2>},
                        {"quarters, today's loads", 4, 4, launch<false, 1>}, {"quarters, lines, 16 x 2", 16, 4, launch<true, 2>}};
    unsigned seq = 0;
    long rows = 0;
    for (const int where : {home, 1 - home}) {
        Mailbox m(where);
        for (const bool stream : {false, true}) {
            std::printf(" the mailbox on %s node, the parts written %s: us from the number to the last column on the last card, at 1, 3, 6 and 10 rows\n", m.node == home ? "the cards'" : "the other", stream ? "with streaming stores" : "through the caches");
            for (const auto& way : ways) {
                if (way.share > n) continue;
                std::printf("  %-28s", way.name);
                for (const int T : {1, 3, 6, 10}) {
                    double sum = 0, worst = 0;
                    for (int rep = 0; rep < REPS + 4; ++rep) {
                        ++seq;
                        cpu::MbRespHead* a = m.L.resp(m.base, m.L.slot_of(seq));
                        pool.run([&](int p, int w) {
                            const int lo = N / 16 * w / WRITERS * 16, hi = N / 16 * (w + 1) / WRITERS * 16;
                            for (int t = 0; t < T; ++t) {
                                float* to = m.L.part(a, p, t);
                                for (int j = lo; j < hi; j += 4) {
                                    const __m128 v = _mm_setr_ps(value(p, t, j, rep), value(p, t, j + 1, rep), value(p, t, j + 2, rep), value(p, t, j + 3, rep));
                                    if (stream) _mm_stream_ps(to + j, v);
                                    else _mm_store_ps(to + j, v);
                                }
                            }
                            _mm_sfence();
                        });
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
                                const float want = (x[size_t(i)] + value(0, i / N, i % N, rep)) + value(1, i / N, i % N, rep);
                                if (std::memcmp(&want, &got[size_t(i)], 4))
                                    throw std::runtime_error(std::string(way.name) + ", T=" + std::to_string(T) + ", card " + std::to_string(k) + ": row " + std::to_string(i / N) + ", column " + std::to_string(i % N) + " is " + std::to_string(got[size_t(i)]) + ", not " + std::to_string(want));
                            }
                            rows += T;
                        }
                        if (rep >= 4) sum += most, worst = std::max(worst, most);
                    }
                    std::printf(" %7.1f (%5.0f)", sum / REPS, worst);
                }
                std::printf("\n");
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
