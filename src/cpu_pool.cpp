// cpu_pool.hpp: the CPU expert pool, its calibration and the mailbox service
#include "cpu_pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <iterator>
#include <limits>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <locale>
#include <new>
#include <sstream>
#include <stdexcept>

#include "cpu_mx_ref.hpp"
#include "env.hpp"

#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
#error "src/cpu_pool.cpp needs -mavx2 -mfma -mf16c (the pool's kernels are Broadwell's AVX2 tier)"
#endif

namespace fnx::cpu {

namespace {

const float* e8tab() {
    static const std::array<float, 256> t = [] {
        std::array<float, 256> a{};
        for (int e = 0; e < 256; ++e) a[(size_t) e] = ref::e8_half((uint8_t) e);
        return a;
    }();
    return t.data();
}

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the kernels' rounding, and the reference's: to nearest, denormals kept (no flush to zero)
void fp_default() { _mm_setcsr(0x1f80); }

// a wait on another thread's job: pause, and yield now and then, so a box with fewer CPUs than threads (a CI runner,
// a test's 18 threads) still lets the job it waits for run
void spin_until(const std::atomic<int>& a, int n) {
    for (unsigned spin = 1; a.load(std::memory_order_acquire) < n; ++spin) {
        _mm_pause();
        if ((spin & 4095u) == 0) std::this_thread::yield();
    }
}

}  // namespace

#include "cpu_mx.inc"

namespace {

template <bool Packed>
void rows8_n(int nt, const uint8_t* w, size_t rb, int kb, const mx::Rows& x, int t0, float* const* y, int pf, const float* e8, const uint8_t* next) {
    switch (nt) {
        case 1: mx::rows8<1, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 2: mx::rows8<2, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 3: mx::rows8<3, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 4: mx::rows8<4, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 5: mx::rows8<5, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 6: mx::rows8<6, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        case 7: mx::rows8<7, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
        default: mx::rows8<8, Packed>(w, rb, kb, x, t0, y, pf, e8, next); break;
    }
}
template <bool Packed>
void band8_n(int nt, const uint8_t* w0, size_t bs, int nb, int ng, const mx::Rows& x, int t0, float* const* out, int pf, const float* e8) {
    switch (nt) {
        case 1: mx::band8<1, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 2: mx::band8<2, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 3: mx::band8<3, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 4: mx::band8<4, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 5: mx::band8<5, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 6: mx::band8<6, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        case 7: mx::band8<7, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
        default: mx::band8<8, Packed>(w0, bs, nb, ng, x, t0, out, pf, e8); break;
    }
}

}  // namespace

// ---------------------------------------------------------------- the pool
struct CpuPool::Part {
    int node = -1, b0 = 0, nbp = 0, ffp = 0;
    int nthreads = 0;             // its threads (part 0: its workers and run()'s caller)
    std::vector<int> cpus;        // its workers' CPUs, in order
    std::vector<std::thread> th;
    alignas(64) std::atomic<uint64_t> ticket{0};   // generation << 32 | the next job
    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<int> done{0};          // jobs done
    alignas(64) std::atomic<int> prep{0};          // the counters reset and the window rows prepared
    alignas(64) std::atomic<int> njobs{0};   // (read by a worker that may wake late for an older batch)
    alignas(64) std::atomic<uint32_t> warm_gen{0};
    alignas(64) std::atomic<uint64_t> warm_ticket{0};   // guess << 32 | its next chunk
    std::atomic<int> sleeping{0};
    std::mutex mu;
    std::condition_variable cv;
    // scratch on the part's node
    NodeMem mem;
    float* px_d = nullptr;    // [max_batches * MB_ROWS][kb]: the window rows' block scales
    int32_t* px_c = nullptr;  // [max_batches * MB_ROWS][kb]: -12 x their block sums
    float* hf = nullptr;      // [max_rows][ffp]: h, f32
    int8_t* hq = nullptr;     // [max_rows][ffp]: h, int8
    float* hd = nullptr;      // [max_rows][nbp]
    int32_t* hc = nullptr;    // [max_rows][nbp]
    float* y = nullptr;       // [max_rows][n_out]: each entry row's down partial
    std::atomic<int>* gu_done = nullptr;       // [max_ent]: an entry's gate / up jobs done
    std::atomic<int>* band_cnt = nullptr;      // [n_out / 8]: a band's down jobs done
    std::atomic<uint8_t>* blk_cnt = nullptr;   // [max_ent][nbp]: an FF block's gate / up jobs done (gu_split > 1)
    ~Part() { node_free(mem); }   // (a later part's allocation failing in the constructor; node_free runs once)
};

// A run's batches as one: its window rows in the batches' order, an entry a distinct expert.
struct CpuPool::Plan {
    const Batch* b = nullptr;
    int nb = 0;
    int T = 0, ne = 0, split = 1, dn_rows = 64, nbands = 0;
    bool sum = false;    // one of the batches wants it
    uint32_t run = 0;    // the runs with a sum are counted, for joined_
    int jobs[MB_MAX_PARTS] = {}, gu_e[MB_MAX_PARTS] = {};   // a part's jobs; its gate / up jobs an entry
    // [entry]: its expert, arena slot and rows, and its first row slot (slots numbered by ascending expert id)
    std::vector<int> id, slot, n, slot0;
    std::vector<int> lpt;      // the run order: entries, most rows first, ties by expert id
    std::vector<int> order;    // (PoolOpts::mix: lpt before the few-row entries are put between the others)
    std::vector<int> canon;    // entries by ascending expert id
    std::vector<int> row;      // [row slot]: its window row
    std::vector<float> w;      // and routing weight
    std::vector<int> of;       // [window row]: its batch
    std::vector<int> rl_at;    // [window row], and one past the last: where its part of the next two begins
    std::vector<int> rl_s;     // its entries' row slots, by ascending expert id
    std::vector<float> rl_w;   // and weights
    std::vector<int> entry;    // [nexp]: an expert's entry in this run, where seen says so
    std::vector<uint32_t> mark, seen;   // [nexp]: the stamp of the batch, and of the run, an expert was last in
    uint32_t stamp = 0;
    // window row t of the run, in its batch
    int t0(int r) const { return r - of[(size_t) r] * MB_ROWS; }
};

PoolOpts PoolOpts::from_env() {
    // (4294967296 is no 0: what an int cannot hold is refused here, the rest by the constructor)
    const auto whole = [](const char* name, int def) {
        const long long v = env_int(name, def);
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) throw std::runtime_error("CpuPool: " + std::string(name) + " " + std::to_string(v));
        return (int) v;
    };
    PoolOpts o;
    o.threads = whole("FNX_CPU_POOL_THREADS", o.threads);
    o.spare = whole("FNX_CPU_POOL_SPARE", o.spare);
    o.spin_us = whole("FNX_CPU_POOL_SPIN_US", o.spin_us);
    o.gu_split = whole("FNX_CPU_POOL_GU_SPLIT", o.gu_split);
    o.dn_rows = whole("FNX_CPU_POOL_DN_ROWS", o.dn_rows);
    o.pf = whole("FNX_CPU_POOL_PF", o.pf);
    o.mix = whole("FNX_CPU_POOL_MIX", o.mix);
    return o;
}

CpuPool::CpuPool(const NumaArena& a, const PoolOpts& o) : a_(a), o_(o), plan_(std::make_unique<Plan>()) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c"))
        throw std::runtime_error("CpuPool: this CPU lacks AVX2, FMA or F16C (the pool's kernels are Broadwell's AVX2 tier)");
    const ExpertShape& s = a.shape();
    const int P = a.parts();
    std::string bad;
    auto no = [&](const std::string& m) { bad += (bad.empty() ? "" : "; ") + m; };
    if (o.threads < 0 || o.threads > 256) no("threads " + std::to_string(o.threads));
    if (!o.cpus.empty() && (int) o.cpus.size() != P) no(std::to_string(o.cpus.size()) + " CPU lists for " + std::to_string(P) + " parts");
    if (o.spare < 0) no("spare " + std::to_string(o.spare));
    if (o.spin_us < 0) no("spin_us " + std::to_string(o.spin_us));
    if (o.gu_split != 0 && o.gu_split != 1 && o.gu_split != 2 && o.gu_split != 4) no("gu_split " + std::to_string(o.gu_split) + " (1, 2 or 4)");
    if (o.dn_rows < 0 || o.dn_rows % 8) no("dn_rows " + std::to_string(o.dn_rows) + " (a multiple of 8)");
    if (o.pf < 0 || o.pf > 16384) no("pf " + std::to_string(o.pf));   // (past a pass's 21 KB only the next one's start is known)
    if (o.mix < 0 || o.mix > 8) no("mix " + std::to_string(o.mix));
    if (o.max_rows < 1 || o.max_rows > 64 * MB_ROWS * 16) no("max_rows " + std::to_string(o.max_rows));
    if (o.max_ent < 1 || o.max_ent > 4096) no("max_ent " + std::to_string(o.max_ent));
    if (o.max_batches < 1 || o.max_batches > 256) no("max_batches " + std::to_string(o.max_batches));
    if (!bad.empty()) throw std::runtime_error("CpuPool: " + bad);

    const Topology topo = topology();
    std::vector<int> allowed;
    for (const auto& cs : topo.cores)
        for (const Core& c : cs) allowed.insert(allowed.end(), c.cpus.begin(), c.cpus.end());
    for (int p = 0; p < P; ++p) {
        auto pt = std::make_unique<Part>();
        pt->node = a.node(p);
        pt->b0 = a.b0(p);
        pt->nbp = a.nbp(p);
        pt->ffp = pt->nbp * 32;
        std::vector<int> list;
        int cores = 0;
        if (!o.cpus.empty()) {
            list = o.cpus[(size_t) p];
            cores = (int) list.size();
        } else {
            // parts on one node share its cores: contiguous runs, the first parts one more
            const std::vector<Core>& cs = topo.node_cores(pt->node);
            int k = 0, idx = 0;
            for (int q = 0; q < P; ++q)
                if (a.node(q) == pt->node) (q < p ? idx : k) += 1;
            k += idx;
            const auto [c0, c1] = part_cores((int) cs.size(), k, idx, o.spare);
            cores = c1 - c0;
            for (size_t lv = 0; lv < 8; ++lv)   // the cores' first CPUs, then their SMT siblings
                for (int c = c0; c < c1; ++c)
                    if (lv < cs[(size_t) c].cpus.size()) list.push_back(cs[(size_t) c].cpus[lv]);
        }
        for (int c : list)
            if (std::find(allowed.begin(), allowed.end(), c) == allowed.end())
                throw std::runtime_error("CpuPool: part " + std::to_string(p) + ": CPU " + std::to_string(c) + " is not one this process may run on");
        if (!o.cpus.empty()) {   // the caller's CPUs: one off the part's node runs its workers across QPI from the part's memory
            std::vector<int> on;
            if (topo.has_node(pt->node))
                for (const Core& c : topo.node_cores(pt->node)) on.insert(on.end(), c.cpus.begin(), c.cpus.end());
            std::string off;
            for (int c : list)
                if (std::find(on.begin(), on.end(), c) == on.end()) off += " " + std::to_string(c);
            if (!off.empty())
                std::fprintf(stderr, "CpuPool: part %d (node %d): CPU(s)%s are not the node's: those workers read the part's memory across QPI\n", p,
                             pt->node, off.c_str());
        }
        list.erase(std::remove(list.begin(), list.end(), o.caller_cpu), list.end());
        pt->nthreads = o.threads > 0 ? o.threads : std::max(1, cores);
        const int nw = pt->nthreads - (p == 0 ? 1 : 0);
        if (nw > 0 && list.empty()) throw std::runtime_error("CpuPool: part " + std::to_string(p) + " has no CPU for its workers");
        for (int i = 0; i < nw; ++i) pt->cpus.push_back(list[(size_t) i % list.size()]);
        // the scratch, on the part's node
        const size_t kb = (size_t) s.kb(), R = (size_t) o.max_rows, E = (size_t) o.max_ent, nb = (size_t) pt->nbp;
        auto al = [](size_t n) { return (n + 63) / 64 * 64; };
        const size_t sz_px = al((size_t) o.max_batches * MB_ROWS * kb * 4), sz_hf = al(R * pt->ffp * 4), sz_hq = al(R * pt->ffp), sz_hd = al(R * nb * 4),
                     sz_y = al(R * (size_t) s.n_out * 4), sz_gu = al(E * sizeof(std::atomic<int>)),
                     sz_bc = al((size_t) s.n_out / 8 * sizeof(std::atomic<int>)), sz_bk = al(E * nb);
        pt->mem = node_alloc(2 * sz_px + sz_hf + sz_hq + 2 * sz_hd + sz_y + sz_gu + sz_bc + sz_bk, pt->node);
        char* m = (char*) pt->mem.p;
        pt->px_d = (float*) m, m += sz_px;
        pt->px_c = (int32_t*) m, m += sz_px;
        pt->hf = (float*) m, m += sz_hf;
        pt->hq = (int8_t*) m, m += sz_hq;
        pt->hd = (float*) m, m += sz_hd;
        pt->hc = (int32_t*) m, m += sz_hd;
        pt->y = (float*) m, m += sz_y;
        pt->gu_done = (std::atomic<int>*) m, m += sz_gu;
        pt->band_cnt = (std::atomic<int>*) m, m += sz_bc;
        pt->blk_cnt = (std::atomic<uint8_t>*) m;
        for (size_t i = 0; i < E; ++i) new (&pt->gu_done[i]) std::atomic<int>(0);
        for (size_t i = 0; i < (size_t) s.n_out / 8; ++i) new (&pt->band_cnt[i]) std::atomic<int>(0);
        for (size_t i = 0; i < E * nb; ++i) new (&pt->blk_cnt[i]) std::atomic<uint8_t>(0);
        part_.push_back(std::move(pt));
    }
    joined_ = std::vector<Joined>((size_t) s.n_out / 8);
    // where each part's arena pages are, once: a part read across QPI loses about half its bandwidth, and nothing else
    // would show it (mbind refused, a first touch that could not pin, memory the node could not give)
    for (int p = 0; p < P; ++p) {
        if (a.part_bytes(p) == 0) continue;
        const Placement pm = a.placement(p, 4096);
        if (!pm.checked)
            std::fprintf(stderr, "CpuPool: part %d (node %d): placement incomplete, %zu local, %zu elsewhere, "
                                 "%zu absent, %zu unknown (%s: %s)\n", p, a.node(p), pm.on_node, pm.elsewhere,
                         pm.absent, pm.unknown, pm.method.c_str(), pm.detail.c_str());
        else if (!pm.ok())
            std::fprintf(stderr, "CpuPool: part %d (node %d): %zu of %zu sampled arena pages on its node, %zu elsewhere, %zu not faulted in (%s: %s)\n", p,
                         a.node(p), pm.on_node, pm.pages, pm.elsewhere, pm.absent, pm.method.c_str(), pm.detail.c_str());
    }
    Plan& pl = *plan_;
    for (auto* v : {&pl.id, &pl.slot, &pl.n, &pl.slot0, &pl.lpt, &pl.order, &pl.canon}) v->resize((size_t) o.max_ent);
    pl.of.resize((size_t) o.max_batches * MB_ROWS);
    pl.rl_at.resize(pl.of.size() + 1);
    for (auto* v : {&pl.row, &pl.rl_s}) v->resize((size_t) o.max_rows);
    for (auto* v : {&pl.w, &pl.rl_w}) v->resize((size_t) o.max_rows);
    pl.entry.resize((size_t) s.nexp);
    pl.mark.assign((size_t) s.nexp, 0);
    pl.seen.assign((size_t) s.nexp, 0);
    try {
        for (int p = 0; p < P; ++p)
            for (int cpu : part_[(size_t) p]->cpus) part_[(size_t) p]->th.emplace_back([this, p, cpu] { worker(p, cpu); });
    } catch (...) {
        quit_.store(true);
        for (auto& pt : part_) {
            {
                std::lock_guard<std::mutex> lk(pt->mu);
            }
            pt->cv.notify_all();
            for (auto& t : pt->th) t.join();
        }
        for (auto& pt : part_) node_free(pt->mem);
        throw;
    }
}

CpuPool::~CpuPool() {
    quit_.store(true);
    for (auto& pt : part_) {
        {
            std::lock_guard<std::mutex> lk(pt->mu);
        }
        pt->cv.notify_all();
    }
    for (auto& pt : part_)
        for (auto& t : pt->th) t.join();
    for (auto& pt : part_) node_free(pt->mem);
}

int CpuPool::threads(int p) const { return part_[(size_t) p]->nthreads; }

bool CpuPool::claim_service() {
    bool free_ = false;
    return svc_claimed_.compare_exchange_strong(free_, true);   // false: another service owns this pool already
}

void CpuPool::release_service() { svc_claimed_.store(false); }

std::string CpuPool::describe() const {
    std::ostringstream os;
    for (int p = 0; p < parts(); ++p) {
        const Part& pt = *part_[(size_t) p];
        os << "part " << p << ": node " << pt.node << ", FF blocks [" << pt.b0 << ", " << pt.b0 + pt.nbp << "), " << pt.nthreads
           << " threads" << (p == 0 ? " (with run()'s caller)" : "") << ", workers on CPUs";
        for (int c : pt.cpus) os << " " << c;
        os << "\n";
    }
    return os.str();
}

void CpuPool::worker(int p, int cpu) {
    // (checked against the process's CPUs in the constructor; a refusal leaves the worker wherever the kernel runs it)
    if (!pin_self(cpu)) std::fprintf(stderr, "CpuPool: part %d: a worker could not pin itself to CPU %d\n", p, cpu);
    fp_default();
    Part& Q = *part_[(size_t) p];
    uint32_t seen = 0, guess = 0;
    for (;;) {
        uint32_t g = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (unsigned spin = 0;;) {
            g = Q.gen.load(std::memory_order_acquire);
            if (g != seen || quit_.load(std::memory_order_relaxed)) break;
            if (const uint32_t w = Q.warm_gen.load(std::memory_order_acquire); w != guess) {
                guess = w;
                warm_work(p, w, seen);
                continue;
            }
            _mm_pause();
            // the clock read every 256 spins only (a spin is a few ns; the clock costs more)
            if ((++spin & 255u) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(o_.spin_us)) {
                std::unique_lock<std::mutex> lk(Q.mu);
                Q.sleeping.fetch_add(1);
                Q.cv.wait(lk, [&] { return Q.gen.load() != seen || quit_.load(); });
                Q.sleeping.fetch_sub(1);
                t0 = std::chrono::steady_clock::now();
            }
        }
        if (quit_.load()) return;
        seen = g;
        work(p, g);
    }
}

void CpuPool::warm(int layer, const int* slots, int n) {
    if (layer < 0 || layer >= a_.layers()) return;
    if (++warm_gen_ == 0) warm_gen_ = 1;
    Warm& w = warm_[warm_gen_ % std::size(warm_)];
    w.gen.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    int k = 0;
    for (int i = 0; i < n && k < WARM_MAX; ++i)
        if (slots[i] >= 0 && slots[i] < a_.slots(layer)) w.slot[k++].store(slots[i], std::memory_order_relaxed);
    w.layer.store(layer, std::memory_order_relaxed);
    w.n.store(k, std::memory_order_relaxed);
    w.gen.store(warm_gen_, std::memory_order_release);
    for (auto& q : part_) {
        q->warm_ticket.store((uint64_t) warm_gen_ << 32, std::memory_order_release);
        q->warm_gen.store(warm_gen_, std::memory_order_release);
    }
}

void CpuPool::warm_work(int p, uint32_t guess, uint32_t seen) {
    Part& Q = *part_[(size_t) p];
    const Warm& w = warm_[guess % std::size(warm_)];
    if (guess == 0 || w.gen.load(std::memory_order_acquire) != guess) return;
    int slot[WARM_MAX];
    const int layer = w.layer.load(std::memory_order_relaxed), n = w.n.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) slot[i] = w.slot[i].load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (w.gen.load(std::memory_order_relaxed) != guess) return;   // rewritten meanwhile: what was read may be of two guesses
    // A unit in chunks of about 21 KB: 5 us of one thread's memory bandwidth, the longest a batch can wait for one.
    constexpr int CHUNKS = 4;
    const int first = a_.has(NumaArena::GATE) ? NumaArena::GATE : NumaArena::UP, mats = NumaArena::DOWN - first + 1, an_expert = mats * Q.nbp * CHUNKS;
    uint64_t bytes = 0;
    for (;;) {
        if (Q.gen.load(std::memory_order_acquire) != seen || Q.warm_gen.load(std::memory_order_relaxed) != guess || quit_.load(std::memory_order_relaxed)) break;
        uint64_t t = Q.warm_ticket.load(std::memory_order_acquire);
        const uint32_t i = (uint32_t) t;
        if ((uint32_t) (t >> 32) != guess || i >= (uint32_t) (n * an_expert)) break;
        if (!Q.warm_ticket.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
        const int j = (int) i % an_expert, unit = j / CHUNKS, m = first + unit / Q.nbp;
        const size_t all = a_.unit_bytes(m), size = (all / CHUNKS + 63) / 64 * 64, at = (size_t) (j % CHUNKS) * size;
        const uint8_t* a = a_.unit(p, layer, m, unit % Q.nbp, slot[i / an_expert]);
        __m256i x = _mm256_setzero_si256();   // loads, not prefetches: a full fill buffer drops those
        for (size_t o = at; o < std::min(all, at + size); o += 64) x = _mm256_xor_si256(x, _mm256_loadu_si256((const __m256i*) (a + o)));
        asm volatile("" : : "x"(x));
        bytes += std::min(all, at + size) - std::min(all, at);
    }
    if (bytes) warmed_.fetch_add(bytes, std::memory_order_relaxed);
}

// jobs of generation g, one ticket at a time: a worker that wakes late for an older batch fails its CAS and finds the
// generation changed, so it never takes a job of this one (Maya's ds4_pool.hpp design, MIT)
void CpuPool::work(int p, uint32_t g) {
    Part& Q = *part_[(size_t) p];
    const int n = Q.njobs.load(std::memory_order_acquire);
    int local = 0;
    for (;;) {
        uint64_t t = Q.ticket.load(std::memory_order_acquire);
        if ((uint32_t) (t >> 32) != g) break;
        const uint32_t i = (uint32_t) t;
        if (i >= (uint32_t) n) break;
        if (!Q.ticket.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
        job(p, (int) i);
        ++local;
    }
    if (local) Q.done.fetch_add(local, std::memory_order_release);
}

void CpuPool::run(const Batch* bs, int nb, uint32_t* masks, Last* dispatch) {
    // one run at a time: the pool holds one run's plan and counters (Maya #1421: two callers at once mixed their
    // batches). A second caller is a bug in the caller, so it throws rather than waits
    if (busy_.exchange(true, std::memory_order_acquire)) throw std::logic_error("CpuPool::run: called from two threads at once");
    struct Idle {
        std::atomic<bool>& f;
        ~Idle() { f.store(false, std::memory_order_release); }
    } idle{busy_};
    struct Spent {
        std::atomic<uint64_t>& ns;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Spent() { ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed); }
    } spent{busy_ns_};
    const ExpertShape& s = a_.shape();
    Plan& P = *plan_;
    auto bad = [](const std::string& m) { throw std::runtime_error("CpuPool::run: " + m); };
    if (nb < 1 || nb > o_.max_batches) bad(std::to_string(nb) + " batches (at most " + std::to_string(o_.max_batches) + ")");
    // the entries: the batches' distinct experts, in the order they come
    int rows = 0;
    P.ne = 0;
    if (P.stamp > UINT32_MAX - (uint32_t) nb - 1) {
        std::fill(P.mark.begin(), P.mark.end(), 0u);
        std::fill(P.seen.begin(), P.seen.end(), 0u);
        P.stamp = 0;
    }
    const uint32_t first = P.stamp + 1;
    for (int m = 0; m < nb; ++m) {
        const Batch& b = bs[m];
        masks[m] = 0;
        // (a window without entries may be of a layer with none in RAM)
        if (b.layer < 0 || b.layer >= a_.layers() || (b.nent && a_.slots(b.layer) == 0)) bad("layer " + std::to_string(b.layer) + " has no cold slots");
        if (b.layer != bs[0].layer || b.lim != bs[0].lim) bad("batches of two layers");
        if (b.nrows < 1 || b.nrows > MB_ROWS) bad(std::to_string(b.nrows) + " window rows");
        if (b.nent < 0 || b.nent > o_.max_ent) bad(std::to_string(b.nent) + " entries (at most " + std::to_string(o_.max_ent) + ")");
        if (b.nent == 0) continue;
        if (!b.xq || b.xq_row < (size_t) s.kb() * 36 || !b.ent || !b.slot) bad("no q8_1 rows, entries or slots");
        for (int p = 0; p < parts(); ++p)
            if (!b.out[p]) bad("no output rows for part " + std::to_string(p));
        if (b.out_stride < (size_t) s.n_out) bad("output stride " + std::to_string(b.out_stride));
        if (b.sum && parts() != 2) bad("a sum of " + std::to_string(parts()) + " parts");
        if (b.words && (!b.sum || b.words_stride < (size_t) s.n_out / 4)) bad("words of a sum, " + std::to_string(b.words_stride) + " a row");
        ++P.stamp;
        for (int i = 0; i < b.nent; ++i) {
            const MbEnt& e = b.ent[i];
            if (e.expert < 0 || e.expert >= s.nexp) bad("entry " + std::to_string(i) + ": expert " + std::to_string(e.expert));
            const size_t x = (size_t) e.expert;
            if (P.mark[x] == P.stamp) bad("expert " + std::to_string(e.expert) + " in two entries");
            P.mark[x] = P.stamp;
            if (e.n < 1 || e.n > MB_ENT_ROWS) bad("entry " + std::to_string(i) + ": " + std::to_string(e.n) + " rows");
            uint32_t seen = 0;
            for (int k = 0; k < e.n; ++k) {
                if (e.row[k] >= b.nrows || (seen >> e.row[k] & 1)) bad("entry " + std::to_string(i) + ": row " + std::to_string(e.row[k]));
                seen |= 1u << e.row[k];
            }
            masks[m] |= seen;
            if (b.slot[i] < 0 || b.slot[i] >= a_.slots(b.layer)) bad("entry " + std::to_string(i) + ": slot " + std::to_string(b.slot[i]));
            if (P.seen[x] != first) {
                if (P.ne == o_.max_ent) bad("more than " + std::to_string(o_.max_ent) + " experts");
                P.seen[x] = first;
                P.entry[x] = P.ne;
                P.id[(size_t) P.ne] = e.expert, P.slot[(size_t) P.ne] = b.slot[i], P.n[(size_t) P.ne] = 0;
                ++P.ne;
            }
            const size_t at = (size_t) P.entry[x];
            if (P.slot[at] != b.slot[i]) bad("expert " + std::to_string(e.expert) + " in two slots");
            P.n[at] += e.n;
            rows += e.n;
        }
    }
    if (rows > o_.max_rows) bad(std::to_string(rows) + " entry rows (at most " + std::to_string(o_.max_rows) + ")");
    if (P.ne == 0) {
        if (dispatch) *dispatch = {};
        return;
    }

    // the plan: canonical order (by expert id) numbers the row slots and orders each row's sum; the run order puts the
    // entries with the most rows first
    P.b = bs;
    P.nb = nb;
    P.T = nb * MB_ROWS;
    if (nb == 1) P.T = bs[0].nrows;
    for (int r = 0; r < P.T; ++r) P.of[(size_t) r] = r / MB_ROWS;
    for (int i = 0; i < P.ne; ++i) P.canon[(size_t) i] = i;
    std::sort(P.canon.begin(), P.canon.begin() + P.ne, [&](int x, int y) { return P.id[(size_t) x] < P.id[(size_t) y]; });
    for (int i = 0, sl = 0; i < P.ne; ++i) {
        const size_t e = (size_t) P.canon[(size_t) i];
        P.slot0[e] = sl;
        sl += P.n[e];
    }
    std::copy(P.canon.begin(), P.canon.begin() + P.ne, P.lpt.begin());
    std::stable_sort(P.lpt.begin(), P.lpt.begin() + P.ne, [&](int x, int y) { return P.n[(size_t) x] > P.n[(size_t) y]; });
    if (o_.mix > 1 && P.ne > 2) {   // the most rows next to the fewest: 0, last, 1, last but one ...
        std::copy(P.lpt.begin(), P.lpt.begin() + P.ne, P.order.begin());
        for (int i = 0; i < P.ne; ++i) P.lpt[(size_t) i] = P.order[(size_t) (i % 2 ? P.ne - 1 - i / 2 : i / 2)];
    }
    // the rows: each entry's in the batches' order, then each window row's entries by ascending expert id
    std::fill(P.rl_at.begin(), P.rl_at.begin() + P.T + 1, 0);
    for (int i = 0; i < P.ne; ++i) P.n[(size_t) i] = 0;
    for (int m = 0; m < nb; ++m)
        for (int i = 0; i < bs[m].nent; ++i) {
            const MbEnt& en = bs[m].ent[i];
            const size_t e = (size_t) P.entry[(size_t) en.expert];
            for (int k = 0; k < en.n; ++k) {
                const int r = m * MB_ROWS + en.row[k];
                const size_t sl = (size_t) (P.slot0[e] + P.n[e]++);
                P.row[sl] = r, P.w[sl] = en.w[k];
                ++P.rl_at[(size_t) r + 1];
            }
        }
    for (int r = 0; r < P.T; ++r) P.rl_at[(size_t) r + 1] += P.rl_at[(size_t) r];
    for (int i = 0; i < P.ne; ++i) {   // (rl_at[r] moves along r's part as it fills, and ends where r + 1's begins)
        const size_t e = (size_t) P.canon[(size_t) i];
        for (int sl = P.slot0[e]; sl < P.slot0[e] + P.n[e]; ++sl) {
            const size_t at = (size_t) P.rl_at[(size_t) P.row[(size_t) sl]]++;
            P.rl_s[at] = sl, P.rl_w[at] = P.w[(size_t) sl];
        }
    }
    for (int r = P.T; r > 0; --r) P.rl_at[(size_t) r] = P.rl_at[(size_t) r - 1];
    P.rl_at[0] = 0;
    P.split = o_.gu_split ? o_.gu_split : P.ne <= 2 ? 2 : 1;
    P.dn_rows = o_.dn_rows ? o_.dn_rows : std::max(64, (s.n_out / 32 + 7) / 8 * 8);
    P.dn_rows = std::min(P.dn_rows, s.n_out);
    P.nbands = (s.n_out + P.dn_rows - 1) / P.dn_rows;
    for (int p = 0; p < parts(); ++p) {
        P.gu_e[p] = part_[(size_t) p]->nbp * P.split;
        P.jobs[p] = 1 + P.T + P.ne * P.gu_e[p] + P.ne * P.nbands;
    }

    P.sum = false;
    for (int m = 0; m < nb; ++m) P.sum |= bs[m].sum;
    if (P.sum && ++P.run == 0) P.run = 1;   // (0: never one)

    const double t0 = now_us();
    if (++gen_ == 0) gen_ = 1;
    const uint32_t g = gen_;
    for (int p = 0; p < parts(); ++p) {
        Part& Q = *part_[(size_t) p];
        // the ticket first, to this generation with no job left (Maya's ds4_pool.hpp start(), MIT): a worker that woke
        // late for the last batch (it read the old gen, then stalled) and reads the new job count below then finds a
        // ticket of another generation and takes nothing. Stored after the count, the old ticket (its last batch's
        // count) could pass the new count's bound, and that worker run a job of this plan under the old generation
        Q.ticket.store((uint64_t) g << 32 | 0x7fffffffu, std::memory_order_seq_cst);
        Q.done.store(0, std::memory_order_relaxed);
        Q.prep.store(0, std::memory_order_relaxed);
        Q.njobs.store(P.jobs[p], std::memory_order_release);   // (work() reads it with acquire: then the ticket above too)
        Q.ticket.store((uint64_t) g << 32, std::memory_order_release);
        Q.gen.store(g, std::memory_order_release);
    }
    // (the store above, then the sleepers' count: a worker going to sleep counts itself first, then rereads gen)
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int p = 0; p < parts(); ++p) {
        Part& Q = *part_[(size_t) p];
        if (Q.sleeping.load() > 0) {
            std::lock_guard<std::mutex> lk(Q.mu);
            Q.cv.notify_all();
        }
    }
    // the caller's jobs in the workers' rounding (to nearest, no flush to zero), whatever its own MXCSR, so the bits
    // never depend on which thread ran a job
    const unsigned csr = _mm_getcsr();
    fp_default();
    work(0, g);
    _mm_setcsr(csr);
    for (int p = 0; p < parts(); ++p) {
        Part& Q = *part_[(size_t) p];
        spin_until(Q.done, P.jobs[p]);
    }
    last_.jobs = 0;
    for (int p = 0; p < parts(); ++p) last_.jobs += P.jobs[p];
    last_.gu_split = P.split;
    last_.dn_rows = P.dn_rows;
    last_.experts = P.ne;
    last_.us = now_us() - t0;
    if (dispatch) *dispatch = last_;
    P.b = nullptr;
}

void CpuPool::job(int p, int j) {
    Part& Q = *part_[(size_t) p];
    const Plan& P = *plan_;
    if (j == 0) {   // the part's counters for this batch (every later job waits for prep, which counts this one)
        for (int e = 0; e < P.ne; ++e) Q.gu_done[e].store(0, std::memory_order_relaxed);
        for (int k = 0; k < P.nbands; ++k) Q.band_cnt[k].store(0, std::memory_order_relaxed);
        if (P.split > 1)
            for (int i = 0; i < P.ne * Q.nbp; ++i) Q.blk_cnt[i].store(0, std::memory_order_relaxed);
        Q.prep.fetch_add(1, std::memory_order_release);
        return;
    }
    if (j <= P.T) {
        job_prep(p, j - 1);
        Q.prep.fetch_add(1, std::memory_order_release);
        return;
    }
    spin_until(Q.prep, P.T + 1);
    j -= 1 + P.T;
    const int gu_all = P.ne * P.gu_e[p];
    // job j of `each` a run entry: o_.mix entries at a time take turns, job by job
    const auto place = [&](int j, int each) {
        const int m = std::max(1, o_.mix), from = j / (m * each) * m, k = std::min(m, P.ne - from), r = j - from * each;
        return std::pair<int, int>(from + r % k, r / k);
    };
    if (j < gu_all) {
        const auto [ei, r] = place(j, P.gu_e[p]);
        job_gu(p, ei, r / P.split, r % P.split);
        return;
    }
    j -= gu_all;
    const auto [ei, band] = place(j, P.nbands);
    // flow: this entry's gate / up jobs were claimed before any down job, so they are running or done
    spin_until(Q.gu_done[P.lpt[(size_t) ei]], P.gu_e[p]);
    job_dn(p, ei, band);
}

void CpuPool::job_prep(int p, int t) {
    Part& Q = *part_[(size_t) p];
    const Plan& P = *plan_;
    if (P.rl_at[(size_t) t] == P.rl_at[(size_t) t + 1]) return;   // a row with no cold expert, or past its batch's last
    const Batch& B = P.b[P.of[(size_t) t]];
    const int kb = a_.shape().kb();
    mx::prep_row((const uint8_t*) B.xq + (size_t) P.t0(t) * B.xq_row, kb, Q.px_d + (size_t) t * kb, Q.px_c + (size_t) t * kb);
}

void CpuPool::job_gu(int p, int ei, int b, int hh) {
    Part& Q = *part_[(size_t) p];
    const Plan& P = *plan_;
    const ExpertShape& s = a_.shape();
    const int e = P.lpt[(size_t) ei], layer = P.b[0].layer, all = P.n[(size_t) e];
    const int R = 32 / P.split, r0 = hh * R, kb = s.kb();
    const size_t rb = s.row_bytes_in();
    const float lim = P.b[0].lim;
    const float* e8 = e8tab();
    // MB_ENT_ROWS rows at a time: the block's weights stay in the core's L2 for the next ones
    for (int f = 0; f < all; f += MB_ENT_ROWS) {
        const int n = std::min(MB_ENT_ROWS, all - f), s0 = P.slot0[(size_t) e] + f;
        mx::Rows x;
        x.qs = 36;
        for (int i = 0; i < n; ++i) {
            const int row = P.row[(size_t) (s0 + i)];
            const Batch& B = P.b[P.of[(size_t) row]];
            x.q[i] = (const int8_t*) ((const uint8_t*) B.xq + (size_t) P.t0(row) * B.xq_row + 4);
            x.d[i] = Q.px_d + (size_t) row * kb;
            x.c[i] = Q.px_c + (size_t) row * kb;
        }
        alignas(32) float yv[2][MB_ENT_ROWS][32];   // [gate, up][entry row][the block's FF row]
        for (int mi = 0; mi < 2; ++mi) {
            const int m = mi == 0 ? NumaArena::GATE : NumaArena::UP;
            if (!a_.has(m)) continue;
            const uint8_t* w = a_.unit(p, layer, m, b, P.slot[(size_t) e]) + (size_t) r0 * rb;
            const uint8_t* then = mi == 0 ? a_.unit(p, layer, NumaArena::UP, b, P.slot[(size_t) e]) + (size_t) r0 * rb : nullptr;
            for (int g = 0; g < R / 8; ++g)
                for (int t0 = 0; t0 < n; t0 += 8) {
                    const int nt = std::min(8, n - t0);
                    float* yo[8];
                    for (int t = 0; t < nt; ++t) yo[t] = &yv[mi][t0 + t][r0 + g * 8];
                    const uint8_t* group = w + (size_t) g * 8 * rb;
                    const uint8_t* next = f ? nullptr : g + 1 < R / 8 ? group + 8 * rb : then;   // (f: a later pass over the block, from the L2)
                    if (a_.packed8()) rows8_n<true>(nt, group, rb, kb, x, t0, yo, f ? 0 : o_.pf, e8, next);
                    else rows8_n<false>(nt, group, rb, kb, x, t0, yo, o_.pf, e8, next);
                }
        }
        for (int i = 0; i < n; ++i) {
            float* h = Q.hf + (size_t) (s0 + i) * Q.ffp + (size_t) b * 32;
            for (int v = r0; v < r0 + R; v += 8) {
                const __m256 u = _mm256_load_ps(&yv[1][i][v]);
                const __m256 g = s.gated ? _mm256_load_ps(&yv[0][i][v]) : _mm256_setzero_ps();
                _mm256_storeu_ps(h + v, mx::act8(s.act, lim, g, u));
            }
        }
    }
    // the block's int8 h once its rows are all in (the last of its gu_split jobs)
    if (P.split == 1 || Q.blk_cnt[(size_t) e * Q.nbp + b].fetch_add(1, std::memory_order_acq_rel) == P.split - 1)
        for (int i = 0; i < all; ++i) {
            const size_t sl = (size_t) (P.slot0[(size_t) e] + i);
            mx::quant32(Q.hf + sl * Q.ffp + (size_t) b * 32, Q.hq + sl * Q.ffp + (size_t) b * 32, Q.hd + sl * Q.nbp + b, Q.hc + sl * Q.nbp + b);
        }
    Q.gu_done[e].fetch_add(1, std::memory_order_release);
}

// quad_word (ds41_quads.hpp) of eight values, two words. What does not fit a word (not finite, or 2^31 and more) leaves zeros: no word, and the card that reads it flags the window
static inline void quads8(__m256 x, uint64_t* to) {
    const __m256 size = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    __m256 most = _mm256_max_ps(size, _mm256_permute_ps(size, _MM_SHUFFLE(1, 0, 3, 2)));
    most = _mm256_max_ps(most, _mm256_permute_ps(most, _MM_SHUFFLE(2, 3, 0, 1)));   // of each half's four
    const __m256i e = _mm256_max_epi32(_mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(most), 23), _mm256_set1_epi32(126)), _mm256_set1_epi32(-32));
    const __m256 up = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(140), e), 23));
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(x, up));   // (to nearest, ties to even: fp_default)
    q = _mm256_and_si256(_mm256_max_epi32(_mm256_min_epi32(q, _mm256_set1_epi32(8191)), _mm256_set1_epi32(-8191)), _mm256_set1_epi32(0x3fff));
    q = _mm256_sllv_epi32(q, _mm256_setr_epi32(0, 14, 0, 14, 0, 14, 0, 14));
    q = _mm256_or_si256(q, _mm256_shuffle_epi32(q, _MM_SHUFFLE(2, 3, 0, 1)));   // both of a pair, in lanes 0 and 2 (and once more in 1 and 3)
    const __m256i p = _mm256_add_epi32(e, _mm256_set1_epi32(32)), top = _mm256_set1_epi32(int(1u << 31));
    const __m256i low = _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(7)), 28), high = _mm256_slli_epi32(_mm256_srli_epi32(p, 3), 28);
    q = _mm256_or_si256(_mm256_or_si256(q, top), _mm256_blend_epi32(low, high, 0xcc));
    const __m256i fits = _mm256_castps_si256(_mm256_cmp_ps(size, _mm256_set1_ps(2147483648.0f), _CMP_LT_OQ));   // (all four of a half, or none)
    const __m256i all = _mm256_and_si256(fits, _mm256_shuffle_epi32(fits, _MM_SHUFFLE(2, 3, 0, 1)));
    q = _mm256_and_si256(q, _mm256_and_si256(all, _mm256_shuffle_epi32(all, _MM_SHUFFLE(1, 0, 3, 2))));
    _mm_storeu_si128((__m128i*) to, _mm256_castsi256_si128(_mm256_permute4x64_epi64(_mm256_shuffle_epi32(q, _MM_SHUFFLE(3, 1, 2, 0)), _MM_SHUFFLE(3, 1, 2, 0))));
}

void CpuPool::job_dn(int p, int ei, int band) {
    Part& Q = *part_[(size_t) p];
    const Plan& P = *plan_;
    const ExpertShape& s = a_.shape();
    const int e = P.lpt[(size_t) ei], layer = P.b[0].layer, all = P.n[(size_t) e];
    const int n0 = band * P.dn_rows, nr = std::min(P.dn_rows, s.n_out - n0);
    const uint8_t* w0 = a_.unit(p, layer, NumaArena::DOWN, 0, P.slot[(size_t) e]) + (size_t) n0 * 17;
    const size_t bs = a_.block_stride(layer, NumaArena::DOWN);
    for (int f = 0; f < all; f += MB_ENT_ROWS) {
        const int n = std::min(MB_ENT_ROWS, all - f), s0 = P.slot0[(size_t) e] + f;
        mx::Rows h;
        h.qs = 32;
        float* yo[MB_ENT_ROWS];
        for (int i = 0; i < n; ++i) {
            const size_t sl = (size_t) (s0 + i);
            h.q[i] = Q.hq + sl * Q.ffp;
            h.d[i] = Q.hd + sl * Q.nbp;
            h.c[i] = Q.hc + sl * Q.nbp;
            yo[i] = Q.y + sl * s.n_out + n0;
        }
        for (int t0 = 0; t0 < n; t0 += 8) {
            const int nt = std::min(8, n - t0);
            if (a_.packed8()) band8_n<true>(nt, w0, bs, Q.nbp, nr / 8, h, t0, yo + t0, o_.pf, e8tab());
            else band8_n<false>(nt, w0, bs, Q.nbp, nr / 8, h, t0, yo + t0, o_.pf, e8tab());
        }
    }
    // the band's last job (of every entry): each window row's entries, weighted, by ascending expert id
    if (Q.band_cnt[band].fetch_add(1, std::memory_order_acq_rel) + 1 != P.ne) return;
    // Batch::sum: the part that comes second to a band has the other's there, and writes the two together. Both at once: each writes its own, and the later of them adds the two up. a + b is b + a, so the
    // bits are the same whoever it was
    const bool second = P.sum && joined_[(size_t) band].run.load(std::memory_order_acquire) == P.run;
    for (int t = 0; t < P.T; ++t) {
        const int at = P.rl_at[(size_t) t], cnt = P.rl_at[(size_t) t + 1] - at;
        if (!cnt) continue;
        const Batch& B = P.b[P.of[(size_t) t]];
        const size_t place = (size_t) P.t0(t) * B.out_stride + n0;
        const float* other = second && B.sum ? B.out[1 - p] + place : nullptr;
        float* out = B.out[other ? 0 : p] + place;
        const int* rs = &P.rl_s[(size_t) at];
        const float* rw = &P.rl_w[(size_t) at];
        for (int v = 0; v < nr; v += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < cnt; ++k)
                acc = _mm256_fmadd_ps(_mm256_set1_ps(rw[k]), _mm256_loadu_ps(Q.y + (size_t) rs[k] * s.n_out + n0 + v), acc);
            if (other) acc = _mm256_add_ps(acc, _mm256_loadu_ps(other + v));
            if (other && B.words) quads8(acc, B.words + (size_t) P.t0(t) * B.words_stride + (n0 + v) / 4);
            else _mm256_storeu_ps(out + v, acc);
        }
    }
    if (!P.sum || second || joined_[(size_t) band].run.exchange(P.run, std::memory_order_acq_rel) != P.run) return;
    for (int t = 0; t < P.T; ++t) {
        const Batch& B = P.b[P.of[(size_t) t]];
        if (!B.sum || P.rl_at[(size_t) t] == P.rl_at[(size_t) t + 1]) continue;
        float *to = B.out[0] + (size_t) P.t0(t) * B.out_stride + n0, *from = B.out[1] + (size_t) P.t0(t) * B.out_stride + n0;
        for (int v = 0; v < nr; v += 8) {
            const __m256 sum = _mm256_add_ps(_mm256_loadu_ps(to + v), _mm256_loadu_ps(from + v));
            if (B.words) quads8(sum, B.words + (size_t) P.t0(t) * B.words_stride + (n0 + v) / 4);
            else _mm256_storeu_ps(to + v, sum);
        }
    }
}

// ---------------------------------------------------------------- calibration
std::string Calib::report() const {
    std::ostringstream o;
    char buf[160];
    std::snprintf(buf, sizeof buf, "layer %d: call %.1f us, %.1f GB/s of weights (1 row)\n", layer, call_us, gbps);
    o << buf << "  an expert by its rows (us):";
    for (int r = 1; r <= MB_ENT_ROWS; ++r) {
        std::snprintf(buf, sizeof buf, " %d:%.1f", r, expert_us[r]);
        o << buf;
    }
    o << "\n  measured (rows x entries: us):";
    for (const auto& pt : points) {
        std::snprintf(buf, sizeof buf, " %dx%d:%.1f", pt.first.first, pt.first.second, pt.second);
        o << buf;
    }
    o << "\n";
    return o.str();
}

Calib calibrate(CpuPool& pool, int layer, float lim, const CalibOpts& o) {
    const NumaArena& A = pool.arena();
    const ExpertShape& s = A.shape();
    if (layer < 0 || layer >= A.layers()) throw std::runtime_error("calibrate: layer " + std::to_string(layer));
    if (o.rows.empty() || o.experts.empty() || o.reps < 1) throw std::runtime_error("calibrate: nothing to measure");
    const int emax = *std::max_element(o.experts.begin(), o.experts.end());
    for (int r : o.rows)
        if (r < 1 || r > MB_ENT_ROWS) throw std::runtime_error("calibrate: " + std::to_string(r) + " rows an entry");
    for (int e : o.experts)
        if (e < 1 || e > MB_ROWS * 16 || e > s.nexp) throw std::runtime_error("calibrate: " + std::to_string(e) + " entries a call");
    if (A.slots(layer) < emax)
        throw std::runtime_error("calibrate: layer " + std::to_string(layer) + " has " + std::to_string(A.slots(layer)) + " cold slots, " +
                                 std::to_string(emax) + " needed");
    // a fixed input: MB_ROWS q8_1 rows of a pseudo-random x
    const size_t qr = (size_t) s.kb() * 36;
    std::vector<uint8_t> xq(MB_ROWS * qr);
    std::vector<float> x((size_t) s.k_in);
    uint32_t st = 12345u;
    for (int t = 0; t < MB_ROWS; ++t) {
        for (float& v : x) {
            st = st * 1664525u + 1013904223u;
            v = ((float) (st >> 8) / 16777216.0f - 0.5f) * 2.0f;
        }
        ref::q81_row(x.data(), s.k_in, xq.data() + (size_t) t * qr);
    }
    const size_t ps = (size_t) s.n_out;
    std::vector<float> out((size_t) A.parts() * MB_ROWS * ps);
    std::vector<MbEnt> ent((size_t) emax);
    std::vector<int> slot((size_t) emax);
    size_t rot = 0;
    auto call = [&](int rows, int ne) {
        for (int i = 0; i < ne; ++i) {
            MbEnt& en = ent[(size_t) i];
            en.expert = i;
            en.n = rows;
            for (int k = 0; k < rows; ++k) {
                en.row[k] = (uint8_t) k;
                en.w[k] = 1.0f / (float) ne;
            }
            slot[(size_t) i] = (int) (rot++ % (size_t) A.slots(layer));   // fresh weights each call: from RAM, not the caches
        }
        Batch b;
        b.layer = layer;
        b.nrows = std::max(rows, 1);
        b.xq = xq.data();
        b.xq_row = qr;
        b.ent = ent.data();
        b.slot = slot.data();
        b.nent = ne;
        b.lim = lim;
        for (int p = 0; p < A.parts(); ++p) b.out[p] = out.data() + (size_t) p * MB_ROWS * ps;
        b.out_stride = ps;
        const double t0 = now_us();
        pool.run(b);
        return now_us() - t0;
    };
    for (const double t0 = now_us(); now_us() - t0 < o.warm_ms * 1000.0;) call(1, emax);
    Calib c;
    c.layer = layer;
    std::vector<int> rows = o.rows, exps = o.experts;
    std::sort(rows.begin(), rows.end());
    std::sort(exps.begin(), exps.end());
    exps.erase(std::unique(exps.begin(), exps.end()), exps.end());
    double slope[MB_ENT_ROWS + 1] = {}, icpt[MB_ENT_ROWS + 1] = {};
    bool have[MB_ENT_ROWS + 1] = {};
    double t_1_emax = 0;
    for (int r : rows) {
        std::vector<double> tx, ty;
        for (int ne : exps) {
            std::vector<double> t;
            for (int k = 0; k < o.reps; ++k) t.push_back(call(r, ne));
            std::sort(t.begin(), t.end());
            const double med = t[t.size() / 2];
            c.points.push_back({{r, ne}, med});
            tx.push_back(ne);
            ty.push_back(med);
            if (r == rows[0] && ne == exps.back()) t_1_emax = med;
        }
        // least squares t = a + b ne (one entry count: no intercept, b = t / ne)
        if (tx.size() == 1) {
            slope[r] = ty[0] / tx[0];
        } else {
            double mx_ = 0, my = 0;
            for (size_t i = 0; i < tx.size(); ++i) mx_ += tx[i], my += ty[i];
            mx_ /= (double) tx.size();
            my /= (double) tx.size();
            double sxy = 0, sxx = 0;
            for (size_t i = 0; i < tx.size(); ++i) sxy += (tx[i] - mx_) * (ty[i] - my), sxx += (tx[i] - mx_) * (tx[i] - mx_);
            slope[r] = sxy / sxx;
            icpt[r] = my - slope[r] * mx_;
            if (icpt[r] < 0) {   // a fixed cost below 0 is noise: the fit with a >= 0 is then the one through the origin
                double s0 = 0, q0 = 0;
                for (size_t i = 0; i < tx.size(); ++i) s0 += tx[i] * ty[i], q0 += tx[i] * tx[i];
                slope[r] = s0 / q0;
                icpt[r] = 0;
            }
        }
        have[r] = true;
    }
    c.call_us = icpt[rows[0]];
    // rows not measured: linear between the nearest measured, flat past the ends
    for (int r = 1; r <= MB_ENT_ROWS; ++r) {
        if (have[r]) {
            c.expert_us[r] = slope[r];
            continue;
        }
        int lo = r, hi = r;
        while (lo >= 1 && !have[lo]) --lo;
        while (hi <= MB_ENT_ROWS && !have[hi]) ++hi;
        if (lo < 1) c.expert_us[r] = slope[hi];
        else if (hi > MB_ENT_ROWS) c.expert_us[r] = slope[lo];
        else c.expert_us[r] = slope[lo] + (slope[hi] - slope[lo]) * (double) (r - lo) / (double) (hi - lo);
    }
    const double bytes = (double) ((s.gated ? 2 : 1) * (size_t) s.ff * s.row_bytes_in() + (size_t) s.n_out * s.row_bytes_ff());
    if (t_1_emax > 0) c.gbps = bytes * exps.back() / (t_1_emax * 1e-6) / 1e9;
    return c;
}

void CpuPool::near(std::vector<Near>& v) const {
    const Plan& P = *plan_;
    const auto add = [&](const auto& x, size_t most) { v.push_back({(const char*) x.data(), std::min(x.size(), most) * sizeof x[0]}); };
    v.push_back({(const char*) &P, sizeof P});
    for (const auto* x : {&P.id, &P.slot, &P.n, &P.slot0, &P.lpt, &P.order, &P.canon, &P.of, &P.rl_at}) add(*x, 48);   // by entry, or by window row
    add(P.row, 96), add(P.w, 96), add(P.rl_s, 96), add(P.rl_w, 96);                                                        // by pick
    add(P.entry, P.entry.size()), add(P.mark, P.mark.size()), add(P.seen, P.seen.size());                                  // by expert
}

// ---------------------------------------------------------------- the mailbox service
namespace {
constexpr int STOP_QUIET_US = 20000;   // stop()'s last sweeps end after this long with nothing found
}

MbService::MbService(CpuPool& pool, const std::vector<Box>& boxes, const SvcOpts& o) : pool_(pool), box_(boxes), o_(o) {
    const NumaArena& A = pool.arena();
    const ExpertShape& s = A.shape();
    if (box_.empty()) throw std::runtime_error("MbService: no mailbox");
    for (size_t i = 0; i < box_.size(); ++i) {
        const MbLayout& L = box_[i].layout;
        const std::string w = "MbService: mailbox " + std::to_string(i) + ": ";
        if (!box_[i].base || !L.ok()) throw std::runtime_error(w + "no memory or a layout it cannot hold");
        if (L.k_in != s.k_in || L.n_out != s.n_out) throw std::runtime_error(w + "widths unlike the arena's experts");
        if (L.parts != pool.parts()) throw std::runtime_error(w + std::to_string(L.parts) + " parts, the pool has " + std::to_string(pool.parts()));
        seen_.emplace_back((size_t) L.slots, 0u);
        for (int sl = 0; sl < L.slots; ++sl) seen_.back()[(size_t) sl] = __atomic_load_n(&L.req(box_[i].base, sl)->seq, __ATOMIC_ACQUIRE);
        ent_copy_.resize(std::max(ent_copy_.size(), (size_t) L.max_ent));
        q8_copy_.resize(std::max(q8_copy_.size(), (size_t) MB_ROWS * L.q8_row()));
    }
    // the per-request tables at their largest now: serve() allocates nothing
    slots_.resize(std::max<size_t>(1, ent_copy_.size()));
    seen_exp_.assign((size_t) s.nexp, 0);
    const auto add = [&](const void* p, size_t bytes) { near_.push_back({(const char*) p, bytes}); };
    pool.near(near_);
    add(slots_.data(), std::min<size_t>(slots_.size(), 64) * sizeof slots_[0]), add(seen_exp_.data(), seen_exp_.size()), add(ent_copy_.data(), std::min<size_t>(ent_copy_.size(), 24) * sizeof ent_copy_[0]);
    for (int l = 0; l < A.layers(); ++l) add(A.slots_at(l), (size_t) s.nexp * sizeof(int));
    add(q8_copy_.data(), std::min(q8_copy_.size(), (size_t) 12 * box_[0].layout.q8_row()));   // (a window's usual rows)
    near_i_ = near_.size();
    if (o_.words && pool.parts() == 2) for (int p = 0; p < 2; ++p) mid_[p] = node_alloc((size_t) MB_ROWS * (size_t) s.n_out * sizeof(float), A.node(p));
    if (o_.lim.size() != 1 && o_.lim.size() != (size_t) A.layers())
        throw std::runtime_error("MbService: the activation's clamp for one layer or every layer (" + std::to_string(o_.lim.size()) + " given)");
    if (o_.idle_us < 0 || o_.nap_us < 1) throw std::runtime_error("MbService: idle_us / nap_us");
    if (o_.trace_calls > SvcOpts::max_trace_calls) throw std::runtime_error("MbService: trace capacity exceeds limit");
    trace_.resize(o_.trace_calls);
    if (!pool_.claim_service())
        throw std::runtime_error("MbService: this pool already has a service: one thread polls every stage's box, so pass them all to one service");
    try {
        th_ = std::thread([this] { loop(); });
    } catch (...) {
        pool_.release_service();   // no thread running: the pool is free for a service that did start
        throw;
    }
}

MbService::~MbService() {
    stop();
    for (NodeMem& m : mid_) if (m.p) node_free(m);
    pool_.release_service();
}

void MbService::stop() {
    quit_.store(true);
    wake();
    if (th_.joinable()) th_.join();
}

void MbService::abort_pending(uint32_t err) {
    abort_err_.store(err);
    abort_req_.store(1, std::memory_order_release);
    wake();
}

void MbService::wake() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        woken_ = true;
    }
    cv_.notify_all();
}

void MbService::hold(bool on) { hold_.store(on); }

MbService::Stats MbService::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

MbService::TraceCursor MbService::trace_cursor_locked() const {
    const size_t capacity = trace_.size();
    return {st_, capacity, trace_end_ - std::min<uint64_t>(trace_end_, capacity), trace_end_};
}

MbService::TraceCursor MbService::trace_cursor() const {
    std::lock_guard<std::mutex> lk(mu_);
    return trace_cursor_locked();
}

MbService::Trace MbService::trace_since(uint64_t begin) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto cursor = trace_cursor_locked();
    const uint64_t first = std::max(begin, cursor.oldest);
    Trace result{cursor.stats, cursor.capacity, first, cursor.end, {}};
    if (first < cursor.end) {
        result.calls.reserve(cursor.end - first);
        for (uint64_t i = first; i < cursor.end; ++i) result.calls.push_back(trace_[i % cursor.capacity]);
    }
    return result;
}

std::string MbService::Trace::report(uint64_t epoch, uint64_t begin, const Stats& before) const {
    std::ostringstream o;
    o.exceptions(std::ios::badbit | std::ios::failbit);
    o.imbue(std::locale::classic());
    o << std::fixed << std::setprecision(3)
      << "ds41_cpu_pool_v1 epoch=" << epoch << " capacity=" << capacity
      << " begin=" << begin << " end=" << end << " retained=" << calls.size() << " omitted=" << first - begin
      << " answered=" << stats.requests - before.requests << " aborted=" << stats.aborted - before.aborted
      << " cold_entries=" << stats.entries - before.entries << " expert_rows=" << stats.rows - before.rows
      << " mailbox_us=" << stats.busy_us - before.busy_us << " queue_us=unavailable";
    for (size_t i = 0; i < calls.size(); ++i) {
        const Call& c = calls[i];
        o << "\nds41_cpu_pool_call_v1 index=" << first + i << " stage=" << c.box
          << " seq=" << c.seq << " slot=" << c.slot << " layer=" << c.layer << " width=" << c.width
          << " cold_entries=" << c.cold_entries << " expert_rows=" << c.expert_rows
          << " jobs=" << c.jobs << " dispatch_us=" << c.dispatch_us << " mailbox_us=" << c.mailbox_us;
    }
    return o.str();
}

void MbService::answer_abort(int bi, int s, uint32_t seq, uint32_t err) {
    const MbLayout& L = box_[(size_t) bi].layout;
    MbRespHead* a = L.resp(box_[(size_t) bi].base, s);
    a->rows = 0;
    a->err = err;
    a->parts = (uint32_t) pool_.parts();
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (!trace_.empty()) lk.lock();
    __atomic_store_n(&a->seq, seq ^ MB_ABORT, __ATOMIC_RELEASE);
    if (!lk.owns_lock()) lk.lock();
    ++st_.aborted;
}

int MbService::abort_all(uint32_t err) {
    int n = 0;
    for (size_t bi = 0; bi < box_.size(); ++bi) {
        const MbLayout& L = box_[bi].layout;
        for (int s = 0; s < L.slots; ++s) {
            const uint32_t seq = __atomic_load_n(&L.req(box_[bi].base, s)->seq, __ATOMIC_ACQUIRE);
            if (seq == seen_[bi][(size_t) s]) continue;
            seen_[bi][(size_t) s] = seq;
            answer_abort((int) bi, s, seq, err);
            ++n;
        }
    }
    return n;
}

bool MbService::serve(int bi, int s, uint32_t seq) {
    const double t0 = now_us();
    const MbLayout& L = box_[(size_t) bi].layout;
    void* base = box_[(size_t) bi].base;
    MbReqHead* r = L.req(base, s);
    const NumaArena& A = pool_.arena();
    const ExpertShape& sh = A.shape();
    auto refuse = [&](uint32_t err) {
        answer_abort(bi, s, seq, err);
        return false;
    };
    if (seq == 0 || seq >= MB_SEQ_END || L.slot_of(seq) != s) return refuse(MB_ERR_SEQ);
    // the request into the service's own memory before anything reads it (the head first, its counts bounding the rest),
    // then the slot's seq again: a card that gave up on this call may be writing the slot's next call, and after these
    // copies nothing reads the live slot (everything below checks and computes the copies); a slot republished by now
    // leaves a copy that may be torn, and its call is one its card no longer waits for
    MbReqHead h;
    std::memcpy(&h, r, sizeof h);
    const int layer = h.layer, nrows = h.nrows, nent = h.nent;
    if (layer >= A.layers() || A.slots(layer) == 0) return refuse(MB_ERR_LAYER);
    if (nrows < 1 || nrows > MB_ROWS) return refuse(MB_ERR_ROWS);
    if (nent > L.max_ent || nent > pool_.max_ent()) return refuse(MB_ERR_NENT);
    std::memcpy(ent_copy_.data(), L.ent(r), (size_t) nent * sizeof(MbEnt));
    std::memcpy(q8_copy_.data(), L.q8(r), (size_t) nrows * L.q8_row());
    std::atomic_thread_fence(std::memory_order_acquire);
    if (__atomic_load_n(&r->seq, __ATOMIC_RELAXED) != seq) return refuse(MB_ERR_STALE);
    const MbEnt* ent = ent_copy_.data();
    std::vector<uint8_t>& seen = seen_exp_;
    std::fill(seen.begin(), seen.end(), 0);
    int rows = 0;
    for (int i = 0; i < nent; ++i) {
        const MbEnt& e = ent[i];
        if (e.expert < 0 || e.expert >= sh.nexp || seen[(size_t) e.expert]) return refuse(MB_ERR_EXPERT);
        seen[(size_t) e.expert] = 1;
        if (e.n < 1 || e.n > MB_ENT_ROWS) return refuse(MB_ERR_ENTRY);
        uint32_t rs = 0;
        for (int k = 0; k < e.n; ++k) {
            if (e.row[k] >= nrows || (rs >> e.row[k] & 1)) return refuse(MB_ERR_ENTRY);
            rs |= 1u << e.row[k];
            if (!std::isfinite(e.w[k])) return refuse(MB_ERR_WEIGHT);
        }
        const int sl = A.slot_of(layer, e.expert);
        if (sl < 0) return refuse(MB_ERR_COLD);
        slots_[(size_t) i] = sl;
        rows += e.n;
    }
    if (rows > pool_.max_rows()) return refuse(MB_ERR_LIMIT);   // its own reason: the entry count itself was legal
    MbRespHead* a = L.resp(base, s);
    uint32_t mask = 0;
    const bool tracing = !trace_.empty();
    CpuPool::Last dispatch;
    if (nent > 0) {
        Batch b;
        b.layer = layer;
        b.nrows = nrows;
        b.xq = q8_copy_.data();
        b.xq_row = L.q8_row();
        b.ent = ent;
        b.slot = slots_.data();
        b.nent = nent;
        b.lim = o_.lim.size() == 1 ? o_.lim[0] : o_.lim[(size_t) layer];
        for (int p = 0; p < pool_.parts(); ++p) b.out[p] = L.part(a, p, 0);
        b.out_stride = L.part_row();
        b.sum = pool_.parts() == 2 && o_.sum && o_.sum->load(std::memory_order_relaxed);
        if (b.sum && o_.words && o_.words->load(std::memory_order_relaxed)) {
            b.words = (uint64_t*) b.out[0], b.words_stride = L.part_row() / 2, b.out_stride = (size_t) sh.n_out;
            for (int p = 0; p < 2; ++p) b.out[p] = (float*) mid_[p].p;
        }
        try {
            const auto turn = pool_.turn(true);
            // Stopped, or its card's window given up, while it waited for the pool: like a request that nobody has begun with.
            if (quit_.load(std::memory_order_acquire)) return refuse(MB_ERR_STOP);
            if (abort_req_.load(std::memory_order_acquire)) return refuse(abort_err_.load());
            mask = pool_.run(b, tracing ? &dispatch : nullptr);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "cpu pool: request %u (layer %d): %s\n", seq, layer, ex.what());
            return refuse(MB_ERR_POOL);
        }
    }
    a->rows = mask;
    a->err = MB_OK;
    a->parts = (uint32_t) pool_.parts();
    // With tracing, a reader that saw the answer must see its record in the next snapshot too.
    std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
    if (tracing) lk.lock();
    __atomic_store_n(&a->seq, seq, __ATOMIC_RELEASE);
    const double us = now_us() - t0;
    if (!tracing) lk.lock();
    ++st_.requests;
    st_.entries += (uint64_t) nent;
    st_.rows += (uint64_t) rows;
    st_.busy_us += us;
    st_.max_us = std::max(st_.max_us, us);
    if (tracing && nent > 0) {
        trace_[trace_end_ % trace_.size()] = {seq, bi, s, layer, nrows, nent, rows, dispatch.jobs, dispatch.us, us};
        ++trace_end_;
    }
    lk.unlock();
    // The card has its answer, and what goes wrong from here on is no reason to take it back: a callback that throws is not asked again.
    if (o_.after) try {
        o_.after(seq, layer, ent, nent);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "cpu pool: after request %u (layer %d): %s\n", seq, layer, ex.what());
        o_.after = nullptr;
    }
    return true;
}

// A run streams tens of megabytes of weights through the L3, and what leaves the L3 leaves the cores' own caches too. So the few KB that this thread needs for the next request were gone with every run, and
// a request began with a hundred trips to RAM, 10 us and more with the cards waiting. While there is nothing to do they are fetched again (to be written, most of them), a little between two looks at the
// mailboxes: right behind a run, and then every NEAR_US, a fraction of the time in which the weights read ahead go once through the L3
void MbService::keep_near() {
    constexpr int NEAR_US = 150, LINES = 64;
    if (near_i_ == near_.size()) {
        const auto now = std::chrono::steady_clock::now();
        if (now < near_next_) return;
        near_next_ = now + std::chrono::microseconds(NEAR_US), near_i_ = near_at_ = 0;
    }
    for (int n = LINES; n-- && near_i_ < near_.size();) {
        const Near& r = near_[near_i_];
        asm volatile("prefetchw %0" :: "m"(r.p[near_at_]));
        if ((near_at_ += 64) >= r.bytes) ++near_i_, near_at_ = 0;
    }
}
void MbService::loop() {
    if (o_.cpu >= 0 && !pin_self(o_.cpu)) std::fprintf(stderr, "cpu pool: the mailbox service could not pin itself to CPU %d\n", o_.cpu);
    fp_default();
    auto last = std::chrono::steady_clock::now();
    unsigned polls = 0;
    while (!quit_.load(std::memory_order_relaxed)) {
        if (abort_req_.exchange(0, std::memory_order_acq_rel)) abort_all(abort_err_.load());
        if (hold_.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            continue;
        }
        bool any = false;
        for (size_t bi = 0; bi < box_.size(); ++bi) {
            const MbLayout& L = box_[bi].layout;
            for (int s = 0; s < L.slots; ++s) {
                const uint32_t seq = __atomic_load_n(&L.req(box_[bi].base, s)->seq, __ATOMIC_ACQUIRE);
                if (seq == seen_[bi][(size_t) s]) continue;
                seen_[bi][(size_t) s] = seq;   // (before serving: a request is answered once)
                // serve() checks and allocates nothing that the constructor did not size, so this catches only what no
                // reason code was written for (a lock refusing, a bug). Answered with a reason rather than ending the
                // process, which is what an exception reaching the thread's top would do, and the thread keeps serving
                try {
                    serve((int) bi, s, seq);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "cpu pool: request %u (box %d slot %d): %s\n", seq, (int) bi, s, ex.what());
                    answer_abort((int) bi, s, seq, MB_ERR_POOL);
                }
                any = true;
            }
        }
        if (any) {
            last = std::chrono::steady_clock::now();
            polls = 0;
            near_i_ = near_.size(), near_next_ = last;
            continue;
        }
        if (o_.near && o_.near->load(std::memory_order_relaxed)) keep_near();
        if (o_.idle) try {
            o_.idle();
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "cpu pool: between requests: %s\n", ex.what());
            o_.idle = nullptr;
        }
        if ((++polls & 63u) == 0 && std::chrono::steady_clock::now() - last > std::chrono::microseconds(o_.idle_us)) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::microseconds(o_.nap_us),
                         [&] { return woken_ || quit_.load() || abort_req_.load() != 0 || hold_.load(); });
            if (woken_) last = std::chrono::steady_clock::now();
            woken_ = false;
        } else {
            _mm_pause();
        }
    }
    // the last sweeps, until STOP_QUIET_US pass with nothing found: a card answered aborted runs on to its window's
    // end and publishes its next block's call a fraction of a millisecond later, and that one is answered too, so the
    // window ends at once rather than waiting out its limit at every block
    auto quiet_from = std::chrono::steady_clock::now();
    for (;;) {
        if (abort_all(MB_ERR_STOP) > 0) quiet_from = std::chrono::steady_clock::now();
        else if (std::chrono::steady_clock::now() - quiet_from > std::chrono::microseconds(STOP_QUIET_US)) break;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

// ---------------------------------------------------------------- the kernels alone
namespace kern {
void packed_scales(const uint8_t* src, float* out) { _mm256_storeu_ps(out, mx::packed_scales(src)); }
void exp(const float* x, float* y, int n) {
    for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, mx::exp8(_mm256_loadu_ps(x + i)));
}
void quads(const float* x, uint64_t* words, int n) {
    for (int i = 0; i < n; i += 8) quads8(_mm256_loadu_ps(x + i), words + i / 4);
}
void act(Act a, float lim, const float* g, const float* u, float* h, int n) {
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(h + i, mx::act8(a, lim, g ? _mm256_loadu_ps(g + i) : _mm256_setzero_ps(), _mm256_loadu_ps(u + i)));
}
void quant32(const float* h, int8_t* q, float* d, int32_t* c) { mx::quant32(h, q, d, c); }
void prep_row(const uint8_t* q81, int kb, float* d, int32_t* c) { mx::prep_row(q81, kb, d, c); }
}  // namespace kern

}  // namespace fnx::cpu
