// The CPU expert pool: a window's cold experts computed where they sit in RAM (src/numa_arena.hpp), on one pool of
// workers a NUMA part, each part its FF blocks of every expert (gate / up, the activation, its down partial), so every
// expert reads every part's memory controller. A batch is one FFN call of a window: entries of one cold expert each
// with all the window rows that picked it (lanes and draft rows alike: up to 16), so each expert's weights are read
// once for every row, the sFNX engine's batched decode carried to the CPU. MbService serves a stage's mailbox
// (src/cpu_mailbox.hpp) with it.
//
// The jobs of a batch, a part, begun in this order, each done by one thread:
//   1. the window rows made ready (one job a row), plus the part's counters;
//   2. gate / up: an entry's FF block (or half / quarter of it, gu_split), both matrices, the activation, and the
//      block's int8 h once its rows are all done;
//   3. down: an entry's band of output rows over the part's blocks, once the entry's gate / up jobs are done (flow:
//      an entry's down starts while other entries' gate / up still run); the band's last job sums each window row's
//      entries, weighted, by ascending expert id, into the row's partial output.
// Entries go longest first (most rows; ties by expert id). Every output value is one job's sum in one fixed order,
// so a batch gives the same bits at any thread count and any entry order (src/cpu_mx_ref.hpp states them).
#pragma once

#include <algorithm>
#include <functional>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cpu_mailbox.hpp"
#include "numa_arena.hpp"

namespace fnx::cpu {

// one FFN call's cold experts
struct Batch {
    int layer = 0;
    int nrows = 0;                    // window rows, 1 .. MB_ROWS
    const void* xq = nullptr;         // their q8_1 rows of k_in (ggml block_q8_1: f16 d, f16 sum, 32 int8)
    size_t xq_row = 0;                // bytes from a row to the next (k_in / 32 * 36 when packed)
    const MbEnt* ent = nullptr;       // entries (distinct experts)
    const int* slot = nullptr;        // each entry's cold slot in the layer
    int nent = 0;
    float lim = 0;                    // the activation's clamp (ExpertShape::act)
    float* out[MB_MAX_PARTS] = {};    // part p's partial of window row t at out[p] + t * out_stride
    size_t out_stride = 0;            // floats
    uint64_t* words = nullptr;        // with sum: it goes here, four rounded values a word (ds41_quads.hpp), window row t at words + t * words_stride; out[0] and out[1] are both scratch then
    size_t words_stride = 0;
    bool sum = false;                 // of a pool of two parts: out[0] gets the two partials' sum, out[1] is scratch (each part by itself: whoever reads them adds them up)
};

struct PoolOpts {
    // threads a part (part 0's count includes the thread that calls run()); 0: one a physical core of the part's node
    int threads = 0;
    int spare = 0;   // of a part's cores so many, its last ones, are left to others with both their threads (cpus empty)
    // each part's CPUs, in pinning order (tests; WP6 to keep cores for other threads); empty: the node's cores, then
    // their SMT siblings when threads asks for more
    std::vector<std::vector<int>> cpus;
    int caller_cpu = -1;   // the CPU run()'s thread is pinned to (MbService's): no part-0 worker is put on that CPU
    int spin_us = 20000;   // an idle worker spins this long after its last job, then sleeps
    int gu_split = 0;      // gate / up jobs an FF block: 1, 2 or 4 (0: 2 when a batch has 2 entries or fewer, else 1)
    int dn_rows = 0;       // output rows a down job: a multiple of 8 (0: n_out over 32 jobs, at least 64)
    int pf = 512;          // software prefetch distance, bytes ahead in a weight stream (0: none)
    int mix = 0;           // so many entries take turns, job by job, the ones with the most rows beside the ones with the fewest: a core
                           // with many rows computes, one with few waits for RAM (0: one after another, the most rows first)
    int max_rows = MB_ROWS * 16;   // entry rows a run may hold (the sum of its entries' n)
    int max_ent = MB_ROWS * 16;    // entries a batch may hold, and distinct experts a run
    int max_batches = 1;           // batches a run may hold
    // FNX_CPU_POOL_THREADS, _SPARE, _SPIN_US, _GU_SPLIT, _DN_ROWS, _PF, _MIX over these defaults (env.hpp: a bad value throws)
    static PoolOpts from_env();
};

// Part idx of the k that share a node of nc cores: those from first to before second, contiguous runs, the first parts one more. The last `spare` of them are
// left to others, but one stays of a part that has any; a part that has none has none (the constructor says so).
inline std::pair<int, int> part_cores(int nc, int k, int idx, int spare) {
    const int from = idx * (nc / k) + std::min(idx, nc % k), to = (idx + 1) * (nc / k) + std::min(idx + 1, nc % k);
    return {from, std::max(std::min(from + 1, to), to - spare)};
}

struct Near { const char* p = nullptr; size_t bytes = 0; };   // memory that a request needs before the pool's threads have anything to do
class CpuPool {
public:
    struct Last {
        int jobs = 0, gu_split = 0, dn_rows = 0, experts = 0;   // experts: distinct ones
        double us = 0;
    };
    CpuPool(const NumaArena& a, const PoolOpts& o = {});
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    // computes the batch (the calling thread works in part 0; one batch at a time) and returns the mask of window
    // rows written. Throws on a malformed batch (the mailbox service checks requests before they get here), and
    // std::logic_error when another thread is in run() already
    // When requested, copy the dispatch counters before giving up ownership of the plan.
    uint32_t run(const Batch& b, Last* dispatch = nullptr) {
        uint32_t mask = 0;
        run(&b, 1, &mask, dispatch);
        return mask;
    }
    // Several windows' batches of one layer as one: an expert's weights are read once for all their rows that picked it. Each
    // batch's outputs and mask have the bits run() alone would give it.
    void run(const Batch* b, int n, uint32_t* masks, Last* dispatch = nullptr);
    // Where more than the mailbox service computes on the pool, whoever is about to run() holds this. first: the service's, whose
    // request a window's cards wait for: it goes before anybody who asks without (a mutex alone lets the last holder back in).
    std::unique_lock<std::mutex> turn(bool first = false) {
        if (first) {
            waiting_.fetch_add(1);
            std::unique_lock<std::mutex> l(turn_);
            waiting_.fetch_sub(1);
            return l;
        }
        for (;;) {
            std::unique_lock<std::mutex> l(turn_);
            if (!waiting_.load()) return l;
            l.unlock();
            std::this_thread::yield();
        }
    }
    int waiting() const { return waiting_.load(); }   // tests: how many ask for a turn that goes first and have none yet
    // A guess at a coming batch: its experts' weights into each part's L3 while the pool has nothing to compute. Returns at
    // once. Workers waiting for a batch read the weights a few microseconds' worth at a time, the first expert first, and
    // drop what is left when a batch or another guess comes; one that has gone to sleep (spin_us) is not woken for it. It
    // only reads the arena, so no result depends on it. From run()'s thread; slots the layer does not have, and any past
    // WARM_MAX, are left out.
    static constexpr int WARM_MAX = 8;
    void warm(int layer, const int* slots, int n);
    uint64_t warmed() const { return warmed_.load(std::memory_order_relaxed); }   // bytes read so
    void near(std::vector<Near>& v) const;   // adds what run() reads and writes of its own for a window's few rows and experts
    const NumaArena& arena() const { return a_; }
    int parts() const { return (int) part_.size(); }
    int max_rows() const { return o_.max_rows; }
    int max_ent() const { return o_.max_ent; }
    int max_batches() const { return o_.max_batches; }
    double busy_ms() const { return double(busy_ns_.load(std::memory_order_relaxed)) / 1e6; }   // spent in runs since it was made
    int threads(int p) const;
    // one mailbox service a pool (MbService's thread is run()'s only caller by design): claimed when a service starts and
    // given back when it dies. A second service over one pool would only find run() busy and answer MB_ERR_POOL at
    // random, so the pool refuses it here, where the fault shows as one message instead of sporadic refusals.
    bool claim_service();
    void release_service();
    std::string describe() const;   // each part's node and pinned CPUs
    // the last batch: jobs and the microseconds from run()'s start to the last part done
    Last last() const { return last_; }

private:
    struct Part;
    struct Plan;
    struct Dispatch;
    const NumaArena& a_;
    PoolOpts o_;
    std::vector<std::unique_ptr<Part>> part_;
    std::unique_ptr<Plan> plan_;
    std::unique_ptr<Dispatch> dispatch_;
    Last last_;
    std::atomic<bool> busy_{false};   // run() in progress
    std::mutex turn_;
    std::atomic<int> waiting_{0};     // of those who go first
    std::atomic<uint64_t> busy_ns_{0};
    std::atomic<bool> svc_claimed_{false};   // an MbService owns this pool
    struct alignas(64) Joined { std::atomic<uint32_t> run{0}; };   // (a line each: both nodes' cores write them)
    std::vector<Joined> joined_;   // [n_out / 8] Batch::sum: the last run in which a part was through with this band before the other
    std::atomic<uint64_t> warmed_{0};
    void start_workers();
    void stop_workers() noexcept;
    void run_jobs(const int* jobs);
    void job(int p, int j);
    void job_prep(int p, int t);
    void job_gu(int p, int ei, int b, int hh);
    void job_dn(int p, int ei, int band);
};

// ---------------------------------------------------------------- calibration (WP6's placement: CPU against PCIe)
struct CalibOpts {
    std::vector<int> rows = {1, 2, 4, 8, 16};   // rows an entry
    std::vector<int> experts = {1, 2, 4, 8};    // entries a call (each a distinct cold slot, rotating through the layer's)
    int reps = 9;                               // calls a point (its median kept)
    double warm_ms = 50;                        // the same work first, so the cores' clocks have ramped up
};
struct Calib {
    int layer = -1;
    double call_us = 0;            // a call's fixed cost: the intercept of time against entries at the fewest rows (>= 0)
    double expert_us[MB_ENT_ROWS + 1] = {};   // an expert's cost by its rows (1 .. 16; rows not measured interpolated)
    double gbps = 0;               // weight bytes a second at 1 row, the most entries measured
    // the medians measured: (rows, entries, microseconds)
    std::vector<std::pair<std::pair<int, int>, double>> points;
    std::string report() const;
};
// times calls on layer `layer`'s cold slots (filled: the weights are read, not checked); needs slots for the largest
// entry count, and several times that for the weights to come from RAM rather than the caches
Calib calibrate(CpuPool& pool, int layer, float lim, const CalibOpts& o = {});

// ---------------------------------------------------------------- the mailbox service
struct SvcOpts {
    int cpu = -1;            // the service thread's CPU (pass the pool's caller_cpu)
    int idle_us = 200000;    // after this long without a request the thread naps between polls
    int nap_us = 50;         // ... this long, until a request or wake()
    std::vector<float> lim;  // the activation's clamp by layer (one value: every layer)
    static constexpr size_t max_trace_calls = 4096;
    size_t trace_calls = 0;  // keep this many recent successful dispatches; zero disables the trace
    const std::atomic<bool>* near = nullptr;  // keep the service's own memory in the caches while it waits (MbService::keep_near) while it says so. Null: never
    const std::atomic<bool>* words = nullptr; // with sum: that part as rounded words (Batch::words)
    const std::atomic<bool>* sum = nullptr;   // answers in one part (Batch::sum) while it says so; the readers have to know. Null: never
    // On the service's thread, each empty by default: `after` with a request once it is answered (what to expect next:
    // CpuPool::warm), `idle` at every poll that finds none.
    std::function<void(uint32_t seq, int layer, const MbEnt* ent, int nent)> after;
    std::function<void()> idle;
};
class MbService {
public:
    struct Box {
        void* base = nullptr;   // host-mapped memory of layout.bytes(), zeroed before the first request
        MbLayout layout;
    };
    // one thread polling every box (a stage each) and computing their requests on the pool, one at a time. Start it
    // before the cards publish: a request already in a slot when it starts is taken as answered and is never answered
    // (its card waits out its limit). One service a pool: the pool refuses a second one (CpuPool::claim_service), since
    // its thread would only find run() busy and answer MB_ERR_POOL at random
    MbService(CpuPool& pool, const std::vector<Box>& boxes, const SvcOpts& o);
    ~MbService();   // stop()
    MbService(const MbService&) = delete;
    MbService& operator=(const MbService&) = delete;
    // ends the thread: before it exits it sweeps every slot until 20 ms pass with nothing found, each request
    // published and not answered getting seq ^ MB_ABORT (MB_ERR_STOP), so a card stopped mid-window gets its later
    // blocks' calls answered too. Stop it when no card publishes (the engine's cards idle) all the same: a request
    // published after the last sweep is never answered, and its card waits out its limit
    void stop();
    // answers every published, unanswered request with seq ^ MB_ABORT and `err` (the engine's own failure path); the
    // thread keeps serving new ones: a request published after this was called is none of them, however late the thread
    // gets to it
    void abort_pending(uint32_t err);
    void wake();   // ends a nap at once (the engine calls it as a request starts after an idle spell)
    // tests: hold the thread before its next poll, and let it go (a held service is a card's timeout)
    void hold(bool on);
    bool stopping() const { return quit_.load(); }   // tests: stop() has said so, whether or not it has returned
    struct Stats {
        uint64_t requests = 0, aborted = 0, entries = 0, rows = 0;
        double busy_us = 0;   // from seeing a request to answering it
        double max_us = 0;
    };
    Stats stats() const;
    struct TraceCursor {
        Stats stats;
        size_t capacity;
        uint64_t oldest, end;
    };
    TraceCursor trace_cursor() const;
    struct Call {
        uint32_t seq;
        int box, slot, layer, width, cold_entries, expert_rows, jobs;
        double dispatch_us, mailbox_us;
    };
    struct Trace {
        Stats stats;
        size_t capacity;
        uint64_t first, end;
        std::vector<Call> calls;
        std::string report(uint64_t epoch, uint64_t begin, const Stats& before) const;
    };
    Trace trace_since(uint64_t begin) const;

private:
    CpuPool& pool_;
    std::vector<Box> box_;
    SvcOpts o_;
    std::vector<std::vector<uint32_t>> seen_;   // [box][slot]: the last request answered
    std::vector<std::vector<uint32_t>> abort_at_;   // [box][slot], under mu_: the request that was there as abort_pending was called
    std::thread th_;
    std::atomic<bool> quit_{false}, hold_{false};
    std::atomic<int> abort_req_{0};
    std::atomic<uint32_t> abort_err_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool woken_ = false;
    Stats st_;
    std::vector<Call> trace_;
    uint64_t trace_end_ = 0;
    TraceCursor trace_cursor_locked() const;
    std::vector<int> slots_;
    std::vector<uint8_t> seen_exp_;
    // the request being served, copied out of its slot before anything reads it (serve(): a card that gave up on a
    // call may write that slot's next call while this one is computed), sized at start for every box's largest
    std::vector<MbEnt> ent_copy_;
    std::vector<uint8_t> q8_copy_;
    NodeMem mid_[2];   // the two parts of an answer that goes out as words, each on its part's node
    // keep_near: what is fetched again, how far it has come, and when it begins anew
    std::vector<Near> near_;
    size_t near_i_ = 0, near_at_ = 0;
    std::chrono::steady_clock::time_point near_next_{};
    void keep_near();
    void loop();
    bool serve(int bi, int s, uint32_t seq);
    void answer_abort(int bi, int s, uint32_t seq, uint32_t err);
    bool given_up(int bi, int s, uint32_t seq) const;   // by an abort_pending that the thread has not seen to yet
    int abort_all(uint32_t err, const std::vector<std::vector<uint32_t>>* only = nullptr);   // only: these; the requests it answered
};

// ---------------------------------------------------------------- the kernels alone, for tools/cpu_pool_test.cpp
// (each against its twin in src/cpu_mx_ref.hpp, bit for bit)
namespace kern {
void packed_scales(const uint8_t* src, float* out);                                 // eight E8M0 scale bytes
void exp(const float* x, float* y, int n);                                          // n a multiple of 8
void act(Act a, float lim, const float* g, const float* u, float* h, int n);        // n a multiple of 8
void quant32(const float* h, int8_t* q, float* d);                                  // one h block
void prep_row(const uint8_t* q81, int kb, float* d);                                // one q8_1 row's scales
void quads(const float* x, uint64_t* words, int n);                                  // four values a word (ds41_quads.hpp), n a multiple of 8
}  // namespace kern

}  // namespace fnx::cpu
