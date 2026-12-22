// ds41 WP6b: CPU misses overlap the VRAM experts; admission runs only between windows.
#include "engine_parts.hpp"
#include "ds41_tier.hpp"
#include "ds41_tier_report.hpp"
#include "ds41_route_report.hpp"
#include "ds41_phase_report.hpp"
#include "ds41_migration_cuda.cuh"
#include "ds41_adapt.hpp"
#include "ds41_guess.hpp"
#include "cpu_pool.hpp"
#include "expert_tier.hpp"
#include "tier_kernels.cuh"
#include "env.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <exception>
#include <mutex>
#include <sstream>
#include <fstream>

namespace fnx::ds41 {
namespace {
static_assert(phase_names.size() == size_t(AdmissionPhase::count));

struct TickTimer {
    using Clock = std::chrono::steady_clock;
    TickStats* stats;
    Clock::time_point start{}, last{};
    explicit TickTimer(TickStats* s) : stats(s) {
        if (stats) {
            start = last = Clock::now();
            ++stats->ticks;
        }
    }
    void mark(TickPart part) {
        if (stats) {
            const auto now = Clock::now();
            stats->part[size_t(part)] += std::chrono::duration<double, std::milli>(now - last).count();
            last = now;
        }
    }
    ~TickTimer() {
        if (stats) stats->wall += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

constexpr size_t heat_bytes = size_t(NL) * NEXP * sizeof(unsigned);

// A swap's copies, in pieces that each finish before the next starts: the small copies a window begins and ends with share
// the card's two copy engines, and so wait behind 1 MB (0.1 ms) a thread at most and not behind a whole slice.
struct SwapCopies final : CardCopies {
    static constexpr size_t piece = size_t(1) << 20;
    struct Card {
        int device = -1;
        cudaStream_t up = nullptr, down = nullptr;
        std::vector<cudaEvent_t> done;   // by staging buffer
    };
    std::vector<Card> cards;
    SwapCopies(const std::vector<LoadedCard>& loaded, int buffers) {
        try {
            for (const auto& lc : loaded) {
                cards.push_back({lc.device});
                auto& c = cards.back();
                ck(cudaSetDevice(c.device), "expert swap device");
                for (auto* st : {&c.up, &c.down}) ck(cudaStreamCreateWithFlags(st, cudaStreamNonBlocking), "expert swap stream");
                for (int i = 0; i < buffers; ++i) {
                    c.done.push_back(nullptr);
                    ck(cudaEventCreateWithFlags(&c.done.back(), cudaEventDisableTiming | cudaEventBlockingSync), "expert swap event");
                }
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~SwapCopies() override { release(); }
    void release() noexcept {
        for (auto& c : cards) {
            if (cudaSetDevice(c.device) != cudaSuccess) continue;
            for (auto e : c.done)
                if (e) cudaEventDestroy(e);
            for (auto st : {c.up, c.down})
                if (st) cudaStreamDestroy(st);
        }
        cards.clear();
    }
    void pieces(cudaStream_t st, cudaEvent_t done, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        for (size_t at = 0; at < bytes; at += piece) {
            ck(cudaMemcpyAsync((char*) dst + at, (const char*) src + at, std::min(piece, bytes - at), kind, st), "expert swap copy");
            ck(cudaEventRecord(done, st), "expert swap event");
            ck(cudaEventSynchronize(done), "expert swap wait");
        }
    }
    void download(const SliceCopy& s) override {
        auto& c = cards.at(size_t(s.card));
        ck(cudaSetDevice(c.device), "expert swap device");
        pieces(c.down, c.done[s.buffer], s.out, s.out_gu, 2 * s.matrix, cudaMemcpyDeviceToHost);
        pieces(c.down, c.done[s.buffer], s.out + 2 * s.matrix, s.out_down, s.matrix, cudaMemcpyDeviceToHost);
    }
    void upload(const SliceCopy& s) override {
        auto& c = cards.at(size_t(s.card));
        ck(cudaSetDevice(c.device), "expert swap device");
        pieces(c.up, c.done[s.buffer], s.in_gu, s.in, 2 * s.matrix, cudaMemcpyHostToDevice);
        pieces(c.up, c.done[s.buffer], s.in_down, s.in + 2 * s.matrix, s.matrix, cudaMemcpyHostToDevice);
    }
};
struct FreePinned {
    void operator()(void* p) const noexcept { cudaFreeHost(p); }
};
template<class T>
using Pinned = std::unique_ptr<T, FreePinned>;
template<class T>
Pinned<T> pinned(size_t n, const char* what) {
    void* p = nullptr;
    ck(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocPortable), what);
    return Pinned<T>(static_cast<T*>(p));
}

// A card's tables take the swaps due: `in` has its slot, `out` is the CPU's.
struct ExpertFlip {
    int in, out, slot;   // layer * NEXP + expert
    const char *gu, *down;
};
struct ExpertFlips {
    int n;
    ExpertFlip row[64];   // FNX_TIER_INFLIGHT's most
};
static_assert(sizeof(ExpertFlips) <= 4096, "a kernel's arguments");
__global__ void k_expert_flips(ExpertFlips f, int* slot_of, const char** gu, const char** down) {
    const int i = threadIdx.x;
    if (i >= f.n) return;
    const auto& r = f.row[i];
    slot_of[r.in] = r.slot, gu[r.in] = r.gu, down[r.in] = r.down;
    slot_of[r.out] = -1, gu[r.out] = nullptr, down[r.out] = nullptr;
}
}  // namespace

std::vector<ExpertId> pool_rank(const Plan& p) {
    const char* path=std::getenv("FNX_EXPERT_ROUTES");
    auto counts=tier::read_profile(path?path:FNX_DIR "/data/expert-routes-ds41.bin",NL,NEXP);
    std::vector<ExpertId> rank;
    std::vector<tier::PlaceLayer> layers(NL);
    for(int l=0;l<NL;++l){layers[l].bytes=EXPERT_BYTES;layers[l].count.assign(counts.begin()+l*NEXP,counts.begin()+(l+1)*NEXP);}
    for(const auto& st:p.stages)for(int l=st.lo;l<st.hi;++l)for(int e=0;e<NEXP;++e)rank.push_back({l,e});
    std::vector<double> prices(NL*NEXP);
    for(int l=0;l<NL;++l)for(int e=0;e<NEXP;++e)prices[l*NEXP+e]=tier::price(layers[l],e);
    std::stable_sort(rank.begin(),rank.end(),[&](auto a,auto b){double x=prices[a.layer*NEXP+a.expert],y=prices[b.layer*NEXP+b.expert];return x!=y?x>y:a.layer!=b.layer?a.layer<b.layer:a.expert<b.expert;});
    return rank;
}
struct CpuTier {
    struct Stage {
        void* box = nullptr;
        void* gpu = nullptr;
        cpu::MbLayout L;
        CardBuf* lead = nullptr;
        int heat_dev = -1;
        unsigned* heat = nullptr;      // Model-owned, including pending real picks between Engines
        unsigned* paused = nullptr;    // Engine-owned, read by the captured record nodes
        unsigned long long *stats = nullptr, *ls = nullptr;
        std::vector<unsigned long long> last;
        std::array<unsigned long long, tier::S_N> last_gpu{};
        // FNX_DS41_HINT: the line the lead writes, its scratch, and each layer's norm over the one's before
        Hint *hint = nullptr, *hint_gpu = nullptr;
        float *hint_logits = nullptr, *hint_ratio = nullptr;
        unsigned* hint_counter = nullptr;
        uint32_t hint_seen = 0;       // the service's
    };
    struct HintScore {
        std::atomic<uint64_t> calls{0}, asked{0}, named{0}, right[Hint::MOST] = {};   // right[k]: by the first k + 1 named
    };
    Runtime& rt;
    std::unique_ptr<cpu::NumaArena> arena;
    std::unique_ptr<cpu::CpuPool> pool;
    std::unique_ptr<cpu::MbService> service;
    cpu::SvcOpts so;
    std::vector<Stage> stage;
    std::vector<CardBuf*> cards;
    std::unique_ptr<tier::Admission> admission;
    std::unique_ptr<Migration> migration;
    std::vector<unsigned> heat_sum, heat_read;
    std::vector<tier::Swap> swaps;
    // FNX_DS41_ADAPT: Model-owned, so a new Engine goes on from the placement the last one left.
    Pinned<uint8_t> swap_staging;
    std::unique_ptr<SwapCopies> swap_copies;
    std::unique_ptr<Residency> residency;   // its threads use the three above and the arena
    std::vector<Pinned<unsigned>> picks;    // by ticket slot: the cards' pick counters after its window
    std::vector<unsigned> picks_seen, picks_new;
    bool adapting = false;                  // the present Engine moves experts
    bool warming = false, timing = false;
    PhaseStats ticks{}, last_ticks{};
    cpu::MbService::Stats last_service{};
    cpu::MbService::Stats last_trace{};
    uint64_t trace_epoch = 0, trace_begin = 0;
    unsigned long long limit=0;
    std::mutex log_mutex;              // the engine's thread and the service's write it
    std::atomic<std::FILE*> request_log{nullptr};
    std::unique_ptr<ExpertGuess> guess;   // FNX_DS41_WARM; the service's callbacks use it
    std::atomic<int> warm{0};             // the present Engine's: experts guessed a layer
    std::atomic<int> hint{0};             // the present Engine's
    std::array<Hint, NL> hinted{};        // the service's: the last one it read, by layer
    HintScore score;
    explicit CpuTier(Runtime& r):rt(r){}
    ~CpuTier() {
        residency.reset();
        service.reset();
        if (request_log) std::fclose(request_log);
        pool.reset();
        for (auto& s : stage) {
            if (s.heat && cudaSetDevice(s.heat_dev) == cudaSuccess) cudaFree(s.heat);
            if (s.box) cudaFreeHost(s.box);
            if (s.hint) cudaFreeHost(s.hint);
        }
    }
    void start(){std::vector<cpu::MbService::Box> boxes;for(auto& s:stage)boxes.push_back({s.box,s.L});service=std::make_unique<cpu::MbService>(*pool,boxes,so);}
};
std::shared_ptr<CpuTier> pool_load(Runtime& rt,const Gguf& g,bool pack8){
    auto t=std::make_shared<CpuTier>(rt);
    const auto trace_calls = env_int("FNX_DS41_CPU_TRACE_CALLS", 0);
    if (trace_calls < 0 || trace_calls > static_cast<long long>(cpu::SvcOpts::max_trace_calls))
        throw std::runtime_error("FNX_DS41_CPU_TRACE_CALLS: 0..4096");
    t->so.trace_calls = size_t(trace_calls);
    auto ho = tier::HeatOpts::from_env();
    if (!std::getenv("FNX_TIER_MARGIN")) ho.margin = 2;
    if (!std::getenv("FNX_TIER_PLUS")) ho.plus = 4;
    const auto admit = env_int("FNX_TIER_ADMIT", 1);
    if (admit != 0 && admit != 1) throw std::runtime_error("FNX_TIER_ADMIT: 0 or 1");
    if (pack8 && admit) throw std::runtime_error("ds41 pool: cannot migrate packed experts");
    size_t staging_bytes = admit && ho.inflight ? Migration::bytes_for(rt.plan.model) : 0;
    if (rt.adapt) staging_bytes = Residency::staging_bytes(rt.adapt) + NL * EXPERT_BYTES;   // and a free RAM slot a layer
    auto topo=cpu::topology();std::vector<int> nodes;
    if(const char* text=std::getenv("FNX_CPU_POOL_NODES")){std::stringstream in(text);std::string s;while(std::getline(in,s,',')){size_t n=0;int v=std::stoi(s,&n);if(n!=s.size()||!topo.has_node(v)||!topo.mem_ok(v))throw std::runtime_error("ds41 pool: invalid NUMA node");nodes.push_back(v);}}
    else for(int n:topo.nodes)if(topo.mem_ok(n))nodes.push_back(n);
    if(nodes.empty()||nodes.size()>cpu::MB_MAX_PARTS)throw std::runtime_error("ds41 pool: one to four NUMA parts required");
    // fill_cold walks cold_ranges' same read-only tensor slices. A combined range lets one arena serve both stages.
    auto combined=rt.plan;combined.model.stages[0].hi=rt.plan.model.stages.back().hi;
    size_t bytes=0;for(const auto& r:cold_ranges(combined,g,0))bytes+=r.bytes;
    std::ifstream cap("/sys/fs/cgroup/memory.max");std::string c;cap>>c;
    const size_t host_budget = bytes + staging_bytes + (size_t(3) << 30);
    if (c != "max" && !c.empty() && host_budget > std::stoull(c))
        throw std::runtime_error("ds41 pool: cold arena, migration staging and 3 GiB reserve exceed cgroup");
    if (host_budget > size_t(std::max<long>(0, host_available_mib())) * 1048576)
        throw std::runtime_error("ds41 pool: cold arena, migration staging and 3 GiB reserve exceed MemAvailable");
    if (admit && staging_bytes) {
        t->migration = std::make_unique<Migration>(rt.plan.model, MigrationCuda::allocate, MigrationCuda::release);
        std::fprintf(stderr, "ds41 pool: migration_staging_pinned_bytes=%zu\n", staging_bytes);
    }
    t->arena=fill_cold(combined,g,0,nodes,pack8,rt.adapt?1:0);
    std::fprintf(stderr,"ds41 pool: CPU MXFP4 packed8=%d\n",int(t->arena->packed8()));
    std::fprintf(stderr,"ds41 pool: %s\n",t->arena->describe().c_str());
    auto po=cpu::PoolOpts::from_env();po.caller_cpu=topo.node_cores(nodes[0])[0].cpus[0];
    if(!std::getenv("FNX_CPU_POOL_THREADS"))po.threads=std::max(1,int(topo.node_cores(nodes[0]).size())-1);
    static_assert(WIDE_PROMPT <= cpu::MB_ROWS && WIDE_PROMPT <= cpu::MB_ENT_ROWS);
    po.max_rows=rt.prompt_rows*TOPK;po.max_ent=std::min(NEXP,po.max_rows);
    t->pool=std::make_unique<cpu::CpuPool>(*t->arena,po);t->so.cpu=po.caller_cpu;t->so.lim.assign(rt.plan.model.clamp_exp.begin(),rt.plan.model.clamp_exp.end());
    const auto ms=env_int("FNX_CPU_POOL_WAIT_MS",2000);if(ms<1||ms>2000)throw std::runtime_error("FNX_CPU_POOL_WAIT_MS: 1..2000");t->limit=ms*1000000ull;
    t->cards.resize(rt.plan.model.cards.size());
    t->stage.resize(rt.plan.model.stages.size());
    for(auto& s:t->stage){s.L={N,N,t->arena->parts(),po.max_ent,64};if(rt.prompt_rows>cpu::MB_ROWS||!s.L.ok())throw std::runtime_error("ds41 pool: mailbox smaller than window");ck(cudaHostAlloc(&s.box,s.L.bytes(),cudaHostAllocPortable|cudaHostAllocMapped),"ds41 mailbox");std::memset(s.box,0,s.L.bytes());s.last.resize(NL*tier::L_N);}
    std::fprintf(stderr, "ds41 pool: prompt_rows=%d max_picks=%d max_entries=%d\n",rt.prompt_rows,po.max_rows,po.max_ent);
    for (auto& s : t->stage) {
        ck(cudaHostAlloc(&s.hint, sizeof(Hint), cudaHostAllocPortable | cudaHostAllocMapped), "ds41 pool hints");
        *s.hint = {};
    }
    if (admit) {
        t->admission = std::make_unique<tier::Admission>(rt.plan.resident, ho);
        t->heat_sum.resize(migration_entries);
        t->heat_read.resize(migration_entries);
        t->swaps.reserve(std::min(NL, ho.inflight));
    }
    const auto timing = env_int("FNX_DS41_ADMISSION_TIMING", 0);
    if (timing != 0 && timing != 1) throw std::runtime_error("FNX_DS41_ADMISSION_TIMING: 0 or 1");
    t->timing = timing != 0;
    t->guess = std::make_unique<ExpertGuess>(NL, NEXP, VOCAB, ExpertGuess::Weights{});
    // `first`: a hint's experts, taken before the guesser's
    const auto warm_layer = [p = t.get()](uint32_t tag, int layer, const Hint* first) {
        const int most = p->warm.load(std::memory_order_relaxed);
        if (!most || layer >= p->rt.plan.model.stages.back().hi) return;
        const auto slot = [&](int x) {
            return x < NEXP ? p->arena->slot_of(layer, x) : -1;
        };
        int e[2 * cpu::CpuPool::WARM_MAX], n = 0;
        if (first)
            for (int i = 0; i < std::min<int>(first->n, Hint::MOST) && n < most; ++i)
                if (slot(first->expert[i]) >= 0) e[n++] = first->expert[i];
        if (n < most) n += p->guess->guess(tag, layer, most - n, e + n, [&](int x) { return slot(x) >= 0 && std::find(e, e + n, x) == e + n; });
        for (int i = 0; i < n; ++i) e[i] = slot(e[i]);
        if (n) p->pool->warm(layer, e, n);
    };
    const auto read_hints = [p = t.get(), warm_layer] {
        for (auto& s : p->stage) {
            const uint32_t seq = __atomic_load_n(&s.hint->seq, __ATOMIC_ACQUIRE);
            if (seq == s.hint_seen) continue;
            s.hint_seen = seq;
            const int layer = int(seq % 64);
            if (layer >= NL) continue;
            auto& h = p->hinted[size_t(layer)];
            std::memcpy(&h, s.hint, sizeof h);
            h.seq = seq;
            warm_layer(seq / 64, layer, &h);
        }
    };
    t->so.idle = [p = t.get(), warm_layer, read_hints] {
        if (p->hint.load(std::memory_order_relaxed)) read_hints();
        if (!p->warm.load(std::memory_order_relaxed)) return;
        if (const uint32_t tag = p->guess->fresh()) warm_layer(tag, 0, nullptr);
    };
    t->so.after = [p = t.get(), warm_layer](uint32_t seq, int layer, const cpu::MbEnt* ent, int nent) {
        const bool hints = p->hint.load(std::memory_order_relaxed);
        if (const auto& h = p->hinted[size_t(layer)]; hints && h.seq == seq) {
            auto& sc = p->score;
            sc.calls.fetch_add(1, std::memory_order_relaxed);
            sc.asked.fetch_add(uint64_t(nent), std::memory_order_relaxed);
            const int n = std::min<int>(h.n, Hint::MOST);
            sc.named.fetch_add(uint64_t(n), std::memory_order_relaxed);
            for (int i = 0, right = 0; i < Hint::MOST; ++i) {
                right += i < n && std::any_of(ent, ent + nent, [&](const cpu::MbEnt& e) { return e.expert == h.expert[i]; });
                sc.right[i].fetch_add(uint64_t(right), std::memory_order_relaxed);
            }
        }
        if (p->warm.load(std::memory_order_relaxed)) {
            p->guess->learn(seq / 64, layer, ent, nent);
            // the next layer's hint is there already or comes while the pool is idle; a stage's first layer has none
            const auto& stages = p->rt.plan.model.stages;
            const bool none = std::any_of(stages.begin(), stages.end(), [&](const StagePlan& st) { return st.lo == layer + 1; });
            if (!hints || none) warm_layer(seq / 64, layer + 1, nullptr);
        }
        if (!p->request_log.load(std::memory_order_relaxed)) return;
        std::lock_guard<std::mutex> lock(p->log_mutex);
        if (!p->request_log || p->warming) return;
        std::fprintf(p->request_log, "R %u %d", seq / 64, layer);
        for (int i = 0; i < nent; ++i) {
            unsigned rows = 0;
            for (int k = 0; k < ent[i].n; ++k) rows |= 1u << ent[i].row[k];
            std::fprintf(p->request_log, " %d:%x", int(ent[i].expert), rows);
        }
        std::fputc('\n', p->request_log);
    };
    t->start();return t;
}
size_t pool_mailbox_bytes(const Runtime& rt){size_t bytes=0;if(rt.cpu_tier)for(const auto& s:rt.cpu_tier->stage)bytes+=s.L.bytes();return bytes;}
// A new Engine: its tickets start at 1 and nothing runs. What the counters hold already is not news.
static void adapt_attach(CpuTier& t, size_t stage) {
    if (!stage) {
        const auto on = env_int("FNX_DS41_ADAPT", 0);
        if ((on != 0 && on != 1) || (on && !t.residency)) throw std::runtime_error("FNX_DS41_ADAPT=1: the Model was loaded without it");
        t.adapting = on != 0;
        if (t.residency) t.residency->restart();
    }
    if (!t.adapting) return;
    const auto& st = t.rt.plan.model.stages[stage];
    const size_t lo = size_t(st.lo) * NEXP, n = size_t(st.hi - st.lo) * NEXP;
    ck(cudaMemcpy(t.picks_seen.data() + lo, t.stage[stage].heat + lo, n * sizeof(unsigned), cudaMemcpyDeviceToHost), "expert picks before the Engine");
}
void pool_attach(CardBuf& b){auto& t=*b.runtime->cpu_tier;
    if (t.migration) {
        t.migration->require_healthy();
        Migration::check_card(t.rt.plan, b.logical, t.rt.loader->cards[b.logical]);
    }
    // New Engines restart the mailbox tags and hit counters. The model retains its placement and heat.
    if (b.logical == 0) {
        const char* path = std::getenv("FNX_DS41_REQUEST_LOG");
        std::lock_guard<std::mutex> lock(t.log_mutex);
        if (t.request_log) std::fclose(t.request_log);
        t.request_log = path ? std::fopen(path, "a") : nullptr;
        if (path && !t.request_log) throw std::runtime_error(std::string("FNX_DS41_REQUEST_LOG: cannot write ") + path);
        const auto warm = env_int("FNX_DS41_WARM", 0);
        if (warm < 0 || warm > cpu::CpuPool::WARM_MAX) throw std::runtime_error("FNX_DS41_WARM: 0 to 8 experts a layer");
        const auto hint = env_int("FNX_DS41_HINT", 0);
        if (hint < 0 || hint > 2) throw std::runtime_error("FNX_DS41_HINT: 0, 1 or 2");
        t.guess->restart();
        t.warm = int(warm);
        t.hint = int(hint);
        t.score.calls = t.score.asked = t.score.named = 0;
        for (auto& r : t.score.right) r = 0;
    }
    if (b.logical == 0 && t.cards[0]) {
        pool_restart(*b.runtime);
        t.warming = false;
        for (auto& s : t.stage) std::fill(s.last.begin(), s.last.end(), 0);
    }
    t.cards[b.logical]=&b;
    const int si=t.rt.plan.model.cards[b.logical].stage;
    auto& s = t.stage[si];
    if (b.logical != t.rt.plan.model.stages[si].card0) return;
    s.lead = &b;
    ck(cudaSetDevice(b.dev), "ds41 pool attach device");
    ck(cudaHostGetDevicePointer(&s.gpu, s.box, 0), "ds41 mailbox map");
    if (t.hint) {
        const auto& st = t.rt.plan.model.stages[si];
        ck(cudaHostGetDevicePointer(&s.hint_gpu, s.hint, 0), "ds41 hint map");
        s.hint_logits = dalloc<float>(size_t(t.rt.prompt_rows) * NEXP);
        s.hint_counter = dalloc<unsigned>(1);
        s.hint_ratio = dalloc<float>(size_t(NL) * N);
        std::vector<float> norm(N), before(N);
        for (int l = st.lo; l < st.hi; ++l) {
            const auto& w = *b.weights.at("blk." + std::to_string(l) + ".ffn_norm.weight");
            ck(cudaMemcpy(norm.data(), w.p, N * sizeof(float), cudaMemcpyDeviceToHost), "ds41 hint norm");
            std::vector<float> ratio(N, 1.f);
            if (l > st.lo)
                for (int i = 0; i < N; ++i)
                    if (std::abs(before[i]) > 1e-6f) ratio[i] = norm[i] / before[i];
            ck(cudaMemcpy(s.hint_ratio + size_t(l) * N, ratio.data(), N * sizeof(float), cudaMemcpyHostToDevice), "ds41 hint ratio");
            before = norm;
        }
    }
    if (!s.heat) {
        unsigned* heat = nullptr;
        ck(cudaMalloc(&heat, heat_bytes), "ds41 pool heat allocation");
        try {
            ck(cudaMemsetAsync(heat, 0, heat_bytes, b.st), "ds41 pool heat init");
            ck(cudaStreamSynchronize(b.st), "ds41 pool heat init sync");
        } catch (...) {
            const auto released = cudaFree(heat);
            if (released != cudaSuccess)
                std::fprintf(stderr, "ds41 pool heat cleanup: %s\n", cudaGetErrorString(released));
            throw;
        }
        s.heat_dev = b.dev;
        s.heat = heat;
    }
    adapt_attach(t, size_t(si));
    s.paused = dalloc<unsigned>(1);
    ck(set_heat_pause(s.paused, false, b.st), "ds41 pool heat gate init");
    if (t.so.trace_calls) {
        // Include the existing stage totals in the same stats readback as the layer totals.
        s.ls = dalloc<unsigned long long>(NL*tier::L_N + tier::S_N);
        s.stats = s.ls + NL*tier::L_N;
        s.last_gpu = {};
    } else {
        s.stats = dalloc<unsigned long long>(tier::S_N);
        s.ls = dalloc<unsigned long long>(NL*tier::L_N);
    }
}
Publish pool_publish(CardBuf& b,int l){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];return {s.gpu,s.L,b.xq,(unsigned*)(b.ctl+1),l,l};}
void pool_record(CardBuf& b,int l,int T){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];if(s.lead==&b)record_routes<TOPK><<<1,1,0,b.st>>>(b.topi,b.ec.slot_of+l*NEXP,s.heat+l*NEXP,s.paused,s.stats,s.ls+l*tier::L_N,T);}
void pool_wait(CardBuf& b,int l,int T){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];const bool lead=s.lead==&b;if(!lead&&!t.rt.sum_first)return;
    tier::CallDev c;c.box=s.gpu;c.L=s.L;c.ctl=b.ctl;c.call=l;c.layer=l;c.nent=b.ncpu;if(lead){c.stats=s.stats;c.lstats=s.ls+l*tier::L_N;}   // counted once
    tier::k_tier_wait_add<<<tier::WAIT_BLOCKS,tier::WAIT_THREADS,0,b.st>>>(c,T,b.bo,N,b.err,t.limit);}
void pool_hint(CardBuf& b, int l, int T) {
    auto& t = *b.runtime->cpu_tier;
    const auto& p = t.rt.plan.model;
    const auto si = p.cards[b.logical].stage;
    auto& s = t.stage[si];
    const int next = l + 1, mode = t.hint;
    if (!mode || s.lead != &b || next >= p.stages[si].hi) return;
    const auto tensor = [&](const char* name) { return (const float*) b.weights.at("blk." + std::to_string(next) + name)->p; };
    route_hint({tensor(".ffn_gate_inp.weight"), tensor(".exp_probs_b.bias"), p.expert_scale, b.ec.slot_of + next * NEXP}, mode == 2 ? s.hint_ratio + size_t(next) * N : nullptr,
               b.x, s.hint_logits, s.hint_counter, (unsigned*) (b.ctl + 1), s.hint_gpu, next, T, b.st2);
}

namespace {
void set_stage_heat_pause(CpuTier& t, bool pause) {
    int device;
    ck(cudaGetDevice(&device), "pool warmup current device");
    std::exception_ptr failure;
    for (auto& s : t.stage) {
        try {
            ck(cudaSetDevice(s.lead->dev), "pool warmup lead device");
            // Capture, replay and gate changes all use this lead stream.
            ck(set_heat_pause(s.paused, pause, s.lead->st), pause ? "pool pause heat" : "pool resume heat");
        } catch (...) {
            if (!failure) failure = std::current_exception();
            if (pause) break;  // constructor cleanup resumes every reachable stage
        }
    }
    const auto restored = cudaSetDevice(device);
    if (failure) {
        if (restored != cudaSuccess)
            std::fprintf(stderr, "ds41 pool warmup device restore: %s\n", cudaGetErrorString(restored));
        std::rethrow_exception(failure);
    }
    ck(restored, "pool warmup device restore");
}
}  // namespace

PoolWarmup::PoolWarmup(Runtime& rt) {
    if (!rt.cpu_tier) return;
    auto& t = *rt.cpu_tier;
    if (t.migration) t.migration->require_healthy();
    if (t.warming) throw std::runtime_error("ds41 pool: warmup already active");
    rt_ = &rt;
    t.warming = true;
    try {
        set_stage_heat_pause(t, true);
    } catch (...) {
        finish_on_error();
        throw;
    }
}

void PoolWarmup::finish() {
    if (!rt_) return;
    auto& t = *rt_->cpu_tier;
    set_stage_heat_pause(t, false);
    t.warming = false;
    rt_ = nullptr;
}

void PoolWarmup::finish_on_error() noexcept {
    try { finish(); }
    catch (const std::exception& e) { std::fprintf(stderr, "ds41 pool warmup cleanup: %s\n", e.what()); }
    catch (...) { std::fprintf(stderr, "ds41 pool warmup cleanup failed\n"); }
}

PoolWarmup::~PoolWarmup() noexcept { finish_on_error(); }
void pool_tick(Runtime& rt) { pool_tick(rt, AdmissionPhase::prefix); }
void pool_tick(Runtime& rt, AdmissionPhase phase, bool busy) {
    if (!rt.cpu_tier) return;
    auto& t = *rt.cpu_tier;
    if (t.migration) t.migration->require_healthy();
    if (t.warming) phase = AdmissionPhase::warmup;
    auto* stats = t.timing ? &t.ticks[size_t(phase)] : nullptr;
    if (busy || t.warming || !t.admission) {
        if (stats) ++stats->skipped;
        return;
    }
    TickTimer timer(stats);
    for(auto* b:t.cards){if(!b)throw std::runtime_error("ds41 pool: missing stage card");ck(cudaSetDevice(b->dev),"pool device");ck(cudaStreamSynchronize(b->st),"pool window fence");}
    timer.mark(TickPart::fence);
    auto& heat = t.heat_sum;
    auto& h = t.heat_read;
    std::fill(heat.begin(), heat.end(), 0);
    for (auto& s : t.stage) {
        ck(cudaSetDevice(s.lead->dev), "pool device");
        ck(cudaMemcpy(h.data(), s.heat, heat_bytes, cudaMemcpyDeviceToHost), "pool heat");
        ck(cudaMemsetAsync(s.heat, 0, heat_bytes, s.lead->st), "pool heat clear");
        for (size_t i = 0; i < h.size(); ++i) heat[i] += h[i];
    }
    timer.mark(TickPart::heat_io);
    uint64_t sum = 0;
    for (auto x : heat) sum += x;
    const int rows = int(sum / (TOPK * std::max(1, rt.plan.model.stages.back().hi)));
    if (rows) {
        if (stats) stats->rows += rows;
        t.admission->window(heat.data(), rows);
        t.admission->tick(t.swaps);
    } else {
        t.swaps.clear();
    }
    timer.mark(TickPart::policy);
    if (t.swaps.empty()) return;

    MigrationCuda copies;
    t.migration->run(rt.plan, rt.loader->cards, *t.arena, *t.admission, t.swaps, copies,
                     [&](size_t card) -> MigrationTables {
                         const auto& ec = t.cards[card]->ec;
                         return {ec.slot_of, ec.ep_gu, ec.ep_dn};
                     },
                     [&](TickPart part) { timer.mark(part); });
    if (stats) stats->swaps += t.swaps.size();
}
void pool_restart(Runtime& rt) {
    if (!rt.cpu_tier) return;
    auto& t = *rt.cpu_tier;
    t.service.reset();
    t.hinted = {};
    for (auto& s : t.stage) {
        *s.hint = {};
        s.hint_seen = 0;
        std::memset(s.box, 0, s.L.bytes());
    }
    t.start();
    t.last_service = {};
    ++t.trace_epoch;
    t.trace_begin = 0;
    t.last_trace = {};
}

std::string pool_stats(Runtime& rt, bool delta) {
    if (!rt.cpu_tier) return {};
    auto& t = *rt.cpu_tier;
    auto line = tier_report(t, delta, [&](size_t stage, unsigned long long* dst, size_t count) {
        const auto& s = t.stage[stage];
        ck(cudaSetDevice(s.lead->dev), "pool stats device");
        ck(cudaMemcpy(dst, s.ls, count * sizeof(*dst), cudaMemcpyDeviceToHost), "pool stats");
    });
    if (t.hint) {
        const auto& sc = t.score;
        line += "\nds41_hint_v1 mode=" + std::to_string(t.hint.load()) + " calls=" + std::to_string(sc.calls) + " asked=" + std::to_string(sc.asked) + " named=" + std::to_string(sc.named);
        for (int k : {1, 2, 3, 4, 6, 8}) line += " right" + std::to_string(k) + "=" + std::to_string(sc.right[k - 1]);
    }
    if (t.warm) line += "\nds41_warm_v1 experts=" + std::to_string(t.warm.load()) + " read_mib=" + std::to_string(t.pool->warmed() >> 20);
    if (t.residency) {
        const auto& s = t.residency->stats();
        char text[160];
        std::snprintf(text, sizeof text, "\nds41_adapt_v1 on=%d started=%llu flipped=%llu late=%llu late_ms=%.1f copy_thread_ms=%.0f", int(t.adapting),
                      (unsigned long long) s.started, (unsigned long long) s.flipped, (unsigned long long) s.late, s.late_ms, s.copy_ms);
        line += text;
    }
    return line;
}

void adapt_load(Runtime& rt) {
    auto& t = *rt.cpu_tier;
    for (auto& lc : rt.loader->cards) {
        const size_t slice = rt.plan.model.cards[lc.logical].expert;
        ck(cudaSetDevice(lc.device), "free expert slots device");
        char* p = nullptr;
        ck(cudaMalloc(&p, rt.adapt * slice), "free expert slots (FNX_DS41_HEADROOM_MIB leaves their room)");
        lc.allocations.push_back(p);
        for (int i = 0; i < rt.adapt; ++i, p += slice) lc.experts.push_back({-1, -1, p, p + slice / 3 * 2});
    }
    t.swap_staging = pinned<uint8_t>(Residency::staging_bytes(rt.adapt), "expert swap staging");
    t.swap_copies = std::make_unique<SwapCopies>(rt.loader->cards, rt.adapt);
    for (int i = 0; i < stage_slots(); ++i) t.picks.push_back(pinned<unsigned>(migration_entries, "expert picks"));
    t.picks_seen.resize(migration_entries), t.picks_new.resize(migration_entries);
    Residency::Options o;
    o.heat = tier::HeatOpts::from_env();
    if (!std::getenv("FNX_TIER_MARGIN")) o.heat.margin = 2;
    if (!std::getenv("FNX_TIER_PLUS")) o.heat.plus = 4;
    const auto threads = env_int("FNX_DS41_ADAPT_THREADS", 4);
    if (threads < 1 || threads > 32) throw std::runtime_error("FNX_DS41_ADAPT_THREADS: 1..32");
    o.threads = int(threads);
    // The pool's threads spin on the cores' first hardware threads; these run on the second ones.
    const auto topo = cpu::topology();
    for (int p = 0; p < t.arena->parts(); ++p)
        for (const auto& core : topo.node_cores(t.arena->node(p))) o.cpus.push_back(core.cpus.back());
    t.residency = std::make_unique<Residency>(rt.plan, rt.loader->cards, *t.arena, *t.swap_copies, t.swap_staging.get(), o);
    std::fprintf(stderr, "ds41 adapt: %d free expert slots a card, %d copy threads, promote over %.2f x heat + %.1f, heat x %.2f every %d rows\n",
                 rt.adapt, o.threads, o.heat.margin, o.heat.plus, o.heat.decay, o.heat.decay_rows);
}
void adapt_flip(Runtime& rt, int stage, unsigned ticket) {
    if (!rt.cpu_tier || !rt.cpu_tier->residency) return;
    auto& t = *rt.cpu_tier;
    const auto& due = t.residency->flips(stage, ticket);
    if (due.empty()) return;
    const auto& st = rt.plan.model.stages[stage];
    for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
        auto& b = *t.cards.at(size_t(k));
        ExpertFlips f{};
        for (const auto& d : due) {
            const auto& e = rt.loader->cards[k].experts[d.slot];
            f.row[f.n++] = {d.layer * NEXP + d.in, d.layer * NEXP + d.out, d.slot, (const char*) e.gu, (const char*) e.down};
        }
        ck(cudaSetDevice(b.dev), "expert flip device");
        k_expert_flips<<<1, 64, 0, b.st>>>(f, b.ec.slot_of, b.ec.ep_gu, b.ec.ep_dn);
        ck(cudaGetLastError(), "expert flip");
    }
}
void adapt_heat(CardBuf& b, int slot) {
    const auto& rt = *b.runtime;
    if (!rt.cpu_tier || !rt.cpu_tier->adapting) return;
    auto& t = *rt.cpu_tier;
    const int si = rt.plan.model.cards[b.logical].stage;
    const auto& st = rt.plan.model.stages[si];
    if (t.stage[si].lead != &b) return;
    const size_t lo = size_t(st.lo) * NEXP, n = size_t(st.hi - st.lo) * NEXP;
    ck(cudaMemcpyAsync(t.picks.at(size_t(slot)).get() + lo, t.stage[si].heat + lo, n * sizeof(unsigned), cudaMemcpyDeviceToHost, b.st), "expert picks");
}
void adapt_settled(Runtime& rt, int slot, int rows) {
    if (!rt.cpu_tier || !rt.cpu_tier->adapting || rt.cpu_tier->warming) return;
    auto& t = *rt.cpu_tier;
    // The counters only grow, and windows settle in the order they ran: the growth since the last one is this one's.
    const unsigned* now = t.picks.at(size_t(slot)).get();
    for (size_t i = 0; i < migration_entries; ++i) {
        const unsigned d = now[i] - t.picks_seen[i];
        const bool grew = d < 1u << 31;
        t.picks_new[i] = grew ? d : 0;
        if (grew) t.picks_seen[i] = now[i];
    }
    t.residency->settled(t.picks_new.data(), rows);
}
void adapt_decide(Runtime& rt, unsigned launched, unsigned oldest) {
    if (rt.cpu_tier && rt.cpu_tier->adapting && !rt.cpu_tier->warming) rt.cpu_tier->residency->decide(launched, oldest);
}
std::string adapt_check(Runtime& rt, const Gguf& g) {
    if (!rt.cpu_tier || !rt.cpu_tier->residency) return {};
    auto& t = *rt.cpu_tier;
    t.residency->wait_copies();
    std::vector<uint8_t> file(EXPERT_BYTES), want(EXPERT_BYTES), got(EXPERT_BYTES);
    size_t vram = 0, ram = 0;
    for (const auto& [l, e] : t.residency->moved()) {
        const auto& stages = rt.plan.model.stages;
        const auto st = std::find_if(stages.begin(), stages.end(), [l = l](const StagePlan& s) { return l >= s.lo && l < s.hi; });
        for (int k = st->card0; k < st->card0 + st->ncard; ++k) {
            const auto& cp = rt.plan.model.cards[k];
            const auto& lc = rt.loader->cards[k];
            const size_t matrix = cp.expert / 3;
            expert_slice(g, cp, l, e, (char*) file.data(), (char*) file.data() + 2 * matrix);
            planes_from_blocks(file.data(), 2 * matrix / 17, want.data());
            planes_from_blocks(file.data() + 2 * matrix, matrix / 17, want.data() + 2 * matrix);
            const int slot = lc.slot_of[l * NEXP + e];
            if (slot >= 0) {
                ck(cudaSetDevice(lc.device), "expert check device");
                ck(cudaMemcpy(got.data(), lc.experts[slot].gu, 2 * matrix, cudaMemcpyDeviceToHost), "expert check gate, up");
                ck(cudaMemcpy(got.data() + 2 * matrix, lc.experts[slot].down, matrix, cudaMemcpyDeviceToHost), "expert check down");
                ++vram;
            } else {
                planes_from_arena(*t.arena, cp, l, t.arena->slot_of(l, e), got.data(), got.data() + 2 * matrix);
                ++ram;
            }
            if (std::memcmp(got.data(), want.data(), cp.expert))
                throw std::runtime_error("ds41 adapt: layer " + std::to_string(l) + " expert " + std::to_string(e) + " on card " + std::to_string(k) +
                                         (slot >= 0 ? " (VRAM)" : " (RAM)") + " differs from the file");
        }
    }
    return "ds41 adapt: " + std::to_string(vram) + " card slices in VRAM and " + std::to_string(ram) + " in RAM of " +
           std::to_string(t.residency->moved().size()) + " experts moved, all as in the file";
}
void pool_route_log(Runtime& rt, int rows, bool prompt) {
    static std::FILE* out = nullptr;
    static std::string open;   // the setting can change between Engines
    const char* path = std::getenv("FNX_DS41_ROUTE_LOG");
    if (open != (path ? path : "")) {
        if (out) std::fclose(out);
        open = path ? path : "";
        out = path ? std::fopen(path, "w") : nullptr;
        if (path && !out) throw std::runtime_error("FNX_DS41_ROUTE_LOG: cannot write " + open);
    }
    if (!out || !rt.cpu_tier || rt.cpu_tier->warming) return;
    auto& t = *rt.cpu_tier;
    if (t.admission) throw std::runtime_error("FNX_DS41_ROUTE_LOG needs FNX_TIER_ADMIT=0: admission clears the counters it reads");
    auto& last = t.heat_sum;
    auto& now = t.heat_read;
    last.resize(migration_entries), now.resize(migration_entries);
    std::fprintf(out, "%c %d", prompt ? 'P' : 'V', rows);
    for (size_t si = 0; si < t.stage.size(); ++si) {
        const auto& s = t.stage[si];
        const auto& st = rt.plan.model.stages[si];
        const size_t lo = size_t(st.lo) * NEXP, n = size_t(st.hi - st.lo) * NEXP;
        ck(cudaSetDevice(s.lead->dev), "route log device");
        ck(cudaMemcpy(now.data() + lo, s.heat + lo, n * sizeof(unsigned), cudaMemcpyDeviceToHost), "route log");
        for (size_t i = lo; i < lo + n; ++i)
            if (now[i] != last[i]) std::fprintf(out, " %zu:%u", i, now[i] - last[i]), last[i] = now[i];
    }
    if (std::fputc('\n', out) == EOF || std::fflush(out)) throw std::runtime_error("FNX_DS41_ROUTE_LOG: write failed");
}
void pool_window(Runtime& rt, const int* ctl, const std::vector<int>& tokens, bool prompt) {
    if (!rt.cpu_tier) return;
    auto& t = *rt.cpu_tier;
    if (t.warm.load(std::memory_order_relaxed)) t.guess->window(uint32_t(ctl[1]), tokens);
    if (!t.request_log.load(std::memory_order_relaxed) || t.warming) return;
    std::lock_guard<std::mutex> lock(t.log_mutex);
    if (!t.request_log) return;
    std::fprintf(t.request_log, "W %d %d %c", ctl[1], ctl[0], prompt ? 'P' : 'V');
    for (const int id : tokens) std::fprintf(t.request_log, " %d", id);
    std::fputc('\n', t.request_log);
}
RouteSnapshot pool_route_snapshot(const Runtime& rt) {
    if (!rt.cpu_tier || rt.cpu_tier->admission || rt.cpu_tier->migration || rt.cpu_tier->adapting || rt.cpu_tier->warming)
        throw std::runtime_error("ds41 routes: need a frozen pool outside warmup");
    const auto& stages = rt.cpu_tier->stage;
    int previous;
    ck(cudaGetDevice(&previous), "route counters current device");
    try {
        auto result = read_route_snapshot(rt.plan.model, stages.size(),
            [&](size_t i, int lo, int n, unsigned* heat, RouteSnapshot::Layer* dst) {
                const auto& s = stages[i];
                if (!s.lead || !s.ls || !s.heat || s.lead->dev != s.heat_dev)
                    throw std::runtime_error("ds41 routes: missing lead counters");
                ck(cudaSetDevice(s.heat_dev), "route counters device");
                ck(cudaStreamSynchronize(s.lead->st), "route counters lead drain");
                constexpr size_t stride = tier::L_N;
                std::vector<unsigned long long> stats(n*stride);
                ck(cudaMemcpy(heat, s.heat + lo*NEXP, n*NEXP*sizeof(*heat), cudaMemcpyDeviceToHost),
                   "route counters expert picks");
                ck(cudaMemcpy(stats.data(), s.ls + lo*stride, stats.size()*sizeof(stats[0]), cudaMemcpyDeviceToHost),
                   "route counters layer totals");
                for (int k = 0; k < n; ++k) {
                    const auto* v = stats.data() + k*stride;
                    dst[k] = {v[tier::L_CALLS], v[tier::L_COLD], v[tier::L_WAIT_NS]};
                }
            });
        ck(cudaSetDevice(previous), "route counters restore device");
        return result;
    } catch (...) {
        const auto status = cudaSetDevice(previous);
        if (status != cudaSuccess)
            std::fprintf(stderr, "ds41 route counters device restore: %s\n", cudaGetErrorString(status));
        throw;
    }
}

PoolPhaseSnapshot pool_phase_snapshot(Runtime& rt) {
    if (!rt.cpu_tier || !rt.cpu_tier->service || !rt.cpu_tier->so.trace_calls)
        throw std::runtime_error("FNX_DS41_PHASE_TIMING=1 needs the DS41 CPU pool and FNX_DS41_CPU_TRACE_CALLS=1..4096");
    const auto& t = *rt.cpu_tier;
    int previous;
    ck(cudaGetDevice(&previous), "phase stats current device");
    try {
        auto snapshot = pool_phase_snapshot(t.stage.size(), t.trace_epoch, [&](size_t i, PoolPhaseSnapshot::Stage& dst) {
            const auto& s = t.stage[i];
            if (!s.lead) throw std::runtime_error("ds41 phase timing: missing stage lead");
            ck(cudaSetDevice(s.lead->dev), "phase stats device");
            ck(cudaMemcpy(dst.data(), s.stats, dst.size() * sizeof(dst[0]), cudaMemcpyDeviceToHost), "phase stats readback");
        }, [&] { return t.service->trace_cursor(); });
        ck(cudaSetDevice(previous), "phase stats device restore");
        return snapshot;
    } catch (...) {
        const auto status = cudaSetDevice(previous);
        if (status != cudaSuccess)
            std::fprintf(stderr, "ds41 phase stats device restore: %s\n", cudaGetErrorString(status));
        throw;
    }
}

}
