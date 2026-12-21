// ds41 WP6b: CPU misses overlap the VRAM experts; admission runs only between windows.
#include "engine_parts.hpp"
#include "ds41_tier.hpp"
#include "ds41_migration_cuda.cuh"
#include "cpu_pool.hpp"
#include "expert_tier.hpp"
#include "tier_kernels.cuh"
#include "env.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <exception>
#include <sstream>
#include <fstream>
#include <iomanip>

namespace fnx::ds41 {
namespace {
struct TickStats {
    uint64_t ticks = 0, skipped = 0, rows = 0, swaps = 0;
    double wall = 0;
    std::array<double, size_t(TickPart::count)> part{};
};
constexpr std::array<const char*, size_t(AdmissionPhase::count)> phase_names{"warmup", "prefill", "window", "prefix"};
using PhaseStats = std::array<TickStats, phase_names.size()>;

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
}  // namespace

bool pool_enabled() {
    const auto on=env_int("FNX_CPU_POOL",0);
    if(on!=0&&on!=1)throw std::runtime_error("FNX_CPU_POOL: 0 or 1");
    const char* mode=std::getenv("FNX_DS41_COLD");
    if(mode&&std::string(mode)!="copy"&&std::string(mode)!="pool")throw std::runtime_error("FNX_DS41_COLD: copy or pool");
    if(mode&&std::string(mode)=="pool"&&!on)throw std::runtime_error("FNX_DS41_COLD=pool needs FNX_CPU_POOL=1");
    return on && (!mode||std::string(mode)!="copy");
}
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
    bool warming = false, timing = false;
    PhaseStats ticks{}, last_ticks{};
    cpu::MbService::Stats last_service{};
    cpu::MbService::Stats last_trace{};
    uint64_t trace_epoch = 0, trace_begin = 0;
    unsigned long long limit=0;
    explicit CpuTier(Runtime& r):rt(r){}
    ~CpuTier() {
        service.reset();
        pool.reset();
        for (auto& s : stage) {
            if (s.heat && cudaSetDevice(s.heat_dev) == cudaSuccess) cudaFree(s.heat);
            if (s.box) cudaFreeHost(s.box);
        }
    }
    void start(){std::vector<cpu::MbService::Box> boxes;for(auto& s:stage)boxes.push_back({s.box,s.L});service=std::make_unique<cpu::MbService>(*pool,boxes,so);}
};
std::shared_ptr<CpuTier> pool_load(Runtime& rt,const Gguf& g){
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
    const size_t staging_bytes = admit && ho.inflight ? Migration::bytes_for(rt.plan.model) : 0;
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
    if (staging_bytes) {
        t->migration = std::make_unique<Migration>(rt.plan.model, MigrationCuda::allocate, MigrationCuda::release);
        std::fprintf(stderr, "ds41 pool: migration_staging_pinned_bytes=%zu\n", staging_bytes);
    }
    t->arena=fill_cold(combined,g,0,nodes);
    std::fprintf(stderr,"ds41 pool: %s\n",t->arena->describe().c_str());
    auto po=cpu::PoolOpts::from_env();po.caller_cpu=topo.node_cores(nodes[0])[0].cpus[0];
    if(!std::getenv("FNX_CPU_POOL_THREADS"))po.threads=std::max(1,int(topo.node_cores(nodes[0]).size())-1);
    po.max_rows=MAXT*TOPK;po.max_ent=std::min(NEXP,MAXT*TOPK);
    t->pool=std::make_unique<cpu::CpuPool>(*t->arena,po);t->so.cpu=po.caller_cpu;t->so.lim.assign(rt.plan.model.clamp_exp.begin(),rt.plan.model.clamp_exp.end());
    const auto ms=env_int("FNX_CPU_POOL_WAIT_MS",2000);if(ms<1||ms>2000)throw std::runtime_error("FNX_CPU_POOL_WAIT_MS: 1..2000");t->limit=ms*1000000ull;
    t->cards.resize(rt.plan.model.cards.size());
    t->stage.resize(rt.plan.model.stages.size());
    for(auto& s:t->stage){s.L={N,N,t->arena->parts(),std::min(NEXP,MAXT*TOPK),64};if(MAXT>cpu::MB_ROWS||!s.L.ok())throw std::runtime_error("ds41 pool: mailbox smaller than window");ck(cudaHostAlloc(&s.box,s.L.bytes(),cudaHostAllocPortable|cudaHostAllocMapped),"ds41 mailbox");std::memset(s.box,0,s.L.bytes());s.last.resize(NL*tier::L_N);}
    if (admit) {
        t->admission = std::make_unique<tier::Admission>(rt.plan.resident, ho);
        t->heat_sum.resize(migration_entries);
        t->heat_read.resize(migration_entries);
        t->swaps.reserve(std::min(NL, ho.inflight));
    }
    const auto timing = env_int("FNX_DS41_ADMISSION_TIMING", 0);
    if (timing != 0 && timing != 1) throw std::runtime_error("FNX_DS41_ADMISSION_TIMING: 0 or 1");
    t->timing = timing != 0;
    t->start();return t;
}
size_t pool_mailbox_bytes(const Runtime& rt){size_t bytes=0;if(rt.cpu_tier)for(const auto& s:rt.cpu_tier->stage)bytes+=s.L.bytes();return bytes;}
void pool_attach(CardBuf& b){auto& t=*b.runtime->cpu_tier;
    if (t.migration) {
        t.migration->require_healthy();
        Migration::check_card(t.rt.plan, b.logical, t.rt.loader->cards[b.logical]);
    }
    // New Engines restart the mailbox tags and hit counters. The model retains its placement and heat.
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
void pool_wait(CardBuf& b,int l,int T){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];if(s.lead!=&b)return;tier::CallDev c;c.box=s.gpu;c.L=s.L;c.ctl=b.ctl;c.call=l;c.layer=l;c.nent=b.ncpu;c.stats=s.stats;c.lstats=s.ls+l*tier::L_N;tier::k_tier_wait_add<<<tier::WAIT_BLOCKS,tier::WAIT_THREADS,0,b.st>>>(c,T,b.bo,N,b.err,t.limit);}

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
    for (auto& s : t.stage) std::memset(s.box, 0, s.L.bytes());
    t.start();
    t.last_service = {};
    ++t.trace_epoch;
    t.trace_begin = 0;
    t.last_trace = {};
}

std::string pool_stats(Runtime& rt, bool delta) {
    if (!rt.cpu_tier) return {};
    auto& t = *rt.cpu_tier;
    const bool tracing = t.so.trace_calls != 0;
    constexpr size_t layer_stats = NL * tier::L_N;
    std::ostringstream o, gpu;
    o << "ds41 cpu tier swaps=" << (t.admission ? t.admission->finished : 0) << std::fixed << std::setprecision(3);
    for (size_t stage = 0; stage < t.stage.size(); ++stage) {
        auto& s = t.stage[stage];
        if (!s.lead) continue;
        ck(cudaSetDevice(s.lead->dev), "pool stats device");
        std::vector<unsigned long long> v(layer_stats + (tracing ? tier::S_N : 0));
        ck(cudaMemcpy(v.data(), s.ls, v.size() * sizeof(v[0]), cudaMemcpyDeviceToHost), "pool stats");
        for (int l = 0; l < NL; ++l) {
            const auto at = l * tier::L_N;
            const auto rows = v[at + tier::L_CALLS] - (delta ? s.last[at + tier::L_CALLS] : 0);
            const auto cold = v[at + tier::L_COLD] - (delta ? s.last[at + tier::L_COLD] : 0);
            const auto ns = v[at + tier::L_WAIT_NS] - (delta ? s.last[at + tier::L_WAIT_NS] : 0);
            if (rows) o << " L" << l << " hit=" << (1. - double(cold) / (rows * TOPK)) * 100 << "% cpu_exposed_ms=" << ns / 1e6;
        }
        if (delta) std::copy_n(v.begin(), layer_stats, s.last.begin());
        if (tracing) {
            const auto count = [&](tier::Stat stat) { return v[layer_stats + stat] - (delta ? s.last_gpu[stat] : 0); };
            gpu << "\nds41_cpu_pool_gpu_v1 stage=" << stage << " calls=" << count(tier::S_CALLS)
                << " cold_picks=" << count(tier::S_COLD) << " pending=" << count(tier::S_WAITS)
                << " poll_ns=" << count(tier::S_WAIT_NS);
            if (delta) std::copy_n(v.begin() + layer_stats, tier::S_N, s.last_gpu.begin());
        }
    }
    if (t.timing) {
        if (t.service) {
            // The service accounts completed requests under its mutex, just after publishing each answer.
            const auto service = t.service->stats();
            const auto previous = delta ? t.last_service : cpu::MbService::Stats{};
            o << " cpu_service{requests=" << service.requests - previous.requests
              << ",busy_ms=" << (service.busy_us - previous.busy_us) / 1e3 << '}';
            if (delta) t.last_service = service;
        }
        for (size_t p = 0; p < t.ticks.size(); ++p) {
            const auto& now = t.ticks[p];
            const TickStats before = delta ? t.last_ticks[p] : TickStats{};
            const auto n = now.ticks - before.ticks, skipped = now.skipped - before.skipped;
            if (!n && !skipped) continue;
            const auto swaps = now.swaps - before.swaps;
            const double wall = now.wall - before.wall;
            const auto ms = [&](TickPart part) { return now.part[size_t(part)] - before.part[size_t(part)]; };
            const double sync = ms(TickPart::fence), read = ms(TickPart::heat_io), decide = ms(TickPart::policy);
            const double movement = ms(TickPart::gather) + ms(TickPart::d2h) + ms(TickPart::repack) +
                                    ms(TickPart::h2d) + ms(TickPart::writeback);
            const double publication = ms(TickPart::publish);
            o << " admission_" << phase_names[p] << "{ticks=" << n << ",skipped=" << skipped
              << ",rows=" << now.rows - before.rows << ",swaps=" << swaps << ",weight_bytes_each_way=" << swaps * EXPERT_BYTES
              << ",tick_ms=" << wall << ",sync_ms=" << sync << ",readback_ms=" << read << ",policy_ms=" << decide
              << ",move_ms=" << movement << ",alloc_gather_ms=" << ms(TickPart::gather) << ",d2h_ms=" << ms(TickPart::d2h)
              << ",repack_ms=" << ms(TickPart::repack) << ",h2d_ms=" << ms(TickPart::h2d) << ",ram_writeback_ms=" << ms(TickPart::writeback)
              << ",publish_ms=" << publication
              << ",other_ms=" << std::max(0.0, wall - sync - read - decide - movement - publication) << '}';
        }
        if (delta) t.last_ticks = t.ticks;
    }
    if (tracing && t.service) {
        const uint64_t begin = delta ? t.trace_begin : 0;
        const auto trace = t.service->trace_since(begin);
        o << '\n' << trace.report(t.trace_epoch, begin, delta ? t.last_trace : cpu::MbService::Stats{}) << gpu.str();
        if (delta) {
            t.trace_begin = trace.end;
            t.last_trace = trace.stats;
        }
    }
    return o.str();
}
}
