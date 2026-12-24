// Mistral 5 Nano's CPU expert tier (src/nano_tier.hpp says what it does and when it runs): the arena's fill, the pool, its
// mailbox and service, the calls' kernels (src/tier_kernels.cuh), heat admission's swaps between windows, the stats
// line, and prompts through windows.
//
// A swap (src/expert_tier.hpp's Admission picks it: expert `in`, cold, for `out`, resident, in one layer) runs in two
// steps, each flipped between windows so no window ever reads a half-filled copy or sends an expert the arena lacks:
//   1. in's card slices from the GGUF's mapping into each card's page-locked staging (the tier's worker thread), then
//      to a spare VRAM slot on each card's copy stream; once copied, in's table entries point at the slot (a tiny kernel
//      on each card's stream before the next launch) and the arena drops in (its slot is free now);
//   2. out's whole matrices into that arena slot (the worker, from the mapping); once filled, the arena takes out and its
//      table entries go null on every card: its VRAM slot is the next spare.
// The mapping as the source keeps this to host memory and PCIe writes; ds41, whose file is far bigger than the page
// cache, should write a demoted expert back from VRAM instead (each card its own FF slice), as the map's 7.3 says.
#include "nano_tier.hpp"

#include "cpu_pool.hpp"
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "expert_tier.hpp"
#include "gguf.hpp"
#include "numa_arena.hpp"
#include "tier_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace fnx {

// ---------------------------------------------------------------- settings
bool cpu_tier_on() {
    const long long v = env_int("FNX_CPU_POOL", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_CPU_POOL: 0 or 1, got " + std::to_string(v));
    return v == 1;
}

namespace {
bool tier_admit() {
    const long long v = env_int("FNX_TIER_ADMIT", 1);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_TIER_ADMIT: 0 or 1, got " + std::to_string(v));
    return v == 1;
}
}  // namespace

int tier_spares() { return cpu_tier_on() && tier_admit() ? tier::HeatOpts::from_env().inflight : 0; }

// ---------------------------------------------------------------- the load
void tier_card_slice(const Tensor& up, const Tensor& down, int e, int ff0, int ff1, uint8_t* dst) {
    const size_t urow = up.row_bytes(), drow = down.row_bytes();
    const size_t umat = (size_t) up.ne[1] * urow, dmat = (size_t) down.ne[1] * drow;
    const size_t gu = (size_t) (ff1 - ff0) * urow, dcols = (size_t) (ff1 - ff0) / 32 * 17;
    std::memcpy(dst, up.data + (size_t) e * umat + (size_t) ff0 * urow, gu);
    uint8_t* d = dst + gu;
    const uint8_t* s = down.data + (size_t) e * dmat + (size_t) ff0 / 32 * 17;
    for (int64_t r = 0; r < down.ne[1]; ++r) std::memcpy(d + (size_t) r * dcols, s + (size_t) r * drow, dcols);
}

namespace {
// the arena's parts: FNX_CPU_POOL_NODES=a,b,.. (a node may repeat), else every node the process may run on and take
// memory from, at most MB_MAX_PARTS
std::vector<int> tier_nodes() {
    const cpu::Topology t = cpu::topology();
    std::vector<int> v;
    if (const char* s = std::getenv("FNX_CPU_POOL_NODES")) {
        std::string tok;
        for (const char* p = s;; ++p) {
            if (*p == ',' || *p == '\0') {
                long long n = 0;
                if (!parse_whole(tok.c_str(), n) || n < 0) throw std::runtime_error(std::string("FNX_CPU_POOL_NODES: '") + s + "' is not a list of NUMA nodes");
                if (!t.has_node((int) n) || !t.mem_ok((int) n))
                    throw std::runtime_error("FNX_CPU_POOL_NODES: node " + std::to_string(n) + " has no CPU this process may run on, or its memory is not allowed");
                v.push_back((int) n);
                tok.clear();
                if (*p == '\0') break;
            } else {
                tok += *p;
            }
        }
        if (v.empty() || v.size() > (size_t) cpu::MB_MAX_PARTS) throw std::runtime_error("FNX_CPU_POOL_NODES: 1 to 4 parts");
        return v;
    }
    for (int n : t.nodes)
        if (t.mem_ok(n)) v.push_back(n);
    if (v.empty()) throw std::runtime_error("cpu tier: no NUMA node this process may both run on and take memory from");
    if (v.size() > (size_t) cpu::MB_MAX_PARTS) v.resize(cpu::MB_MAX_PARTS);
    return v;
}

std::string blk(int l, const char* t) { return "blk." + std::to_string(l) + "." + t; }
}  // namespace

std::shared_ptr<cpu::NumaArena> tier_arena(const Gguf& g, const std::vector<std::vector<char>>& res) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> slots((size_t) NL, 0);
    std::vector<std::vector<int>> cold((size_t) NL);
    for (int l = 0; l < NL; ++l) {
        if (!nano_moe(l)) continue;
        for (int e = 0; e < NEXP; ++e)
            if (!res[(size_t) l][(size_t) e]) cold[(size_t) l].push_back(e);
        slots[(size_t) l] = (int) cold[(size_t) l].size();
    }
    const cpu::ExpertShape s{LAT, FF, LAT, NEXP, false, cpu::Act::RELU2};
    auto A = std::make_shared<cpu::NumaArena>(s, tier_nodes(), slots);
    struct Item {
        int l, k;
        const uint8_t *up, *dn;
    };
    std::vector<Item> items;
    size_t bytes = 0;
    for (int l = 0; l < NL; ++l) {
        if (cold[(size_t) l].empty()) continue;
        const Tensor& tu = g.t(blk(l, "ffn_up_exps.weight"));
        const Tensor& td = g.t(blk(l, "ffn_down_exps.weight"));
        if (tu.type != T_MXFP4 || td.type != T_MXFP4 || tu.ne[0] != LAT || tu.ne[1] != FF || tu.ne[2] != NEXP || td.ne[0] != FF || td.ne[1] != LAT ||
            td.ne[2] != NEXP)
            throw std::runtime_error("cpu tier: block " + std::to_string(l) + "'s routed experts are not MXFP4 768 -> 4096 -> 768, 512 of them");
        const size_t um = (size_t) FF * tu.row_bytes(), dm = (size_t) LAT * td.row_bytes();
        for (int k = 0; k < (int) cold[(size_t) l].size(); ++k) {
            const int e = cold[(size_t) l][(size_t) k];
            A->set_slot(l, e, k);
            items.push_back({l, k, tu.data + (size_t) e * um, td.data + (size_t) e * dm});
            bytes += um + dm;
        }
    }
    const int nt = (int) std::clamp<long long>(env_int("FNX_CPU_POOL_FILL_THREADS", 8), 1, 64);
    std::atomic<size_t> next{0};
    std::vector<std::string> errs((size_t) nt);
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] {
            try {
                for (size_t j; (j = next.fetch_add(1)) < items.size();) A->fill(items[j].l, items[j].k, nullptr, items[j].up, items[j].dn);
            } catch (const std::exception& e) {
                errs[(size_t) i] = e.what();
                next.store(items.size());
            }
        });
    for (auto& x : th) x.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error("cpu tier: the arena's fill: " + e);
    std::fprintf(stderr, "nano: cpu tier: %zu cold experts (%.1f GiB) filled into the arena from the file in %.1f s: %s\n", items.size(),
                 bytes / (double) (1ull << 30), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), A->describe().c_str());
    return A;
}

// ---------------------------------------------------------------- the engine's tier
struct TierCard {
    int card = 0, dev = 0;
    cudaStream_t copy = nullptr;           // admission's copies into this card's spare slots
    std::vector<uint8_t*> stage;           // page-locked, a slot's bytes each: admission's staging
    char* pool = nullptr;                  // the card's expert slots (ExpertCache pool 0)
    // card 0
    std::vector<tier::CallDev> call;       // [NL]
    unsigned* cnt = nullptr;               // [NL * NEXP]: the window's picks (heat)
    int* nent = nullptr;                   // [NL]
    unsigned long long* stats = nullptr;   // [S_N]
    unsigned long long* lstats = nullptr;  // [NL * L_N]
    unsigned long long wait_ns = 0;
};

namespace {
constexpr int J_STAGE = 0, J_COPY = 1, J_FILL = 2;
}

struct NanoTier {
    Model& m;
    cpu::NumaArena& arena;
    std::vector<CardBuf*> cb;
    std::vector<std::unique_ptr<TierCard>> tc;
    std::unique_ptr<cpu::CpuPool> pool;
    std::unique_ptr<cpu::MbService> svc;
    cpu::SvcOpts so;
    cpu::MbLayout L{};
    void* box = nullptr;   // the mailbox (page-locked, mapped)
    int nmoe = 0;
    size_t sbytes = 0, gu = 0;
    std::vector<int> vslot;                // [NL * NEXP]: each expert's VRAM slot, -1 when cold (every card's the same)
    std::vector<const Tensor*> up_t, dn_t; // [NL]: the GGUF's expert tensors (the swaps' source)
    // heat admission
    std::unique_ptr<tier::Admission> adm;
    uint32_t* hcnt = nullptr;              // page-locked [NL * NEXP]: the picks copied at the last tick
    cudaEvent_t cnt_ev = nullptr;
    bool cnt_pending = false, copy_idle = false;
    struct Job {
        tier::Swap s;
        int state = J_STAGE, stage = -1, vin = -1, aslot = -1;
        std::atomic<int> ready{0};
        std::vector<cudaEvent_t> ev;
    };
    std::deque<std::unique_ptr<Job>> jobs;
    std::vector<int> free_stage, free_spare;
    std::vector<std::vector<cudaEvent_t>> ev_free;   // [card]: events of finished swaps, for the next
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job*> work;
    bool quit = false, down = false;
    std::atomic<bool> broken{false};
    // stats
    uint64_t windows = 0, last_windows = 0;
    std::vector<unsigned long long> last_st, last_lst;
    cpu::MbService::Stats last_svc{};
    uint64_t last_started = 0, last_finished = 0;
    std::string calib;

    NanoTier(Model& mm, const std::vector<CardBuf*>& cards);
    ~NanoTier() { shutdown(); }
    void shutdown();
    void run_worker();
    char* slot_addr(int c, int v) const { return tc[(size_t) c]->pool + (size_t) v * sbytes; }
    void flip(int l, int e, int v);   // expert e's table entries on every card: slot v, or null (v < 0)
    void tick();
    std::string line(bool since_last);
};

NanoTier::NanoTier(Model& mm, const std::vector<CardBuf*>& cards) : m(mm), arena(*mm.cold), cb(cards) {
    const ExpertCache& ec0 = m.cards[0].ec;
    if (ec0.n_pools != 1 || !ec0.pool[0] || ec0.host_gu) throw std::runtime_error("cpu tier: the cards' expert slots are not the tier's (src/model.cpp tier_cache)");
    sbytes = ec0.slot_bytes[0];
    gu = ec0.dn_off[0];
    vslot = m.cards[0].ec_slot0;
    for (int s = 0; s < ec0.n_slots; ++s)
        if (m.cards[0].ec_owner0[(size_t) s] < 0) free_spare.push_back(s);
    for (int l = 0; l < NL; ++l) {
        up_t.push_back(nano_moe(l) ? &m.g.t(blk(l, "ffn_up_exps.weight")) : nullptr);
        dn_t.push_back(nano_moe(l) ? &m.g.t(blk(l, "ffn_down_exps.weight")) : nullptr);
        nmoe += nano_moe(l);
    }
    // the pool: one part a node of the arena; by default a part's threads leave one core of its node to the engine's own
    // threads (part 0's count includes the service thread, pinned to its node's first core)
    cpu::PoolOpts po = cpu::PoolOpts::from_env();
    const cpu::Topology topo = cpu::topology();
    const std::vector<cpu::Core>& cores0 = topo.node_cores(arena.node(0));
    po.caller_cpu = cores0[0].cpus[0];
    if (!std::getenv("FNX_CPU_POOL_THREADS")) po.threads = std::max(1, (int) cores0.size() - 1);
    pool = std::make_unique<cpu::CpuPool>(arena, po);
    // calibration (WP3's calibrate) on the layer with the most cold slots: a call's fixed cost and an expert's by rows
    if (env_int("FNX_CPU_POOL_CALIB", 1) != 0) {
        int best = -1;
        for (int l = 0; l < NL; ++l)
            if (arena.slots(l) >= 32 && (best < 0 || arena.slots(l) > arena.slots(best))) best = l;
        if (best >= 0) {
            const cpu::Calib cal = cpu::calibrate(*pool, best, 16.0f);
            calib = cal.report();
            std::fprintf(stderr, "nano: cpu tier: calibration (block %d): %s\n", best, calib.c_str());
        }
    }
    // the mailbox: one slot a call of a window's 64, each with room for every pick of a full window as an entry
    L = cpu::MbLayout{LAT, LAT, arena.parts(), MAXT * TOPK, tier::CALLS};
    if (!L.ok() || L.q8_row() != q8_1_bytes(LAT) || L.q8_row() % 16 || LAT % 4 || MAXT * TOPK > tier::PUB_THREADS || MAXT > cpu::MB_ROWS)
        throw std::runtime_error("cpu tier: the mailbox's layout does not fit Nano's window");
    ck(cudaHostAlloc(&box, L.bytes(), cudaHostAllocPortable | cudaHostAllocMapped), "cpu tier: mailbox");
    std::memset(box, 0, L.bytes());
    void* dbox = nullptr;
    ck(cudaSetDevice(cb[0]->dev), "set");
    ck(cudaHostGetDevicePointer(&dbox, box, 0), "cpu tier: mailbox's device address");
    so.cpu = po.caller_cpu;
    so.lim = {16.0f};   // Nano's relu(16 tanh(x / 16))^2
    svc = std::make_unique<cpu::MbService>(*pool, std::vector<cpu::MbService::Box>{{box, L}}, so);
    const long long wait_ms = env_int("FNX_CPU_POOL_WAIT_MS", 1000);
    if (wait_ms < 1 || wait_ms > 2000) throw std::runtime_error("FNX_CPU_POOL_WAIT_MS: 1 to 2000 (the ring sums give up after ~2.6 s)");
    const bool admit = tier_admit();
    copy_idle = env_flag("FNX_TIER_COPY_IDLE");
    const int spares = (int) free_spare.size();
    for (int c = 0; c < NCARD; ++c) {
        auto t = std::make_unique<TierCard>();
        CardBuf& b = *cb[(size_t) c];
        t->card = c;
        t->dev = b.dev;
        t->pool = m.cards[(size_t) c].ec.pool[0];
        t->wait_ns = (unsigned long long) wait_ms * 1000000ull;
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaStreamCreateWithFlags(&t->copy, cudaStreamNonBlocking), "cpu tier: copy stream");
        own_stream(t->copy);
        for (int k = 0; k < spares; ++k) t->stage.push_back(halloc<uint8_t>(sbytes));
        if (c == 0) {
            t->cnt = dalloc<unsigned>((size_t) NL * NEXP);
            t->nent = dalloc<int>(NL);
            t->stats = dalloc<unsigned long long>(tier::S_N);
            t->lstats = dalloc<unsigned long long>((size_t) NL * tier::L_N);
            t->call.resize(NL);
            for (int l = 0; l < NL; ++l) {
                if (!nano_moe(l)) continue;
                tier::CallDev& d = t->call[(size_t) l];
                d.box = dbox;
                d.L = L;
                d.ctl = b.ctl;
                d.tab = m.cards[0].ec.ep_gu + (size_t) l * NEXP;
                d.call = l;
                d.layer = l;
                d.k = TOPK;
                d.cnt = admit ? t->cnt + (size_t) l * NEXP : nullptr;
                d.nent = t->nent + l;
                d.stats = t->stats;
                d.lstats = t->lstats + (size_t) l * tier::L_N;
            }
        }
        b.tier = t.get();
        tc.push_back(std::move(t));
    }
    for (int k = 0; k < spares; ++k) free_stage.push_back(k);
    ev_free.resize(NCARD);
    hcnt = halloc<uint32_t>((size_t) NL * NEXP);
    ck(cudaSetDevice(cb[0]->dev), "set");
    ck(cudaEventCreateWithFlags(&cnt_ev, cudaEventDisableTiming), "cpu tier: event");
    own_event(cnt_ev);
    if (admit && spares > 0) {
        tier::HeatOpts o = tier::HeatOpts::from_env();
        o.inflight = std::min(o.inflight, spares);
        adm = std::make_unique<tier::Admission>(m.resident, o);
        worker = std::thread([this] { run_worker(); });
    }
    last_st.assign(tier::S_N, 0);
    last_lst.assign((size_t) NL * tier::L_N, 0);
    size_t cold = 0;
    for (int l = 0; l < NL; ++l) cold += (size_t) arena.slots(l);
    std::fprintf(stderr, "nano: cpu tier on: %zu cold experts on %d part(s) (%s), %d pool thread(s) a part, mailbox %.1f MiB (%d slots), "
                         "wait limit %lld ms, admission %s (%d spare slot(s) a card)%s\n",
                 cold, arena.parts(), pool->describe().c_str(), pool->threads(0), L.bytes() / 1048576.0, L.slots, wait_ms,
                 adm ? "on" : "off", spares, copy_idle ? ", copies only between windows" : "");
}

void NanoTier::run_worker() {
    for (;;) {
        Job* j = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || !work.empty(); });
            if (quit) return;
            j = work.front();
            work.pop_front();
        }
        try {
            const int l = j->s.layer;
            if (j->state == J_STAGE) {   // step 1: in's card slices into each card's staging
                for (int c = 0; c < NCARD; ++c)
                    tier_card_slice(*up_t[(size_t) l], *dn_t[(size_t) l], j->s.in, m.cards[(size_t) c].ff0, m.cards[(size_t) c].ff1,
                                    tc[(size_t) c]->stage[(size_t) j->stage]);
            } else {                     // step 2: out's matrices into the arena slot in left
                const Tensor& tu = *up_t[(size_t) l];
                const Tensor& td = *dn_t[(size_t) l];
                arena.fill(l, j->aslot, nullptr, tu.data + (size_t) j->s.out * FF * tu.row_bytes(), td.data + (size_t) j->s.out * LAT * td.row_bytes());
            }
            j->ready.store(1, std::memory_order_release);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "nano: cpu tier: a swap failed (%s): admission stops\n", e.what());
            broken.store(true);
        }
    }
}

void NanoTier::flip(int l, int e, int v) {
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb[(size_t) c];
        const ExpertCache& ec = m.cards[(size_t) c].ec;
        const char* a = v < 0 ? nullptr : slot_addr(c, v);
        ck(cudaSetDevice(b.dev), "set");
        tier::k_tier_set2<<<1, 1, 0, b.st>>>(ec.ep_gu, ec.ep_dn, l * NEXP + e, a, a ? a + gu : nullptr);
        ck(cudaGetLastError(), "cpu tier: table flip");
    }
}

void NanoTier::tick() {
    ++windows;
    if (!adm || broken.load()) return;
    CardBuf& b0 = *cb[0];
    TierCard& t0 = *tc[0];
    const size_t nc = (size_t) NL * NEXP;
    // the heat: the picks copied at the last tick (a window that has finished since) in, this tick's copy out
    ck(cudaSetDevice(b0.dev), "set");
    if (cnt_pending && cudaEventQuery(cnt_ev) == cudaSuccess) {
        unsigned long long sum = 0;
        for (size_t i = 0; i < nc; ++i) sum += hcnt[i];
        adm->window(hcnt, (int) (sum / ((unsigned long long) TOPK * (unsigned) std::max(nmoe, 1))));
        cnt_pending = false;
    }
    if (!cnt_pending) {
        ck(cudaSetDevice(b0.dev), "set");
        ck(cudaMemcpyAsync(hcnt, t0.cnt, nc * sizeof(unsigned), cudaMemcpyDeviceToHost, b0.st), "cpu tier: picks");
        ck(cudaMemsetAsync(t0.cnt, 0, nc * sizeof(unsigned), b0.st), "cpu tier: picks");
        ck(cudaEventRecord(cnt_ev, b0.st), "cpu tier: picks");
        cnt_pending = true;
    }
    // the swaps in flight, a step each when theirs is done
    for (auto it = jobs.begin(); it != jobs.end();) {
        Job& j = **it;
        const int l = j.s.layer;
        if (j.state == J_STAGE && j.ready.load(std::memory_order_acquire)) {
            for (int c = 0; c < NCARD; ++c) {
                TierCard& t = *tc[(size_t) c];
                ck(cudaSetDevice(t.dev), "set");
                ck(cudaMemcpyAsync(slot_addr(c, j.vin), t.stage[(size_t) j.stage], sbytes, cudaMemcpyHostToDevice, t.copy), "cpu tier: swap copy");
                ck(cudaEventRecord(j.ev[(size_t) c], t.copy), "cpu tier: swap copy");
                if (copy_idle) ck(cudaStreamSynchronize(t.copy), "cpu tier: swap copy");
            }
            j.state = J_COPY;
        } else if (j.state == J_COPY) {
            bool done = true;
            for (int c = 0; c < NCARD && done; ++c) {
                ck(cudaSetDevice(tc[(size_t) c]->dev), "set");
                done = cudaEventQuery(j.ev[(size_t) c]) == cudaSuccess;
            }
            if (done) {   // step 1's flip: in reads its VRAM slot from the next window on; its arena slot is free
                flip(l, j.s.in, j.vin);
                vslot[(size_t) l * NEXP + j.s.in] = j.vin;
                j.aslot = arena.slot_of(l, j.s.in);
                arena.set_slot(l, j.s.in, -1);
                free_stage.push_back(j.stage);
                j.stage = -1;
                j.state = J_FILL;
                j.ready.store(0);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    work.push_back(&j);
                }
                cv.notify_one();
            }
        } else if (j.state == J_FILL && j.ready.load(std::memory_order_acquire)) {   // step 2's flip: out to the CPU
            arena.set_slot(l, j.s.out, j.aslot);
            flip(l, j.s.out, -1);
            free_spare.push_back(vslot[(size_t) l * NEXP + j.s.out]);
            vslot[(size_t) l * NEXP + j.s.out] = -1;
            adm->finish(j.s);
            for (int c = 0; c < NCARD; ++c) ev_free[(size_t) c].push_back(j.ev[(size_t) c]);
            it = jobs.erase(it);
            continue;
        }
        ++it;
    }
    // new swaps
    for (const tier::Swap& s : adm->tick()) {
        if (free_spare.empty() || free_stage.empty() || vslot[(size_t) s.layer * NEXP + s.out] < 0 || vslot[(size_t) s.layer * NEXP + s.in] >= 0) {
            adm->cancel(s);
            continue;
        }
        auto j = std::make_unique<Job>();
        j->s = s;
        j->vin = free_spare.back();
        free_spare.pop_back();
        j->stage = free_stage.back();
        free_stage.pop_back();
        for (int c = 0; c < NCARD; ++c) {
            cudaEvent_t e;
            if (!ev_free[(size_t) c].empty()) {
                e = ev_free[(size_t) c].back();
                ev_free[(size_t) c].pop_back();
            } else {
                ck(cudaSetDevice(cb[(size_t) c]->dev), "set");
                ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cpu tier: event");
                own_event(e);
            }
            j->ev.push_back(e);
        }
        Job* jp = j.get();
        jobs.push_back(std::move(j));
        {
            std::lock_guard<std::mutex> lk(mu);
            work.push_back(jp);
        }
        cv.notify_one();
    }
}

std::string NanoTier::line(bool since_last) {
    if (down) return {};
    std::vector<unsigned long long> st(tier::S_N), lst((size_t) NL * tier::L_N);
    CardBuf& b0 = *cb[0];
    TierCard& t0 = *tc[0];
    ck(cudaSetDevice(b0.dev), "set");
    ck(cudaMemcpyAsync(st.data(), t0.stats, st.size() * 8, cudaMemcpyDeviceToHost, b0.st), "cpu tier: stats");
    ck(cudaMemcpyAsync(lst.data(), t0.lstats, lst.size() * 8, cudaMemcpyDeviceToHost, b0.st), "cpu tier: stats");
    ck(cudaStreamSynchronize(b0.st), "cpu tier: stats");
    const cpu::MbService::Stats sv = svc ? svc->stats() : cpu::MbService::Stats{};
    std::vector<unsigned long long> d(st), dl(lst);
    uint64_t w = windows;
    cpu::MbService::Stats dsv = sv;
    uint64_t started = adm ? adm->started : 0, finished = adm ? adm->finished : 0;
    if (since_last) {
        for (size_t i = 0; i < d.size(); ++i) d[i] -= last_st[i];
        for (size_t i = 0; i < dl.size(); ++i) dl[i] -= last_lst[i];
        w -= last_windows;
        dsv.requests -= last_svc.requests, dsv.entries -= last_svc.entries, dsv.rows -= last_svc.rows, dsv.busy_us -= last_svc.busy_us;
        dsv.aborted -= last_svc.aborted;
        started -= last_started, finished -= last_finished;
        last_st = st, last_lst = lst, last_windows = windows, last_svc = sv;
        last_started = adm ? adm->started : 0, last_finished = adm ? adm->finished : 0;
    }
    d[tier::S_LAST_ERR] = st[tier::S_LAST_ERR];
    const double W = (double) std::max<uint64_t>(w, 1), picks = (double) std::max<unsigned long long>(d[tier::S_PICKS], 1);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "cpu tier: %llu windows, hit %.2f%% (%llu of %llu picks cold); %llu of %llu calls to the pool (%.1f experts, %.1f rows a call); "
                  "CPU-exposed %.3f ms a window (%llu waits); pool busy %.3f ms a window, slowest call %.2f ms; swaps %llu started, %llu done",
                  (unsigned long long) w, 100.0 * (1.0 - d[tier::S_COLD] / picks), d[tier::S_COLD], d[tier::S_PICKS], d[tier::S_PUBLISHED],
                  d[tier::S_CALLS], d[tier::S_PUBLISHED] ? (double) d[tier::S_ENTRIES] / d[tier::S_PUBLISHED] : 0.0,
                  d[tier::S_PUBLISHED] ? (double) d[tier::S_COLD] / d[tier::S_PUBLISHED] : 0.0, d[tier::S_WAIT_NS] / 1e6 / W, d[tier::S_WAITS],
                  dsv.busy_us / 1e3 / W, sv.max_us / 1e3, (unsigned long long) started, (unsigned long long) finished);
    std::string s = buf;
    if (dsv.aborted) s += "; " + std::to_string(dsv.aborted) + " refused";
    if (d[tier::S_LAST_ERR]) s += " (last refusal err " + std::to_string(d[tier::S_LAST_ERR]) + ")";
    s += "; exposed ms a window by block:";
    for (int l = 0; l < NL; ++l) {
        if (!nano_moe(l)) continue;
        // a window's blocks see the same rows, so a block's picks are the window's over the MoE blocks
        char b[48];
        const unsigned long long* x = &dl[(size_t) l * tier::L_N];
        const double bp = std::max(picks / std::max(nmoe, 1), 1.0);
        std::snprintf(b, sizeof b, " %d:%.3f/%.1f%%", l, x[tier::L_WAIT_NS] / 1e6 / W, 100.0 * (1.0 - x[tier::L_COLD] / bp));
        s += b;
    }
    s += " (ms exposed / hit)";
    return s;
}

void NanoTier::shutdown() {
    if (down) return;
    try {
        std::fprintf(stderr, "nano: %s\n", line(false).c_str());
    } catch (...) {
    }
    down = true;
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
    for (auto& t : tc)
        if (t->copy) {
            cudaSetDevice(t->dev);
            cudaStreamSynchronize(t->copy);
        }
    svc.reset();    // answers anything pending aborted, so no card is left waiting
    pool.reset();
    if (box) cudaFreeHost(box);
    box = nullptr;
    for (CardBuf* b : cb) b->tier = nullptr;
}

std::shared_ptr<NanoTier> tier_make(Model& m, const std::vector<CardBuf*>& cards) {
    auto t = std::make_shared<NanoTier>(m, cards);
    // before the cards' buffers it reads are released (the owned list runs newest first); a weak hold, as an engine
    // that fails to finish its construction drops the tier without running the list
    const std::weak_ptr<NanoTier> w = t;
    own([w] {
        if (const std::shared_ptr<NanoTier> p = w.lock()) p->shutdown();
    });
    return t;
}

void tier_publish(CardBuf& b, int l, int T) {
    TierCard& t = *b.tier;
    if (t.card != 0) return;
    tier::k_tier_publish<<<1, tier::PUB_THREADS, 0, b.st>>>(t.call[(size_t) l], b.topi, b.topw, T, (const uint8_t*) b.latq);
    ck(cudaGetLastError(), "cpu tier: publish");
}

void tier_wait(CardBuf& b, int l, int T) {
    TierCard& t = *b.tier;
    if (t.card != 0) return;
    tier::k_tier_wait_add<<<tier::WAIT_BLOCKS, tier::WAIT_THREADS, 0, b.st>>>(t.call[(size_t) l], T, b.bo + N, NANO_BO, b.err, t.wait_ns);
    ck(cudaGetLastError(), "cpu tier: wait");
}

void tier_tick(NanoTier& t) { t.tick(); }

void tier_restart(NanoTier& t) {
    if (!t.svc) return;
    t.svc.reset();
    std::memset(t.box, 0, t.L.bytes());
    t.svc = std::make_unique<cpu::MbService>(*t.pool, std::vector<cpu::MbService::Box>{{t.box, t.L}}, t.so);
    t.last_svc = cpu::MbService::Stats{};
}

std::string tier_stats(NanoTier& t, bool since_last) { return t.line(since_last); }

// ---------------------------------------------------------------- the Engine's members
std::string Engine::tier_line(bool since_last) { return tier_ ? tier_->line(since_last) : std::string(); }

// prompts through windows of MAXT rows, each committed, the draft block reading each window's rows as the prompt path's
// passes feed it (with the token after each row)
void Engine::tier_prefill(const std::vector<int>& tokens, int after) {
    const size_t nt = tokens.size();
    const int base = pos_;
    for (size_t i = 0; i < nt; i += MAXT) {
        const size_t e = std::min(nt, i + (size_t) MAXT);
        window(std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e));
        if (mtp_) {
            std::vector<int> next(tokens.begin() + (long) i + 1, tokens.begin() + (long) std::min(nt, e + 1));
            if (e == nt) next.push_back(after);
            std::vector<const float*> src;
            for (int c = 0; c < NCARD; ++c) src.push_back(cb_[(size_t) c]->hfin);
            draft_rows(src, (int) next.size(), next, (int) i + base);
        }
        if (on_prefill_chunk) on_prefill_chunk((int) e);
    }
}

}  // namespace fnx
