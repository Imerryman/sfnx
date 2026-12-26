// A long prompt in bulk (FNX_DS41_BULK_ROWS). A stage's thread takes a chunk through the stage's layers, one after another, while the
// other stage does the same with the chunk before; the host is in the loop once a layer, to see what the router picked and deal it out.
//
// The rows of a chunk are cut in as many parts as the stage has cards, and each card keeps its part's residual streams, the largest thing
// a row has (80 KB): what a layer does with a row alone (the hyper-connections, the router, the indexer's scores) runs on one card. What
// is split by matrix, the attention's heads and the experts' FF blocks, needs every row on every card: the layer's input goes round the
// ring as fp16 (10 KB a row), each card's share of the output comes back summed to the card that keeps the row.
#include "ds41_bulk.hpp"

#include "cpu_pool.hpp"
#include "ds41_bulk_flow.hpp"
#include "ds41_bulk_kernels.hpp"
#include "ds41_crew.hpp"
#include "ds41_iq.hpp"
#include "ds41_iq_prices.hpp"
#include "ds41_tier.hpp"
#include "ds41_tries.hpp"
#include "ds41_visits.hpp"
#include "engine_parts.hpp"
#include "env.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <future>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

namespace fnx::ds41 {
namespace {

constexpr int ATT_ROWS = 256;                 // queries an attention launch takes (240 KB each); the windows' kernel PART_ROWS, whose partial
constexpr int PART_ROWS = 64;                 // sums are 330 KB a row and card
constexpr int EG_ROWS = 256;                  // rows of an Engram projection (100 KB each)
constexpr int LAUNCH_PICKS = 2048;            // picks an expert launch takes: 20 KB of output each
constexpr int RAW = BULK_RAWS, RAW_EXPERTS = BULK_RAW_EXPERTS;   // buffers for experts copied once their picks are known, at most (bulk_raws), and how many one holds
constexpr size_t HALVES = size_t(16) << 20;   // a matrix as fp16, in slices of so many values
constexpr size_t WINDOW_X_BYTES = size_t(BULK_WINDOW_ROWS) * Q8_ROW;
constexpr size_t WINDOW_PACKED_BYTES = (WINDOW_X_BYTES + 255) / 256 * 256;
constexpr size_t WINDOW_WEIGHT_BYTES = HALVES * sizeof(uint16_t) - 2 * WINDOW_PACKED_BYTES;
static_assert(WINDOW_WEIGHT_BYTES >= size_t(RAW_EXPERTS) * 3 * (FFB / 4) * N * 17,
              "four copied MXFP4 experts fit beside the split activations on a four-card stage");
constexpr size_t BLOB = size_t(6) << 20;      // a layer's jobs and lists on a card
constexpr int EG_COLS_IN = 6144, RECORD = sizeof(ds41_attn::Compressed) + sizeof(ds41_attn::IndexKey);

struct Shape {
    int C = 0, G = 0, own = 0;      // a chunk's rows at most, the stage's cards, the rows a card keeps at most
    int groups = 0, ffs = 0;        // the card's share of a layer: output groups, FF values of the experts in VRAM
    int blocks = 0;                 // FF blocks of an expert copied from RAM: as many on every card, whatever the card's share in VRAM
    size_t copied = 0;              // the most that a card's part of one takes
    int stride = 0, tile = 0;       // index keys a query may see; queries scored in a launch
    int ring = 0;                   // rows of the chunk's own K/V rings
    int raws = 0;                   // buffers for experts from RAM, at most
    bool engram = false, taps = false;
};
// Card c's part of a copied expert of layer l: the FF blocks [c blocks, (c + 1) blocks)
iq::Slot copied_slot(const cpu::LayerKinds& k, int c, int blocks) { return iq::slot(k.gu, k.dn, c * blocks, (c + 1) * blocks, N, N); }
Shape shape_of(const BulkOption& o, const Plan& p, const CardPlan& c, const StagePlan& st, int context) {
    Shape q;
    q.C = o.rows, q.G = st.ncard, q.own = (o.rows + st.ncard - 1) / st.ncard;
    q.groups = c.g1 - c.g0, q.ffs = (c.fb1 - c.fb0) * 32, q.blocks = o.copy ? FFB / st.ncard : 0;
    q.stride = std::max(context, 16384), q.tile = std::clamp((8 << 20) / q.stride, 16, 256);
    q.ring = (o.rows + 511) / 256 * 256, q.raws = o.copy ? RAW : 0;
    for (int l = st.lo; q.blocks && l < st.hi; ++l)
        for (int k = 0; k < st.ncard; ++k) q.copied = std::max(q.copied, copied_slot(p.kinds_of(l), k, q.blocks).bytes);
    q.engram = st.lo == 0, q.taps = st.head;
    return q;
}

struct BulkCard {
    // through a chunk: of the rows it keeps
    float *R = nullptr, *mix = nullptr, *bo_own = nullptr, *x = nullptr;
    char* xq = nullptr;
    int* blocks = nullptr;
    // and of all of them
    uint16_t* x16 = nullptr;
    float* bo = nullptr;
    int* sel = nullptr;
    float* in[8] = {};                      // by hop of a sum: rows from the card before
    uint16_t* on_way[8] = {};               // and those for the next one
    ds41_attn::Window* win = nullptr;
    float *raw_a = nullptr, *raw_g = nullptr;
    ds41_attn::Row* at = nullptr;
    int* visible = nullptr;
    float* hc = nullptr;
    uint16_t* wh = nullptr;
    float *taps = nullptr, *tap = nullptr;
    DsSeedRow* seeds = nullptr;
    // the attention half's, then in the same room the experts', the Engram table's and the stage's last
    float *qr = nullptr, *kv = nullptr, *ca = nullptr, *cg = nullptr, *latent = nullptr, *key = nullptr, *iq = nullptr, *iw = nullptr, *score = nullptr, *bscore = nullptr;
    float *q = nullptr, *apart = nullptr, *att = nullptr, *z = nullptr;
    uint16_t *qr16 = nullptr, *lat16 = nullptr, *wq = nullptr, *wo = nullptr, *att16 = nullptr, *z16 = nullptr;
    int *entries = nullptr, *nblocks = nullptr;
    float *lg = nullptr, *topw = nullptr, *shgu = nullptr, *gu = nullptr, *part = nullptr;
    int* topi = nullptr;
    uint16_t *shh = nullptr, *h16 = nullptr;
    char *blob = nullptr, *raw[RAW] = {};
    int raws = 0;   // of raw[]
    float *ple = nullptr, *egkv = nullptr;
    uint16_t* ple16 = nullptr;
    char* records = nullptr;

    unsigned* err = nullptr;   // the read's own, cleared for each: the card's stays once it is set, and ends the engine
    fnx::DsLane lane;          // the lane read into (the engine makes others current beside it)
    cublasHandle_t blas = nullptr;
    cudaStream_t st = nullptr;                                     // the chunk's launches
    cudaStream_t up = nullptr, down = nullptr, lists = nullptr;    // experts from RAM; picks and rows to the host; the launches' lists
    cudaEvent_t passed[8] = {}, shared[8] = {};   // by hop: a sum's rows, an input's, have gone to the next card
    cudaEvent_t routed = nullptr, picked = nullptr, sent_x = nullptr, listed = nullptr, ready[RAW] = {}, unused[RAW] = {};
    cudaEvent_t kept[NL] = {};                    // by layer: the lane's rings and pages have the chunk's rows
    // Two chunks at once: the boundaries of both, one after another. Their kernel waits for all of its blocks on a barrier and one fills an
    // SM, so two of them side by side could each hold half the card and wait for the rest.
    cudaStream_t boundaries = nullptr;
    cudaEvent_t to_boundary = nullptr, from_boundary = nullptr;
};
size_t carve(BulkCard& k, const Shape& s, char* base) {
    Carve c{base};
    const size_t C = size_t(s.C), own = size_t(s.own), G = size_t(s.groups), P = LAUNCH_PICKS;
    k.R = c.take<float>(own * D), k.mix = c.take<float>(own * HC_MIX), k.bo_own = c.take<float>(own * N), k.x = c.take<float>(own * N);
    k.xq = c.take<char>(own * Q8_ROW), k.blocks = c.take<int>(own * ds41_attn::CAND);
    k.x16 = c.take<uint16_t>(C * N), k.bo = c.take<float>(C * N), k.sel = c.take<int>(C * ds41_attn::TOP);
    for (int h = 0; h + 1 < s.G; ++h) k.in[h] = c.take<float>(own * N), k.on_way[h] = c.take<uint16_t>(own * N);
    k.win = c.take<ds41_attn::Window>(size_t(s.ring)), k.raw_a = c.take<float>(size_t(s.ring) * 512), k.raw_g = c.take<float>(size_t(s.ring) * 512);
    k.at = c.take<ds41_attn::Row>(C), k.visible = c.take<int>(C);
    k.hc = c.take<float>(hc_scratch_floats(TMAX)), k.wh = c.take<uint16_t>(HALVES);
    k.blob = c.take<char>(BLOB);
    if (s.taps) k.taps = c.take<float>(size_t(BULK_TAPS) * DS_TAP_W), k.tap = c.take<float>(size_t(WIDE_PROMPT) * N), k.seeds = c.take<DsSeedRow>(BULK_TAPS);
    const size_t common = c.at;
    size_t end = common;
    const auto phase = [&](auto f) {
        Carve p{base, common};
        f(p);
        end = std::max(end, p.at);
    };
    phase([&](Carve& p) {
        const size_t tile = size_t(s.tile), A = ATT_ROWS;
        k.qr = p.take<float>(C * 1280), k.qr16 = p.take<uint16_t>(C * 1280), k.kv = p.take<float>(C * 512);
        k.ca = p.take<float>(C * 512), k.cg = p.take<float>(C * 512), k.latent = p.take<float>(C * 512), k.lat16 = p.take<uint16_t>(C * 512), k.key = p.take<float>(C * 128);
        k.iq = p.take<float>(own * 4096), k.iw = p.take<float>(own * 32);
        k.score = p.take<float>(tile * size_t(s.stride)), k.bscore = p.take<float>(tile * size_t(s.stride) / 8), k.entries = p.take<int>(tile * 16384), k.nblocks = p.take<int>(tile);
        k.wq = p.take<uint16_t>(G * 4096 * 1280), k.wo = p.take<uint16_t>(G * 1024 * 4096);
        k.q = p.take<float>(A * G * 4096), k.apart = p.take<float>(ds41_attn::part_floats(PART_ROWS, s.groups)), k.att = p.take<float>(A * G * 4096);
        k.att16 = p.take<uint16_t>(A * G * 4096), k.z = p.take<float>(A * G * 1024), k.z16 = p.take<uint16_t>(C * G * 1024);
    });
    const size_t attention = end;
    phase([&](Carve& p) {
        const size_t ff = size_t(std::max(s.ffs, s.blocks * 32)), raw = size_t(RAW_EXPERTS) * s.copied;
        k.lg = p.take<float>(own * NEXP), k.topi = p.take<int>(own * TOPK), k.topw = p.take<float>(own * TOPK);
        k.shgu = p.take<float>(C * 2 * size_t(s.ffs)), k.shh = p.take<uint16_t>(C * size_t(s.ffs));
        k.gu = p.take<float>(P * 2 * ff), k.h16 = p.take<uint16_t>(P * ff), k.part = p.take<float>(P * N);
        k.raws = s.raws ? bulk_raws(attention, (p.at + 255) / 256 * 256, raw) : 0;
        for (int i = 0; i < k.raws; ++i) k.raw[i] = p.take<char>(raw);
    });
    if (s.engram)
        phase([&](Carve& p) { k.ple = p.take<float>(own * EG_COLS_IN), k.ple16 = p.take<uint16_t>(own * EG_COLS_IN), k.egkv = p.take<float>(size_t(EG_ROWS) * 5 * N); });
    phase([&](Carve& p) { k.records = p.take<char>(C * RECORD); });
    return end;
}

cudaStream_t new_stream() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "ds41 bulk stream");
    own_stream(s);
    return s;
}
cudaEvent_t new_event(unsigned flags) {
    cudaEvent_t e = nullptr;
    ck(cudaEventCreateWithFlags(&e, flags), "ds41 bulk event");
    own_event(e);
    return e;
}
void record(cudaEvent_t e, cudaStream_t s) { ck(cudaEventRecord(e, s), "ds41 bulk event"); }
void after(cudaStream_t s, cudaEvent_t e) { ck(cudaStreamWaitEvent(s, e, 0), "ds41 bulk wait"); }
void copy(void* d, const void* s, size_t n, cudaMemcpyKind how, cudaStream_t st) { ck(cudaMemcpyAsync(d, s, n, how, st), "ds41 bulk copy"); }
// page-locked, on a node
float* node_floats(size_t n, int node) {
    cpu::AllocOpts o;
    o.hugetlb = false;
    auto mem = std::make_shared<cpu::NodeMem>(cpu::node_alloc(n * sizeof(float), node, o));
    ck(cudaHostRegister(mem->p, mem->bytes, cudaHostRegisterPortable), "ds41 bulk: the CPU's output rows");
    own([mem] {
        cudaHostUnregister(mem->p);
        cpu::node_free(*mem);
    });
    return static_cast<float*>(mem->p);
}

// A chunk on its way from one stage to the next, page-locked: stage 0's inputs, then what it leaves.
struct Hand {
    float *emb = nullptr, *ple = nullptr, *R = nullptr, *mix = nullptr;
    int *blocks = nullptr, *sel = nullptr;
    char* records = nullptr;
    std::vector<cudaEvent_t> sent, taken;   // by card: stage 0 has written it, stage 1 has read it
};

// FNX_DS41_BULK_PICKS=FILE: every layer's picks as they reach the host, for replaying placements: "PICK", the layer, its first row's position,
// how many rows, a bit for each expert in VRAM (48 bytes), then the picks [rows][6], 16 bits each. All that reached the host: also of a read that was thrown away afterwards, because a card flagged a window
// beside it. The Engine is done then, so such picks can only be the last ones of its run.
void log_picks(int l, int pos, int rows, const int* ex, const std::function<bool(int)>& in_vram) {
    static std::mutex m;
    static std::string open;   // (the setting can change between reads)
    static std::FILE* out = nullptr;
    std::lock_guard<std::mutex> lock(m);
    const char* path = std::getenv("FNX_DS41_BULK_PICKS");
    if (open != (path ? path : "")) {
        if (out) std::fclose(out);
        open = path ? path : "", out = path ? std::fopen(path, "ab") : nullptr;
        if (path && !out) throw std::runtime_error("FNX_DS41_BULK_PICKS: cannot write " + open);
    }
    if (!out) return;
    const int head[4] = {0x4b434950, l, pos, rows};
    unsigned char vram[NEXP / 8] = {};
    for (int e = 0; e < NEXP; ++e) vram[e / 8] |= (unsigned char) (in_vram(e) << e % 8);
    const std::vector<uint16_t> p(ex, ex + size_t(rows) * TOPK);
    if (std::fwrite(head, sizeof head, 1, out) != 1 || std::fwrite(vram, sizeof vram, 1, out) != 1 || std::fwrite(p.data(), 2, p.size(), out) != p.size() || std::fflush(out))
        throw std::runtime_error("FNX_DS41_BULK_PICKS: write failed");
}

struct BulkStage {
    Runtime& rt;
    const Plan& p;
    const StagePlan& sp;
    const Shape s;                      // the stage's first card's; groups and ffs differ by card
    const int G, shift;
    const PoolDirect pool;
    std::vector<CardBuf*> b;
    std::vector<BulkCard> k;
    std::vector<Shape> shapes;
    // page-locked
    int* topi = nullptr;
    float* topw = nullptr;
    char *xq = nullptr, *blob = nullptr;
    size_t blob_at = 0, blob_sent = 0;
    unsigned char* on = nullptr;
    std::vector<float*> out;            // by the pool's part: [rows][N]
    DsSeedRow* seeds = nullptr;
    cudaEvent_t seeds_sent = nullptr;   // the last chunk's have left there
    // the chunk, its first position, and of it the rows that are still on their way: C of them from pos0 on
    BulkChunk chunk;
    int first = 0, lane = 0;
    int C = 0, pos0 = 0;
    std::vector<int> lo_, own_;         // [card]: of these the ones it keeps
    struct Home {                       // a card's arrays by the chunk's row, or by the row it keeps, from the first on; in `k` from the first still in it
        float *R, *mix;
        uint16_t* x16;
        ds41_attn::Row* at;
        int *visible, *sel, *blocks;
    };
    std::vector<Home> home;
    bool seed = false;
    double cpu_share = 1;               // of the CPU pool's time that is this stage's while the chunk is in it
    BulkPicks picks;
    std::vector<uint32_t> all_picks;    // [NL * NEXP]: the read's so far
    bool ordered = false;
    size_t turn = 0;                    // copies of experts from RAM go round their buffers,
    int raws = RAW;                     // as many as every card has
    // where the time went (FNX_DS41_BULK_TIMING=1; 2: a line for every layer too), on the stage's first card and on the host
    int timing = 0;
    bool tensor_attention = true, sum32 = false;   // (FNX_DS41_BULK_ATTN=0: the windows' kernel)
    std::vector<cudaEvent_t> marks;
    std::vector<const char*> names;
    std::vector<int> mark_layer;
    struct Layer {
        int l = 0, rows = 0, vram = 0, copied = 0, cpu = 0, cpu_rows = 0;
        std::vector<std::pair<const char*, double>> host;   // ms, in the order it came to them
        void add(const char* what, double ms) {
            for (auto& [k, v] : host)
                if (!std::strcmp(k, what)) return void(v += ms);
            host.emplace_back(what, ms);
        }
    };
    std::vector<Layer> layers;
    std::chrono::steady_clock::time_point host_at;
    void host(const char* what) {   // the host's time since the last call
        if (!timing) return;
        const auto now = std::chrono::steady_clock::now();
        if (what && !layers.empty()) layers.back().add(what, std::chrono::duration<double, std::milli>(now - host_at).count());
        host_at = now;
    }
    struct Count {
        long copied = 0, cpu = 0, cpu_rows = 0, vram_picks = 0, copied_picks = 0;
        double cpu_ms = 0, wait_ms = 0, copied_bytes = 0;
    } tally;

    // The stage's gate (Bulk::gate), held while launching and given up wherever this waits for the cards or the CPU: a window's launch then falls
    // between two of the chunk's, the same two on every card.
    std::mutex* gate = nullptr;
    std::unique_lock<std::mutex> held;
    HoldBack* back = nullptr;   // Bulk::hold
    template <class F> void aside(F wait) {
        stamp('w');
        held.unlock();
        wait();
        back->pass();
        held.lock();
        stamp('r');
    }
    // For BusyLog: when the stage's first card came to its first launch of a chunk ('b') and passed the last ('e'), and to where it had nothing
    // more to do ('w') and went on ('r'). Read once the read is over.
    bool stamping = false;
    std::vector<cudaEvent_t> stamps;
    std::string stamped;
    void stamp(char what) {
        if (!stamping) return;
        ck(cudaSetDevice(b[0]->dev), "ds41 bulk device");
        if (stamped.size() == stamps.size()) stamps.push_back(new_event(cudaEventDefault));
        record(stamps[stamped.size()], k[0].st);
        stamped += what;
    }
    void stamps_to(BusyLog::Stage& log, const BusyClock& clock, int stage) {
        double begun = 0, on = 0;
        for (size_t i = 0; i < stamped.size(); ++i) {
            const double t = clock.when(stage, stamps[i]);
            const char what = stamped[i];
            if (what == 'b') begun = t;
            if (what == 'w' || what == 'e') log.works.push_back({on, t});
            if (what == 'e') log.reads.push_back({begun, t});
            on = t;
        }
        stamped.clear();
    }
    int piece = 0, quick = 0;           // BulkOption::beside, quick
    // FNX_DS41_BULK_UNPACK=1: a layer's dense matrices become fp16 in the layer before, while the cards have done its shared expert and wait for the host to deal out the picks (some
    // 0.4 ms in every layer of a short read), and not at their own layer's start. They lie behind the chunk's rows in bo and x16, which have room for the longest chunk: a short one
    // leaves enough for all of them, 4,096 rows leave none. The same numbers, the same launches of cuBLAS.
    bool unpack = false;
    struct Unpacked {
        const void* from;
        const uint16_t* at;
    };
    std::vector<std::vector<Unpacked>> unpacked;   // [card]: the next layer's
    BulkOption option;
    int copying = 1;
    void set(const BulkOption& o) {     // what may differ from one read to the next
        copying = o.copy, ordered = o.ordered, piece = o.beside, quick = o.quick;
        option = o;
        unpack = bulk_unpack_option();
        timing = int(env_int("FNX_DS41_BULK_TIMING", 0)), tensor_attention = env_int("FNX_DS41_BULK_ATTN", 1) != 0, sum32 = env_int("FNX_DS41_BULK_SUM32", 0) != 0;
    }
    std::function<const float*(int)> table_rows;   // the chunk's rows of an Engram table, once the host has them all (BulkFlow::table)
    void wait_for(cudaEvent_t e, const char* what) const {
        if (!(quick & 2) || C > BULK_WATCHED) return ck(cudaEventSynchronize(e), what);
        cudaError_t s;
        while ((s = cudaEventQuery(e)) == cudaErrorNotReady) __asm__ volatile("pause");
        ck(s, what);
    }
    // Two chunks on their way through the stage at once: called with a layer before the chunk's rows go into the lane's rings there, and once
    // they have.
    std::function<void(int)> before_rows, rows_in_place;

    // slot: which of the stage's chunks at once. The first has the engine's streams, the other its own, and the room behind the first's.
    BulkStage(Runtime& r, const BulkOption& o, const std::vector<CardBuf*>& all, int si, int slot)
        : rt(r), p(r.plan.model), sp(r.plan.model.stages[size_t(si)]), s(shape_of(o, r.plan.model, r.plan.model.cards[size_t(sp.card0)], sp, r.plan.context)), G(sp.ncard),
          // the draft's rows, a prompt's last, mostly on the card that feeds it
          shift(sp.head && r.plan.draft.enabled() ? (2 * sp.ncard - 1 - (r.plan.draft.tap_card - sp.card0)) % sp.ncard : 0), pool(pool_direct(r)),
          all_picks(size_t(NL) * NEXP) {
        set(o);
        for (int c = 0; c < G; ++c) {
            auto* q = all[size_t(sp.card0 + c)];
            b.push_back(q);
            shapes.push_back(shape_of(o, p, p.cards[size_t(q->logical)], sp, r.plan.context));
            k.emplace_back();
            auto& w = k.back();
            const size_t room = (carve(w, shapes.back(), nullptr) + 255) / 256 * 256;
            if (size_t(slot + 1) * room > q->bulk_bytes) throw std::runtime_error("FNX_DS41_BULK_ROWS: more than the Model was loaded with");
            carve(w, shapes.back(), q->bulk + size_t(slot) * room);
            if (s.raws) raws = std::min(raws, w.raws);
            home.push_back({w.R, w.mix, w.x16, w.at, w.visible, w.sel, w.blocks});
            ck(cudaSetDevice(q->dev), "ds41 bulk device");
            hc_prepare(w.hc);
            w.st = slot ? new_stream() : q->st;
            w.err = dalloc<unsigned>(1);
            w.up = new_stream(), w.down = new_stream(), w.lists = new_stream();
            for (int l = sp.lo; l < sp.hi; ++l) w.kept[l] = new_event(cudaEventDisableTiming);
            w.to_boundary = new_event(cudaEventDisableTiming), w.from_boundary = new_event(cudaEventDisableTiming);
            w.listed = new_event(cudaEventDisableTiming);
            for (int h = 0; h + 1 < G; ++h) w.passed[h] = new_event(cudaEventDisableTiming), w.shared[h] = new_event(cudaEventDisableTiming);
            w.routed = new_event(cudaEventDisableTiming);
            w.picked = new_event(cudaEventDisableTiming | cudaEventBlockingSync), w.sent_x = new_event(cudaEventDisableTiming | cudaEventBlockingSync);
            for (int i = 0; i < w.raws; ++i) w.ready[i] = new_event(cudaEventDisableTiming), w.unused[i] = new_event(cudaEventDisableTiming);
            if (cublasCreate(&w.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(w.blas, w.st) != CUBLAS_STATUS_SUCCESS ||
                cublasSetMathMode(w.blas, CUBLAS_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("ds41 bulk: a cuBLAS handle");
            fnx::own([h = w.blas, d = q->dev] {
                cudaSetDevice(d);
                cublasDestroy(h);
            });
        }
        const size_t rows = size_t(s.C);
        ck(cudaSetDevice(b[0]->dev), "ds41 bulk device");
        topi = halloc<int>(rows * TOPK), topw = halloc<float>(rows * TOPK), xq = halloc<char>(rows * Q8_ROW), on = halloc<unsigned char>(rows);
        blob = halloc<char>(BLOB);
        for (int q = 0; q < pool.arena->parts(); ++q) out.push_back(node_floats(rows * N, pool.arena->node(q)));
        if (s.taps) seeds = halloc<DsSeedRow>(BULK_TAPS);
        lo_.resize(size_t(G)), own_.resize(size_t(G));
        errand = std::make_unique<Errand>();
    }

    int part(int c) const { return (c + shift) % G; }
    int lo(int c) const { return lo_[size_t(c)]; }
    int own(int c) const { return own_[size_t(c)]; }   // (0 for some once the chunk has shed rows)
    // The chunk's last `rows` rows, an even part of them to every card.
    void begin(int rows) {
        C = rows, pos0 = first + chunk.rows - rows;
        for (int c = 0; c < G; ++c) {
            auto& w = k[size_t(c)];
            const auto& h = home[size_t(c)];
            w.R = h.R, w.mix = h.mix, w.x16 = h.x16, w.at = h.at, w.visible = h.visible, w.sel = h.sel, w.blocks = h.blocks;
            lo_[size_t(c)] = bulk_lo(C, G, part(c)), own_[size_t(c)] = bulk_lo(C, G, part(c) + 1) - lo_[size_t(c)];
        }
        unpacked.assign(size_t(G), {});   // (the last chunk's may lie where this one's rows go)
    }
    // It goes on with its last `rows`: every row stays with the card that has it.
    void shed(int rows) {
        const int d = C - rows;
        if (!d) return;
        C = rows, pos0 += d;
        for (int c = 0; c < G; ++c) {
            auto& w = k[size_t(c)];
            const int from = std::max(0, lo(c) - d), to = std::max(0, lo(c) + own(c) - d), gone = own(c) - (to - from);
            lo_[size_t(c)] = from, own_[size_t(c)] = to - from;
            w.R += size_t(gone) * D, w.mix += size_t(gone) * HC_MIX, w.blocks += size_t(gone) * ds41_attn::CAND;
            w.x16 += size_t(d) * N, w.at += d, w.visible += d, w.sel += size_t(d) * ds41_attn::TOP;
        }
    }
    std::unique_ptr<Errand> errand;     // a layer's experts on the CPU
    template <class F> void each(F f) {
        for (int c = 0; c < G; ++c) {
            ck(cudaSetDevice(b[size_t(c)]->dev), "ds41 bulk device");
            f(c, *b[size_t(c)], k[size_t(c)]);
        }
    }
    BulkCard& before(int c) { return k[size_t((c + G - 1) % G)]; }
    void mark(const char* what) {
        if (!timing) return;
        ck(cudaSetDevice(b[0]->dev), "ds41 bulk device");
        if (names.size() == marks.size()) marks.push_back(new_event(cudaEventDefault));
        record(marks[names.size()], k[0].st);
        names.push_back(what), mark_layer.push_back(layers.empty() ? -1 : layers.back().l);
    }

    // ---- between the cards
    // Part p's rows of bo from every card to the card that keeps them, each card on the way adding its own: hop h of card c carries the
    // rows of the card h + 1 places behind it.
    // As fp16: a sum's rows take half the links' time, and copies of experts want the same links. (FNX_DS41_BULK_SUM32=1: as fp32.)
    void sum() {
        if (!sum32) {
            for (int h = 0; h + 1 < G; ++h)
                each([&](int c, CardBuf& q, BulkCard& w) {
                    const int to = (c + 1) % G, owner = (c - 1 - h + 2 * G) % G;
                    const size_t n = size_t(own(owner)) * N;
                    if (h) after(w.st, before(c).passed[h - 1]);
                    if (n) {
                        bulk::add_f16(w.on_way[h], w.bo + size_t(lo(owner)) * N, h ? reinterpret_cast<const uint16_t*>(w.in[h - 1]) : nullptr, n, w.err, w.st);
                        ck(cudaMemcpyPeerAsync(k[size_t(to)].in[h], b[size_t(to)]->dev, w.on_way[h], q.dev, n * sizeof(uint16_t), w.st), "ds41 bulk sum");
                    }
                    record(w.passed[h], w.st);
                });
            each([&](int c, CardBuf& q, BulkCard& w) {
                after(w.st, before(c).passed[G - 2]);
                if (own(c)) bulk::add_to(w.bo_own, w.bo + size_t(lo(c)) * N, reinterpret_cast<const uint16_t*>(w.in[G - 2]), size_t(own(c)) * N, w.st);
            });
            return;
        }
        for (int h = 0; h + 1 < G; ++h)
            each([&](int c, CardBuf& q, BulkCard& w) {
                const int to = (c + 1) % G, owner = (c - 1 - h + 2 * G) % G;
                float* rows = w.bo + size_t(lo(owner)) * N;
                const size_t n = size_t(own(owner)) * N;
                if (h) after(w.st, before(c).passed[h - 1]);
                if (h && n) bulk::add(rows, rows, w.in[h - 1], n, w.st);
                if (n) ck(cudaMemcpyPeerAsync(k[size_t(to)].in[h], b[size_t(to)]->dev, rows, q.dev, n * sizeof(float), w.st), "ds41 bulk sum");
                record(w.passed[h], w.st);
            });
        each([&](int c, CardBuf& q, BulkCard& w) {
            after(w.st, before(c).passed[G - 2]);
            if (own(c)) bulk::add(w.bo_own, w.bo + size_t(lo(c)) * N, w.in[G - 2], size_t(own(c)) * N, w.st);
        });
    }
    // Every card's part of an array of the chunk's rows to all the others.
    template <class Of> void share(Of rows, size_t bytes) {
        for (int h = 0; h + 1 < G; ++h)
            each([&](int c, CardBuf& q, BulkCard& w) {
                const int to = (c + 1) % G, owner = (c - h + G) % G;
                if (h) after(w.st, before(c).shared[h - 1]);
                const size_t at = size_t(lo(owner)) * bytes;
                if (own(owner)) ck(cudaMemcpyPeerAsync(rows(k[size_t(to)]) + at, b[size_t(to)]->dev, rows(w) + at, q.dev, size_t(own(owner)) * bytes, w.st), "ds41 bulk share");
                record(w.shared[h], w.st);
            });
        each([&](int c, CardBuf&, BulkCard& w) { after(w.st, before(c).shared[G - 2]); });
    }

    // ---- a layer's pieces
    void project(CardBuf& q, BulkCard& w, const std::string& name, const uint16_t* x, int T, float* y, int rows = 0) {
        const auto& t = weight(q, name);
        const int cols = t.slice.cols, all = rows ? rows : t.slice.rows, step = int(HALVES / size_t(cols) / 128 * 128);
        const uint16_t* made = made_of(w, qweight(t));
        for (int r = 0; r < all; r += step) {
            const int n = std::min(step, all - r);
            if (!made) bulk::q8_f16(qweight(t), cols, r, n, w.wh, w.st);
            bulk::gemm(w.blas, made ? made + size_t(r) * size_t(cols) : w.wh, n, cols, x, cols, T, y + r, all);
        }
    }
    const uint16_t* made_of(const BulkCard& w, const Q8S& from) const {   // null: not yet
        for (const auto& u : unpacked[size_t(&w - k.data())])
            if (u.from == from.q) return u.at;
        return nullptr;
    }
    // Layer l's matrices in the order they are used, behind everything queued so far. (An Engram table's own, 157 million values, would not fit.)
    void unpack_ahead(int l) {
        unpacked.assign(size_t(G), {});
        if (!unpack || l >= sp.hi) return;
        const auto& bl = p.blocks[size_t(l)];
        const std::string base = "blk." + std::to_string(l) + ".";
        const bool whole = chunk.kept(l + 1) != 0;   // (else only its window and compressed rows are made)
        each([&](int c, CardBuf& q, BulkCard& w) {
            struct One {
                const char* name;
                int rows;   // 0: the tensor's
            };
            std::vector<One> all{{"attn_kv.weight", 0}};
            if (bl.kv_own) {
                all.push_back({"attn_compressor_kv.weight", 0});
                if (bl.ratio == 2) all.push_back({"attn_compressor_gate.weight", 0});
                all.push_back({"indexer.attn_k.weight", 0});
            }
            if (whole) {
                const int groups = shapes[size_t(c)].groups;
                all.push_back({"attn_q_a.weight", 0});
                if (bl.idx_own) all.push_back({"indexer.attn_q_b.weight", 0}), all.push_back({"indexer.proj.weight", 0});
                all.push_back({"attn_q_b.weight", groups * 4096}), all.push_back({"attn_output_a.weight", groups * 1024}), all.push_back({"attn_output_b.weight", 0});
                all.push_back({"ffn_gate_shexp.weight", 2 * shapes[size_t(c)].ffs}), all.push_back({"ffn_down_shexp.weight", 0});
            }
            std::vector<size_t> values;
            for (const auto& one : all) {
                const auto& t = weight(q, base + one.name);
                values.push_back(size_t(t.slice.cols) * size_t(one.rows ? one.rows : t.slice.rows));
            }
            const size_t used = size_t(chunk.rows) * N, most = size_t(s.C) * N;
            uint16_t* const free_[2] = {reinterpret_cast<uint16_t*>(w.bo + used), home[size_t(c)].x16 + used};
            const auto at = bulk_places({2 * (most - used), most - used}, values);
            for (size_t i = 0; i < all.size(); ++i) {
                if (at[i].first < 0) continue;
                const auto& t = weight(q, base + all[i].name);
                uint16_t* to = free_[at[i].first] + at[i].second;
                bulk::q8_f16(qweight(t), t.slice.cols, 0, int(values[i] / size_t(t.slice.cols)), to, w.st);
                unpacked[size_t(c)].push_back({qweight(t).q, to});
            }
        });
        mark("ahead");
    }
    template <class F> void on_boundaries(BulkCard& w, F f) {   // f(stream)
        if (!w.boundaries) return f(w.st);
        record(w.to_boundary, w.st), after(w.boundaries, w.to_boundary);
        f(w.boundaries);
        record(w.from_boundary, w.boundaries), after(w.st, w.from_boundary);
    }
    void boundary(int c, const std::string& base, const char* kind, bool pending, int l) {
        auto& q = *b[size_t(c)];
        auto& w = k[size_t(c)];
        const bool ffn = kind[0] == 'f';
        const auto at = [&](int t, int T, float* tap, cudaStream_t st) {
            hc_boundary(w.R + size_t(t) * D, w.mix + size_t(t) * HC_MIX, {pending ? w.bo_own + size_t(t) * N : nullptr, N}, mixw(q, base, kind),
                        {fweight(q, base + kind + "_norm.weight"), w.x + size_t(t) * N, ffn ? w.xq + size_t(t) * Q8_ROW : nullptr, nullptr, nullptr}, tap, w.hc, w.err, T,
                        p.eps, p.hc_eps, st);
        };
        const int n = own(c), from = !ffn && seed && l >= DS_TARGET0 ? std::clamp(C - tapped() - lo(c), 0, n) : n;
        if (!n) return;
        if (from) on_boundaries(w, [&](cudaStream_t st) {
            for (int t = 0; t < from; t += TMAX) at(t, std::min(TMAX, from - t), nullptr, st);
        });
        for (int t = from; t < n; t += WIDE_PROMPT) {
            const int T = std::min(WIDE_PROMPT, n - t);
            at(t, T, w.tap, w.st);   // (the last stage's: one chunk at a time)
            ck(cudaMemcpy2DAsync(w.taps + size_t(lo(c) + t - (C - tapped())) * DS_TAP_W + (l - DS_TARGET0) * N, DS_TAP_W * 4, w.tap, N * 4, N * 4, size_t(T), cudaMemcpyDeviceToDevice, w.st),
               "ds41 bulk taps");
        }
        bulk::to_f16(w.x, N, N, n, w.x16 + size_t(lo(c)) * N, w.err, w.st);
    }
    void engram(int l, const std::string& base, bool pending) {
        const int table = p.blocks[size_t(l)].engram;
        const float* ple = nullptr;
        host("launch");
        aside([&] { ple = table_rows(table); });
        host("engram rows");
        each([&](int c, CardBuf& q, BulkCard& w) {
            const int n = own(c);
            bulk::fetch(w.ple, ple + (size_t(lo(c)) * 2 + size_t(table)) * EG_COLS_IN, EG_COLS_IN * 4, w.st, n, 2 * EG_COLS_IN * 4);
            bulk::to_f16(w.ple, EG_COLS_IN, EG_COLS_IN, n, w.ple16, w.err, w.st);
            for (int t = 0; t < n; t += EG_ROWS) {
                const int T = std::min(EG_ROWS, n - t);
                project(q, w, base + "engram_kv.weight", w.ple16 + size_t(t) * EG_COLS_IN, T, w.egkv);
                for (int u = 0; u < T; u += TMAX) {
                    const size_t r = size_t(t + u);
                    engram_gate(w.R + r * D, w.mix + r * HC_MIX, {pending ? w.bo_own + r * N : nullptr, N}, w.egkv + size_t(u) * 5 * N, 5 * N,
                                fweight(q, base + "engram_gate.weight"), std::min(TMAX, T - u), p.eps, w.st);
                }
            }
        });
        mark("engram");
    }
    // The rows' picks of compressed rows, each card for the rows it keeps, then everybody's.
    void index(int l, const std::string& base) {
        const auto& bl = p.blocks[size_t(l)];
        each([&](int c, CardBuf& q, BulkCard& w) {
            const int r0 = lo(c), n = own(c);
            if (!n) return;
            project(q, w, base + "indexer.attn_q_b.weight", w.qr16 + size_t(r0) * 1280, n, w.iq);
            ds41_attn::rope(w.iq, w.at + r0, 128, 32, n, true, false, w.st);
            ds41_attn::round(w.iq, 4096, n, ds41_attn::Grid::IndexFP4, w.st);
            project(q, w, base + "indexer.proj.weight", w.x16 + size_t(r0) * N, n, w.iw);
            bulk::scale(w.iw, size_t(n) * 32, 1.f / 64, w.st);
            const int seen = (pos0 + C) / bl.ratio, stride = bl.cand_use ? ds41_attn::CAND * 8 : std::min(s.stride, (seen + 255) / 256 * 256);
            for (int t = 0; t < n; t += s.tile) {
                const int T = std::min(s.tile, n - t);
                const auto* at = w.at + r0 + t;
                int* blocks = w.blocks + size_t(t) * ds41_attn::CAND;
                if (bl.cand_use) ds41_attn::candidate_expand(blocks, at, w.entries, w.nblocks, T, w.st, rt.score_grid);
                ds41_attn::index_scores(w.iq + size_t(t) * 4096, w.iw + size_t(t) * 32, at, bl.ratio, bl.cand_use ? w.entries : nullptr, bl.cand_use ? w.nblocks : nullptr,
                                        w.score, stride, T, w.st, rt.index_warp, rt.score_grid);
                ds41_attn::top(w.score, bl.cand_use ? w.entries : nullptr, bl.cand_use ? w.nblocks : w.visible + r0 + t, stride, ds41_attn::TOP,
                               w.sel + size_t(r0 + t) * ds41_attn::TOP, T, w.st, rt.index_prefix, bl.cand_use ? nullptr : w.entries);
                if (bl.cand_src) {
                    ds41_attn::candidate_scores(w.score, at, w.bscore, w.nblocks, stride, stride / 8, T, w.st);
                    ds41_attn::top(w.bscore, nullptr, w.nblocks, stride / 8, ds41_attn::CAND, blocks, T, w.st, rt.index_prefix, w.entries);
                }
            }
        });
        share([](BulkCard& w) { return reinterpret_cast<char*>(w.sel); }, ds41_attn::TOP * sizeof(int));
        mark("index");
    }
    // false: what later rows read of the layer is made (its window and compressed rows, their keys), and nobody wants more of the chunk
    bool attention(int l) {
        const auto& bl = p.blocks[size_t(l)];
        const std::string base = "blk." + std::to_string(l) + ".";
        const bool pending = l > sp.lo;
        if (bl.engram >= 0) engram(l, base, pending);
        each([&](int c, CardBuf&, BulkCard&) { boundary(c, base, "attn", pending && bl.engram < 0, l); });
        mark("streams");
        share([](BulkCard& w) { return reinterpret_cast<char*>(w.x16); }, N * sizeof(uint16_t));
        mark("share");
        if (before_rows) host("launch"), before_rows(l), host("the chunk before");
        const int last = std::min(C, 256), row = sizeof(ds41_attn::Window);
        each([&](int, CardBuf& q, BulkCard& w) {
            const auto st = w.st;
            const auto& lane_ = w.lane;
            bulk::rows_of(w.at, w.visible, {w.win, w.raw_a, w.raw_g, bl.kv_src >= 0 ? lane_.pages[bl.kv_src] : nullptr, bl.kv_src >= 0 ? lane_.keys[bl.kv_src] : nullptr}, pos0,
                          bl.ratio, C, st);
            // the window reaches 127 rows back: the lane's ring has them
            if (const int back = std::min(pos0, 128)) bulk::ring_move(lane_.window[l], 256, w.win, s.ring, pos0 - back, back, row, st);
            project(q, w, base + "attn_kv.weight", w.x16, C, w.kv);
            ds41_attn::rms(w.kv, fweight(q, base + "attn_kv_a_norm.weight"), 512, C, p.eps, st);
            ds41_attn::window_store(w.kv, w.at, s.ring, C, bl.ratio != 0, st);
            bulk::ring_move(w.win, s.ring, lane_.window[l], 256, pos0 + C - last, last, row, st);
            if (!bl.kv_own) return;
            const bool pairs = bl.ratio == 2;
            project(q, w, base + "attn_compressor_kv.weight", w.x16, C, w.ca);
            if (pairs) project(q, w, base + "attn_compressor_gate.weight", w.x16, C, w.cg);
            if (pairs && pos0) bulk::ring_move(lane_.raw_a[l], 256, w.raw_a, s.ring, pos0 - 1, 1, 2048, st), bulk::ring_move(lane_.raw_g[l], 256, w.raw_g, s.ring, pos0 - 1, 1, 2048, st);
            ds41_attn::compress(w.ca, pairs ? w.cg : nullptr, fweight(q, base + "attn_compressor_norm.weight"), w.latent, w.at, s.ring, bl.ratio, C, st);
            bulk::ring_move(w.raw_a, s.ring, lane_.raw_a[l], 256, pos0 + C - last, last, 2048, st);
            if (pairs) bulk::ring_move(w.raw_g, s.ring, lane_.raw_g[l], 256, pos0 + C - last, last, 2048, st);
            bulk::to_f16(w.latent, 512, 512, C, w.lat16, w.err, st);
            project(q, w, base + "indexer.attn_k.weight", w.lat16, C, w.key);
            ds41_attn::rms(w.key, fweight(q, base + "indexer.k_norm.weight"), 128, C, p.eps, st);
            ds41_attn::key_store(w.key, w.at, bl.ratio, C, st);
            ds41_attn::compressed_store(w.latent, w.at, bl.ratio, C, st);
        });
        if (rows_in_place) rows_in_place(l);
        mark("rows");
        if (!chunk.kept(l + 1)) return false;
        shed(chunk.kept(l + 1));
        each([&](int, CardBuf& q, BulkCard& w) {
            project(q, w, base + "attn_q_a.weight", w.x16, C, w.qr);
            ds41_attn::rms(w.qr, fweight(q, base + "attn_q_a_norm.weight"), 1280, C, p.eps, w.st);
            bulk::to_f16(w.qr, 1280, 1280, C, w.qr16, w.err, w.st);
        });
        if (bl.idx_own) index(l, base);
        each([&](int c, CardBuf& q, BulkCard& w) {
            const auto st = w.st;
            const int gr = shapes[size_t(c)].groups, Q = gr * 4096, Z = gr * 1024;
            const auto qb = qweight(weight(q, base + "attn_q_b.weight")), oa = qweight(weight(q, base + "attn_output_a.weight"));
            const uint16_t *wq = made_of(w, qb), *wo = made_of(w, oa);
            if (!wq) bulk::q8_f16(qb, 1280, 0, Q, w.wq, st), wq = w.wq;
            if (!wo) bulk::q8_f16(oa, 4096, 0, Z, w.wo, st), wo = w.wo;
            const float* sinks = fweight(q, base + "attn_sinks.weight") + p.cards[size_t(q.logical)].g0 * 8;
            const int most = tensor_attention ? ATT_ROWS : PART_ROWS;
            for (int t = 0; t < C; t += most) {
                const int T = std::min(most, C - t);
                const auto* at = w.at + t;
                bulk::gemm(w.blas, wq, Q, 1280, w.qr16 + size_t(t) * 1280, 1280, T, w.q, Q);
                ds41_attn::rope(w.q, at, 512, gr * 8, T, bl.ratio != 0, false, st);
                const int* picked = bl.ratio ? w.sel + size_t(t) * ds41_attn::TOP : nullptr;
                if (tensor_attention) ds41_attn::attention_many(w.q, sinks, at, s.ring, bl.ratio, picked, w.att, gr * 8, T, st, C);
                else ds41_attn::attention(w.q, sinks, at, s.ring, bl.ratio, picked, w.apart, w.att, gr, T, st, rt.attn_tree);
                ds41_attn::output_input(w.att, at, gr, T, bl.ratio != 0, st);
                bulk::to_f16(w.att, Q, Q, T, w.att16, w.err, st);
                for (int g = 0; g < gr; ++g) bulk::gemm(w.blas, wo + size_t(g) * 1024 * 4096, 1024, 4096, w.att16 + g * 4096, Q, T, w.z + g * 1024, Z);
                bulk::to_f16(w.z, Z, Z, T, w.z16 + size_t(t) * Z, w.err, st);
            }
            project(q, w, base + "attn_output_b.weight", w.z16, C, w.bo);
        });
        mark("attention");
        sum();
        mark("sum");
        return true;
    }

    // A launch of experts on every card: where the weights are and how wide a card's share is differ by card, the jobs do not. Their lists
    // are packed for all of a layer's launches together and fetched on a stream of their own: in line with the copies of experts, every
    // launch waited milliseconds for its own.
    struct Packed {
        size_t count, gu, dn, w, row, at, item;
        size_t window_jobs, window_count;
        int picks, rows, long_picks, window_n, window_width;
        int longs, middle, shorts;   // of the jobs, in this order: those that k_moe_mma has, of 9 to 16 rows and of up to 8 (FNX_DS41_SHORT_JOBS; else all are longs)
    };
    template <class Count>
    Packed pack(BulkLaunch j, const cpu::LayerKinds& kinds, int limit, Count expert_rows) {
        const auto window = bulk_window_jobs(j, limit, expert_rows);
        const size_t jobs = j.gu.size() * sizeof(BigJob), P = size_t(j.picks());
        const BulkSizes sizes = tried(TRY_SHORT_JOBS) && rt.mx_split ? bulk_by_size(j, kinds) : BulkSizes{int(j.gu.size()), 0, 0};
        const int count = sizes.longs;
        const auto put = [&](const void* from, size_t bytes) {
            const size_t o = blob_at;
            blob_at = (blob_at + bytes + 255) / 256 * 256;
            if (blob_at > BLOB) throw std::logic_error("ds41 bulk: a layer's lists outgrow their room");
            if (bytes) std::memcpy(blob + o, from, bytes);
            return o;
        };
        Packed k{};
        k.longs = sizes.longs, k.middle = sizes.middle, k.shorts = sizes.shorts, k.picks = int(P), k.rows = int(j.row.size());
        k.window_n = int(window.jobs.size()), k.window_width = window.width;
        k.long_picks = k.window_n ? window.long_picks : k.picks;
        if (k.window_n) {
            k.window_count = put(&k.window_n, sizeof(int));
            k.window_jobs = put(window.jobs.data(), window.jobs.size() * sizeof(Job));
        }
        k.count = put(&count, 4), k.gu = put(j.gu.data(), jobs), k.dn = put(j.dn.data(), jobs), k.w = put(j.w.data(), P * 4);
        k.row = put(j.row.data(), j.row.size() * 4), k.at = put(j.at.data(), j.at.size() * 4), k.item = put(j.item.data(), P * 4);
        return k;
    }
    void send_lists() {
        if (blob_at == blob_sent) return;
        each([&](int, CardBuf& q, BulkCard& w) {
            bulk::fetch(w.blob + blob_sent, blob + blob_sent, blob_at - blob_sent, w.lists);
            record(w.listed, w.lists);
            after(w.st, w.listed);
        });
        blob_sent = blob_at;
    }
    // wh is the projection's unpack scratch. The shared expert is through with it,
    // and unpack_ahead lives in the tails of bo and x16 instead.
    bool window_input = false;
    static char* packed_x(BulkCard& w) { return reinterpret_cast<char*>(w.wh); }
    static int8_t* window_q(BulkCard& w) { return reinterpret_cast<int8_t*>(packed_x(w) + WINDOW_PACKED_BYTES); }
    float* window_d(BulkCard& w) const { return reinterpret_cast<float*>(window_q(w) + size_t(C) * N); }
    void share_window_input() {
        if (window_input) return;
        each([&](int c, CardBuf&, BulkCard& w) {
            copy(packed_x(w) + size_t(lo(c)) * Q8_ROW, w.xq, size_t(own(c)) * Q8_ROW, cudaMemcpyDeviceToDevice, w.st);
        });
        share(packed_x, Q8_ROW);
        each([&](int, CardBuf&, BulkCard& w) { bulk::split_q81(packed_x(w), window_q(w), window_d(w), C, w.st); });
        window_input = true;
    }
    // Copied MXFP4 matrices arrive in arena order. Use the same conversion
    // as expert migration, keeping the raw weights for any tensor-core jobs.
    static MxExperts window_weights(const bulk::Experts& e, bool down, int ffs, int raw_n, char*& scratch, cudaStream_t st) {
        if (e.form != bulk::ExpertForm::PACKED_ROWS && e.form != bulk::ExpertForm::PACKED_COLS)
            return {e.base, e.stride, e.ep};
        const size_t stride = size_t(down ? ffs : 2 * ffs) * N * 17 / 32;
        char* const base = scratch;
        for (int i = 0; i < raw_n; ++i) {
            const auto* src = static_cast<const char*>(e.base) + size_t(i) * e.stride;
            mx_unpack_planes(src, ffs / 32, down ? nullptr : scratch, down ? scratch : nullptr, st);
            scratch += stride;
        }
        return {base, stride, nullptr};
    }
    template <class Gu, class Dn, class Ff>
    void launch(const Packed& j, float lim, Gu gu, Dn dn, Ff ff, int raw_n = 0) {
        if (j.window_n) share_window_input();
        each([&](int c, CardBuf& q, BulkCard& w) {
            const auto ints = [&](size_t o) { return reinterpret_cast<const int*>(w.blob + o); };
            const auto* weights = reinterpret_cast<const float*>(w.blob + j.w);
            const auto gate_up = gu(c, q, w), down = dn(c, q, w);
            const int ffs = ff(c);
            const auto products = [&](const bulk::Experts& e, size_t at, const uint16_t* x, float* y) {
                const auto* jobs = reinterpret_cast<const BigJob*>(w.blob + at);
                if (j.longs) bulk::experts(e, jobs, ints(j.count), j.longs, x, y, w.st);
                if (j.middle) bulk::experts_short(e, jobs + j.longs, j.middle, 2, x, y, w.st);
                if (j.shorts) bulk::experts_short(e, jobs + j.longs + j.middle, j.shorts, 1, x, y, w.st);
            };
            if (j.long_picks) {
                products(gate_up, j.gu, w.x16, w.gu);
                bulk::swiglu(w.gu, ffs, j.long_picks, weights, lim, w.h16, w.st);
                products(down, j.dn, w.h16, w.part);
            }
            if (j.window_n) {
                char* scratch = packed_x(w) + 2 * WINDOW_PACKED_BYTES;
                const auto gu_window = window_weights(gate_up, false, ffs, raw_n, scratch, w.st);
                const auto dn_window = window_weights(down, true, ffs, raw_n, scratch, w.st);
                const auto* jobs = reinterpret_cast<const Job*>(w.blob + j.window_jobs);
                const int* count = ints(j.window_count);
                const int picks = j.picks - j.long_picks;
                const float* pw = weights + j.long_picks;
                float* part = w.part + size_t(j.long_picks) * N;
                if (gate_up.kind == iq::Kind::MXFP4 && down.kind == iq::Kind::MXFP4) {
                    experts_split(gu_window, dn_window, ffs, jobs, count, j.window_n, picks, window_q(w), window_d(w), pw, lim,
                                  w.gu, w.h16, part, N, j.window_width, w.st, q.win.has(WIN_SUM_HALVES),
                                  q.win.has(WIN_WEIGHTS_ONCE), q.win.has(WIN_H_INSIDE));
                } else {
                    experts_iq({gate_up.kind, down.kind}, gu_window, dn_window, down.fb0, ffs, jobs, count, j.window_n, picks,
                               window_q(w), window_d(w), pw, lim, w.gu, w.h16, part, N, j.window_width, w.st, false, true);
                }
            }
            bulk::add_items(w.bo, w.part, ints(j.row), ints(j.at), ints(j.item), j.rows, w.st);
        });
    }
    // Up to RAW_EXPERTS experts of a layer to every card, its share of each, into buffer i.
    void upload(int l, const std::vector<int>& some, size_t i) {
        using cpu::NumaArena;
        const auto& a = *pool.arena;
        each([&](int c, CardBuf&, BulkCard& w) {
            const auto at = copied_slot(a.kinds(l), c, s.blocks);
            after(w.up, w.unused[i]);
            for (size_t e = 0; e < some.size(); ++e)
                for (int m = NumaArena::GATE; m <= NumaArena::DBLK; ++m) {
                    const size_t unit = a.unit_bytes(l, m);
                    if (!unit) continue;
                    char* to = w.raw[i] + e * at.bytes + (m == NumaArena::UP ? at.up : m == NumaArena::DOWN ? at.down : m == NumaArena::DBLK ? at.d : 0);
                    a.runs(l, m, a.slot_of(l, some[e]), c * s.blocks, (c + 1) * s.blocks, [&](const uint8_t* from, size_t apart, int place, int n) {
                        ck(cudaMemcpy2DAsync(to + size_t(place) * unit, unit, from, apart, unit, size_t(n), cudaMemcpyHostToDevice, w.up), "ds41 bulk: an expert from RAM");
                    });
                }
            record(w.ready[i], w.up);
        });
    }
    // Copied experts a buffer's worth at a time: the next ones are on their way while the cards compute with these.
    void copied(int l, const BulkSplit& split, int window_limit) {
        const int sn = s.blocks;
        const auto& kinds = pool.arena->kinds(l);
        const bool mx_gu = kinds.gu == iq::Kind::MXFP4, mx_dn = kinds.dn == iq::Kind::MXFP4;
        const size_t plane_bytes = size_t(sn) * N * 17 * (2 * int(mx_gu) + int(mx_dn));
        struct Group {
            size_t buffer;
            std::vector<int> experts;
            std::vector<Packed> launches;
        };
        std::vector<Group> groups;
        for (size_t from = 0; from < split.copied.size(); from += RAW_EXPERTS)
            groups.push_back({turn++ % size_t(raws), {split.copied.begin() + long(from), split.copied.begin() + long(std::min(split.copied.size(), from + RAW_EXPERTS))}, {}});
        for (auto& g : groups) {
            // Two-card stages can have wider copied slices than the unpack scratch holds.
            const int limit = g.experts.size() * plane_bytes <= WINDOW_WEIGHT_BYTES ? window_limit : 0;
            for (auto& j : bulk_launches(picks, topw, g.experts, LAUNCH_PICKS, [](int e) { return e; }))
                g.launches.push_back(pack(std::move(j), kinds, limit, [&](int e) { return picks.count[size_t(g.experts[size_t(e)])]; }));
        }
        send_lists();
        for (const auto& g : groups) {
            const size_t i = g.buffer;
            upload(l, g.experts, i);
            stamp('w');
            each([&](int, CardBuf& q, BulkCard& w) { after(w.st, w.ready[i]); });
            stamp('r');
            for (const auto& j : g.launches)
                launch(j, p.clamp_exp[size_t(l)],
                       [&](int c, CardBuf&, BulkCard& w) {
                           return bulk::Experts{w.raw[i], copied_slot(kinds, c, sn).bytes, nullptr, 2 * sn * 32, N, mx_gu ? bulk::ExpertForm::PACKED_ROWS : bulk::ExpertForm::IQ_ROWS, kinds.gu, c * sn};
                       },
                       [&](int c, CardBuf&, BulkCard& w) {
                           const auto at = copied_slot(kinds, c, sn);
                           return bulk::Experts{w.raw[i] + at.down, at.bytes, nullptr, N, sn * 32, mx_dn ? bulk::ExpertForm::PACKED_COLS : bulk::ExpertForm::IQ_COLS, kinds.dn, c * sn};
                       },
                       [&](int) { return sn * 32; }, int(g.experts.size()));
            each([&](int, CardBuf& q, BulkCard& w) { record(w.unused[i], w.st); });
        }
    }
    void run_cpu(int l, const std::vector<BulkCpu>& works) {   // piece i's rows go to out[part] + i * C rows
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t c = 0; c < k.size(); ++c) {
            ck(cudaSetDevice(b[c]->dev), "ds41 bulk device");
            wait_for(k[c].sent_x, "ds41 bulk rows for the CPU");
        }
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<cpu::Batch> run;
        int rows = 0;
        const auto go = [&] {
            if (!run.empty()) back->pass(), pool_run(rt, run.data(), int(run.size()));
            run.clear(), rows = 0;
        };
        for (size_t i = 0; i < works.size(); ++i) {
            const auto& work = works[i];
            for (size_t w = 0; w + 1 < work.first.size(); ++w) {
                const int e0 = work.first[w], e1 = work.first[w + 1], first = int(w) * cpu::MB_ROWS;
                if (e0 == e1) continue;
                int n = 0;
                for (int e = e0; e < e1; ++e) n += work.ent[size_t(e)].n;
                if (int(run.size()) == pool.batches || rows + n > pool.rows) go();
                cpu::Batch t;
                t.layer = l, t.nrows = std::min(cpu::MB_ROWS, C - first), t.xq = xq + size_t(first) * Q8_ROW, t.xq_row = Q8_ROW;
                t.ent = &work.ent[size_t(e0)], t.slot = &work.slot[size_t(e0)], t.nent = e1 - e0, t.lim = p.clamp_exp[size_t(l)], t.out_stride = N;
                for (size_t q = 0; q < out.size(); ++q) t.out[q] = out[q] + (i * size_t(C) + size_t(first)) * N;
                run.push_back(t), rows += n;
            }
            go();
        }
        cpu_times = {t0, t1, std::chrono::steady_clock::now()};
        tally.cpu_ms += std::chrono::duration<double, std::milli>(cpu_times[2] - t0).count();
    }
    std::array<std::chrono::steady_clock::time_point, 3> cpu_times;   // of the layer's: its thread ran, it had the rows, it was done
    void experts(int l) {
        const std::string base = "blk." + std::to_string(l) + ".";
        each([&](int c, CardBuf& q, BulkCard& w) {
            boundary(c, base, "ffn", true, l);
            const int n = own(c), r0 = lo(c);
            if (n) {
                bulk::gemm_f32(w.blas, fweight(q, base + "ffn_gate_inp.weight"), NEXP, N, w.x, n, w.lg);
                top_experts(w.lg, fweight(q, base + "exp_probs_b.bias"), p.expert_scale, n, w.topi, w.topw, w.st);
            }
            record(w.routed, w.st);
            after(w.down, w.routed);
            if (n) {
                copy(topi + size_t(r0) * TOPK, w.topi, size_t(n) * TOPK * 4, cudaMemcpyDeviceToHost, w.down);
                copy(topw + size_t(r0) * TOPK, w.topw, size_t(n) * TOPK * 4, cudaMemcpyDeviceToHost, w.down);
            }
            record(w.picked, w.down);
            if (n) copy(xq + size_t(r0) * Q8_ROW, w.xq, size_t(n) * Q8_ROW, cudaMemcpyDeviceToHost, w.down);
            record(w.sent_x, w.down);
        });
        mark("streams");
        share([](BulkCard& w) { return reinterpret_cast<char*>(w.x16); }, N * sizeof(uint16_t));
        mark("share");
        each([&](int c, CardBuf& q, BulkCard& w) {
            const int ffs = shapes[size_t(c)].ffs;
            project(q, w, base + "ffn_gate_shexp.weight", w.x16, C, w.shgu, 2 * ffs);   // (the loader keeps up's rows behind gate's)
            bulk::swiglu(w.shgu, ffs, C, nullptr, p.clamp_shexp[size_t(l)], w.shh, w.st);
            project(q, w, base + "ffn_down_shexp.weight", w.shh, C, w.bo);
        });
        mark("shared");
        if (unpack) unpack_ahead(l + 1);   // (this layer's are all in use by launches before it)
        host("launch");
        aside([&] { each([&](int, CardBuf&, BulkCard& w) { wait_for(w.picked, "ds41 bulk picks"); }); });
        host("picks");
        // Everything launched for the layer before is through: the page-locked lists are free.
        blob_at = blob_sent = 0;
        window_input = false;
        picks.set(topi, C);
        for (int e = 0; e < NEXP; ++e) all_picks[size_t(l) * NEXP + size_t(e)] += uint32_t(picks.count[size_t(e)]);
        const auto in_vram = [&](int e) { return pool_has(rt, l, e); };
        log_picks(l, pos0, C, topi, in_vram);
        BulkCost cost = iq_prices(bulk_prices(option, chunk.rows), p.kinds_of(l), expert_bytes(p, l));
        cost.copy_us = pool.pinned ? double(expert_bytes(p, l)) / (double(G) / 2 * 11.8e3) : 1e12;   // two cards share a link of 11.8 GB/s
        cost.cpu_share = cpu_share;
        auto split = bulk_split(picks.count, in_vram, cost, pool.pinned ? copying : 0);
        if (ordered) std::sort(split.copied.begin(), split.copied.end());
        std::vector<int> hot;
        for (int e = 0; e < NEXP; ++e)
            if (picks.count[size_t(e)] && in_vram(e)) hot.push_back(e), tally.vram_picks += picks.count[size_t(e)];
        std::vector<BulkCpu> works;
        for (const auto& some : bulk_pieces(split.cpu, piece, s.C / C)) works.push_back(bulk_cpu(picks, topw, some, [&](int e) { return pool.arena->slot_of(l, e); }));
        for (int e : split.copied) tally.copied_picks += picks.count[size_t(e)];
        tally.copied += long(split.copied.size()), tally.copied_bytes += double(split.copied.size()) * double(expert_bytes(p, l)), tally.cpu += long(split.cpu.size()), tally.cpu_rows += [&] { long n = 0; for (const auto& w : works) n += w.entry_rows; return n; }();
        if (timing) {
            auto& y = layers.back();
            y.vram = int(hot.size()), y.copied = int(split.copied.size()), y.cpu = int(split.cpu.size());
            for (const auto& w : works) y.cpu_rows += w.entry_rows;
        }
        CpuPart computed(quick & 4 ? errand.get() : nullptr, *back);   // (behind works and l, which it reads)
        const auto given = std::chrono::steady_clock::now();
        if (!split.cpu.empty()) computed.start([&] { run_cpu(l, works); });
        host("deal");
        const auto kinds = p.kinds_of(l);
        const auto mx = rt.mx_split ? bulk::ExpertForm::PLANES : bulk::ExpertForm::BLOCKS;
        const auto rows = kinds.gu == iq::Kind::MXFP4 ? mx : bulk::ExpertForm::IQ_ROWS, cols = kinds.dn == iq::Kind::MXFP4 ? mx : bulk::ExpertForm::IQ_COLS;
        std::vector<Packed> launches;
        const int window_limit = chunk.rows <= BULK_WINDOW_ROWS ? option.window_jobs : 0;
        for (auto& j : bulk_launches(picks, topw, hot, LAUNCH_PICKS, [&](int i) { return hot[size_t(i)]; }))
            launches.push_back(pack(std::move(j), kinds, window_limit, [&](int e) { return picks.count[size_t(e)]; }));
        send_lists();
        for (const auto& j : launches)
            launch(j, p.clamp_exp[size_t(l)],
                   [&](int c, CardBuf& q, BulkCard&) { return bulk::Experts{nullptr, 0, q.ec.ep_gu + l * NEXP, 2 * shapes[size_t(c)].ffs, N, rows, kinds.gu, p.cards[size_t(q.logical)].fb0}; },
                   [&](int c, CardBuf& q, BulkCard&) { return bulk::Experts{nullptr, 0, q.ec.ep_dn + l * NEXP, N, shapes[size_t(c)].ffs, cols, kinds.dn, p.cards[size_t(q.logical)].fb0}; },
                   [&](int c) { return shapes[size_t(c)].ffs; });
        mark("experts");
        host("launch experts");
        copied(l, split, window_limit);
        mark("copied");
        host("launch copied");
        sum();
        mark("sum");
        if (split.cpu.empty()) return;
        host("launch");
        const auto t0 = std::chrono::steady_clock::now();
        aside([&] { computed.join(); });
        const auto t1 = std::chrono::steady_clock::now();
        tally.wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        host("cpu");
        if (timing) {   // (inside the others' times)
            const auto ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
            layers.back().add("(its thread's start", ms(given, cpu_times[0])), layers.back().add("rows", ms(cpu_times[0], cpu_times[1]));
            layers.back().add("run", ms(cpu_times[1], cpu_times[2])), layers.back().add("end seen)", ms(cpu_times[2], t1));
        }
        for (size_t i = 0; i < works.size(); ++i) std::memcpy(on + i * size_t(C), works[i].on.data(), size_t(C));
        each([&](int c, CardBuf& q, BulkCard& w) {
            const size_t r0 = size_t(lo(c)), m = size_t(own(c));
            // (from where the pool left them: a third of a chunk's rows have a part there, and only those cross. By the kernel's own loads,
            // the marks too)
            for (size_t i = 0; i < works.size() && m; ++i)
                for (const float* o : out) bulk::add_rows(w.bo_own, o + (i * size_t(C) + r0) * N, on + i * size_t(C) + r0, int(m), w.st);
        });
        mark("cpu");
    }

    // A prompt in line (Bulk::Impl::visit): the read's own error word cleared behind the gate, as whoever records a window's graph has these streams to itself, and the
    // chunk's last work on every card, with what the cards say went wrong by then.
    bool in_line = false;
    std::vector<cudaEvent_t> ends;
    unsigned* end_err = nullptr;
    void make_ends() {   // (on the engine's thread, as all that it owns)
        if (!ends.empty()) return;
        each([&](int, CardBuf&, BulkCard&) { ends.push_back(new_event(cudaEventDisableTiming | cudaEventBlockingSync)); });
        end_err = halloc<unsigned>(size_t(G));
    }
    void clear_err() {
        each([&](int, CardBuf&, BulkCard& w) { ck(cudaMemsetAsync(w.err, 0, 4, w.st), "ds41 bulk error word"); });
    }
    void mark_end() {
        each([&](int c, CardBuf&, BulkCard& w) { copy(end_err + c, w.err, sizeof(unsigned), cudaMemcpyDeviceToHost, w.st), record(ends[size_t(c)], w.st); });
    }
    unsigned ended() {
        unsigned err = 0;
        for (int c = 0; c < G; ++c) {
            ck(cudaSetDevice(b[size_t(c)]->dev), "ds41 bulk device");
            wait_for(ends[size_t(c)], "ds41 bulk: a prompt's end on a stage");
            err |= end_err[c];
        }
        return err;
    }

    // ---- a chunk
    void run(const Hand& h, bool first_stage) {
        back->pass();
        held = std::unique_lock<std::mutex>(*gate);
        struct Leave {
            std::unique_lock<std::mutex>& l;
            ~Leave() { if (l.owns_lock()) l.unlock(); }
        } leave{held};
        if (in_line) clear_err();
        layers_of(h, first_stage);
        if (in_line) mark_end();   // (before the gate opens: a window's part behind it is not the prompt's to wait for)
    }
    void layers_of(const Hand& h, bool first_stage) {
        begin(chunk.kept(sp.lo));
        errand->watch_us = chunk.rows <= BULK_WATCHED ? 20000 : 100;   // (idle, it waits for the cards' part of a layer: the pool has nothing to do then)
        tally = {};
        names.clear(), mark_layer.clear(), layers.clear();
        host(nullptr);
        mark("");
        const bool rows_in = !sp.rows_from.empty();   // (cut at layer 20, the stage before has nothing but streams to give)
        if (!C) {   // nothing of this stage's to do: only the rows layer 20 left
            each([&](int c, CardBuf& q, BulkCard& w) {
                const auto st = w.st;
                for (auto e : h.sent) after(st, e);
                copy(w.records, h.records, size_t(chunk.rows) * RECORD, cudaMemcpyHostToDevice, st);
                record(h.taken[size_t(c)], st);
                if (!c) stamp('b');
                bulk::records(w.records, w.lane.pages[20], w.lane.keys[20], first, p.blocks[20].ratio, chunk.rows, true, st);
            });
            mark("in");
            stamp('e');
            return;
        }
        each([&](int c, CardBuf& q, BulkCard& w) {
            const size_t r0 = size_t(lo(c)), m = size_t(own(c));
            const auto st = w.st;
            const auto in = [&](void* d, const void* from, size_t row) { copy(d, static_cast<const char*>(from) + r0 * row, m * row, cudaMemcpyHostToDevice, st); };
            if (first_stage) {
                if (!c) stamp('b');
                in(w.bo_own, h.emb, N * sizeof(float));
                for (size_t t = 0; t < m; t += TMAX) hc_init(w.bo_own + t * N, w.R + t * D, w.mix + t * HC_MIX, int(std::min<size_t>(TMAX, m - t)), st);
                return;
            }
            for (auto e : h.sent) after(st, e);
            if (!c) stamp('b');
            in(w.R, h.R, D * sizeof(float)), in(w.mix, h.mix, HC_MIX * sizeof(float));
            if (rows_in) {
                in(w.blocks, h.blocks, ds41_attn::CAND * sizeof(int));
                copy(w.sel, h.sel, size_t(C) * ds41_attn::TOP * sizeof(int), cudaMemcpyHostToDevice, st);
                copy(w.records, h.records, size_t(chunk.rows) * RECORD, cudaMemcpyHostToDevice, st);
            }
            record(h.taken[size_t(c)], st);
            if (rows_in) bulk::records(w.records, w.lane.pages[20], w.lane.keys[20], first, p.blocks[20].ratio, chunk.rows, true, st);
        });
        mark("in");
        bool on = true;
        for (int l = sp.lo; l < sp.hi && on; ++l) {
            if (timing) layers.push_back({l, C});
            on = attention(l);
            if (on) experts(l);
            host("launch");
        }
        if (sp.head) {
            if (seed) seed_draft();
            stamp('e');
            return;
        }
        if (!on) {   // the next stage has nothing to do with these rows but keep what layer 20 made of them
            each([&](int c, CardBuf& q, BulkCard& w) {
                if (!c) {
                    bulk::records(w.records, w.lane.pages[20], w.lane.keys[20], first, p.blocks[20].ratio, chunk.rows, false, w.st);
                    copy(h.records, w.records, size_t(chunk.rows) * RECORD, cudaMemcpyDeviceToHost, w.st);
                }
                record(h.sent[size_t(c)], w.st);
            });
            mark("out");
            stamp('e');
            return;
        }
        each([&](int c, CardBuf& q, BulkCard& w) {
            const size_t r0 = size_t(lo(c)), m = size_t(own(c));
            if (m) on_boundaries(w, [&](cudaStream_t st) {
                for (size_t t = 0; t < m; t += TMAX)
                    hc_boundary(w.R + t * D, w.mix + t * HC_MIX, {w.bo_own + t * N, N}, {}, {}, nullptr, w.hc, w.err, int(std::min<size_t>(TMAX, m - t)), p.eps, p.hc_eps, st);
            });
            const auto out_ = [&](void* to, const void* from, size_t row) { copy(static_cast<char*>(to) + r0 * row, from, m * row, cudaMemcpyDeviceToHost, w.st); };
            out_(h.R, w.R, D * sizeof(float)), out_(h.mix, w.mix, HC_MIX * sizeof(float));
            const bool rows_out = !p.stages[1].rows_from.empty();
            if (rows_out) out_(h.blocks, w.blocks, ds41_attn::CAND * sizeof(int)), out_(h.sel, w.sel + r0 * ds41_attn::TOP, ds41_attn::TOP * sizeof(int));
            if (!c && rows_out) {
                bulk::records(w.records, w.lane.pages[20], w.lane.keys[20], first, p.blocks[20].ratio, chunk.rows, false, w.st);
                copy(h.records, w.records, size_t(chunk.rows) * RECORD, cudaMemcpyDeviceToHost, w.st);
            }
            record(h.sent[size_t(c)], w.st);
        });
        mark("out");
        stamp('e');
    }
    int tapped() const { return std::min(C, BULK_TAPS); }   // the chunk's rows the draft reads, its last
    void seed_draft() {
        int feeds = -1;
        for (int c = 0; c < G; ++c)
            if (b[size_t(c)]->draft_seed) feeds = c;
        if (feeds < 0) return;
        const int all = tapped();
        if (seeds_sent) ck(cudaEventSynchronize(seeds_sent), "ds41 bulk: the seeds of the chunk before");   // (from the same page-locked rows)
        for (int i = 0; i < all; ++i) seeds[i] = {lane, pos0 + C - all + i};
        // each card has those of the rows it keeps
        each([&](int c, CardBuf& q, BulkCard& w) {
            const int from = std::max(0, lo(c) - (C - all)), n = lo(c) + own(c) - (C - all) - from;
            if (c == feeds || n <= 0) return;
            const size_t at = size_t(from) * DS_TAP_W;
            ck(cudaMemcpyPeerAsync(k[size_t(feeds)].taps + at, b[size_t(feeds)]->dev, w.taps + at, q.dev, size_t(n) * DS_TAP_W * sizeof(float), w.st), "ds41 bulk taps");
            record(w.passed[0], w.st);
            after(k[size_t(feeds)].st, w.passed[0]);
        });
        auto& q = *b[size_t(feeds)];
        auto& w = k[size_t(feeds)];
        ck(cudaSetDevice(q.dev), "ds41 bulk device");
        copy(w.seeds, seeds, size_t(all) * sizeof(DsSeedRow), cudaMemcpyHostToDevice, w.st);
        if (!seeds_sent) seeds_sent = new_event(cudaEventDisableTiming | cudaEventBlockingSync);
        record(seeds_sent, w.st);
        for (int t = 0; t < all; t += WIDE_PROMPT) {
            q.draft_seed->seed_from_trunk(std::min(WIDE_PROMPT, all - t), w.taps + size_t(t) * DS_TAP_W, w.seeds + t);
            q.draft_seed->join_seed();
        }
    }
    // after the stage's streams are empty
    std::string report(double ms) {
        char text[400];
        int deep = sp.lo - 1;   // the last layer with rows of it
        while (deep + 1 < sp.hi && chunk.kept(deep + 1)) ++deep;
        if (deep < sp.lo) return std::to_string(chunk.rows) + " rows, only what layer 20 kept of them: " + std::to_string(int(ms + 0.5)) + " ms";
        std::snprintf(text, sizeof text, "%d rows, layers %d-%d: %.0f ms; picks in VRAM %ld, copied %ld (%ld experts, %.1f GB), CPU %ld (%ld experts, %.0f ms, waited %.0f)", chunk.rows, sp.lo,
                      deep, ms, tally.vram_picks, tally.copied_picks, tally.copied, tally.copied_bytes / 1e9,
                      tally.cpu_rows, tally.cpu, tally.cpu_ms, tally.wait_ms);
        std::string line = text;
        if (names.size() < 2) return line;
        std::map<std::string, double> sums;
        for (size_t i = 1; i < names.size(); ++i) {
            float t = 0;
            ck(cudaEventElapsedTime(&t, marks[i - 1], marks[i]), "ds41 bulk timing");
            sums[names[i]] += t;
        }
        for (const auto& [what, t] : sums) line += "; " + what + " " + std::to_string(int(t + 0.5));
        Layer all;
        for (const auto& y : layers)
            for (const auto& [what, t] : y.host) all.add(what, t);
        line += "; the host:";
        for (const auto& [what, t] : all.host) std::snprintf(text, sizeof text, " %s %.1f", what, t), line += text;
        if (timing < 2) return line;
        for (const auto& y : layers) {
            std::snprintf(text, sizeof text, "\nds41 bulk layer %d, %d rows, experts %d in VRAM, %d copied, %d on the CPU (%d rows); cards:", y.l, y.rows, y.vram, y.copied, y.cpu, y.cpu_rows);
            line += text;
            for (size_t i = 1; i < names.size(); ++i) {
                float t = 0;
                if (mark_layer[i] != y.l) continue;
                ck(cudaEventElapsedTime(&t, marks[i - 1], marks[i]), "ds41 bulk timing");
                std::snprintf(text, sizeof text, " %s %.2f", names[i], t), line += text;
            }
            line += "; host:";
            for (const auto& [what, t] : y.host) std::snprintf(text, sizeof text, " %s %.2f", what, t), line += text;
        }
        return line;
    }
};
}  // namespace

// The second stage has little more to do than a read's last chunk.
int bulk_at_once(const BulkOption& o, const StagePlan& st) { return st.lo == 0 ? o.at_once : 1; }
size_t bulk_bytes(const BulkOption& o, const Plan& p, const CardPlan& c, const StagePlan& st, int context) {
    if (!o.rows) return 0;
    BulkCard k;
    return (carve(k, shape_of(o, p, c, st, context), nullptr) + 255) / 256 * 256 * size_t(bulk_at_once(o, st)) + 256;
}

// A prompt in line, from post() to collect()
struct Flight {
    Bulk::Prompt prompt;
    std::vector<fnx::DsLane> lane[2];   // by stage and card, as post() found it: the stages' threads read nothing of the engine's that changes
    BusyClock* clock = nullptr;
    size_t hand = 0;
    bool behind = false;     // another one was on its way when it came
    std::vector<uint32_t> picks;
    BusyLog::Stage busy[2];
    std::string report[2];
    std::chrono::steady_clock::time_point from, to;   // its first visit began, its last one was over
};

struct Bulk::Impl {
    Runtime& rt;
    std::vector<std::unique_ptr<BulkStage>> first;   // the first stage's chunks at once
    std::unique_ptr<BulkStage> second;
    std::vector<Hand> hand;                          // chunk c's is c's rest by their number
    std::vector<uint32_t> picks;
    std::mutex gate[2];                              // by stage
    HoldBack back;
    std::atomic<bool> reading{false}, broken{false};   // broken: a read has failed (BulkFlow)
    std::map<long, std::shared_ptr<Flight>> flights;
    std::chrono::steady_clock::time_point last;      // the last prompt in line was through
    void visit(Flight& f, long id, size_t n);
    std::vector<BulkStage*> all() const {
        std::vector<BulkStage*> v;
        for (const auto& s : first) v.push_back(s.get());
        v.push_back(second.get());
        return v;
    }
    std::unique_ptr<VisitLine> line;   // (the last one here: its threads end before anything they use)
};
const std::vector<uint32_t>& Bulk::picks() const { return impl_->picks; }
std::mutex& Bulk::gate(int stage) { return impl_->gate[stage]; }
bool Bulk::reading() const { return impl_->reading; }

Bulk::Bulk(Runtime& rt, const BulkOption& o, const std::vector<CardBuf*>& cards) : impl_(new Impl{rt}) {
    if (rt.plan.model.stages.size() != 2) throw std::runtime_error("FNX_DS41_BULK_ROWS: two stages");
    for (int i = 0; i < bulk_at_once(o, rt.plan.model.stages[0]); ++i) impl_->first.push_back(std::make_unique<BulkStage>(rt, o, cards, 0, i));
    impl_->second = std::make_unique<BulkStage>(rt, o, cards, 1, 0);
    if (impl_->first.size() > 1)
        for (size_t c = 0; c < impl_->first[0]->k.size(); ++c) {
            ck(cudaSetDevice(impl_->first[0]->b[c]->dev), "ds41 bulk device");
            const auto s = new_stream();
            for (auto& f : impl_->first) f->k[c].boundaries = s;
        }
    impl_->picks.resize(size_t(NL) * NEXP);
    for (auto* s : impl_->all()) s->gate = &impl_->gate[s == impl_->second.get()], s->back = &impl_->back;
    const size_t C = size_t(o.rows);
    impl_->hand.resize(impl_->first.size() + 1);
    for (auto& h : impl_->hand) {
        h.emb = halloc<float>(C * N), h.ple = halloc<float>(C * 2 * EG_COLS_IN), h.R = halloc<float>(C * D), h.mix = halloc<float>(C * HC_MIX);
        h.blocks = halloc<int>(C * ds41_attn::CAND), h.sel = halloc<int>(C * ds41_attn::TOP), h.records = halloc<char>(C * RECORD);
        for (int s = 0; s < 2; ++s)
            for (auto* q : (s ? impl_->second : impl_->first[0])->b) {
                ck(cudaSetDevice(q->dev), "ds41 bulk device");
                (s ? h.taken : h.sent).push_back(new_event(cudaEventDisableTiming | cudaEventBlockingSync));
            }
    }
    size_t most = 0;
    for (const auto* q : cards) most = std::max(most, q->bulk_bytes);
    const std::string buffers = !o.copy || !impl_->second->pool.pinned ? "" : ", " + std::to_string(impl_->first[0]->raws) + " and " + std::to_string(impl_->second->raws) + " buffers a card for copies";
    std::fprintf(stderr, "ds41 bulk: prompts of %d rows and more in chunks of up to %d%s, cold experts %s%s, up to %zu MiB of a card\n", o.least, o.rows, impl_->first.size() > 1 ? ", two on their way at once" : "",
                 !o.copy ? "on the CPU" : !impl_->second->pool.pinned ? "on the CPU (their RAM could not be page-locked)" : o.copy == 2 ? "all copied to the cards" : "copied or computed by cost",
                 buffers.c_str(), most >> 20);
}
Bulk::~Bulk() = default;
void Bulk::settings(const BulkOption& o) {
    for (auto* s : impl_->all()) s->set(o);
}

void Bulk::line(size_t most, int together) {
    auto& I = *impl_;
    I.line.reset(), I.flights.clear(), I.reading = false;
    if (most > I.hand.size()) throw std::logic_error("ds41 bulk: a place in the host's memory for each prompt in line");
    if (!most) return;
    I.first[0]->make_ends(), I.second->make_ends();
    I.line = std::make_unique<VisitLine>(I.broken, 2, most, together);
}
void Bulk::hold(bool on) { impl_->back.set(on); }
VisitLine& Bulk::in_line() const {
    if (!impl_->line) throw std::logic_error("ds41 bulk: there is no line");
    return *impl_->line;
}
long Bulk::post(const Prompt& p) {
    auto& I = *impl_;
    auto& line = in_line();
    if (I.reading && I.flights.empty()) throw std::logic_error("ds41 bulk: a prompt in line while another one is read");
    if (p.chunk.rows < 1 || p.chunk.behind || p.chunk.rows > I.first[0]->s.C) throw std::logic_error("ds41 bulk: a prompt in line is one chunk");
    auto f = std::make_shared<Flight>();
    f->prompt = p, f->clock = busy, f->behind = !I.flights.empty();
    for (int s = 0; s < 2; ++s)
        for (const auto* q : (s ? *I.second : *I.first[0]).b) f->lane[s].push_back(q->lanes.at(size_t(p.lane)).meta);
    const auto taken = [&](size_t hand) { return std::any_of(I.flights.begin(), I.flights.end(), [&](const auto& x) { return x.second->hand == hand; }); };
    while (taken(f->hand)) ++f->hand;   // (one that has been collected is through, and so are the cards with its place)
    auto& h = I.hand.at(f->hand);
    VisitLine::Piece piece;
    piece.lane = p.lane, piece.size = p.chunk.rows, piece.unwanted = p.unwanted;
    piece.visits = {{0, I.first[0]->sp.lo, I.first[0]->sp.hi}, {1, I.second->sp.lo, I.second->sp.hi}};
    piece.before = I.second->quick & 1 ? 1 : 1 + size_t(EG_LAYERS);
    piece.rows.push_back([&h, f] { f->prompt.embed(h.emb); });
    for (int e = 0; e < EG_LAYERS; ++e) piece.rows.push_back([&h, f, e] { f->prompt.engram(e, h.ple); });
    piece.visit = [&I, f](long id, size_t n) { I.visit(*f, id, n); };
    I.reading = true;   // (before the first visit can begin)
    long id = 0;
    try {
        id = line.post(std::move(piece));
    } catch (...) {
        I.reading = !I.flights.empty();
        throw;
    }
    I.flights[id] = std::move(f);
    return id;
}
bool Bulk::drop(long id) {
    auto& I = *impl_;
    if (!in_line().drop(id)) return false;
    I.flights.erase(id);
    I.reading = !I.flights.empty();
    return true;
}
// One visit, on its stage's thread. Over when the cards are through with it, not when they have it all: the next one finds them free, and whoever books the prompt
// has nothing left to wait for.
void Bulk::Impl::visit(Flight& f, long id, size_t n) {
    using Clock = std::chrono::steady_clock;
    auto& S = n ? *second : *first[0];
    const auto begin = Clock::now();
    if (!n) f.from = begin;
    S.stamping = f.clock != nullptr, S.stamped.clear();
    std::fill(S.all_picks.begin(), S.all_picks.end(), 0u);
    for (size_t c = 0; c < S.k.size(); ++c) S.k[c].lane = f.lane[n].at(c);
    S.chunk = f.prompt.chunk, S.first = f.prompt.pos0, S.lane = f.prompt.lane;
    S.cpu_share = 1;   // whoever is on the other stage: else what the CPU computes of a prompt, and so its bits, would depend on its neighbours
    S.seed = S.s.taps && rt.plan.draft.enabled() && S.chunk.kept(NL - 1) && S.chunk.seeds(true);
    float* const ple = hand[f.hand].ple;
    S.table_rows = [&](int table) -> const float* {
        line->rows_there(id, size_t(table) + 2);
        return ple;
    };
    struct Own {   // what only a prompt in line has set, whatever becomes of it
        BulkStage& s;
        ~Own() { s.in_line = false, s.table_rows = nullptr; }
    } own{S};
    S.in_line = true;
    S.run(hand[f.hand], !n);
    // (said here and not when it is booked: the line is at its end before anybody has this stage again, or goes on with what it computed)
    if (const char* e = window_error(S.ended(), false)) throw std::runtime_error(std::string("ds41 bulk: ") + e);
    f.to = Clock::now();
    if (n) for (size_t i = 0; i < f.picks.size(); ++i) f.picks[i] += S.all_picks[i];
    else f.picks = S.all_picks;
    if (f.clock) S.stamps_to(f.busy[n], *f.clock, int(n));
    if (S.timing) f.report[n] = S.report(std::chrono::duration<double, std::milli>(f.to - begin).count());
}
void Bulk::collect(long id) {
    auto& I = *impl_;
    in_line().collect(id);
    const auto f = I.flights.at(id);
    I.flights.erase(id);
    I.reading = !I.flights.empty();
    I.picks = f->picks;
    if (busy)
        for (int s = 0; s < 2; ++s) {
            auto& to = busy->log.stage[s];
            to.works.insert(to.works.end(), f->busy[s].works.begin(), f->busy[s].works.end()), to.reads.insert(to.reads.end(), f->busy[s].reads.begin(), f->busy[s].reads.end());
        }
    const auto since = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
    const double ms = since(f->from, f->to), beside = f->behind ? std::max(0., since(f->from, I.last)) : 0;
    I.last = f->to;
    std::fprintf(stderr, "ds41 bulk: %d rows at %d in 1 chunks, %.0f ms, %.0f rows/s (in line%s, %.0f ms of it beside the last one)\n", f->prompt.chunk.rows, f->prompt.pos0, ms,
                 f->prompt.chunk.rows / ms * 1e3, f->behind ? " behind another" : "", beside);
    for (const auto& line : f->report)
        if (!line.empty()) std::fprintf(stderr, "ds41 bulk chunk 0, %s\n", line.c_str());
}

int Bulk::read(const Read& r) {
    auto& I = *impl_;
    if (!I.flights.empty()) throw Refused("ds41 bulk: a read while prompts are in line");   // (Engine::prompt_bulk has said so before)
    // (beside windows one chunk at a time: the other's boundaries would not keep out of theirs)
    const int n = int(r.chunks.size()), ways = r.beside ? 1 : int(I.first.size()), hands = int(I.hand.size());
    if (!n) return 0;
    struct Reading {
        std::atomic<bool>& on;
        explicit Reading(std::atomic<bool>& f) : on(f) { on = true; }
        ~Reading() { on = false; }
    } reading(I.reading);
    std::vector<int> at{r.pos0}, of;   // [chunk]: its first position, its rows
    for (const auto& c : r.chunks) at.push_back(at.back() + c.rows), of.push_back(c.rows);
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const bool late = I.second->quick & 1;
    BulkFlow flow(I.broken, of, ways, hands, EG_LAYERS, late);
    BulkWork work;
    work.go_on = r.go_on, work.through = r.through;
    if (r.beside) work.beside = [&] {
        const bool worked = r.beside();
        return worked;
    };
    // The rows' look-up in the host's tables, and what of the first chunk's the cards wait for
    double embed_ms = 0, first_ms = 0;
    const auto timed = [&](bool awaited, auto f) {
        const auto begin = Clock::now();
        f();
        embed_ms += since(begin), first_ms += awaited ? since(begin) : 0;
    };
    const auto hand = [&](int c) -> Hand& { return I.hand[size_t(c % hands)]; };
    work.embed = [&](int c) { timed(!c, [&] { r.embed(at[size_t(c)] - r.pos0, of[size_t(c)], hand(c).emb); }); };
    work.engram = [&](int c, int table) { timed(!c && !late, [&] { r.engram(at[size_t(c)] - r.pos0, of[size_t(c)], table, hand(c).ple); }); };
    work.free = [&](int c) {
        const auto past = [&](const std::vector<cudaEvent_t>& events, const BulkStage& s) {
            for (size_t i = 0; i < events.size(); ++i) {
                ck(cudaSetDevice(s.b[i]->dev), "ds41 bulk device");
                ck(cudaEventSynchronize(events[i]), "ds41 bulk hand-over");
            }
        };
        past(hand(c).sent, *I.first[0]), past(hand(c).taken, *I.second);
    };
    const auto t0 = Clock::now();
    for (auto* S : I.all()) {
        S->stamping = busy != nullptr, S->stamped.clear();
        std::fill(S->all_picks.begin(), S->all_picks.end(), 0u);
        S->each([&](int, CardBuf& q, BulkCard& w) {
            w.lane = q.active;
            ck(cudaMemsetAsync(w.err, 0, 4, w.st), "ds41 bulk error word");
        });
    }
    std::vector<std::string> report[2] = {std::vector<std::string>(size_t(n)), std::vector<std::string>(size_t(n))};
    const auto take = [&](BulkStage& S, int s, int c) {
        const auto begin = Clock::now();
        S.chunk = r.chunks[size_t(c)], S.first = at[size_t(c)], S.lane = lane;
        S.cpu_share = bulk_cpu_share(r.chunks, c, s != 0, I.second->sp.lo);
        S.seed = S.s.taps && I.rt.plan.draft.enabled() && S.chunk.kept(NL - 1) && S.chunk.seeds(bool(r.go_on));
        S.table_rows = [&, c](int table) { return flow.table(c, table, hand(c).ple); };
        S.run(hand(c), !s);
        if (S.timing) {
            ck(cudaSetDevice(S.b[0]->dev), "ds41 bulk device");
            ck(cudaStreamSynchronize(S.k[0].st), "ds41 bulk timing");
            report[s][size_t(c)] = S.report(since(begin));
        }
    };
    work.first = [&](int way, int c) {
        auto& S = *I.first[size_t(way)];
        if (ways > 1) {   // (each behind the one before it, layer by layer: BulkFlow::before)
            S.before_rows = [&, c, last = I.first[size_t((way + ways - 1) % ways)].get()](int l) {
                if (!c || !r.chunks[size_t(c) - 1].kept(l)) return;
                S.aside([&] { flow.before(c, l); });
                S.each([&](int card, CardBuf&, BulkCard& w) { after(w.st, last->k[size_t(card)].kept[l]); });
            };
            S.rows_in_place = [&, c](int l) {
                S.each([&](int, CardBuf&, BulkCard& w) { record(w.kept[l], w.st); });
                flow.rows_in(c, l);
            };
        }
        take(S, 0, c);
    };
    work.second = [&](int c) { take(*I.second, 1, c); };
    const int chunks = flow.run(work);
    if (flow.failed()) std::rethrow_exception(flow.failed());   // (no waiting: a card that has failed may never answer, and nobody has these rooms again)
    unsigned err = 0;
    for (auto* S : I.all()) {   // empty streams: nothing is left running behind the caller
        S->before_rows = nullptr, S->rows_in_place = nullptr, S->table_rows = nullptr;
        for (size_t c = 0; c < S->b.size(); ++c) {
            unsigned e = 0;
            ck(cudaSetDevice(S->b[c]->dev), "ds41 bulk device");
            for (auto st : {S->k[c].up, S->k[c].down, S->k[c].lists, S->k[c].st}) ck(cudaStreamSynchronize(st), "ds41 bulk sync");
            ck(cudaMemcpy(&e, S->k[c].err, 4, cudaMemcpyDeviceToHost), "ds41 bulk error word");
            err |= e;
        }
    }
    if (busy)
        for (auto* S : I.all()) {
            const int stage = S == I.second.get();
            S->stamps_to(busy->log.stage[stage], *busy, stage);
        }
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("ds41 bulk: ") + e);
    std::fill(I.picks.begin(), I.picks.end(), 0u);
    for (const auto* S : I.all())
        for (size_t i = 0; i < I.picks.size(); ++i) I.picks[i] += S->all_picks[i];
    const int rows = at[size_t(chunks)] - r.pos0;
    const double ms = since(t0);
    std::fprintf(stderr, "ds41 bulk: %d rows at %d in %d chunks, %.0f ms, %.0f rows/s (their tables' rows %.0f ms, %.0f before the cards could start)\n", rows, r.pos0, chunks, ms, rows / ms * 1e3,
                 embed_ms, first_ms);
    for (const auto& lines : report)
        for (size_t c = 0; c < lines.size(); ++c)
            if (!lines[c].empty()) std::fprintf(stderr, "ds41 bulk chunk %zu, %s\n", c, lines[c].c_str());
    beside_failed = flow.beside_failed;
    return rows;
}

}  // namespace fnx::ds41
