#include "ds41_block.hpp"
#include "ds41_card_count.cuh"
#include "ds41_card_threads.hpp"
#include "ds41_prefill_plan.hpp"
#include "ds41_ring.cuh"
#include "graph_capture.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
namespace fnx::ds41 {
namespace {
void check(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
struct RestoreDevice {
    int device;
    ~RestoreDevice() { cudaSetDevice(device); }
};
struct DrainOnError {
    cudaStream_t stream;
    ~DrainOnError() { if (stream) cudaStreamSynchronize(stream); }
};
constexpr size_t TrunkTapBytes = size_t(WIDE_PROMPT) * DS_TAP_W * sizeof(float);
static_assert(WIDE_PROMPT <= DS_SEED_ROWS && sizeof(ds41_attn::Window) == DS_WINDOW_BYTES && TOPK_N == 64);
static_assert(sizeof(DsLane) == DS_BLOCKS * sizeof(void*) && sizeof(DsReq) == 3 * sizeof(int) && sizeof(DsSeedRow) == 2 * sizeof(int));
}
template<class T> T* DsBlockSource::alloc_on(int device, size_t n) {   // on the current card, which is `device`
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "DSpark allocation");
    std::shared_ptr<void> allocation(p, [device](void* q) { if (cudaSetDevice(device) == cudaSuccess) cudaFree(q); });
    allocations_.push_back(std::move(allocation));
    return p;
}
template<class T> T* DsBlockSource::alloc(size_t n) {
    buffer_bytes_ += n * sizeof(T);
    return alloc_on<T>(device_, n);
}
DsBlockSource::DsBlockSource(const Gguf& ds,const Gguf& main,const DraftPlacement& placement,int n,cudaStream_t stream,bool mx_split)
    :device_(placement.owner),nlanes_(n),stream_(stream){
    if(n<1||n>DS_LANES)throw std::runtime_error("DSpark: 1..6 lanes");
    check(cudaSetDevice(device_),"DSpark device");
    size_t free_before = 0, total = 0;
    check(cudaMemGetInfo(&free_before, &total), "DSpark free before upload");
    if (free_before < placement.reserve()) throw std::runtime_error("DSpark: reserved VRAM unavailable after target setup");
    weights_=std::make_unique<DsparkDev>(ds,main,false,mx_split,placement.split()?DsCut{0,placement.cuts[1],true}:DsCut{});
    w_=weights_->w;init();
    if (weights_->bytes != placement.weights || buffer_bytes_ != placement.buffers)
        throw std::runtime_error("DSpark: planned and requested allocation sizes differ");
    size_t free_after = 0;
    check(cudaMemGetInfo(&free_after, &total), "DSpark free after upload");
    std::fprintf(stderr, "ds41 DSpark CUDA %d: requested %zu B weights and %zu B buffers, observed free %zu -> %zu B before graphs\n",
                 device_, weights_->bytes, buffer_bytes_, free_before, free_after);
}
DsBlockSource::DsBlockSource(const DsparkW& weights,int device,int n,cudaStream_t stream)
    :device_(device),nlanes_(n),stream_(stream),w_(weights){
    if(n<1||n>DS_LANES||weights.v0!=0||weights.v1!=VOCAB)throw std::runtime_error("DSpark: full head, 1..6 lanes required");
    check(cudaSetDevice(device_),"DSpark device");init();
}
void DsBlockSource::init(){
    const int n=nlanes_;
    rings=alloc<ds41_attn::Window>(size_t(n)*DS_BLOCKS*DS_RING);
    lanes=alloc<DsLane>(n);std::vector<DsLane> host(n);
    for(int l=0;l<n;++l)for(int b=0;b<DS_BLOCKS;++b)host[l].ring[b]=rings+(l*DS_BLOCKS+b)*DS_RING;
    check(cudaMemcpy(lanes,host.data(),n*sizeof(DsLane),cudaMemcpyHostToDevice),"DSpark lanes");
    check(cudaMemset(rings,0,size_t(n)*DS_BLOCKS*DS_RING*sizeof(*rings)),"DSpark clear");
    scratch_=dspark_scratch(alloc<char>(dspark_scratch_bytes()));dspark_prepare(scratch_);
    scratch_.ahead=scratch_.once=draft_ahead();
    scratch_.newer=fast_==3;
    if(scratch_.newer&&!w_.mx_split)throw std::runtime_error("FNX_DS41_DRAFT_FAST=3 needs FNX_DS41_MX_SPLIT=1: the newer kernels read the experts in planes");
    taps=alloc<float>(DS_SEED_ROWS*DS_TAP_W);tap=alloc<float>(DS_SEED_ROWS*N);
    seed_rows=alloc<DsSeedRow>(DS_SEED_ROWS);reqs_=alloc<DsReq>(DS_LANES);
    tokens_=alloc<int>(DS_ROWS);confidence_=alloc<float>(DS_ROWS);
    values_=alloc<float>(DS_ROWS*TOPK_N);indices_=alloc<int>(DS_ROWS*TOPK_N);
    zero_=alloc<int>(DS_ROWS);pen_=alloc<float>(DS_ROWS*3);
    check(cudaMemset(zero_,0,DS_ROWS*4),"DSpark penalty counts");
    std::vector<float> pen(DS_ROWS*3);for(int i=0;i<DS_ROWS;++i)pen[i*3]=1;
    check(cudaMemcpy(pen_,pen.data(),pen.size()*4,cudaMemcpyHostToDevice),"DSpark penalties");
    check(cudaStreamSynchronize(0),"DSpark tables");   // (the drafts' streams do not wait for the default one, these came by it)
    check(cudaHostAlloc(&reqs_host_,DS_LANES*sizeof(DsReq),cudaHostAllocPortable),"DSpark request staging");
}
DsBlockSource::~DsBlockSource() {
    if (env_int("FNX_DS41_DRAFT_TIMES", 0) == 1)
        for (int L = 1; L <= DS_LANES; ++L)
            if (launched_[L]) std::fprintf(stderr, "ds41 DSpark: %ld drafts for %d lanes, all of one launched in %.0f us\n", launched_[L], L, 1000 * launch_ms_[L] / double(launched_[L]));
    int caller = device_;
    cudaGetDevice(&caller);
    RestoreDevice restore{caller};
    auto tap_status = cudaSuccess;
    if (tap_stream_) {
        tap_status = cudaSetDevice(tap_device_);
        if (tap_status == cudaSuccess) tap_status = cudaStreamSynchronize(tap_stream_);
        if (tap_status == cudaSuccess && taps_ready_) cudaEventDestroy(taps_ready_);
    }
    auto owner_status = cudaSetDevice(device_);
    if (owner_status == cudaSuccess) owner_status = cudaStreamSynchronize(remote_draft_stream_ ? remote_draft_stream_ : stream_);
    if (owner_status == cudaSuccess) {
        for (auto& lanes : graphs_)
            for (auto& graph : lanes) {
                const auto status = destroy_graph_exec(graph);
                if (owner_status == cudaSuccess) owner_status = status;
            }
        for (auto& graph : front_) {
            const auto status = destroy_graph_exec(graph);
            if (owner_status == cudaSuccess) owner_status = status;
        }
    }
    for (auto& q : parts_) {   // (each card's own stream is the Engine's)
        auto status = cudaSetDevice(q.at.device);
        if (status == cudaSuccess) status = cudaStreamSynchronize(q.at.stream);
        if (status == cudaSuccess)
            for (auto& graph : q.graphs) {
                const auto gone = destroy_graph_exec(graph);
                if (status == cudaSuccess) status = gone;
            }
        if (owner_status == cudaSuccess) owner_status = status;
    }
    if (help_.card) {   // (both streams are through: above)
        const auto drop = [&](int device, auto& graphs) {
            auto status = cudaSetDevice(device);
            for (auto& some : graphs)
                for (auto& graph : some) {
                    const auto gone = status == cudaSuccess ? destroy_graph_exec(graph) : status;
                    if (status == cudaSuccess) status = gone;
                }
            if (owner_status == cudaSuccess) owner_status = status;
        };
        if (owner_status == cudaSuccess) drop(device_, help_.mine), drop(parts_[help_.card].at.device, help_.theirs);
    }
    if (!parts_.empty()) cudaSetDevice(device_);
    if (tap_status != cudaSuccess) cuda_cleanup_fatal("cannot drain DSpark tap stream", tap_status);
    if (owner_status != cudaSuccess) cuda_cleanup_fatal("cannot retire DSpark graphs", owner_status);
    if (remote_draft_stream_) cudaStreamDestroy(remote_draft_stream_);
    if (seed_done_) cudaEventDestroy(seed_done_);
    if (seed_stream_) cudaStreamDestroy(seed_stream_);
    if (pinned_) cudaFreeHost(pinned_);
    if (reqs_host_) cudaFreeHost(reqs_host_);
    split_.reset();
    allocations_.clear();
    weights_.reset();
}

// What one card has of a draft over all of them, blocks and all
struct DsBlockSource::Split {
    struct One {
        std::unique_ptr<DsparkDev> dev;       // its columns of the experts and the small weights ([0]: of the drafter's own only where that one has the experts whole, in a test)
        DsparkW w;
        DsScratch s;
        StageRing ring;
        DsLane* lanes = nullptr;
        ds41_attn::Window* rings = nullptr;   // null: it has no attention
        DsReq* reqs = nullptr;
        char* rows = nullptr;                 // [DS_LANES + 1][DS_EMBD_ROW]
        DsHeads heads;
    };
    std::vector<One> card;
    bool heads = false;
    const uint8_t* embd = nullptr;            // in the files: the embedding, and the chain's first table
    const uint16_t* w1 = nullptr;
    char* rows_host = nullptr;                // page-locked: what of them a draft needs
    uint16_t* e_host = nullptr;
    std::unique_ptr<CardThreads> threads;     // each card's launches are its own thread's; this one's are the caller's
};
bool DsBlockSource::rings_on(int card) const { return card == 0 || (split_ && split_->heads && size_t(card) < split_->card.size()); }
std::pair<char*, size_t> DsBlockSource::lane_state(int lane, int card) const {
    if (lane < 0 || lane >= nlanes_ || card < 0 || !rings_on(card)) throw std::runtime_error("DSpark: invalid state lane");
    auto* const here = card ? split_->card[size_t(card)].rings : rings;
    return {reinterpret_cast<char*>(here + lane * DS_BLOCKS * DS_RING), DS_BLOCKS * DS_RING * sizeof(*rings)};
}

void DsBlockSource::reset(int lane, cudaStream_t stream, int card) {
    const auto [p, bytes] = lane_state(lane, card);
    check(cudaMemsetAsync(p, 0, bytes, stream), "DSpark reset");
}

void DsBlockSource::seed(int T){dspark_seed(w_,lanes,seed_rows,T,taps,scratch_,stream_);spread(seed_rows,T);}
// The rows just seeded, on the other cards that keep the rings: on this card's stream, behind which every card's next draft stands
void DsBlockSource::spread(const DsSeedRow* rows, int T) {
    if (!split_ || !split_->heads) return;
    ds41_attn::Window* to[MEET_CARDS] = {};
    for (size_t c = 1; c < split_->card.size(); ++c) to[c - 1] = split_->card[c].rings;
    dspark_spread(rings, to, int(split_->card.size()) - 1, rows, T, stream_);
}

void DsBlockSource::attach_taps(int device, cudaStream_t stream) {
    if (tap_stream_) throw std::runtime_error("DSpark: taps already attached");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark tap caller");
    RestoreDevice restore{caller};
    tap_device_ = device;
    tap_stream_ = stream;
    if (device == device_) return;
    check(cudaSetDevice(device), "DSpark tap device");
    check(cudaHostAlloc(&pinned_, TrunkTapBytes + WIDE_PROMPT * sizeof(DsSeedRow), cudaHostAllocPortable), "DSpark tap staging");
    check(cudaEventCreateWithFlags(&taps_ready_, cudaEventDisableTiming), "DSpark taps ready event");
    check(cudaSetDevice(device_), "DSpark seed device");
    check(cudaStreamCreateWithFlags(&seed_stream_, cudaStreamNonBlocking), "DSpark seed stream");
    check(cudaEventCreateWithFlags(&seed_done_, cudaEventDisableTiming), "DSpark seed done event");
    // A different lane group's target window may already be queued on the owner's target stream.
    check(cudaStreamCreateWithFlags(&remote_draft_stream_, cudaStreamNonBlocking), "DSpark remote draft stream");
    // The target's HC grid can fill the owner, and two grids could each hold some of the SMs while waiting for the rest: the draft's
    // boundaries walk the shares in one block, or are cut in two launches without a barrier. Either keeps the reduction order.
    hc_prepare(scratch_.hc, fast_ >= 2 ? HC_APART : 1);
}

void DsBlockSource::seed_from_trunk(int rows, const float* trunk_taps, const DsSeedRow* trunk_rows) {
    if (!tap_stream_ || rows < 1 || rows > WIDE_PROMPT) throw std::runtime_error("DSpark: invalid trunk seed window");
    if (tap_device_ == device_) {   // from wherever they lie: a window's are `taps`, a bulk read brings its own
        RestoreDevice restore{device_};
        check(cudaSetDevice(device_), "DSpark seed device");
        dspark_seed(w_, lanes, trunk_rows, rows, trunk_taps, scratch_, stream_);
        spread(trunk_rows, rows);
        return;
    }
    // Fork the head capture onto a dedicated owner stream. Its join is on the head stream before any following
    // window can refill these buffers. The owner's unrelated trunk capture never joins the head's graph.
    const size_t bytes = size_t(rows) * DS_TAP_W * sizeof(float), desc_bytes = size_t(rows) * sizeof(DsSeedRow);
    auto* pinned_rows = static_cast<char*>(pinned_) + TrunkTapBytes;
    RestoreDevice restore{tap_device_};
    check(cudaMemcpyAsync(pinned_, trunk_taps, bytes, cudaMemcpyDeviceToHost, tap_stream_), "DSpark taps to host");
    check(cudaMemcpyAsync(pinned_rows, trunk_rows, desc_bytes, cudaMemcpyDeviceToHost, tap_stream_), "DSpark seed rows to host");
    check(cudaEventRecord(taps_ready_, tap_stream_), "DSpark taps ready");
    check(cudaSetDevice(device_), "DSpark seed owner");
    check(cudaStreamWaitEvent(seed_stream_, taps_ready_, 0), "DSpark wait for taps");
    const Fetch in[] = {{taps, pinned_, bytes}, {seed_rows, pinned_rows, desc_bytes}};
    if (fetch_) fetch(in, 2, seed_stream_);
    else
        for (const auto& f : in) check(cudaMemcpyAsync(f.dst, f.host, f.bytes, cudaMemcpyHostToDevice, seed_stream_), "DSpark taps to owner");
    dspark_seed(w_, lanes, seed_rows, rows, taps, scratch_, seed_stream_);
    check(cudaEventRecord(seed_done_, seed_stream_), "DSpark seed done");
    seed_open_ = true;
    if (!fast_) join_seed();
}

void DsBlockSource::join_seed() {
    if (!seed_open_) return;
    seed_open_ = false;
    RestoreDevice restore{tap_device_};
    check(cudaSetDevice(tap_device_), "DSpark tap device");
    check(cudaStreamWaitEvent(tap_stream_, seed_done_, 0), "DSpark join seed");
}

cudaEvent_t DsBlockSource::event(int device, unsigned how) {   // on the current card, which is `device`; it goes with this object
    cudaEvent_t e = nullptr;
    check(cudaEventCreateWithFlags(&e, how), "DSpark card's event");
    allocations_.push_back(std::shared_ptr<void>(static_cast<void*>(e), [device](void* q) { if (cudaSetDevice(device) == cudaSuccess) cudaEventDestroy(static_cast<cudaEvent_t>(q)); }));
    return e;
}
void* DsBlockSource::locked(size_t bytes) {
    void* p = nullptr;
    check(cudaHostAlloc(&p, bytes, cudaHostAllocPortable), "DSpark cards' staging");
    allocations_.push_back(std::shared_ptr<void>(p, [](void* q) { cudaFreeHost(q); }));
    return p;
}
// ---- the head and the chain over the stage's cards (ds41_draft_cards.hpp)
void DsBlockSource::attach_cards(const Card& first, const std::vector<Card>& others, const uint16_t* w1, const uint16_t* w2) {
    const int count = 1 + int(others.size());
    if (!parts_.empty() || count < 2 || count > MEET_CARDS || !w1 || !w2) throw std::runtime_error("FNX_DS41_DRAFT_CARDS: two to four cards of a stage, once");
    if (first.device != device_ || remote_draft_stream_) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs the drafter on its stage's first card");
    if (!fast_ || !scratch_.ahead) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs FNX_DS41_DRAFT_AHEAD=1 and FNX_DS41_DRAFT_FAST=1, 2 or 3");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark cards caller");
    RestoreDevice restore{caller};
    std::vector<Card> cards{first};
    cards.insert(cards.end(), others.begin(), others.end());
    for (int c = 0, v = 0; c < count; v = cards[size_t(c++)].v1)
        if (cards[size_t(c)].v0 != v || cards[size_t(c)].v1 <= v || (c + 1 == count && cards[size_t(c)].v1 != VOCAB) || !cards[size_t(c)].stream || (c && !cards[size_t(c)].head.q))
            throw std::runtime_error("FNX_DS41_DRAFT_CARDS: the cards' words of the head have to follow each other and be all of them");
    std::vector<Part> made(static_cast<size_t>(count));   // (nothing is kept unless all of it is there; what was made, events too, goes with this object)
    for (int c = 0; c < count; ++c) {
        auto& q = made[size_t(c)];
        q.at = cards[size_t(c)];
        auto& p = q.p;
        const int dev = q.at.device;
        check(cudaSetDevice(dev), "DSpark card");
        p.v0 = q.at.v0, p.nv = q.at.v1 - q.at.v0;
        const size_t rows = size_t(p.nv) * DS_MARKOV;
        if (!c) {   // this card has all of the tables and of the head, and the scratch's room
            p.head = {w_.head.q + size_t(p.v0) * N, w_.head.d + size_t(p.v0) * (N / 32)};
            p.w2 = w_.markov_w2 + size_t(p.v0) * DS_MARKOV, p.meet.w1 = w_.markov_w1 + size_t(p.v0) * DS_MARKOV;
            p.xq = scratch_.xq, p.logits = scratch_.logits, p.best = scratch_.best, p.meet.err = scratch_.err;
        } else {
            p.head = q.at.head;
            auto* a = alloc_on<uint16_t>(dev, rows);
            auto* b = alloc_on<uint16_t>(dev, rows);
            check(cudaMemcpy(a, w1 + size_t(p.v0) * DS_MARKOV, rows * 2, cudaMemcpyHostToDevice), "DSpark chain's rows");
            check(cudaMemcpy(b, w2 + size_t(p.v0) * DS_MARKOV, rows * 2, cudaMemcpyHostToDevice), "DSpark chain's rows");
            p.meet.w1 = a, p.w2 = b;
            p.xq = alloc_on<char>(dev, size_t(DS_ROWS) * Q8_ROW), p.logits = alloc_on<float>(dev, size_t(DS_ROWS) * size_t(p.nv));
            p.best = alloc_on<unsigned long long>(dev, size_t(DS_LANES) * DS_MK_BLOCKS), p.meet.err = alloc_on<unsigned>(dev, 1);
            check(cudaMemset(p.meet.err, 0, 4), "DSpark card's error word");
        }
        p.meet.card = c, p.meet.count = count, p.meet.v0 = p.v0;
        p.meet.e = alloc_on<uint16_t>(dev, size_t(DS_LANES) * DS_MARKOV);
        p.meet.box = alloc_on<unsigned long long>(dev, MEET_BOX);
        p.pass = alloc_on<unsigned>(dev, 1), p.meet.pass = p.pass;
        p.ids = alloc_on<int>(dev, DS_LANES);
        int ids[DS_LANES];
        for (int l = 0; l < DS_LANES; ++l) ids[l] = l;
        check(cudaMemcpy(p.ids, ids, sizeof ids, cudaMemcpyHostToDevice), "DSpark card's lanes");
        check(cudaMemset(p.meet.box, 0, MEET_BOX * 8), "DSpark card's box");
        check(cudaStreamSynchronize(0), "DSpark card's memory in place");
        q.ready = event(dev);
    }
    for (int c = 0; c < count; ++c) {
        check(cudaSetDevice(made[size_t(c)].at.device), "DSpark card");
        for (int o = 0; o < count; ++o) {
            made[size_t(c)].p.meet.peer[o] = made[size_t(o)].p.meet.box;
            if (o == c) continue;
            const auto e = cudaDeviceEnablePeerAccess(made[size_t(o)].at.device, 0);
            if (e != cudaErrorPeerAccessAlreadyEnabled) check(e, "DSpark cards reaching each other");
            else cudaGetLastError();
        }
    }
    check(cudaSetDevice(device_), "DSpark device");
    for (auto& f : flights_) f.pass = static_cast<unsigned*>(locked(sizeof(unsigned))), f.got = static_cast<Got*>(locked(sizeof(Got))), f.end = event(device_, cudaEventDefault);
    back_ = event(device_);
    aside_ = alloc<ds41_attn::Window>(size_t(nlanes_) * DS_BLOCKS * DS_BLOCK), aside_pos_ = alloc<int>(size_t(nlanes_));
    parts_ = std::move(made);
}
void DsBlockSource::attach_split(const std::vector<StageRing>& stage, const Gguf& ds, const Gguf& main) {
    const auto cuts = draft_experts_option();
    if (parts_.size() != MEET_CARDS || stage.size() != parts_.size() || split_ || help_.card || given_rows || !cuts[MEET_CARDS]) throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS needs FNX_DS41_DRAFT_CARDS=1 and four cards on the last stage");
    if (w_.ffs != FF && w_.ffs != cuts[1] * 32) throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS has to be the same as when the model was loaded: the cards keep room for it");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark split caller");
    RestoreDevice restore{caller};
    auto made = std::make_unique<Split>();
    made->heads = heads_ == 4, made->card.resize(parts_.size());
    for (size_t c = 0; c < parts_.size(); ++c) {
        auto& x = made->card[c];
        auto& p = parts_[c].p;
        const int dev = parts_[c].at.device;
        check(cudaSetDevice(dev), "DSpark card");
        size_t before = 0, after = 0, total = 0;
        check(cudaMemGetInfo(&before, &total), "DSpark card's room");
        if (c || w_.ffs == FF) x.dev = std::make_unique<DsparkDev>(ds, main, false, w_.mx_split, DsCut{cuts[c], cuts[c + 1], false});
        if (c) {
            if (x.dev->bytes != draft_slice_bytes(cuts[c + 1] - cuts[c]) + draft_copy_bytes()) throw std::runtime_error("DSpark: a card's part takes " + std::to_string(x.dev->bytes) + " bytes, other than planned");
            x.w = x.dev->w;
            x.s = dspark_scratch(alloc_on<char>(dev, dspark_scratch_bytes(p.nv)), p.nv);
            dspark_prepare(x.s);
            x.s.ahead = scratch_.ahead, x.s.once = scratch_.once, x.s.newer = scratch_.newer;
            x.s.err = p.meet.err;                // one word for all that can go wrong on this card in a draft: the draft's end tells the drafter's card
            p.xq = x.s.xq;                       // (its blocks leave the rows to score there)
            x.reqs = alloc_on<DsReq>(dev, DS_LANES);
        } else {
            x.w = w_, x.s = scratch_, x.lanes = lanes, x.rings = rings, x.reqs = reqs_;
            if (x.dev) {
                x.w.ffs = x.dev->w.ffs;
                for (int b = 0; b < DS_BLOCKS; ++b) x.w.blk[b].gu = x.dev->w.blk[b].gu, x.w.blk[b].dn = x.dev->w.blk[b].dn, x.w.blk[b].sh_gu = x.dev->w.blk[b].sh_gu, x.w.blk[b].sh_dn = x.dev->w.blk[b].sh_dn;
            }
        }
        x.rows = alloc_on<char>(dev, (DS_LANES + 1) * DS_EMBD_ROW);
        x.ring = stage[c], x.ring.err = x.s.err;
        if (x.ring.mode != RING_PAIRS || x.ring.card != int(c) || x.ring.count != int(parts_.size()) || x.ring.pitch < nlanes_ * DS_BLOCK)
            throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS needs FNX_DS41_RING=3, and rows for all lanes' drafts in it (FNX_DS41_PROMPT_ROWS)");
        if (made->heads) {
            const int groups = NGRP / MEET_CARDS, g0 = int(c) * groups;
            const auto over = [&](const Q8S& from, size_t rows, size_t K, size_t from_K) {   // rows of K out of rows of from_K, over the peers' mapping
                Q8S to{alloc_on<int8_t>(dev, rows * K), alloc_on<uint16_t>(dev, rows * K / 32)};
                dspark_rows_over(to.q, K, from.q, from_K, K, int(rows), 0), dspark_rows_over(to.d, K / 16, from.d, from_K / 16, K / 16, int(rows), 0);
                return to;
            };
            const auto floats = [&](const float* from, size_t n) {
                auto* to = alloc_on<float>(dev, n);
                check(cudaMemcpyPeer(to, dev, from, device_, n * 4), "DSpark heads");
                return to;
            };
            x.heads = dspark_heads_of(w_, g0, g0 + groups, x.s);
            for (int b = 0; b < DS_BLOCKS; ++b) {
                auto& B = x.heads.blk[b];
                const auto& W = w_.blk[b];
                const size_t col = size_t(g0) * OLR, K = size_t(groups) * OLR;
                B.o_b = over({W.o_b.q + col, W.o_b.d + col / 32}, N, K, size_t(NGRP) * OLR);
                if (!c) continue;
                B.q_b = over(B.q_b, size_t(groups) * GRP_H * HD, QLR, QLR), B.o_a = over(B.o_a, size_t(groups) * OLR, GRP_H * HD, GRP_H * HD), B.sinks = floats(B.sinks, size_t(groups) * GRP_H);
                x.w.blk[b].q_a = over(W.q_a, QLR, N, N), x.w.blk[b].kv = over(W.kv, HD, N, N), x.w.blk[b].q_a_norm = floats(W.q_a_norm, QLR), x.w.blk[b].kv_norm = floats(W.kv_norm, HD);
            }
            if (c) {
                x.rings = alloc_on<ds41_attn::Window>(dev, size_t(nlanes_) * DS_BLOCKS * DS_RING), x.lanes = alloc_on<DsLane>(dev, size_t(nlanes_));
                std::vector<DsLane> host(static_cast<size_t>(nlanes_));
                for (int l = 0; l < nlanes_; ++l)
                    for (int b = 0; b < DS_BLOCKS; ++b) host[size_t(l)].ring[b] = x.rings + (l * DS_BLOCKS + b) * DS_RING;
                check(cudaMemcpy(x.lanes, host.data(), host.size() * sizeof(DsLane), cudaMemcpyHostToDevice), "DSpark lanes");
                check(cudaMemset(x.rings, 0, size_t(nlanes_) * DS_BLOCKS * DS_RING * sizeof *x.rings), "DSpark clear");
            }
        }
        check(cudaDeviceSynchronize(), "DSpark card's part in place");
        check(cudaMemGetInfo(&after, &total), "DSpark card's room");
        if (after < DRAFT_FREE) throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS: no room on CUDA " + std::to_string(dev) + ", " + std::to_string(after >> 20) + " MiB would be left");
        std::fprintf(stderr, "ds41 DSpark: %d columns of its experts%s on CUDA %d, %zu MiB for it there, %zu MiB left\n", x.w.ffs, made->heads ? " and a quarter of its heads" : "", dev, (before - after) >> 20, after >> 20);
    }
    check(cudaSetDevice(device_), "DSpark device");
    const auto& emb = main.t("token_embd.weight");
    const auto& w1 = ds.t("markov_w1.weight");
    if (emb.type != T_Q8_0 || emb.row_bytes() != DS_EMBD_ROW || w1.type != T_BF16 || w1.ne[0] != DS_MARKOV) throw std::runtime_error("DSpark: the embedding's or the chain's rows are not as expected");
    made->embd = emb.data, made->w1 = reinterpret_cast<const uint16_t*>(w1.data);
    made->threads = std::make_unique<CardThreads>(parts_.size());
    made->rows_host = static_cast<char*>(locked((DS_LANES + 1) * DS_EMBD_ROW)), made->e_host = static_cast<uint16_t*>(locked(size_t(DS_LANES) * DS_MARKOV * 2));
    split_ = std::move(made);
}
// A card's whole draft: everybody has the same streams and mixes, bit for bit, since everybody adds the same sums to them
void DsBlockSource::split_piece(size_t c, int L) {
    const auto& x = split_->card[c];
    const auto& p = parts_[c].p;
    const auto st = parts_[c].at.stream;
    if (!c) check(cudaMemsetAsync(x.s.err, 0, 4, st), "DSpark errors");
    dspark_rows_given(x.lanes, x.reqs, L, x.rows, x.s, st);
    for (int b = 0; b < DS_BLOCKS; ++b) {
        if (split_->heads) dspark_attention_share(x.w, x.heads, b, L, x.s, st);
        else if (!c) dspark_attention(x.w, b, L, x.s, st);
        else dspark_attention_none(x.w, b, L, x.s, st);
        stage_sum(x.ring, x.s.y, L * DS_BLOCK, p.pass, DRAFT_CALL + 2 * b, st);
        dspark_ffn(x.w, b, L, x.s, st);
        stage_sum(x.ring, x.s.y, L * DS_BLOCK, p.pass, DRAFT_CALL + 2 * b + 1, st);
    }
    dspark_end(x.w, L, x.s, st);
    part(c, L);
}
// What a draft starts from, to every card from the host: nobody hands anything round before the first sum. (reqs_host_ is filled; this card's requests are on their way to it already.) Or, counted, from this card, which has
// handed it out by now (follow). Then a graph a card, all at once (ds41_card_threads.hpp): each stands behind what every card had to do before, as launch_cards has it
void DsBlockSource::launch_split(int L, Flight& f, bool counted) {
    auto& s = *split_;
    for (int l = 0; l <= L && !counted; ++l) {
        const int token = l < L ? reqs_host_[l].anchor : DS_NOISE;
        std::memcpy(s.rows_host + size_t(l) * DS_EMBD_ROW, s.embd + size_t(token) * DS_EMBD_ROW, DS_EMBD_ROW);
        if (l < L) std::memcpy(s.e_host + size_t(l) * DS_MARKOV, s.w1 + size_t(token) * DS_MARKOV, DS_MARKOV * 2);
    }
    const auto inputs = [&](size_t c) {
        const auto& x = s.card[c];
        const auto& q = parts_[c];
        const Fetch in[] = {{q.p.pass, f.pass, 4}, {x.rows, s.rows_host, size_t(L + 1) * DS_EMBD_ROW}, {q.p.meet.e, s.e_host, size_t(L) * DS_MARKOV * 2}, {x.reqs, reqs_host_, size_t(L) * sizeof(DsReq)}};
        const int n = counted ? 1 : c ? 4 : 3;
        check(cudaSetDevice(q.at.device), "DSpark card");
        if (fetch_) fetch(in, n, q.at.stream);
        else
            for (int k = 0; k < n; ++k) check(cudaMemcpyAsync(in[k].dst, in[k].host, in[k].bytes, cudaMemcpyHostToDevice, q.at.stream), "DSpark draft's inputs");
        check(cudaEventRecord(q.ready, q.at.stream), "DSpark card is free");
    };
    const auto launch = [&](size_t c) {
        const auto& q = parts_[c];
        for (size_t o = 0; o < parts_.size(); ++o)
            if (o != c) check(cudaStreamWaitEvent(q.at.stream, parts_[o].ready, 0), "DSpark waits for the cards");
        if (int(c) != leave_out && q.graphs[L]) check(cudaGraphLaunch(q.graphs[L], q.at.stream), "DSpark launch");
    };
    s.threads->run(inputs, launch);
    for (size_t c = 0; c < parts_.size(); ++c)   // (no room for its graph: this thread launches its kernels)
        if (int(c) != leave_out && !parts_[c].graphs[L]) {
            check(cudaSetDevice(parts_[c].at.device), "DSpark card");
            split_piece(c, L);
        }
    check(cudaSetDevice(device_), "DSpark device");
}
void DsBlockSource::attach_help() {
    if (parts_.empty() || help_.card) throw std::runtime_error("FNX_DS41_DRAFT_HEADS=2 needs FNX_DS41_DRAFT_CARDS=1");
    if (split_ || w_.ffs != FF) throw std::runtime_error("FNX_DS41_DRAFT_HEADS=2: not with FNX_DS41_DRAFT_EXPERTS, whose sums it would have to wait for; 4 goes with that");
    Help h;
    h.card = parts_.size() > 2 ? 2 : 1;
    const int dev = parts_[h.card].at.device, groups = NGRP - HELP_G0, heads = groups * GRP_H;
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark help caller");
    RestoreDevice restore{caller};
    const auto all = dspark_heads_of(w_, HELP_G0, NGRP, scratch_);
    h.own = dspark_heads_of(w_, 0, HELP_G0, scratch_);
    check(cudaSetDevice(dev), "DSpark helping card");
    size_t before = 0, after = 0, total = 0;
    check(cudaMemGetInfo(&before, &total), "DSpark helping card's room");
    const auto copy = [&](const Q8S& from, size_t rows, size_t K) {
        Q8S to{alloc_on<int8_t>(dev, rows * K), alloc_on<uint16_t>(dev, rows * K / 32)};
        check(cudaMemcpyPeer(to.q, dev, from.q, device_, rows * K), "DSpark heads"), check(cudaMemcpyPeer(to.d, dev, from.d, device_, rows * K / 32 * 2), "DSpark heads");
        return to;
    };
    for (int b = 0; b < DS_BLOCKS; ++b) {
        auto& B = h.to.heads.blk[b];
        B.q_b = copy(all.blk[b].q_b, size_t(heads) * HD, QLR), B.o_a = copy(all.blk[b].o_a, size_t(groups) * OLR, GRP_H * HD);
        auto* sinks = alloc_on<float>(dev, size_t(heads));
        check(cudaMemcpyPeer(sinks, dev, all.blk[b].sinks, device_, size_t(heads) * 4), "DSpark heads");
        B.sinks = sinks;
    }
    auto& to = h.to;
    to.heads.g0 = HELP_G0, to.heads.g1 = NGRP, to.heads.once = scratch_.once;
    const size_t T = HELP_ROWS, wide = size_t(heads) * HD;
    to.heads.q = alloc_on<float>(dev, T * wide), to.heads.o = alloc_on<float>(dev, T * wide), to.heads.oq = alloc_on<char>(dev, T * q8_1_bytes(int(wide)));
    to.heads.part = alloc_on<float>(dev, ds41_attn::part_floats(HELP_ROWS, groups));
    to.qrq = alloc_on<char>(dev, T * q8_1_bytes(QLR)), to.z = alloc_on<float>(dev, T * size_t(groups) * OLR);
    to.rings = alloc_on<ds41_attn::Window>(dev, 3 * DS_RING), to.qrow = alloc_on<ds41_attn::Row>(dev, T), to.arow = alloc_on<ds41_attn::Row>(dev, T);
    check(cudaMemset(to.rings, 0, 3 * DS_RING * sizeof *to.rings), "DSpark helping card's rings");
    check(cudaDeviceSynchronize(), "DSpark helping card's memory in place");
    check(cudaMemGetInfo(&after, &total), "DSpark helping card's room");
    if (after < DRAFT_FREE) throw std::runtime_error("FNX_DS41_DRAFT_HEADS=2: no room on CUDA " + std::to_string(dev) + ", " + std::to_string(after >> 20) + " MiB would be left");
    for (auto& e : h.out) e = event(dev);
    check(cudaSetDevice(device_), "DSpark device");
    for (auto& e : h.in) e = event(device_);
    help_ = h;
    std::fprintf(stderr, "ds41 DSpark: half of its heads on CUDA %d for two and three lanes, %zu MiB there, %zu MiB left\n", dev, (before - after) >> 20, after >> 20);
}
void DsBlockSource::front_piece(int L, int piece) {
    const int b = piece / 2, T = L * DS_BLOCK;
    if (piece % 2) return dspark_heads(help_.own, b, T, scratch_.qrq, scratch_.qrow + b * DS_ROWS, scratch_.arow + b * DS_ROWS, scratch_.z, NGRP * OLR, stream_);
    if (!piece) {
        check(cudaMemsetAsync(scratch_.err, 0, 4, stream_), "DSpark errors");
        dspark_rows(w_, lanes, reqs_, L, scratch_, stream_);
    } else {
        dspark_attention_out(w_, b - 1, L, scratch_, stream_);
        dspark_ffn(w_, b - 1, L, scratch_, stream_);
    }
    if (b < DS_BLOCKS) return dspark_attention_in(w_, b, L, reqs_, help_.to, scratch_, stream_);
    dspark_end(w_, L, scratch_, stream_);
    share(L);
}
void DsBlockSource::help_piece(int L, int b) { dspark_attention_help(help_.to, b, L, scratch_.z, parts_[help_.card].at.stream); }
// The drafter's blocks with the other card's half in between: nobody polls, a stream waits for the other's event
template <class Run> void DsBlockSource::front_helped(int L, Run&& run) {
    const auto& q = parts_[help_.card].at;
    const auto mine = [&](int piece) { run(help_.mine[L][piece], stream_, [&] { front_piece(L, piece); }); };
    mine(0);
    for (int b = 0; b < DS_BLOCKS; ++b) {
        check(cudaEventRecord(help_.in[b], stream_), "DSpark block's rows are over");
        check(cudaSetDevice(q.device), "DSpark helping card");
        check(cudaStreamWaitEvent(q.stream, help_.in[b], 0), "DSpark helping card waits");
        run(help_.theirs[L][b], q.stream, [&] { help_piece(L, b); });
        check(cudaEventRecord(help_.out[b], q.stream), "DSpark other half is back");
        check(cudaSetDevice(device_), "DSpark device");
        mine(2 * b + 1);
        check(cudaStreamWaitEvent(stream_, help_.out[b], 0), "DSpark waits for the other half");
        mine(2 * b + 2);
    }
}
void DsBlockSource::take_given(int L, cudaStream_t st) {
    check(cudaMemcpyAsync(scratch_.xq, given_rows, size_t(L) * DS_BLOCK * Q8_ROW, cudaMemcpyDeviceToDevice, st), "DSpark given rows");
    check(cudaMemcpyAsync(scratch_.tok, given_words, size_t(L) * 4, cudaMemcpyDeviceToDevice, st), "DSpark given words");
    check(cudaMemsetAsync(scratch_.conf_h, 0, size_t(DS_ROWS) * 4, st), "DSpark given rows' confidences");
}
// This card's kernels up to where the cards share
void DsBlockSource::front(int lanes) {
    check(cudaMemsetAsync(scratch_.err, 0, 4, stream_), "DSpark errors");
    if (given_rows) take_given(lanes, stream_);
    else dspark_front(w_, this->lanes, reqs_, lanes, scratch_, stream_);
    share(lanes);
}
void DsBlockSource::share(int lanes) {
    std::vector<DsPart> all;
    for (const auto& q : parts_) all.push_back(q.p);
    dspark_share(w_, all.data(), int(all.size()), lanes, parts_[0].p.pass, scratch_, stream_);
}
// and a card's part behind it
void DsBlockSource::part(size_t card, int lanes) {
    const auto& q = parts_[card];
    if (card) dspark_part(q.p, lanes, nullptr, nullptr, nullptr, nullptr, q.at.stream);
    else dspark_part(q.p, lanes, w_.conf, scratch_.conf_h, tokens_, confidence_, stream_);
}
void DsBlockSource::record_cards(int lanes) {
    const auto one = [&](size_t c, cudaGraphExec_t& graph, auto&& kernels) {
        if (graph) return;
        drain_card(c);
        GraphCapture<1> capture;
        capture.begin(0, parts_[c].at.device, parts_[c].at.stream, cudaStreamCaptureModeThreadLocal);
        kernels();
        capture.install(0, graph);
    };
    if (split_) {
        for (size_t c = 0; c < parts_.size(); ++c) one(c, parts_[c].graphs[lanes], [&] { split_piece(c, lanes); });
        check(cudaSetDevice(device_), "DSpark device");
        return;
    }
    if (helped(lanes)) {
        for (int k = 0; k <= 2 * DS_BLOCKS; ++k) one(0, help_.mine[lanes][k], [&] { front_piece(lanes, k); });
        for (int b = 0; b < DS_BLOCKS; ++b) one(help_.card, help_.theirs[lanes][b], [&] { help_piece(lanes, b); });
    } else one(0, front_[lanes], [&] { front(lanes); });
    for (size_t c = 0; c < parts_.size(); ++c) one(c, parts_[c].graphs[lanes], [&] { part(c, lanes); });
    check(cudaSetDevice(device_), "DSpark device");
}
// The passes begin again: no card has a word left that would say the same
void DsBlockSource::begin_passes() {
    for (size_t c = 0; c < parts_.size(); ++c) drain_card(c);
    for (auto& q : parts_) {
        check(cudaSetDevice(q.at.device), "DSpark card");
        check(cudaMemset(q.p.meet.box, 0, MEET_BOX * 8), "DSpark card's box");
        check(cudaStreamSynchronize(0), "DSpark card's box");
    }
    check(cudaSetDevice(device_), "DSpark device");
    pass_ = 0;
}
// Called with the stage's lock held (lock()), so what a bulk read or a window launches comes before all of this on every card, or behind all of it.
void DsBlockSource::launch_cards(int L, Flight& f) {
    const auto run = [&](cudaGraphExec_t graph, cudaStream_t st, auto&& kernels) {
        if (graph) check(cudaGraphLaunch(graph, st), "DSpark launch");
        else kernels();   // (no room for the graph)
    };
    const Fetch number{parts_[0].p.pass, f.pass, 4};
    if (fetch_) fetch(&number, 1, stream_);   // (a copy would stand behind an expert on its way to this card)
    else check(cudaMemcpyAsync(number.dst, number.host, number.bytes, cudaMemcpyHostToDevice, stream_), "DSpark pass");
    if (helped(L)) front_helped(L, run);
    else run(front_[L], stream_, [&] { front(L); });
    check(cudaEventRecord(parts_[0].ready, stream_), "DSpark shared");
    for (size_t c = 1; c < parts_.size(); ++c) {
        check(cudaSetDevice(parts_[c].at.device), "DSpark card");
        check(cudaEventRecord(parts_[c].ready, parts_[c].at.stream), "DSpark card is free");
    }
    // Nobody begins before all are through with what came before, and with it the rows are there
    for (size_t k = 1; k <= parts_.size(); ++k) {   // (this card's last: it is busy with its own part meanwhile)
        const size_t c = k % parts_.size();
        auto& q = parts_[c];
        check(cudaSetDevice(q.at.device), "DSpark card");
        for (size_t o = 0; o < parts_.size(); ++o)
            if (o != c) check(cudaStreamWaitEvent(q.at.stream, parts_[o].ready, 0), "DSpark waits for the cards");
        if (int(c) != leave_out) run(q.graphs[L], q.at.stream, [&] { part(c, L); });
    }
    check(cudaSetDevice(device_), "DSpark device");
}
// What a draft over the cards leaves, to the host
void DsBlockSource::ask_back(int L, Flight& f) {
    check(cudaMemcpyAsync(f.got->tokens, tokens_, size_t(L) * DS_BLOCK * 4, cudaMemcpyDeviceToHost, stream_), "DSpark tokens");
    check(cudaMemcpyAsync(f.got->confidence, confidence_, size_t(L) * DS_BLOCK * 4, cudaMemcpyDeviceToHost, stream_), "DSpark confidence");
    check(cudaMemcpyAsync(&f.got->err, scratch_.err, 4, cudaMemcpyDeviceToHost, stream_), "DSpark error");
    check(cudaEventRecord(f.end, stream_), "DSpark end");
}
// Not cudaStreamSynchronize: a card whose earlier work never ends holds all of them in an event, where no kernel's patience runs
void DsBlockSource::wait_cards(cudaEvent_t end) const {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(patience_s);
    for (;;) {
        const auto e = cudaEventQuery(end);
        if (e == cudaSuccess) return;
        if (e != cudaErrorNotReady) check(e, "DSpark finish");
        if (std::chrono::steady_clock::now() > until)
            throw std::runtime_error("DSpark: a card of the stage did not come to the draft in " + std::to_string(int(std::ceil(patience_s))) + " s: its earlier work, or the drafter's, is not over");
        __asm__ volatile("pause");
    }
}
void DsBlockSource::drain_card(size_t card) {   // (`ready` is free between two drafts)
    auto& q = parts_[card];
    check(cudaSetDevice(q.at.device), "DSpark card");
    check(cudaEventRecord(q.ready, q.at.stream), "DSpark card's stream");
    wait_cards(q.ready);
}

// The kernels of a draft for the first `lanes` requests.
void DsBlockSource::pass(int lanes, bool solo) {
    const auto st = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    check(cudaMemsetAsync(scratch_.err, 0, 4, st), "DSpark errors");
    DsScratch work = scratch_;
    if (solo) work.hc = scratch_.hc_solo;
    if (given_rows) take_given(lanes, st), dspark_score(w_, lanes, tokens_, confidence_, work, st);
    else dspark_draft(w_, this->lanes, reqs_, lanes, tokens_, confidence_, work, st);
    if (!fast_) top_tokens(scratch_.logits, VOCAB, lanes * DS_BLOCK, 0, zero_, zero_, zero_, 1, pen_, values_, indices_, scratch_.err, st);
}
void DsBlockSource::record(int lanes, bool solo) {
    const auto st = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    check(cudaStreamSynchronize(st), "DSpark capture sync");
    GraphCapture<1> capture;
    capture.begin(0, device_, st, cudaStreamCaptureModeThreadLocal);
    pass(lanes, solo);
    capture.install(0, graphs_[solo][lanes]);
}
void DsBlockSource::record() {
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark record caller");
    RestoreDevice restore{caller};
    const auto held = lock();
    check(cudaSetDevice(device_), "DSpark device");
    for (int n = 1; n <= nlanes_ && !parts_.empty(); ++n) record_cards(n);
    for (const bool solo : {false, true})
        for (int n = 1; n <= nlanes_ && parts_.empty() && (!solo || (fast_ == 1 && remote_draft_stream_)); ++n)
            if (!graphs_[solo][n]) record(n, solo);
}

// A lab's: this draft with all that its blocks read, while nobody writes there
void DsBlockSource::keep(const std::vector<DsReq>& rq, const std::vector<int>& words, const std::vector<float>& confidence) {
    DraftRecord r;
    for (const auto& q : rq) r.pos.push_back(q.pos), r.anchor.push_back(q.anchor);
    r.words = words, r.confidence = confidence;
    r.rows.resize(r.row_count());
    auto* at = r.rows.data();
    std::vector<ds41_attn::Window> ring(DS_BLOCKS * DS_RING);
    check(cudaSetDevice(device_), "DSpark device");
    const auto st = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    for (const auto& q : rq) {
        const auto [p, bytes] = lane_state(q.lane);
        check(cudaMemcpyAsync(ring.data(), p, bytes, cudaMemcpyDeviceToHost, st), "DSpark record");
        check(cudaStreamSynchronize(st), "DSpark record");
        for (int b = 0; b < DS_BLOCKS; ++b)
            for (int k = DraftRecord::first(q.pos); k <= q.pos; ++k) *at++ = ring[size_t(b) * DS_RING + size_t(k % DS_RING)];
    }
    if (!record_->put(r)) record_.reset();
}

std::vector<DsReq> DsBlockSource::requests(const std::vector<BlockRequest>& asked) const {
    if (asked.empty() || asked.size() > size_t(DS_LANES)) throw std::runtime_error("DSpark: 1..6 requests");
    if (lost_) throw std::runtime_error("DSpark: a draft over the stage's cards has failed, and none after it can be trusted");
    std::vector<DsReq> rq;
    std::set<int> seen;
    for (const auto& r : asked) {
        if (r.lane < 0 || r.lane >= nlanes_ || r.pos < 0 || r.anchor < 0 || r.anchor >= VOCAB || !seen.insert(r.lane).second) throw std::runtime_error("DSpark: invalid request");
        rq.push_back({r.lane, r.pos, r.anchor});
    }
    return rq;
}
DsBlockSource::Flight& DsBlockSource::flight(int lanes) {
    Flight& f = flights_[next_];
    if (f.lanes) land(f);
    next_ = (next_ + 1) % FLIGHTS;
    f.lanes = lanes, f.first = !(split_ ? parts_[0].graphs[lanes] : helped(lanes) ? help_.mine[lanes][0] : front_[lanes]);
    return f;
}
void DsBlockSource::launch_over(int L, Flight& f, bool counted) {
    const auto t0 = std::chrono::steady_clock::now();
    if (pass_ + 1 >= pass_end) begin_passes();
    *f.pass = ++pass_;
    split_ ? launch_split(L, f, counted) : launch_cards(L, f);
    ask_back(L, f);
    launch_ms_[L] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ++launched_[L];
}
void DsBlockSource::land(Flight& f) {
    f.lanes = 0, f.dropped = false;
    lost_ = true;   // (whatever throws here: no draft after this one can be trusted)
    wait_cards(f.end);
    const unsigned err = f.got->err;
    if (err & 1u) throw std::runtime_error("DSpark: a card did not come to the draft in 10 s, or gave another one up (device error " + std::to_string(err) + ")");
    if (err) throw std::runtime_error("DSpark: device error " + std::to_string(err));
    lost_ = false;
}
// A draft over the stage's cards, launched whole with its results' way to the host behind it. The lock is the caller's.
void DsBlockSource::ask(const std::vector<DsReq>& rq) {
    const int L = int(rq.size());
    if (split_ && given_rows) throw std::runtime_error("DSpark: given rows go with the blocks on one card");
    check(cudaSetDevice(device_), "DSpark device");
    Flight& f = flight(L);
    lost_ = true;   // (whatever throws while it is launched)
    std::copy(rq.begin(), rq.end(), reqs_host_);
    const Fetch asked{reqs_, reqs_host_, L * sizeof(DsReq)};
    if (fetch_) fetch(&asked, 1, stream_);
    else check(cudaMemcpyAsync(asked.dst, asked.host, asked.bytes, cudaMemcpyHostToDevice, stream_), "DSpark requests");
    try {
        record_cards(L);
    } catch (const NoGraphRoom&) {}   // (that card's kernels one by one then)
    launch_over(L, f, false);
    begun_ = int(&f - flights_);
    lost_ = false;
}
int DsBlockSource::follow(const CardCount* count, const CardLists& lists, int L, const std::vector<cudaEvent_t>& behind) {
    if (parts_.empty() || L < 1 || L > nlanes_) throw std::logic_error("DSpark: a draft behind a window needs the stage's cards and 1 to " + std::to_string(nlanes_) + " lanes");
    if (lost_) throw std::runtime_error("DSpark: a draft over the stage's cards has failed, and none after it can be trusted");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark draft caller");
    RestoreDevice restore{caller};
    check(cudaSetDevice(device_), "DSpark device");
    Flight& f = flight(L);
    lost_ = true;
    try {
        record_cards(L);
    } catch (const NoGraphRoom&) {}
    for (const auto e : behind) check(cudaStreamWaitEvent(stream_, e, 0), "DSpark waits for the cards' lists");
    card_count(count, lists, reqs_, stream_);
    ring_keep(lanes, reqs_, L, {aside_, aside_pos_}, stream_);   // (this card's: every card that keeps the rings has the same)
    if (split_) {   // (the others are through with what they had, `behind` says so: nobody reads there now)
        DsHandOut to{};
        for (size_t c = 0; c < parts_.size(); ++c) to.rows[c] = split_->card[c].rows, to.e[c] = parts_[c].p.meet.e, to.reqs[c] = c ? split_->card[c].reqs : nullptr;
        dspark_hand_out(w_, to, int(parts_.size()), reqs_, L, stream_);
    }
    check(cudaMemcpyAsync(f.got->asked, reqs_, size_t(L) * sizeof(DsReq), cudaMemcpyDeviceToHost, stream_), "DSpark's own requests");
    launch_over(L, f, true);
    lost_ = false;
    return int(&f - flights_);
}
DsBlockSource::Followed DsBlockSource::followed(int which) {
    if (which < 0 || which >= FLIGHTS || !flights_[which].lanes) throw std::logic_error("DSpark: no such draft is on its way");
    Flight& f = flights_[which];
    const int L = f.lanes;
    land(f);
    if (f.first && weights_) say_free(L);
    Followed r;
    for (int l = 0; l < L; ++l) r.asked.push_back({f.got->asked[l].lane, f.got->asked[l].pos, f.got->asked[l].anchor});
    r.drafts = told(L, f.got->tokens, f.got->confidence, nullptr, nullptr), r.end = f.end;
    return r;
}
void DsBlockSource::drop(int which) {
    if (which < 0 || which >= FLIGHTS || !flights_[which].lanes) throw std::logic_error("DSpark: no such draft is on its way");
    flights_[which].dropped = true;
}
void DsBlockSource::land_dropped() {
    for (auto& f : flights_)
        if (f.lanes && f.dropped) land(f);
}
void DsBlockSource::put_back(const std::vector<int>& which) {
    if (which.empty()) return;
    if (!aside_ || which.size() > size_t(DS_LANES)) throw std::logic_error("DSpark: nothing was put aside for so many lanes");
    RingLanes r{};
    for (const int lane : which) {
        if (lane < 0 || lane >= nlanes_) throw std::logic_error("DSpark: no lane " + std::to_string(lane));
        r.lane[r.n++] = lane;
    }
    const auto held = lock();
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark rings caller");
    RestoreDevice restore{caller};
    check(cudaSetDevice(device_), "DSpark device");
    RingCards on;
    for (size_t c = 0; c == 0 || (c < parts_.size() && rings_on(int(c))); ++c) on.rings[on.cards++] = c ? split_->card[c].rings : rings;
    ring_back(on, r, {aside_, aside_pos_}, stream_);   // (that draft is through on every card by then: this card's part of it ended with sums that they all had a part in, behind their rings)
    if (on.cards < 2) return;
    check(cudaEventRecord(back_, stream_), "DSpark rings are back");   // what the other cards do with their rings from here on, a reset or a copy, comes behind it
    for (int c = 1; c < on.cards; ++c) {
        check(cudaSetDevice(parts_[size_t(c)].at.device), "DSpark card");
        check(cudaStreamWaitEvent(parts_[size_t(c)].at.stream, back_, 0), "DSpark card waits for its rings");
    }
}
bool DsBlockSource::begin(const std::vector<BlockRequest>& asked) {
    if (parts_.empty()) return false;
    const auto rq = requests(asked);
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark draft caller");
    RestoreDevice restore{caller};
    const auto held = lock();
    ask(rq);
    return true;
}
std::vector<BlockDraft> DsBlockSource::take() {
    if (begun_ < 0) throw std::logic_error("DSpark: no draft has begun");
    Flight& f = flights_[std::exchange(begun_, -1)];
    const int L = f.lanes;
    land(f);
    if (f.first && weights_) say_free(L);
    return told(L, f.got->tokens, f.got->confidence, nullptr, nullptr);
}
void DsBlockSource::say_free(int L) const {
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark draft caller");
    RestoreDevice restore{caller};
    check(cudaSetDevice(device_), "DSpark device");
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "DSpark free after graph warmup");
    std::fprintf(stderr, "ds41 DSpark CUDA %d: observed free %zu B after first %d-lane draft graph replay\n", device_, free, L);
}
std::vector<BlockDraft> DsBlockSource::told(int L, const int* tokens, const float* confidence, const float* values, const int* candidates) const {
    std::vector<BlockDraft> out{size_t(L)};
    for (int l = 0; l < L; ++l)
        for (int j = 0; j < DS_BLOCK; ++j) {
            const int row = l * DS_BLOCK + j;
            BlockPosition p;
            p.token = tokens[row], p.acceptance = block_acceptance(confidence[row]);
            for (int k = 0; values && k < TOPK_N; ++k) p.candidates.emplace_back(values[row * TOPK_N + k], candidates[row * TOPK_N + k]);
            out[size_t(l)].push_back(std::move(p));
        }
    return out;
}

std::vector<BlockDraft> DsBlockSource::draft(const std::vector<BlockRequest>& asked_now) {
    const auto rq = requests(asked_now);
    const int L = int(rq.size());
    const auto held = lock();
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark draft caller");
    RestoreDevice restore{caller};
    if (!parts_.empty()) {
        ask(rq);
        const Got& got = *flights_[begun_].got;
        auto out = take();
        if (record_ && record_->turn()) keep(rq, {got.tokens, got.tokens + L * DS_BLOCK}, {got.confidence, got.confidence + L * DS_BLOCK});
        return out;
    }
    if (remote_draft_stream_) {
        // A seed stream captured in a graph does not itself report that graph's work. Wait for the joined head
        // stream before using the owner's seed scratch/rings. The engine joins reset/restore before a lane is
        // eligible to draft, and it calls draft synchronously before it enqueues another seed for these rings.
        check(cudaSetDevice(tap_device_), "DSpark tap device");
        check(cudaStreamSynchronize(tap_stream_), "DSpark seed before draft");
    }
    check(cudaSetDevice(device_), "DSpark device");
    const auto draft_stream = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    std::vector<int> ids(L * DS_BLOCK), idx(L * DS_BLOCK * TOPK_N);
    std::vector<float> cf(ids.size()), v(idx.size());
    unsigned err = 0;
    DrainOnError drain{draft_stream};  // keep request/result storage alive if a later CUDA call fails
    std::copy(rq.begin(), rq.end(), reqs_host_);
    const Fetch asked{reqs_, reqs_host_, L * sizeof(DsReq)};
    if (fetch_) fetch(&asked, 1, draft_stream);
    else check(cudaMemcpyAsync(asked.dst, asked.host, asked.bytes, cudaMemcpyHostToDevice, draft_stream), "DSpark requests");
    // Local drafting shares the head's stream, where nothing else runs beside it: its scratch has the whole grid already.
    const bool solo = fast_ == 1 && alone_ && remote_draft_stream_;
    auto& graph = graphs_[solo][L];
    const bool first = !graph;
    if (first) try {
        record(L, solo);
    } catch (const NoGraphRoom&) {}   // (its kernels one by one then)
    if (graph) check(cudaGraphLaunch(graph, draft_stream), "DSpark launch");
    else pass(L, solo);
    check(cudaMemcpyAsync(ids.data(), tokens_, ids.size() * 4, cudaMemcpyDeviceToHost, draft_stream), "DSpark tokens");
    check(cudaMemcpyAsync(cf.data(), confidence_, cf.size() * 4, cudaMemcpyDeviceToHost, draft_stream), "DSpark confidence");
    if (!fast_) {
        check(cudaMemcpyAsync(idx.data(), indices_, idx.size() * 4, cudaMemcpyDeviceToHost, draft_stream), "DSpark candidates");
        check(cudaMemcpyAsync(v.data(), values_, v.size() * 4, cudaMemcpyDeviceToHost, draft_stream), "DSpark logits");
    }
    check(cudaMemcpyAsync(&err, scratch_.err, 4, cudaMemcpyDeviceToHost, draft_stream), "DSpark error");
    check(cudaStreamSynchronize(draft_stream), "DSpark finish");
    drain.stream = nullptr;
    if (err) throw std::runtime_error("DSpark: device error " + std::to_string(err));
    if (first && weights_) say_free(L);
    if (record_ && record_->turn()) keep(rq, ids, cf);
    return told(L, ids.data(), cf.data(), fast_ ? nullptr : v.data(), idx.data());
}
}
