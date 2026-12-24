#include "ds41_block.hpp"
#include "ds41_prefill_plan.hpp"
#include "graph_capture.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <cstdio>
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
    weights_=std::make_unique<DsparkDev>(ds,main,false,mx_split);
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
    if (draw_) draw_init();
}
void DsBlockSource::draw_init() {
    draws_ = alloc<Draw>(DS_LANES);
    mass_ = alloc<Mass>(size_t(DS_ROWS) * DS_MK_BLOCKS);
    static_assert(DS_DRAW_ROOM == DS_LANES * sizeof(Draw) + size_t(DS_ROWS) * DS_MK_BLOCKS * sizeof(Mass));   // (what the load plan counts, dspark_buffer_bytes)
    check(cudaMemset(draws_, 0, DS_LANES * sizeof(Draw)), "DSpark draws");
    check(cudaStreamSynchronize(0), "DSpark draws");
    check(cudaHostAlloc(&draws_host_, DS_LANES * sizeof(Draw), cudaHostAllocPortable), "DSpark draw staging");
    check(cudaHostAlloc(&rows_host_, size_t(nlanes_) * DS_BLOCK * VOCAB * sizeof(float), cudaHostAllocPortable), "DSpark rows' staging");
    check(cudaStreamCreateWithFlags(&rows_stream_, cudaStreamNonBlocking), "DSpark rows' stream");
    drawn_.resize(size_t(nlanes_));
    for (Drawn& d : drawn_) check(cudaEventCreateWithFlags(&d.copied, cudaEventDisableTiming), "DSpark rows' event");
}
DsBlockSource::~DsBlockSource() {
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
        if (behind_ && seed_stream_) {
            const auto status = cudaStreamSynchronize(seed_stream_);
            if (owner_status == cudaSuccess) owner_status = status;
        }
        for (auto& graph : seed_graphs_) {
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
        if (status == cudaSuccess && q.ready) cudaEventDestroy(q.ready);
        if (owner_status == cudaSuccess) owner_status = status;
    }
    if (!parts_.empty()) cudaSetDevice(device_);
    if (pass_host_) cudaFreeHost(pass_host_);
    if (tap_status != cudaSuccess) cuda_cleanup_fatal("cannot drain DSpark tap stream", tap_status);
    if (owner_status != cudaSuccess) cuda_cleanup_fatal("cannot retire DSpark graphs", owner_status);
    if (rows_stream_) {
        const auto status = cudaStreamSynchronize(rows_stream_);
        if (owner_status == cudaSuccess) owner_status = status;
        cudaStreamDestroy(rows_stream_);
    }
    for (Drawn& d : drawn_) if (d.copied) cudaEventDestroy(d.copied);
    if (draws_host_) cudaFreeHost(draws_host_);
    if (rows_host_) cudaFreeHost(rows_host_);
    if (remote_draft_stream_) cudaStreamDestroy(remote_draft_stream_);
    if (seed_done_) cudaEventDestroy(seed_done_);
    if (seed_stream_) cudaStreamDestroy(seed_stream_);
    if (pinned_) cudaFreeHost(pinned_);
    if (reqs_host_) cudaFreeHost(reqs_host_);
    allocations_.clear();
    weights_.reset();
}

std::pair<char*, size_t> DsBlockSource::lane_state(int lane) const {
    if (lane < 0 || lane >= nlanes_) throw std::runtime_error("DSpark: invalid state lane");
    return {reinterpret_cast<char*>(rings + lane * DS_BLOCKS * DS_RING), DS_BLOCKS * DS_RING * sizeof(*rings)};
}

void DsBlockSource::reset(int lane, cudaStream_t owner_stream) {
    const auto [p, bytes] = lane_state(lane);
    settle();
    check(cudaMemsetAsync(p, 0, bytes, owner_stream), "DSpark reset");
}

void DsBlockSource::seed(int T){dspark_seed(w_,lanes,seed_rows,T,taps,scratch_,stream_);}

void DsBlockSource::attach_taps(int device, cudaStream_t stream) {
    if (tap_stream_) throw std::runtime_error("DSpark: taps already attached");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark tap caller");
    RestoreDevice restore{caller};
    tap_device_ = device;
    tap_stream_ = stream;
    if (behind_) {
        if (device != device_ || stream != stream_) throw std::runtime_error("FNX_DS41_SEED_BEHIND=1 needs the drafter on the head's first card");
        check(cudaSetDevice(device_), "DSpark seed device");
        check(cudaStreamCreateWithFlags(&seed_stream_, cudaStreamNonBlocking), "DSpark seed stream");
        check(cudaEventCreateWithFlags(&seed_done_, cudaEventDisableTiming), "DSpark seed done event");
    }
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
    hc_prepare(scratch_.hc, fast_ == 2 ? HC_APART : 1);
}

void DsBlockSource::seed_from_trunk(int rows, const float* trunk_taps, const DsSeedRow* trunk_rows) {
    if (!tap_stream_ || rows < 1 || rows > WIDE_PROMPT) throw std::runtime_error("DSpark: invalid trunk seed window");
    if (tap_device_ == device_) {   // from wherever they lie: a window's are `taps`, a bulk read brings its own
        RestoreDevice restore{device_};
        check(cudaSetDevice(device_), "DSpark seed device");
        settle();
        dspark_seed(w_, lanes, trunk_rows, rows, trunk_taps, scratch_, stream_);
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

void DsBlockSource::SeedStreams::follow(cudaEvent_t results) { check(cudaStreamWaitEvent(s->seed_stream_, results, 0), "DSpark seed behind the results"); }
void DsBlockSource::SeedStreams::done() { check(cudaEventRecord(s->seed_done_, s->seed_stream_), "DSpark seed done"); }
void DsBlockSource::SeedStreams::wait() { check(cudaStreamWaitEvent(s->stream_, s->seed_done_, 0), "DSpark wait for the seed"); }

void DsBlockSource::seed_behind(int rows, cudaEvent_t results) {
    if (!behind_ || !seed_stream_ || rows < 1 || rows > WIDE_PROMPT) throw std::runtime_error("DSpark: invalid seed behind a window");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark seed caller");
    RestoreDevice restore{caller};
    check(cudaSetDevice(device_), "DSpark seed device");
    turn_.behind(results, [&] {
        // (recorded at the load with the windows' graphs; without one, kernel by kernel)
        if (rows <= SEED_GRAPHS && seed_graphs_[rows]) check(cudaGraphLaunch(seed_graphs_[rows], seed_stream_), "DSpark seed launch");
        else dspark_seed(w_, lanes, seed_rows, rows, taps, scratch_, seed_stream_);
    });
}

void DsBlockSource::settle() {
    if (!behind_ || !seed_stream_) return;
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark seed caller");
    RestoreDevice restore{caller};
    check(cudaSetDevice(device_), "DSpark seed device");
    turn_.settle();
}

void DsBlockSource::record_seed(int rows) {
    check(cudaStreamSynchronize(seed_stream_), "DSpark seed capture sync");
    GraphCapture<1> capture;
    capture.begin(0, device_, seed_stream_, cudaStreamCaptureModeThreadLocal);
    dspark_seed(w_, lanes, seed_rows, rows, taps, scratch_, seed_stream_);
    capture.install(0, seed_graphs_[rows]);
}

void DsBlockSource::join_seed() {
    if (!seed_open_) return;
    seed_open_ = false;
    RestoreDevice restore{tap_device_};
    check(cudaSetDevice(tap_device_), "DSpark tap device");
    check(cudaStreamWaitEvent(tap_stream_, seed_done_, 0), "DSpark join seed");
}

// ---- the head and the chain over the stage's cards (ds41_draft_cards.hpp)
void DsBlockSource::attach_cards(const Card& first, const std::vector<Card>& others, const uint16_t* w1, const uint16_t* w2) {
    const int count = 1 + int(others.size());
    if (!parts_.empty() || count < 2 || count > MEET_CARDS || !w1 || !w2) throw std::runtime_error("FNX_DS41_DRAFT_CARDS: two to four cards of a stage, once");
    if (first.device != device_ || remote_draft_stream_) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs the drafter on its stage's first card");
    if (!fast_ || !scratch_.ahead) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs FNX_DS41_DRAFT_AHEAD=1 and FNX_DS41_DRAFT_FAST=1 or 2");
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark cards caller");
    RestoreDevice restore{caller};
    std::vector<Card> cards{first};
    cards.insert(cards.end(), others.begin(), others.end());
    for (int c = 0, v = 0; c < count; v = cards[size_t(c++)].v1)
        if (cards[size_t(c)].v0 != v || cards[size_t(c)].v1 <= v || (c + 1 == count && cards[size_t(c)].v1 != VOCAB) || !cards[size_t(c)].stream || (c && !cards[size_t(c)].head.q))
            throw std::runtime_error("FNX_DS41_DRAFT_CARDS: the cards' words of the head have to follow each other and be all of them");
    std::vector<Part> made(static_cast<size_t>(count));   // (nothing is kept unless all of it is there; what was allocated goes with this object)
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
        check(cudaEventCreateWithFlags(&q.ready, cudaEventDisableTiming), "DSpark card's event");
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
    check(cudaHostAlloc(&pass_host_, sizeof(unsigned), cudaHostAllocPortable), "DSpark pass staging");
    parts_ = std::move(made);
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
    const auto one = [&](int device, cudaStream_t st, cudaGraphExec_t& graph, auto&& kernels) {
        if (graph) return;
        check(cudaSetDevice(device), "DSpark card");
        check(cudaStreamSynchronize(st), "DSpark capture sync");
        GraphCapture<1> capture;
        capture.begin(0, device, st, cudaStreamCaptureModeThreadLocal);
        kernels();
        capture.install(0, graph);
    };
    one(device_, stream_, front_[lanes], [&] { front(lanes); });
    for (size_t c = 0; c < parts_.size(); ++c) one(parts_[c].at.device, parts_[c].at.stream, parts_[c].graphs[lanes], [&] { part(c, lanes); });
    check(cudaSetDevice(device_), "DSpark device");
}
// The passes begin again: no card has a word left that would say the same
void DsBlockSource::begin_passes() {
    for (auto& q : parts_) {
        check(cudaSetDevice(q.at.device), "DSpark card");
        check(cudaStreamSynchronize(q.at.stream), "DSpark passes begin again");
    }
    for (auto& q : parts_) {
        check(cudaSetDevice(q.at.device), "DSpark card");
        check(cudaMemset(q.p.meet.box, 0, MEET_BOX * 8), "DSpark card's box");
        check(cudaStreamSynchronize(0), "DSpark card's box");
    }
    check(cudaSetDevice(device_), "DSpark device");
    pass_ = 0;
}
// Called with the stage's lock held (lock()), so what a bulk read or a window launches comes before all of this on every card, or behind all of it.
void DsBlockSource::launch_cards(int L) {
    if (pass_ + 1 >= pass_end) begin_passes();
    *pass_host_ = ++pass_;
    const auto run = [&](cudaGraphExec_t graph, cudaStream_t st, auto&& kernels) {
        if (graph) check(cudaGraphLaunch(graph, st), "DSpark launch");
        else kernels();   // (no room for the graph)
    };
    lost_ = true;   // (until all is launched: a card that lacks its part would let the others wait)
    const Fetch number{parts_[0].p.pass, pass_host_, 4};
    if (fetch_) fetch(&number, 1, stream_);   // (a copy would stand behind an expert on its way to this card)
    else check(cudaMemcpyAsync(number.dst, number.host, number.bytes, cudaMemcpyHostToDevice, stream_), "DSpark pass");
    run(front_[L], stream_, [&] { front(L); });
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
    lost_ = false;
}

// The kernels of a draft for the first `lanes` requests.
void DsBlockSource::pass(int lanes, bool solo) {
    const auto st = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    check(cudaMemsetAsync(scratch_.err, 0, 4, st), "DSpark errors");
    DsScratch work = scratch_;
    if (solo) work.hc = scratch_.hc_solo;
    if (draw_) work.draws = draws_, work.mass = mass_;
    if (given_rows) take_given(lanes, st), dspark_score(w_, lanes, tokens_, confidence_, work, st);
    else dspark_draft(w_, this->lanes, reqs_, lanes, tokens_, confidence_, work, st);
    if (ranked_) top_tokens(scratch_.logits, VOCAB, lanes * DS_BLOCK, 0, zero_, zero_, zero_, 1, pen_, values_, indices_, scratch_.err, st);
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
    for (int rows = 1; behind_ && seed_stream_ && rows <= SEED_GRAPHS; ++rows)
        if (!seed_graphs_[rows]) record_seed(rows);
}

std::vector<BlockDraft> DsBlockSource::draft(const std::vector<BlockRequest>& requests){
    const int L=int(requests.size());if(L<1||L>DS_LANES)throw std::runtime_error("DSpark: 1..6 requests");
    if (lost_) throw std::runtime_error("DSpark: a draft over the stage's cards has failed, and none after it can be trusted");
    const auto held = lock();
    int caller = -1;
    check(cudaGetDevice(&caller), "DSpark draft caller");
    RestoreDevice restore{caller};
    if (remote_draft_stream_) {
        // A seed stream captured in a graph does not itself report that graph's work. Wait for the joined head
        // stream before using the owner's seed scratch/rings. The engine joins reset/restore before a lane is
        // eligible to draft, and it calls draft synchronously before it enqueues another seed for these rings.
        check(cudaSetDevice(tap_device_), "DSpark tap device");
        check(cudaStreamSynchronize(tap_stream_), "DSpark seed before draft");
    }
    settle();
    check(cudaSetDevice(device_),"DSpark device");std::vector<DsReq> rq;std::set<int> seen;
    for(auto r:requests){if(r.lane<0||r.lane>=nlanes_||r.pos<0||r.anchor<0||r.anchor>=VOCAB||!seen.insert(r.lane).second)throw std::runtime_error("DSpark: invalid request");rq.push_back({r.lane,r.pos,r.anchor});}
    const auto draft_stream = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    std::vector<int> ids(L*DS_BLOCK),idx(L*DS_BLOCK*TOPK_N);std::vector<float> cf(ids.size()),v(idx.size());unsigned err=0;
    DrainOnError drain{draft_stream};  // keep request/result storage alive if a later CUDA call fails
    std::copy(rq.begin(),rq.end(),reqs_host_);
    const Fetch asked{reqs_,reqs_host_,L*sizeof(DsReq)};
    if(fetch_)fetch(&asked,1,draft_stream);
    else check(cudaMemcpyAsync(asked.dst,asked.host,asked.bytes,cudaMemcpyHostToDevice,draft_stream),"DSpark requests");
    bool draws = false;
    for (int l = 0; l < L; ++l) {
        const BlockDraw& d = requests[size_t(l)].draw;
        if (!(d.temperature >= 0) || !std::isfinite(d.temperature)) throw std::runtime_error("DSpark: a temperature that is none");
        if (d.temperature > 0 && !draw_) throw std::runtime_error("DSpark: drawn drafts need FNX_DS41_DRAW=1");
        draws = draws || d.temperature > 0;
        if (draw_) draws_host_[l] = {d.temperature > 0 ? 1 / d.temperature : 0.f, {uint32_t(d.key), uint32_t(d.key >> 32)}};
    }
    if (draw_) {
        const Fetch how{draws_, draws_host_, L * sizeof(Draw)};
        if (fetch_) fetch(&how, 1, draft_stream);
        else check(cudaMemcpyAsync(how.dst, how.host, how.bytes, cudaMemcpyHostToDevice, draft_stream), "DSpark draws");
        // The rows of the pass before are on their way to the host: this one writes over them.
        for (Drawn& d : drawn_) {
            if (d.kept) check(cudaStreamWaitEvent(draft_stream, d.copied, 0), "DSpark rows before the next pass");
            d.request = -1;
        }
    }
    // Local drafting shares the head's stream, where nothing else runs beside it: its scratch has the whole grid already.
    const bool solo = fast_ == 1 && alone_ && remote_draft_stream_;
    auto& graph = graphs_[solo][L];
    const bool first = parts_.empty() ? !graph : !front_[L];
    if (!parts_.empty()) {
        try {
            record_cards(L);
        } catch (const NoGraphRoom&) {}   // (that card's kernels one by one then)
        launch_cards(L);
    } else {
        if (first) try {
            record(L, solo);
        } catch (const NoGraphRoom&) {}   // (its kernels one by one then)
        if (graph) check(cudaGraphLaunch(graph, draft_stream), "DSpark launch");
        else pass(L, solo);
    }
    check(cudaMemcpyAsync(ids.data(),tokens_,ids.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark tokens");
    check(cudaMemcpyAsync(cf.data(),confidence_,cf.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark confidence");
    if (ranked_) {
        check(cudaMemcpyAsync(idx.data(),indices_,idx.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark candidates");
        check(cudaMemcpyAsync(v.data(),values_,v.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark logits");
    }
    std::vector<Mass> mass(draws ? size_t(L) * DS_BLOCK * DS_MK_BLOCKS : 0);
    if (draws) check(cudaMemcpyAsync(mass.data(), mass_, mass.size() * sizeof(Mass), cudaMemcpyDeviceToHost, draft_stream), "DSpark normalizers");
    check(cudaMemcpyAsync(&err,scratch_.err,4,cudaMemcpyDeviceToHost,draft_stream),"DSpark error");
    check(cudaStreamSynchronize(draft_stream),"DSpark finish");
    drain.stream = nullptr;
    if (err && !parts_.empty()) lost_ = true;
    if (err & 1u && !parts_.empty()) throw std::runtime_error("DSpark: a card did not come to the draft in 10 s, or gave another one up (device error " + std::to_string(err) + ")");
    if(err)throw std::runtime_error("DSpark: device error "+std::to_string(err));
    if (first && weights_) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "DSpark free after graph warmup");
        std::fprintf(stderr, "ds41 DSpark CUDA %d: observed free %zu B after first %d-lane draft graph replay\n", device_, free, L);
    }
    for (int l = 0; l < L && draws; ++l) {
        if (!(requests[size_t(l)].draw.temperature > 0)) continue;
        Drawn& d = drawn_[size_t(requests[size_t(l)].lane)];
        d.request = l, d.kept = 0, d.here = false, d.heat = draws_host_[l].heat;
        for (int j = 0; j < DS_BLOCK; ++j) d.log_mass[j] = log_mass(mass.data() + size_t(l * DS_BLOCK + j) * DS_MK_BLOCKS, DS_MK_BLOCKS);
    }
    std::vector<BlockDraft> out(L);
    for(int l=0;l<L;++l)for(int j=0;j<DS_BLOCK;++j){int row=l*DS_BLOCK+j;BlockPosition p;p.token=ids[row];p.acceptance=block_acceptance(cf[row]);if(ranked_)for(int k=0;k<TOPK_N;++k)p.candidates.emplace_back(v[row*TOPK_N+k],idx[row*TOPK_N+k]);out[l].push_back(std::move(p));}
    return out;
}

void DsBlockSource::keep(int lane, int places) {
    if (!draw_ || lane < 0 || lane >= nlanes_ || places < 0 || places > DS_BLOCK) throw std::runtime_error("DSpark: rows to keep of no drawn draft");
    Drawn& d = drawn_[size_t(lane)];
    if (d.request < 0) throw std::logic_error("DSpark: rows to keep of a pass that is gone");
    if (places) {
        int caller = -1;
        check(cudaGetDevice(&caller), "DSpark rows' caller");
        RestoreDevice restore{caller};
        check(cudaSetDevice(device_), "DSpark device");
        // (draft() has waited for its pass, so the rows are there: nothing for this stream to wait for)
        check(cudaMemcpyAsync(rows_host_ + size_t(lane) * DS_BLOCK * VOCAB, scratch_.logits + size_t(d.request) * DS_BLOCK * VOCAB, size_t(places) * VOCAB * sizeof(float),
                              cudaMemcpyDeviceToHost, rows_stream_), "DSpark rows to the host");
        check(cudaEventRecord(d.copied, rows_stream_), "DSpark rows on their way");
    }
    d.kept = places, d.request = -1;
}
std::vector<double> DsBlockSource::chances(int lane, int place, const std::vector<int>& tokens) {
    if (lane < 0 || lane >= nlanes_ || place < 0 || drawn_.empty() || place >= drawn_[size_t(lane)].kept) throw std::logic_error("DSpark: chances of a draft nobody kept");
    Drawn& d = drawn_[size_t(lane)];
    if (!d.here) check(cudaEventSynchronize(d.copied), "DSpark rows on the host");
    d.here = true;
    const float* row = rows_host_ + (size_t(lane) * DS_BLOCK + size_t(place)) * VOCAB;
    std::vector<double> q;
    for (int t : tokens) {
        if (t < 0 || t >= VOCAB) throw std::runtime_error("DSpark: a token outside the vocabulary");
        q.push_back(chance(row[t], d.heat, d.log_mass[place]));
    }
    return q;
}
}
