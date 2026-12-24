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
template<class T> T* DsBlockSource::alloc(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "DSpark allocation");
    std::shared_ptr<void> allocation(p, [device = device_](void* q) { if (cudaSetDevice(device) == cudaSuccess) cudaFree(q); });
    allocations_.push_back(std::move(allocation));
    buffer_bytes_ += n * sizeof(T);
    return p;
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
    }
    if (tap_status != cudaSuccess) cuda_cleanup_fatal("cannot drain DSpark tap stream", tap_status);
    if (owner_status != cudaSuccess) cuda_cleanup_fatal("cannot retire DSpark graphs", owner_status);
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

// The kernels of a draft for the first `lanes` requests.
void DsBlockSource::pass(int lanes, bool solo) {
    const auto st = remote_draft_stream_ ? remote_draft_stream_ : stream_;
    check(cudaMemsetAsync(scratch_.err, 0, 4, st), "DSpark errors");
    DsScratch work = scratch_;
    if (solo) work.hc = scratch_.hc_solo;
    dspark_draft(w_, this->lanes, reqs_, lanes, tokens_, confidence_, work, st);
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
    for (const bool solo : {false, true})
        for (int n = 1; n <= nlanes_ && (!solo || (fast_ == 1 && remote_draft_stream_)); ++n)
            if (!graphs_[solo][n]) record(n, solo);
    for (int rows = 1; behind_ && seed_stream_ && rows <= SEED_GRAPHS; ++rows)
        if (!seed_graphs_[rows]) record_seed(rows);
}

std::vector<BlockDraft> DsBlockSource::draft(const std::vector<BlockRequest>& requests){
    const int L=int(requests.size());if(L<1||L>DS_LANES)throw std::runtime_error("DSpark: 1..6 requests");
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
    // Local drafting shares the head's stream, where nothing else runs beside it: its scratch has the whole grid already.
    const bool solo = fast_ == 1 && alone_ && remote_draft_stream_;
    auto& graph = graphs_[solo][L];
    const bool first = !graph;
    if (first) try {
        record(L, solo);
    } catch (const NoGraphRoom&) {}   // (its kernels one by one then)
    if (graph) check(cudaGraphLaunch(graph, draft_stream), "DSpark launch");
    else pass(L, solo);
    check(cudaMemcpyAsync(ids.data(),tokens_,ids.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark tokens");
    check(cudaMemcpyAsync(cf.data(),confidence_,cf.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark confidence");
    if (!fast_) {
        check(cudaMemcpyAsync(idx.data(),indices_,idx.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark candidates");
        check(cudaMemcpyAsync(v.data(),values_,v.size()*4,cudaMemcpyDeviceToHost,draft_stream),"DSpark logits");
    }
    check(cudaMemcpyAsync(&err,scratch_.err,4,cudaMemcpyDeviceToHost,draft_stream),"DSpark error");
    check(cudaStreamSynchronize(draft_stream),"DSpark finish");
    drain.stream = nullptr;
    if(err)throw std::runtime_error("DSpark: device error "+std::to_string(err));
    if (first && weights_) {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "DSpark free after graph warmup");
        std::fprintf(stderr, "ds41 DSpark CUDA %d: observed free %zu B after first %d-lane draft graph replay\n", device_, free, L);
    }
    std::vector<BlockDraft> out(L);
    for(int l=0;l<L;++l)for(int j=0;j<DS_BLOCK;++j){int row=l*DS_BLOCK+j;BlockPosition p;p.token=ids[row];p.acceptance=block_acceptance(cf[row]);if(!fast_)for(int k=0;k<TOPK_N;++k)p.candidates.emplace_back(v[row*TOPK_N+k],idx[row*TOPK_N+k]);out[l].push_back(std::move(p));}
    return out;
}
}
