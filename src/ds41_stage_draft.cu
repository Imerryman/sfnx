#include "ds41_stage_draft.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include <cstring>
#include <future>
#include <set>
#include <string>
namespace fnx::ds41 {
namespace {
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 split draft, ") + what + ": " + cudaGetErrorString(e));
}
constexpr size_t EMB_ROW = size_t(N) / 32 * 34;
constexpr unsigned PASS_END = 0xffffffu;   // the ring's tags have room for as many (ds41_ring.cuh)
struct In {   // a pass's requests: rows are the noise token's embedding, then each lane's anchor's
    DsReq reqs[DS_LANES];
    unsigned pass = 0, pad = 0;
    uint8_t rows[DS_LANES + 1][EMB_ROW];
};
struct Out {
    int tokens[DS_ROWS];
    float confidence[DS_ROWS];
    unsigned err;
};
struct Caller {   // the thread's card, put back
    int device = 0;
    Caller() { cudaGetDevice(&device); }
    ~Caller() { cudaSetDevice(device); }
};
size_t up(size_t bytes) { return (bytes + 255) / 256 * 256; }
// A memset, or a copy from ordinary memory, runs on the card's default stream and may return before it is through; ours do not wait for that one.
void landed() { check(cudaStreamSynchronize(0), "its memory in place"); }
}

struct DsStageSource::Part final : DsSeeds {
    Card at;
    int nlanes;
    char* base = nullptr;
    size_t bytes = 0, used = 0;
    std::unique_ptr<DsparkDev> weights;
    DsparkW w;
    DsScratch scratch;
    ds41_attn::Window* rings = nullptr;
    DsLane* lanes = nullptr;
    In *in = nullptr, *in_host = nullptr;
    Out *out = nullptr, *out_host = nullptr;
    cudaEvent_t done = nullptr;
    cudaGraphExec_t graphs[DS_LANES + 1] = {};
    const bool fetched = env_int("FNX_DS41_FETCH", 0) == 1;   // small arrays from the host by a kernel (ds41_kernels.hpp)

    template <class T> T* take(size_t n) {
        T* p = reinterpret_cast<T*>(base + used);
        used += up(n * sizeof(T));
        if (base && used > bytes) throw std::logic_error("ds41 split draft: more buffers than counted");
        return p;
    }
    size_t ring_words() const { return size_t(nlanes) * DS_BLOCKS * DS_RING; }
    void carve() {   // (with no base: what it takes)
        used = 0;
        rings = take<ds41_attn::Window>(ring_words());
        lanes = take<DsLane>(size_t(nlanes));
        char* work = take<char>(dspark_scratch_bytes());
        if (base) scratch = dspark_scratch(work);
        taps = take<float>(DS_SEED_ROWS * DS_TAP_W);
        tap = take<float>(DS_SEED_ROWS * N);
        seed_rows = take<DsSeedRow>(DS_SEED_ROWS);
        in = take<In>(1);
        out = take<Out>(1);
        w.ring.in = take<unsigned long long>(ring_in_words(at.part.count, DS_ROWS));
        w.ring.ag = take<unsigned long long>(ring_ag_words(DS_ROWS));
        w.meet.box[at.part.card] = take<unsigned long long>(DS_MEET_WORDS);
    }
    Part(const Card& c, int n) : at(c), nlanes(n) {}
    Part(const Gguf& ds, const Gguf& main, const Card& c, int n, bool mx_split) : at(c), nlanes(n) {
        check(cudaSetDevice(at.device), "its card");
        weights = std::make_unique<DsparkDev>(ds, main, false, mx_split, &at.part, at.head);
        w = weights->w;
        carve();
        bytes = used;
        check(cudaMalloc(&base, bytes), "its buffers");
        carve();
        check(cudaMemset(base, 0, bytes), "clearing its buffers");
        std::vector<DsLane> host(static_cast<size_t>(n));
        for (int l = 0; l < n; ++l)
            for (int b = 0; b < DS_BLOCKS; ++b) host[size_t(l)].ring[b] = rings + (l * DS_BLOCKS + b) * DS_RING;
        check(cudaMemcpy(lanes, host.data(), size_t(n) * sizeof(DsLane), cudaMemcpyHostToDevice), "its lanes");
        dspark_prepare(scratch);
        landed();
        check(cudaHostAlloc(&in_host, sizeof(In), cudaHostAllocWriteCombined), "its requests");
        check(cudaHostAlloc(&out_host, sizeof(Out), 0), "its results");
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "its event");
        w.embd = in->rows;
        w.embd_by_lane = true;
        w.pass = &in->pass;
        w.ring.card = w.meet.card = at.part.card;
        w.ring.count = w.meet.count = at.part.count;
        w.ring.pitch = DS_ROWS;
        w.ring.mode = ring_mode_option();
        w.ring.err = w.meet.err = scratch.err;
    }
    ~Part() override {
        if (!base) return;
        Caller caller;
        const auto status = cudaSetDevice(at.device) == cudaSuccess ? cudaStreamSynchronize(at.stream) : cudaErrorInvalidDevice;
        if (status != cudaSuccess) cuda_cleanup_fatal("cannot drain a split draft", status);
        for (auto& g : graphs) destroy_graph_exec(g);
        if (done) cudaEventDestroy(done);
        if (in_host) cudaFreeHost(in_host);
        if (out_host) cudaFreeHost(out_host);
        cudaFree(base);
    }
    void seed_from_trunk(int rows, const float* trunk_taps, const DsSeedRow* trunk_rows) override {
        dspark_seed(w, lanes, trunk_rows, rows, trunk_taps, scratch, at.stream);
    }
    void reset(int lane, cudaStream_t st) override {
        const auto [p, n] = lane_state(lane);
        check(cudaMemsetAsync(p, 0, n, st), "clearing a lane");
    }
    std::pair<char*, size_t> lane_state(int lane) const override {
        if (lane < 0 || lane >= nlanes) throw std::runtime_error("ds41 split draft: no lane " + std::to_string(lane));
        const size_t n = size_t(DS_BLOCKS) * DS_RING * sizeof(*rings);
        return {reinterpret_cast<char*>(rings) + size_t(lane) * n, n};
    }
    void pass(int L) {   // the kernels for the first L requests
        check(cudaMemsetAsync(scratch.err, 0, sizeof(unsigned), at.stream), "its error word");
        dspark_draft(w, lanes, in->reqs, L, out->tokens, out->confidence, scratch, at.stream);
        check(cudaMemcpyAsync(&out->err, scratch.err, sizeof(unsigned), cudaMemcpyDeviceToDevice, at.stream), "its error word");
    }
    void record(int L) {
        if (graphs[L]) return;
        check(cudaSetDevice(at.device), "its card");
        check(cudaStreamSynchronize(at.stream), "its stream before a capture");
        GraphCapture<1> capture;
        capture.begin(0, at.device, at.stream, cudaStreamCaptureModeThreadLocal);
        pass(L);
        capture.install(0, graphs[L]);
    }
    void launch(int L) {
        check(cudaSetDevice(at.device), "its card");
        const Fetch asked{in, in_host, offsetof(In, rows) + size_t(L + 1) * EMB_ROW};
        if (fetched) fetch(&asked, 1, at.stream);
        else check(cudaMemcpyAsync(asked.dst, asked.host, asked.bytes, cudaMemcpyHostToDevice, at.stream), "its requests");
        if (graphs[L]) check(cudaGraphLaunch(graphs[L], at.stream), "its graph");
        else pass(L);
        check(cudaMemcpyAsync(out_host, out, sizeof(Out), cudaMemcpyDeviceToHost, at.stream), "its results");
        check(cudaEventRecord(done, at.stream), "its event");
    }
};

DsStageSource::DsStageSource(const Gguf& ds, const Gguf& main, const std::vector<Card>& cards, int lanes, bool mx_split) : main_(main), nlanes_(lanes) {
    if (lanes < 1 || lanes > DS_LANES || (cards.size() != 2 && cards.size() != 4)) throw std::runtime_error("ds41 split draft: 1 to 6 lanes on two or four cards");
    const Tensor& emb = main.t("token_embd.weight");
    if (emb.type != T_Q8_0 || emb.ne[0] != N || emb.ne[1] != VOCAB) throw std::runtime_error("ds41 split draft: a Q8_0 embedding");
    Caller caller;
    std::vector<std::future<std::unique_ptr<Part>>> made;
    for (const auto& c : cards) made.push_back(std::async(std::launch::async, [&, c] { return std::make_unique<Part>(ds, main, c, lanes, mx_split); }));
    for (auto& f : made) parts_.push_back(f.get());
    const int n = int(parts_.size());
    for (int c = 0; c < n; ++c) {
        auto& p = *parts_[size_t(c)];
        if (p.at.part.card != c || p.at.part.count != n) throw std::runtime_error("ds41 split draft: its cards out of order");
        check(cudaSetDevice(p.at.device), "its card");
        for (int k = 0; k < n; ++k) {
            auto& o = *parts_[size_t(k)];
            if (k != c)
                if (const auto e = cudaDeviceEnablePeerAccess(o.at.device, 0); e != cudaErrorPeerAccessAlreadyEnabled) check(e, "its cards reaching each other");
            p.w.ring.peer_in[k] = o.w.ring.in;
            p.w.ring.peer_ag[k] = o.w.ring.ag;
            p.w.meet.box[k] = o.w.meet.box[k];
        }
        const auto& next = *parts_[size_t((c + 1) % n)];
        p.w.ring.next_in = next.w.ring.in;
        p.w.ring.next_ag = next.w.ring.ag;
    }
    cudaGetLastError();
}
DsStageSource::~DsStageSource() = default;
void DsStageSource::record() {
    Caller caller;
    const auto held = lock();
    for (int L = 1; L <= nlanes_; ++L)
        for (auto& p : parts_) p->record(L);
}
DsSeeds& DsStageSource::seeds(int card) { return *parts_.at(size_t(card)); }
const DsScratch& DsStageSource::scratch(int card) const { return parts_.at(size_t(card))->scratch; }
const float* DsStageSource::confidences(int card) const { return parts_.at(size_t(card))->out->confidence; }
size_t DsStageSource::weight_bytes(int card) const { return parts_.at(size_t(card))->weights->bytes; }
size_t DsStageSource::buffer_bytes(int card) const { return parts_.at(size_t(card))->bytes; }
size_t DsStageSource::buffers_for(int lanes, int cards) {
    Card c;
    c.part.count = cards;
    Part p(c, lanes);
    p.carve();
    return p.used;
}

// The tags start again: what the rings and boxes hold is cleared with every card idle.
void DsStageSource::restart() {
    for (auto& p : parts_) {
        check(cudaSetDevice(p->at.device), "its card");
        check(cudaStreamSynchronize(p->at.stream), "its stream");
    }
    for (auto& p : parts_) {
        check(cudaSetDevice(p->at.device), "its card");
        check(cudaMemset(p->w.ring.in, 0, ring_in_words(p->at.part.count, DS_ROWS) * 8), "clearing its ring");
        check(cudaMemset(p->w.ring.ag, 0, ring_ag_words(DS_ROWS) * 8), "clearing its ring");
        check(cudaMemset(p->w.meet.box[p->at.part.card], 0, DS_MEET_WORDS * 8), "clearing its boxes");
        landed();
    }
    pass_ = 0;
}

std::vector<BlockDraft> DsStageSource::draft(const std::vector<BlockRequest>& requests) {
    const int L = int(requests.size());
    std::set<int> seen;
    for (const auto& r : requests)
        if (r.lane < 0 || r.lane >= nlanes_ || r.pos < 0 || r.anchor < 0 || r.anchor >= VOCAB || !seen.insert(r.lane).second) throw std::runtime_error("ds41 split draft: invalid request");
    if (L < 1 || L > DS_LANES) throw std::runtime_error("ds41 split draft: 1 to 6 requests");
    Caller caller;
    const uint8_t* emb = main_.t("token_embd.weight").data;
    {
        const auto held = lock();   // (only while it is launched: a bulk read's launches come after all of a pass, on every card alike)
        if (pass_ + 1 >= PASS_END) restart();
        ++pass_;
        for (auto& p : parts_) {
            auto& in = *p->in_host;
            for (int l = 0; l < L; ++l) in.reqs[l] = {requests[size_t(l)].lane, requests[size_t(l)].pos, requests[size_t(l)].anchor};
            in.pass = pass_;
            std::memcpy(in.rows[0], emb + size_t(DS_NOISE) * EMB_ROW, EMB_ROW);
            for (int l = 0; l < L; ++l) std::memcpy(in.rows[l + 1], emb + size_t(requests[size_t(l)].anchor) * EMB_ROW, EMB_ROW);
        }
        try {
            for (auto& p : parts_) p->record(L);
        } catch (const NoGraphRoom&) {}   // (that card launches the kernels one by one: the same ones in the same order)
        for (auto& p : parts_) p->launch(L);
    }
    unsigned err = 0;
    for (auto& p : parts_) {
        check(cudaEventSynchronize(p->done), "waiting for it");
        err |= p->out_host->err;
    }
    if (err) throw std::runtime_error("ds41 split draft: device error " + std::to_string(err));
    const Out& got = *parts_[0]->out_host;
    std::vector<BlockDraft> out(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l)
        for (int j = 0; j < DS_BLOCK; ++j) {
            BlockPosition p;
            p.token = got.tokens[l * DS_BLOCK + j];
            p.acceptance = block_acceptance(got.confidence[l * DS_BLOCK + j]);
            out[size_t(l)].push_back(std::move(p));
        }
    return out;
}

DsShadowSource::DsShadowSource(std::shared_ptr<DsBlockSource> drafts, int device, std::shared_ptr<DsStageSource> shadow, std::vector<int> devices, const std::string& path)
    : drafts_(std::move(drafts)), shadow_(std::move(shadow)), device_(device), devices_(std::move(devices)), out_(std::fopen(path.c_str(), "a")) {
    if (!out_) throw std::runtime_error("FNX_DS41_DRAFT_SHADOW: cannot write " + path);
    std::fprintf(out_, "# an Engine: lane, position, the token there; the draft over one card, token and confidence five times; over %zu cards, the same\n", devices_.size());
}
DsShadowSource::~DsShadowSource() { std::fclose(out_); }
std::vector<BlockDraft> DsShadowSource::draft(const std::vector<BlockRequest>& requests) {
    const auto out = drafts_->draft(requests);
    Caller caller;
    const auto quiet = [](int device) {   // (nothing here need be quick)
        check(cudaSetDevice(device), "a shadow's card");
        check(cudaDeviceSynchronize(), "a shadow's card at rest");
    };
    quiet(device_);
    for (const auto& r : requests) {
        const auto [from, bytes] = drafts_->lane_state(r.lane);
        for (size_t c = 0; c < devices_.size(); ++c) {
            const auto [to, room] = shadow_->seeds(int(c)).lane_state(r.lane);
            if (room != bytes) throw std::logic_error("ds41 split draft: a shadow with other rings");
            quiet(devices_[c]);
            check(devices_[c] == device_ ? cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToDevice) : cudaMemcpyPeer(to, devices_[c], from, device_, bytes), "a shadow's rings");
            quiet(devices_[c]);
        }
    }
    const auto other = shadow_->draft(requests);
    for (size_t l = 0; l < requests.size(); ++l) {
        std::fprintf(out_, "%d %d %d", requests[l].lane, requests[l].pos, requests[l].anchor);
        for (const auto* d : {&out[l], &other[l]})
            for (const auto& p : *d) std::fprintf(out_, " %d %.5f", p.token, double(p.acceptance));
        std::fprintf(out_, "\n");
    }
    std::fflush(out_);
    return out;
}
}
