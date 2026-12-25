// The parts of the Engine (engine.hpp) that do not depend on the model, for every model's build: see engine_parts.hpp.
#include "engine_parts.hpp"
#include "modules.hpp"
#include "pipe_state.hpp"
#include "env.hpp"
#include "graph_capture.hpp"
#if FNX_DS41
#include "ds41_bulk.hpp"
#include "ds41_busy_clock.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_verify_timing.hpp"
#endif
#include "pipe.hpp"
#include "pipe_remote.hpp"   // ds41 WP5b
#include "xs_units.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace fnx {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s << 31;
        else {
            int ee = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; --ee; }
            u = (s << 31) | ((uint32_t) (ee + 127 - 14) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = (s << 31) | 0x7f800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// FNX_REC (pipe.hpp): the calls, a line each, "<microseconds since the first> <kind> <arguments>", flushed at once
namespace {
struct Rec {
    std::FILE* f = nullptr;
    std::mutex mu;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    Rec() {
        if (const char* p = std::getenv("FNX_REC"))
            if (!(f = std::fopen(p, "a"))) throw std::runtime_error(std::string("FNX_REC ") + p + ": cannot append to it");
    }
};
Rec& rec_file() {
    static Rec r;
    return r;
}
}  // namespace
bool rec_on() { return rec_file().f != nullptr; }
std::string rec_ints(const std::vector<int>& v) {
    std::string s = std::to_string(v.size());
    for (int x : v) s += " " + std::to_string(x);
    return s;
}
void rec_line(const std::string& line) {
    Rec& r = rec_file();
    if (!r.f) return;
    std::lock_guard<std::mutex> g(r.mu);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - r.t0).count();
    std::fprintf(r.f, "%.0f %s\n", us, line.c_str());
    std::fflush(r.f);
}

namespace {
// a state's pieces between a card and pageable host memory (laid end to end there), through the card's two
// page-locked halves in blocks of STAGE_BYTES: the copy engine fills (or empties) one half while the host copies the
// other. Pageable, because page-locked memory is mapped into every card: 2 MiB of each card's VRAM per GiB (64 MiB for
// 32 GiB, tools/pin_probe), 256 MiB for the 128 GiB cache, about what cards 0 and 1 have left
constexpr size_t STAGE_BYTES = (size_t) 32 << 20;
}  // namespace

// a window of T rows' graph slot for key, [s * (MAXT + 1) + T]: the size's slot holding it (hit), else the one to capture
// into, an empty one or else the least recently run. FNX_GRAPH_SLOTS slots a size (1..GSLOTS, default 1: one graph a
// size, at [T] as before; with pipeline stages one more than the windows in flight, stage_slots()), so windows that
// alternate between lane sets (lane groups) keep a graph each instead of capturing again. A batched window's lane
// tables are its slot's (Engine::gtab_). The 27B's layers still read [T], so it takes one slot a size.
// busy (pipeline stages): the slots of windows in flight, whose graphs and lane tables are not to be
// captured over
size_t graph_slot(int T, int s) { return (size_t) s * (MAXT + 1) + (size_t) T; }
size_t graph_pick(std::vector<CardBuf::GraphSlot>& v, int T, const std::vector<int>& key, bool& hit, const std::vector<size_t>* busy) {
    static_assert(CardBuf::GSLOTS == GRAPH_PLACES);
    static const int n = graph_slots();
    static unsigned long long clock = 0;
    auto held = [&](int k) { return busy && std::find(busy->begin(), busy->end(), graph_slot(T, k)) != busy->end(); };
    int empty = -1, lru = -1;
    for (int k = 0; k < n; ++k) {
        CardBuf::GraphSlot& g = v[graph_slot(T, k)];
        if (g.exec && g.key == key) {
            hit = true;
            g.used = ++clock;
            return graph_slot(T, k);
        }
        if (held(k)) continue;
        if (!g.exec) {
            if (empty < 0) empty = k;
        } else if (lru < 0 || g.used < v[graph_slot(T, lru)].used) {
            lru = k;
        }
    }
    if (empty < 0 && lru < 0)
        throw std::runtime_error("FNX_GRAPH_SLOTS: every graph slot of " + std::to_string(T) + " rows is held by a window in flight (raise it)");
    hit = false;
    const size_t at = graph_slot(T, empty >= 0 ? empty : lru);
    v[at].used = ++clock;
    return at;
}
size_t graph_pick(std::vector<CardBuf::GraphSlot>& v, int T, const std::vector<int>& key, bool& hit) { return graph_pick(v, T, key, hit, nullptr); }

// FNX_PAR_LAUNCH=1: step() and verify_rows() upload, launch and download on every card at once (CardPool), as verify()
// does, the graph captured before the uploads when the layout has none. Off (0, the default): one card after another,
// as before - which started the last card ~2.3 ms after the first on three cards (engine.hpp, pool_), every other card
// waiting at its first ring sum. The same graphs and inputs either way: byte for byte the same windows
bool par_launch() {
    static const bool on = [] {
        const long long v = env_int("FNX_PAR_LAUNCH", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_PAR_LAUNCH: 0 or 1, got " + std::to_string(v));
        return v == 1;
    }();
    return on;
}

long host_available_mib() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    std::fclose(f);
    return kb < 0 ? -1 : kb / 1024;
}

struct CardPool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable go, done;
    const std::function<void(int)>* job = nullptr;
    unsigned gen = 0;
    int left = 0;
    bool quit = false;
    std::exception_ptr err[NCARD];
    int dev0 = 0;
    explicit CardPool(const std::vector<int>& devs) : dev0(devs[0]) {
        for (int c = 1; c < NCARD; ++c)
            th.emplace_back([this, c, d = devs[(size_t) c]] {
                const cudaError_t set = cudaSetDevice(d);
                unsigned seen = 0;
                for (;;) {
                    const std::function<void(int)>* f;
                    {
                        std::unique_lock<std::mutex> l(mu);
                        go.wait(l, [&] { return quit || gen != seen; });
                        if (quit) return;
                        seen = gen;
                        f = job;
                    }
                    try {
                        if (set != cudaSuccess) throw std::runtime_error(std::string("card pool: cudaSetDevice: ") + cudaGetErrorString(set));
                        (*f)(c);
                    } catch (...) { err[c] = std::current_exception(); }
                    std::lock_guard<std::mutex> l(mu);
                    if (--left == 0) done.notify_one();
                }
            });
    }
    ~CardPool() {
        {
            std::lock_guard<std::mutex> l(mu);
            quit = true;
        }
        go.notify_all();
        for (auto& t : th) t.join();
    }
    void run(const std::function<void(int)>& f) {
        {
            std::lock_guard<std::mutex> l(mu);
            job = &f;
            left = NCARD - 1;
            ++gen;
            for (auto& e : err) e = nullptr;
        }
        go.notify_all();
        std::exception_ptr e0;
        try {
            ck(cudaSetDevice(dev0), "cudaSetDevice");
            f(0);
        } catch (...) { e0 = std::current_exception(); }
        {
            std::unique_lock<std::mutex> l(mu);
            done.wait(l, [&] { return left == 0; });
        }
        if (e0) std::rethrow_exception(e0);
        for (auto& e : err)
            if (e) std::rethrow_exception(e);
    }
};

void Engine::on_cards(const std::function<void(int)>& f) {
    if (!pool_) {
        std::vector<int> devs;
        for (CardBuf* b : cb_) devs.push_back(b->dev);
        pool_ = std::make_shared<CardPool>(devs);
    }
    pool_->run(f);
}

thread_local int Engine::capture_card_ = -1;

static bool par_capture() {
    static const bool on = [] {
        const long long v = env_int("FNX_PAR_CAPTURE", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_PAR_CAPTURE: 0 or 1, got " + std::to_string(v));
        if (v && (FNX_27B || FNX_NANO || FNX_DS41)) throw std::runtime_error("FNX_PAR_CAPTURE: Flash-Next's engine only");
        return v == 1;
    }();
    return on;
}

void Engine::capture(const std::function<void()>& record) {
    if (!par_capture()) return record();
    on_cards([&](int c) {
        struct Mine {
            explicit Mine(int c) { capture_card_ = c; }
            ~Mine() { capture_card_ = -1; }
        } mine(c);
        record();
    });
}

unsigned Engine::ring_tag() {
    tags_room(1);
    return ++tag_max_;
}

unsigned Engine::take_tags(int n) {
    tags_room((unsigned) n + 1u);   // the parity step below can take one tag more than n
    unsigned base = tag_max_ + 1u;
    if ((base & 1u) != ((tag_ + 1u) & 1u)) ++base;
    tag_ = base + (unsigned) n - 1u;
    tag_max_ = tag_;
    return base;
}

void Engine::release_pages() {
    LaneHost& L = lanes_[(size_t) cur_];
    for (int p : L.pages) free_pages_.push_back(p);
    L.pages.clear();
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
}

void Engine::use_lane(int i) {
    if (rec_on()) rec_line("U " + std::to_string(i));
    if (i < 0 || i >= (int) lanes_.size()) throw std::runtime_error("use_lane: no lane " + std::to_string(i));
    if (i == cur_) return;
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || sync_verify_) throw std::runtime_error("use_lane: a window is not committed");
    LaneHost& was = lanes_[(size_t) cur_];
    was.pos = pos_;
    was.tag = tag_;
    was.history = std::move(history_);
    cur_ = i;
    LaneHost& now = lanes_[(size_t) i];
    pos_ = now.pos;
    tag_ = now.tag;
    history_ = std::move(now.history);
    now.history.clear();
    for (CardBuf* b : cb_) card_lane(*b, b->lanes[(size_t) i]);
    if (remote_next()) remote_post(PK_USE_LANE, {i});   // ds41 WP5b: the last stage's process alike
}

void Engine::set_images(const std::vector<Image>& images) {
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_) throw std::runtime_error("set_images: a window is not committed");
    int end = 0;
    for (const Image& im : images) {
        if (im.nx < 1 || im.ny < 1 || im.n != im.nx * im.ny) throw std::runtime_error("set_images: an image's cells are not its grid");
        if (im.cell < end || im.cell + im.n > max_ctx_) throw std::runtime_error("set_images: images out of order or past the context");
        end = im.cell + im.n;
    }
    // ds41 WP5b: the last stage's process takes the images' cells too (its attention layers rotate by them; no rows)
    if (remote_next()) {
        std::vector<int> w{(int) images.size()};
        for (const Image& im : images) w.insert(w.end(), {im.cell, im.n, im.nx, im.ny});
        remote_post(PK_IMAGES, w);
    }
    LaneHost& L = lanes_[(size_t) cur_];
    const bool same = L.images.size() == images.size() &&
                      std::equal(images.begin(), images.end(), L.images.begin(), [](const Image& a, const Image& b) {
                          return a.cell == b.cell && a.n == b.n && a.nx == b.nx && a.ny == b.ny;
                      });
    L.images = images;
    if (same) return;   // the rows change; the positions do not
    if (images.empty()) {
        for (CardBuf* b : cb_) b->mrope = b->lanes[(size_t) cur_].mrope = nullptr;
        return;
    }
    std::vector<int> tab((size_t) max_ctx_ * 3);
    int p = 0;
    size_t k = 0;
    for (int c = 0; c < max_ctx_;) {
        if (k < images.size() && c == images[k].cell) {
            const Image& im = images[k++];
            for (int j = 0; j < im.n; ++j) {
                tab[(size_t) (c + j) * 3] = p;
                tab[(size_t) (c + j) * 3 + 1] = p + j / im.nx;
                tab[(size_t) (c + j) * 3 + 2] = p + j % im.nx;
            }
            c += im.n;
            p += std::max(im.nx, im.ny);
        } else {
            tab[(size_t) c * 3] = tab[(size_t) c * 3 + 1] = tab[(size_t) c * 3 + 2] = p++;
            ++c;
        }
    }
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        LaneDev& D = b->lanes[(size_t) cur_];
        if (!D.mrope_buf) D.mrope_buf = dalloc<int>(tab.size());
        ck(cudaMemcpy(D.mrope_buf, tab.data(), tab.size() * sizeof(int), cudaMemcpyHostToDevice), "rotary table");
        ck(cudaStreamSynchronize(0), "rotary table");   // on the legacy stream, from pageable memory: landed before b->st reads it
        b->mrope = D.mrope = D.mrope_buf;
    }
}

void Engine::warm_graphs() {
    if (stage_busy()) throw std::runtime_error("warm_graphs: a window is in flight");
#if FNX_DS41
    ds41::PoolWarmup admission(*m_.ds41_rt);
#endif
    const int was = cur_;
    std::vector<int> lanes;
    for (int i = 0; i < (int) lanes_.size(); ++i) lanes.push_back(i);
    const int tok = FNX_DS41 ? 0 : 248045;   // any token: every lane is reset after
    use_lane(0);
    reset();
    // the prompt path's buffers (and cuBLAS's) with a read of two chunks, every lane's rotary table
    prefill(std::vector<int>(1100, tok), tok);
    reset();
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        for (LaneDev& D : b->lanes)
            if (!D.mrope_buf) D.mrope_buf = dalloc<int>((size_t) max_ctx_ * 3);
    }
    for (int T = 1; T <= MAXT; ++T) {
        verify(std::vector<int>((size_t) T, tok));
        commit(1);
    }
    if (can_ahead())   // the other slot's, a guess of every size behind a row
        for (int T = 1; T <= MAXT; ++T) {
            verify_launch({tok});
            if (!ahead(std::vector<int>((size_t) T, tok))) throw std::runtime_error("warm_graphs: no room for a window ahead");
            verify_finish();
            commit(1);
        }
    if (mtp_)
        for (int T = 1; T <= MAXT; ++T) draft(T, true, 0, std::vector<int>((size_t) T, tok), 0);
    for (int n = 1; n <= std::min((int) lanes.size(), MAXT) && !(graphs_by_rows() && batch_drafts() != BatchDrafts::off); ++n)   // (nobody will ask for one there)
        step(std::vector<int>(lanes.begin(), lanes.begin() + n), std::vector<int>((size_t) n, tok));
    // batched windows with drafts (they share step()'s graph slots, one per row count): 2 .. MAXT rows over as many lanes
    // as there are, up to the rows, dealt out evenly
    if (batch_drafts() != BatchDrafts::off)
        for (int T = 2; T <= MAXT; ++T) {
            const int n = std::min((int) lanes.size(), T);
            std::vector<int> counts((size_t) n, T / n);
            for (int i = 0; i < T % n; ++i) ++counts[(size_t) i];
            verify_rows(std::vector<int>(lanes.begin(), lanes.begin() + n), counts, std::vector<int>((size_t) T, tok));
            commit_rows(std::vector<int>((size_t) n, 1));
        }
#if FNX_DS41
    top_tokens(1, {});   // the sampler's buffers on every card: the first request at a temperature finds no room for them on one that has given all it had
#endif
    for (int i : lanes) {
        use_lane(i);
        reset();
    }
    use_lane(was);
#if FNX_DS41
    admission.finish();
#endif
}

std::vector<long> Engine::free_vram_mib() const {
    std::vector<long> v;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        size_t f = 0, t = 0;
        ck(cudaMemGetInfo(&f, &t), "cudaMemGetInfo");
        v.push_back((long) (f >> 20));
    }
    return v;
}

namespace {
std::mutex owned_mu;
std::vector<std::function<void()>>& owned_list() {
    static std::vector<std::function<void()>> list;
    return list;
}
}  // namespace

void own(std::function<void()> release) {
    std::lock_guard<std::mutex> l(owned_mu);
    owned_list().push_back(std::move(release));
}

std::vector<std::function<void()>> take_owned() {
    std::lock_guard<std::mutex> l(owned_mu);
    return std::move(owned_list());
}

// ---- ds41 WP11b: model-independent block-source dispatch
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes,const std::vector<int>& anchors) {
    if(!block_source_)throw std::runtime_error("draft_block: no block source attached");
#if FNX_DS41
    fault_check();
#endif
    const auto rq=block_requests(lanes,anchors);
    const auto t0=std::chrono::steady_clock::now();
#if FNX_DS41
    block_source_->alone(in_flight()==0&&!bulk_reading());
#else
    block_source_->alone(in_flight()==0);
#endif
#if FNX_DS41
    std::vector<BlockDraft> out;
    try {
        if(followed_.which>=0)return followed_draft(rq);   // (the cards began it behind the window)
        if(next_behind_&&block_source_->begin(rq)) {
            // the other group's window gets the last stage behind the draft and its results. If that fails, the draft's end is seen first: its cards are still at it
            std::exception_ptr behind;
            try { start_next(); } catch(...) { behind=std::current_exception(); }
            try { out=block_source_->take(); } catch(...) { if(!behind)throw; }
            if(behind)std::rethrow_exception(behind);
        } else out=block_source_->draft(rq);
    } catch(const std::exception& e) {
        if(block_source_->lost()&&fault_.empty())fault_=std::string("draft: ")+e.what();   // (what the cards tell each other can't be trusted any more: nothing after it is taken from them)
        throw;
    }
#else
    auto out=block_source_->draft(rq);
#endif
    last_draft_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
#if FNX_DS41
    if(busy_){const double end=ds41::BusyClock::now();busy_->log.drafts.push_back({end-last_draft_ms,end});}
#endif
    return out;
}
#if FNX_DS41
void Engine::want_draft(const ds41::CardCount& c) {
    if (!card_draft_) return;
    if (!want_draft_) want_draft_ = std::make_shared<ds41::CardCount>();
    *want_draft_ = c, wants_draft_ = true;
}
void Engine::nobodys_draft(const std::vector<int>& lanes) {
    if (card_wrong_ >= 0) cb_.at((size_t) m_.ds41_rt->plan.draft.owner)->draft_state->put_back(lanes);   // (< 0: a lab leaves it there)
}
// The draft that began behind the window finished last, for every lane that the card counted as the host has. For another one a draft is made as without FNX_DS41_CARD_DRAFT: behind whatever is on the stage by now
std::vector<BlockDraft> Engine::followed_draft(const std::vector<BlockRequest>& rq) {
    const auto f = std::exchange(followed_, {});
    auto& b = *cb_.at((size_t) m_.ds41_rt->plan.draft.owner);
    auto got = b.draft_state->followed(f.which);
    ck(cudaSetDevice(b.dev), "set");
    float ms = 0.f;
    const auto ended = b.slots[(size_t) f.slot].ev1;   // the window; its slot is nobody else's before the next launch
    ck(cudaEventElapsedTime(&ms, ended, got.end), "draft time");
    last_draft_ms = ms;
    const int s = stage_of(b.logical);
    if (busy_) busy_->log.drafts.push_back({busy_->when(s, ended), busy_->when(s, got.end)});
    std::vector<BlockDraft> out(rq.size());
    std::vector<BlockRequest> again;
    std::vector<size_t> at;
    std::vector<int> nobodys;
    for (const auto& a : got.asked)   // (a stream that has ended asks for nothing)
        if (std::none_of(rq.begin(), rq.end(), [&](const BlockRequest& r) { return a.lane == r.lane && a.pos == r.pos && a.anchor == r.anchor; })) nobodys.push_back(a.lane);
    for (size_t i = 0; i < rq.size(); ++i) {
        const auto j = std::find_if(got.asked.begin(), got.asked.end(), [&](const BlockRequest& a) { return a.lane == rq[i].lane; });
        if (j != got.asked.end() && j->pos == rq[i].pos && j->anchor == rq[i].anchor) out[i] = std::move(got.drafts[size_t(j - got.asked.begin())]);
        else again.push_back(rq[i]), at.push_back(i);
    }
    auto& n = card_drafts_;
    ++n.windows, n.lanes += (long) got.asked.size(), n.taken += (long) (rq.size() - again.size()), n.otherwise += (long) again.size(), n.ended += (long) (nobodys.size() - again.size());
    nobodys_draft(nobodys);
    if (!again.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        auto more = block_source_->draft(again);
        for (size_t k = 0; k < at.size(); ++k) out[at[k]] = std::move(more[k]);
        if (busy_) { const double end = ds41::BusyClock::now(); busy_->log.drafts.push_back({end - std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), end}); }
    }
    return out;
}
#endif
// ---- end ds41 WP11b
// Every card idle before releasing graphs, block source and owned allocations.
Engine::~Engine() {
#if FNX_DS41
    if (bulk_) bulk_->line(0, 0);   // (its threads launch on the cards)
#endif
    if (remote_ && remote_next()) {   // ds41 WP5b: the last stage's process lets its engine go too
        try {
            remote_post(PK_END);
        } catch (...) {   // the other process is gone
        }
    }
    if (remote_) remote_->chan.idle = nullptr;
    cudaError_t first = cudaSuccess;
    auto remember = [&](cudaError_t status) {
        if (first == cudaSuccess) first = status;
    };
    for (CardBuf* b : cb_) {
        auto status = cudaSetDevice(b->dev);
        if (status == cudaSuccess) status = cudaDeviceSynchronize();
        remember(status);
        if (status != cudaSuccess) continue;
        for (auto* slots : {&b->win_graphs, &b->mtp_graphs, &b->batch_graphs})
            for (CardBuf::GraphSlot& s : *slots) {
                remember(destroy_graph_exec(s.exec));
                for (cudaGraphExec_t& x : s.rest) remember(destroy_graph_exec(x));
            }
        for (std::vector<CardBuf::GraphSlot>& lane : b->mtp_lane_graphs)
            for (CardBuf::GraphSlot& s : lane)
                remember(destroy_graph_exec(s.exec));
    }
    if (first != cudaSuccess) cuda_cleanup_fatal("cannot retire Engine graphs", first);
    block_source_.reset();
    std::vector<std::function<void()>> o = take_owned();
    for (auto it = o.rbegin(); it != o.rend(); ++it) (*it)();
    cudaGetLastError();
    for (CardBuf* b : cb_) delete b;
}

void Engine::embed_token(int tok, int cell, float* out) const {
    if (tok >= IMAGE_TOK) {
        for (const Image& im : lanes_[(size_t) cur_].images)
            if (cell >= im.cell && cell < im.cell + im.n) {
                // the last of two processes has a picture's cells without their rows (PK_IMAGES): its draft layer, which only
                // proposes tokens, reads the model's image token there
                if (!im.rows && remote_prev()) return embed_token((int) m_.ple_image, cell, out);
                if (!im.rows) break;
                std::memcpy(out, im.rows + (size_t) (cell - im.cell) * N, N * sizeof(float));
                return;
            }
        throw std::runtime_error("embed: image cell " + std::to_string(cell) + " without its embedding row");
    }
    if (tok < 0 || tok >= m_.vocab) throw std::runtime_error("embed: token " + std::to_string(tok) + " outside the vocabulary");
    const Tensor& te = *m_.tok_embd;
    const uint8_t* row = te.data + (size_t) tok * te.row_bytes();
    if (te.type == T_IQ4_NL) {   // the 35B's: 32 values a block, d then 16 bytes of nibbles (low: values 0-15, high: 16-31)
        static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int b = 0; b < N / 32; ++b) {
            const uint8_t* blk = row + b * 18;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 16; ++j) {
                out[b * 32 + j] = d * (float) kv4[blk[2 + j] & 15];
                out[b * 32 + j + 16] = d * (float) kv4[blk[2 + j] >> 4];
            }
        }
        return;
    }
    if (te.type == T_IQ4_XS) {   // UD-IQ4_XS's: 256 values a block, as ggml's dequantize_row_iq4_xs (xs_units.hpp)
        static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const IqTabs tabs{nullptr, nullptr, nullptr, kv4};
        for (int b = 0; b < N / 256; ++b)
            for (int c = 0; c < 8; ++c) {
                XIq4xs u;
                xs_load(u, row + b * 136, c);
                xs_decode(u, tabs, out + b * 256 + c * 32);
            }
        return;
    }
    for (int b = 0; b < N / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        const float d = h2f(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[b * 34 + 2 + j];
    }
}

void Engine::dump_dev(const std::string& name, int layer, const float* p, int T, int n, int card) {
    if (!dump) return;
    std::vector<float> h((size_t) T * n);
    ck(cudaSetDevice(cb_[card]->dev), "set");
    ck(cudaStreamSynchronize(cb_[card]->st), ("dump sync before " + name + " of layer " + std::to_string(layer)).c_str());
    ck(cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost), "dump copy");
    dump_rows(name, layer, T, n, h);
}

std::vector<int> Engine::window(const std::vector<int>& tokens) {
    std::vector<int> out = verify(tokens);
    commit((int) tokens.size());
    return out;
}

void Engine::stop_remote() {
    if (!remote_next()) return;
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy())
        throw std::runtime_error("stop_remote: a window is not committed");
    const uint64_t n = remote_->post(PK_STOP, PipeMsg{});
    remote_->chan.wait([&] { return pipe_ld(&remote_->chan.hdr()->done) >= n; }, "last stage stop", 60);
}

void Engine::check_pair() const {
    if (remote_) remote_->chan.check_peer();
}

void stage_copy(CardBuf& b, const std::vector<std::pair<char*, size_t>>& pieces, char* host, size_t total, bool to_host) {
    if (!b.stage[0]) {
        for (int k = 0; k < 2; ++k) {
            const cudaError_t e = cudaHostAlloc((void**) &b.stage[k], STAGE_BYTES, cudaHostAllocPortable);
            if (e != cudaSuccess) {
                cudaGetLastError();
                b.stage[k] = nullptr;
                throw std::runtime_error("state staging: page-locked host memory for 32 MiB: " + std::string(cudaGetErrorString(e)));
            }
            ck(cudaEventCreateWithFlags(&b.stage_ev[k], cudaEventDisableTiming), "event");
            own_pinned(b.stage[k]);
            own_event(b.stage_ev[k]);
        }
    }
    const size_t nblk = (total + STAGE_BYTES - 1) / STAGE_BYTES;
    size_t pi = 0, poff = 0;   // the next piece byte to move
    // the DMAs of block k between the device pieces and half k % 2
    auto dma = [&](size_t k) {
        const size_t blk = std::min(STAGE_BYTES, total - k * STAGE_BYTES);
        char* half = b.stage[k % 2];
        for (size_t done = 0; done < blk;) {
            const size_t take = std::min(blk - done, pieces[pi].second - poff);
            char* dev = pieces[pi].first + poff;
            ck(cudaMemcpyAsync(to_host ? half + done : dev, to_host ? dev : half + done, take,
                               to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, b.st), "state copy");
            done += take;
            poff += take;
            if (poff == pieces[pi].second) {
                ++pi;
                poff = 0;
            }
        }
        ck(cudaEventRecord(b.stage_ev[k % 2], b.st), "event");
    };
    auto host_part = [&](size_t k) {
        const size_t blk = std::min(STAGE_BYTES, total - k * STAGE_BYTES);
        if (to_host) std::memcpy(host + k * STAGE_BYTES, b.stage[k % 2], blk);
        else std::memcpy(b.stage[k % 2], host + k * STAGE_BYTES, blk);
    };
    for (size_t k = 0; k < nblk; ++k) {
        if (to_host) {
            dma(k);
            if (k > 0) {
                ck(cudaEventSynchronize(b.stage_ev[(k - 1) % 2]), "state copy");
                host_part(k - 1);
            }
        } else {
            if (k > 1) ck(cudaEventSynchronize(b.stage_ev[k % 2]), "state copy");   // the half's last DMA is done
            host_part(k);
            dma(k);
        }
    }
    if (to_host && nblk > 0) {
        ck(cudaEventSynchronize(b.stage_ev[(nblk - 1) % 2]), "state copy");
        host_part(nblk - 1);
    }
    ck(cudaStreamSynchronize(b.st), "state copy");
}

// f(card) on a thread per card, the first failure rethrown after all of them end
void each_card_thread(int n, const std::function<void(int)>& f) {
    std::vector<std::exception_ptr> err((size_t) n);
    std::vector<std::thread> th;
    for (int c = 0; c < n; ++c)
        th.emplace_back([&, c] {
            try {
                f(c);
            } catch (...) {
                err[(size_t) c] = std::current_exception();
            }
        });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& e : err)
        if (e) std::rethrow_exception(e);
}

// a saved state's host memory, in 2 MiB pages where the kernel gives them on request: touched for the first time in 4 KiB
// ones, a state of 275 MB took ~1 GB/s to copy. DeepSeek's stay in 4 KiB ones: its experts fill the RAM, so the kernel would
// have to compact memory for the large ones, and that has stopped its engine for seconds (not measured for its states)
static void* state_alloc(size_t n) {
    constexpr size_t BIG = (size_t) 2 << 20;
    const size_t page = !FNX_DS41 && n >= 4 * BIG ? BIG : 4096, bytes = (n + page - 1) / page * page;
    void* p = std::aligned_alloc(page, bytes);
    if (p && page == BIG) (void) madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

// The card whose copy of a lane's state card c takes: its own, but for ds41 (state_holder).
int Engine::state_card(int c) const {
#if FNX_DS41
    return ds41::state_holder(c, stage(stage_of(c)).c0, cb_[(size_t) c]->draft_state && !cb_[(size_t) c]->draft_card ? c : -1);
#else
    return c;
#endif
}

std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv) {
    if (rec_on()) rec_line("X");
#if FNX_DS41
    fault_check();
#endif
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy()) throw std::runtime_error("save_state: a window is not committed");
#if FNX_DS41
    // A parked lane takes the mark of a stopped read along, and whoever loads it reads on. A checkpoint is for going on from as it is.
    if (!kv) refuse_half_read(cur_, "save_state");
    refuse_in_line("save_state");
#endif
    auto s = std::make_shared<SeqState>();
    s->tokens = history_;
    s->read_to = lanes_[(size_t) cur_].read_to;
    for (const Image& im : lanes_[(size_t) cur_].images)
        if (im.cell + im.n <= pos_) s->images.push_back(Image{im.cell, im.n, im.nx, im.ny, nullptr});
    if (kv) ensure_pages(pos_);
    s->kv = kv;
    s->host.assign(NCARD, nullptr);
    s->bytes.assign(NCARD, 0);
    const unsigned half = (tag_ + 1u) & 1u;
    std::vector<std::vector<std::pair<char*, size_t>>> pieces(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        pieces[(size_t) c] = state_pieces(*cb_[c], m_.cards[c], mtp_here(), pos_, kv, half, lanes_[(size_t) cur_].pages);
        size_t n = 0;
        for (const auto& p : pieces[(size_t) c]) n += p.second;
        if (state_card(c) != c) continue;
        s->host[c] = state_alloc(n);
        if (!s->host[c])
            throw std::runtime_error("save_state: host memory for " + std::to_string(n >> 20) + " MiB (" + std::to_string(host_available_mib()) +
                                     " MiB available)");
        s->bytes[c] = n;
    }
#if FNX_DS41
    abandon();
#endif
    const auto copy = [&] {
        each_card_thread(NCARD, [&](int c) {
            if (!s->bytes[c]) return;
            ck(cudaSetDevice(cb_[c]->dev), "set");
            stage_copy(*cb_[c], pieces[(size_t) c], (char*) s->host[c], s->bytes[c], true);
        });
    };
    if (remote_next()) {   // ds41 WP5b: the last stage's process keeps its layers' part under an id (freed with s)
        pipe_save_remote(remote_, *s, kv, copy);
    } else {
        copy();
    }
    return s;
}

void Engine::load_state(const SeqState& s) {
    if (rec_on()) rec_line("Y");
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy()) throw std::runtime_error("load_state: a window is not committed");
    refuse_in_line("load_state");
    if ((int) s.tokens.size() + 1 > max_ctx_) throw std::runtime_error("load_state: the state does not fit the context");
    if (!s.kv && (history_.size() < s.tokens.size() || !std::equal(s.tokens.begin(), s.tokens.end(), history_.begin())))
        throw std::runtime_error("load_state: a checkpoint of another sequence (the engine does not hold its K/V)");
    const int pos = (int) s.tokens.size();
    if (remote_next() && (!s.remote_id || s.remote != remote_))
        throw std::runtime_error("load_state: a state saved without this engine's last stage (FNX_LAYERS)");
    if (s.kv) ensure_pages(pos);
    const unsigned half = (tag_ + 1u) & 1u;
    std::vector<size_t> bytes(NCARD);
    std::vector<std::vector<std::pair<char*, size_t>>> pieces(NCARD);
    for (int c = 0; c < NCARD; ++c) {
        pieces[(size_t) c] = state_pieces(*cb_[c], m_.cards[c], mtp_here(), pos, s.kv, half, lanes_[(size_t) cur_].pages);
        size_t n = 0;
        for (const auto& p : pieces[(size_t) c]) n += p.second;
        const int from = state_card(c);
        if (from == c ? n != s.bytes[c] : n > s.bytes[from]) throw std::runtime_error("load_state: a state saved with another layout");
        bytes[(size_t) c] = n;
    }
#if FNX_DS41
    abandon();
#endif
    const auto copy = [&] {
        each_card_thread(NCARD, [&](int c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            stage_copy(*cb_[c], pieces[(size_t) c], (char*) s.host[state_card(c)], bytes[(size_t) c], false);
        });
    };
    if (remote_next()) pipe_load_remote(*remote_, s.remote_id, copy);   // ds41 WP5b: the last stage's part, kept under the state's id, meanwhile
    else copy();
    history_ = s.tokens;
    pos_ = pos;
    lanes_[(size_t) cur_].read_to = s.read_to;
    set_images(s.images);
    trim_pages();
}

void Engine::trim_pages() {
    LaneHost& L = lanes_[(size_t) cur_];
    const size_t keep = (size_t) (pos_ / KVP_POS + 1);
    if (L.pages.size() <= keep) return;
    free_pages_.insert(free_pages_.end(), L.pages.begin() + (long) keep, L.pages.end());
    L.pages.resize(keep);
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
}

void Engine::pages_told(int pages) {
    trim_pages();
    if (lane_pages(cur_) != pages)
        throw std::runtime_error("lane " + std::to_string(cur_) + " holds " + std::to_string(lane_pages(cur_)) + " pages at position " + std::to_string(pos_) +
                                 ", " + std::to_string(pages) + " in the first stage's process");
}

void Engine::reset() {
    if (rec_on()) rec_line("Z");
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy()) throw std::runtime_error("reset: a window is not committed");
    refuse_in_line("reset");
#if FNX_DS41
    abandon();
#endif
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l) || !card_has(c, l)) continue;   // a recurrent layer of another pipeline stage: none here
            ck(cudaMemsetAsync(b.S[l], 0, state_floats(w) * 4, b.st), "reset state");
            ck(cudaMemsetAsync(b.chist[l], 0, (size_t) 2 * 3 * w.conv_ch() * 4, b.st), "reset conv history");
        }
        ck(reset_hists(b), "reset histories");
        ck(cudaStreamSynchronize(b.st), "reset sync");
    }
    release_pages();
    history_.clear();
    pos_ = 0;
    lanes_[(size_t) cur_].read_to = 0;
    set_images({});
    if (remote_next()) remote_post(PK_RESET);   // ds41 WP5b: the last stage's process alike
}

void Engine::commit(int n) { commit(n, false); }

void Engine::commit(int n, bool keep_ahead) {
#if FNX_DS41
    fault_check();
#endif
    const int T = (int) pending_.size();
    if (T == 0) throw std::runtime_error("commit: no window to commit");
    if (n < 1 || n > T) throw std::runtime_error("commit: keep 1..T rows");
    // pipeline stages: the verify's window, cut back from its slot's snapshots, then released
    StageWin* sw = staged() ? &stage_win(sync_verify_) : nullptr;
    const Ticket guess = sw ? sched_->behind(sw->id) : 0;   // ahead()'s
    if (keep_ahead && (!guess || n < T)) throw std::runtime_error("commit: a window ahead kept, and there is none or this one's rows are cut");
    if (keep_ahead) stage_push(stage_win(guess), stage_win(guess).pieces);
    const bool back = guess && !keep_ahead;   // it ran on from the states: they come back whichever row is kept
    int let_go = -1;   // the dropped guess's slot
    if (back) {
        StageWin& g = stage_win(guess);
        let_go = g.slot;
        slot_host_[(size_t) g.slot].dropped = true;
        sched_->drop(guess);
        g = StageWin{};
        tag_ = (unsigned) sw->ctl[1];   // and the next window reads the history half this one wrote
    }
    if (sw) stage_select(sw->slot);
    if (n < T || back) {
        // the window read history parity tag & 1 and wrote the other: that one becomes the kept count's history. The
        // kept row's states and histories in one copy_many per card (Flash-Next's as cudaMemcpyAsync calls: 73 a card,
        // ~0.5 ms of host time a commit)
        const unsigned wrote = (tag_ & 1u) ^ 1u;
        constexpr int CJ = 2 * NL + HIST_JOBS;
        if (!h_.commit_jobs) h_.commit_jobs = halloc<CopyJob>((size_t) NCARD * CJ);
        for (CardBuf* b : cb_)
            if (!b->commit_jobs) {
                ck(cudaSetDevice(b->dev), "set");
                b->commit_jobs = dalloc<CopyJob>(CJ);
                ck(cudaEventCreateWithFlags(&b->commit_ev, cudaEventDisableTiming), "commit event");
                own_event(b->commit_ev);
            }
        on_cards([&](int c) {
            CardBuf& b = *cb_[c];
            const CardW& w = m_.cards[c];
            const size_t sbytes = state_floats(w) * 4, hfloats = (size_t) 3 * w.conv_ch();
            // the page-locked table again only once the last commit's upload from it is done
            ck(cudaEventSynchronize(b.commit_ev), "commit table");
            CopyJob* jobs = static_cast<CopyJob*>(h_.commit_jobs) + (size_t) c * CJ;
            int k = 0;
            for (int l = 0; l < NL; ++l) {
                if (is_attn(l) || !card_has(c, l)) continue;
                jobs[k++] = {b.S[l], b.snap[l] + (size_t) (n - 1) * state_floats(w), sbytes};
                jobs[k++] = {b.chist[l] + wrote * hfloats, b.hsnap[l] + (size_t) (n - 1) * hfloats, hfloats * 4};
            }
            k += hist_jobs(jobs + k, b, nullptr, (size_t) (n - 1));
            for (int i = 0; i < k; ++i)
                if (((uintptr_t) jobs[i].dst | (uintptr_t) jobs[i].src | jobs[i].bytes) & 15u)
                    throw std::runtime_error("commit: a copy not 16-byte aligned");
            ck(cudaMemcpyAsync(b.commit_jobs, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "commit jobs");
            ck(cudaEventRecord(b.commit_ev, b.st), "commit event");
            copy_many(b.commit_jobs, k, b.st);
        });
    }
    history_.insert(history_.end(), pending_.begin(), pending_.begin() + n);
    pos_ += n;
    pending_.clear();
    if (sw) {
        stage_select(out_slot_);
        if (keep_ahead) sched_->keep(guess);
        sched_->committed(sw->id);
        *sw = StageWin{};
        sync_verify_ = keep_ahead ? guess : 0;
    }
    // Two processes: the lane goes on with the pages its rows fill, in both of them, whatever the rows cut back, a dropped
    // guess and the draft layer's calls for one had taken. What those wrote past the rows that stand stays in the page the
    // lane ends in and in the raw keys' rings, and in a state saved from it (kv_state_pieces: whole pages, whole rings).
    // Nothing reads it before it is written over, in the main layers and in the draft layer:
    //   K/V: a row reads cells up to its own (kv_owned, k_idx_select), and a window or draft call writes its rows' before
    //     they are read; the cells before those were written last by the call that put their rows in the lane (the draft
    //     layer reads every row that stands: reads_last_rows);
    //   raw keys: read when the row of a block's last position pools the block (k_idx_prep_pool, k_idx_pool): its own
    //     window's from that window, the up to three before it from the ring, where those rows' own window wrote last;
    //   a block's pooled key: scored by rows that see all four positions alone (nv = (p + 1) / 4). The first of them is the
    //     row of its last position, whose window pools the block anew before anything is scored: a block that straddles
    //     the last row kept is made again from the rows that stand and those that follow them.
    // A dropped guess may still run on the cards for a few layers: it is seen through before a page it wrote goes to
    // another lane
    if (procs() && !keep_ahead && (int) lanes_[(size_t) cur_].pages.size() > pos_ / KVP_POS + 1) {
        if (let_go >= 0) stage_let_go(let_go);
        trim_pages();
    }
    if (remote_next()) remote_post(PK_COMMIT, {n, keep_ahead ? -1 : (int) lanes_[(size_t) cur_].pages.size()});   // ds41 WP5b: the last stage's process alike
    if (rec_on()) rec_line("C " + std::to_string(n));
}

std::vector<float> Engine::last_logits(int T) const {
#if FNX_DS41
    fault_check();
#endif
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's
        PipeMsg m;
        m.put(T);
        PipeMsg r = remote_->call(PK_LOGITS, m, PK_FLOATS);
        std::vector<float> out = r.get_floats();
        r.done();
        return out;
    }
    const int vocab = m_.cards[NCARD - 1].v1;
    std::vector<float> out((size_t) T * vocab);
    for (int c = 0; c < NCARD; ++c) {
        if (!card_head(c)) continue;   // pipeline stages: the head is the last stage's
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(cb_[c]->dev), "set");
        const int nv = w.v1 - w.v0;
        for (int t = 0; t < T; ++t)
            ck(cudaMemcpy(out.data() + (size_t) t * vocab + w.v0, cb_[c]->head_logits + (size_t) t * nv, (size_t) nv * 4,
                          cudaMemcpyDeviceToHost), "logits");
    }
    return out;
}

void Engine::top_buffers() {
    if (tk_.pen_tok) return;
    tk_.pen_tok = halloc<int>((size_t) MAXT * PEN_CAP);
    tk_.pen_cnt = halloc<int>((size_t) MAXT * PEN_CAP);
    tk_.pen_n = halloc<int>(MAXT);
    tk_.v = halloc<float>((size_t) NCARD * MAXT * TOPK_N);
    tk_.i = halloc<int>((size_t) NCARD * MAXT * TOPK_N);
    tk_.err = halloc<unsigned>(NCARD);
    tk_.par = halloc<float>((size_t) MAXT * 3);
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        b->tk_pen_tok = dalloc<int>((size_t) MAXT * PEN_CAP);
        b->tk_pen_cnt = dalloc<int>((size_t) MAXT * PEN_CAP);
        b->tk_pen_n = dalloc<int>(MAXT);
        b->tk_v = dalloc<float>((size_t) MAXT * TOPK_N);
        b->tk_i = dalloc<int>((size_t) MAXT * TOPK_N);
        b->tk_err = dalloc<unsigned>(1);
        b->tk_par = dalloc<float>((size_t) MAXT * 3);
    }
#if FNX_DS41
    if (top_behind_ || card_draft_)
        for (CardBuf* b : cb_) {
            ck(cudaSetDevice(b->dev), "set");
            b->tk_none = dalloc<int>(MAXT), b->tk_none_par = dalloc<float>((size_t) MAXT * 3);
            float none[MAXT * 3] = {};
            for (int t = 0; t < MAXT; ++t) none[3 * t] = Penalties::Row{}.repeat, none[3 * t + 1] = Penalties::Row{}.freq, none[3 * t + 2] = Penalties::Row{}.present;
            ck(cudaMemset(b->tk_none, 0, MAXT * 4), "no penalties");
            ck(cudaMemcpy(b->tk_none_par, none, sizeof none, cudaMemcpyHostToDevice), "no penalties");
        }
#endif
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_merged(int T, const float* v, const int* i, const unsigned* err) const {
    for (int c = 0; c < NCARD; ++c)
        if (card_head(c) && (err[c] & 16u)) throw std::runtime_error("top_tokens: the head's logits hold a NaN or inf");
    std::vector<std::vector<std::pair<float, int>>> out(T);
    for (int t = 0; t < T; ++t) {
        auto& r = out[t];
        r.reserve((size_t) NCARD * TOPK_N);
        for (int c = 0; c < NCARD; ++c)
            for (int k = 0; k < TOPK_N && card_head(c); ++k) {
                const size_t at = ((size_t) c * MAXT + t) * TOPK_N + k;
                r.emplace_back(v[at], i[at]);
            }
        std::sort(r.begin(), r.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        r.resize(TOPK_N);
    }
    return out;
}

std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int T, const Penalties& pen) {
#if FNX_DS41
    fault_check();
#endif
    if (rec_on()) rec_line("P " + std::to_string(T));
    if (T < 1 || T > MAXT) throw std::runtime_error("top_tokens: 1..MAXT rows");
    if (!pen.rows.empty() && (int) pen.rows.size() != T) throw std::runtime_error("top_tokens: one penalty list per row");
#if FNX_DS41
    if (pen.rows.empty() && top_rows_ == T) {   // they came behind the window
        const SlotHost& H = slot_host_[(size_t) out_slot_];
        return top_merged(T, H.top_v, H.top_i, H.top_err);
    }
#endif
    if (remote_next()) {   // ds41 WP5b: the head is the last stage's process's: its candidates, the penalties sent along
        PipeMsg m;
        m.put(T);
        m.put((int) pen.rows.size());
        for (const Penalties::Row& r : pen.rows) {
            m.put_f(r.repeat), m.put_f(r.freq), m.put_f(r.present);
            m.put((int) r.counts.size());
            for (const auto& tc : r.counts) m.put(tc.first), m.put(tc.second);
        }
        PipeMsg r = remote_->call(PK_TOP, m, PK_TOPS);
        std::vector<std::vector<std::pair<float, int>>> out((size_t) r.get());
        for (auto& row : out) {
            row.resize((size_t) r.get());
            for (auto& vt : row) vt.first = r.get_f(), vt.second = r.get();
        }
        r.done();
        return out;
    }
    top_buffers();
    // the rows' penalty lists at the stride of the longest (the copies carry only what is used)
    static const Penalties::Row none;
    int stride = 1;
    for (int t = 0; t < T; ++t) stride = std::max(stride, (int) (pen.rows.empty() ? none : pen.rows[(size_t) t]).counts.size());
    if (stride > PEN_CAP) throw std::runtime_error("top_tokens: more penalized tokens than " + std::to_string(PEN_CAP));
    for (int t = 0; t < T; ++t) {
        const Penalties::Row& row = pen.rows.empty() ? none : pen.rows[(size_t) t];
        const auto& r = row.counts;
        tk_.par[3 * t] = row.repeat;
        tk_.par[3 * t + 1] = row.freq;
        tk_.par[3 * t + 2] = row.present;
        tk_.pen_n[t] = (int) r.size();
        for (size_t k = 0; k < r.size(); ++k) {
            tk_.pen_tok[(size_t) t * stride + k] = r[k].first;
            tk_.pen_cnt[(size_t) t * stride + k] = r[k].second;
        }
    }
    on_cards([&](int c) {
        if (!card_head(c)) return;   // pipeline stages: the head is the last stage's
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
#if FNX_DS41
        if (top_behind_ && fetch_) {   // (a copy would stand behind an expert on its way to this card)
            const ds41::Fetch pens[4] = {{b.tk_pen_tok, tk_.pen_tok, (size_t) T * stride * 4}, {b.tk_pen_cnt, tk_.pen_cnt, (size_t) T * stride * 4}, {b.tk_pen_n, tk_.pen_n, (size_t) T * 4}, {b.tk_par, tk_.par, (size_t) T * 3 * 4}};
            ds41::fetch(pens, 4, b.st);
        } else {
#else
        {
#endif
        ck(cudaMemcpyAsync(b.tk_pen_tok, tk_.pen_tok, (size_t) T * stride * 4, cudaMemcpyHostToDevice, b.st), "penalties");
        ck(cudaMemcpyAsync(b.tk_pen_cnt, tk_.pen_cnt, (size_t) T * stride * 4, cudaMemcpyHostToDevice, b.st), "penalties");
        ck(cudaMemcpyAsync(b.tk_pen_n, tk_.pen_n, (size_t) T * 4, cudaMemcpyHostToDevice, b.st), "penalties");
        ck(cudaMemcpyAsync(b.tk_par, tk_.par, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, b.st), "penalties");
        }
        ck(cudaMemsetAsync(b.tk_err, 0, 4, b.st), "top err");
        fnx::top_tokens(b.head_logits, w.v1 - w.v0, T, w.v0, b.tk_pen_tok, b.tk_pen_cnt, b.tk_pen_n, stride, b.tk_par,
                        b.tk_v, b.tk_i, b.tk_err, b.st);
        ck(cudaMemcpyAsync(tk_.v + (size_t) c * MAXT * TOPK_N, b.tk_v, (size_t) T * TOPK_N * 4, cudaMemcpyDeviceToHost, b.st), "top v");
        ck(cudaMemcpyAsync(tk_.i + (size_t) c * MAXT * TOPK_N, b.tk_i, (size_t) T * TOPK_N * 4, cudaMemcpyDeviceToHost, b.st), "top i");
        ck(cudaMemcpyAsync(tk_.err + c, b.tk_err, 4, cudaMemcpyDeviceToHost, b.st), "top err");
        ck(cudaStreamSynchronize(b.st), "top sync");
    });
    return top_merged(T, tk_.v, tk_.i, tk_.err);
}

std::vector<int> Engine::verify(const std::vector<int>& tokens) {
    if (staged()) return stage_finish(stage_launch(SW_VERIFY, {}, {}, tokens));   // pipeline stages (engine_stages.cu)
#if FNX_DS41
    fault_check();   // (before the experts move or anything goes to a card)
#endif
    const int T = (int) tokens.size();
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("verify: the last window is not committed");
    if (T < 1 || T > MAXT) throw std::runtime_error("window: 1..MAXT tokens");
    if (pos_ + T > max_ctx_) throw std::runtime_error("window: context full");
    arena_churn();
    ensure_pages(pos_ + T);
    const auto t0 = std::chrono::steady_clock::now();
    if (!h_.R0) {
        h_.R0 = halloc<float>((size_t) MAXT * ROW_W);
        h_.ctl = halloc<int>(2);
    }
    if (!h_.bv) {   // shared with the draft layer, which can run first (over a prompt read by prefill)
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
    const int h0 = (int) history_.size();
    const std::function<int(int)> tok_at = [&](int q) -> int { return q < h0 ? history_[(size_t) q] : tokens[(size_t) (q - h0)]; };
    const bool late = ngram_late();
    std::exception_ptr late_err;   // late: the launch's or the rows' failure, rethrown once the cards drain
    if (late) embed_tokens_into(0, T, pos_, tok_at);
    else embed_into(0, T, pos_, tok_at, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    h_.ctl[0] = pos_;
    h_.ctl[1] = (int) take_tags(1);
    float* bv = h_.bv;
    int* bi = h_.bi;
    auto upload = [&](int, CardBuf& b, const CardW&) {
        ck(cudaEventRecord(b.ev0, b.st), "event");
        if (late) rows_upload_tokens(b, T);
        else rows_upload(b, T);
        ck(cudaMemcpyAsync(b.ctl, h_.ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "ctl");
    };
    auto download = [&](int c, CardBuf& b, const CardW&) {
        ck(cudaMemcpyAsync(&bv[c * T], b.best_v, T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
        ck(cudaMemcpyAsync(&bi[c * T], b.best_i, T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
        ck(cudaMemcpyAsync(&h_.err[c], err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
        ck(cudaEventRecord(b.ev1, b.st), "event");
    };
    if (dump) {
        // dumping waits on the cards between layers: the rows are there before anything runs
        if (late) ngram_rows_late(T, pos_, tok_at, (unsigned) h_.ctl[1]);
        each(upload);
        dump_dev("R0", -1, cb_[0]->R, T, ROW_W);
        enqueue(T, true);
        each(download);
    } else {
        const std::vector<int> key = graph_key({cur_});
        bool hit = false;
        const size_t gi = graph_pick(cb_[0]->win_graphs, T, key, hit);
        if (!hit) {   // capturing queues no work
            const auto tc = std::chrono::steady_clock::now();
            capture([&] {
                GraphCapture<NCARD> made;
                each([&](int c, CardBuf& b, const CardW&) { made.begin(c, b.dev, b.st); });
                enqueue(T, false);
                each([&](int c, CardBuf& b, const CardW&) {
                    auto& graph = b.win_graphs[gi];
                    made.install(c, graph.exec);
                    graph.key = key;
                });
            });
            ++captures_solo;
            captures_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        }
        const auto l0 = std::chrono::steady_clock::now();
        const unsigned tag = (unsigned) h_.ctl[1];
        if (late) {
            std::fill(h_.err, h_.err + NCARD, 0u);
            __atomic_store_n(h_.ngram_flag, ~tag, __ATOMIC_RELEASE);
        }
        // a failure once a card may have launched aborts the cards' wait for the rows (an error bit, they run to the
        // window's end), so none is left spinning; the failure is rethrown after they drain
        try {
            on_cards([&](int c) {
                CardBuf& b = *cb_[c];
                upload(c, b, m_.cards[c]);
                ck(cudaGraphLaunch(b.win_graphs[gi].exec, b.st), "graph launch");
                download(c, b, m_.cards[c]);
            });
            last_launch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count();
            if (late) ngram_rows_late(T, pos_, tok_at, tag);
        } catch (...) {
            if (!late) throw;
            late_err = std::current_exception();
            __atomic_store_n(h_.ngram_flag, tag ^ NGRAM_ABORT, __ATOMIC_RELEASE);
        }
    }
    if (late_err) {
        // a card whose upload failed recorded no ev1 and downloaded no error word (cleared before the launch): drain
        // without the timings, then the host's failure with what the cards said besides the abort it caused
        std::string cards;
        for (int c = 0; c < NCARD; ++c) {
            try {
                ck(cudaSetDevice(cb_[c]->dev), "set");
                ck(cudaStreamSynchronize(cb_[c]->st), "window sync");
                if (const char* e = window_error(h_.err[c] & ~64u, false)) cards += "; card " + std::to_string(c) + ": " + e;
            } catch (const std::exception& e) {
                cards += "; card " + std::to_string(c) + ": " + e.what();
            }
        }
        if (!cards.empty()) {
            try {
                std::rethrow_exception(late_err);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string(e.what()) + "; and in the same window" + cards);
            } catch (...) {
                throw std::runtime_error("verify: the host's n-gram rows failed (not a std::exception); and in the same window" + cards);
            }
        }
        std::rethrow_exception(late_err);
    }
    unsigned err = 0;
    float gpu_ms = 0.f;
    each([&](int c, CardBuf& b, const CardW&) {
        ck(cudaStreamSynchronize(b.st), "window sync");
        err |= h_.err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, b.ev0, b.ev1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
        last_card_ms[c] = ms;
    });
#if FNX_DS41
    window_errors(err, "window");
#else
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("window: ") + e);
#endif
    std::vector<int> out(T);
    for (int t = 0; t < T; ++t) {
        int best = 0;
        for (int c = 1; c < NCARD; ++c)
            if (bv[c * T + t] > bv[best * T + t]) best = c;
        out[t] = bi[best * T + t];
    }
    pending_ = tokens;
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_embed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    last_gpu_ms = gpu_ms;
    if (rec_on()) rec_line("V " + rec_ints(tokens) + " " + rec_ints(out));
    return out;
}

std::vector<int> Engine::step(const std::vector<int>& lanes, const std::vector<int>& tokens) {
    if (rec_on()) rec_line("S " + rec_ints(lanes) + " " + rec_ints(tokens));
    if (staged()) return stage_finish(stage_launch(SW_STEP, lanes, {}, tokens));   // pipeline stages (engine_stages.cu)
#if FNX_DS41
    fault_check();   // (before the experts move or anything goes to a card)
#endif
    const int T = (int) lanes.size();
    if (T < 1 || T > MAXT || (int) tokens.size() != T) throw std::runtime_error("step: 1..MAXT lanes, a token each");
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("step: the current lane's window is not committed");
    for (int r = 0; r < T; ++r) {
        if (lanes[r] < 0 || lanes[r] >= (int) lanes_.size()) throw std::runtime_error("step: no lane " + std::to_string(lanes[r]));
        for (int q = 0; q < r; ++q)
            if (lanes[q] == lanes[r]) throw std::runtime_error("step: a lane twice in one window");
    }
    arena_churn();
    const auto t0 = std::chrono::steady_clock::now();
    // the current lane's scalars to its slot, so every lane reads from lanes_
    LaneHost& cur = lanes_[(size_t) cur_];
    cur.pos = pos_;
    cur.tag = tag_;
    cur.history = std::move(history_);
    if (!h_.R0) {
        h_.R0 = halloc<float>((size_t) MAXT * ROW_W);
        h_.ctl = halloc<int>(2);
    }
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
    std::vector<int> lane_ctl((size_t) 2 * T);
    try {
        for (int r = 0; r < T; ++r) {
            LaneHost& L = lanes_[(size_t) lanes[r]];
            if (L.pos + 1 > max_ctx_) throw std::runtime_error("step: lane " + std::to_string(lanes[r]) + "'s context is full");
            ensure_pages_of(lanes[r], L.pos + 1);
            const std::vector<int>& h = L.history;
            const int tok = tokens[r], h0 = (int) h.size();
            embed_into(r, 1, L.pos, [&](int q) -> int { return q < h0 ? h[(size_t) q] : tok; }, "step");
            // the lane's recurrent history half flips, as a window of its own would
            L.tag = L.tag + 1u;
            lane_ctl[2 * r] = L.pos;
            lane_ctl[2 * r + 1] = (int) L.tag;
        }
    } catch (...) {
        history_ = std::move(cur.history);
        throw;
    }
    h_.ctl[0] = 0;
    h_.ctl[1] = (int) ring_tag();
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    const bool par = par_launch();
    auto upload = [&](CardBuf& b) {
        ck(cudaEventRecord(b.ev0, b.st), "event");
        rows_upload(b, T);
        ck(cudaMemcpyAsync(b.ctl, h_.ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "ctl");
        for (int r = 0; r < T; ++r)
            ck(cudaMemcpyAsync(b.lanes[(size_t) lanes[r]].ctl, &lane_ctl[(size_t) 2 * r], 2 * sizeof(int), cudaMemcpyHostToDevice, b.st),
               "lane ctl");
    };
    auto download = [&](int c, CardBuf& b) {
        ck(cudaMemcpyAsync(&h_.bv[c * T], b.best_v, T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
        ck(cudaMemcpyAsync(&h_.bi[c * T], b.best_i, T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
        ck(cudaMemcpyAsync(&h_.err[c], err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
        ck(cudaEventRecord(b.ev1, b.st), "event");
    };
    if (!par) each([&](int, CardBuf& b, const CardW&) { upload(b); });
    const std::vector<int> bkey = graph_key(lanes);
    bool bhit = false;
    const size_t bgi = graph_pick(cb_[0]->batch_graphs, T, bkey, bhit);
    if (!bhit) {
        const auto tc = std::chrono::steady_clock::now();
        gtab_ = bgi;
        capture([&] {
            GraphCapture<NCARD> made;
            each([&](int c, CardBuf& b, const CardW&) {
                if (!b.lane_rows[bgi]) b.lane_rows[bgi] = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
                std::vector<const int*> rows((size_t) LANE_ROW_COLS * MAXT, nullptr);
                for (int r = 0; r < T; ++r) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                    rows[(size_t) r] = LD.ctl;
                    rows[(size_t) (MAXT + r)] = LD.pt;
                    lane_row_extra(rows.data(), r, LD);
                }
                ck(cudaMemcpy(b.lane_rows[bgi], rows.data(), rows.size() * sizeof(const int*), cudaMemcpyHostToDevice), "lane rows");
                if (!b.lane_gdn[bgi]) b.lane_gdn[bgi] = dalloc<float*>((size_t) 2 * NL * MAXT);
                std::vector<float*> gdn((size_t) 2 * NL * MAXT, nullptr);
                for (int l = 0; l < NL; ++l)
                    for (int r = 0; r < T; ++r) {
                        gdn[(size_t) l * MAXT + r] = b.lanes[(size_t) lanes[r]].S[(size_t) l];
                        gdn[(size_t) (NL + l) * MAXT + r] = b.lanes[(size_t) lanes[r]].chist[(size_t) l];
                    }
                ck(cudaMemcpy(b.lane_gdn[bgi], gdn.data(), gdn.size() * sizeof(float*), cudaMemcpyHostToDevice), "lane recurrent rows");
                ck(cudaStreamSynchronize(0), "lane tables");   // as the rotary table; once a capture
                made.begin(c, b.dev, b.st);
            });
            enqueue_batch(lanes);
            each([&](int c, CardBuf& b, const CardW&) {
                auto& graph = b.batch_graphs[bgi];
                made.install(c, graph.exec);
                graph.key = bkey;
            });
        });
        ++captures_batched;
        captures_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    const auto l0 = std::chrono::steady_clock::now();
    if (par) {
        on_cards([&](int c) {
            CardBuf& b = *cb_[c];
            upload(b);
            ck(cudaGraphLaunch(b.batch_graphs[bgi].exec, b.st), "graph launch");
            download(c, b);
        });
    } else {
        each([&](int, CardBuf& b, const CardW&) { ck(cudaGraphLaunch(b.batch_graphs[bgi].exec, b.st), "graph launch"); });
        each([&](int c, CardBuf& b, const CardW&) { download(c, b); });
    }
    last_launch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count();
    unsigned err = 0;
    float gpu_ms = 0.f;
    each([&](int c, CardBuf& b, const CardW&) {
        ck(cudaStreamSynchronize(b.st), "step sync");
        err |= h_.err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, b.ev0, b.ev1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
    });
#if FNX_DS41
    window_errors(err, "step");
#else
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("step: ") + e);
#endif
    std::vector<int> out(T);
    for (int r = 0; r < T; ++r) {
        int best = 0;
        for (int c = 1; c < NCARD; ++c)
            if (h_.bv[c * T + r] > h_.bv[best * T + r]) best = c;
        out[r] = h_.bi[best * T + r];
        LaneHost& L = lanes_[(size_t) lanes[r]];
        L.history.push_back(tokens[r]);
        ++L.pos;
    }
    pos_ = cur.pos;
    tag_ = cur.tag;
    history_ = std::move(cur.history);
    cur.history.clear();
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_gpu_ms = gpu_ms;
    return out;
}

double rope_scale() {
    const char* e = std::getenv("FNX_ROPE_SCALE");
    if (!e) return 0.0;
    // 1 is off, so a profile's setting can be overridden without unsetting it
    const double S = env_num("FNX_ROPE_SCALE", 0.0);
    if (S == 1.0) return 0.0;
    if (!(S > 1.0)) throw std::runtime_error(std::string("FNX_ROPE_SCALE: want 1 (off) or a scale above 1, got ") + e);
    return S;
}

bool ring_f32() {
#if FNX_DS41
    if (env_int("FNX_RING_F32", 1) != 1) throw std::runtime_error("ds41: FNX_RING_F32 must be 1 (stage sums are F32)");
    return true;
#else
    // fp16 pairs by default on every count: fp32 costs ~30% of one request's decode on two cards. fp32's KL is lower
    // (two cards' code prompt 5.73e-4 against fp16's 7.48e-4, a bar of 6.06e-4, so fp16 is over it there; three cards
    // 4.38e-4 against 5.75e-4, both within)
    const long long v = env_int("FNX_RING_F32", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_RING_F32: 0 or 1, got " + std::to_string(v));
    return v == 1;
#endif
}

#if FNX_27B || FNX_NANO || FNX_DS41
bool Engine::drafts_lanes() { return false; }
std::vector<Engine::Drafted> Engine::draft_lanes(const std::vector<DraftAsk>&, bool, bool) { throw std::runtime_error("draft_lanes: Flash-Next's engine only"); }
#endif

bool ring_direct() {
    const long long v = env_int("FNX_RING_DIRECT", 0);
    if (v != 0 && v != 1) throw std::runtime_error("FNX_RING_DIRECT: 0 or 1, got " + std::to_string(v));
    if (v && (FNX_27B || FNX_NANO || FNX_DS41)) throw std::runtime_error("FNX_RING_DIRECT: Flash-Next's engine only");
    return v == 1;
}

BatchDrafts batch_drafts() {
    static const BatchDrafts mode = batch_drafts_option(std::getenv("FNX_BATCH_DRAFTS"));
    return mode;
}

RowSegs row_segs(const std::vector<int>& counts) {
    RowSegs sg;
    const int nl = (int) counts.size();
    for (int i = 0; i < nl; ++i) {
        sg.r0.push_back(sg.T);
        for (int j = 0; j < counts[(size_t) i]; ++j) sg.row_lane.push_back(i);
        sg.T += counts[(size_t) i];
        sg.order.push_back(i);
    }
    std::stable_sort(sg.order.begin(), sg.order.end(), [&](int a, int b) { return counts[(size_t) a] < counts[(size_t) b]; });
    for (int s = 0; s < nl; ++s) {
        const int k = counts[(size_t) sg.order[(size_t) s]];
        if (sg.groups.empty() || sg.groups.back().count != k) sg.groups.push_back({k, s, 0});
        ++sg.groups.back().n;
    }
    return sg;
}

std::vector<int> Engine::verify_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens) {
    if (staged()) {   // pipeline stages (engine_stages.cu): a window launched and finished at once, committed by commit_rows
        StageWin& w = stage_launch(SW_ROWS, lanes, counts, tokens);
        sync_rows_ = w.id;
        return stage_finish(w);
    }
#if FNX_DS41
    fault_check();   // (before the experts move or anything goes to a card)
    using Timing = ds41::VerifyTiming;
    const auto submit_begin = verify_timing_ ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
    if (lanes.empty() || counts.size() != lanes.size()) throw std::runtime_error("verify_rows: one lane or more, a row count each");
    const int T = checked_row_count(counts, tokens.size(), "verify_rows");
    const int nl = (int) lanes.size();  // <= T
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("verify_rows: the last window is not committed");
    for (int i = 0; i < nl; ++i) {
        if (lanes[i] < 0 || lanes[i] >= (int) lanes_.size()) throw std::runtime_error("verify_rows: no lane " + std::to_string(lanes[i]));
        for (int q = 0; q < i; ++q)
            if (lanes[q] == lanes[i]) throw std::runtime_error("verify_rows: a lane twice in one window");
    }
    arena_churn();
    const auto t0 = std::chrono::steady_clock::now();
    // the current lane's scalars to its slot, so every lane reads from lanes_
    LaneHost& cur = lanes_[(size_t) cur_];
    cur.pos = pos_;
    cur.tag = tag_;
    cur.history = std::move(history_);
    if (!h_.R0) {
        h_.R0 = halloc<float>((size_t) MAXT * ROW_W);
        h_.ctl = halloc<int>(2);
    }
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
    for (CardBuf* b : cb_)
        if (!b->row_pos) {
            ck(cudaSetDevice(b->dev), "set");
            b->row_pos = dalloc<int>(MAXT);
        }
    const RowSegs sg = row_segs(counts);
    std::vector<int> lane_ctl((size_t) 2 * nl), row_pos((size_t) T);
    std::vector<unsigned> tags((size_t) nl);
    try {
        for (int i = 0; i < nl; ++i) {
            const LaneHost& L = lanes_[(size_t) lanes[i]];
            const int k = counts[(size_t) i], r = sg.r0[(size_t) i];
            if (L.pos + k > max_ctx_) throw std::runtime_error("verify_rows: lane " + std::to_string(lanes[i]) + "'s context is full");
            ensure_pages_of(lanes[i], L.pos + k);
            const std::vector<int>& h = L.history;
            const int h0 = (int) h.size();
            embed_into(r, k, L.pos, [&](int q) -> int { return q < h0 ? h[(size_t) q] : tokens[(size_t) (r + q - h0)]; }, "verify_rows");
            // the lane's recurrent history half flips, as a window of its own would
            tags[(size_t) i] = L.tag + 1u;
            lane_ctl[(size_t) 2 * i] = L.pos;
            lane_ctl[(size_t) 2 * i + 1] = (int) tags[(size_t) i];
            for (int j = 0; j < k; ++j) row_pos[(size_t) (r + j)] = L.pos + j;
        }
    } catch (...) {
        history_ = std::move(cur.history);
        throw;
    }
    for (int i = 0; i < nl; ++i) lanes_[(size_t) lanes[i]].tag = tags[(size_t) i];
    h_.ctl[0] = 0;
    h_.ctl[1] = (int) ring_tag();
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            if (!card_mine(c)) continue;   // capture()
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    const bool par = par_launch();
    auto upload = [&](CardBuf& b) {
        ck(cudaEventRecord(b.ev0, b.st), "event");
        rows_upload(b, T);
        ck(cudaMemcpyAsync(b.ctl, h_.ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "ctl");
        for (int i = 0; i < nl; ++i)
            ck(cudaMemcpyAsync(b.lanes[(size_t) lanes[i]].ctl, &lane_ctl[(size_t) 2 * i], 2 * sizeof(int), cudaMemcpyHostToDevice, b.st),
               "lane ctl");
        ck(cudaMemcpyAsync(b.row_pos, row_pos.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice, b.st), "row positions");
    };
    auto download = [&](int c, CardBuf& b) {
        ck(cudaMemcpyAsync(&h_.bv[c * T], b.best_v, T * 4, cudaMemcpyDeviceToHost, b.st), "best v");
        ck(cudaMemcpyAsync(&h_.bi[c * T], b.best_i, T * 4, cudaMemcpyDeviceToHost, b.st), "best i");
        ck(cudaMemcpyAsync(&h_.err[c], err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
        ck(cudaEventRecord(b.ev1, b.st), "event");
    };
    if (!par) each([&](int, CardBuf& b, const CardW&) { upload(b); });
    // the graph slot step() uses for T rows; the layout (each lane's count) is part of the key, and -1 tells it from step()'s
    std::vector<int> key = graph_key(lanes);
    key.push_back(-1);
    key.insert(key.end(), counts.begin(), counts.end());
    last_capture_ms = 0.0;
    bool hit = false;
    const size_t gi = graph_pick(cb_[0]->batch_graphs, T, key, hit);
    if (!hit) {
        const auto tc = std::chrono::steady_clock::now();
        gtab_ = gi;
        capture([&] {
            GraphCapture<NCARD> made;
            each([&](int c, CardBuf& b, const CardW&) {
                if (!b.lane_rows[gi]) b.lane_rows[gi] = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
                std::vector<const int*> rows((size_t) LANE_ROW_COLS * MAXT, nullptr);
                for (int r = 0; r < T; ++r) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[(size_t) sg.row_lane[(size_t) r]]];
                    rows[(size_t) r] = b.row_pos + r;
                    rows[(size_t) (MAXT + r)] = LD.pt;
                    lane_row_extra(rows.data(), r, LD);
                }
                ck(cudaMemcpy(b.lane_rows[gi], rows.data(), rows.size() * sizeof(const int*), cudaMemcpyHostToDevice), "lane rows");
                if (!b.lane_gdn[gi]) b.lane_gdn[gi] = dalloc<float*>((size_t) 2 * NL * MAXT);
                if (!b.seg_ctl[gi]) b.seg_ctl[gi] = dalloc<const int*>(MAXT);
                if (!b.seg_row0[gi]) b.seg_row0[gi] = dalloc<int>(MAXT);
                std::vector<float*> gdn((size_t) 2 * NL * MAXT, nullptr);
                std::vector<const int*> sctl((size_t) MAXT, nullptr);
                std::vector<int> srow0((size_t) MAXT, 0);
                for (int s = 0; s < nl; ++s) {
                    const int i = sg.order[(size_t) s];
                    const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                    for (int l = 0; l < NL; ++l) {
                        gdn[(size_t) l * MAXT + s] = LD.S[(size_t) l];
                        gdn[(size_t) (NL + l) * MAXT + s] = LD.chist[(size_t) l];
                    }
                    sctl[(size_t) s] = LD.ctl;
                    srow0[(size_t) s] = sg.r0[(size_t) i];
                }
                ck(cudaMemcpy(b.lane_gdn[gi], gdn.data(), gdn.size() * sizeof(float*), cudaMemcpyHostToDevice), "lane recurrent rows");
                ck(cudaMemcpy(b.seg_ctl[gi], sctl.data(), sctl.size() * sizeof(const int*), cudaMemcpyHostToDevice), "segment ctl");
                ck(cudaMemcpy(b.seg_row0[gi], srow0.data(), srow0.size() * sizeof(int), cudaMemcpyHostToDevice), "segment rows");
                ck(cudaStreamSynchronize(0), "lane tables");   // as the rotary table; once a capture
                made.begin(c, b.dev, b.st);
            });
            enqueue_rows(lanes, counts);
            each([&](int c, CardBuf& b, const CardW&) {
                auto& graph = b.batch_graphs[gi];
                made.install(c, graph.exec);
                graph.key = key;
            });
        });
        last_capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        ++captures_batched;
        captures_ms += last_capture_ms;
    }
    const auto l0 = std::chrono::steady_clock::now();
    if (par) {
        on_cards([&](int c) {
            CardBuf& b = *cb_[c];
            upload(b);
            ck(cudaGraphLaunch(b.batch_graphs[gi].exec, b.st), "graph launch");
            download(c, b);
        });
    } else {
        each([&](int, CardBuf& b, const CardW&) { ck(cudaGraphLaunch(b.batch_graphs[gi].exec, b.st), "graph launch"); });
        each([&](int c, CardBuf& b, const CardW&) { download(c, b); });
    }
    const auto settle_begin = std::chrono::steady_clock::now();
    last_launch_ms = std::chrono::duration<double, std::milli>(settle_begin - l0).count();
    unsigned err = 0;
    float gpu_ms = 0.f;
    each([&](int c, CardBuf& b, const CardW&) {
        ck(cudaStreamSynchronize(b.st), "verify_rows sync");
        err |= h_.err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, b.ev0, b.ev1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
    });
#if FNX_DS41
    const auto completion_end = verify_timing_ ? Timing::Clock::now() : Timing::Clock::time_point{};
#endif
    pos_ = cur.pos;
    tag_ = cur.tag;
    history_ = std::move(cur.history);
    cur.history.clear();
    // the window ran: its rows wait for commit_rows even when an error below ends the caller (the lanes' states moved)
    rows_pending_ = RowsWindow{lanes, counts, tokens};
#if FNX_DS41
    window_errors(err, "verify_rows");
#else
    if (const char* e = window_error(err, false)) throw std::runtime_error(std::string("verify_rows: ") + e);
#endif
    std::vector<int> out(T);
    for (int r = 0; r < T; ++r) {
        int best = 0;
        for (int c = 1; c < NCARD; ++c)
            if (h_.bv[c * T + r] > h_.bv[best * T + r]) best = c;
        out[r] = h_.bi[best * T + r];
    }
    last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    last_gpu_ms = gpu_ms;
    if (rec_on()) rec_line("R " + rec_ints(lanes) + " " + rec_ints(counts) + " " + rec_ints(tokens) + " " + rec_ints(out));
#if FNX_DS41
    if (verify_timing_) {
        const double stream_ms = gpu_ms;
        verify_timing_->add(Timing::Path::sync, T,
            {Timing::us(submit_begin, settle_begin), 0, Timing::us(settle_begin, Timing::Clock::now()),
             0, Timing::us(settle_begin, completion_end), last_capture_ms * 1000},
            &stream_ms, 1);
    }
#endif
    return out;
}

std::vector<std::vector<int>> Engine::held_layouts(const std::vector<int>& lanes) const {
    std::vector<int> pre = graph_key(lanes);
    pre.push_back(-1);
    // pipeline stages: a window's graph is its slot's too (its key ends -2, slot): those held for the slot a launch over
    // these lanes would take now
    std::vector<int> post;
    if (staged() && sched_) {
        try {
            post = {-2, sched_->next_slot(lanes)};
        } catch (const std::exception&) {
            return {};
        }
    }
    std::vector<std::vector<int>> out;
    for (int T = (int) lanes.size(); T <= MAXT; ++T)
        for (int k = 0; k < CardBuf::GSLOTS; ++k) {
            const CardBuf::GraphSlot& s = cb_[0]->batch_graphs[graph_slot(T, k)];
            if (s.exec && s.key.size() == pre.size() + lanes.size() + post.size() && std::equal(pre.begin(), pre.end(), s.key.begin()) &&
                std::equal(post.begin(), post.end(), s.key.end() - (long) post.size()))
                out.emplace_back(s.key.begin() + (long) pre.size(), s.key.end() - (long) post.size());
        }
    return out;
}

void Engine::commit_rows(const std::vector<int>& keep) {
#if FNX_DS41
    fault_check();
#endif
    if (staged()) {   // pipeline stages: verify_rows' window
        if (!sync_rows_) throw std::runtime_error("commit_rows: no window to commit");
        stage_commit(stage_win(sync_rows_), keep);
        return;
    }
    const RowsWindow& w = rows_pending_;
    const int nl = (int) w.lanes.size();
    if (nl == 0) throw std::runtime_error("commit_rows: no window to commit");
    if ((int) keep.size() != nl) throw std::runtime_error("commit_rows: a kept count per lane");
    for (int i = 0; i < nl; ++i)
        if (keep[i] < 1 || keep[i] > w.counts[(size_t) i]) throw std::runtime_error("commit_rows: keep 1 .. its rows of each lane");
    const RowSegs sg = row_segs(w.counts);
    bool cut = false;
    for (int i = 0; i < nl; ++i) cut = cut || keep[i] < w.counts[(size_t) i];
    if (cut) {
        // a lane cut back takes its kept row's states and histories from the window's snapshots at its rows, as commit()
        // does (the history half its window wrote: the parity after its tag's)
        constexpr int CJ = 2 * NL + HIST_JOBS;
        if (!h_.rows_commit_jobs) h_.rows_commit_jobs = halloc<CopyJob>((size_t) NCARD * MAXT * CJ);
        for (CardBuf* b : cb_)
            if (!b->rows_commit_jobs) {
                ck(cudaSetDevice(b->dev), "set");
                b->rows_commit_jobs = dalloc<CopyJob>((size_t) MAXT * CJ);
                ck(cudaEventCreateWithFlags(&b->rows_commit_ev, cudaEventDisableTiming), "commit_rows event");
                own_event(b->rows_commit_ev);
            }
        on_cards([&](int c) {
            CardBuf& b = *cb_[c];
            const CardW& cw = m_.cards[c];
            const size_t sfloats = state_floats(cw), hfloats = (size_t) 3 * cw.conv_ch();
            // the page-locked table again only once the last commit_rows' upload from it is done
            ck(cudaEventSynchronize(b.rows_commit_ev), "commit_rows table");
            CopyJob* jobs = static_cast<CopyJob*>(h_.rows_commit_jobs) + (size_t) c * MAXT * CJ;
            int k = 0;
            for (int i = 0; i < nl; ++i) {
                if (keep[i] == w.counts[(size_t) i]) continue;
                const int lane = w.lanes[(size_t) i];
                const LaneDev& LD = b.lanes[(size_t) lane];
                const unsigned wrote = ((lane == cur_ ? tag_ : lanes_[(size_t) lane].tag) & 1u) ^ 1u;
                const size_t at = (size_t) (sg.r0[(size_t) i] + keep[i] - 1);
                for (int l = 0; l < NL; ++l) {
                    if (is_attn(l) || !card_has(c, l)) continue;
                    jobs[k++] = {LD.S[(size_t) l], b.snap[l] + at * sfloats, sfloats * 4};
                    jobs[k++] = {LD.chist[(size_t) l] + wrote * hfloats, b.hsnap[l] + at * hfloats, hfloats * 4};
                }
                k += hist_jobs(jobs + k, b, &LD, at);
            }
            for (int i = 0; i < k; ++i)
                if (((uintptr_t) jobs[i].dst | (uintptr_t) jobs[i].src | jobs[i].bytes) & 15u)
                    throw std::runtime_error("commit_rows: a copy not 16-byte aligned");
            ck(cudaMemcpyAsync(b.rows_commit_jobs, jobs, (size_t) k * sizeof(CopyJob), cudaMemcpyHostToDevice, b.st), "commit_rows jobs");
            ck(cudaEventRecord(b.rows_commit_ev, b.st), "commit_rows event");
            copy_many(b.rows_commit_jobs, k, b.st);
        });
    }
    for (int i = 0; i < nl; ++i) {
        const int lane = w.lanes[(size_t) i];
        const auto from = w.tokens.begin() + sg.r0[(size_t) i];
        std::vector<int>& h = lane == cur_ ? history_ : lanes_[(size_t) lane].history;
        h.insert(h.end(), from, from + keep[i]);
        (lane == cur_ ? pos_ : lanes_[(size_t) lane].pos) += keep[i];
    }
    rows_pending_ = RowsWindow{};
    if (rec_on()) rec_line("K " + rec_ints(keep));
}

int Engine::draft(int T, bool from_main, int src_row, const std::vector<int>& tokens, int pos0, const Penalties::Row* pen,
                  bool cands) {
    if (rec_on())
        rec_line("D " + std::to_string(T) + " " + std::to_string((int) from_main) + " " + std::to_string(src_row) + " " + std::to_string(pos0) +
                 " " + std::to_string((int) cands) + " " + rec_ints(tokens));
    if (!mtp_) throw std::runtime_error("draft: no draft layer attached");
    if (!h_.R0) throw std::runtime_error("draft: no window has run (it drafts from a window's rows)");
    if (src_row < 0 || src_row + T > MAXT) throw std::runtime_error("draft: source rows out of range");
    if (remote_next()) {   // ds41 WP5b: the draft layer is the last stage's process's; the pages its cells take, here too
        if (T < 1 || (int) tokens.size() != T) throw std::runtime_error("draft: 1..MAXT rows, one token each");
        if (pos0 < 0 || pos0 + T > max_ctx_) throw std::runtime_error("draft: cells out of the context");
        ensure_pages(pos0 + T);
        const auto t0 = std::chrono::steady_clock::now();
        PipeMsg m;
        m.put(T), m.put((int) from_main), m.put(src_row), m.put_list(tokens), m.put(pos0), m.put((int) cands);
        m.put(pen ? 1 : 0);
        if (pen) {
            m.put_f(pen->repeat), m.put_f(pen->freq), m.put_f(pen->present);
            m.put((int) pen->counts.size());
            for (const auto& tc : pen->counts) m.put(tc.first), m.put(tc.second);
        }
        PipeMsg r = remote_->call(PK_DRAFT, m, PK_DRAFTED);
        const int tok = r.get();
        last_draft_gpu_ms = r.get_f();
        last_draft_cands.clear();
        const int nc = r.get();
        for (int k = 0; k < nc; ++k) {
            const float v = r.get_f();
            last_draft_cands.emplace_back(v, r.get());
        }
        r.done();
        last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return tok;
    }
    std::vector<const float*> src;
    for (int c = 0; c < NCARD; ++c)   // pipeline stages: the draft layer is its stage's cards' (the others hold no source)
        src.push_back(card_drafts(c) ? draft_src(*cb_[c], from_main) + (size_t) src_row * ROW_W : nullptr);
    return draft_rows(src, T, tokens, pos0, pen, cands);
}

// FNX_DRAFT_GRAPHS=1: a draft graph per lane and size (CardBuf::mtp_lane_graphs); 0 (the default): one per size,
// captured again whenever another lane drafts at that size
static bool draft_graphs_per_lane() {
    static const bool on = [] {
        const long long v = env_int("FNX_DRAFT_GRAPHS", 0);
        if (v != 0 && v != 1) throw std::runtime_error("FNX_DRAFT_GRAPHS: 0 or 1, got " + std::to_string(v));
        return v == 1;
    }();
    return on;
}

static CardBuf::GraphSlot& draft_slot(CardBuf& b, int lane, int T) {
    if (b.mtp_lane_graphs.size() <= (size_t) lane)
        b.mtp_lane_graphs.resize((size_t) lane + 1, std::vector<CardBuf::GraphSlot>(MAXT + 1));
    return b.mtp_lane_graphs[(size_t) lane][(size_t) T];
}

int Engine::draft_rows(const std::vector<const float*>& src, int T, const std::vector<int>& tokens, int pos0,
                       const Penalties::Row* pen, bool cands) {
    if (!mtp_) throw std::runtime_error("draft: no draft layer attached");
    if (T < 1 || T > MAXT || (int) tokens.size() != T) throw std::runtime_error("draft: 1..MAXT rows, one token each");
    if (pos0 < 0 || pos0 + T > max_ctx_) throw std::runtime_error("draft: cells out of the context");
    ensure_pages(pos0 + T);
    if (!h_.mtp_emb) throw std::runtime_error("draft: mtp_attach first");
    const auto t0 = std::chrono::steady_clock::now();
    // the tokens' embeddings (Q8_0 rows of the main table; the token after row t sits at cell pos0 + t + 1)
    for (int t = 0; t < T; ++t) embed_token(tokens[t], pos0 + t + 1, h_.mtp_emb + (size_t) t * N);
    h_.mtp_ctl[0] = pos0;
    h_.mtp_ctl[1] = (int) ring_tag();
    // the penalized tokens in each card's slice of the draft vocabulary: {k, indexes, counts}
    int pen_k[NCARD] = {};
    if (pen) {
        if ((int) pen->counts.size() > PEN_CAP) throw std::runtime_error("draft: more penalized tokens than " + std::to_string(PEN_CAP));
        h_.mtp_pen_par[0] = pen->repeat, h_.mtp_pen_par[1] = pen->freq, h_.mtp_pen_par[2] = pen->present;
        for (int c = 0; c < NCARD; ++c) {
            const MtpCard& mc = mtp_->cards[c];
            int* hp = h_.mtp_pen + (size_t) c * (1 + 2 * PEN_CAP);
            int k = 0;
            for (const auto& [tok, cnt] : pen->counts) {
                const int di = tok >= 0 && tok < (int) draft_index_.size() ? draft_index_[(size_t) tok] : -1;
                if (di >= mc.dv0 && di < mc.dv1) hp[1 + k] = di - mc.dv0, hp[1 + PEN_CAP + k] = cnt, ++k;
            }
            std::memmove(hp + 1 + k, hp + 1 + PEN_CAP, (size_t) k * 4);   // counts right after the indexes
            hp[0] = pen_k[c] = k;
        }
    } else {
        for (int c = 0; c < NCARD; ++c) h_.mtp_pen[(size_t) c * (1 + 2 * PEN_CAP)] = 0;
    }
    const std::vector<int> key = graph_key({cur_});
    // each card's graph for this size and lane (FNX_DRAFT_GRAPHS=1), else the size's graph slot (graph_pick)
    std::vector<CardBuf::GraphSlot*> gs;
    bool hit = false;
    if (draft_graphs_per_lane()) {
        for (CardBuf* b : cb_) gs.push_back(&draft_slot(*b, cur_, T));
        hit = gs[0]->exec && gs[0]->key == key;
    } else {
        const size_t gi = graph_pick(cb_[0]->mtp_graphs, T, key, hit);
        for (CardBuf* b : cb_) gs.push_back(&b->mtp_graphs[gi]);
    }
    if (!hit) {   // capturing queues no work
        const auto tc = std::chrono::steady_clock::now();
        GraphCapture<NCARD> capture;
        for (int c = 0; c < NCARD; ++c) {
            if (!card_drafts(c)) continue;   // pipeline stages: the draft layer is its stage's cards'
            ck(cudaSetDevice(cb_[c]->dev), "set");
            capture.begin(c, cb_[c]->dev, cb_[c]->st);
        }
        mtp_enqueue(T);
        for (size_t c = 0; c < cb_.size(); ++c) {
            if (!card_drafts((int) c)) continue;
            ck(cudaSetDevice(cb_[c]->dev), "set");
            capture.install(c, gs[c]->exec);
            gs[c]->key = key;
        }
        ++captures_draft;
        captures_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    on_cards([&](int c) {
        if (!card_drafts(c)) return;
        CardBuf& b = *cb_[c];
        ck(cudaMemcpyAsync(b.mtp_src, src[c], (size_t) T * ROW_W * 4, cudaMemcpyDeviceToDevice, b.st), "draft source rows");
        ck(cudaMemcpyAsync(b.mtp_emb, h_.mtp_emb, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "draft embeddings");
        ck(cudaMemcpyAsync(b.mtp_ctl, h_.mtp_ctl, 2 * sizeof(int), cudaMemcpyHostToDevice, b.st), "draft ctl");
        ck(cudaMemcpyAsync(b.mtp_pen, h_.mtp_pen + (size_t) c * (1 + 2 * PEN_CAP), (size_t) (1 + 2 * pen_k[c]) * 4,
                           cudaMemcpyHostToDevice, b.st), "draft penalties");
        if (pen_k[c]) ck(cudaMemcpyAsync(b.mtp_pen_par, h_.mtp_pen_par, 3 * 4, cudaMemcpyHostToDevice, b.st), "draft penalties");
        ck(cudaEventRecord(b.ev0, b.st), "event");
        ck(cudaGraphLaunch(gs[(size_t) c]->exec, b.st), "graph launch");
        const MtpCard& mc = mtp_->cards[c];
        const int nv = mc.dv1 - mc.dv0, last = MTP_HEAD_EVERY_ROW ? T - 1 : 0;   // the last row's head row
        if (cands && nv > 0) {   // the last row's logits are penalized already
            ck(cudaMemsetAsync(b.mtp_tk_err, 0, 4, b.st), "draft top err");
            fnx::top_tokens(b.mtp_logits + (size_t) last * nv, nv, 1, mc.dv0, b.mtp_zero, b.mtp_zero, b.mtp_zero, 0, b.mtp_pen_par,
                       b.mtp_tk_v, b.mtp_tk_i, b.mtp_tk_err, b.st);
        }
        ck(cudaEventRecord(b.ev1, b.st), "event");
        ck(cudaMemcpyAsync(&h_.bv[c], b.mtp_bv + last, 4, cudaMemcpyDeviceToHost, b.st), "draft v");
        ck(cudaMemcpyAsync(&h_.bi[c], b.mtp_bi + last, 4, cudaMemcpyDeviceToHost, b.st), "draft i");
        ck(cudaMemcpyAsync(&h_.err[c], err_word(b), 4, cudaMemcpyDeviceToHost, b.st), "window err");
        if (cands && nv > 0) {
            ck(cudaMemcpyAsync(h_.mtp_tk_v + (size_t) c * TOPK_N, b.mtp_tk_v, TOPK_N * 4, cudaMemcpyDeviceToHost, b.st), "draft top v");
            ck(cudaMemcpyAsync(h_.mtp_tk_i + (size_t) c * TOPK_N, b.mtp_tk_i, TOPK_N * 4, cudaMemcpyDeviceToHost, b.st), "draft top i");
            ck(cudaMemcpyAsync(h_.mtp_tk_err + c, b.mtp_tk_err, 4, cudaMemcpyDeviceToHost, b.st), "draft top err");
        }
    });
    unsigned err = 0;
    float gpu_ms = 0.f;
    for (int c = 0; c < NCARD; ++c) {
        if (!card_drafts(c)) continue;
        ck(cudaSetDevice(cb_[c]->dev), "set");
        ck(cudaStreamSynchronize(cb_[c]->st), "draft sync");
        err |= h_.err[c];
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, cb_[c]->ev0, cb_[c]->ev1), "event time");
        gpu_ms = std::max(gpu_ms, ms);
    }
    last_draft_gpu_ms = gpu_ms;
    if (const char* e = window_error(err, true)) throw std::runtime_error(std::string("draft: ") + e);
    int best = stage(stages().draft).c0;   // card 0 without stages
    for (int c = best + 1; c < NCARD; ++c)
        if (mtp_->cards[c].dv1 > mtp_->cards[c].dv0 && h_.bv[c] > h_.bv[best]) best = c;
    if (cands) {
        last_draft_cands.clear();
        for (int c = 0; c < NCARD; ++c) {
            if (mtp_->cards[c].dv1 <= mtp_->cards[c].dv0) continue;
            if (h_.mtp_tk_err[c] & 16u) throw std::runtime_error("draft: the draft layer's logits hold a NaN or inf");
            for (int k = 0; k < TOPK_N; ++k)
                last_draft_cands.emplace_back(h_.mtp_tk_v[(size_t) c * TOPK_N + k], mtp_->vocab[h_.mtp_tk_i[(size_t) c * TOPK_N + k]]);
        }
        std::sort(last_draft_cands.begin(), last_draft_cands.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        last_draft_cands.resize(TOPK_N);
    }
    last_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return mtp_->vocab[h_.bi[best]];
}

}  // namespace fnx

FNX_CODE_MODULE
