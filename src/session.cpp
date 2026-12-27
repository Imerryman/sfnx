#include "session.hpp"
#include "session_stops.hpp"
#include "env.hpp"
#if FNX_DS41
#include "ds41_prompt_pipeline.hpp"
#include "ds41_vision.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace fnx {

namespace {
constexpr int LOOKUP_N = 3;   // n-gram length of the lookup drafts
constexpr int LOOKUP_MIN = 3;   // the fewest lookup drafts a round offers (Session::lookup)
constexpr size_t PARK_MIN = 1024;   // a conversation shorter than this is read again rather than parked
// a live conversation cut back by at least this many tokens is parked first, however much the new prompt shares
constexpr size_t DROP_PARK_MIN = 2048;
constexpr size_t MAX_CKPTS = 6;     // checkpoints kept per conversation
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// FNX_READ_TAIL=N (0, off, to MAXT - 1): a prompt's last tokens, N at most, that a read would give a pass of their own go
// in the first window instead, before its last token. A chat's turn ends in the assistant's opening (3 to 9 tokens past
// the checkpoint at its boundary): every layer once more for them, 60 to 130 ms on four V100s, against ~1.5 ms a row.
// Not DeepSeek's: with FNX_DS41_DRAFT_FIRST a prompt's first window is one that its lane shares with others, or has
// drafts, and either way it takes the prompt's last token and nothing before that
int read_tail() {
    static const int n = [] {
        const long long v = env_int("FNX_READ_TAIL", 0);
        if (v < 0 || v > MAXT - 1) throw std::runtime_error("FNX_READ_TAIL: 0 to " + std::to_string(MAXT - 1) + ", got " + std::to_string(v));
        if (v && FNX_DS41) throw std::runtime_error("FNX_READ_TAIL: not with DeepSeek, whose reads take in all of a prompt but its last token");
        return (int) v;
    }();
    return n;
}
bool reads_last_rows() { return procs() || read_tail() > 0; }

double Dist::prob(int id) const {
    for (size_t i = 0; i < ids.size(); ++i)
        if (ids[i] == id) return p[i];
    return 0.0;
}

Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s) {
    const int k = (s.top_k <= 0 || s.top_k > (int) cand.size()) ? (int) cand.size() : s.top_k;
    int keep = k;
    const double mx = cand[0].first;
    if (s.top_p < 1.f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) cand[i].first - mx);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) cand[i].first - mx) / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = cand[0].first + std::log(s.min_p);
        for (int i = 1; i < keep; ++i)
            if (cand[i].first < thresh) {
                keep = i;
                break;
            }
    }
    Dist d;
    const double inv_t = 1.0 / s.temperature, smx = cand[0].first * inv_t;
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        d.ids.push_back(cand[i].second);
        d.p.push_back(std::exp(cand[i].first * inv_t - smx));
        sum += d.p.back();
    }
    for (double& v : d.p) v /= sum;
    return d;
}

int draw(const Dist& d, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.p[i];
        if (u < cum) return d.ids[i];
    }
    return d.ids.back();
}

namespace {
// each penalized token once with its count among the last n of seq
std::vector<std::pair<int, int>> window_counts(const std::vector<int>& seq, int n) {
    std::vector<std::pair<int, int>> out;
    const size_t start = seq.size() > (size_t) n ? seq.size() - n : 0;
    for (size_t i = start; i < seq.size(); ++i) {
        if (seq[i] >= Engine::IMAGE_TOK) continue;   // image cells are not vocabulary tokens
        auto it = std::find_if(out.begin(), out.end(), [&](const std::pair<int, int>& c) { return c.first == seq[i]; });
        if (it == out.end()) out.emplace_back(seq[i], 1);
        else ++it->second;
    }
    return out;
}
}  // namespace

Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s) {
    Engine::Penalties::Row r;
    r.repeat = s.pen_repeat;
    r.freq = s.pen_freq;
    r.present = s.pen_present;
    r.counts = window_counts(seq, s.pen_last_n);
    return r;
}

bool penalizes(const Sampling& s) {
    return s.temperature > 0.f && s.pen_last_n > 0 && (s.pen_repeat != 1.f || s.pen_freq != 0.f || s.pen_present != 0.f);
}

void check_sampling(const Sampling& s) {
    auto bad = [](const std::string& what) { throw std::runtime_error("sampling: " + what); };
    if (!std::isfinite(s.temperature) || s.temperature < 0.f) bad("temperature must be a finite number >= 0");
    if (s.temperature == 0.f) return;   // greedy: the other values are not used
    if (!(s.top_p > 0.f && s.top_p <= 1.f)) bad("top_p must be in (0, 1]");
    if (!(s.min_p >= 0.f && s.min_p <= 1.f)) bad("min_p must be in [0, 1]");
    if (s.top_k < 0) bad("top_k must be >= 0");
    if (!(std::isfinite(s.pen_repeat) && s.pen_repeat > 0.f)) bad("penalty_repeat must be a finite number > 0");
    if (!std::isfinite(s.pen_freq) || !std::isfinite(s.pen_present)) bad("penalty_freq and penalty_present must be finite");
    if (s.pen_last_n < 0) bad("penalty_last_n must be >= 0");
    if (penalizes(s) && s.pen_last_n > Engine::PEN_CAP) bad("penalty_last_n above " + std::to_string(Engine::PEN_CAP));
}

int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    return draw(make_dist(cand, s), unif(rng));
}

const char* finish_name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::cancel: return "cancel";
    }
    return "?";
}

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane)
    : e_(e), K_(K), LK_(lookup_k), eos_(std::move(eos)), turn_(turn), lane_(lane), cache_(std::move(cache)) {
    if (K_ < 1 || K_ + 1 > MAXT) throw std::runtime_error("session: K must be 1.." + std::to_string(MAXT - 1));
    if (LK_ < 0 || LK_ + 1 > MAXT) throw std::runtime_error("session: lookup drafts must be 0.." + std::to_string(MAXT - 1));
    if (!cache_) throw std::runtime_error("session: no cache");
    const auto ends = env_int("FNX_PROMPT_CHECKPOINT", 0);
    if (ends != 0 && ends != 1) throw std::runtime_error("FNX_PROMPT_CHECKPOINT: 0 or 1");
    prompt_checkpoint = ends == 1;
    const auto shared = env_int("FNX_SHARED_CHECKPOINT", 0);
    if (shared != 0 && shared != 1) throw std::runtime_error("FNX_SHARED_CHECKPOINT: 0 or 1");
    shared_checkpoint = shared == 1;
    (void) read_tail();   // (a value it refuses stops the start, not the first read)
    cache_->live.push_back(&live_);
}
Session::~Session() { cache_->live.erase(std::remove(cache_->live.begin(), cache_->live.end(), &live_), cache_->live.end()); }

Session::Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, size_t cache_bytes, int lane)
    : Session(e, K, lookup_k, std::move(eos), turn, std::make_shared<ConvCache>(), lane) {
    cache_->budget = cache_bytes;
}

bool Session::is_eos(int t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }

struct Session::Begun {
    size_t at = 0, body = 0;   // what the lane holds of the prompt, and what it is to hold
    Stops stops;
    bool caching = false, near = false;   // near: a message begins so soon that no stop is made for it, and the state at `at` is kept in its place
    std::chrono::steady_clock::time_point t0;
    std::vector<int> prompt;   // (of one that line_begin() began: whose it is, and what was found out by then)
    int keep = -1;
    GenStats st;
    long id = 0;
};

// A read that is stopped on its way, or fails, leaves by a throw. What it has put into the cache by then takes of the budget like everything else
void Session::read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints) {
    const auto t0 = begun_ && begun_->prompt == prompt ? begun_->t0 : std::chrono::steady_clock::now();   // (what line_begin() has got ready for it is part of its time)
    try {
        read_prompt_(prompt, st, progress, hints);
    } catch (...) {
        st.prompt_ms = ms_since(t0);   // (a read that is stopped or gives way took its time as well, and its DONE says so)
        evict(0);
        throw;
    }
}

void Session::read_prompt_(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints) {
    Begun b;
    if (const auto was = std::exchange(begun_, nullptr); was && was->prompt == prompt && was->keep == hints.keep && was->caching == (cache_->budget > 0 && hints.cache) &&
                                                         e_.lane_pos(lane_) == (int) was->at)
        b = std::move(*was), st = b.st, e_.use_lane(lane_);
    else begin_(b, prompt, st, hints);
    pieces_(b, prompt, st, progress, hints);
    end_(b, prompt, st);
}

#if FNX_DS41
long Session::line_begin(const std::vector<int>& prompt, GenStats& st, const ReadHints& hints, int most) {
    try {
        auto b = std::make_unique<Begun>();
        begun_.reset();
        begin_(*b, prompt, st, hints);
        b->prompt = prompt, b->keep = hints.keep;
        const size_t n = b->body - b->at;
        // (a stop at the very place the read goes on from is none on its way: that state is kept, and the piece goes in line. Only where the first message ends it is read()'s, which copies that message into the cache)
        const bool here = b->stops.at.size() > 1 && b->stops.at.front() == b->at && b->stops.root != b->at;
        const bool alone = b->stops.at.size() > (here ? 2 : 1) || e_.read_to() || n > (size_t) std::min(most, e_.line_most()) || !hints.images.empty() ||
                           std::any_of(prompt.begin() + (long) b->at, prompt.end(), [](int t) { return t >= Engine::IMAGE_TOK; });
        if (alone || n < (size_t) e_.line_least()) {
            b->st = st, begun_ = std::move(b);
            return alone ? ALONE : IN_WINDOWS;
        }
        if (b->near || here) checkpoint(live_, st);
        const auto post = [&] { b->id = e_.line_post(std::vector<int>(prompt.begin() + (long) b->at, prompt.begin() + (long) b->body), hints.unwanted); };
        if (!hints.unless_stopped) post();
        else if (!hints.unless_stopped(post)) return evict(0), STOPPED;
        line_ = std::move(b);
        return line_->id;
    } catch (...) {
        evict(0);
        throw;
    }
}
void Session::line_end(GenStats& st) {
    if (!line_) throw std::logic_error("session: nothing of this conversation is in line");
    const auto b = std::move(line_);
    e_.line_book(b->id);
    end_(*b, b->prompt, st);
}
bool Session::line_drop() {
    if (!line_) throw std::logic_error("session: nothing of this conversation is in line");
    if (!e_.line_drop(line_->id)) return false;
    line_.reset();
    evict(0);
    return true;
}
#endif

// The lane gets what the prompt can start from, and the read its stops.
void Session::begin_(Begun& b, const std::vector<int>& prompt, GenStats& st, const ReadHints& hints) {
    if (prompt.empty()) throw std::runtime_error("session: an empty prompt");
    take_(lane_);
    if ((int) prompt.size() + 1 > e_.max_ctx()) throw Refused("session: the prompt does not fit the context");
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int) prompt.size();
    const size_t body = (size_t) n - 1;   // the tokens the engine is to hold before generate()
    const bool caching = cache_->budget > 0 && hints.cache;
    st.matched = st.saved = 0;
    st.save_ms = st.restore_ms = 0;
#if FNX_DS41
    const bool in_bulk = e_.reads_in_bulk();
#else
    constexpr bool in_bulk = false;
#endif
    StopRules rules;
    rules.turn = turn_;
    rules.at_end = prompt_checkpoint;
#if FNX_DS41
    rules.system[0][0] = rules.system[1][0] = 0, rules.system[0][1] = rules.system[1][1] = 128799;   // <BOS><|System|>; the turn token is <|User|>
    rules.inside = true, rules.bulk = in_bulk;
    rules.answer = 128804;   // <|Assistant|>
#else
    rules.system[0][0] = rules.system[1][0] = turn_, rules.system[0][1] = 8678, rules.system[1][1] = 33259;   // <|im_start|>, the turn token; system, developer
#endif
    // how much of a conversation the prompt can start from: all of it when the prompt extends it, else its longest
    // checkpoint inside the shared prefix (ck: that checkpoint, -1 for all). read_to: a read that was stopped (Engine::
    // read_to): all of it is only good to a read that goes at least that far, and stops nowhere before (read_stops).
    // Where the draft layer pairs a row with the token after it (Qwen's, Nano's; not DeepSeek's), the last such row of a
    // state has the token that came next in its time, and a prompt that goes on otherwise gets it too. A first draft may be
    // worse for it. The output is not: a draft counts only where the model accepts it. Reading the state again would cost more
    auto usable = [&](const std::vector<int>& toks, const std::vector<State>& ckpts, int read_to, int& ck) -> size_t {
        size_t c = 0;
        while (c < toks.size() && c < body && toks[c] == prompt[c]) ++c;
        st.matched = std::max(st.matched, (int) c);
        if (shared_checkpoint) rules.shared.push_back(c);
        ck = -1;
        if (c == toks.size() && body >= (size_t) read_to) return c;
        size_t best = 0;
        for (size_t i = 0; i < ckpts.size(); ++i)
            if (ckpts[i]->tokens.size() <= c && ckpts[i]->tokens.size() >= best) {
                best = ckpts[i]->tokens.size();
                ck = (int) i;
            }
        return best;
    };
    const std::vector<int> hist = e_.history();
    int ck_live = -1;
    const size_t from_live = usable(hist, live_.ckpts, e_.read_to(), ck_live);
    int best_parked = -1, ck_parked = -1;
    size_t from_parked = 0;
    std::vector<State> no_room;   // of parked conversations that could not be brought back just now
    const auto choose = [&] {
        best_parked = ck_parked = -1, from_parked = 0;
        for (size_t i = 0; i < cache_->parked.size(); ++i) {
            if (std::count(no_room.begin(), no_room.end(), cache_->parked[i].kv)) continue;
            int ck = -1;
            const size_t u = usable(cache_->parked[i].kv->tokens, cache_->parked[i].ckpts, cache_->parked[i].kv->read_to, ck);
            // (no better than a first message on its own: that, it stays where it is, and a conversation leaves the cache for this one)
            if (u > from_parked || (u && u == from_parked && cache_->parked[i].first)) {
                from_parked = u;
                best_parked = (int) i;
                ck_parked = ck;
            }
        }
    };
    choose();
    const bool leaves = from_live * 2 < hist.size() || hist.size() - from_live >= DROP_PARK_MIN;   // the lane holds much that the prompt does not go on from
#if FNX_DS41
    // FNX_DS41_READ_LINE: copies are to come, so whoever writes has a window right before them (hints.before_copy). Then all is decided anew, and from there until the prompt is in line nobody else runs. So no writer
    // ever meets pages that are held for a conversation that is not there yet, nor a lane that is half emptied, and nobody has the lane emptied that this read may have to go on from. They stand still for both
    // copies: 0.22 s with the longest conversations measured (155,000 tokens out, 181,000 in)
    if (hints.before_copy && (from_parked > from_live || (caching && leaves))) {
        if (from_parked > from_live) cache_->parked[(size_t) best_parked].used = ++cache_->clock;   // (nobody who needs room meanwhile puts out the one it is to begin from)
        hints.before_copy();
        ReadHints then = hints;
        then.before_copy = nullptr;
        return begin_(b, prompt, st, then);
    }
#endif
    // the live sequence goes to host memory when the prompt leaves most of it (another conversation)
    auto park_live = [&] {
        if (caching) park_live_();
    };
    bool restored = false;
    while (from_parked > from_live && !restored) {
        Conv c = cache_->parked[(size_t) best_parked];   // (its states are shared, not copied)
        // All of it comes back, be it for a checkpoint near its beginning, and the pool may have no pages for that though the prompt fits. The lane
        // holds what it held then, and the conversation stays parked: on with the next best start, another parked one, the lane's own beginning or none.
        // (Before the lane's own is parked: a copy made for nothing could push this one out)
        try {
            e_.take_pages((int) c.kv->tokens.size());
        } catch (const Refused& x) {
            std::fprintf(stderr, "conversation cache: %zu tokens cannot come back for the first %zu: %s\n", c.kv->tokens.size(), from_parked, x.what());
            // (another lane's was parked to make room, and this one put out for it: it is the one that was asked for, so the oldest goes in its place)
            if (std::none_of(cache_->parked.begin(), cache_->parked.end(), [&](const Conv& p) { return p.kv == c.kv; })) {
                c.used = ++cache_->clock;
                cache_->parked.push_back(c);
                evict(0);
            }
            no_room.push_back(c.kv);
            choose();
            continue;
        }
        try {
            park_live();
        } catch (...) {
            e_.give_pages_back();
            throw;
        }
        const auto t_load = std::chrono::steady_clock::now();
        e_.load_state(*c.kv);
        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);
        // A first message is for every conversation that starts with it. Taken along by the first, the one after read it all again.
        // And one that this only shares a beginning with, down to a checkpoint of it, may be somebody else's: it stays whole too, but is the first to go
        // when the budget is short, as it may as well be what this conversation was before its last turn came back otherwise.
        // (found again: making room for it may have parked another lane's conversation, and put others out)
        const auto own = std::find_if(cache_->parked.begin(), cache_->parked.end(), [&](const Conv& p) { return p.kv == c.kv; });
        if (own != cache_->parked.end()) {
            if (own->first) own->used = ++cache_->clock;
            else if (ck_parked >= 0) own->used = 0;
            else cache_->parked.erase(own);
        }
        c.first = false;
        st.restore_ms += ms_since(t_load);
        c.kv.reset();
        live_ = std::move(c);
        std::fprintf(stderr, "conversation cache: restored %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", from_parked, ms_since(t_load),
                     cache_->parked.size(), bytes_held());
        restored = true;
    }
    no_room.clear();   // (the cache may let one of them go while the prompt is read, and its memory with it)
    if (!restored && (from_live < hist.size() || e_.read_to() == Engine::LANE_LOST)) {   // (a lost lane has to go back, be it to a checkpoint at its very end, or be it empty)
        if (leaves) park_live();
        if (ck_live >= 0) {
            const auto t_load = std::chrono::steady_clock::now();
            e_.load_state(*live_.ckpts[(size_t) ck_live]);
            st.restore_ms += ms_since(t_load);
        } else {
            e_.reset();
            live_ = Conv{};
        }
    }
    // checkpoints past where the engine now is belong to the text it left
    e_.set_images(hints.images);
    const size_t at = (size_t) e_.pos();
    while (!live_.ckpts.empty() && live_.ckpts.back()->tokens.size() > at) live_.ckpts.pop_back();
    live_.used = ++cache_->clock;
    st.prompt_tokens = n;
    st.reused = (int) at;
    if (hints.under_way) hints.under_way((int) at, n);   // how much there is to read, before any of it is
    // the rest in the pieces between its stops
    if (shared_checkpoint)
        for (int l = 0; l < e_.lanes(); ++l) {   // (one that another lane holds just now begins like it as well as a parked one)
            const std::vector<int>& h = e_.lane_history(l);
            size_t c = 0;
            while (l != lane_ && c < h.size() && c < body && h[c] == prompt[c]) ++c;
            rules.shared.push_back(c);
        }
    // A read that goes on where its progress stopped one leaves in the cache what one in one go does: what belongs to this very place, if nobody holds the
    // state of it, and the first message on its own
    const auto here = [&](const State& s) { return s->tokens.size() == at && std::equal(s->tokens.begin(), s->tokens.end(), prompt.begin()); };
    rules.here = at && !e_.read_to() && (live_.ckpts.empty() || !here(live_.ckpts.back())) &&
                 std::none_of(cache_->parked.begin(), cache_->parked.end(), [&](const Conv& p) { return p.first && here(p.kv); });
    rules.inside = rules.inside || live_.opening;
    b.stops = read_stops(prompt, at, hints.keep, e_.read_to(), caching, rules);
    live_.opening = b.stops.root != 0;
    if (in_bulk && caching && at && !e_.read_to() && !prompt_checkpoint)   // (no stop for a boundary that near: read_stops)
        if (const size_t i = last_turn(prompt, turn_, at, body); i && i <= at + STOP_NEAR) b.near = true;
    b.at = at, b.body = body, b.caching = caching, b.t0 = t0;
}

// From where the lane is to the prompt's end, stop by stop.
void Session::pieces_(const Begun& b, const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints) {
#if FNX_DS41
    const auto bulk_prefill = [&](const std::vector<int>& rows, size_t pos, size_t next, bool resume) {
        struct BulkHints {
            Engine& e;
            ~BulkHints() {
                e.bulk_go_on = nullptr;
                e.bulk_beside = nullptr;
                e.bulk_through = nullptr;
                e.bulk_most = 0;
                e.bulk_resume = false;
            }
        } asked{e_};
        e_.bulk_go_on = hints.go_on;
        if (int(b.body - b.at) >= hints.beside_from) e_.bulk_beside = hints.beside;
        e_.bulk_most = hints.chunk_rows ? hints.chunk_rows() : 0;
        if (hints.under_way) e_.bulk_through = [&, pos](int n) { hints.under_way(int(pos) + n, int(prompt.size())); };
        e_.bulk_resume = resume;
        e_.prefill(rows, prompt[next]);
    };
#endif
    enum class Span { text, picture, stopped };
    const auto read_span = [&](size_t end, size_t& pos, [[maybe_unused]] Span kind, [[maybe_unused]] bool resume = false) {
#if FNX_DS41
        const bool text = kind == Span::text;
        const bool picture_bulk = kind == Span::picture && ds41::vision_bulk() && e_.reads_in_bulk() && e_.can_pair_prompt();
        while (end > pos && hints.pair_prompt && progress && (text || picture_bulk)) {
            const size_t left = end - pos;
            const int rows = text ? e_.prompt_segment(left) : (left >= size_t(e_.line_least()) ? int(left) : 0);
            if (!rows) break;
            const size_t next = pos + size_t(rows);
            bulk_prefill(std::vector<int>(prompt.begin() + pos, prompt.begin() + next), pos, next, false);
            const size_t got = size_t(e_.pos());
            if (e_.in_flight() || e_.lane() != lane_ || got <= pos || got > next || (got < next && !hints.go_on))
                throw std::runtime_error("ds41: prompt pair did not settle on the reading lane");
            pos = got;
            progress(int(pos), int(prompt.size()));
        }
#endif
        if (end > pos) {
            std::vector<int> seg(prompt.begin() + pos, prompt.begin() + end);
#if FNX_DS41
            // A submission hook requires a callable boundary even if it
            // declines this chunk and the caller omitted progress.
            if (!progress && !e_.on_prefill_submitted) e_.on_prefill_chunk = nullptr;
            else
#endif
            e_.on_prefill_chunk = [&, pos](int done) {
                if (progress) progress((int) pos + done, int(prompt.size()));
            };
            try {   // progress may end the read at a chunk boundary (by throwing): the engine holds what was read
#if FNX_DS41
                if (resume) bulk_prefill(seg, pos, end, true);
                else
#endif
                    e_.prefill(seg, prompt[end]);
            } catch (...) {
                e_.on_prefill_chunk = nullptr;
                throw;
            }
            e_.on_prefill_chunk = nullptr;
#if FNX_DS41
            if (resume) {
                const size_t got = size_t(e_.pos());
                if (e_.in_flight() || e_.lane() != lane_ || got <= pos || got > end || (got < end && !hints.go_on))
                    throw std::runtime_error("ds41: stopped prompt did not settle on the reading lane");
                pos = got;
                return;
            }
#endif
            pos = end;
        }
    };
    const auto& [cps, root, shared] = b.stops;
    const size_t body = b.body;
    const bool caching = b.caching;
    if (b.near) checkpoint(live_, st);
    // whether what is left behind `from` goes in the first window (unread()), without a pass of its own
    const auto left_over = [&](size_t from) {
        return body - from <= (size_t) read_tail() && !(prompt_checkpoint && caching) &&   // (that one keeps the state behind all of the prompt)
               std::none_of(prompt.begin() + (long) from, prompt.end(), [](int t) { return t >= Engine::IMAGE_TOK; });
    };
    const size_t before = cps.size() > 1 ? cps[cps.size() - 2] : b.at;   // the last stop but the prompt's end
    ends_at_ = left_over(before) ? before : body;
    size_t pos = b.at;
    for (size_t end : cps) {
        if (end == body && left_over(pos)) break;
#if FNX_DS41
        // Let the existing non-interruptible path see just two complete
        // windows, or a bulk read all there is. Never cross a checkpoint.
        // Only report a committed prefix, even when the next progress
        // call immediately yields this lane.
        if (!hints.images.empty()) {
            while (pos < end) {
                if (const int unfinished = e_.read_to()) {
                    // read_stops keeps every checkpoint at or after this boundary.
                    // Keep the old end in one prefill request. Any earlier picture edge is internal to it.
                    const bool resume = hints.pair_prompt && progress && e_.reads_in_bulk() && e_.can_pair_prompt() &&
                                        ds41::vision_resume_bulk();
                    read_span(size_t(unfinished), pos, Span::stopped, resume);
                    continue;
                }
                const bool text = !ds41::image_cell(prompt[pos]);
                read_span(ds41::vision_span_end(prompt, pos, end), pos, text ? Span::text : Span::picture);
            }
        } else
#endif
            read_span(end, pos, Span::text);
        if (end == body) break;
        if (end == root || (end == shared && end <= SHARED_MOST)) {
            bool have = false;
            for (const Conv& p : cache_->parked) have = have || (p.kv->tokens.size() == end && std::equal(p.kv->tokens.begin(), p.kv->tokens.end(), prompt.begin()));
            if (!have) {
                const auto t_root = std::chrono::steady_clock::now();
                Conv c;
                c.kv = e_.save_state(true);
                for (const State& s : live_.ckpts)   // the checkpoints inside it (every ROOT_STEP)
                    if (s->tokens.size() < end) c.ckpts.push_back(s);
                c.len = end;
                c.used = ++cache_->clock;
                c.first = true;
                cache_->parked.push_back(std::move(c));
                std::fprintf(stderr, "conversation cache: %s (%zu tokens) parked on its own with %zu checkpoints inside, in %.0f ms\n",
                             end == root ? "the first message" : "what two conversations begin with", end, cache_->parked.back().ckpts.size(), ms_since(t_root));
            }
            if (end == root) live_.opening = false;
        }
        checkpoint(live_, st);
    }
    // (a read that was stopped on its way has left by a throw: what it left is no state to go on from)
}

void Session::end_(const Begun& b, const std::vector<int>& prompt, GenStats& st) {
    const int n = (int) prompt.size();
    const size_t body = b.body;
    // Nothing may have been read at all: the lane held the prompt, as a reply's end, and there is no checkpoint yet.
    if (prompt_checkpoint && b.caching) checkpoint(live_, st);
    live_.len = body;
    evict(0);
    prompt_ = prompt;
    st.prompt_ms = ms_since(b.t0);
    if (st.matched > st.reused || prompt_checkpoint || env_flag("FNX_CACHE_TRACE"))
        std::fprintf(stderr, "conversation cache: lane %d prompt %d matched %d reused %d reread %d saved %d in %.2f ms restored in %.2f ms\n", lane_, n,
                     st.matched, st.reused, std::max(0, st.matched - st.reused), st.saved, st.save_ms, st.restore_ms);
}

// The state where the lane stands, once: what is left of the conversation's checkpoints begins the lane's text (read_prompt_ lets the others go), so one of that length is
// this state. Copies would fill the MAX_CKPTS places of a conversation whose last turn is edited again and again.
void Session::checkpoint(Conv& c, GenStats& st) {
    if (!c.ckpts.empty() && c.ckpts.back()->tokens.size() == (size_t) e_.pos()) return;
    const auto t0 = std::chrono::steady_clock::now();
    c.ckpts.push_back(e_.save_state(false, cache_->runs_ahead));
    while (c.ckpts.size() > MAX_CKPTS) c.ckpts.erase(c.ckpts.begin());
    ++st.saved;
    st.save_ms += ms_since(t0);
}

// Everything the cache's sessions hold, on their lanes and parked, each state once: a first message shares its checkpoints with the conversations that start from
// it. How many of them are checkpoints
size_t Session::held_(size_t& bytes) const {
    std::set<const Engine::SeqState*> whole, inside;
    const auto add = [&](const Conv& c) {
        if (c.kv) whole.insert(c.kv.get());
        for (const State& s : c.ckpts) inside.insert(s.get());
    };
    for (const Conv* c : cache_->live) add(*c);
    for (const Conv& c : cache_->parked) add(c);
    bytes = 0;
    for (const auto* s : whole) bytes += s->total();
    for (const auto* s : inside) bytes += s->total();
    return inside.size();
}

size_t Session::bytes_held() const {
    size_t bytes = 0;
    held_(bytes);
    return bytes;
}

// the live sequence to host memory, if it is long enough to be worth the copy
void Session::park_live_() {
    const std::vector<int>& hist = e_.history();
    if (cache_->budget == 0 || hist.size() < PARK_MIN) return;
    if (e_.read_to() == Engine::LANE_LOST && live_.ckpts.empty()) return;   // (nothing to begin from in it)
    for (const Conv& p : cache_->parked)   // already parked as it is (a conversation brought back and left unchanged)
        if (p.kv->tokens == hist) return;
    Conv c;
    const auto t_park = std::chrono::steady_clock::now();
    c.kv = e_.save_state(true);
    c.ckpts = live_.ckpts;
    c.len = hist.size();
    c.used = live_.used;
    c.opening = live_.opening;
    cache_->parked.push_back(std::move(c));
    std::fprintf(stderr, "conversation cache: parked %zu tokens in %.0f ms, parked=%zu bytes=%zu\n", hist.size(), ms_since(t_park),
                 cache_->parked.size(), bytes_held());
}

void Session::park() {
    begun_.reset();
    take_(lane_);
    park_live_();
    e_.reset();
    live_ = Conv{};
    evict(0);
}

std::shared_ptr<Engine::SeqState> Session::unload() {
    begun_.reset();
#if FNX_DS41
    e_.refuse_half_read(lane_, "unload");
#endif
    take_(lane_);
    std::shared_ptr<Engine::SeqState> s = e_.save_state(true);
    e_.reset();
    live_ = Conv{};
    return s;
}

void Session::reload(const Engine::SeqState& s) {
    begun_.reset();
    take_(lane_);
    if (e_.pos() != 0) throw std::runtime_error("session: reload onto a lane that holds a conversation");
    e_.load_state(s);
    live_ = Conv{};
    live_.len = s.tokens.size();
    live_.used = ++cache_->clock;
}

void Session::clone_from(const Session& donor, size_t upto) {
    if (this == &donor || lane_ == donor.lane_)
        throw std::runtime_error("session: clone_from onto its own lane");
    if (cache_ != donor.cache_) throw std::runtime_error("session: clone_from across different conversation caches");
#if FNX_DS41
    e_.refuse_half_read(donor.lane_, "clone_from");
#endif
    State at;   // (held here: park() may put it out of the donor's checkpoints, when the budget is short)
    for (const State& s : donor.live_.ckpts)
        if (s->tokens.size() <= upto && (!at || s->tokens.size() > at->tokens.size())) at = s;
    if (!at) throw std::runtime_error("session: clone_from: the donor has no checkpoint inside " + std::to_string(upto) + " tokens");
    const int was = e_.lane();
    try {
        park();   // the target's old conversation goes to the shared cache before its lane is replaced
        take_(donor.lane_);
        std::shared_ptr<Engine::SeqState> state = e_.save_state(true);
        take_(lane_);
        e_.load_state(*state);
        e_.load_state(*at);   // back to the checkpoint; the pages past it go back to the pool
        live_ = donor.live_;   // the checkpoints are immutable and apply to the copied K/V too
        live_.kv.reset();
        const size_t keep = at->tokens.size();
        live_.ckpts.erase(std::remove_if(live_.ckpts.begin(), live_.ckpts.end(), [&](const State& s) { return s->tokens.size() > keep; }),
                          live_.ckpts.end());
        e_.use_lane(was);
    } catch (...) {
        e_.use_lane(was);
        throw;
    }
}

// least recently used parked conversations out until the held states and `need` more fit the budget; then checkpoints of those on the lanes, the lane first
// that was read longest ago
void Session::evict(size_t need) {
    while (bytes_held() + need > cache_->budget && !cache_->parked.empty()) {
        size_t old = 0;
        for (size_t i = 1; i < cache_->parked.size(); ++i)
            if (cache_->parked[i].used < cache_->parked[old].used) old = i;
        std::fprintf(stderr, "conversation cache: evicted %zu tokens\n", cache_->parked[old].len);
        cache_->parked.erase(cache_->parked.begin() + old);
        ++cache_->evictions;
    }
    while (bytes_held() + need > cache_->budget) {
        Conv* old = nullptr;
        for (Conv* c : cache_->live)
            if (!c->ckpts.empty() && (!old || c->used < old->used)) old = c;
        if (!old) break;
        old->ckpts.erase(old->ckpts.begin());
    }
}

CacheStats Session::cache_stats() const {
    CacheStats s;
    s.checkpoints = (int) held_(s.bytes);
    s.parked = (int) cache_->parked.size();
    s.evictions = cache_->evictions;
    return s;
}

// lookup_drafts with this session's LK, after the draft layer's d1
std::vector<int> Session::lookup(const std::vector<int>& ctx, int d1) const {
#if FNX_DS41
    if (e_.lane_has_images(lane_) && ds41::vision_drafts())
        return lookup_drafts(ctx, LK_, d1, ds41::text_after_picture(ctx));
#endif
    return lookup_drafts(ctx, LK_, d1);
}

// A window's cost grows with its rows (Q4: 8 rows ~20 ms, 16 ~34): in a run being copied (a code edit) the match is long
// and the drafts are kept, a short match (new code) is mostly a coincidence
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, size_t first) {
    std::vector<int> r;
    if (lk == 0 || ctx.size() <= LOOKUP_N || first >= ctx.size() - LOOKUP_N) return r;
    const size_t n0 = ctx.size() - LOOKUP_N;
    for (size_t s = n0; s-- > first;)
        if (std::equal(ctx.begin() + s, ctx.begin() + s + LOOKUP_N, ctx.begin() + n0)) {
            if (s + LOOKUP_N < ctx.size() && (d1 < 0 || ctx[s + LOOKUP_N] == d1)) {
                int m = LOOKUP_N;
                while (m < lk && (size_t) (m - LOOKUP_N) < s - first && ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]) ++m;
                const int k = std::min(lk, std::max(LOOKUP_MIN, m));
                r.assign(ctx.begin() + s + LOOKUP_N, ctx.begin() + std::min(ctx.size(), s + LOOKUP_N + k));
            }
            break;
        }
    // an image cell is never a draft (nor anything after it)
    r.erase(std::find_if(r.begin(), r.end(), [](int t) { return t >= Engine::IMAGE_TOK; }), r.end());
    return r;
}

Finish Session::generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                         GenStats& st) {
    if (prompt_.empty()) throw std::runtime_error("session: generate without a prompt read");
    e_.use_lane(lane_);
    if (max_new < 1) throw std::runtime_error("session: max_new must be at least 1");
    const bool sample = s.temperature > 0.f;
    int produced = 0;   // this call's tokens (st may carry an earlier call's)
    check_sampling(s);
    const bool penalize = penalizes(s);
    // When sampling, MTP drafts are drawn from the draft head's own distribution at s (FNX_DRAFT_SAMPLE=0: its argmax),
    // with s's penalties applied to its logits (FNX_DRAFT_PEN=0: without). Either way the output's distribution is the
    // model's: the verify accepts a draft with min(1, p / q) and otherwise draws from max(0, p - q)
    const bool pen_drafts = penalize && env_int("FNX_DRAFT_PEN", 1) != 0;
    const bool samp_drafts = sample && env_int("FNX_DRAFT_SAMPLE", 1) != 0;
    // The MTP chain's length follows acceptance: per chain position, how often a draft that got there stood (decayed,
    // so it follows the text), and each round the length 1..K with the most tokens expected per ms. A round costs about
    // ROUND_MS, a verify row DRAFT_ROW_MS more and a draft call after d1 DRAFT_CALL_MS (Q4, lab, 2026-10-25, prose with
    // K fixed at 1 / 2 / 3 / 4: 12.47 / 14.76 / 16.60 / 18.34 ms a round). FNX_DRAFT_ADAPT=0: always K
    const bool adapt = env_int("FNX_DRAFT_ADAPT", 1) != 0;
    constexpr double ROUND_MS = 11.2, DRAFT_ROW_MS = 1.3, DRAFT_CALL_MS = 0.65, DECAY = 0.97;
    const bool two = speculate && ahead && e_.can_ahead();   // windows ahead (below)
    // the least chance of being kept a guess is run for (above 1: none is, a check of the windows in halves alone)
    static const double AHEAD_MIN = env_num("FNX_AHEAD_MIN", 0.1);
    // the part of a round a window ahead takes off the next one when it is kept (4 + 2 V100s, cut 36: 11.5 of 19 ms left)
    const double saved = two && AHEAD_MIN <= 1.0 ? 0.4 : 0.0;
    std::vector<double> tried(MAXT, 1.0), stood(MAXT, 0.7);   // a prior of 70% at every position
    auto chain_len = [&]() {
        int best = K_;
        double best_rate = -1.0, expect = 1.0, reach = 1.0;
        for (int k = 1; k <= K_; ++k) {   // at least d1: its acceptance stays measured (it pays above ~8% anyway)
            reach *= stood[(size_t) k - 1] / tried[(size_t) k - 1], expect += reach;
            const double kept = reach * stood[(size_t) std::min(k, MAXT - 1)] / tried[(size_t) std::min(k, MAXT - 1)];   // and the token after them
            const double rate = expect / ((ROUND_MS + k * DRAFT_ROW_MS + std::max(0, k - 1) * DRAFT_CALL_MS) * (1.0 - saved * kept));
            if (rate > best_rate) best_rate = rate, best = k;
        }
        return best;
    };
    std::mt19937_64 rng(s.seed ? *s.seed : std::random_device{}());
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const auto t0 = std::chrono::steady_clock::now();
    timing_ = &st;
    std::vector<int> ctx(prompt_);   // every token so far, the next window's first row last
    int x = prompt_.back();
    std::vector<int> tail = unread();   // the first window's rows before x: the prompt's (read()), kept whatever they predict
    tail.pop_back();
    std::vector<int> drafts;
    std::vector<Dist> qs;   // per draft, the distribution it was drawn from; empty: a fixed draft (lookup, argmax)
    bool mtp_round = false;   // the drafts are an MTP chain (its acceptance feeds chain_len)
#if FNX_DS41
    bool ds41_lookup_round = false;   // lookup supplied this window's drafts, if any
#endif
    int mtp_chains = 0;
    // windows ahead (Engine::ahead): while a window's rows are on the last stage the first already runs the next one's,
    // guessed: the token after the window's last draft, then drafts past it. Kept when every draft stood and the token is
    // the guess (when sampling, by the test a draft in its place would take, so the output's distribution stays the
    // model's); else the first stage has run them for nothing, and the right rows wait for what is left of them there
    bool launched = false;       // the window of drafts was such a guess, kept: it is on its way
    bool agreed = true;          // and the draft layer, on the rows that stood since, still drafts the same (greedy)
    int depth = 0;               // the chain position its first draft had
    int chain_src = 0;           // the draft layer's row its next chain call goes on from
    std::vector<int> guess;
    std::vector<Dist> gqs;
    bool guess_mtp = false;      // it is the draft layer's chain (false: a lookup's)
    double lk_tried = 1.0, lk_stood = 0.6;   // guesses behind lookup windows, and those kept (decayed)
    int lk_passed = 0;                       // lookup windows without one since: every 8th runs one, so they stay measured
    auto at_depth = [](size_t j) { return std::min(j, (size_t) MAXT - 1); };   // a chain position's place in tried, stood
    // one draft from the draft layer for the token after pen_seq (the penalty window before it)
    auto draft_one = [&](int T, bool from_main, int src_row, const std::vector<int>& toks, int pos0, const std::vector<int>& pen_seq,
                         Dist& q) {
        Engine::Penalties::Row pen;
        if (pen_drafts) pen = penalty_row(pen_seq, s);
        int d = e_.draft(T, from_main, src_row, toks, pos0, pen_drafts ? &pen : nullptr, samp_drafts);
        st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
        q = Dist{};
        if (samp_drafts) {
            q = make_dist(e_.last_draft_cands, s);
            d = draw(q, unif(rng));
        }
        return d;
    };
    // the guess behind the window of x (at position p) and drafts, empty when it is not worth its rows. A lookup's goes on
    // in the text it copies; a chain's from the draft layer's last row, its calls on the last stage while that one waits
    auto guess_next = [&](int p) {
        guess.clear(), gqs.clear();
        guess_mtp = false;
        if (drafts.empty()) return;
        std::vector<int> seq(ctx);
        seq.insert(seq.end(), drafts.begin(), drafts.end());
        if (!mtp_round) {
            if (AHEAD_MIN > 1.0 || (lk_stood / lk_tried < AHEAD_MIN && ++lk_passed % 8)) return;
            guess = lookup(seq, -1);
            if (!e_.ahead_fits((int) guess.size())) guess.clear();
            gqs.assign(guess.size(), Dist{});
            return;
        }
        const int k = (int) drafts.size();
        double reach = agreed ? stood[at_depth((size_t) k)] / tried[at_depth((size_t) k)] : 0.0;   // the token after them is the chain's next
        for (int j = 0; j < k; ++j) reach *= stood[at_depth((size_t) (depth + j))] / tried[at_depth((size_t) (depth + j))];   // every draft stands
        const int m = 1 + std::min(chain_len(), K_);
        if (reach < AHEAD_MIN || !e_.ahead_fits(m)) return;
        std::vector<int> pen_seq;
        if (pen_drafts) pen_seq.assign(seq.size() > (size_t) s.pen_last_n ? seq.end() - s.pen_last_n : seq.begin(), seq.end());
        guess_mtp = true;
        for (int j = 0; j < m; ++j) {
            Dist q;
            guess.push_back(draft_one(1, false, chain_src, {j ? guess.back() : drafts.back()}, p + k - 1 + j, pen_seq, q));
            gqs.push_back(std::move(q));
            chain_src = 0;
            if (j == 0) {   // as after a commit: the text it copies, when there is one
                const std::vector<int> copy = lookup(seq, guess[0]);
                if (!copy.empty() && e_.ahead_fits((int) copy.size())) {
                    guess = copy, guess_mtp = false;
                    gqs.resize(copy.size());
                    return;
                }
            }
            if (pen_drafts) pen_seq.push_back(guess.back());
        }
    };
#if FNX_DS41
    // ---- ds41 WP11b: plain sampling has no draft call; lookup and block
    // proposals are point masses handled by the same rejection sampler below.
    const auto ds41_drafts = [&] {
        ds41_lookup_round = false;
        drafts.clear();qs.clear();mtp_round=false;
        if (!speculate) return;
        const bool picture = e_.lane_has_images(lane_);
        if (picture && (!ds41::vision_drafts() || ds41::image_draft_token(x) || e_.half_read(lane_))) return;
        drafts=lookup(ctx,-1);
        ds41_lookup_round = true;
        const int ds_room=std::max(0,e_.max_ctx()-e_.pos()-1);
        if(int(drafts.size())>ds_room)drafts.resize(ds_room);
        if(batch_drafts()==BatchDrafts::block){
            const auto ds_t0=std::chrono::steady_clock::now();
            auto block=e_.draft_block({lane_},{x}).at(0);
            st.draft_ms+=ms_since(ds_t0);++st.draft_calls;
            if (picture) ds41::cut_picture_draft(block);
            auto reach=block_reach(block,float(env_num("FNX_BLOCK_CONF",0.7)),std::min(K_,ds_room));
            double lk=0,lp=.8;for(size_t j=0;j<drafts.size();++j){lk+=lp;lp*=.8;}
            if (block_expected(reach) > lk) {
                ds41_lookup_round = false;
                drafts.clear();
                for (size_t j = 0; j < reach.size(); ++j) drafts.push_back(block[j].token);
            }
        }
        qs.assign(drafts.size(),Dist{});
    };
    // ---- end ds41 WP11b
    // FNX_DS41_DRAFT_FIRST=1: the read has left the drafter its rows and the prompt's last token is known, so the first window has drafts too.
    // Without, it takes as long for one token as the others for four or five.
    if (max_new > 1 && e_.pos() > 0 && env_int("FNX_DS41_DRAFT_FIRST", 0)) ds41_drafts();
#endif
    Finish fin = Finish::length;
    for (;;) {
        const bool stopping = stop && stop->load();
        if (stopping && !launched) {   // a window on its way is finished first
            fin = Finish::cancel;
            break;
        }
        // drafts that would run past the context are cut; a window must fit at least its first row
        const int h = (int) tail.size(), room = e_.max_ctx() - e_.pos() - h - 1;
        if (room < 0) break;
        if ((int) drafts.size() > room) drafts.resize(room), qs.resize(room);
        std::vector<int> rows(tail);
        rows.push_back(x);
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        const int p = e_.pos();
        const auto tv = std::chrono::steady_clock::now();
        std::vector<int> o;
        if (two) {
            const double drafting = st.draft_ms;
            if (!launched) e_.verify_launch(rows);
            guess.clear(), gqs.clear();
            if (!stopping) guess_next(p + h);
            if (!guess.empty() && !e_.ahead(guess)) guess.clear(), gqs.clear();
            o = e_.verify_finish();
            launched = false;
            st.ahead += !guess.empty();
            st.verify_ms -= st.draft_ms - drafting;   // the guess's drafts have a line of their own
        } else {
            o = e_.verify(rows);
        }
        st.verify_ms += ms_since(tv);
        st.verify_gpu_ms += e_.last_gpu_ms;
        st.launch_ms += e_.last_launch_ms;
        int n = h + 1;   // rows that stand: the prompt's and x, then the drafts
        bool hit = false;   // and the token after the last of them is the guess's
        if (!sample) {
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
            hit = n == (int) rows.size() && !guess.empty() && o[n - 1] == guess[0];
        } else {
            // speculative sampling: draft rows[j + 1], drawn from q_j (a fixed draft: q_j is all on it), stands with
            // probability min(1, p_j / q_j); else row j's token is drawn from max(0, p_j - q_j) normalized, and the window
            // ends there. All standing: one more from the last row
            const int T = (int) rows.size();
            Engine::Penalties pen;
            if (penalize) {
                std::vector<int> seq(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
                pen.rows.resize((size_t) h);   // the prompt's rows pick nothing
                for (int j = h; j < T; ++j) {
                    if (j > h) seq.push_back(rows[j]);
                    pen.rows.push_back(penalty_row(seq, s));
                }
            }
            const auto cand = e_.top_tokens(T, pen);
            for (n = h; n < T; ++n) {
                Dist d = make_dist(cand[n], s);
                const bool more = n + 1 < T;
                if (more || !guess.empty()) {   // the guess's first token is a draft after the last row
                    const int dr = more ? rows[n + 1] : guess[0];
                    const Dist& q = more ? qs[(size_t) (n - h)] : gqs[0];
                    const bool fixed = q.ids.empty();
                    if (unif(rng) * (fixed ? 1.0 : q.prob(dr)) < d.prob(dr)) {
                        o[n] = dr;
                        if (more) continue;
                        hit = true;
                        ++n;
                        break;
                    }
                    const Dist p0 = d;
                    double rest = 0.0;
                    for (size_t i = 0; i < d.ids.size(); ++i) {
                        const double qi = fixed ? (d.ids[i] == dr ? 1.0 : 0.0) : q.prob(d.ids[i]);
                        d.p[i] = std::max(0.0, d.p[i] - qi);
                        rest += d.p[i];
                    }
                    // p <= q everywhere means p == q, where a draft is never rejected but by rounding: draw from p
                    if (rest > 1e-12) for (double& v : d.p) v /= rest;
                    else d = p0;
                }
                o[n] = draw(d, unif(rng));
                ++n;
                break;
            }
        }
        if (mtp_round) {   // chain position j was reached if every draft before it stood
            const int acc = n - 1 - h;
            for (int j = 0; j < (int) drafts.size() && j <= acc; ++j) {
                const size_t i = at_depth((size_t) (depth + j));
                tried[i] = tried[i] * DECAY + 1.0;
                stood[i] = stood[i] * DECAY + (j < acc ? 1.0 : 0.0);
            }
            if (!guess.empty() && acc == (int) drafts.size()) {   // the guess's first token, a draft further
                const size_t i = at_depth(drafts.size());
                tried[i] = tried[i] * DECAY + 1.0;
                stood[i] = stood[i] * DECAY + (hit ? 1.0 : 0.0);
            }
        } else if (!guess.empty()) {
            lk_tried = lk_tried * DECAY + 1.0;
            lk_stood = lk_stood * DECAY + (hit ? 1.0 : 0.0);
        }
        // emit the accepted drafts' successors in order until a stop: the window keeps the rows before the last emitted
        int used = 0;   // tokens emitted: the rows kept after the prompt's
        bool done = false;
        for (int j = h; j < n && !done; ++j) {
            emit(o[j]);
            ++used;
            ++st.generated;
            ++produced;
            if (is_eos(o[j])) {
                fin = Finish::stop;
                done = true;
            } else if (produced >= max_new) {
                fin = Finish::length;
                done = true;
            }
        }
        const auto tc = std::chrono::steady_clock::now();
        hit = hit && !done;
        if (two) e_.commit(h + used, hit);
        else e_.commit(h + used);
        st.commit_ms += ms_since(tc);
        st.ahead_kept += hit;
#if FNX_DS41
        if (ds41_lookup_round && !drafts.empty()) ++st.lookup_rounds;
#endif
        ++st.rounds;
        st.drafts_offered += (long) drafts.size();
        st.drafts_accepted += used - 1;
        ctx.insert(ctx.end(), o.begin() + h, o.begin() + h + used);
        x = o[h + used - 1];
        // the token after each kept row, for the draft layer: the prompt's rows are followed by the prompt's
        std::vector<int> after(rows.begin() + 1, rows.begin() + 1 + h);
        after.insert(after.end(), o.begin() + h, o.begin() + h + used);
        const int kept = h + used;
        tail.clear();
        if (done) {
            if (reads_last_rows()) {   // the next turn goes on from them
                (void) e_.draft(kept, true, 0, after, p);
                st.draft_ms += e_.last_draft_ms, st.draft_gpu_ms += e_.last_draft_gpu_ms, ++st.draft_calls;
            }
            break;
        }
        // the next window's rows read ahead as its tokens become known (FNX_NGRAM=disk; nothing otherwise): x now, the
        // drafts as the draft layer makes them, so verify waits only for what the last of them still needs
        const bool ahead = e_.ngram_reads_ahead();
        auto prefetch = [&]() {
            if (!ahead) return;
            std::vector<int> w{x};
            w.insert(w.end(), drafts.begin(), drafts.end());
            e_.ngram_prefetch(w);
        };
        drafts.clear();
        if (!hit) prefetch();
#if FNX_DS41
        ds41_drafts();prefetch();continue;
#endif
        // the draft layer reads the kept rows either way (its cells stay current for later turns)
        std::vector<int> pen_seq;   // the penalty window before the next token: the context's last pen_last_n
        if (pen_drafts) pen_seq.assign(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
        Dist q1;
        const int d1 = draft_one(kept, true, 0, after, p, pen_seq, q1);
        chain_src = kept - 1;
        if (hit) {   // the guess is the next window: x and its drafts; a chain goes over them again, from the rows that stand
            launched = true;
            mtp_round = guess_mtp;
            st.lookup_rounds += !guess_mtp && guess.size() > 1;
            depth = rows.size() - (size_t) h;   // the guess came right after the window's drafts
            drafts.assign(guess.begin() + 1, guess.end());
            qs.assign(gqs.begin() + 1, gqs.end());
            agreed = drafts.empty() || samp_drafts || d1 == drafts[0];
            for (int j = 1; mtp_round && agreed && j < (int) drafts.size(); ++j) {
                if (pen_drafts) pen_seq.push_back(drafts[(size_t) j - 1]);
                Dist q;
                const int d = draft_one(1, false, chain_src, {drafts[(size_t) j - 1]}, p + kept - 1 + j, pen_seq, q);
                agreed = samp_drafts || d == drafts[(size_t) j];
                chain_src = 0;
            }
            continue;
        }
        mtp_round = false, agreed = true, depth = 0;
        if (!speculate) {
            drafts.clear(), qs.clear();
            continue;
        }
        drafts = lookup(ctx, d1);
        qs.assign(drafts.size(), Dist{});
        if (!drafts.empty()) {   // the tokens after d1 follow from it and the context: fixed
            ++st.lookup_rounds;
            prefetch();
            qs[0] = std::move(q1);
            continue;
        }
        // the MTP chain: each draft from the draft layer's own row for the one before
        // every 4th chain one draft longer, so the position past the chosen length stays measured (the full K every 4th
        // chain cost prose ~0.9 ms a round)
        const int k = !adapt ? K_ : std::min(K_, chain_len() + (++mtp_chains % 4 ? 0 : 1));   // every 16th: code stuck at ~3
        mtp_round = true;
        drafts = {d1}, qs = {std::move(q1)};
        prefetch();
        for (int j = 1; j < k; ++j) {
            if (pen_drafts) pen_seq.push_back(drafts.back());
            Dist q;
            drafts.push_back(draft_one(1, false, chain_src, {drafts.back()}, p + kept - 1 + j, pen_seq, q));
            chain_src = 0;
            qs.push_back(std::move(q));
            prefetch();   // the last draft's too: they read while verify launches and runs layer 0 (FNX_NGRAM=disk)
        }
    }
    prompt_.clear();
    timing_ = nullptr;
    st.decode_ms = ms_since(t0);
    return fin;
}

}  // namespace fnx
