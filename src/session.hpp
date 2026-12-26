// sFNX session: one conversation on the engine, a prompt read reusing what the engine already holds, then generation
// with the draft layer's chain and n-gram lookup drafts, verified a window at a time.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "engine.hpp"

namespace fnx {

struct Sampling {
    float temperature = 0.f;   // 0: greedy
    float top_p = 1.f, min_p = 0.f;
    int top_k = 0;             // 0: no cut
    float pen_repeat = 1.f, pen_freq = 0.f, pen_present = 0.f;
    int pen_last_n = 64;
    std::optional<uint64_t> seed;   // unset: std::random_device (0 is a seed like any other)
};

enum class Finish { stop, length, cancel };
const char* finish_name(Finish f);

// the sampler outside a Session (batched rows): the penalty row for a pick that follows seq (its last pen_last_n
// tokens), whether s penalizes at all, and a token drawn from a row's candidates (Engine::top_tokens) as Strata's sampler
// draws it (top_k, top_p, min_p, temperature)
Engine::Penalties::Row penalty_row(const std::vector<int>& seq, const Sampling& s);
bool penalizes(const Sampling& s);
// throws std::runtime_error naming the first value out of range (the ranges Strata's sampler takes; a greedy request's
// values other than the temperature are not used and not checked)
void check_sampling(const Sampling& s);
int sample_token(const std::vector<std::pair<float, int>>& cand, const Sampling& s, std::mt19937_64& rng);
// a row's distribution from its candidates (logit descending, token ascending on ties), as Strata's sampler makes it:
// top_k, then top_p over the untempered softmax of those (in double), then min_p as a logit threshold, then the
// temperature's softmax over the survivors; draw(d, u) the token at u in [0, 1)
struct Dist {
    std::vector<int> ids;
    std::vector<double> p;
    double prob(int id) const;
};
Dist make_dist(const std::vector<std::pair<float, int>>& cand, const Sampling& s);
int draw(const Dist& d, double u);
// n-gram lookup drafts: the tokens after the latest earlier place of ctx's last 3 tokens, if the first of them is d1
// (d1 < 0: whatever it is), as many as the match is long (the 3 tokens and how far before them the two places still
// agree), 3 to lk; none when lk is 0. Never an image cell
std::vector<int> lookup_drafts(const std::vector<int>& ctx, int lk, int d1, size_t first = 0);

struct GenStats {
    int prompt_tokens = 0, reused = 0, generated = 0;
    double prompt_ms = 0, decode_ms = 0;
    long drafts_accepted = 0, drafts_offered = 0;
    int rounds = 0, lookup_rounds = 0;
    // where decode's time goes: the verify windows' wall and GPU time (the slowest card) and their launches; the draft
    // layer's calls, wall and GPU; commits. The rest of decode_ms is the session's own host work
    double verify_ms = 0, verify_gpu_ms = 0, launch_ms = 0, draft_ms = 0, draft_gpu_ms = 0, commit_ms = 0;
    int draft_calls = 0;
    int ahead = 0, ahead_kept = 0;   // windows started behind another on a guess (Engine::ahead), and those that stood
    // the conversation cache's part in a read: tokens of the prompt that some conversation held (more than reused: the rest had to be read
    // again), and the checkpoints made
    int matched = 0, saved = 0;
    double save_ms = 0, restore_ms = 0;
};

// a prompt's cache hints (Strata's GEN keys)
struct ReadHints {
    int keep = -1;       // keep=N: a checkpoint where the trailing late notes start
    bool cache = true;   // ckpt=0: a one-off request (no checkpoints, nothing parked for it)
    std::vector<Engine::Image> images;   // the prompt's images (Engine::set_images), their rows alive through the read
    // read's progress, tokens of all: only to be told. Where it begins, then between a bulk read's chunks, where the lane is not there yet; null: nobody asks
    std::function<void(int, int)> under_way;
#if FNX_DS41
    bool pair_prompt = false;  // idle text server only, permit 64 rows between progress callbacks
    std::function<bool()> go_on;   // whether a read of many rows should start another chunk (Engine::bulk_go_on); null: yes
    std::function<bool()> beside;   // what else the cards may do between a bulk read's layers (Engine::bulk_beside); null: nothing
    int beside_from = 0;           // only beside a read with so many tokens to go: a shorter one has the cards to itself
    std::function<int()> chunk_rows;   // how many rows its next chunks may have (Engine::bulk_most); null: 0, as configured
    // called once before the copies of conversations that this read makes, the lane's own to the cache and another one out of it (0.14 and 0.10 s with 180,000 tokens). Other lanes'
    // windows may run in it, and conversations be parked, this lane's as well: nothing is decided by then. Null: nobody has to wait for that
    std::function<void()> before_copy;
    // line_begin()'s last step: calls what it is given, which puts the prompt in line, or returns false without that, as nobody wants it any more. Null: it is put in line
    std::function<bool(const std::function<void()>&)> unless_stopped;
    // and behind that: nobody wants it any more. Asked by the stage that is about to begin it, on its own thread, and it may wait for nothing. It does not begin then, line_look() says so, and line_drop() is next
    std::function<bool()> unwanted;
#endif
};

// whether the draft layer reads the rows no draft is wanted after: a reply's last window, and an admission's one row. With two
// processes, and with FNX_READ_TAIL, which leaves a prompt's last tokens to such a window; else, one process as it always
// was, those cells of the draft layer stay unread
bool reads_last_rows();
int read_tail();   // FNX_READ_TAIL: so many of a prompt's last tokens may be left to its first window

struct CacheStats {   // of the whole cache, whichever of its sessions is asked: what they have on their lanes and what is parked, a state shared by several once
    int checkpoints = 0, parked = 0;
    size_t bytes = 0;
    long evictions = 0;
};

// a conversation's cached states: kv (its whole state; null while it is live on a lane) and its checkpoints (ascending
// by length)
struct CachedConv {
    std::shared_ptr<Engine::SeqState> kv;
    std::vector<std::shared_ptr<Engine::SeqState>> ckpts;
    size_t len = 0;   // its tokens
    long used = 0;    // last use, for eviction
    bool first = false;   // a first message (system prompt, tools) on its own: it stays parked when a conversation starts from it
    bool opening = false;   // a read that began at its beginning has not come to its first message's end yet: whoever goes on with it parks that message
};
// the parked conversations of one engine, shared by its sessions: a conversation parked from one lane can come back on
// another. All of them, and the sessions, belong to the thread that calls the engine: nothing here is locked, and a session makes room in another's checkpoints
struct ConvCache {
    std::vector<CachedConv> parked;
    std::vector<CachedConv*> live;   // what its sessions have on their lanes: those checkpoints take of the budget as well
    long clock = 0, evictions = 0;
    size_t budget = 0;   // bytes of host memory for parked conversations and checkpoints
    // FNX_READS_IN_ROW, with two processes: the first stage goes on while the last one is still at a read. Nobody waits for its half of a checkpoint, which is saved in its turn (Engine::save_state), and a lane
    // changes hands when it is through with it (Engine::take_lane)
    bool runs_ahead = false;
};

class Session {
public:
    // with a cache shared with other sessions (the constructor below makes one of its own)
    Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn, std::shared_ptr<ConvCache> cache, int lane);
    // K: the draft layer's chain length; lookup_k: n-gram lookup drafts (0: off); eos: tokens that end a reply;
    // turn: the token that opens a message (checkpoints at message boundaries); cache_bytes: the host memory budget of
    // checkpoints and parked conversations
    Session(Engine& e, int K, int lookup_k, std::vector<int> eos, int turn = 248045, size_t cache_bytes = 0, int lane = 0);
    ~Session();
    Session(const Session&) = delete;   // (the cache knows where live_ is)
    Session& operator=(const Session&) = delete;
    int lane() const { return lane_; }
    // the prompt (at least one token): every token but the last is read, starting from the longest usable cached state
    // (the live sequence when the prompt extends it, else a checkpoint at a message boundary, of the live sequence or
    // of a parked one); the last goes through generate()'s first window, and before it up to FNX_READ_TAIL tokens that
    // would be a prompt pass of their own (unread()). progress(done, total) after each read chunk.
    // Refused (no pool pages or context for it): the engine holds the rows read so far, as after a progress that throws
    void read(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress = {},
              const ReadHints& hints = {});
#if FNX_DS41
    // FNX_DS41_READ_LINE: read() in two halves, for a prompt of text whose rest is one piece of up to `most` tokens and has no stop on its way. line_begin puts it in
    // line behind the others on their way through the stages (Engine::line_post) and returns its number there. IN_WINDOWS: it is too short for that, and read() is to
    // read it, in windows that may go between the others' layers. ALONE: read() is to, with nobody on the way. The lane has what it is to begin from by then, and read()
    // of the same prompt goes on from there: at once, for what was found out holds for this lane as it is now, and is forgotten when anything becomes of it. STOPPED:
    // nobody wants it any more, and it is not in line. Refused, as from read(). When the piece is through line_end() books it, and the session is where read() leaves
    // it. line_drop(): it had not begun, and is out of the line
    static constexpr long ALONE = 0, IN_WINDOWS = -1, STOPPED = -2;
    long line_begin(const std::vector<int>& prompt, GenStats& st, const ReadHints& hints, int most);
    void line_end(GenStats& st);
    bool line_drop();
#endif
    // the prompt's tokens the engine does not hold after a read(), its last always among them: the first window's rows,
    // for a caller that runs that window itself in place of generate()
    std::vector<int> unread() const { return std::vector<int>(prompt_.begin() + (long) e_.lane_pos(lane_), prompt_.end()); }
    // of the read under way, known before its first pass: how many of the prompt's tokens the lane holds behind its last one. Another pass comes behind every progress(done, ...) with fewer
    int ends_at() const { return (int) ends_at_; }
    CacheStats cache_stats() const;
    // the conversation to host memory (when the cache has room and it is long enough) and the lane emptied: its K/V
    // pages go back to the pool
    void park();
    // the live conversation's whole state out of the engine, held by the caller and not by the cache (outside its
    // budget, never evicted, whatever its length), and the lane emptied; reload() makes such a state the live
    // conversation again, exactly as it was
    std::shared_ptr<Engine::SeqState> unload();
    void reload(const Engine::SeqState& s);
    // another live lane's sequence into this one through a transient host copy. The target's previous conversation
    // goes to host memory first when the cache has room and the conversation is at least PARK_MIN tokens long (its
    // pages are freed either way); the donor stays live and untouched, and both share its read-only checkpoints.
    // The copy is left at the donor's last checkpoint at or inside `upto` (the prompt's reusable part, at most its
    // length - 1 as read() counts it), where read() continues it: a lane left past it would have read() park a second
    // copy of a conversation still live on the donor's lane. No such checkpoint: an error (the clone scan asks first).
    void clone_from(const Session& donor, size_t upto);
    // the length of this conversation's last checkpoint at or inside `tokens` (0: none), where a clone of it lands
    // and read() continues. A donor without one would be copied and then thrown away: read() finds nothing to
    // continue from and re-reads the whole prompt, so the clone scan asks first.
    size_t checkpoint_within(size_t tokens) const {
        size_t best = 0;
        for (const State& s : live_.ckpts)
            if (s->tokens.size() <= tokens) best = std::max(best, s->tokens.size());
        return best;
    }
    // of a prompt that goes along with this lane for `shared` tokens, how many need not be read again: all of them, or, if a read of the lane has failed
    // (Engine::LANE_LOST), up to its last checkpoint within the prompt's body, the tokens before its last
    size_t reusable(size_t shared, size_t body) const { return e_.lane_lost(lane_) ? checkpoint_within(std::min(shared, body)) : shared; }
    // FNX_PROMPT_CHECKPOINT=1: read() keeps the state at the end of every prompt, so that a turn whose reply comes back otherwise than it was
    // written (cut short, rendered anew) reads what is new and not the whole last message again
    bool prompt_checkpoint = false;
    bool shared_checkpoint = false;   // FNX_SHARED_CHECKPOINT=1: and one where a prompt parts from a conversation the cache holds (session_stops.hpp)
    bool speculate = true;   // false: one row a window, no drafts (the reference the speculative sampler must match)
    bool ahead = true;       // false: no windows ahead (FNX_AHEAD), whatever the engine can (the reference for those)
    // up to max_new tokens after the prompt; emit(token) for each, in order (the stopping token included); stop: checked
    // between windows. The engine keeps every emitted token but the last
    Finish generate(int max_new, const Sampling& s, const std::function<void(int)>& emit, const std::atomic<bool>* stop,
                    GenStats& st);

private:
    Engine& e_;
    int K_, LK_;
    std::vector<int> eos_;
    int turn_;
    int lane_;   // the engine lane this conversation runs on (made current at each call)
    std::shared_ptr<ConvCache> cache_;   // parked conversations (shared by an engine's sessions) and the budget
    using State = std::shared_ptr<Engine::SeqState>;
    using Conv = CachedConv;
    Conv live_;
    // A lane for somebody else than whoever had it last, or without what it holds. Every way in which one changes hands begins here: a read for a request, park, unload, reload, a clone into it and one out of it
    void take_(int lane) const { cache_->runs_ahead ? e_.take_lane(lane) : e_.use_lane(lane); }
    struct Begun;   // a read whose lane holds what it begins from
    void read_prompt_(const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints);
    void begin_(Begun& b, const std::vector<int>& prompt, GenStats& st, const ReadHints& hints);
    void pieces_(const Begun& b, const std::vector<int>& prompt, GenStats& st, const std::function<void(int, int)>& progress, const ReadHints& hints);
    void end_(const Begun& b, const std::vector<int>& prompt, GenStats& st);
    std::unique_ptr<Begun> line_;    // the one in line
    std::unique_ptr<Begun> begun_;   // one that line_begin() has left to read()
    size_t held_(size_t& bytes) const;
    size_t bytes_held() const;
    void evict(size_t need);
    void park_live_();
    void checkpoint(Conv& c, GenStats& st);
    std::vector<int> prompt_;   // the prompt being answered (its last token not yet in the engine)
    size_t ends_at_ = 0;        // ends_at()
    GenStats* timing_ = nullptr;   // generate()'s stats while it runs
    bool is_eos(int t) const;
    std::vector<int> lookup(const std::vector<int>& ctx, int d1) const;
};

}  // namespace fnx
