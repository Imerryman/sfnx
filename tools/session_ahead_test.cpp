// Session::generate with windows ahead (FNX_AHEAD, Engine::ahead) on the CPU: the real session over an engine made here of
// two small tables, a model whose next token hangs on the last two and a draft layer that is often wrong about it. The
// engine holds the session to its rules: a guess only behind a window on its way, kept only when that one's rows all
// stand, never a window left over, the draft layer's calls at the cells and after the tokens they go on from.
// Greedy, the tokens must be the model's own. Sampled, every sequence of a few tokens must come as often as the model
// has it: chi-square against the exact distribution (all of them enumerated), with penalties and without. And when a reply
// ends, the draft layer has read every row the engine holds, those of its last window and of a prompt's tail read with the
// first one (FNX_READ_TAIL) too: the next turn goes on from them, also when the conversation was parked in between. That is
// with FNX_READ_TAIL or two processes; one process without it makes no draft call after a reply's last window, as ever.
// And a prompt read that is stopped on its way and taken up again: the checkpoints of one in one go.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "../src/engine.hpp"
#include "../src/session.hpp"

using namespace fnx;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
constexpr int EOS = 0;

struct Toy {
    int vocab = 0;
    std::vector<float> main, draft;   // [a][b][next]: the logits after ... a b
    bool two = false;                 // can_ahead
    int refuse = 0;                   // ahead: every refuse-th finds no room (0: none)
    int chunk = 0, chunks = 1;        // a prompt read's chunks and how many a pass (0: it reports none)
    // the engine's state
    bool launched = false, finished = false;
    std::vector<int> win, guess;                    // the window launched or finished, the one behind it
    std::vector<std::vector<float>> head;           // the finished window's logits a row
    std::vector<std::vector<int>> cells;            // the draft layer's last rows: the tokens up to and with each
    std::vector<bool> read;                         // the engine's cells it has read with the row that stands there
    std::map<std::vector<int>, std::vector<bool>> saved;   // the same of the states saved, by their tokens
    int after = 0;                                  // draft calls since the last commit
    long aheads = 0, kept = 0, dropped = 0, asked = 0;

    void make(int v, uint64_t seed, float noise) {
        vocab = v;
        std::mt19937_64 r(seed);
        std::normal_distribution<float> n(0.f, 1.f);
        main.resize((size_t) v * v * v), draft.resize(main.size());
        for (size_t i = 0; i < main.size(); ++i) main[i] = 1.5f * n(r), draft[i] = main[i] + noise * n(r);
        for (size_t i = 0; i < main.size(); i += (size_t) v) main[i + EOS] -= 1.5f, draft[i + EOS] -= 1.5f;   // replies of some length
    }
    std::vector<float> row(const std::vector<float>& t, const std::vector<int>& ctx) const {
        const size_t n = ctx.size(), a = (size_t) ctx[n - 2], b = (size_t) ctx[n - 1], v = (size_t) vocab;
        return std::vector<float>(t.begin() + (long) ((a * v + b) * v), t.begin() + (long) ((a * v + b + 1) * v));
    }
};
Toy toy;

int best(const std::vector<float>& l) { return (int) (std::max_element(l.begin(), l.end()) - l.begin()); }

void penalize(std::vector<float>& l, const Engine::Penalties::Row& p) {
    for (const auto& c : p.counts) {
        float& x = l[(size_t) c.first];
        x = x > 0.f ? x / p.repeat : x * p.repeat;
        x -= p.freq * (float) c.second + p.present;
    }
}
std::vector<std::pair<float, int>> ranked(const std::vector<float>& l) {
    std::vector<std::pair<float, int>> c;
    for (size_t i = 0; i < l.size(); ++i) c.emplace_back(l[i], (int) i);
    std::sort(c.begin(), c.end(), [](const auto& x, const auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    return c;
}
std::vector<int> joined(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
Model& no_model() {   // the engine here never reads its model
    alignas(Model) static char raw[sizeof(Model)];
    return *reinterpret_cast<Model*>(raw);
}
}  // namespace

// ---- the engine's calls the session makes
namespace fnx {
struct CardBuf {};
struct CardPool {};
Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) { lanes_.resize((size_t) lanes); }
Engine::~Engine() = default;
void Engine::use_lane(int i) { check(i == 0, "one lane"); }
void Engine::set_images(const std::vector<Image>& images) { check(images.empty(), "no images"); }
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv) {
    check(!toy.launched && !toy.finished, "a state saved with a window on its way");
    auto s = std::make_shared<SeqState>();
    s->tokens = history_, s->kv = kv, s->bytes = {1};
    toy.saved[history_] = toy.read;
    return s;
}
void Engine::load_state(const SeqState& s) {
    check(s.kv || (s.tokens.size() <= history_.size() && std::equal(s.tokens.begin(), s.tokens.end(), history_.begin())), "a checkpoint of another sequence");
    history_ = s.tokens, pos_ = (int) history_.size();
    toy.read = toy.saved.at(history_);
}
bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const {}
bool Engine::can_ahead() const { return toy.two; }
void Engine::reset() {
    check(!toy.launched && !toy.finished, "reset with a window on its way");
    pos_ = 0, history_.clear();
}
void Engine::prefill(const std::vector<int>& t, int) {
    check(!toy.launched && !toy.finished, "prefill with a window on its way");
    const size_t chunk = toy.chunk ? (size_t) toy.chunk : t.size(), pass = chunk * (size_t) toy.chunks;
    toy.read.resize(history_.size());
    for (size_t i = 0; i < t.size(); i += pass) {   // a pass's chunks are all in before the first is reported
        const size_t end = std::min(t.size(), i + pass);
        history_.insert(history_.end(), t.begin() + (long) i, t.begin() + (long) end);
        pos_ = (int) history_.size();
        toy.read.resize(history_.size(), true);
        for (size_t c = i; toy.chunk && c < end; c += chunk)
            if (on_prefill_chunk) on_prefill_chunk((int) std::min(end, c + chunk));
    }
}
void Engine::verify_launch(const std::vector<int>& t) {
    check(!toy.launched && !toy.finished, "a window launched before the last was committed");
    check(!t.empty() && (int) t.size() <= MAXT && pos_ + (int) t.size() <= max_ctx_, "a window's rows");
    toy.win = t, toy.launched = true;
}
bool Engine::ahead_fits(int T) const {
    return toy.two && toy.launched && toy.guess.empty() && T >= 1 && T <= MAXT && pos_ + (int) toy.win.size() + T <= max_ctx_;
}
bool Engine::ahead(const std::vector<int>& t) {
    if (!ahead_fits((int) t.size()) || (toy.refuse && ++toy.asked % toy.refuse == 0)) return false;
    toy.guess = t;
    ++toy.aheads;
    return true;
}
std::vector<int> Engine::verify_finish() {
    check(toy.launched, "finish without a window");
    toy.launched = false, toy.finished = true;
    toy.head.clear();
    std::vector<int> ctx = history_, out;
    for (int t : toy.win) {
        ctx.push_back(t);
        toy.head.push_back(toy.row(toy.main, ctx));
        out.push_back(best(toy.head.back()));
    }
    return out;
}
std::vector<int> Engine::verify(const std::vector<int>& t) {
    verify_launch(t);
    return verify_finish();
}
void Engine::commit(int n) { commit(n, false); }
void Engine::commit(int n, bool keep) {
    check(toy.finished && n >= 1 && n <= (int) toy.win.size(), "a commit's rows");
    check(!keep || (!toy.guess.empty() && n == (int) toy.win.size()), "a guess kept behind a window cut back");
    history_.insert(history_.end(), toy.win.begin(), toy.win.begin() + n);
    pos_ += n;
    toy.after = 0;
    toy.read.resize((size_t) (pos_ - n));
    toy.read.resize((size_t) pos_, false);
    if (!toy.guess.empty()) ++(keep ? toy.kept : toy.dropped);
    toy.finished = false, toy.launched = keep;
    toy.win = keep ? toy.guess : std::vector<int>{};
    toy.guess.clear();
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int T, const Penalties& pen) {
    check(toy.finished && T == (int) toy.win.size(), "top_tokens of a window finished");
    std::vector<std::vector<std::pair<float, int>>> out;
    for (int r = 0; r < T; ++r) {
        std::vector<float> l = toy.head[(size_t) r];
        if (r < (int) pen.rows.size()) penalize(l, pen.rows[(size_t) r]);
        out.push_back(ranked(l));
    }
    return out;
}
int Engine::draft(int T, bool from_main, int src, const std::vector<int>& t, int pos0, const Penalties::Row* pen, bool cands) {
    ++toy.after;
    std::vector<std::vector<int>> now;
    if (from_main) {   // the rows just committed, each with the token after it
        check(!toy.finished && src == 0 && T == (int) t.size() && pos0 + T == pos_, "the draft layer's rows are the window's kept ones");
        for (int i = 0; i < T; ++i) {
            check(i + 1 == T || t[(size_t) i] == history_[(size_t) (pos0 + i + 1)], "the token after a kept row");
            now.push_back(joined(std::vector<int>(history_.begin(), history_.begin() + pos0 + i + 1), {t[(size_t) i]}));
            toy.read[(size_t) (pos0 + i)] = true;
        }
    } else {
        check(T == 1 && src >= 0 && src < (int) toy.cells.size(), "a chain goes on from a row of the call before");
        now.push_back(joined(toy.cells[(size_t) src], t));
        check(pos0 == (int) now[0].size() - 2, "a chain's cell");
        check(!toy.launched || now[0].size() <= history_.size() + toy.win.size() || std::equal(toy.win.begin(), toy.win.end(), now[0].begin() + pos_),
              "a chain past a window that is not that window's");
    }
    toy.cells = now;
    std::vector<float> l = toy.row(toy.draft, now.back());
    if (pen) penalize(l, *pen);
    if (cands) last_draft_cands = ranked(l);
    return best(l);
}
}  // namespace fnx

namespace {
std::vector<int> plain(const std::vector<int>& prompt, int n) {
    std::vector<int> ctx(prompt), out;
    while ((int) out.size() < n) {
        out.push_back(best(toy.row(toy.main, ctx)));
        ctx.push_back(out.back());
        if (out.back() == EOS) break;
    }
    return out;
}

std::vector<int> run(Engine& e, Session& s, const std::vector<int>& prompt, int n, const Sampling& smp, GenStats& st, int stop_at = 0) {
    std::vector<int> out;
    std::atomic<bool> stop{false};
    s.read(prompt, st);
    const Finish f = s.generate(n, smp, [&](int t) {
        out.push_back(t);
        if ((int) out.size() == stop_at) stop = true;
    }, &stop, st);
    check(!toy.launched && !toy.finished && toy.guess.empty(), "a window left over after a reply");
    check(e.history() == joined(prompt, std::vector<int>(out.begin(), out.end() - 1)), "the engine holds the prompt and the reply but its last token");
    check(f != Finish::cancel || (stop_at && (int) out.size() >= stop_at), "a reply cancelled by nobody");
    // over with its last window; else stopped, or at the context's end, with the drafts for another window made
    const bool over = (int) out.size() == n || out.back() == EOS;
    if (over) check(toy.after == (reads_last_rows() ? 1 : 0), "draft calls after a reply's last window: " + std::to_string(toy.after));
    if (!over || reads_last_rows())
        check(toy.read.size() == e.history().size() && std::all_of(toy.read.begin(), toy.read.end(), [](bool b) { return b; }),
              "a row the draft layer never read, after a reply of " + std::to_string(out.size()));
    return out;
}

void greedy() {
    std::mt19937_64 r(5);
    long tokens = 0, kept = 0, dropped = 0, lookups = 0, ends = 0;
    for (int k = 0; k < 3000; ++k) {
        toy = Toy{};
        toy.make(6 + (int) (r() % 40), r(), 0.1f * (float) (r() % 8));
        toy.two = k % 10 != 0;
        toy.refuse = k % 3 ? 0 : 5;
        std::vector<int> prompt;
        for (int i = 0, n = 2 + (int) (r() % 40); i < n; ++i) prompt.push_back((int) (r() % (uint64_t) toy.vocab));
        const int n = 1 + (int) (r() % 90), room = k % 4 ? 4096 : (int) prompt.size() + 1 + (int) (r() % 40);
        Engine e(no_model(), room);
        Session s(e, 1 + (int) (r() % 8), k % 2 ? 15 : 0, {EOS});
        for (int turn = 0; turn < 2; ++turn) {
            GenStats st;
            const int stop_at = r() % 4 ? 0 : 1 + (int) (r() % 20);
            const std::vector<int> want = plain(prompt, n), got = run(e, s, prompt, n, Sampling{}, st, stop_at);
            const size_t most = std::min(want.size(), (size_t) (room - (int) prompt.size() + 1));   // the context's end cuts a reply short
            check(got.size() <= want.size() && std::equal(got.begin(), got.end(), want.begin()), "greedy tokens differ, case " + std::to_string(k));
            check(got.size() == most || (stop_at && (int) got.size() >= stop_at), "a reply too short, case " + std::to_string(k));
            check(st.ahead_kept <= st.ahead && (toy.two || !st.ahead), "the guesses' counts");
            tokens += (long) got.size(), lookups += st.lookup_rounds, ends += got.size() < want.size();
        }
        kept += toy.kept, dropped += toy.dropped;
    }
    check(kept > 5000 && dropped > 5000 && lookups > 1000 && ends > 100, "guesses kept, dropped, lookup rounds and cut replies all covered");
    std::printf("greedy: 6000 replies, %ld tokens the model's own; %ld guesses kept, %ld dropped\n", tokens, kept, dropped);
}

// A read stopped by its progress (a turn given way, a client gone) and taken up again leaves the checkpoints that one in
// one go leaves, at the prompt's last message boundary and at keep=N: the chat's next prompt, the same up to there and
// other text behind (a reply that comes back in other tokens), goes on from there and not from the message before.
void stopped_reads() {
    struct Stop {};
    constexpr int TURN = 1, OTHER = 11;
    std::mt19937_64 r(9);
    long stops = 0, at_boundary = 0, at_note = 0;
    for (int k = 0; k < 4000; ++k) {
        toy = Toy{};
        toy.chunk = 1 + (int) (r() % 24), toy.chunks = 1 + (int) (r() % 2);
        Engine e(no_model(), 4096);
        Session s(e, 1, 0, {EOS}, TURN, 1 << 20);
        std::vector<int> prompt{TURN};
        auto text = [&](int n) { for (; n > 0; --n) prompt.push_back(2 + (int) (r() % 9)); };
        text((int) (r() % 30)), prompt.push_back(TURN), text(20 + (int) (r() % 60));
        const int note = (int) prompt.size();
        text(1 + (int) (r() % 30));
        const int boundary = (int) prompt.size();
        prompt.push_back(TURN), text(1 + (int) (r() % 40));
        ReadHints hints;
        if (k % 2) hints.keep = note;
        GenStats st;
        for (bool read = false; !read;) try {
                s.read(prompt, st, [&](int, int) { if (r() % 3 == 0) throw Stop{}; }, hints);
                read = true;
            } catch (const Stop&) {
                ++stops, at_boundary += e.pos() == boundary, at_note += k % 2 && e.pos() == note;
            }
        check(joined(e.history(), s.unread()) == prompt, "the engine holds the prompt but the first window's rows");
        for (const int from : {boundary, note}) {
            if (from == note && k % 2 == 0) continue;
            const int shared = from + (from == boundary), want = e.pos() <= shared ? e.pos() : from;   // all the engine holds, else the checkpoint
            std::vector<int> next(prompt.begin(), prompt.begin() + shared);
            next.insert(next.end(), 40, OTHER);
            s.read(next, st);
            check(st.reused == want, "the next prompt starts at " + std::to_string(st.reused) + " and not at " + std::to_string(want) + ", case " + std::to_string(k));
        }
    }
    check(at_boundary > 200 && at_note > 100, "reads stopped at the boundary and at the note");
    std::printf("stopped reads: 4000 prompts stopped %ld times, %ld at the last boundary, %ld at keep=N\n", stops, at_boundary, at_note);
}

// a reply of one token to a prompt whose tail its first window read, parked, brought back and gone on with
void parked() {
    std::mt19937_64 r(21);
    constexpr int TURN = 1;
    for (int k = 0; k < 40; ++k) {
        toy = Toy{};
        toy.make(30, r(), 0.3f);
        toy.two = k % 2;
        Engine e(no_model(), 8192);
        Session s(e, 4, k % 4 < 2 ? 15 : 0, {EOS}, TURN, 1 << 20);
        std::vector<int> prompt;
        auto text = [&](int n) { for (; n > 0; --n) prompt.push_back(2 + (int) (r() % (uint64_t) (toy.vocab - 2))); };
        text(1100 + (int) (r() % 200)), prompt.push_back(TURN), text(1 + (int) (r() % 12));
        GenStats st;
        const std::vector<int> one = run(e, s, prompt, 1, Sampling{}, st);
        check(one.size() == 1, "a reply of one token");
        s.park();
        check(e.history().empty() && s.cache_stats().parked == 1, "a conversation parked");
        const size_t held = prompt.size();
        prompt.push_back(one[0]), prompt.push_back(TURN), text(1 + (int) (r() % 30));
        const std::vector<int> want = plain(prompt, 50), got = run(e, s, prompt, 50, Sampling{}, st);
        check(got == want && st.reused == (int) held, "the turn after it, from what was parked");
    }
    std::puts("parked: 40 one-token replies parked and gone on with, every row read by the draft layer: ok");
}

// A system prompt parked on its own is there for every conversation that starts with it, not for the first alone, and a parked conversation is not cut
// down to the beginning that another one shares with it. The budget still takes either.
void first_message() {
    static constexpr int TURN = 1;
    toy = Toy{};
    toy.make(30, 3, 0.3f);
    Engine e(no_model(), 16384);
    const auto cache = std::make_shared<ConvCache>();
    cache->budget = 1 << 20;
    Session s(e, 4, 0, {EOS}, TURN, cache, 0);
    const auto prompt = [](int who, int own) {
        std::vector<int> p{TURN, 8678};   // (how a system message begins: Session::read)
        while (p.size() < 1500) p.push_back(2 + (int) (p.size() % 20));
        p.push_back(TURN);
        for (int i = 0; i < own; ++i) p.push_back(3 + (who * 7 + i) % 20);
        return p;
    };
    const auto read = [&](const std::vector<int>& p) {
        GenStats st;
        s.read(p, st);
        check(e.history() == std::vector<int>(p.begin(), p.end() - 1), "the engine holds the prompt");
        return st.reused;
    };
    check(read(prompt(1, 4000)) == 0 && cache->parked.size() == 1, "the first conversation leaves the system message in the cache");
    const std::weak_ptr<Engine::SeqState> message = cache->parked[0].kv;
    for (int who = 2; who < 5; ++who) {
        s.park();
        cache->parked.erase(cache->parked.begin() + 1, cache->parked.end());   // (nothing else to start from)
        check(read(prompt(who, 100)) == 1500 && !message.expired(), "conversation " + std::to_string(who) + " starts behind the system message");
    }
    // another conversation parked before it, with a checkpoint at its end: the message is taken, and that one stays whole
    s.park();
    std::swap(cache->parked[0], cache->parked[1]);
    check(read(prompt(5, 100)) == 1500 && cache->parked.size() == 2, "a conversation cut down for what the system message had");
    // without it, a checkpoint at its end in another conversation does as well; that one goes on where it was
    s.park();
    cache->parked.clear();
    check(read(prompt(1, 4000)) == 0, "read anew");
    s.park();
    cache->parked.erase(cache->parked.begin());
    check(cache->parked.size() == 1 && read(prompt(5, 100)) == 1500 && cache->parked.size() == 1, "a beginning shared with a parked conversation");
    s.park();
    check(read(prompt(1, 4100)) == 5500, "which is all there");
    cache->budget = 1;
    read(prompt(1, 4200));
    check(cache->parked.empty() && s.cache_stats().bytes <= 1, "the budget takes what is parked");
    // a long one has checkpoints inside it, which are the first conversation's too: three states are held then, not four
    s.park();
    cache->parked.clear(), cache->budget = 1 << 20;
    std::vector<int> p{TURN, 8678};
    while (p.size() < 5000) p.push_back(2 + (int) (p.size() % 20));
    p.insert(p.end(), {TURN, 3, 4, 5});
    check(read(p) == 0 && cache->parked.size() == 1 && cache->parked[0].ckpts.size() == 1, "a long system message with a checkpoint inside");
    check(s.cache_stats().bytes == 3, "a state that two conversations share is held once, not " + std::to_string(s.cache_stats().bytes) + " in all");
    std::puts("first message: four conversations behind one system prompt, one begun from another's checkpoint, shared states held once: ok");
}

// how often each sequence of n tokens (or up to the end) should come, exactly
void spread(const std::vector<int>& prompt, std::vector<int>& out, int n, const Sampling& s, double p, std::map<std::vector<int>, double>& all) {
    if ((int) out.size() == n || (!out.empty() && out.back() == EOS)) {
        all[out] += p;
        return;
    }
    const std::vector<int> ctx = joined(prompt, out);
    std::vector<float> l = toy.row(toy.main, ctx);
    if (penalizes(s)) penalize(l, penalty_row(ctx, s));
    const Dist d = make_dist(ranked(l), s);
    for (size_t i = 0; i < d.ids.size(); ++i) {
        out.push_back(d.ids[i]);
        spread(prompt, out, n, s, p * d.p[i], all);
        out.pop_back();
    }
}

void sampled(uint64_t seed, float noise, const Sampling& base, int lookup, int runs) {
    toy = Toy{};
    toy.make(5, seed, noise);
    toy.two = true;
    const std::vector<int> prompt{1, 2, 3, 1, 2, 4, 1, 2};
    constexpr int LEN = 7;
    std::map<std::vector<int>, double> want;
    std::vector<int> at;
    spread(prompt, at, LEN, base, 1.0, want);
    Engine e(no_model(), 4096);
    Session s(e, 4, lookup, {EOS});
    std::map<std::vector<int>, long> got;
    for (int i = 0; i < runs; ++i) {
        Sampling smp = base;
        smp.seed = 1000003ull * (uint64_t) (i + 1) + seed;
        GenStats st;
        ++got[run(e, s, prompt, LEN, smp, st)];
    }
    double chi = 0, rest_want = 0;
    long rest_got = runs;
    int cells = 0;
    for (const auto& w : want) {
        const double x = w.second * runs;
        if (x < 8) continue;
        const long g = got.count(w.first) ? got[w.first] : 0;
        chi += (g - x) * (g - x) / x, ++cells, rest_want += x, rest_got -= g;
    }
    rest_want = runs - rest_want;
    if (rest_want >= 8) chi += (rest_got - rest_want) * (rest_got - rest_want) / rest_want, ++cells;
    for (const auto& g : got) check(want.count(g.first), "a sequence the model cannot give");
    const double df = cells - 1, z = (std::cbrt(chi / df) - (1 - 2 / (9 * df))) / std::sqrt(2 / (9 * df));   // Wilson-Hilferty
    std::printf("sampled (t %.1f, presence %.1f, repeat %.1f, lookup %d): %d replies over %d cells, chi-square %.0f, z %.2f; %ld guesses kept, %ld dropped\n",
                base.temperature, base.pen_present, base.pen_repeat, lookup, runs, cells, chi, z, toy.kept, toy.dropped);
    check(toy.kept > runs / 20 && toy.dropped > runs / 20, "guesses kept and dropped");
    check(z < 4.5, "sampled tokens are not the model's distribution");
}
}  // namespace

// f in a process of its own, with the settings it is given (read once a process)
void with(const std::vector<std::pair<const char*, const char*>>& env, bool last_rows, const std::function<void()>& f) {
    std::fflush(stdout);
    const pid_t kid = fork();
    if (kid == 0) {
        for (const auto& v : env) setenv(v.first, v.second, 1);
        try {
            check(reads_last_rows() == last_rows, "which settings have the draft layer read a reply's last rows");
            f();
            std::fflush(stdout);
            _exit(0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "session_ahead_test: %s\n", e.what());
            _exit(1);
        }
    }
    int st = 0;
    check(kid > 0 && waitpid(kid, &st, 0) == kid && WIFEXITED(st) && WEXITSTATUS(st) == 0, "with other settings");
}

int main() {
    try {
        setenv("FNX_AHEAD_MIN", "0", 1);   // a guess behind every window: more of them than the session would run
        with({}, false, greedy);
        with({}, false, first_message);
        if (PROCS_IMPLEMENTED) with({{"FNX_LAYERS", "0,36"}, {"FNX_PIPE_SHM", "/dev/shm/session_ahead_test"}}, true, greedy);
        else std::puts("two processes: SKIPPED, this model's stages run in one and it refuses these settings (src/pipe.hpp, PROCS_IMPLEMENTED)");
        setenv("FNX_READ_TAIL", "15", 1);
        check(reads_last_rows(), "FNX_READ_TAIL has the draft layer read a reply's last rows");
        greedy();
        stopped_reads();
        parked();
        Sampling s;
        s.temperature = 1.f;
        sampled(11, 0.8f, s, 0, 200000);
        sampled(12, 0.8f, s, 15, 200000);
        s.temperature = 0.7f, s.top_p = 0.95f, s.pen_present = 0.6f, s.pen_repeat = 1.2f, s.pen_last_n = 5;
        sampled(13, 0.8f, s, 0, 200000);
        sampled(14, 0.4f, s, 15, 200000);
        std::puts("session_ahead_test: ok");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "session_ahead_test: %s\n", e.what());
        return 1;
    }
}
