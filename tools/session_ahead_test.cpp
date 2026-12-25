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
    int chunk = 512, chunks = 1;      // a prompt read's chunks and how many a pass
    // the engine's state
    bool launched = false, finished = false;
    std::vector<int> win, guess;                    // the window launched or finished, the one behind it
    std::vector<std::vector<float>> head;           // the finished window's logits a row
    std::vector<std::vector<int>> cells;            // the draft layer's last rows: the tokens up to and with each
    std::vector<bool> read;                         // the engine's cells it has read with the row that stands there
    std::map<std::vector<int>, std::vector<bool>> saved;   // the same of the states saved, by their tokens
    int after = 0;                                  // draft calls since the last commit
    size_t room = 0, held = 0;                      // the positions there are pages for (0: enough), and those taken ahead of a load
    bool no_memory = false;                         // for the copy of a whole state
    std::map<int, std::vector<bool>> reads;         // `read` of the lanes that are not the current one
    // The last of two processes: how many commands it has had, and has done. Of each lane: the last command that read in it there, and the request (`request`: who asks just now) that it was for
    bool pair = false;
    uint64_t told = 0, done = 0;
    std::map<int, uint64_t> owed;
    std::map<int, int> whose;
    int request = 0;
    long touched = 0, waited = 0;                   // lanes that changed hands, and those that had to be waited for
    std::vector<std::string> broken;                // ... and what was done to one that the last stage was still reading in
    void reads_there(int lane) { owed[lane] = ++told, whose[lane] = request; }
    void touch(int lane, const char* what) {
        if (!pair) return;
        ++touched;
        if (done < owed[lane]) broken.push_back(what);
    }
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
void Engine::use_lane(int i) {
    check(i >= 0 && i < (int) lanes_.size(), "no such lane");
    if (i == cur_) return;
    check(!toy.launched && !toy.finished, "another lane with a window on its way");
    lanes_[(size_t) cur_].history = std::move(history_), lanes_[(size_t) cur_].pos = pos_, toy.reads[cur_] = std::move(toy.read);
    cur_ = i;
    history_ = std::move(lanes_[(size_t) i].history), pos_ = lanes_[(size_t) i].pos, toy.read = std::move(toy.reads[i]);
}
void Engine::take_lane(int i) {
    toy.waited += toy.done < toy.owed[i];
    toy.done = std::max(toy.done, toy.owed[i]);
    use_lane(i);
}
void Engine::set_images(const std::vector<Image>& images) { check(images.empty(), "no images"); }
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv, bool later) {
    check(!toy.launched && !toy.finished, "a state saved with a window on its way");
    if (kv && toy.whose[cur_] != toy.request) toy.touch(cur_, "taken out whole");
    toy.reads_there(cur_);
    if (!later) toy.done = toy.told;   // (its answer is waited for)
    if (kv && toy.no_memory) throw std::bad_alloc();
    auto s = std::make_shared<SeqState>();
    s->tokens = history_, s->kv = kv, s->bytes = {1};
    toy.saved[history_] = toy.read;
    return s;
}
void Engine::ensure_pages(int n_pos) {
    if ((size_t) n_pos <= toy.held) return;
    if (on_pool_short) on_pool_short(0, 1);   // (there are none left)
    if (toy.room && (size_t) n_pos > toy.room) throw Refused("no pages for " + std::to_string(n_pos));
    toy.held = (size_t) n_pos;
}
void Engine::trim_pages() { toy.held = 0; }
void Engine::load_state(const SeqState& s) {
    toy.touch(cur_, "given another state");
    check(s.kv || (s.tokens.size() <= history_.size() && std::equal(s.tokens.begin(), s.tokens.end(), history_.begin())), "a checkpoint of another sequence");
    if (s.kv) ensure_pages((int) s.tokens.size());
    toy.held = 0;
    history_ = s.tokens, pos_ = (int) history_.size();
    toy.read = toy.saved.at(history_);
}
bool Engine::ngram_reads_ahead() const { return false; }
void Engine::ngram_prefetch(const std::vector<int>&) const {}
bool Engine::can_ahead() const { return toy.two; }
void Engine::reset() {
    check(!toy.launched && !toy.finished, "reset with a window on its way");
    toy.touch(cur_, "emptied");
    pos_ = 0, history_.clear();
}
void Engine::prefill(const std::vector<int>& t, int) {
    check(!toy.launched && !toy.finished, "prefill with a window on its way");
    if (toy.whose[cur_] != toy.request) toy.touch(cur_, "read on for another request");
    const size_t chunk = (size_t) toy.chunk, pass = chunk * (size_t) toy.chunks;
    toy.read.resize(history_.size());
    for (size_t i = 0; i < t.size(); i += pass) {   // a pass's chunks are all in before the first is reported, and whoever hears of one may end the read there
        const size_t end = std::min(t.size(), i + pass);
        if (toy.room && history_.size() + (end - i) > toy.room) throw Refused("no pages for the prompt");
        history_.insert(history_.end(), t.begin() + (long) i, t.begin() + (long) end);
        pos_ = (int) history_.size();
        toy.read.resize(history_.size(), true);
        toy.reads_there(cur_);
        for (size_t c = i; c < end; c += chunk)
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
    toy.done = toy.told;   // (a window goes through both stages, behind all that was sent before)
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
        int over = -1, begins = -1;   // where the read says that its last pass ends (ends_at), and from where it says it goes on
        hints.under_way = [&](int at, int n) { check(at == e.pos() && n == (int) prompt.size(), "what the lane holds before a read's first pass"); begins = at; };
        for (bool read = false; !read;) try {
                over = begins = -1;
                s.read(prompt, st, [&](int done, int) {
                    check(begins >= 0 && done > begins && over < 0, "a pass behind the one that a read said was its last");
                    if (done >= s.ends_at()) over = done;
                    if (r() % 3 == 0) throw Stop{};
                }, hints);
                read = true;
            } catch (const Stop&) {
                ++stops, at_boundary += e.pos() == boundary, at_note += k % 2 && e.pos() == note;
            }
        check(e.pos() == s.ends_at() && (over == e.pos() || (over < 0 && begins == e.pos())), "a read ends where it said, with the pass that brings the lane there");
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

// FNX_READS_IN_ROW: a read may be over here while the last stage is still at it, be it read to its end, stopped on its way or out of pages. Its lane is given to nobody and loses nothing before the last stage is through, in
// whatever order it changes hands: read on or anew for another request, parked, unloaded and brought back, cloned into and out of. Two lanes, a cache, and a last stage that gets on as it likes
void changes_hands() {
    constexpr int TURN = 1;
    for (const bool asks : {true, false}) {
        std::mt19937_64 r(77);
        std::map<std::string, long> broken;
        long touched = 0, waited = 0, stopped = 0, refused = 0, clones = 0, reloads = 0, parks = 0;
        for (int k = 0; k < 1500; ++k) {
            toy = Toy{};
            toy.make(24, r(), 0.3f);
            toy.pair = true, toy.chunk = 64 + (int) (r() % 400), toy.chunks = 1 + (int) (r() % 2);
            Engine e(no_model(), 8192, 2);
            const auto cache = std::make_shared<ConvCache>();
            cache->budget = r() % 4 ? 1 << 20 : 0, cache->runs_ahead = asks;
            Session a(e, 2, 0, {EOS}, TURN, cache, 0), b(e, 2, 0, {EOS}, TURN, cache, 1);
            std::vector<int> text[2];
            for (auto& t : text)
                for (int i = 0; i < 1500; ++i) t.push_back(i % 300 ? 2 + (int) (r() % 20) : TURN);
            for (int step = 0; step < 14; ++step) {
                Session &s = r() % 2 ? a : b, &other = &s == &a ? b : a;
                toy.done = std::min(toy.told, toy.done + r() % 3);
                ++toy.request;
                switch (r() % 8) {
                    case 0: s.park(), ++parks; break;
                    case 1: {
                        const auto held = s.unload();
                        s.reload(*held), ++reloads;
                        break;
                    }
                    case 2:
                        if (other.checkpoint_within(4096)) s.clone_from(other, 4096), ++clones;
                        break;
                    default: {
                        const auto& t = text[r() % 2];
                        std::vector<int> prompt(t.begin(), t.begin() + 1100 + (long) (r() % 400));
                        for (int i = (int) (r() % 40); i > 0; --i) prompt.push_back(2 + (int) (r() % 20));
                        toy.room = r() % 5 ? 0 : 1000 + r() % 300;
                        struct Stop {};
                        const int most = r() % 3 ? 1 << 30 : (int) (r() % 3);
                        int told = 0;
                        GenStats st;
                        try {
                            s.read(prompt, st, [&](int, int) { if (told++ == most) throw Stop{}; });
                            if (r() % 3 == 0) s.generate(1 + (int) (r() % 5), Sampling{}, [](int) {}, nullptr, st);
                        } catch (const Stop&) {
                            ++stopped;
                        } catch (const Refused&) {
                            ++refused;
                        }
                        toy.room = 0;
                    }
                }
            }
            for (const std::string& what : toy.broken) ++broken[what];
            touched += toy.touched, waited += toy.waited;
        }
        std::string all;
        for (const auto& [what, n] : broken) all += (all.empty() ? "" : ", ") + what + " " + std::to_string(n);
        std::printf("lanes that change hands%s: %ld times (%ld reads stopped, %ld refused; %ld parks, %ld reloads, %ld clones), %ld waits for the last stage; while it still read there: %s\n",
                    asks ? "" : ", and nobody asks", touched, stopped, refused, parks, reloads, clones, waited, all.empty() ? "never" : all.c_str());
        check(stopped > 500 && refused > 100 && parks > 500 && reloads > 500 && clones > 200, "every way a read ends and a lane changes hands");
        if (asks) check(broken.empty() && waited > 1000, "a lane changes hands while the last stage still reads in it: " + all);
        else check(!waited && broken.size() == 4 && std::all_of(broken.begin(), broken.end(), [](const auto& b) { return b.second > 50; }), "off, it is as it was, and the test sees all four: " + all);
    }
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

// FNX_PROMPT_CHECKPOINT beside FNX_READ_TAIL: the state that is kept is the one behind all of the prompt, once, and not the one where its tail begins
void kept_at_the_end() {
    constexpr int TURN = 1;
    for (const bool kept : {false, true}) {
        toy = Toy{};
        toy.make(30, 9, 0.3f);
        Engine e(no_model(), 8192);
        const auto cache = std::make_shared<ConvCache>();
        cache->budget = 1 << 20;
        Session s(e, 4, 0, {EOS}, TURN, cache, 0);
        s.prompt_checkpoint = kept;
        std::vector<int> prompt;
        for (int i = 0; i < 1200; ++i) prompt.push_back(2 + i % 20);
        prompt.push_back(TURN);
        for (int i = 0; i < 6; ++i) prompt.push_back(3 + i);   // (the assistant's opening: a tail of six behind the last turn's token)
        const size_t body = prompt.size() - 1;
        for (int again = 0; again < 2; ++again) {
            GenStats st;
            std::vector<int> ends;   // of its passes, and whether each was the last by the read's own word
            s.read(prompt, st, [&](int done, int) { ends.push_back(done), ends.push_back(done >= s.ends_at()); });
            check(s.unread().size() == (kept ? 1 : 1 + 6), "a tail is left to the first window, but not where the end of the prompt is kept");
            check(again || ends.size() >= 2, "a prompt read without a word");
            for (size_t i = 0; i < ends.size(); i += 2) check((ends[i + 1] != 0) == (i + 2 == ends.size()), "a read that says it is over with six tokens still to be read, or goes on");
            const auto& at = cache->live.at(0)->ckpts;
            for (size_t i = 1; i < at.size(); ++i) check(at[i]->tokens.size() > at[i - 1]->tokens.size(), "a state is kept twice");
            check(at.back()->tokens.size() == (kept ? body : 1200), "the last state kept is the prompt's end, or where its last turn begins");
            check(st.reused == (again && kept ? (int) body : again ? 1200 : 0), "the same prompt once more goes on from there");
        }
    }
    std::puts("prompt checkpoints beside a prompt's tail: behind all of it, once each: ok");
}

// The conversation cache behind one system message: parked on its own it is there for every conversation that starts with it, and a parked conversation of
// which another one uses a beginning stays whole. Also which of them goes when the budget (here: so many states) takes one, what becomes of the cache when it
// changes while a conversation is loaded, and what reads that are stopped leave in it.
constexpr int TURN = 1, SYSTEM = 8678, MESSAGE = 1500;   // (how a system message begins: Session::read)
void first_message() {
    using Tokens = std::vector<int>;
    struct Stop {};
    toy = Toy{};
    toy.make(30, 3, 0.3f);
    Engine e(no_model(), 16384);
    const auto cache = std::make_shared<ConvCache>();
    Session s(e, 4, 0, {EOS}, TURN, cache, 0);
    auto& parked = cache->parked;
    const auto text = [](Tokens p, int upto, int who) {
        while ((int) p.size() < upto) p.push_back(3 + (who * 7 + (int) p.size()) % 20);
        return p;
    };
    const auto chat = [&](int who, int own, int message = MESSAGE) {
        Tokens p = text({TURN, SYSTEM}, message, 0);
        p.push_back(TURN);
        return text(p, message + 1 + own, who);
    };
    const auto other = [&](int who) { return text({TURN, 2}, 1600, who); };   // nothing in common with those, and no checkpoint
    const auto read = [&](const Tokens& p, const std::function<void(int, int)>& progress = nullptr) {
        GenStats st;
        s.read(p, st, progress);
        check(e.history() == Tokens(p.begin(), p.end() - 1), "the engine holds the prompt");
        return st.reused;
    };
    const auto find = [&](const Tokens& p) {
        return std::find_if(parked.begin(), parked.end(), [&](const CachedConv& c) { return c.kv->tokens == Tokens(p.begin(), p.end() - 1); });
    };
    const auto anew = [&] { s.park(), parked.clear(), cache->budget = 1 << 20; };
    // a state too many at the end of a read that adds none: `who` goes, and nobody else
    const auto goes = [&](Tokens live, const Tokens& who, const std::string& what) {
        const size_t had = parked.size();
        check(find(who) != parked.end(), "it is parked");
        cache->budget = s.cache_stats().bytes - 1;
        live.push_back(7);
        read(live);
        check(parked.size() == had - 1 && find(who) == parked.end(), what);
    };

    anew();
    check(read(chat(1, 4000)) == 0 && parked.size() == 1 && parked[0].first, "the first conversation leaves the system message in the cache");
    const std::weak_ptr<Engine::SeqState> message = parked[0].kv;
    for (int who = 2; who < 5; ++who) {
        s.park();
        parked.erase(parked.begin() + 1, parked.end());   // (nothing else to start from)
        check(read(chat(who, 100)) == MESSAGE && !message.expired(), "conversation " + std::to_string(who) + " starts behind the system message");
        check(s.cache_stats().checkpoints == 0, "and does not keep the state it began from a second time");
    }
    s.park();
    check(read(chat(5, 100, MESSAGE + 200)) == MESSAGE, "so does one whose system message only begins like it");
    // every use of it counts: what was read before the last one goes first
    anew();
    read(chat(4, 100)), read(other(6));
    parked.erase(find(chat(4, 100)));
    check(read(chat(5, 100)) == MESSAGE && parked.size() == 2, "the system message and another conversation");
    goes(chat(5, 100), other(6), "the conversation has to go, not the system message that was used after it");
    // the conversation that read it has a checkpoint at its end, which is as good: the message is taken, and that conversation keeps its place
    anew();
    read(other(6)), read(chat(4, 100)), s.park();
    std::swap(parked[1], parked[2]);
    check(find(chat(4, 100)) == parked.begin() + 1 && parked[2].first && read(chat(5, 100)) == MESSAGE && parked.size() == 3, "behind the system message");
    goes(chat(5, 100), other(6), "the older conversation has to go, not the one that had read the system message");
    // without the message that checkpoint serves. The conversation stays, though next to nothing is left of it, and is the first to go
    anew();
    read(other(6)), read(chat(4, 100)), s.park();
    parked.erase(parked.begin() + 1);
    check(read(chat(5, 100)) == MESSAGE && parked.size() == 2, "a beginning shared with a parked conversation, which stays");
    goes(chat(5, 100), chat(4, 100), "the one that only lent its beginning has to go, not the older one");
    // There is no room for one that is loaded: another lane's is parked for it, and the oldest goes. What was to become of the one loaded becomes of that one,
    // wherever it is by then: 0 it goes on and leaves the cache, 1 the system message, 2 only a checkpoint of it is used, 3 it was the oldest. It is known
    // here by weak references alone: whoever loads it has to hold it, all of it, for it may be the one that goes
    for (const int kind : {0, 1, 2, 3}) {
        anew();
        read(other(6)), read(other(7)), read(chat(4, 100)), s.park();
        const CachedConv old = parked[0], another = parked[1];
        parked = {old, parked[kind == 1 ? 2 : 3]};
        std::vector<std::weak_ptr<Engine::SeqState>> mine{parked[1].kv};
        mine.insert(mine.end(), parked[1].ckpts.begin(), parked[1].ckpts.end());
        if (kind == 3) std::swap(parked[0], parked[1]);
        e.on_pool_short = [&](int, int) {
            parked.push_back(another), parked.erase(parked.begin());
            for (const auto& state : mine) check(!state.expired(), "nobody holds what is being loaded, kind " + std::to_string(kind));
        };
        const bool whole = kind == 0 || kind == 3;
        check(read(whole ? chat(4, 200) : chat(5, 100)) == (whole ? MESSAGE + 100 : MESSAGE), "it is loaded, kind " + std::to_string(kind));
        e.on_pool_short = nullptr;
        check(parked.size() == (kind ? 2 : 1) && parked.back().kv == another.kv && parked.back().used == another.used,
              "the other lane's stays as it is, kind " + std::to_string(kind));
        if (kind == 1) check(parked[0].kv == mine[0].lock() && parked[0].used > another.used, "the system message was the last one used");
        if (kind == 2) check(parked[0].kv == mine[0].lock() && !parked[0].used, "it is the first to go");
        if (kind == 3) check(parked[0].kv == old.kv && parked[0].used == old.used, "it is gone already, and nothing for it");
    }
    // reads that are stopped, one after another: each parks what the one before it left
    anew();
    cache->budget = 2;
    for (int who = 6; who < 12; ++who) {
        GenStats st;
        try {
            s.read(other(who), st, [](int done, int) {
                if (done >= 1024) throw Stop{};
            });
            check(false, "nobody stopped it");
        } catch (const Stop&) {
        }
        check(e.pos() == 1024 && s.cache_stats().bytes == (size_t) std::min(who - 6, 2), "the cache is not within its budget after a read that was stopped");
    }
    // One that is stopped inside the system message or right at its end, and goes on on its lane or parked meanwhile: the message is in the cache all the
    // same, once, with what is inside it. A later one that only begins like it is still not
    for (const int stop : {512, 1024, 4096, 4608, 5000})
        for (const bool away : {false, true}) {
            anew();
            const auto who = "stopped at " + std::to_string(stop) + (away ? " and parked" : "");
            GenStats st;
            try {
                s.read(chat(1, 400, 5000), st, [&](int done, int) {
                    if (done == stop) throw Stop{};
                });
                check(false, "nobody stopped it");
            } catch (const Stop&) {
            }
            check(e.pos() == stop && std::none_of(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; }), who);
            if (away) read(other(6));
            const int from = read(chat(1, 400, 5000));
            check(from == (away && stop < 1024 ? 0 : stop), "it goes on from " + std::to_string(from) + ", " + who);
            const auto kept = std::find_if(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; });
            check(kept != parked.end() && kept->len == 5000 && kept->ckpts.size() == 1 && kept->ckpts[0]->tokens.size() == 4096, "the system message is kept, " + who);
            check(std::count_if(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; }) == 1, "once, " + who);
            check(read(chat(2, 100, 5100)) == 5000 && std::count_if(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; }) == 1,
                  "one that begins like it goes on from there, " + who);
        }
    // A parked conversation comes back whole, be it for a checkpoint near its beginning. With no pages for all of it a prompt that fits is read all the
    // same, from the next best start: another parked one, what the lane holds, or none. The one passed over keeps its place
    const auto second = [&](int who, int upto) {   // the message, 1,500 tokens of one conversation, a turn, then who's
        Tokens p = text(chat(4, 0), 2 * MESSAGE, 4);
        p.push_back(TURN);
        return text(p, upto, who);
    };
    for (const int start : {0, 1, 2}) {   // 0 none, 1 parked, 2 on the lane
        anew();
        read(second(4, 5500));
        if (start) read(chat(6, 400));
        if (start != 2) s.park();
        parked.erase(std::find_if(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; }));
        const auto big = find(second(4, 5500));
        check(big != parked.end() && parked.size() == (start == 1 ? 2 : 1), "a long conversation is parked, start " + std::to_string(start));
        big->used = 7;
        const std::weak_ptr<Engine::SeqState> passed = big->kv;
        toy.room = 3500;
        bool asked = false;
        const int from = read(second(5, 3200), [&](int, int) {   // the cache lets it go while the prompt is read
            if (asked) return;
            asked = true;
            const auto still = find(second(4, 5500));
            check(still != parked.end() && still->used == 7, "the one that could not come back stays as it was, start " + std::to_string(start));
            parked.erase(still);
            check(passed.expired(), "the read holds on to one that it did not start from, start " + std::to_string(start));
        });
        check(asked && from == (start ? MESSAGE : 0), "a prompt that fits is read from the next best start, start " + std::to_string(start));
        toy.room = 1000;
        s.park();
        try {
            read(other(9));
            check(false, "a prompt that does not fit is read");
        } catch (const Refused&) {
        }
        toy.room = 0;
    }
    // the lane's own is not copied for one that finds no room: the budget takes the checkpoint this read adds, and nothing more
    anew();
    read(second(4, 5500)), read(chat(6, 400));
    parked.erase(std::find_if(parked.begin(), parked.end(), [](const CachedConv& c) { return c.first; }));
    find(second(4, 5500))->used = 7;
    cache->budget = s.cache_stats().bytes + 1;
    toy.room = 3500;
    check(read(second(5, 3200)) == MESSAGE && find(second(4, 5500)) != parked.end(), "the one that found no room was put out by a copy made for nothing");
    toy.room = 0;
    // nor can it be copied: the pages taken for the other one go back, the lane is as it was, and the next try brings the other one
    anew();
    read(chat(4, 3000)), s.park(), read(other(6));
    toy.no_memory = true;
    bool failed = false;
    try {
        read(chat(4, 3100));
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    toy.no_memory = false;
    check(failed && toy.held == 0 && e.history().size() == other(6).size() - 1, "a copy that failed kept the pages of the one that was to come");
    check(read(chat(4, 3100)) == MESSAGE + 3000, "and that one comes now");
    // a long system message has checkpoints inside it, which are the first conversation's too: three states are held then, not four
    anew();
    check(read(chat(1, 3, 5000)) == 0 && parked.size() == 1 && parked[0].ckpts.size() == 1, "a long system message with a checkpoint inside");
    check(s.cache_stats().bytes == 3, "a state that two conversations share is held once, not " + std::to_string(s.cache_stats().bytes) + " in all");
    std::puts("first message: conversations behind one, which goes first, a load that needs room or finds none, reads that are stopped, states held once: ok");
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
        kept_at_the_end();
        changes_hands();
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
