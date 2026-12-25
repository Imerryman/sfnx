// A batched window's lanes drafting together (FNX_DRAFT_LANES, BatchDecoder::draft_together) against one after another, on
// the CPU: the real decoder over an engine made here of two small tables, a model whose next token hangs on the last two
// and a draft layer that is often wrong about it. The engine holds each draft call to its rules: the source rows are the
// lane's own, of the window just committed or of the call before, and the cells follow them. With the drafts a lane fixed,
// both ways must give the same windows: every lane's drafts, the distributions they were drawn from, its tokens and its
// random draws, greedy and sampled, with penalties and without. With the row plan, greedy lanes must reply the model's own
// tokens either way. And both ways the draft layer reads every row a lane keeps, those of the window its reply ends in too,
// with FNX_READ_TAIL or two processes; one process without it makes no call for a reply that is over, as ever.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "../src/batch.hpp"
#include "../src/engine.hpp"

using namespace fnx;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
constexpr int EOS = 0;
using Rows = std::vector<std::vector<int>>;   // each row: its lane's tokens up to and with it

struct Toy {
    int vocab = 0;
    std::vector<float> main, draft;   // [a][b][next]: the logits after ... a b
    bool together = false;
    Rows hist;                        // a lane's tokens in the engine
    std::vector<std::vector<bool>> read;   // and which of its cells the draft layer has read with the row that stands there
    std::vector<int> lanes, counts;   // the window to be committed
    Rows win, cells;                  // its rows; the draft layer's last ones
    std::vector<std::vector<float>> head;
    long apart_calls = 0, together_calls = 0, shared = 0;   // shared: calls for more than one lane
    int after = 0, ended = 0;         // draft calls since the last window; the replies that one ended
    std::function<std::vector<BlockDraft>(const std::vector<int>&, const std::vector<int>&)> blocks;   // a block source's words (tools/lookup_choice_test.cpp)
    struct Fly {
        Engine::Ticket t = 0;
        std::vector<int> lanes, counts, said;
        Rows win;
        std::vector<std::vector<float>> head;
    };
    bool flights = false;             // tools/arms_run_test.cpp: windows launched and settled apart, reads, states kept and put back
    std::vector<Fly> fly;
    Engine::Ticket ticket = 0;
    long read_tokens = 0;
    int pages = 0;                    // that a lane holds; 0: as many as the context needs

    void make(int v, uint64_t seed, float noise) {
        vocab = v;
        std::mt19937_64 r(seed);
        std::normal_distribution<float> n(0.f, 1.f);
        main.resize((size_t) v * v * v), draft.resize(main.size());
        for (size_t i = 0; i < main.size(); ++i) main[i] = 1.5f * n(r), draft[i] = main[i] + noise * n(r);
        for (size_t i = 0; i < main.size(); i += (size_t) v) main[i + EOS] -= 2.f, draft[i + EOS] -= 2.f;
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
// one lane's rows in a draft call, and its draft
Engine::Drafted ask(int lane, int src, const std::vector<int>& t, int pos0, bool from_main, const Engine::Penalties::Row* pen, bool cands, Rows& now) {
    const Rows& from = from_main ? toy.win : toy.cells;
    check(!t.empty() && src >= 0 && src + (int) t.size() <= (int) from.size(), "source rows there are");
    const std::vector<int>& h = toy.hist[(size_t) lane];
    for (size_t i = 0; i < t.size(); ++i) {
        std::vector<int> r = from[(size_t) src + i];
        check((int) r.size() == pos0 + (int) i + 1, "a row at its cell");
        check(std::equal(r.begin(), r.begin() + (long) std::min(r.size(), h.size()), h.begin()), "another lane's row");
        check(from_main || r.size() > h.size(), "a chain goes on past the lane's kept rows");
        std::vector<bool>& cells = toy.read[(size_t) lane];
        cells.resize(std::max(cells.size(), r.size()));
        cells[r.size() - 1] = from_main && r.size() <= h.size();
        r.push_back(t[i]);
        now.push_back(std::move(r));
    }
    std::vector<float> l = toy.row(toy.draft, now.back());
    if (pen) penalize(l, *pen);
    Engine::Drafted d;
    d.tok = best(l);
    if (cands) d.cands = ranked(l);
    return d;
}
Model& no_model() {   // the engine here never reads its model
    alignas(Model) static char raw[sizeof(Model)];
    return *reinterpret_cast<Model*>(raw);
}
[[noreturn]] void unused() { throw std::logic_error("a call the batch decoder does not make"); }
}  // namespace

// ---- the engine's calls the decoder makes
namespace fnx {
struct CardBuf {};
struct CardPool {};
Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(max_ctx) {
    lanes_.resize((size_t) lanes);
    for (LaneHost& L : lanes_) L.pages.resize((size_t) (toy.pages ? toy.pages : max_ctx / KVP_POS + 1));
}
Engine::~Engine() = default;
void Engine::use_lane(int i) {
    lanes_[(size_t) cur_].pos = pos_;
    cur_ = i, pos_ = lanes_[(size_t) i].pos;
}
bool Engine::drafts_lanes() { return toy.together; }
void Engine::start_next() {}
std::vector<std::vector<int>> Engine::held_layouts(const std::vector<int>&) const { return {}; }
std::vector<int> Engine::verify_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens) {
    toy.lanes = lanes, toy.counts = counts, toy.win.clear(), toy.head.clear();
    toy.after = 0;
    std::vector<int> out;
    size_t r = 0;
    for (size_t i = 0; i < lanes.size(); ++i) {
        std::vector<int> ctx = toy.hist[(size_t) lanes[i]];
        for (int k = 0; k < counts[i]; ++k) {
            ctx.push_back(tokens[r++]);
            toy.win.push_back(ctx);
            toy.head.push_back(toy.row(toy.main, ctx));
            out.push_back(best(toy.head.back()));
        }
    }
    check(r == tokens.size() && r <= (size_t) MAXT, "a window's rows");
    return out;
}
void Engine::commit_rows(const std::vector<int>& keep) {
    size_t r = 0;
    for (size_t i = 0; i < toy.lanes.size(); ++i) {
        check(keep[i] >= 1 && keep[i] <= toy.counts[i], "a commit's rows");
        const int l = toy.lanes[i];
        toy.hist[(size_t) l] = toy.win[r + (size_t) keep[i] - 1];
        (l == cur_ ? pos_ : lanes_[(size_t) l].pos) = (int) toy.hist[(size_t) l].size();
        r += (size_t) toy.counts[i];
    }
}
std::vector<std::vector<std::pair<float, int>>> Engine::top_tokens(int T, const Penalties& pen) {
    std::vector<std::vector<std::pair<float, int>>> out;
    for (int r = 0; r < T; ++r) {
        std::vector<float> l = toy.head[(size_t) r];
        if (r < (int) pen.rows.size()) penalize(l, pen.rows[(size_t) r]);
        out.push_back(ranked(l));
    }
    return out;
}
int Engine::draft(int T, bool from_main, int src, const std::vector<int>& t, int pos0, const Penalties::Row* pen, bool cands) {
    check(T == (int) t.size(), "a draft call's rows");   // together too, with one lane left in a window
    Rows now;
    const Drafted d = ask(cur_, src, t, pos0, from_main, pen, cands, now);
    toy.cells = std::move(now);
    ++(toy.together ? toy.together_calls : toy.apart_calls);
    ++toy.after;
    last_draft_cands = d.cands;
    return d.tok;
}
std::vector<Engine::Drafted> Engine::draft_lanes(const std::vector<DraftAsk>& asks, bool from_main, bool cands) {
    check(toy.together && !asks.empty(), "the lanes' call where they draft apart");
    toy.shared += asks.size() > 1;
    Rows now;
    std::vector<Drafted> out;
    for (const DraftAsk& a : asks) out.push_back(ask(a.lane, a.src, a.tokens, a.pos0, from_main, a.pen ? &a.row : nullptr, cands, now));
    check(now.size() <= (size_t) MAXT, "a draft call's rows");
    toy.cells = std::move(now);
    ++toy.together_calls;
    return out;
}
// what the session calls, linked with it, and nothing here does
// (two groups' windows in flight, for tools/arms_run_test.cpp: each is worked out when it is launched and settled in that order)
Engine::Ticket Engine::launch_rows(const std::vector<int>& lanes, const std::vector<int>& counts, const std::vector<int>& tokens) {
    if (!toy.flights) unused();
    check(toy.fly.size() < 2, "two windows in flight at most");
    for (const auto& f : toy.fly)
        for (int l : lanes) check(std::find(f.lanes.begin(), f.lanes.end(), l) == f.lanes.end(), "a lane in one window at a time");
    Toy::Fly f;
    f.said = verify_rows(lanes, counts, tokens);
    f.t = ++toy.ticket, f.lanes = toy.lanes, f.counts = toy.counts, f.win = toy.win, f.head = toy.head;
    toy.fly.push_back(std::move(f));
    return toy.ticket;
}
std::vector<int> Engine::finish(Ticket t) {
    if (!toy.flights) unused();
    check(!toy.fly.empty() && toy.fly.front().t == t, "the oldest window first");
    const Toy::Fly& f = toy.fly.front();
    toy.lanes = f.lanes, toy.counts = f.counts, toy.win = f.win, toy.head = f.head;
    return f.said;
}
void Engine::commit_rows(Ticket t, const std::vector<int>& keep) {
    if (!toy.flights) unused();
    check(!toy.fly.empty() && toy.fly.front().t == t, "the window that was finished");
    toy.fly.erase(toy.fly.begin());
    commit_rows(keep);
}
void Engine::set_images(const std::vector<Image>&) { unused(); }
std::shared_ptr<Engine::SeqState> Engine::save_state(bool kv) {
    if (!toy.flights) unused();
    check(toy.fly.empty(), "a state with no window in flight");
    auto s = std::make_shared<SeqState>();
    s->tokens = toy.hist[(size_t) cur_], s->kv = kv;
    return s;
}
void Engine::load_state(const SeqState& s) {
    if (!toy.flights) unused();
    std::vector<int>& h = toy.hist[(size_t) cur_];
    check(toy.fly.empty() && (s.kv || (h.size() >= s.tokens.size() && std::equal(s.tokens.begin(), s.tokens.end(), h.begin()))), "a checkpoint of the text that the lane holds");
    h = s.tokens, pos_ = (int) h.size();
}
int Engine::add_lane() { unused(); }
void Engine::ensure_pages(int) { unused(); }
void Engine::trim_pages() { unused(); }
bool Engine::ngram_reads_ahead() const { unused(); }
void Engine::ngram_prefetch(const std::vector<int>&) const { unused(); }
bool Engine::can_ahead() const { unused(); }
void Engine::reset() {
    if (!toy.flights) unused();
    toy.hist[(size_t) cur_].clear(), pos_ = 0;
}
void Engine::prefill(const std::vector<int>& t, int after) {
    if (!toy.flights) unused();
    check(!t.empty() && after >= 0 && toy.fly.empty(), "a read of something, and the token behind it");
    auto& h = toy.hist[(size_t) cur_];
    h.insert(h.end(), t.begin(), t.end()), pos_ = (int) h.size(), toy.read_tokens += (long) t.size();
}
void Engine::verify_launch(const std::vector<int>&) { unused(); }
bool Engine::ahead_fits(int) const { unused(); }
bool Engine::ahead(const std::vector<int>&) { unused(); }
std::vector<int> Engine::verify_finish() { unused(); }
std::vector<int> Engine::verify(const std::vector<int>&) { unused(); }
void Engine::commit(int) { unused(); }
void Engine::commit(int, bool) { unused(); }
std::vector<BlockDraft> Engine::draft_block(const std::vector<int>& lanes, const std::vector<int>& anchors) {
    if (!toy.blocks) unused();
    return toy.blocks(lanes, anchors);
}
}  // namespace fnx

namespace {
struct Case {
    std::vector<std::vector<int>> prompts;   // a lane's: all but the last in the engine
    std::vector<Sampling> s;
    std::vector<int> limit;
    int K = 0, lookup = 0, room = 0;
};
struct Played {
    std::vector<std::vector<int>> said;
    std::vector<uint64_t> next;   // each lane's next random number: the draws it took
    std::string log;              // every window's drafts and their distributions
    long offered = 0, accepted = 0;
};
Played play(const Case& c, bool together) {
    const int n = (int) c.prompts.size();
    toy.together = together;
    toy.hist.assign((size_t) n, {});
    toy.read.assign((size_t) n, {});
    Engine e(no_model(), c.room, n);
    BatchDecoder dec(e, c.K, c.lookup, {EOS}, BatchDrafts::mtp);
    std::vector<BatchLane> lanes((size_t) n);
    Played p;
    p.said.resize((size_t) n);
    std::vector<int> left = c.limit, going;
    for (int i = 0; i < n; ++i) {
        const std::vector<int>& q = c.prompts[(size_t) i];
        toy.hist[(size_t) i].assign(q.begin(), q.end() - 1);
        toy.read[(size_t) i].assign(q.size() - 1, true);   // by the prompt's read
        toy.lanes = {i}, toy.counts = {1}, toy.win = {toy.hist[(size_t) i]};
        e.commit_rows({1});   // the lane at its prompt's end
        lanes[(size_t) i].start(i, c.s[(size_t) i], std::mt19937_64(100 + (uint64_t) i), q);
        going.push_back(i);
    }
    while (!going.empty()) {
        std::vector<BatchLane*> on;
        std::vector<int> room;
        for (int i : going) on.push_back(&lanes[(size_t) i]), room.push_back(left[(size_t) i]);
        BatchDecoder::fit(on);
        for (const BatchLane* L : on) {
            p.log += std::to_string(L->lane) + (L->chain ? "c" : "l");
            for (size_t j = 0; j < L->drafts.size(); ++j) {
                p.log += " " + std::to_string(L->drafts[j]);
                for (size_t k = 0; k < L->qs[j].ids.size(); ++k) p.log += ":" + std::to_string(L->qs[j].ids[k]) + "=" + std::to_string(L->qs[j].p[k]);
            }
            p.log += "\n";
        }
        const auto got = dec.window(on, room, [&](int i, int t) { p.said[(size_t) on[(size_t) i]->lane].push_back(t); });
        std::vector<int> still;
        for (size_t k = 0; k < going.size(); ++k) {
            left[(size_t) going[k]] -= got[k].n;
            if (!got[k].eos && left[(size_t) going[k]] > 0) still.push_back(going[k]);
        }
        toy.ended = (int) (going.size() - still.size());   // the last time round: all there were
        going = still;
    }
    check(toy.after == (reads_last_rows() ? toy.ended : 0), "a draft call for each reply over, where there are to be any");
    for (int i = 0; reads_last_rows() && i < n; ++i) {
        const std::vector<bool>& cells = toy.read[(size_t) i];
        const size_t held = toy.hist[(size_t) i].size();
        check(cells.size() >= held && std::all_of(cells.begin(), cells.begin() + (long) held, [](bool b) { return b; }),
              "a row of lane " + std::to_string(i) + " the draft layer never read");
    }
    for (BatchLane& L : lanes) p.next.push_back(L.rng()), p.offered += L.offered, p.accepted += L.accepted;
    return p;
}

void run() {
    std::mt19937_64 r(11);
    long tokens = 0, windows = 0, accepted = 0, calls[2] = {}, shared = 0, sampled = 0;
    for (int k = 0; k < 1500; ++k) {
        toy = Toy{};
        toy.make(8 + (int) (r() % 40), r(), 0.1f * (float) (r() % 8));
        Case c;
        const int n = 2 + (int) (r() % 5);
        for (int i = 0; i < n; ++i) {
            std::vector<int> q;
            for (int j = 0, m = 3 + (int) (r() % 40); j < m; ++j) q.push_back(1 + (int) (r() % (uint64_t) (toy.vocab - 1)));
            c.prompts.push_back(q);
            Sampling s;
            if (r() % 2) {
                s.temperature = 0.7f, s.top_p = 0.95f, ++sampled;
                if (r() % 2) s.pen_present = 0.8f, s.pen_last_n = 24;
            }
            c.s.push_back(s);
            c.limit.push_back(1 + (int) (r() % 60));
        }
        c.K = 1 + (int) (r() % 6), c.lookup = k % 3 ? 15 : 0, c.room = k % 4 ? 4096 : 64 + (int) (r() % 40);
        const bool fixed = k % 5 != 0;
        setenv("FNX_BATCH_FIXED", fixed ? std::to_string(r() % 4).c_str() : "-1", 1);
        const Played a = play(c, false), b = play(c, true);
        const std::string at = ", case " + std::to_string(k);
        if (fixed) {
            check(a.log == b.log, "other drafts together than apart" + at);
            check(a.said == b.said, "other tokens together than apart" + at);
            check(a.next == b.next && a.offered == b.offered && a.accepted == b.accepted, "other draws together than apart" + at);
        }
        for (const Played* p : {&a, &b})
            for (int i = 0; i < n; ++i) {
                if (c.s[(size_t) i].temperature > 0.f) continue;
                std::vector<int> ctx = c.prompts[(size_t) i];
                for (int t : p->said[(size_t) i]) {
                    check(t == best(toy.row(toy.main, ctx)), "a greedy token that is not the model's" + at);
                    ctx.push_back(t);
                }
            }
        for (const auto& s : b.said) tokens += (long) s.size();
        windows += std::count(b.log.begin(), b.log.end(), '\n'), accepted += b.accepted;
        calls[0] += toy.apart_calls, calls[1] += toy.together_calls, shared += toy.shared;
    }
    check(accepted > 5000 && sampled > 1000 && shared > 5000 && calls[1] * 4 < calls[0] * 3, "drafts accepted, sampled lanes and fewer calls all covered");
    std::printf("batch_together_test: %ld tokens in %ld lane windows, %ld drafts accepted: the same together as apart; %ld draft calls for %ld\n", tokens, windows, accepted,
                calls[1], calls[0]);
}
}  // namespace

int main() {
    try {
        std::fflush(stdout);
        if (const pid_t kid = fork(); kid == 0) {   // the setting is read once a process: without it here
            try {
                run();
                std::fflush(stdout);
                _exit(reads_last_rows());
            } catch (const std::exception& x) {
                std::fprintf(stderr, "batch_together_test: one process: %s\n", x.what());
                _exit(1);
            }
        } else {
            int st = 0;
            check(kid > 0 && waitpid(kid, &st, 0) == kid && WIFEXITED(st) && WEXITSTATUS(st) == 0, "one process without the settings");
        }
        setenv("FNX_READ_TAIL", "15", 1);
        check(reads_last_rows(), "FNX_READ_TAIL has the draft layer read a reply's last rows");
        run();
    } catch (const std::exception& x) {
        std::printf("batch_together_test: FAILED: %s\n", x.what());
        return 1;
    }
    return 0;
}
