#include "serve_sched.hpp"
// The pipeline stages' scheduling (src/pipe_sched.hpp) and stage table (src/pipe.hpp), on the CPU alone (ds41 WP5):
//   1. FNX_STAGES's text: the tables a build takes (4+2 on six cards, 1+1 on two, 2+2 on four, one stage) and every
//      way of getting it wrong, each refused with its own message;
//   2. the ticket rules: ids, lane groups (a lane in one window in flight at a time), slot reuse (the lowest free slot,
//      at most FNX_STAGE_SLOTS windows), the order of a ticket's due parts, drains, finish and commit preconditions;
//   3. the schedule the engine and the batched decoder run (Engine::launch_rows / finish / top_tokens / commit_rows /
//      draft, BatchDecoder's interleaved lane groups), on a model of the stages' cards: each stage one queue run in
//      order, a later stage's window part waiting on the cards for the stage before's hand-off, the queues advancing in
//      random interleavings between and during the host's calls. It holds:
//        - hand-off order: a part reads its window's rows from the stage before, and a slot of the link is written
//          again only after its rows were read;
//        - slot reuse: a commit's copies read its own window's snapshots, the sampler and the draft layer its own
//          window's logits and head read, never a later window's that took the same slot;
//        - commit order: a lane's window runs on each stage after the lane's window before and its commit's copies;
//        - tag order: a ring clear (every 128 tags) only with every queue empty, and no stage sees two tags 256 apart
//          between clears (the 16-bit ring words' wrap).
//      and one lane alone with a guess behind its window (Engine::ahead), kept or dropped at random:
//        - a guess runs on the first stage only until it is kept, in a drain too;
//        - each window starts from the state its lane's window before it left there: what a dropped guess wrote is put
//          back first, from the snapshots sealed before the guess ran;
//        - a slot's host buffers are written again only once the first stage has read them, without a wait for the window
//          right after a dropped guess.
//      Several stage counts, slot counts, lane groups and seeds; a step limit turns a hang into a failure.
// Exit 0 when all pass; each failure printed.
#include <algorithm>
#include <cstdio>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../src/pipe.hpp"
#include "../src/pipe_sched.hpp"

using fnx::PipeSched;

static int fails = 0;
static void fail(const std::string& m) {
    if (fails < 50) std::printf("FAIL: %s\n", m.c_str());
    ++fails;
}

// ---- 1. the stage table's text
static void table_tests() {
    struct Good {
        const char* s;
        int ncard, nl, n;
        std::vector<fnx::Stage> st;
    };
    const std::vector<Good> good = {
        {"0-3:0-27,4-5:27-40", 6, 40, 2, {{0, 4, 0, 27}, {4, 2, 27, 40}}},
        {"0-3:0-30,4-5:30-40", 6, 40, 2, {{0, 4, 0, 30}, {4, 2, 30, 40}}},
        {"0:0-20,1:20-40", 2, 40, 2, {{0, 1, 0, 20}, {1, 1, 20, 40}}},
        {"0-0:0-1,1-1:1-40", 2, 40, 2, {{0, 1, 0, 1}, {1, 1, 1, 40}}},
        {"0-1:0-20,2-3:20-40", 4, 40, 2, {{0, 2, 0, 20}, {2, 2, 20, 40}}},
        {"0-1:0-10,2-3:10-25,4-5:25-40", 6, 40, 3, {{0, 2, 0, 10}, {2, 2, 10, 25}, {4, 2, 25, 40}}},
        {"0-5:0-40", 6, 40, 1, {{0, 6, 0, 40}}},
        {"0-1:0-48", 2, 48, 1, {{0, 2, 0, 48}}},
    };
    for (const Good& g : good) {
        try {
            const fnx::StageTable t = fnx::parse_stages(g.s, g.ncard, g.nl);
            bool ok = t.n == g.n && t.on() == (g.n > 1) && (int) t.of.size() == g.ncard && t.draft == g.n - 1;
            for (int s = 0; s < g.n && ok; ++s)
                ok = t.st[s].c0 == g.st[(size_t) s].c0 && t.st[s].nc == g.st[(size_t) s].nc && t.st[s].lo == g.st[(size_t) s].lo &&
                     t.st[s].hi == g.st[(size_t) s].hi;
            for (int c = 0; c < g.ncard && ok; ++c) {
                const fnx::Stage& s = t.st[t.of[(size_t) c]];
                ok = c >= s.c0 && c < s.c0 + s.nc;
            }
            if (!ok) fail(std::string("table '") + g.s + "': parsed into another table");
        } catch (const std::exception& e) {
            fail(std::string("table '") + g.s + "' refused: " + e.what());
        }
    }
    struct Bad {
        const char* s;
        int ncard;
        const char* want;   // a piece of the message
    };
    const std::vector<Bad> bad = {
        {"", 6, "no first card"},
        {"0-3", 6, "no ':' after its cards"},
        {"0-3:0", 6, "its layers are not lo-hi"},
        {"0-3:0-27,", 6, "stage 1: no first card"},
        {"0-3:0-27;4-5:27-40", 6, "where a ',' or the end belongs"},
        {"1-3:0-27,4-5:27-40", 6, "stage 0 starts at card 1, not 0"},
        {"0-3:0-27,5-5:27-40", 6, "stage 1 starts at card 5, not 4"},
        {"0-3:0-27,4-6:27-40", 6, "card 6 is past the build's 6 cards"},
        {"0-3:0-27,4-4:27-40", 6, "the stages take cards 0-4 of the build's 6"},
        {"0-3:1-27,4-5:27-40", 6, "stage 0 starts at layer 1, not 0"},
        {"0-3:0-27,4-5:28-40", 6, "stage 1 starts at layer 28, not 27"},
        {"0-3:0-27,4-5:27-41", 6, "layer 41 is past the model's 40"},
        {"0-3:0-27,4-5:27-39", 6, "the stages run layers 0-39 of the model's 40"},
        {"0-3:0-0,4-5:0-40", 6, "stage 0: no layers"},
        {"3-0:0-27,4-5:27-40", 6, "stage 0 starts at card 3, not 0"},
        {"0-x:0-27", 6, "no last card after '-'"},
        {"0:0-8,1:8-16,2:16-24,3:24-32,4-5:32-40", 6, "more than 4 stages"},
        {"0-1:0-40,", 2, "stage 1: no first card"},
    };
    for (const Bad& b : bad) {
        try {
            fnx::parse_stages(b.s, b.ncard, 40);
            fail(std::string("table '") + b.s + "' was taken");
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(b.want) == std::string::npos)
                fail(std::string("table '") + b.s + "': refused as '" + e.what() + "', not for '" + b.want + "'");
        }
    }
}

// ---- 2. the ticket rules
template <typename F> static bool throws(F f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void rule_tests() {
    PipeSched p(2, 2);
    const unsigned a = p.launch({0, 1, 2});
    const unsigned b = p.launch({3, 4, 5});
    if (!(a == 1 && b == 2)) fail("rules: tickets are not 1, 2");
    if (p.get(a).slot != 0 || p.get(b).slot != 1) fail("rules: slots are not 0, 1");
    if (!throws([&] { p.launch({6}); })) fail("rules: a third window took a slot of two");
    if (!throws([&] { p.next_slot({2}); })) fail("rules: a lane in flight was taken again");
    if (!throws([&] { p.next_slot({7, 7}); })) fail("rules: a lane twice in one window was taken");
    if (!throws([&] { p.finished(a); })) fail("rules: finished before its later stage was enqueued");
    if (!throws([&] { p.committed(a); })) fail("rules: committed before finished");
    if (!throws([&] { p.get(99); })) fail("rules: an unknown ticket was found");
    // b's results first: a's part of stage 1 goes in before b's
    const std::vector<PipeSched::Part> d = p.due(b);
    if (d != std::vector<PipeSched::Part>{{a, 1}, {b, 1}}) fail("rules: due(b) is not a's stage 1 then b's");
    if (!p.due(a).empty() || !p.next().empty()) fail("rules: due(a) after due(b) enqueued something again");
    p.finished(b);
    if (!throws([&] { p.finished(b); })) fail("rules: finished twice");
    p.committed(b);
    if (p.lane_busy(3) || !p.lane_busy(0)) fail("rules: lanes busy as they should not be");
    const unsigned c = p.launch({3, 4});
    if (p.get(c).slot != 1) fail("rules: the freed slot 1 was not reused");
    p.finished(a);
    p.committed(a);
    const unsigned e = p.launch({0});
    if (p.get(e).slot != 0) fail("rules: the lowest free slot (0) was not taken");
    if (p.next() != std::vector<PipeSched::Part>{{c, 1}}) fail("rules: next() is not the oldest window's stage 1 alone");
    const std::vector<PipeSched::Part> dr = p.drain();
    if (dr != std::vector<PipeSched::Part>{{e, 1}}) fail("rules: the drain is not the rest, e's stage 1");
    PipeSched whole(2, 2);
    const unsigned first = whole.launch({0}), second = whole.launch({1});
    if (whole.drain() != std::vector<PipeSched::Part>{{first, 1}, {second, 1}}) fail("rules: the drain is not each one's stage 1");
    // three stages: stage by stage, each in ticket order
    PipeSched q(3, 3);
    const unsigned x = q.launch({0}), y = q.launch({1});
    const std::vector<PipeSched::Part> dq = q.due(y);
    if (dq != std::vector<PipeSched::Part>{{x, 1}, {y, 1}, {x, 2}, {y, 2}}) fail("rules: three stages' due parts out of order");
    // one stage: nothing is ever due (launch enqueues the only part)
    PipeSched o(1, 1);
    const unsigned z = o.launch({0});
    if (!o.due(z).empty()) fail("rules: one stage had a part due");
    o.finished(z);
    o.committed(z);
    if (throws([&] { PipeSched(2, 4).launch({}); })) fail("rules: a launch with no lanes threw in the rules (the engine checks rows)");
    // a guess behind a window (launch_behind): the lanes', no later stage before keep(), its slot taken last after drop()
    PipeSched g(2, 2);
    const unsigned w = g.launch({5}), h = g.launch_behind(w);
    if (g.get(h).slot != 1 || g.get(h).lanes != std::vector<int>{5} || g.behind(w) != h || g.behind(h)) fail("rules: the guess is not its window's");
    if (!throws([&] { g.launch_behind(w); }) || !throws([&] { g.launch_behind(h); })) fail("rules: a second guess was taken");
    if (g.drain() != std::vector<PipeSched::Part>{{w, 1}} || !g.due(h).empty()) fail("rules: a guess went to a later stage");
    if (!throws([&] { g.finished(h); }) || !throws([&] { g.keep(h); })) fail("rules: a guess finished, or kept, before its window");
    g.finished(w);
    if (!throws([&] { g.committed(w); })) fail("rules: a window committed with its guess undecided");
    if (!throws([&] { g.launch_behind(w); }) || !throws([&] { g.drop(w); })) fail("rules: a guess behind a finished window, or a window dropped");
    g.keep(h);
    g.committed(w);
    if (g.due(h) != std::vector<PipeSched::Part>{{h, 1}}) fail("rules: a kept guess's later stage is not due");
    const unsigned h2 = g.launch_behind(h);
    if (g.get(h2).slot != 0) fail("rules: the guess behind a kept one did not take the free slot");
    g.finished(h);
    g.drop(h2);
    g.committed(h);
    if (g.get(g.launch({5})).slot != 1) fail("rules: the window after a dropped guess took its slot");
    if (g.get(g.launch({6})).slot != 0) fail("rules: a dropped guess's slot was lost");
}

// ---- 3. the schedule on a model of the stages' cards
struct Sim {
    int S, slots, G, lanes_per;
    std::mt19937 rng;
    PipeSched p;
    std::string tag;
    struct Item {
        enum K { PART, COMMIT, TOP, DRAFT, SEAL } k;
        unsigned id;
        int stage, slot;
        unsigned rtag;
        std::vector<int> lanes;
        bool cut;
    };
    std::vector<std::deque<Item>> q;
    std::set<std::pair<unsigned, int>> ran;                 // (ticket, stage) parts run
    std::map<unsigned, int> slot_of;
    std::map<unsigned, std::map<int, unsigned>> pred;       // ticket -> lane -> the lane's window before (0: none)
    std::map<unsigned, bool> cut_of;
    std::set<std::pair<unsigned, int>> committed_on;        // (ticket, stage) commit copies run
    std::vector<std::vector<unsigned>> snap;                // [stage][slot]: the window whose snapshots are there
    std::vector<unsigned> head;                             // [slot]: the window whose logits and head read are there
    struct LinkSlot {
        unsigned id = 0;
        bool read = true;
    };
    std::vector<std::vector<LinkSlot>> link;                // [boundary][slot]
    std::vector<unsigned> last_win;                         // lane -> its last launched window
    std::vector<std::map<int, unsigned>> state;             // [stage]: lane -> the window it stands after there
    std::set<unsigned> sealed, gone;                        // windows whose end state their slot holds; guesses dropped
    std::map<int, unsigned> input;                          // slot -> the window whose rows its host buffers hold
    long guesses = 0, kept = 0, waits = 0;
    std::vector<std::set<unsigned>> seen;                   // [stage]: ring tags since the last clear
    unsigned tag_max = 1;
    long steps = 0, windows = 0, clears = 0, drafts = 0;
    static constexpr long STEP_LIMIT = 2000000;

    Sim(int S_, int slots_, int G_, int L_, unsigned seed)
        : S(S_), slots(slots_), G(G_), lanes_per(L_), rng(seed), p(S_, slots_), q((size_t) S_), snap((size_t) S_, std::vector<unsigned>((size_t) slots_, 0)),
          head((size_t) slots_, 0), link((size_t) std::max(1, S_ - 1), std::vector<LinkSlot>((size_t) slots_)),
          last_win((size_t) (G_ * L_), 0), state((size_t) S_), seen((size_t) S_) {
        tag = std::to_string(S) + " stages, " + std::to_string(slots) + " slots, " + std::to_string(G) + " groups, seed " + std::to_string(seed) + ": ";
    }
    void see_tag(int s, unsigned t) {
        for (unsigned u : seen[(size_t) s])
            if (u != t && (u & 0xffu) == (t & 0xffu)) fail(tag + "stage " + std::to_string(s) + " saw tags " + std::to_string(u) + " and " + std::to_string(t) + " between clears");
        seen[(size_t) s].insert(t);
    }
    bool runnable(int s) const {
        if (q[(size_t) s].empty()) return false;
        const Item& it = q[(size_t) s].front();
        // a later stage's part spins on the cards until the stage before's rows are in
        return !(it.k == Item::PART && s > 0 && !ran.count({it.id, s - 1}));
    }
    void run_one(int s) {
        ++steps;
        Item it = q[(size_t) s].front();
        q[(size_t) s].pop_front();
        const std::string at = tag + "stage " + std::to_string(s) + ", ticket " + std::to_string(it.id) + ": ";
        switch (it.k) {
            case Item::PART: {
                if (s > 0) {
                    LinkSlot& l = link[(size_t) s - 1][(size_t) it.slot];
                    if (l.id != it.id || l.read) fail(at + "its rows are not in its link slot (slot " + std::to_string(it.slot) + " holds " + std::to_string(l.id) + ")");
                    l.read = true;
                }
                for (int lane : it.lanes) {
                    const unsigned w = pred[it.id][lane];
                    // (a dropped guess may only get to run now, before the commit that puts its lane back)
                    if (w && (!ran.count({w, s}) || (cut_of[w] && !committed_on.count({w, s}) && !gone.count(it.id))))
                        fail(at + "lane " + std::to_string(lane) + " runs before its window " + std::to_string(w) + (ran.count({w, s}) ? "'s commit" : "") + " on this stage");
                    if (w && state[(size_t) s][lane] != w)
                        fail(at + "lane " + std::to_string(lane) + " stands after ticket " + std::to_string(state[(size_t) s][lane]) + ", not " + std::to_string(w));
                    state[(size_t) s][lane] = it.id;
                }
                if (s > 0 && gone.count(it.id)) fail(at + "a dropped guess on a later stage");
                see_tag(s, it.rtag);
                snap[(size_t) s][(size_t) it.slot] = it.id;
                if (s == S - 1) head[(size_t) it.slot] = it.id;
                if (s < S - 1) {
                    LinkSlot& l = link[(size_t) s][(size_t) it.slot];
                    if (!l.read && !gone.count(l.id)) fail(at + "writes link slot " + std::to_string(it.slot) + " over ticket " + std::to_string(l.id) + "'s rows, not yet read");
                    l = {it.id, false};
                }
                ran.insert({it.id, s});
                break;
            }
            case Item::COMMIT:
                if (it.cut && snap[(size_t) s][(size_t) it.slot] != it.id)
                    fail(at + "its commit reads slot " + std::to_string(it.slot) + "'s snapshots, ticket " + std::to_string(snap[(size_t) s][(size_t) it.slot]) + "'s");
                for (int lane : it.lanes) {   // a guess ran here since: the lane's end state comes back from the sealed snapshot
                    if (state[(size_t) s][lane] != it.id && !sealed.count(it.id)) fail(at + "its state is put back from a snapshot never sealed");
                    state[(size_t) s][lane] = it.id;
                }
                committed_on.insert({it.id, s});
                break;
            case Item::SEAL:
                for (int lane : it.lanes)
                    if (state[(size_t) s][lane] != it.id) fail(at + "sealed after ticket " + std::to_string(state[(size_t) s][lane]) + " ran");
                sealed.insert(it.id);
                break;
            case Item::TOP:
                if (head[(size_t) it.slot] != it.id) fail(at + "the sampler reads slot " + std::to_string(it.slot) + "'s logits, ticket " + std::to_string(head[(size_t) it.slot]) + "'s");
                break;
            case Item::DRAFT:
                if (head[(size_t) it.slot] != it.id) fail(at + "the draft layer reads slot " + std::to_string(it.slot) + "'s head read, ticket " + std::to_string(head[(size_t) it.slot]) + "'s");
                see_tag(s, it.rtag);
                break;
        }
    }
    // the cards' progress: n steps of random runnable stages (fewer when none can run)
    void advance(int n) {
        for (int k = 0; k < n; ++k) {
            std::vector<int> r;
            for (int s = 0; s < S; ++s)
                if (runnable(s)) r.push_back(s);
            if (r.empty()) return;
            run_one(r[rng() % r.size()]);
        }
    }
    template <typename P> void wait_for(P done, const char* what) {
        while (!done()) {
            if (steps > STEP_LIMIT) throw std::runtime_error(tag + "step limit waiting for " + what);
            std::vector<int> r;
            for (int s = 0; s < S; ++s)
                if (runnable(s)) r.push_back(s);
            if (r.empty()) throw std::runtime_error(tag + "stuck waiting for " + what);
            run_one(r[rng() % r.size()]);
        }
    }
    bool idle() const {
        for (const auto& d : q)
            if (!d.empty()) return false;
        return true;
    }
    void enqueue_part(unsigned id, int s) {
        const PipeSched::Ticket& t = p.get(id);
        q[(size_t) s].push_back({Item::PART, id, s, t.slot, rtag_of[id], t.lanes, false});
    }
    std::map<unsigned, unsigned> rtag_of;
    // Engine::ring_tag: a clear when the tags cross a multiple of 128 drains every window in flight first
    unsigned ring_tag() {
        if ((tag_max + 1u) / 128u != tag_max / 128u) {
            for (const PipeSched::Part& d : p.drain()) enqueue_part(d.first, d.second);
            wait_for([&] { return idle(); }, "a drain");
            if (!idle()) fail(tag + "a ring clear with work queued");
            for (auto& s : seen) s.clear();
            ++clears;
        }
        return ++tag_max;
    }
    // slot's host buffers, about to be written: read by the first stage already, or (a dropped guess's) waited for
    void write_input(int slot) {
        const unsigned was = input[slot];
        if (!was || ran.count({was, 0})) return;
        if (!gone.count(was)) fail(tag + "slot " + std::to_string(slot) + "'s host rows written over ticket " + std::to_string(was) + "'s, not yet read");
        ++waits;
        wait_for([&] { return ran.count({was, 0}) > 0; }, "a dropped guess's rows to be read");
    }
    // Engine::ahead: the state window `on` leaves sealed in its slot, then the guess on the first stage
    unsigned guess(unsigned on) {
        write_input(p.slot_behind(on));
        const unsigned t = ring_tag(), id = p.launch_behind(on);
        rtag_of[id] = t;
        slot_of[id] = p.get(id).slot;
        input[slot_of[id]] = id;
        const std::vector<int> lanes = p.get(id).lanes;
        for (int l : lanes) pred[id][l] = on;
        q[0].push_back({Item::SEAL, on, 0, slot_of[on], 0, lanes, false});
        enqueue_part(id, 0);
        ++windows, ++guesses;
        advance((int) (rng() % 4));
        return id;
    }
    // one lane alone, as Session::generate runs it: a window, most times a guess behind it, its results; the guess kept
    // (the next window, on its way already) or dropped, the lane put back to what the window left or to a row before
    void run_alone(int rounds) {
        unsigned id = launch({0});
        for (int r = 0; r < rounds; ++r) {
            const unsigned g = rng() % 4 ? guess(id) : 0;
            for (int k = (int) (rng() % 3); g && k > 0; --k) advance(1);   // the draft layer's calls take their time
            finish(id);
            if (g && ran.count({g, 1})) fail(tag + "a guess ran on a later stage before it was kept");
            if (g && rng() % 2) {
                p.keep(g);
                last_win[0] = g;
                commit(id, false);
                ++kept;
                id = g;
                continue;
            }
            const bool cut = rng() % 2;
            if (g) gone.insert(g), p.drop(g);
            cut_of[id] = cut || g;
            for (int s = 0; s < S; ++s) {
                if (cut || (g && s == 0)) q[(size_t) s].push_back({Item::COMMIT, id, s, slot_of[id], 0, {0}, true});
                else committed_on.insert({id, s});
            }
            p.committed(id);
            for (int k = (int) (rng() % 4); k > 0; --k) draft(id);
            const long w0 = waits;
            id = launch({0});
            if (waits != w0) fail(tag + "the window after a dropped guess waited for it");
        }
        finish(id);
        p.committed(id);
    }
    unsigned launch(const std::vector<int>& lanes) {
        write_input(p.next_slot(lanes));   // the checks first, as Engine::launch_rows makes them before anything changes
        const unsigned t = ring_tag();
        const unsigned id = p.launch(lanes);
        input[p.get(id).slot] = id;
        rtag_of[id] = t;
        slot_of[id] = p.get(id).slot;
        for (int l : lanes) {
            pred[id][l] = last_win[(size_t) l];
            last_win[(size_t) l] = id;
        }
        enqueue_part(id, 0);
        ++windows;
        advance((int) (rng() % 4));
        return id;
    }
    void finish(unsigned id) {
        for (const PipeSched::Part& d : p.due(id)) enqueue_part(d.first, d.second);
        wait_for([&] {
            for (int s = 0; s < S; ++s)
                if (!ran.count({id, s})) return false;
            return true;
        }, "a window's parts");
        p.finished(id);
    }
    void top(unsigned id) {
        q[(size_t) (S - 1)].push_back({Item::TOP, id, S - 1, slot_of[id], 0, {}, false});
        wait_for([&] { return q[(size_t) (S - 1)].empty(); }, "the sampler");
    }
    void commit(unsigned id, bool cut) {
        cut_of[id] = cut;
        if (cut)
            for (int s = 0; s < S; ++s) q[(size_t) s].push_back({Item::COMMIT, id, s, slot_of[id], 0, p.get(id).lanes, true});
        else
            for (int s = 0; s < S; ++s) committed_on.insert({id, s});
        p.committed(id);
        advance((int) (rng() % 3));
    }
    void draft(unsigned id) {   // after the commit, from the window's head read (the engine's last finished slot)
        const unsigned t = ring_tag();
        q[(size_t) (S - 1)].push_back({Item::DRAFT, id, S - 1, slot_of[id], t, {}, false});
        wait_for([&] { return q[(size_t) (S - 1)].empty(); }, "a draft");
        ++drafts;
    }
    // BatchDecoder's interleave: every group's window launched (as slots allow), then the oldest finished, sampled,
    // committed, drafted and its group launched again while the others run; groups stop at random, launch some of
    // their lanes at times, and now and then a later ticket is finished first
    void run(int rounds) {
        std::vector<std::vector<int>> grp((size_t) G);
        for (int g = 0; g < G; ++g)
            for (int k = 0; k < lanes_per; ++k) grp[(size_t) g].push_back(g * lanes_per + k);
        std::map<unsigned, int> group_of;
        std::vector<int> left((size_t) G, rounds);
        std::deque<int> want;   // groups waiting for a slot to launch their next window
        for (int g = 0; g < G; ++g) want.push_back(g);
        while (!want.empty() || p.in_flight()) {
            if (steps > STEP_LIMIT) throw std::runtime_error(tag + "step limit in the schedule");
            if (!want.empty() && p.in_flight() < slots && (p.in_flight() == 0 || rng() % 3 != 0)) {
                const int g = want.front();
                want.pop_front();
                std::vector<int> ls = grp[(size_t) g];
                if (ls.size() > 1 && rng() % 4 == 0) ls.resize(1 + rng() % ls.size());   // some of its lanes this time
                group_of[launch(ls)] = g;
                continue;
            }
            const auto& ts = p.tickets();
            const unsigned id = (ts.size() > 1 && rng() % 5 == 0) ? ts[1 + rng() % (ts.size() - 1)].id : ts.front().id;
            const int g = group_of[id];
            settle(id);
            if (--left[(size_t) g] > 0 && rng() % 16 != 0) want.push_back(g);
        }
    }
    // the window's results read, sampled (half the time), committed (cut back two times in three: the commit's copies
    // read its snapshots), and the draft layer run 0-3 times from its head read, as BatchDecoder::window does
    void settle(unsigned id) {
        finish(id);
        if (rng() % 2) top(id);
        commit(id, rng() % 3 != 0);
        const int nd = (int) (rng() % 4);
        for (int k = 0; k < nd; ++k) draft(id);
        if (rng() % 2)   // (Engine::start_next)
            for (const PipeSched::Part& d : p.next()) enqueue_part(d.first, d.second);
    }
};

// Exercise the same persistent queue used by sfnx, with an Engine double that refuses
// duplicate lane ownership, state calls with windows pending, and settlement out of order.
static void served_steps() {
    for (int lanes : {2, 4, 6}) {
        sfnx::ServeSched<int> q;
        std::vector<int> pending, busy(6, 0), trace;
        int serial = 0, settled = 0;
        auto launch = [&](const std::vector<int>& rows) {
            if (pending.size() >= 2) throw std::runtime_error("served: too many windows");
            for (int r : rows) if (busy.at(r)++) throw std::runtime_error("served: lane already pending");
            pending.push_back(++serial);
            trace.push_back(serial);
            return serial;
        };
        auto settle = [&](int p, const std::vector<int>& rows) {
            if (pending.empty() || pending.front() != p) throw std::runtime_error("served: settle order");
            pending.erase(pending.begin());
            for (int r : rows) if (--busy.at(r)) throw std::runtime_error("served: lane ownership");
            trace.push_back(-p);
            ++settled;
        };
        std::vector<int> rows;
        for (int i = 0; i < lanes; ++i) rows.push_back(i);
        q.start(rows, launch);
        for (int step = 0; step < 200; ++step) {
            q.step(settle, [](const auto&) { return true; }, launch);
            if (pending.size() != 2) throw std::runtime_error("served: lost overlap across steps");
            // A prompt chunk, checkpoint, park/load/reset, cancellation, or stop is a barrier.
            if (step % 7 == 0) {
                q.drain(settle);
                if (!pending.empty() || !q.empty()) throw std::runtime_error("served: state call before settle");
                for (int b : busy) if (b) throw std::runtime_error("served: barrier retained a lane");
                q.start(rows, launch);
            }
        }
        q.drain(settle);
        if (serial != settled || trace.size() < 4 || trace[0] != 1 || trace[1] != 2 || trace[2] != -1 || trace[3] != 3)
            throw std::runtime_error("served: launch A B, settle A, launch A successor");
        // A page shortage or terminal group prevents its successor; the caller drains
        // the other group before parking or rebuilding groups with newly admitted lanes.
        q.start(rows, launch);
        q.step(settle, [](const auto&) { return false; }, launch);
        if (pending.size() != 1) throw std::runtime_error("served: relaunched a stopped group");
        q.drain(settle);
        rows.pop_back();
        q.start(rows, launch);
        q.drain(settle);
        if (serial != settled) throw std::runtime_error("served: stop left a window");
    }
    std::puts("served queue: persistent 2/4/6-lane groups, explicit drains and shortage: ok (real Server boundaries: sfnx_server_test)");
}

int main() {
    served_steps();
#if FNX_DS41
    // ds41 WP9d: exercise the compiled engine's card roles with its actual six-card table.
    if(fnx::NCARD==6){
        fnx::stages_default()="0-3:0-27,4-5:27-40";
        if(!fnx::STAGES_IMPLEMENTED || !fnx::staged() || fnx::stage_pos(4)!=0 || fnx::stage_next(5)!=4 ||
           fnx::card_has(3,27) || !fnx::card_has(4,27) || fnx::card_head(3) || !fnx::card_head(4))fail("ds41 4+2 card roles");
    }
#endif
    // FNX_STAGE_SLOTS as a service with stages may have left it in the environment: an engine of one stage loads all the same, with one window and one graph
    // a size. (Read once a process: nothing above has asked for it.)
    setenv("FNX_STAGE_SLOTS", "2", 1);
    unsetenv("FNX_GRAPH_SLOTS");
    try {
        const bool on = fnx::staged();
        if (fnx::windows_at_once() != (on ? 2 : 1) || fnx::graph_slots() != (on ? 3 : 1)) fail("the windows and graphs of a process that inherits FNX_STAGE_SLOTS=2");
    } catch (const std::exception& e) {
        fail(std::string("an engine that inherits FNX_STAGE_SLOTS=2: ") + e.what());
    }
    table_tests();
    rule_tests();
    long windows = 0, clears = 0, drafts = 0, runs = 0;
    struct Cfg {
        int S, slots, G, L;
    };
    const std::vector<Cfg> cfgs = {{2, 2, 2, 3}, {2, 2, 3, 2}, {2, 1, 2, 2}, {2, 4, 4, 1}, {3, 3, 3, 2}, {2, 2, 1, 6}, {1, 1, 2, 2}, {4, 4, 4, 1}};
    for (const Cfg& c : cfgs)
        for (unsigned seed = 1; seed <= 60; ++seed) {
            Sim s(c.S, c.slots, c.G, c.L, seed * 7919u + (unsigned) c.S);
            try {
                s.run(90);
                if (!s.idle()) s.wait_for([&] { return s.idle(); }, "the end");
            } catch (const std::exception& e) {
                fail(e.what());
            }
            windows += s.windows, clears += s.clears, drafts += s.drafts, ++runs;
        }
    long guesses = 0, kept = 0;
    for (const int slots : {2, 3})
        for (unsigned seed = 1; seed <= 200; ++seed) {
            Sim s(2, slots, 1, 1, seed * 104729u + (unsigned) slots);
            try {
                s.run_alone(120);
                if (!s.idle()) s.wait_for([&] { return s.idle(); }, "the end");
            } catch (const std::exception& e) {
                fail(e.what());
            }
            guesses += s.guesses, kept += s.kept;
        }
    if (!kept || kept == guesses) fail("one lane: guesses were never kept, or never dropped");
    if (fails) {
        std::printf("%d failures\n", fails);
        return 1;
    }
    std::printf("pipe_sched_test: stage tables parsed and refused as written; ticket rules hold; %ld schedules (%ld windows, %ld "
                "draft calls, %ld ring clears) keep hand-off, slot, commit and tag order; one lane alone with %ld guesses, %ld kept: ok\n",
                runs, windows, drafts, clears, guesses, kept);
    return 0;
}
