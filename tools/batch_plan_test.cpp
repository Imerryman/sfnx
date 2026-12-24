// The batched drafts' row plan (src/batch_plan.hpp) on the CPU: it stays within the rows and each lane's offer, it finds
// the most tokens per ms a brute force finds over every split (random offers of 1..6 lanes), and for one lane it picks
// the chain length Session::generate's chain_len picks alone. And where a prompt's read stops (src/session_stops.hpp).
//
//   batch_plan_test   (make bin/batch_plan_test; no card, no model)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "../src/batch_drafts.hpp"
#include "../src/batch_plan.hpp"
#include "../src/session_stops.hpp"
#include "serve_clone.hpp"
#include "serve_sched.hpp"
#include "serve_pages.hpp"

namespace {
constexpr int ROWS = 16;   // MAXT

double rate(const std::vector<fnx::RowOffer>& L, const std::vector<int>& d, double base, const fnx::RowCost& c) {
    double tok = (double) L.size(), ms = base;
    int rows = (int) L.size();
    for (size_t i = 0; i < L.size(); ++i)
        for (int j = 0; j < d[i]; ++j) {
            tok += L[i].reach[(size_t) j];
            ms += c.row(++rows) + (L[i].chain && j >= 1 ? c.chain_ms : 0.0);
        }
    return tok / ms;
}

double best_rate(const std::vector<fnx::RowOffer>& L, int max_rows, const std::function<double(const std::vector<int>&)>& score) {
    std::vector<int> d(L.size(), 0);
    double best = 0.0;
    std::function<void(size_t, int)> go = [&](size_t i, int left) {
        if (i == L.size()) {
            best = std::max(best, score(d));
            return;
        }
        for (int k = 0; k <= std::min(L[i].avail, left); ++k) {
            d[i] = k;
            go(i + 1, left - k);
        }
        d[i] = 0;
    };
    go(0, max_rows - (int) L.size());
    return best;
}

void verify_profile() {
    // Synthetic times include a width cliff and a cheaper wider window. The oracle indexes the total
    // directly and enumerates feasible splits, independently of the planner's marginal costs and DP.
    constexpr int widths = 8;
    const std::vector<double> times{10, 13, 11, 50, 51, 52, 55, 72};
    const fnx::RowCost c = fnx::RowCost::from_verify_profile("10,13,11,50,51,52,55,72", widths);
    const fnx::RowOffer offer{5, {.75, .56, .42, .315, .236}, false, false};
    const fnx::RowCost legacy;
    const auto legacy_plan = fnx::plan_rows({offer}, widths, legacy.round_ms, legacy);
    if (legacy_plan != std::vector<int>{FNX_27B ? 5 : 4} ||
        fnx::plan_rows({offer}, widths, c.round_ms, c) != std::vector<int>{2})
        throw std::runtime_error("profile must change the plan while the default keeps its legacy choice");
    for (int n = 1; n <= 4; ++n)
        for (int budget = n; budget <= widths; ++budget) {
            std::vector<fnx::RowOffer> lanes((size_t) n, offer);
            for (int i = 1; i < n; ++i) {
                lanes[i].chain = i % 2 == 1;
                lanes[i].avail -= i;
                for (double& x : lanes[i].reach) x *= 1.0 - 0.15 * i;
            }
            constexpr double draft_ms = 2.0;
            auto score = [&](const std::vector<int>& d) {
                double tokens = n, calls = draft_ms;
                int width = n;
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < d[i]; ++j) tokens += lanes[i].reach[j];
                    if (lanes[i].chain) calls += std::max(0, d[i] - 1) * c.chain_ms;
                    width += d[i];
                }
                return tokens / (times.at(width - 1) + calls);
            };
            const double base = c.round_ms + c.rows_ms(n) + draft_ms;
            const auto d = fnx::plan_rows(lanes, budget, base, c);
            int rows = n;
            for (int i = 0; i < n; ++i) {
                if (d[i] < 0 || d[i] > lanes[i].avail) throw std::runtime_error("profile plan exceeded an offer");
                rows += d[i];
            }
            if (rows > budget || std::abs(score(d) - best_rate(lanes, budget, score)) > 1e-12 ||
                std::abs(fnx::plan_rate(lanes, d, base, c, 0.0) - score(d)) > 1e-12)
                throw std::runtime_error("verify profile disagrees with exhaustive width-cost oracle");
        }
    // Three rows are the cheapest per expected token with a capture. A held one-row graph wins
    // when only the wider layout pays a sufficiently large capture charge.
    if (fnx::choose_rows({offer}, widths, c.round_ms, c, {{1}}, 0.0) != std::vector<int>{2} ||
        fnx::choose_rows({offer}, widths, c.round_ms, c, {{1}}, 20.0) != std::vector<int>{0})
        throw std::runtime_error("verify profile lost capture pricing");
    for (const char* bad : {"", "1,2", "1,2,3,4", "1,2,3,", "1,,3", "1,2x,3", "1, 2,3",
                            "1,NaN,3", "1,INF,3", "1,1e400,3", "1,1e-400,3", "1,0,3", "1,-2,3",
                            "1,0.0001,3", "1,60001,3"}) {
        try {
            fnx::RowCost::from_verify_profile(bad, 3);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error(std::string("accepted malformed verify profile: ") + bad);
    }
    std::puts("nonlinear verify profile, legacy parity, held layout and invalid tables: PASS");
}
}  // namespace

namespace {
// Flash-Next's stops as they were before other rules came: a first message is parked by a read from the prompt's start alone
std::vector<size_t> plain_stops(const std::vector<int>& prompt, size_t at, int keep, int turn, size_t& root) {
    const size_t body = prompt.size() - 1;
    std::vector<size_t> cps;
    for (size_t i = body; i-- > at + 1;)
        if (prompt[i] == turn) {
            cps.push_back(i);
            break;
        }
    if (keep > (int) at && (size_t) keep < body) cps.push_back((size_t) keep);
    root = 0;
    if (at == 0 && body > 1 && prompt[0] == turn && (prompt[1] == 8678 || prompt[1] == 33259))
        for (size_t i = 1; i < body; ++i)
            if (prompt[i] == turn) {
                if (i >= 1024) {
                    root = i;
                    cps.push_back(i);
                    for (size_t k = 4096; k < root; k += 4096) cps.push_back(k);
                }
                break;
            }
    std::sort(cps.begin(), cps.end());
    cps.erase(std::unique(cps.begin(), cps.end()), cps.end());
    cps.push_back(body);
    return cps;
}

// Lanes short of pages: a lone one beside a prompt being read waits, where it once ended the server
int pages_fail(int& cases) {
    int fails = 0;
    using sfnx::PageTurn;
    const auto is = [&](const std::vector<int>& lanes, int free, bool reading, const std::vector<int>& needy, PageTurn::What what, const std::vector<int>& run) {
        const auto t = sfnx::page_turn(lanes, free, reading, [&](int i) { return std::count(needy.begin(), needy.end(), i) > 0; });
        ++cases;
        if (t.what != what || t.lanes != run) ++fails, std::printf("pages: %zu lanes, %d free%s: another turn than expected\n", lanes.size(), free, reading ? ", one reading" : "");
    };
    for (const bool reading : {false, true}) {
        is({3}, 1, reading, {3}, PageTurn::run, {3});
        is({3}, 0, reading, {}, PageTurn::run, {3});
        is({0, 3, 5}, 1, reading, {0, 5}, PageTurn::run, {0, 3});
        is({0, 3}, 0, reading, {0}, PageTurn::run, {3});
        is({0, 3}, 0, reading, {0, 3}, PageTurn::pause, {});
    }
    is({3}, 0, true, {3}, PageTurn::wait, {});
    is({3}, 0, false, {3}, PageTurn::full, {});
    return fails;
}

// Copying a decoding lane for a prompt (tools/serve_clone.hpp): what lies behind the checkpoint it lands on is thrown away, and that is what must stay
// small, not what lies behind the tokens the two share.
int clones_fail() {
    struct Case { size_t history, checkpoint, own; bool pays; const char* what; };
    const Case all[] = {
        {20000, 19900, 0, true, "a donor a hundred tokens past its checkpoint"},
        {20000, 10000, 0, false, "19,900 tokens shared, the last checkpoint among them at 10,000: half of the copy is for nothing"},
        {19900 + 4096, 19900, 0, true, "as far past it as is allowed"},
        {19901 + 4096, 19900, 0, false, "and a token more"},
        {20000, 1023, 0, false, "too little to pay"},
        {20000, 19900, 19900, false, "no more than its own lane holds"},
    };
    int fails = 0;
    for (const auto& c : all)
        if (sfnx::clone_pays(c.history, c.checkpoint, c.own) != c.pays) std::printf("FAIL clone: %s\n", c.what), ++fails;
    return fails;
}

// Which lane a prompt is read into (tools/serve_clone.hpp).
int lanes_fail() {
    using Slots = std::vector<sfnx::LaneOffer>;
    struct Case { Slots slots; int own, lane; const char* what; };
    const Case all[] = {
        {{{true, false, 0}, {true, false, 500}, {true, false, 90}}, 0, 1, "the one with most of the prompt"},
        {{{true, false, 500}, {true, false, 0}, {true, false, 500}}, 2, 2, "its own slot's, where another has no more"},
        {{{true, false, 500}, {true, false, 500}, {true, false, 0}}, 2, 0, "of two others the first"},
        {{{false, false, 900}, {true, false, 0}}, 1, 1, "not one that decodes"},
        {{{true, true, 18609}, {true, false, 0}}, 1, 1, "not one in which another request's part read waits"},
        {{{true, true, 18771}, {true, true, 18609}}, 0, 0, "the part read's own request goes on with it"},
        {{{false, false, 900}, {false, false, 0}}, 1, -1, "none is free"},
    };
    int fails = 0;
    for (const auto& c : all)
        if (sfnx::lane_to_read_in(c.slots, c.own) != c.lane) std::printf("FAIL lane: %s\n", c.what), ++fails;
    return fails;
}

int stops_fail(int& cases) {
    int fails = 0;
    const auto expect = [&](bool ok, const char* what) {
        ++cases;
        if (!ok && ++fails < 9) std::printf("stops: %s\n", what);
    };
    std::mt19937 g(5);
    const auto draw = [&](int n) { return int(g() % unsigned(n)); };
    fnx::StopRules qwen, ds;
    qwen.turn = 248045;
    qwen.system[0][0] = qwen.system[1][0] = 248045, qwen.system[0][1] = 8678, qwen.system[1][1] = 33259;
    ds.turn = 128803;
    ds.system[0][1] = ds.system[1][1] = 128799, ds.inside = ds.bulk = true;
    // a first message of `first` tokens, then turns that begin where `turns` says
    const auto prompt = [&](const fnx::StopRules& r, int role, size_t first, const std::vector<size_t>& turns, size_t n) {
        std::vector<int> p(n, 7);
        p[0] = r.system[0][0], p[1] = role;
        for (size_t t : turns) if (t < n) p[t] = r.turn;
        if (first < n) p[first] = r.turn;
        return p;
    };
    for (int it = 0; it < 3000; ++it) {
        const size_t n = 2 + size_t(draw(20000)), first = 2 + size_t(draw(it % 2 ? 1500 : 15000));
        const std::vector<size_t> turns{first + size_t(draw(6000)), first + size_t(draw(6000)), n - 1 - size_t(draw(int(std::min<size_t>(n - 1, 60))))};
        const size_t at = it % 40 == 7 ? 1 : draw(3) ? size_t(draw(int(n))) : 0;
        const int keep = draw(3) ? -1 : draw(int(n) + 5);
        const auto p = prompt(qwen, draw(3) ? 8678 : draw(2) ? 33259 : 5, first, turns, n);
        size_t root = 0;
        const auto want = plain_stops(p, at, keep, qwen.turn, root);
        const auto got = fnx::read_stops(p, at, keep, 0, true, qwen);
        expect(got.at == want && got.root == root, "Flash-Next's are no longer what they were");
        if (at) {   // from a place whose state nobody holds: as from the token before it (from the first one on: inside the first message, as a read of all of it is)
            auto from = qwen;
            from.here = true, from.inside = at == 1;
            const auto here = fnx::read_stops(p, at, keep, 0, true, from), before = fnx::read_stops(p, at - 1, keep, 0, true, qwen);
            expect(here.at == before.at && here.root == before.root, "the place a read goes on from");
        }
        const auto q = prompt(ds, 128799, first, turns, n);
        if (const size_t end = size_t(std::find(q.begin() + 1, q.end(), ds.turn) - q.begin()); end >= fnx::ROOT_MIN && end < n - 1) {
            auto from = ds;
            const auto past = fnx::read_stops(q, end, -1, 0, true, from);
            from.here = true;
            const auto here = fnx::read_stops(q, end, -1, 0, true, from);
            expect(!past.root && here.root == end && here.at.front() == end, "a read in bulk stopped right at its first message's end");
        }
        const int unfinished = draw(2) ? int(at) + draw(int(n - at)) : 0;
        const auto s = fnx::read_stops(q, at, keep, unfinished, true, ds);
        expect(s.at.back() == n - 1 && std::is_sorted(s.at.begin(), s.at.end()) && std::adjacent_find(s.at.begin(), s.at.end()) == s.at.end(), "in order, the end last");
        expect(s.at.front() >= size_t(unfinished) || s.at.size() == 1, "one before a stopped read has come as far as it was to");
        expect(!s.root || (std::count(s.at.begin(), s.at.end(), s.root) == 1 && q[s.root] == ds.turn), "a first message parked where it does not end");
        expect(fnx::read_stops(q, at, keep, unfinished, false, ds).at == std::vector<size_t>{n - 1}, "stops without a cache");
        // FNX_PROMPT_CHECKPOINT: a read in windows stops where it did, one in bulk no longer at the last turn for its own sake
        auto kept = qwen;
        kept.at_end = true;
        const auto same = fnx::read_stops(p, at, keep, 0, true, kept);
        expect(same.at == want && same.root == root, "windows with the end kept");
        kept = ds, kept.at_end = true;
        const auto less = fnx::read_stops(q, at, keep, unfinished, true, kept);
        auto left = s.at;
        const size_t turn = fnx::last_turn(q, ds.turn, at, n - 1);
        if (turn != size_t(keep) && turn != s.root) left.erase(std::remove(left.begin(), left.end(), turn), left.end());
        expect(less.at == left && less.root == s.root, "a bulk read with the end kept");
    }
    // a system message of 7,500 tokens, its read stopped after 3,750; then a prompt that shares those, whose own ends at 6,500
    const auto p = prompt(ds, 128799, 6500, {10000}, 12000);
    auto s = fnx::read_stops(p, 3750, -1, 7500, true, ds);
    expect(s.at == std::vector<size_t>({10000, 11999}) && !s.root, "a stop inside what a stopped read has yet to make up");
    s = fnx::read_stops(p, 3750, -1, 0, true, ds);
    expect(s.at == std::vector<size_t>({6500, 10000, 11999}) && s.root == 6500, "a first message begun and read on");
    ds.at_end = true;
    s = fnx::read_stops(p, 3750, -1, 0, true, ds);
    expect(s.at == std::vector<size_t>({6500, 11999}) && s.root == 6500, "the same with the end kept");
    // FNX_SHARED_CHECKPOINT: the first user's text from 6,500 to 10,000, its first 9,000 tokens another conversation's too
    ds.shared = {9000};
    s = fnx::read_stops(p, 6500, -1, 0, true, ds);
    expect(s.at == std::vector<size_t>({8984, 11999}) && s.shared == 8984 && !s.root, "a stop where two conversations part");
    s = fnx::read_stops(p, 3750, -1, 0, true, ds);
    expect(s.at == std::vector<size_t>({6500, 8984, 11999}) && s.shared == 8984 && s.root == 6500, "and one at the first message's end before it");
    expect(fnx::read_stops(p, 6500, -1, 9500, true, ds).at == std::vector<size_t>({11999}), "none before a stopped read has come as far as it was to");
    expect(fnx::read_stops(p, 6500, -1, 0, false, ds).at == std::vector<size_t>({11999}), "none without a cache");
    expect(!fnx::read_stops(p, 8000, -1, 0, true, ds).shared, "none for a few tokens more than it starts from");
    expect(!fnx::read_stops(p, 6500, 8500, 0, true, ds).shared, "none close behind another stop");
    for (const size_t far : {size_t(10001), size_t(11999), size_t(7000)}) {
        ds.shared = {far};
        expect(!fnx::read_stops(p, 6500, -1, 0, true, ds).shared, "none behind the first user's text, at the end, or for a little");
    }
    ds.shared = {7000, 10500, 9000, 11998};   // (two go on into what comes behind that text)
    s = fnx::read_stops(p, 6500, -1, 0, true, ds);
    expect(s.shared == 8984 && s.at == std::vector<size_t>({8984, 11999}), "the longest that parts within the first user's text");
    ds.shared = {9000}, ds.answer = 128804;
    auto answered = p;
    answered[8500] = ds.answer;
    expect(fnx::read_stops(p, 6500, -1, 0, true, ds).shared == 8984 && !fnx::read_stops(answered, 6500, -1, 0, true, ds).shared, "none in a reply that came back changed");
    return fails;
}
}  // namespace

// What each build makes of FNX_BATCH_DRAFTS. A Qwen server took `block`, started, and ended with its first batched window.
int draft_modes() {
    using fnx::BatchDrafts;
    int fails = 0;
    const auto mode = [](const char* asked) {
        try {
            return int(fnx::batch_drafts_option(asked));
        } catch (const std::runtime_error&) {
            return -1;
        }
    };
    const int own = int(FNX_DS41 ? BatchDrafts::block : BatchDrafts::mtp);
    const std::vector<std::pair<const char*, int>> wanted = {{nullptr, int(FNX_DS41 ? BatchDrafts::lookup : BatchDrafts::mtp)}, {"1", own}, {"0", int(BatchDrafts::off)}, {"lookup", int(BatchDrafts::lookup)},
                                                             {"block", FNX_DS41 ? own : -1}, {"2", -1}, {"", -1}};
    for (const auto& [asked, want] : wanted)
        if (mode(asked) != want) std::printf("FNX_BATCH_DRAFTS=%s: %d, not %d\n", asked ? asked : "(unset)", mode(asked), want), ++fails;
    return fails;
}

// Two windows that begin together (tools/serve_sched.hpp): the server fits each group's rows before it launches them, so both have to cut the lanes alike.
static int groups_together() {
    int fails = 0;
    for (int n = 1; n <= 6; ++n) {
        std::vector<int> lanes, got;
        for (int i = 0; i < n; ++i) lanes.push_back(10 + i);
        const auto groups = sfnx::two_groups(lanes);
        std::vector<std::vector<int>> launched;
        sfnx::ServeSched<int> pipe;
        pipe.start(lanes, [&](const std::vector<int>& g) { launched.push_back(g); return int(launched.size()); });
        for (const auto& g : groups) got.insert(got.end(), g.begin(), g.end());
        if (groups != launched || got != lanes || groups.size() != size_t(n > 1 ? 2 : 1) || groups[0].size() != size_t(n + 1) / 2) std::printf("FAIL two groups of %d lanes\n", n), ++fails;
        // one of them has just joined (FNX_JOIN_AT_ONCE): it is in the first window, and the groups are as large as ever. Two have one window at first, and then one each
        for (int who = 0; who < n && n > 1; ++who) {
            const auto launch = [&](const std::vector<int>& g) { launched.push_back(g); return int(launched.size()); };
            const auto pass = [](int, const std::vector<int>&) {};
            const auto go = [](const auto&) { return true; };
            sfnx::ServeSched<int> q;
            launched.clear();
            q.start(lanes, launch, 10 + who);
            auto first = launched;
            std::vector<int> all;
            for (const auto& g : first) all.insert(all.end(), g.begin(), g.end());
            std::sort(all.begin(), all.end());
            bool ok = all == lanes && std::count(first[0].begin(), first[0].end(), 10 + who) == 1 && first.size() == size_t(n > 2 ? 2 : 1);
            for (size_t g = 0; g < first.size(); ++g) ok = ok && std::is_sorted(first[g].begin(), first[g].end()) && (n == 2 || first[g].size() == groups[g].size());
            launched.clear();
            q.step(pass, go, launch), q.step(pass, go, launch);
            ok = ok && launched == (n == 2 ? std::vector<std::vector<int>>{{10}, {11}, {10}} : first);
            q.drain(pass), launched.clear();
            q.start(lanes, launch);
            ok = ok && launched == groups;
            q.drain(pass), launched.clear();
            q.start(lanes, launch, 10 + who), launched.clear(), q.step(pass, [](const auto&) { return false; }, launch);   // (no page for them)
            if (!ok || !launched.empty()) std::printf("FAIL %d lanes, one of them new\n", n), ++fails;
        }
        launched.clear();
        sfnx::ServeSched<int> r;
        r.start(lanes, [&](const std::vector<int>& g) { launched.push_back(g); return 0; }, 99);
        if (launched != groups) std::printf("FAIL a new one that has no window\n"), ++fails;
    }
    return fails;
}

// FNX_DS41_BALANCE (sfnx::balance_groups) against a search through all orders of the lanes
static int shared_out() {
    int fails = 0, others = 0, over = 0, news = 0;
    std::mt19937 rng(6);
    for (int k = 0; k < 4000; ++k) {
        const int n = 1 + (int) (rng() % 8), most = 16;
        std::vector<int> slots, have;
        for (int i = 0; i < n; ++i) slots.push_back(2 * i + (int) (rng() % 2)), have.push_back(1 + (int) (rng() % (k % 5 ? 7 : 14)));
        const int fresh = rng() % 3 ? -1 : rng() % 4 ? slots[rng() % (size_t) n] : 99;   // (99: one that has no window)
        const auto rows_of = [&](const std::vector<int>& g) { int r = 0; for (int s : g) r += have[size_t(std::find(slots.begin(), slots.end(), s) - slots.begin())]; return r; };
        const auto today = sfnx::first_groups(slots, fresh);
        const auto is_in = [](const std::vector<int>& v, int s) { return std::find(v.begin(), v.end(), s) != v.end(); };
        // each half that the first window can be, and what it is worth: rows over, the difference, who has changed sides, the slots
        using Worth = std::tuple<int, int, int, std::vector<int>>;
        const auto worth = [&](const std::vector<int>& a, const std::vector<int>& b) {
            int moved = 0;
            for (int s : a) moved += !is_in(today[0], s);
            return Worth(std::max(0, rows_of(a) - most) + std::max(0, rows_of(b) - most), std::abs(rows_of(a) - rows_of(b)), moved, a);
        };
        const auto b = sfnx::balance_groups(slots, have, most, fresh);
        bool ok = true;
        if (n < 3 || n > 6) ok = !b.other && b.order == slots;
        else {
            const Worth base = worth(today[0], today[1]);
            Worth best = base;
            std::vector<int> order = slots;
            do {
                const auto g = sfnx::two_groups(order);
                if (std::is_sorted(g[0].begin(), g[0].end()) && std::is_sorted(g[1].begin(), g[1].end()) && (!is_in(slots, fresh) || is_in(g[0], fresh))) best = std::min(best, worth(g[0], g[1]));
            } while (std::next_permutation(order.begin(), order.end()));
            const bool other = std::get<0>(best) < std::get<0>(base) || (std::get<0>(best) == std::get<0>(base) && std::get<1>(base) - std::get<1>(best) >= 2);
            const auto got = sfnx::two_groups(b.order);
            ok = b.other == other && b.before == std::array<int, 2>{rows_of(today[0]), rows_of(today[1])};
            if (!other) ok = ok && b.order == slots && b.after == b.before && b.moved == 0;
            else ok = ok && got[0] == std::get<3>(best) && b.moved == std::get<2>(best) && b.after == std::array<int, 2>{rows_of(got[0]), rows_of(got[1])} && sfnx::first_groups(b.order, fresh) == got &&
                      std::is_sorted(got[1].begin(), got[1].end()) && got[0].size() + got[1].size() == slots.size();
            others += other, over += std::get<0>(best) < std::get<0>(base), news += other && is_in(slots, fresh);
        }
        if (!ok) std::printf("FAIL %d streams shared out by their rows\n", n), ++fails;
    }
    if (others < 500 || over < 100 || news < 100) std::printf("FAIL shared out: %d, %d over, %d with a new one\n", others, over, news), ++fails;
    return fails;
}

// The rows and pages of what begins now (sfnx::fit_windows), as the server has them. A lane that offers `drafts`, at a position, with pages of 256.
static int windows_fit() {
    struct Lane {
        int drafts, pos, pages;
        int rows() const { return 1 + drafts; }
        void cut(int n) { drafts = std::max(0, std::min(drafts, n - 1)); }
    };
    int fails = 0;
    const auto expect = [&](bool ok, const char* what) { if (!ok) std::printf("FAIL windows: %s\n", what), ++fails; };
    const auto pages_for = [](int n) { return (n + 255) / 256; };
    const auto rows = [](const std::vector<Lane>& v, size_t from, size_t to) { int n = 0; for (size_t i = from; i < to; ++i) n += v[i].rows(); return n; };
    int asked = 0;
    const auto room = [&](bool given) { return [&asked, given](int want) { return asked = want, given; }; };
    {   // six streams with five drafts each: sixteen rows for either window, and for one window alone
        std::vector<Lane> two(6, {5, 100, 1}), one = two;
        sfnx::fit_windows(two, true, 16, 256, pages_for, room(true)), sfnx::fit_windows(one, false, 16, 256, pages_for, room(true));
        expect(rows(two, 0, 3) == 16 && rows(two, 3, 6) == 16, "two windows have sixteen rows each");
        expect(rows(one, 0, 6) == 16, "one has sixteen");
        expect(asked == 0, "nobody is asked for pages that nobody needs");
    }
    {   // two of three at the end of their pages, and none to be had: they go as far as their pages, the third as it was
        const std::vector<Lane> at{{5, 253, 1}, {5, 100, 1}, {5, 510, 2}};
        auto given = at, refused = at;
        sfnx::fit_windows(given, true, 16, 256, pages_for, room(true));
        expect(asked == 2 && given[0].rows() == 6 && given[2].rows() == 6, "a page for each of the two");
        sfnx::fit_windows(refused, true, 16, 256, pages_for, room(false));
        expect(refused[0].rows() == 2 && refused[1].rows() == 6 && refused[2].rows() == 1, "refused, the drafts end with the pages");
        for (const auto& l : refused) expect(l.rows() >= 1 && pages_for(l.pos + l.rows()) <= l.pages, "and every lane can go on in what it has");
    }
    {   // the cut to sixteen comes first: without it a page more would be asked for
        std::vector<Lane> v{{5, 251, 1}, {5, 0, 1}, {5, 0, 1}, {5, 0, 1}};
        asked = 0;
        sfnx::fit_windows(v, false, 16, 256, pages_for, room(true));
        expect(rows(v, 0, 4) == 16 && asked == 0, "pages for the rows that run");
    }
    return fails;
}

int main() {
    verify_profile();
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const fnx::RowCost c;
    int fails = draft_modes() + groups_together() + shared_out() + windows_fit(), cases = 7 + 6 + 4000 + 9;
    for (int it = 0; it < 4000; ++it) {
        const int n = 1 + (int) (rng() % 6);
        std::vector<fnx::RowOffer> L((size_t) n);
        for (auto& o : L) {
            o.chain = rng() % 2;
            o.avail = (int) (rng() % (o.chain ? 7 : 16));
            const double p = u(rng);   // per-position acceptance, non-increasing reach
            double r = 1.0;
            for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        }
        const double base = c.round_ms + c.rows_ms(n) + c.call_ms * n;
        const std::vector<int> d = fnx::plan_rows(L, ROWS, base, c);
        int rows = n;
        for (int i = 0; i < n; ++i) {
            rows += d[(size_t) i];
            if (d[(size_t) i] < 0 || d[(size_t) i] > L[(size_t) i].avail) {
                std::printf("case %d: lane %d gets %d drafts of %d offered\n", it, i, d[(size_t) i], L[(size_t) i].avail);
                ++fails;
            }
        }
        if (rows > ROWS) {
            std::printf("case %d: %d rows\n", it, rows);
            ++fails;
        }
        const auto score = [&](const std::vector<int>& split) { return rate(L, split, base, c); };
        const double got = score(d), best = best_rate(L, ROWS, score);
        if (got < best * (1.0 - 1e-9)) {
            std::printf("case %d (%d lanes): %.6f tokens/ms, the best split %.6f\n", it, n, got, best);
            ++fails;
        }
        ++cases;
    }
    // one lane, a chain: chain_len's choice (k drafts, at least 1) where the first draft pays at all
    for (int it = 0; it < 2000; ++it) {
        fnx::RowOffer o;
        o.chain = true;
        o.avail = 1 + (int) (rng() % 6);
        double r = 1.0;
        const double p = 0.2 + 0.8 * u(rng);
        for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        int best = 1;
        double best_rate = -1.0, expect = 1.0;
        for (int k = 1; k <= o.avail; ++k) {
            expect += o.reach[(size_t) k - 1];
            const double rt = expect / (c.round_ms + c.rows_ms(k + 1) + std::max(0, k - 1) * c.chain_ms);
            if (rt > best_rate) best_rate = rt, best = k;
        }
        const int d = fnx::plan_rows({o}, ROWS, c.round_ms, c)[0];
        if (d != best) {
            std::printf("one lane: plan %d drafts, chain_len %d (avail %d, reach0 %.3f)\n", d, best, o.avail, o.reach[0]);
            ++fails;
        }
        ++cases;
    }
    // choose_rows: within the offers and rows; the best of plan_rows' plan, the uniform plans (each charged the capture
    // unless held) and the held layouts that fit; an explorer's draft never adds a capture
    for (int it = 0; it < 4000; ++it) {
        const int n = 1 + (int) (rng() % 6);
        std::vector<fnx::RowOffer> L((size_t) n);
        for (auto& o : L) {
            o.chain = rng() % 2;
            o.avail = (int) (rng() % (o.chain ? 7 : 16));
            o.explore = rng() % 4 == 0;
            const double p = u(rng);
            double r = 1.0;
            for (int j = 0; j < o.avail; ++j) o.reach.push_back(r *= p * (0.8 + 0.2 * u(rng)));
        }
        const double base = c.round_ms + c.rows_ms(n) + c.call_ms * n, cap = 10.0 * u(rng);
        std::vector<std::vector<int>> held;
        for (int h = (int) (rng() % 4); h > 0; --h) {
            std::vector<int> counts((size_t) n);
            for (int& k : counts) k = 1 + (int) (rng() % 5);
            held.push_back(counts);
        }
        auto fits = [&](const std::vector<int>& d) {
            int rows = n;
            for (int i = 0; i < n; ++i) {
                if (d[(size_t) i] < 0 || d[(size_t) i] > L[(size_t) i].avail) return false;
                rows += d[(size_t) i];
            }
            return rows <= ROWS;
        };
        auto held_d = [&](const std::vector<int>& d) {
            for (const auto& h : held) {
                bool same = true;
                for (int i = 0; i < n; ++i) same = same && h[(size_t) i] == d[(size_t) i] + 1;
                if (same) return true;
            }
            return false;
        };
        auto bare = [&](std::vector<fnx::RowOffer> o) {
            for (auto& x : o) x.explore = false;
            return o;
        };
        const std::vector<int> d = fnx::choose_rows(L, ROWS, base, c, held, cap);
        const std::vector<int> d0 = fnx::choose_rows(bare(L), ROWS, base, c, held, cap);
        if (!fits(d) || !fits(d0)) {
            std::printf("choose case %d: a plan past the offers or the rows\n", it);
            ++fails;
            continue;
        }
        // d0's rate (charged as chosen) is the best of every candidate's: plan_rows' plan, the uniform plans, the held
        const auto Lb = bare(L);
        const std::vector<int> p = fnx::plan_rows(Lb, ROWS, base, c);
        double best = fnx::plan_rate(Lb, p, base, c, held_d(p) ? 0.0 : cap);
        for (int k = 0; k <= 15; ++k) {
            std::vector<int> u;
            for (const auto& o : Lb) u.push_back(std::min(k, o.avail));
            if (fits(u)) best = std::max(best, fnx::plan_rate(Lb, u, base, c, held_d(u) ? 0.0 : cap));
        }
        for (const auto& h : held) {
            std::vector<int> hd;
            for (int k : h) hd.push_back(k - 1);
            if (fits(hd)) best = std::max(best, fnx::plan_rate(Lb, hd, base, c, 0.0));
        }
        const double got = fnx::plan_rate(Lb, d0, base, c, held_d(d0) ? 0.0 : cap);
        if (got < best * (1.0 - 1e-9)) {
            std::printf("choose case %d: %.6f tokens/ms, the best candidate %.6f\n", it, got, best);
            ++fails;
        }
        if (held_d(d0) && !held_d(d)) {
            std::printf("choose case %d: an explorer's draft made a held layout capture\n", it);
            ++fails;
        }
        cases += 1;
    }
    bool threw = false;
    try {
        fnx::RowOffer o;
        o.avail = 2;
        fnx::plan_rows({o}, ROWS, c.round_ms, c);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::printf("an offer without its reach was taken\n");
        ++fails;
    }
    fails += stops_fail(cases) + pages_fail(cases) + clones_fail() + lanes_fail();
    std::printf("%d cases, %d failures: %s\n", cases, fails, fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
