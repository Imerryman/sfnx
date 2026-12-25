// What a stream's lookups find and what they are trusted with (src/lookup_index.hpp, src/lookup_choice.hpp, FNX_LOOKUP_AGREE, FNX_LOOKUP_SUPPORT), on the CPU. The index against a search through the
// whole text, on texts of few words where everything comes again and again: with the latest place alone it has to give what lookup_drafts gives. A text that is another one in part. The rules, case by
// case. Then the real batch decoder over the engine of batch_together_test with a block source: greedy lanes say the model's own words whatever is offered, and the drafts are those that the rules want.
#define main batch_together_main
#include "batch_together_test.cpp"
#undef main   // (it renamed the toy's table of the model as well: batch_together_main)

namespace {
constexpr int NO_IMAGE = 1 << 30;
long checks = 0;
void want(bool ok, const std::string& what) { ++checks; check(ok, what); }

// the same search through the whole text, place by place from the latest
LookupMatch plain(const std::vector<int>& t, int places, int most, bool vote, int images) {
    const int n = (int) t.size();
    std::vector<LookupMatch> all;
    for (int e = n - 2; e >= 2 && (int) all.size() < places; --e) {
        if (n < 4 || t[(size_t) e] != t[(size_t) n - 1] || t[(size_t) e - 1] != t[(size_t) n - 2] || t[(size_t) e - 2] != t[(size_t) n - 3]) continue;
        int m = 3;
        while (m < most && m <= e && t[(size_t) (e - m)] == t[(size_t) (n - 1 - m)]) ++m;
        all.push_back({e + 1, t[(size_t) e + 1] >= images ? 0 : m, 0, 0});
    }
    LookupMatch best;
    int len = 0;
    for (const auto& a : all) len = std::max(len, a.len);
    if (!len) return best;
    std::vector<LookupMatch> top;
    for (const auto& a : all) if (a.len == len) top.push_back(a);
    for (auto& a : top) {
        for (const auto& b : top) a.votes += t[(size_t) a.at] == t[(size_t) b.at];
        a.of = (int) top.size();
        if (!best.len || (vote && a.votes > best.votes)) best = a;
    }
    return best;
}
bool same(const LookupMatch& a, const LookupMatch& b, bool counted) { return a.at == b.at && a.len == b.len && (!counted || (a.votes == b.votes && a.of == b.of)); }

void the_index() {
    std::mt19937_64 r(24);
    for (int k = 0; k < 400; ++k) {
        const int v = 2 + (int) (r() % 6), images = r() % 3 ? NO_IMAGE : v - 1;
        std::vector<int> t, was;
        LookupIndex ix;
        for (int round = 0; round < 4; ++round) {
            std::vector<int> now(t.begin(), t.begin() + (long) (t.empty() ? 0 : r() % (t.size() + 1)));   // the next text begins like this one
            for (int i = 0, n = (int) (r() % 120); i < n; ++i) now.push_back((int) (r() % (uint64_t) v));
            if (ix.size()) ix.begin(t, now);
            t = now;
            for (int step = 0; step < 30; ++step) {
                ix.follow(t);
                for (const auto& [places, most, vote] : {std::tuple(1, 15, false), std::tuple(1024, 64, false), std::tuple(64, 32, true), std::tuple(3, 5, true)}) {
                    const LookupMatch a = ix.find(t, places, most, vote, images), b = plain(t, places, most, vote, images);
                    want(same(a, b, vote), "the index finds what a search through the text finds: at " + std::to_string(a.at) + " of " + std::to_string(t.size()) + ", not " + std::to_string(b.at));
                }
                for (const int lk : {1, 3, 7, 15})
                    want(lookup_words(t, ix.find(t, 1, lk, false, NO_IMAGE), lk, NO_IMAGE) == lookup_drafts(t, lk, -1), "the latest place alone gives today's drafts");
                for (int i = 0, n = 1 + (int) (r() % 6); i < n; ++i) t.push_back((int) (r() % (uint64_t) v));
            }
        }
    }
    bool threw = false;
    try { LookupIndex ix; ix.follow({1, 2, 3, 4}); ix.follow({1, 2}); } catch (const std::logic_error&) { threw = true; }
    want(threw, "a text that has become shorter is refused");
}

void the_rules() {
    const LookupRules agree{true, false}, support{false, true}, both{true, true};
    LookupOdds o;
    const auto view = [&](const LookupRules& on, LookupMatch m, int says, double chance) { return view_lookup(on, o, m, 7, says, chance, 0.8); };
    const auto is = [&](const LookupView& v, double first, int most, bool drafter, const char* what) {
        want(std::abs(v.first - first) < 1e-9 && std::min(v.most, 99) == most && v.drafter == drafter, what);
    };
    is(view(agree, {5, 3, 1, 1}, -1, -1), 0.46, 99, false, "agree: a table's odds by length");
    is(view(agree, {5, 20, 1, 1}, -1, -1), 0.92, 99, false, "agree: a long match");
    is(view(agree, {5, 3, 1, 1}, 7, 0.95), 0.95, 99, false, "agree: the drafter says the same and is surer");
    is(view(agree, {5, 20, 1, 1}, 7, 0.4), 0.92, 99, false, "agree: ... or less sure");
    is(view(agree, {5, 8, 1, 1}, 9, 0.7), 0.76, 99, true, "agree: the drafter says another word and is sure enough");
    is(view(agree, {5, 9, 1, 1}, 9, 0.99), 0.81, 99, false, "agree: ... but nine words speak for the lookup");
    is(view(agree, {5, 8, 1, 1}, 9, 0.69), 0.76, 99, false, "agree: ... or the drafter is not sure");
    is(view(support, {5, 4, 1, 2}, 7, 0.9), 3.0 / 8, 1, false, "support: a short match with a split vote offers one word");
    is(view(support, {5, 5, 2, 2}, 9, 0.2), 3.0 / 8, 1, false, "support: ... or where the drafter says another");
    is(view(support, {5, 5, 2, 2}, 7, 0.2), -1, 99, false, "support: a short one nobody doubts counts as ever");
    is(view(support, {5, 6, 1, 2}, 9, 0.9), -1, 99, false, "support: so does a middling one");
    is(view(support, {5, 8, 2, 2}, 7, 0.2), 7.0 / 8, 99, false, "support: a sure one");
    is(view(support, {5, 8, 2, 3}, 7, 0.2), -1, 99, false, "support: a long one with a split vote is none");
    is(view(both, {5, 4, 1, 2}, 7, 0.6), 0.6, 1, false, "both: doubtful, and the drafter says the same");
    is(view(both, {5, 6, 1, 2}, -1, -1), 0.76, 99, false, "both: the first one's table for the rest");
    is(view(LookupRules{}, {5, 8, 2, 2}, 7, 0.9), -1, 99, false, "neither: as ever");
    is(view(both, {}, 7, 0.9), -1, 99, false, "no match");
    for (int i = 0; i < 19; ++i) o.learn({0, LookupOdds::plain}, true);
    is(view(agree, {5, 4, 1, 1}, -1, -1), 0.58, 99, false, "agree: nineteen tries are too few");
    o.learn({0, LookupOdds::plain}, false);
    is(view(agree, {5, 4, 1, 1}, -1, -1), 19.0 / 20, 99, false, "agree: from twenty on the stream's own average");
    is(view(agree, {5, 5, 1, 1}, -1, -1), 0.69, 99, false, "agree: each class by itself");
    double tr = 8, sd = 3;
    int k = 0;
    while (view(support, {5, 3, 1, 2}, 7, 0.9).most == 1) o.learn({-1, LookupOdds::doubtful}, true), tr = tr * .99 + 1, sd = sd * .99 + 1, ++k;
    want(sd / tr > .55 && k == 4, "support: a doubtful one offers more once such ones have stood");
    is(view(support, {5, 9, 1, 1}, 7, 0.9), 7.0 / 8, 99, false, "support: and the sure ones have learnt nothing from that");
}

// Greedy lanes in the real decoder. The model's next word hangs on the last two; the block source says the words of toy.draft, each with a chance made up here.
struct Said { std::vector<std::vector<int>> words; long rows = 0, looked = 0, windows = 0, learnt = 0, one = 0, taken = 0; std::vector<std::vector<int>> drafts; };
Said run(uint64_t seed, int lanes, const char* agree, const char* support) {
    if (agree) setenv("FNX_LOOKUP_AGREE", agree, 1); else unsetenv("FNX_LOOKUP_AGREE");
    if (support) setenv("FNX_LOOKUP_SUPPORT", support, 1); else unsetenv("FNX_LOOKUP_SUPPORT");
    std::mt19937_64 r(seed);
    toy.make(9, seed, 1.0f);
    toy.hist.assign((size_t) lanes, {}), toy.read.assign((size_t) lanes, {});
    Engine e(no_model(), 4000, lanes);
    BatchDecoder dec(e, 5, 15, {EOS}, BatchDrafts::block);
    std::vector<BatchLane> L((size_t) lanes);
    std::vector<BlockDraft> said((size_t) lanes);   // each lane's block
    long one = 0, taken = 0;
    const auto rules = [&](const BatchLane& x) {   // what the settings want of a lane's drafts, whatever the plan makes of them
        if (support && !x.block && !x.drafts.empty() && x.pick.kind == LookupOdds::doubtful && x.odds.doubt_stood / x.odds.doubt_tried <= .55) want(x.drafts.size() == 1, "a doubtful match offers one word"), ++one;
        if (!agree || support) return;
        const LookupMatch m = plain(x.ctx, 1024, 64, false, NO_IMAGE);
        const BlockDraft& b = said[(size_t) x.lane];
        if (m.len && m.len < 9 && x.ctx[(size_t) m.at] != b[0].token && b[0].acceptance >= .7f) want(x.block, "the drafter says another word and is sure of it: its words"), ++taken;
    };
    toy.blocks = [&](const std::vector<int>& ids, const std::vector<int>& anchors) {
        std::vector<BlockDraft> out;
        for (size_t g = 0; g < ids.size(); ++g) {
            std::vector<int> c = L[(size_t) ids[g]].ctx;
            want(c.back() == anchors[g], "the drafter goes on from the lane's last word");
            BlockDraft b;
            for (int j = 0; j < 5; ++j) {
                c.push_back(best(toy.row(toy.draft, c)));
                b.push_back({c.back(), .5f + .5f * (float) ((c[c.size() - 2] * 7 + c.back() * 3 + j) % 10) / 10.f, {}});
            }
            out.push_back(b), said[(size_t) ids[g]] = b;
        }
        return out;
    };
    Said s;
    for (int turn = 0; turn < 3; ++turn) {   // a conversation's next turn begins with the last one's words, or is another one
        std::vector<std::vector<int>> got((size_t) lanes);
        std::vector<int> going;
        for (int i = 0; i < lanes; ++i) {
            std::vector<int> q = turn && i % 2 == 0 ? L[(size_t) i].ctx : std::vector<int>{};
            for (int k = 0, n = 40 + (int) (r() % 60); k < n; ++k) q.push_back(1 + (int) (r() % 8));
            toy.hist[(size_t) i].assign(q.begin(), q.end() - 1);
            toy.lanes = {i}, toy.counts = {1}, toy.win = {toy.hist[(size_t) i]};
            e.commit_rows({1});
            L[(size_t) i].start(i, Sampling{0.f}, std::mt19937_64(1), q);
            going.push_back(i);
        }
        while (!going.empty()) {
            std::vector<BatchLane*> on;
            std::vector<int> room;
            std::vector<LookupOdds> books;   // what each lane has to have learnt once the window is through
            std::vector<std::pair<double, double>> pool;   // ... and of the first word in the counts by position
            for (int i : going) {
                const BatchLane& x = L[(size_t) i];
                books.push_back(x.odds), pool.push_back({x.lk_tried[0], x.lk_stood[0]});
                if (!x.block && !x.drafts.empty() && (x.pick.kind == LookupOdds::plain || (!agree && !support)))
                    pool.back() = {pool.back().first * .99 + 1, pool.back().second * .99 + (best(toy.row(toy.batch_together_main, x.ctx)) == x.drafts[0])};
                if ((agree || support) && !x.block && !x.drafts.empty()) books.back().learn(x.pick, best(toy.row(toy.batch_together_main, x.ctx)) == x.drafts[0]), ++s.learnt;
            }
            for (int i : going) on.push_back(&L[(size_t) i]), room.push_back(120 - (int) got[(size_t) i].size());
            BatchDecoder::fit(on);
            for (BatchLane* x : on) s.rows += x->rows(), s.looked += !x->block && !x->drafts.empty(), ++s.windows, s.drafts.push_back(x->drafts);
            const auto out = dec.window(on, room, [&](int k, int t) { got[(size_t) on[(size_t) k]->lane].push_back(t); });
            for (size_t k = 0; k < going.size(); ++k) {
                const LookupOdds &a = L[(size_t) going[k]].odds, &b = books[k];
                want(L[(size_t) going[k]].lk_tried[0] == pool[k].first && L[(size_t) going[k]].lk_stood[0] == pool[k].second, "the counts by position have the first words of plain lookups alone");
                want(a.tried == b.tried && a.stood == b.stood && a.doubt_tried == b.doubt_tried && a.doubt_stood == b.doubt_stood && a.sure_tried == b.sure_tried && a.sure_stood == b.sure_stood,
                     "a lookup's first word stood or it did not, and its class learns that");
            }
            for (size_t k = 0; k < going.size(); ++k)
                if (!out[k].eos && (int) got[(size_t) going[k]].size() < 120) rules(L[(size_t) going[k]]);
            std::vector<int> still;
            for (size_t k = 0; k < going.size(); ++k) if (!out[k].eos && (int) got[(size_t) going[k]].size() < 120) still.push_back(going[k]);
            going = still;
        }
        for (int i = 0; i < lanes; ++i) {
            const std::vector<int>& c = L[(size_t) i].ctx, &g = got[(size_t) i];
            std::vector<int> model(c.begin(), c.end() - (long) g.size());
            for (int t : g) want(best(toy.row(toy.batch_together_main, model)) == t, "a greedy lane says the model's own word"), model.push_back(t);
            s.words.push_back(g);
        }
    }
    toy.blocks = nullptr;
    unsetenv("FNX_LOOKUP_AGREE"), unsetenv("FNX_LOOKUP_SUPPORT");
    s.one = one, s.taken = taken;
    return s;
}
void the_decoder() {
    long other = 0, looked[4] = {}, rare[2] = {};
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        const int lanes = 1 + (int) (seed % 4);
        const Said off = run(seed, lanes, nullptr, nullptr), zero = run(seed, lanes, "0", "0"), a = run(seed, lanes, "1", nullptr), b = run(seed, lanes, nullptr, "1"), c = run(seed, lanes, "1", "1");
        want(off.drafts == zero.drafts && off.rows == zero.rows, "switched off is not set");
        want(a.words == off.words && b.words == off.words && c.words == off.words, "the same words whatever is offered");
        other += (a.drafts != off.drafts) + (b.drafts != off.drafts) + (c.drafts != a.drafts) + (c.drafts != b.drafts);
        want(a.learnt > 0 && b.learnt > 0 && c.learnt > 0 && !off.learnt, "they learn");
        rare[0] += a.taken, rare[1] += b.one + c.one;
        looked[0] += off.looked, looked[1] += a.looked, looked[2] += b.looked, looked[3] += c.looked;
    }
    want(rare[0] > 100 && rare[1] > 100, "the drafter taken, doubtful matches: " + std::to_string(rare[0]) + ", " + std::to_string(rare[1]));
    want(other > 120, "the settings change what is offered: " + std::to_string(other) + " of 160");
    std::printf("windows with a lookup: %ld without, %ld agree, %ld support, %ld both\n", looked[0], looked[1], looked[2], looked[3]);
    bool threw = false;
    setenv("FNX_LOOKUP_AGREE", "1", 1);
    toy.hist.assign(1, {}), toy.read.assign(1, {});
    Engine e(no_model(), 100, 1);
    try { BatchDecoder dec(e, 3, 15, {EOS}, BatchDrafts::mtp); } catch (const std::runtime_error&) { threw = true; }
    want(threw, "without a block source the settings are refused");
    unsetenv("FNX_LOOKUP_AGREE");
}
}  // namespace

int main() {
    try {
        the_index();
        the_rules();
        the_decoder();
        std::printf("lookup_choice_test: ok (%ld checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lookup_choice_test: %s\n", e.what());
        return 1;
    }
}
