// One draft more than planned (src/draft_extra.hpp, FNX_DRAFT_EXTRA), on the CPU. The choice, case by case; what a stream learns of its words under the cut; then the real decoder with two groups of windows in
// flight over the engine of batch_together_test and a block source: greedy lanes say the model's own words, each group's window has the rows it has without the setting and at most one more, and none where the
// other group is not on its way, where a lane has just ended, or where its pages end; the memory finds out how often such words are right, whether they are offered or not.
#define main batch_together_main
#include "batch_together_test.cpp"
#undef main   // (it renamed the toy's table of the model as well)

#include <deque>
#include <map>

namespace {
long checks = 0;
void want(bool ok, const std::string& what) { ++checks; check(ok, what); }

void the_choice() {
    const std::vector<double> a = {.9, .8, .6, .45}, b = {.7}, c = {.95, .9, .85, .8, .75};
    const auto lane = [](int id, bool block, int planned, const std::vector<double>* reach, double behind = -1, bool room = true) {
        ExtraLane l;
        l.id = id, l.block = block, l.planned = planned, l.offered = reach ? (int) reach->size() : 0, l.reach = reach, l.room = room, l.behind = behind;
        return l;
    };
    const auto is = [&](const Extra& e, int at, bool under, double r, const char* what) { want(e.lane == at && (at < 0 || (e.under == under && std::abs(e.reach - r) < 1e-9)), what); };
    const Beside wide{9, 2}, none{};
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 4, wide, 16), 0, false, .8, "the best word left out");
    is(choose_extra({lane(0, true, 3, &a), lane(1, true, 1, &b)}, 6, wide, 16), -1, false, 0, "one under .5 is not");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 2, &c)}, 5, wide, 16), 1, false, .85, "of two the better");
    is(choose_extra({lane(3, true, 1, &a), lane(1, true, 1, &a)}, 4, wide, 16), 1, false, .8, "of two alike the lower lane");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b, .69)}, 4, wide, 16), 0, false, .8, "a word left out goes before one under the cut");
    is(choose_extra({lane(0, false, 1, &a), lane(1, true, 1, &b, .39)}, 4, wide, 16), 1, true, .39, "a lookup's words are not offered; a word under the cut");
    is(choose_extra({lane(0, true, 4, &a), lane(1, true, 1, &b, .37)}, 5, wide, 16), -1, false, 0, "under .38");
    is(choose_extra({lane(0, true, 4, &a), lane(1, true, 1, &b, .47)}, 7, wide, 16), -1, false, 0, "with six rows and more .48");
    is(choose_extra({lane(0, true, 4, &a), lane(1, true, 1, &b, .48)}, 7, wide, 16), 1, true, .48, "... is enough");
    is(choose_extra({lane(0, false, 0, nullptr, .4), lane(1, true, 0, &b, .6)}, 2, wide, 16), 1, false, .7, "a word planned for nobody");
    is(choose_extra({lane(0, false, 0, nullptr, .4), lane(1, false, 1, &b)}, 3, wide, 16), 0, true, .4, "a lane that has nothing on offer");
    is(choose_extra({lane(0, true, 1, &a, -1, false), lane(1, true, 1, &b, .6, false)}, 4, wide, 16), -1, false, 0, "no room for another row");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 4, none, 16), -1, false, 0, "nothing beside it");
    is(choose_extra({lane(0, true, 1, &a)}, 2, Beside{9, 1}, 16), -1, false, 0, "two streams");
    is(choose_extra({lane(0, true, 1, &a)}, 2, Beside{1, 2}, 16), 0, false, .8, "three streams; five rows or fewer whatever is beside them");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 6, Beside{6, 2}, 16), -1, false, 0, "six rows and as many beside them");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 6, Beside{7, 2}, 16), 0, false, .8, "... and more");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 11, Beside{16, 2}, 16), -1, false, 0, "eleven rows");
    is(choose_extra({lane(0, true, 1, &a), lane(1, true, 1, &b)}, 4, wide, 4), -1, false, 0, "a full window");
    is(choose_extra({lane(0, true, 1, &b, std::nan("")), lane(1, true, 1, &b, .6)}, 4, wide, 16), 1, true, .6, "no number is no chance");
}

void the_memory() {
    ExtraOdds o;
    for (const bool later : {false, true}) want(std::abs(o.chance(.62, later) - .535) < 1e-9 && o.chance(.03, later) == 0 && std::abs(o.chance(1, later) - .885) < 1e-9, "it begins .09 under the confidence");
    double t = 12, s = 12 * .535;
    for (const double x : {1., 0., .25, 1.}) o.learn(.61, true, x), t = t * .98 + 1, s = s * .98 + x;
    want(std::abs(o.chance(.64, true) - s / t) < 1e-9 && std::abs(o.chance(.64, false) - .535) < 1e-9 && std::abs(o.chance(.66, true) - .585) < 1e-9 && std::abs(o.chance(.59, true) - .485) < 1e-9, "a bin and the block's first word by themselves");
    for (int i = 0; i < 500; ++i) o.learn(.61, true, i % 4 != 0);
    want(std::abs(o.chance(.61, true) - .75) < .03, "after a while what it has seen");
}

// `lanes` greedy lanes in `groups` groups, each lane's words the model's. sure: how often a word under the cut is the model's own; the block says .6 to .69 of it, and .75 to .99 of those before
struct Run {
    std::vector<std::vector<int>> words;
    std::vector<int> rows;                       // of each window
    long offered = 0, stood = 0;                 // words under the cut
    std::vector<ExtraOdds> under;
};
Run play(uint64_t seed, int lanes, int groups, bool on, double sure, int pages) {
    if (on) setenv("FNX_DRAFT_EXTRA", "1", 1); else unsetenv("FNX_DRAFT_EXTRA");
    toy.make(9, seed, 1.0f), toy.hist.assign((size_t) lanes, {}), toy.read.assign((size_t) lanes, {}), toy.fly.clear(), toy.flights = true;
    Engine e(no_model(), pages * KVP_POS - 1, lanes);
    BatchDecoder dec(e, 5, 0, {-1}, BatchDrafts::block);
    unsetenv("FNX_DRAFT_EXTRA");
    std::vector<BatchLane> L((size_t) lanes);
    Run out;
    std::map<int, std::pair<int, int>> weak;   // [lane]: its block's word under the cut and where that stands in the block
    toy.blocks = [&](const std::vector<int>& ids, const std::vector<int>& anchors) {
        std::vector<BlockDraft> all;
        for (size_t g = 0; g < ids.size(); ++g) {
            std::vector<int> c = L[(size_t) ids[g]].ctx;
            want(c.back() == anchors[g], "the drafter goes on from the lane's last word");
            uint64_t h = seed * 7919 + c.size() * 104729 + (uint64_t) ids[g];
            const auto draw = [&] { h = h * 6364136223846793005ull + 1442695040888963407ull; return double(h >> 33) / double(1ull << 31); };
            const int cut = int(draw() * 6);   // so many words before the first one under the cut
            BlockDraft b;
            for (int j = 0; j < 5; ++j) {
                const int own = best(toy.row(toy.batch_together_main, c));
                const bool right = draw() < (j == cut ? sure : .93);
                c.push_back(right ? own : 1 + own % 8);
                b.push_back({c.back(), j == cut ? .6f + .09f * float(draw()) : .75f + .24f * float(draw()), {}});
            }
            weak[ids[g]] = {cut < 5 ? b[(size_t) cut].token : -1, cut};
            all.push_back(b);
        }
        return all;
    };
    std::mt19937_64 r(seed);
    std::vector<std::vector<int>> group((size_t) groups);
    for (int i = 0; i < lanes; ++i) {
        std::vector<int> q;
        for (int k = 0; k < 30; ++k) q.push_back(1 + (int) (r() % 8));
        toy.hist[(size_t) i].assign(q.begin(), q.end() - 1), e.use_lane(i);
        toy.lanes = {i}, toy.counts = {1}, toy.win = {toy.hist[(size_t) i]}, e.commit_rows({1});
        L[(size_t) i].start(i, Sampling{0.f}, std::mt19937_64(1), q);
        group[(size_t) (i * groups / lanes)].push_back(i);
    }
    std::vector<int> left((size_t) lanes);
    for (int i = 0; i < lanes; ++i) left[(size_t) i] = pages > 2 ? 500 + 40 * i : 352;   // (they end one after another)
    struct Fly { size_t g; std::vector<int> lanes, limit; BatchDecoder::Pending p; };
    std::deque<Fly> fly;
    const auto launch = [&](size_t g) {
        Fly f;
        f.g = g;
        std::vector<BatchLane*> ls;
        for (int l : group[g]) if (left[(size_t) l] > 0) f.lanes.push_back(l), f.limit.push_back(left[(size_t) l]), ls.push_back(&L[(size_t) l]);
        if (ls.empty()) return;
        dec.fit(ls, f.limit);
        int n = 0;
        for (const BatchLane* x : ls) {
            n += x->rows();
            const auto& [word, at] = weak[x->lane];
            if ((int) x->drafts.size() > at && word >= 0) {
                ++out.offered;
                want(e.lane_pos(x->lane) + x->rows() < e.lane_pages(x->lane) * KVP_POS, "no word under the cut past the lane's pages");
            }
        }
        out.rows.push_back(n);
        f.p = dec.launch(ls, f.limit), fly.push_back(std::move(f));
    };
    for (size_t g = 0; g < group.size(); ++g) launch(g);
    while (!fly.empty()) {
        Fly f = std::move(fly.front());
        fly.pop_front();
        std::vector<size_t> had;
        std::vector<int> drafts;
        for (int l : f.lanes) had.push_back(L[(size_t) l].ctx.size());
        const auto offered = weak;
        for (size_t i = 0; i < f.lanes.size(); ++i) drafts.push_back(f.p.counts[i] - 1);
        const auto got = dec.settle(f.p, f.limit, [&](int i, int) { --left[(size_t) f.lanes[(size_t) i]]; }, fly.empty() ? Beside{} : Beside{(int) fly.front().p.rows.size(), (int) fly.front().p.lanes.size()});
        for (size_t i = 0; i < f.lanes.size(); ++i) {
            const auto& [word, at] = offered.at(f.lanes[i]);
            if (drafts[i] > at && word >= 0) out.stood += got[i].n - 1 > at;
        }
        launch(f.g);
    }
    for (int i = 0; i < lanes; ++i) {
        const auto& c = L[(size_t) i].ctx;
        std::vector<int> model(c.begin(), c.begin() + 30);
        while (model.size() < c.size()) model.push_back(best(toy.row(toy.batch_together_main, model)));
        want(model == c, "a greedy lane says the model's own words");
        out.words.push_back(c), out.under.push_back(L[(size_t) i].under);
    }
    toy.blocks = nullptr, toy.flights = false;
    return out;
}

void the_decoder() {
    long good = 0, good_stood = 0, bad = 0, plain = 0, without = 0;
    double found[3] = {};
    for (uint64_t seed = 1; seed <= 24; ++seed) {
        const int lanes = 3 + (int) (seed % 4);
        const Run off = play(seed, lanes, 2, false, .9, 12), on = play(seed, lanes, 2, true, .9, 12), poor = play(seed, lanes, 2, true, .05, 12), alone = play(seed, lanes, 1, true, .9, 12), one = play(seed, lanes, 1, false, .9, 12);
        want(on.words == off.words && alone.words == off.words, "the same words");
        want(poor.words == off.words, "the same words whatever the block says");
        want(off.offered == 0 && alone.offered == 0 && alone.rows == one.rows, "without a window beside it nothing is offered under the cut, and every window is as ever");
        good += on.offered, good_stood += on.stood, bad += poor.offered, plain += (long) on.rows.size();
        without += (long) off.rows.size();
        for (int i = 0; i < lanes; ++i) {
            const double a = on.under[(size_t) i].chance(.62, true), b = poor.under[(size_t) i].chance(.62, true);
            want(a > .68 && b < .3, "each lane finds out how often such words are right, offered or not: " + std::to_string(a) + ", " + std::to_string(b));
            found[0] += a, found[1] += b, ++found[2];
        }
        // two lanes: never
        const Run two = play(seed, 2, 2, true, .9, 12), was = play(seed, 2, 2, false, .9, 12);
        want(two.rows == was.rows && two.offered == 0, "two streams are as ever");
    }
    want(good > 300 && good_stood > good * 7 / 10, "words under the cut are offered, and most stand where most are right: " + std::to_string(good_stood) + " of " + std::to_string(good));
    want(plain < without, "fewer windows than without: " + std::to_string(plain) + ", " + std::to_string(without));
    want(double(bad) < 10 * found[2] && 3 * bad < good, "where they are never right the offers end after a few: " + std::to_string(bad) + " in " + std::to_string((int) found[2]) + " streams, not " + std::to_string(good));
    want(std::abs(found[0] / found[2] - .84) < .06 && found[1] / found[2] < .15, "in the mean nine in ten and one in twenty, or nearly: " + std::to_string(found[0] / found[2]) + ", " + std::to_string(found[1] / found[2]));
    for (uint64_t seed = 1; seed <= 30; ++seed) play(seed, 4, 2, true, .9, 2);   // (they end where their pages do)
    std::printf("%ld windows of two groups, %ld words under the cut offered, %ld of them stood\n", plain, good, good_stood);
    bool threw = false;
    setenv("FNX_DRAFT_EXTRA", "1", 1);
    toy.hist.assign(1, {}), toy.read.assign(1, {});
    Engine e(no_model(), 100, 1);
    try { BatchDecoder dec(e, 3, 15, {EOS}, BatchDrafts::lookup); } catch (const std::runtime_error&) { threw = true; }
    want(threw, "without a block source the setting is refused");
    unsetenv("FNX_DRAFT_EXTRA");
}
}  // namespace

int main() {
    try {
        the_choice();
        the_memory();
        the_decoder();
        std::printf("draft_extra_test: ok (%ld checks)\n", checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "draft_extra_test: %s\n", e.what());
        return 1;
    }
}
