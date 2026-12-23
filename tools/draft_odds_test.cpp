// FNX_DRAFT_ODDS (src/draft_odds.hpp) behind the real BatchDecoder, on a made-up model whose chances are known (draft_stand_in.hpp): the log changes nothing in what is written, its
// numbers are the true ones, the mean of `best` is the share of drafts that did stand, and it refuses where it could not say anything.
#include "draft_stand_in.hpp"

#include "../src/draft_odds.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <unistd.h>

using namespace fnx;
namespace {
int checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error("draft_odds_test: " + what);
}
std::string file() { return "/tmp/draft_odds_test." + std::to_string(getpid()) + ".txt"; }
void set(const char* name, const char* value) { value ? setenv(name, value, 1) : unsetenv(name); }

Sampling sampling(float t, float top_p = 1, int top_k = 0, float min_p = 0) {
    Sampling s;
    s.temperature = t, s.top_p = top_p, s.top_k = top_k, s.min_p = min_p, s.pen_last_n = 0;
    return s;
}
// the lanes of a run: a plain one, one with every knob turned, a greedy one, a hot one
std::vector<Sampling> lanes() {
    std::vector<Sampling> s{sampling(1), sampling(0.7f, 0.9f, 12, 0.02f), sampling(0), sampling(1.4f, 1, 8)};
    s[1].pen_last_n = 16, s[1].pen_repeat = 1.2f, s[1].pen_freq = 0.1f, s[1].pen_present = 0.3f;
    return s;
}

struct Line {
    int lane, offered, kept;
    size_t tokens;
    double t, top_p;
    std::vector<std::vector<double>> places;
};
std::vector<Line> read_log(const std::string& path) {
    std::ifstream f(path);
    std::string l;
    std::vector<Line> out;
    while (std::getline(f, l)) {
        if (l.empty() || l[0] == '#') continue;
        std::istringstream in(l);
        std::string w;
        Line x;
        in >> w >> x.lane >> x.tokens >> x.t >> x.top_p >> x.offered >> x.kept;
        check(w == "w" && !in.fail(), "a line's head: " + l);
        while (in >> w) {
            check(w == "|", "a place's mark: " + l);
            std::vector<double> v(13);
            for (double& d : v) in >> d;
            check(!in.fail(), "a place's numbers: " + l);
            x.places.push_back(v);
        }
        out.push_back(x);
    }
    return out;
}

struct Seen {   // everything a run leaves behind
    std::vector<std::vector<int>> text;
    std::vector<std::mt19937_64> rng;
    std::vector<std::vector<int>> windows;
    int drafts = 0;
    long offered = 0, accepted = 0;
    bool operator==(const Seen& o) const { return text == o.text && rng == o.rng && windows == o.windows && drafts == o.drafts && offered == o.offered && accepted == o.accepted; }
};
// n windows of four lanes, together or in two groups on their way at once. before: the lanes as they go into a window
Seen run(int n, bool grouped, const std::function<void(const std::vector<BatchLane*>&)>& before = {}, const std::function<void()>& after = {}) {
    Model model("");
    Engine e(model, 1 << 17, 4);
    BatchDecoder dec(e, 5, 0, {99}, BatchDrafts::block);
    const auto s = lanes();
    std::vector<BatchLane> lane(4);
    Seen r;
    r.text.resize(4);
    for (int i = 0; i < 4; ++i) {
        e.use_lane(i), e.reset(), e.prefill({3 + i, 7}, 5);
        dec.join(lane[(size_t) i], i, s[(size_t) i], std::mt19937_64(100 + (uint64_t) i), {3 + i, 7, 5}, 1 << 20);
    }
    const std::vector<std::vector<int>> groups = grouped ? std::vector<std::vector<int>>{{0, 1}, {2, 3}} : std::vector<std::vector<int>>{{0, 1, 2, 3}};
    std::vector<BatchDecoder::Pending> on(groups.size());
    const auto of = [&](size_t g) { std::vector<BatchLane*> l; for (int i : groups[g]) l.push_back(&lane[(size_t) i]); return l; };
    const auto start = [&](size_t g) { auto l = of(g); BatchDecoder::fit(l); if (before) before(l); on[g] = dec.launch(l); };
    for (size_t g = 0; g < groups.size(); ++g) start(g);
    for (int k = 0; k < n; ++k) {
        const size_t g = (size_t) k % groups.size();
        dec.settle(on[g], std::vector<int>(groups[g].size(), 1 << 20), [&](int i, int t) { r.text[(size_t) groups[g][(size_t) i]].push_back(t); });
        if (after) after();
        start(g);
    }
    for (auto& l : lane) r.rng.push_back(l.rng), r.offered += l.offered, r.accepted += l.accepted;
    r.windows = toy::asked.windows, r.drafts = toy::asked.drafts;
    return r;
}

void nothing_changes() {
    for (bool grouped : {false, true}) {
        set("FNX_DRAFT_ODDS", nullptr);
        const Seen off = run(600, grouped);
        set("FNX_DRAFT_ODDS", file().c_str());
        const Seen on = run(600, grouped);
        check(off == on, grouped ? "the log changes what two groups write" : "the log changes what is written");
        check(off.text[0].size() > 300 && off.accepted > 100 && off.offered > off.accepted, "the run is not empty: " + std::to_string(off.text[0].size()) + " tokens, " + std::to_string(off.accepted) + " of " + std::to_string(off.offered) + " drafts");
        const auto log = read_log(file());
        check(!log.empty(), "a log was written");
        for (const Line& l : log) check(l.lane != 2 && l.offered == (int) l.places.size() && l.kept <= l.offered, "a greedy lane has no odds, a line has a place for each draft");
    }
}

// the chances of a lane's next token by the request's own rule, written out once more: penalties, top_k, top_p, min_p, temperature
std::vector<double> law(toy::Logits z, const Sampling& s, const std::vector<int>& before) {
    if (penalizes(s)) {
        std::map<int, int> n;
        for (size_t i = before.size() > (size_t) s.pen_last_n ? before.size() - (size_t) s.pen_last_n : 0; i < before.size(); ++i) ++n[before[i]];
        for (auto [t, c] : n) {
            float& l = z[(size_t) t];
            l = (l > 0 ? l / s.pen_repeat : l * s.pen_repeat) - (float) c * s.pen_freq - s.pen_present;
        }
    }
    const auto r = toy::ranked(z);
    size_t keep = s.top_k > 0 ? std::min((size_t) s.top_k, r.size()) : r.size();
    if (s.top_p < 1) {
        double all = 0, sum = 0;
        for (size_t i = 0; i < keep; ++i) all += std::exp((double) r[i].first - r[0].first);
        for (size_t i = 0; i < keep; ++i) if ((sum += std::exp((double) r[i].first - r[0].first) / all) >= (double) s.top_p) { keep = i + 1; break; }
    }
    std::vector<double> p(toy::V, 0.0);
    double sum = 0;
    for (size_t i = 0; i < keep; ++i) {
        if (i && r[i].first < r[0].first + std::log(s.min_p)) break;
        sum += p[(size_t) r[i].second] = std::exp(((double) r[i].first - r[0].first) / s.temperature);
    }
    for (double& x : p) x /= sum;
    return p;
}

void numbers() {
    set("FNX_DRAFT_ODDS", file().c_str());
    struct Expect { int lane = 0; size_t tokens = 0; std::vector<std::vector<double>> places = {}; };
    std::vector<Expect> want;
    std::vector<size_t> launched;   // the lines expected before each launch
    const auto s = lanes();
    run(1200, true, [&](const std::vector<BatchLane*>& ls) {
        launched.push_back(want.size());
        for (const BatchLane* l : ls) {
            if (l->s.temperature <= 0 || l->drafts.empty()) continue;
            Expect x{l->lane, l->ctx.size(), {}};
            std::vector<int> t = l->ctx;
            for (size_t j = 0; j < l->drafts.size(); ++j) {
                const auto [a, b] = toy::tail2(t);
                const auto p = law(toy::target(a, b), l->s, t), q = law(toy::drafter((int) j, a, b), sampling(l->s.temperature), t);   // (a draft is drawn at the request's temperature, without its other rules)
                const int d = l->drafts[j];
                std::vector<double> v{toy::overlap(toy::chances(toy::target(a, b)), toy::chances(toy::drafter((int) j, a, b))), p[(size_t) d], toy::overlap(p, q), q[(size_t) d], *std::max_element(p.begin(), p.end())};
                const auto shaped = [&](double warm, size_t most) {   // the drafter's best `most`, to the power 1 / warm
                    std::vector<std::pair<double, int>> o;
                    for (int i = 0; i < toy::V; ++i) if (q[(size_t) i] > 0) o.emplace_back(-q[(size_t) i], i);
                    std::sort(o.begin(), o.end());
                    std::vector<double> w(toy::V, 0.0);
                    double sum = 0;
                    for (size_t i = 0; i < std::min(most, o.size()); ++i) sum += w[(size_t) o[i].second] = std::pow(-o[i].first, 1 / warm);
                    for (double& x : w) x /= sum;
                    return std::make_pair(toy::overlap(p, w), o.size() > 1 ? p[(size_t) o[1].second] : 0.0);
                };
                for (double w : PlaceOdds::WARM) v.push_back(shaped(w, toy::V).first);
                v.push_back(shaped(1, 2).first), v.push_back(shaped(1, 4).first), v.push_back(shaped(1, toy::V).second);
                x.places.push_back(v);
                t.push_back(d);
            }
            want.push_back(x);
        }
    });
    const auto got = read_log(file());
    want.resize(launched.at(launched.size() - 2));   // (each group's last window was launched and never settled)
    check(got.size() == want.size() && got.size() > 400, "a line for each window of a sampled lane: " + std::to_string(got.size()) + " for " + std::to_string(want.size()));
    // (settled in the order they were launched)
    double off = 0;
    int shaped = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check(got[i].lane == want[i].lane && got[i].tokens == want[i].tokens && got[i].places.size() == want[i].places.size(), "a line belongs to its window");
        for (size_t j = 0; j < got[i].places.size(); ++j)
            for (size_t k = 0; k < 13; ++k) {
                off = std::max(off, std::abs(got[i].places[j][k] - want[i].places[j][k]));
                check(std::abs(got[i].places[j][k] - want[i].places[j][k]) < 2e-4, "number " + std::to_string(k) + " of place " + std::to_string(j) + " of lane " + std::to_string(got[i].lane) + ": " +
                                                                                       std::to_string(got[i].places[j][k]) + " for " + std::to_string(want[i].places[j][k]));
                ++shaped;
            }
    }
    std::printf("  %zu windows, %d numbers, the largest error %.1e (printed to 1e-4)\n", got.size(), shaped, off);
}

// what stood in fact, against the sum of `best` over the places that were reached
void share() {
    set("FNX_DRAFT_ODDS", file().c_str()), set("FNX_BLOCK_CONF", "0"), set("FNX_BATCH_FIXED", "5");
    run(40000, false);
    set("FNX_BLOCK_CONF", nullptr), set("FNX_BATCH_FIXED", nullptr);
    std::map<int, std::array<double, 4>> by;   // lane: places reached, stood, expected, its variance
    for (const Line& l : read_log(file())) {
        for (int j = 0; j < l.offered && j <= l.kept; ++j) {
            const double p = l.places[(size_t) j][1];
            auto& b = by[l.lane];
            b[0] += 1, b[1] += j < l.kept, b[2] += p, b[3] += p * (1 - p);
        }
    }
    for (const auto& [lane, b] : by) {
        const double z = (b[1] - b[2]) / std::sqrt(b[3]);
        std::printf("  lane %d: %.0f places reached, %.4f stood, %.4f expected, %+.1f standard errors\n", lane, b[0], b[1] / b[0], b[2] / b[0], z);
        check(b[0] > 40000 && std::abs(z) < 4, "the drafts stand as often as the log says");
    }
    check(by.size() == 3, "three sampled lanes");
}

void refusals() {
    Model model("");
    Engine e(model, 512, 1);
    const auto refused = [&](const char* path, BatchDrafts mode, const char* why) {
        set("FNX_DRAFT_ODDS", path);
        std::string said;
        try { BatchDecoder dec(e, 5, 0, {99}, mode); }
        catch (const std::runtime_error& x) { said = x.what(); }
        check(why ? said.find(why) != std::string::npos : said.empty(), std::string("said '") + said + "' for " + (why ? why : "nothing"));
    };
    refused(file().c_str(), BatchDrafts::block, nullptr);
    check(wants_candidates(), "a source hears of it");
    refused(nullptr, BatchDrafts::block, nullptr);
    refused("", BatchDrafts::lookup, nullptr);
    check(!wants_candidates(), "nobody asked");
    refused(file().c_str(), BatchDrafts::lookup, "block source");
    refused("/no/such/folder/x", BatchDrafts::block, "cannot write");
    set("FNX_DRAFT_ODDS", file().c_str());
    toy::best64 = false;
    bool threw = false;
    try { run(50, false); } catch (const std::logic_error&) { threw = true; }
    toy::best64 = true;
    check(threw, "drafts without their candidates are refused");
}
}  // namespace

int main() {
    try {
        for (const char* name : {"FNX_DRAFT_ODDS", "FNX_BLOCK_CONF", "FNX_BATCH_FIXED", "FNX_BATCH_TRACE"}) unsetenv(name);
        nothing_changes();
        numbers();
        share();
        refusals();
        std::remove(file().c_str());
        std::printf("draft_odds_test: %d checks PASS\n", checks);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
