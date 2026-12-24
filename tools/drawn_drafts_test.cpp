// Drawn drafts (FNX_DS41_DRAW: src/ds41_draw.hpp, src/drawn_drafts.hpp, the block drafts of src/batch.cpp and src/session.cpp), without cards.
//
//   the random numbers    against the published ones
//   one draw              its law on a row of 800 tokens, 200,000 draws at each of three temperatures, chi-square
//   the rules             which source, how many places, what is cut to fit the window: the law of what one, two and three lanes write is worked out from every possible draw and
//                         held against the model's own, to 1e-12. Rules that look at the token they decide on are run beside them and have to be caught
//   the decoder           5 million tokens out of the real BatchDecoder and 1.5 million out of the real Session, each with its own known chances
//   the log               FNX_DRAFT_ODDS beside drawn drafts
//   the first window      with drafts, and with rows of the prompt before them where the engine has such windows
//   what stays            greedy lanes, and every lane with the switch off, write what they write without it, and a seed gives the same text twice
//
// drawn_drafts_test [PART]: one of them alone; --parts: their names
#include "draft_stand_in.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

using namespace fnx;
namespace {
int checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) throw std::runtime_error("drawn_drafts_test: " + what);
}
void set(const char* name, const char* value) { value ? setenv(name, value, 1) : unsetenv(name); }
double chi_z(double x2, double df) { return (x2 - df) / std::sqrt(2 * df); }   // (df in the hundreds and more: near enough normal)

void known_numbers() {   // Random123's known answers for philox4x32, 10 rounds
    const auto is = [](ds41::Four f, std::array<uint32_t, 4> want) { return std::equal(want.begin(), want.end(), f.x); };
    check(is(ds41::philox(0, 0, 0, 0, 0, 0), {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}), "philox of zeros");
    check(is(ds41::philox(~0u, ~0u, ~0u, ~0u, ~0u, ~0u), {0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}), "philox of ones");
    check(is(ds41::philox(0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0), {0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}), "philox of pi");
}

void one_draw() {
    constexpr int N = 800, DRAWS = 200000;
    std::mt19937_64 rng(4);
    std::normal_distribution<float> normal(0, 3);
    std::vector<float> z(N);
    for (float& x : z) x = normal(rng) + 20;
    for (const float t : {0.6f, 1.f, 1.5f}) {
        const float heat = 1 / t;
        // a float's steps at the largest exponent here, twice (1 / t and its product with the logit), and as much again for the sums
        const double steps = 4 * heat * *std::max_element(z.begin(), z.end()) * std::ldexp(1., -24);
        std::vector<ds41::Mass> pieces(7);
        for (int v = 0; v < N; ++v) pieces[(size_t) v % 7].top = std::max(pieces[(size_t) v % 7].top, heat * z[(size_t) v]);
        for (int v = 0; v < N; ++v) pieces[(size_t) v % 7].sum += std::exp(heat * z[(size_t) v] - pieces[(size_t) v % 7].top);
        const double mass = ds41::log_mass(pieces.data(), 7);
        const std::vector<double> p = toy::chances(z, t);
        double sum = 0;
        for (int v = 0; v < N; ++v) sum += ds41::chance(z[(size_t) v], heat, mass), check(std::abs(ds41::chance(z[(size_t) v], heat, mass) / p[(size_t) v] - 1) < steps, "a token's chance");
        check(std::abs(sum - 1) < steps, "the chances of a row");
        std::vector<int> n(N, 0);
        for (int k = 0; k < DRAWS; ++k) {
            const uint64_t key = rng();
            const uint32_t two[2] = {(uint32_t) key, (uint32_t) (key >> 32)};
            int win = -1;
            float top = -HUGE_VALF;
            for (int v = 0; v < N; v += 4) {
                const ds41::Four f = ds41::draw_numbers(two, k % 5, (uint32_t) v >> 2);
                for (int i = 0; i < 4; ++i) if (const float r = ds41::race(z[(size_t) (v + i)], heat, f.x[i]); r > top) top = r, win = v + i;
            }
            ++n[(size_t) win];
        }
        double x2 = 0, df = -1, rest = 0, rest_n = 0;
        for (int v = 0; v < N; ++v) {
            const double e = p[(size_t) v] * DRAWS;
            if (e < 10) { rest += e, rest_n += n[(size_t) v]; continue; }
            x2 += (n[(size_t) v] - e) * (n[(size_t) v] - e) / e, ++df;
        }
        if (rest > 10) x2 += (rest_n - rest) * (rest_n - rest) / rest, ++df;
        std::printf("  a row at temperature %.1f: %d draws, chi-square %.0f for %.0f degrees of freedom, %+.1f\n", t, DRAWS, x2, df, chi_z(x2, df));
        check(df > 40 && std::abs(chi_z(x2, df)) < 4.5, "the law of a draw");
    }
}

// ---------------------------------------------------------------- the rules, by every possible draw
using Text = std::vector<int>;
struct Made {   // a lane's made-up model over v tokens: p and q behind every text of up to `deep` tokens
    int v;
    std::map<Text, std::vector<double>> p, q;
    double chance(const Text& t) const { return toy::overlap(p.at(t), q.at(t)); }   // what the source would state for the place behind t
};
Made made(std::mt19937_64& rng, int v, int deep) {
    std::normal_distribution<double> n(0, 1);
    const double sure = 1.3, blur = 0.4 + 2.6 * std::uniform_real_distribution<double>()(rng);
    Made m{v, {}, {}};
    std::vector<Text> level{{}};
    for (int d = 0; d <= deep; ++d) {
        std::vector<Text> next;
        for (const Text& t : level) {
            toy::Logits a, b;
            for (int i = 0; i < v; ++i) a.push_back((float) (sure * n(rng))), b.push_back(a.back() + (float) (blur * n(rng)));
            m.p[t] = toy::chances(a), m.q[t] = toy::chances(b);
            for (int i = 0; i < v; ++i) next.push_back(t), next.back().push_back(i);
        }
        level = next;
    }
    return m;
}
std::vector<Text> texts(int v, int n) {
    std::vector<Text> out{{}};
    for (int i = 0; i < n; ++i) {
        std::vector<Text> next;
        for (const Text& t : out) for (int x = 0; x < v; ++x) next.push_back(t), next.back().push_back(x);
        out = next;
    }
    return out;
}
double own(const Made& m, const Text& t) {   // the model's own chance to write t
    double w = 1;
    for (size_t i = 0; i < t.size(); ++i) w *= m.p.at(Text(t.begin(), t.begin() + (long) i))[(size_t) t[i]];
    return w;
}
// the law of the first `n` tokens a lane writes when its window offers the first d of `block`: min(1, p / q), max(0, p - q), then the model by itself. certain: point masses
std::vector<double> window_law(const Made& m, const Text& block, int d, bool certain, const std::vector<Text>& all, int n) {
    std::vector<double> out(all.size(), 0.0);
    const auto rest = [&](const Text& head, double w) {
        for (size_t k = 0; k < all.size(); ++k) {
            if (!std::equal(head.begin(), head.begin() + (long) std::min(head.size(), (size_t) n), all[k].begin())) continue;
            double x = w;
            for (int i = (int) head.size(); i < n; ++i) x *= m.p.at(Text(all[k].begin(), all[k].begin() + i))[(size_t) all[k][(size_t) i]];
            out[k] += x;
        }
    };
    double w = 1;
    for (int i = 0; i < d; ++i) {
        const Text head(block.begin(), block.begin() + i);
        const auto& p = m.p.at(head);
        std::vector<double> q = m.q.at(head);
        if (certain) for (int t = 0; t < m.v; ++t) q[(size_t) t] = t == block[(size_t) i];
        const double stands = std::min(1.0, p[(size_t) block[(size_t) i]] / q[(size_t) block[(size_t) i]]);
        double left = 0;
        for (int t = 0; t < m.v; ++t) left += std::max(0.0, p[(size_t) t] - q[(size_t) t]);
        for (int t = 0; t < m.v && stands < 1; ++t) {
            Text h = head;
            h.push_back(t);
            const double r = left > 1e-15 ? std::max(0.0, p[(size_t) t] - q[(size_t) t]) / left : p[(size_t) t];
            if (r > 0) rest(h, w * (1 - stands) * r);
        }
        w *= stands;
    }
    rest(Text(block.begin(), block.begin() + d), w);
    return out;
}

enum Rule { OURS, CUT_TWICE, WHOLE_BLOCK, UNEVEN, IN_PROPORTION, LIKELIEST_THEN_CUT };
// what the lanes offer: the source (true: the drafter's block, else the lookup's certain tokens) and the places, from the blocks drawn
struct Offer { bool drawn; int d; };
std::vector<Offer> offers(Rule rule, const std::vector<Made>& m, const std::vector<Text>& block, int K, int rows, double least, double look) {
    std::vector<std::vector<double>> reach;
    std::vector<bool> drawn;
    for (size_t l = 0; l < m.size(); ++l) {
        std::vector<double> c;
        for (int i = 0; i < K; ++i) c.push_back(m[l].chance(Text(block[l].begin(), block[l].begin() + i)));
        double whole = 0;
        for (double r : drawn_reach(c, least, K)) whole += r;
        drawn.push_back(rule == WHOLE_BLOCK ? whole >= look : drawn_expected(c[0], least, K) >= look);
        reach.push_back(drawn.back() ? drawn_reach(c, least, K) : std::vector<double>{});
        if (rule == UNEVEN && drawn.back()) {   // the best rate over the whole block, where the third row is free
            constexpr double price[] = {21.4, 31.1, 31.0, 36.8};
            double sum = 1, p = 1, top = 1 / price[0];
            size_t best = 0;
            for (int i = 0; i < std::min(K, 3); ++i) if (sum += p *= c[(size_t) i]; sum / price[i + 1] > top) top = sum / price[i + 1], best = (size_t) i + 1;
            reach.back().assign(best, 1.0);
        }
    }
    std::vector<int> take;
    for (const auto& r : reach) take.push_back((int) r.size());
    struct Lane { int& places; int rows() const { return 1 + places; } void cut(int rows) { places = rows - 1; } };
    const auto cut = [&](size_t n, int to) {   // the decoder's own cut (BatchDecoder::fit), for the first n lanes; to: places, beside each lane's first row
        std::vector<Lane> all;
        std::vector<Lane*> lanes;
        for (size_t l = 0; l < n; ++l) all.push_back({take[l]});
        for (Lane& l : all) lanes.push_back(&l);
        cut_to_window(lanes, to + (int) n);
    };
    if (rule == IN_PROPORTION) {   // the rows by what each lane asks for
        if (const int all = std::accumulate(take.begin(), take.end(), 0); all > rows) for (int& t : take) t = t * rows / all;
    } else if (rule == CUT_TWICE) {   // a lane joins two that had a window for themselves
        cut(take.size() - 1, rows - 1);
    } else if (rule == LIKELIEST_THEN_CUT) {   // the same, but the two had shared it by their chances
        std::vector<int> got(take.size(), 0);
        got.back() = take.back();
        for (int left = rows - 1; left > 0; --left) {
            int best = -1;
            for (size_t l = 0; l + 1 < take.size(); ++l) if (got[l] < take[l] && (best < 0 || reach[l][(size_t) got[l]] > reach[(size_t) best][(size_t) got[(size_t) best]])) best = (int) l;
            if (best < 0) break;
            ++got[(size_t) best];
        }
        take = got;
    }
    cut(take.size(), rows);
    std::vector<Offer> o;
    for (size_t l = 0; l < m.size(); ++l) o.push_back({(bool) drawn[l], drawn[l] ? take[l] : 1});
    return o;
}
// the distance between the lanes' joint law and the model's own (total variation), and whether a lane's offer ever hung on a token it decided on
std::pair<double, bool> distance(Rule rule, uint64_t seed, int lanes, int v, int K, int rows) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u;
    const int n = K;   // the law of as many tokens as a window can draft
    std::vector<Made> m;
    for (int l = 0; l < lanes; ++l) m.push_back(made(rng, v, K));
    const double least = (lanes > 1 ? 0.05 : 0.25) + (lanes > 1 ? 0.3 : 0.4) * u(rng), look = (rule == OURS && lanes == 1) || rule == WHOLE_BLOCK ? 0.3 + 0.9 * u(rng) : -1;   // (several lanes: long offers, so that there is something to cut)
    const Text lookup{0, 1 % v, 0, 1 % v};   // what a lookup would offer: known before any draw
    const std::vector<Text> blocks = texts(v, K), all = texts(v, n);
    size_t many = 1, outcomes = 1;
    for (int l = 0; l < lanes; ++l) many *= blocks.size(), outcomes *= all.size();
    std::vector<double> law(outcomes, 0.0);
    std::map<std::pair<int, Text>, std::set<bool>> seen;   // (lane, the tokens before a place, the other lanes' blocks): whether that place was offered
    bool looks = false;
    for (size_t k = 0; k < many; ++k) {
        std::vector<Text> b;
        double w = 1;
        for (size_t l = 0, x = k; l < (size_t) lanes; ++l, x /= blocks.size()) {
            b.push_back(blocks[x % blocks.size()]);
            for (int i = 0; i < K; ++i) w *= m[l].q.at(Text(b[l].begin(), b[l].begin() + i))[(size_t) b[l][(size_t) i]];
        }
        const auto o = offers(rule, m, b, K, rows, least, look);
        std::vector<std::vector<double>> each;
        for (size_t l = 0; l < (size_t) lanes; ++l) {
            each.push_back(window_law(m[l], o[l].drawn ? b[l] : lookup, o[l].d, !o[l].drawn, all, n));
            for (int i = 0; i < K; ++i) {
                Text key(b[l].begin(), b[l].begin() + i);
                key.push_back(-1);
                for (size_t r = 0; r < (size_t) lanes; ++r) if (r != l) key.insert(key.end(), b[r].begin(), b[r].end());
                key.push_back(i);
                auto& s = seen[{(int) l, key}];
                s.insert(o[l].drawn && o[l].d > i), looks = looks || s.size() > 1;
            }
        }
        for (size_t j = 0; j < outcomes; ++j) {
            double x = w;
            for (size_t l = 0, y = j; l < (size_t) lanes; ++l, y /= all.size()) x *= each[l][y % all.size()];
            law[j] += x;
        }
    }
    double off = 0, sum = 0;
    for (size_t j = 0; j < outcomes; ++j) {
        double x = 1;
        for (size_t l = 0, y = j; l < (size_t) lanes; ++l, y /= all.size()) x *= own(m[l], all[y % all.size()]);
        off += std::abs(law[j] - x) / 2, sum += law[j];
    }
    check(std::abs(sum - 1) < 1e-9, "a law sums to one");
    return {off, looks};
}
void rules() {
    struct Case { Rule rule; const char* name; int lanes, v, K, rows, models; bool exact; };
    for (const Case& c : {Case{OURS, "ours, one lane", 1, 4, 3, 3, 400, true}, {OURS, "ours, two lanes, 2 places for them", 2, 3, 2, 2, 250, true}, {OURS, "ours, two lanes, 3 places each, 4 in all", 2, 2, 3, 4, 250, true},
                          {OURS, "ours, three lanes, 5 places", 3, 2, 3, 5, 60, true}, {CUT_TWICE, "ours, a third lane joins two already cut", 3, 2, 3, 5, 60, true},
                          {WHOLE_BLOCK, "the source chosen by the whole block", 1, 4, 3, 3, 400, false}, {UNEVEN, "the length by the best rate, one row free", 1, 4, 3, 3, 400, false},
                          {IN_PROPORTION, "the rows by what each lane asks for", 2, 2, 3, 4, 250, false}, {LIKELIEST_THEN_CUT, "a third joins two that shared by chances", 3, 2, 3, 5, 60, false}}) {
        double worst = 0, mean = 0;
        int looked = 0;
        for (int k = 0; k < c.models; ++k) {
            const auto [off, looks] = distance(c.rule, 1000 + (uint64_t) k, c.lanes, c.v, c.K, c.rows);
            worst = std::max(worst, off), mean += off / c.models, looked += looks;
        }
        std::printf("  %-48s %d models: off by %.1e at most, %.1e on average; an offer hung on its own token in %d\n", c.name, c.models, worst, mean, looked);
        if (c.exact) check(worst < 1e-12 && !looked, std::string("not the model's law: ") + c.name);
        else check(worst > 1e-6 && looked, std::string("a wrong rule is not caught: ") + c.name);
    }
}

// ---------------------------------------------------------------- the decoder and the session, by many tokens
Sampling sampling(float t, float top_p = 1, int top_k = 0, float min_p = 0) {
    Sampling s;
    s.temperature = t, s.top_p = top_p, s.top_k = top_k, s.min_p = min_p, s.pen_last_n = 0;
    return s;
}
// What a lane has written, token for token against its own chances. Sums whose expectation is known whatever came before, so that each is a number of standard errors
struct Judge {
    Sampling s;
    std::vector<double> mean = std::vector<double>(4, 0.0), var = std::vector<double>(4, 0.0);   // the best token, the second, a token's surprise, the drafter's best
    std::map<std::pair<int, int>, std::vector<double>> want = {}, got = {};   // plain lanes: by the two tokens before
    long tokens = 0;
    void see(const Text& before, int token) {
        const auto [a, b] = toy::tail2(before);
        toy::Logits z = toy::target(a, b);
        if (penalizes(s)) {
            const Engine::Penalties::Row r = penalty_row(before, s);
            for (auto [t, n] : r.counts) { float& l = z[(size_t) t]; l = (l <= 0.f ? l * r.repeat : l / r.repeat) - (float) n * r.freq - r.present; }
        }
        auto cand = toy::ranked(z);
        cand.resize(std::min(cand.size(), toy::candidates));
        const Dist d = s.temperature > 0 ? make_dist(cand, s) : Dist{{cand[0].second}, {1.0}};
        const int second = d.ids.size() > 1 ? d.ids[1] : -1, drafters = toy::best(toy::drafter(0, a, b));
        double h = 0, h2 = 0;
        for (double p : d.p) h -= p * std::log(p), h2 += p * std::log(p) * std::log(p);
        const double chance[] = {d.p[0], second < 0 ? 0 : d.p[1], h, d.prob(drafters)};
        const double p = d.prob(token);
        check(p > 0, "a token the request's own rule leaves out");
        const double seen[] = {token == d.ids[0] ? 1. : 0., token == second ? 1. : 0., -std::log(p), token == drafters ? 1. : 0.};
        for (int i = 0; i < 4; ++i) mean[(size_t) i] += seen[i] - chance[i], var[(size_t) i] += i == 2 ? h2 - h * h : chance[i] * (1 - chance[i]);
        if (!penalizes(s) && s.top_p >= 1 && s.top_k == 0 && s.min_p == 0) {
            auto &w = want[{a, b}], &g = got[{a, b}];
            w.resize((size_t) toy::V), g.resize((size_t) toy::V);
            for (size_t i = 0; i < d.ids.size(); ++i) w[(size_t) d.ids[i]] += d.p[i];
            ++g[(size_t) token];
        }
        ++tokens;
    }
    void verdict(const std::string& who) const {
        double worst = 0;
        for (int i = 0; i < 4; ++i) if (var[(size_t) i] > 0) worst = std::max(worst, std::abs(mean[(size_t) i]) / std::sqrt(var[(size_t) i]));
        double x2 = 0, df = 0;
        for (const auto& [k, w] : want) {
            int cells = 0;
            for (size_t v = 0; v < w.size(); ++v) if (w[v] >= 10) x2 += (got.at(k)[v] - w[v]) * (got.at(k)[v] - w[v]) / w[v], ++cells;
            df += std::max(0, cells - 1);
        }
        // (what it would have shown: 4.5 standard errors of the best token's share)
        std::printf("  %-34s %8ld tokens: the four sums within %.1f standard errors%s; a shift of %.2f points in the best token's share would show\n", who.c_str(), tokens, worst,
                    df > 0 ? (", chi-square " + std::to_string((long) x2) + " for " + std::to_string((long) df)).c_str() : "", 100 * 4.5 * std::sqrt(var[0]) / (double) tokens);
        check(worst < 4.5, who + ": not the model's law");
        if (df > 0) check(std::abs(chi_z(x2, df)) < 5, who + ": not the model's law, by the tokens before");
    }
};
std::vector<Sampling> requests() {
    std::vector<Sampling> s{sampling(1), sampling(0.7f), sampling(1.4f), sampling(1, 0.9f, 6, 0.02f), sampling(0)};
    s[3].pen_last_n = 12, s[3].pen_repeat = 1.15f, s[3].pen_freq = 0.05f, s[3].pen_present = 0.2f;
    return s;
}
struct Ran {
    std::vector<Text> text;
    long offered = 0, accepted = 0, windows = 0, full = 0, drawn = 0, looked = 0, behind = 0;   // drawn, looked: a sampled lane's drafts, from the drafter or a lookup; behind: drawn ones with a lookup's behind them
    bool operator==(const Ran& o) const { return text == o.text && offered == o.offered && accepted == o.accepted && windows == o.windows; }
};
size_t stays = 500;   // of a judged text, for the lookups
// tokens of each request out of the real BatchDecoder, the lanes in groups as given; lookups: how many of them at most
Ran batch(const std::vector<Sampling>& s, const std::vector<std::vector<int>>& groups, long tokens, int lookups, uint64_t seed, std::vector<Judge>* judges = nullptr) {
    Model model("");
    const int n = (int) s.size();
    Engine e(model, 1 << 30, n);
    BatchDecoder dec(e, 5, lookups, {99}, BatchDrafts::block);
    std::vector<BatchLane> lane((size_t) n);
    Ran r;
    r.text.resize((size_t) n);
    for (int i = 0; i < n; ++i) {
        r.text[(size_t) i] = {1 + i % 3, 2};
        e.use_lane(i), e.reset(), e.prefill({1 + i % 3}, 2);
        dec.join(lane[(size_t) i], i, s[(size_t) i], std::mt19937_64(seed * 1000 + (uint64_t) i), r.text[(size_t) i], 1 << 30);
    }
    std::vector<BatchDecoder::Pending> on(groups.size());
    const auto start = [&](size_t g) {
        std::vector<BatchLane*> l;
        int rows = 0;
        for (int i : groups[g]) {
            l.push_back(&lane[(size_t) i]), rows += l.back()->rows(), r.drawn += !l.back()->qs.empty() && l.back()->qs[0].from;
            r.looked += !l.back()->drafts.empty() && !l.back()->block && s[(size_t) i].temperature > 0;
            r.behind += !l.back()->qs.empty() && l.back()->qs[0].from && !l.back()->qs.back().from;
        }
        r.full += rows > MAXT, ++r.windows;
        BatchDecoder::fit(l);   // (as whoever launches does)
        on[g] = dec.launch(l);
    };
    for (size_t g = 0; g < groups.size(); ++g) start(g);
    for (long made = 0, k = 0; made < tokens; ++k) {
        const size_t g = (size_t) k % groups.size();
        dec.settle(on[g], std::vector<int>(groups[g].size(), 1 << 30), [&](int i, int t) {
            Text& x = r.text[(size_t) groups[g][(size_t) i]];
            if (judges) (*judges)[(size_t) groups[g][(size_t) i]].see(x, t);
            x.push_back(t), ++made;
            if (judges && x.size() > 4096) x.erase(x.begin(), x.end() - 64);   // (judged: only what a later token's chances hang on)
        });
        for (int i : groups[g])   // (judged: the texts would grow to millions of tokens; with lookups enough of one stays to find something in)
            if (auto& c = lane[(size_t) i].ctx; judges && c.size() > (lookups ? 3 * stays : 60000u)) c.erase(c.begin(), c.end() - (lookups ? (long) stays : 100));
        start(g);
    }
    for (auto& l : lane) r.offered += l.offered, r.accepted += l.accepted;
    return r;
}
// the lanes of requests(), in the groups given; lookups: how long they may be; reach: FNX_BLOCK_REACH, null: as it is; blur: how far the drafter is from the model
void several(const char* who, const std::vector<std::vector<int>>& groups, long tokens, int lookups = 0, const char* reach = nullptr, double blur = toy::blur, bool behind = false) {
    const double was = toy::blur;
    toy::V = 8, toy::blur = blur;
    set("FNX_DS41_DRAW", "1"), set("FNX_BLOCK_REACH", reach);
    const auto s = requests();
    std::vector<Judge> j;
    for (const Sampling& x : s) j.push_back({x});
    const Ran r = batch(s, groups, tokens, lookups, 7, &j);
    set("FNX_DS41_DRAW", nullptr), set("FNX_BLOCK_REACH", nullptr);
    toy::V = 24, toy::blur = was;
    std::printf("  %s: %.2f drafts a lane and window, %.0f%% of them kept, %.0f%% of the windows cut to fit; a sampled lane drew in %ld and took a lookup in %ld\n", who,
                (double) r.offered / (double) (r.windows * (long) s.size() / (long) groups.size()), 100. * (double) r.accepted / (double) r.offered, 100. * (double) r.full / (double) r.windows, r.drawn, r.looked);
    check(r.drawn > 1000 && r.accepted > 1000 && r.offered > r.accepted, "drafts were drawn, kept and lost");
    if (behind) std::printf("    a lookup's words behind drawn ones in %ld windows of a lane\n", r.behind);
    check(behind ? r.behind > 10000 : !r.behind, "a lookup went on behind drawn drafts");
    if (!behind) check(lookups ? r.looked * 20 > r.drawn : !r.looked, "sampled lanes took lookups too");
    if (groups.size() == 1) check(r.full > 1000, "the lanes asked for more rows than a window has");
    const char* name[] = {"plain", "temperature 0.7", "temperature 1.4", "every knob turned"};
    for (int i = 0; i < 4; ++i) j[(size_t) i].verdict(name[i]);
    check(j[4].tokens > 1000 && j[4].mean[0] == 0, "the greedy lane takes the best token");
}
void window() { several("five lanes in one window", {{0, 1, 2, 3, 4}}, 2000000); }
void groups() { several("two groups on their way at once", {{0, 1, 4}, {2, 3}}, 1500000); }
void lookups() { several("lookups to choose from", {{0, 1}, {2, 3, 4}}, 1500000, 15, "0.25", 3); }   // (a drafter poor enough for a lookup to be worth it now and then)
void behind() {   // FNX_BLOCK_LOOKUP: fixed words behind the drawn ones, in rows that hang on what was drawn; and lanes in one window that ask for more rows than it has
    set("FNX_BLOCK_LOOKUP", "8");
    stays = 8000;   // (a match of eight tokens takes a longer text)
    several("a lookup behind drawn blocks", {{0, 1}, {2, 3, 4}}, 1500000, 15, "0.25", 0.5, true);
    stays = 500;
    set("FNX_BLOCK_LOOKUP", nullptr);
}
void session() {
    toy::V = 8;
    set("FNX_DS41_DRAW", "1");
    for (const Sampling& s0 : {sampling(1), sampling(0.8f, 0.95f)}) {
        Judge j{s0};
        long rounds = 0, kept = 0, offered = 0;
        for (uint64_t seed = 0; j.tokens < 750000; ++seed) {
            Model model("");
            Engine e(model, 1 << 20, 1);
            Session one(e, 5, 0, {99}, 77);
            GenStats st;
            Sampling s = s0;
            s.seed = 50 + seed;
            Text x{1, 2};
            one.read(x, st);
            one.generate(50000, s, [&](int t) { j.see(x, t); x.push_back(t); if (x.size() > 4096) x.erase(x.begin(), x.end() - 64); }, nullptr, st);
            rounds += st.rounds, kept += st.drafts_accepted, offered += st.drafts_offered;
        }
        check(offered > 1000 && kept > 1000 && offered > kept, "the lone path drew drafts");
        // Its law would be right as well if it judged a drawn draft as a certain one; only fewer would stand. So they have to stand as often as the decoder's, whose log says how often they should
        const Ran one = batch({s0}, {{0}}, 200000, 0, 11);
        const double here = (double) kept / (double) offered, there = (double) one.accepted / (double) one.offered;
        std::printf("  %.4f of its drafts stood, %.4f of a lone lane's in the decoder\n", here, there);
        check(std::abs(here - there) < 0.01, "the lone path keeps as many drafts as the decoder");
        j.verdict("alone, temperature " + std::to_string(s0.temperature).substr(0, 3));
    }
    toy::V = 24;
}

// The first window of a reply. It has drafts too (FNX_DS41_DRAFT_FIRST), and it may begin with rows of the prompt: main's FNX_READ_TAIL leaves a turn's last few tokens to it, and the
// drafts' places are shifted by them then. Each draft has to be judged with what it was drawn from all the same. Many short replies in conversations that go on, each token against its own
// chances; the sampler sees four candidates a row of eight, so that another row's would show. An engine without the setting has no such rows, and one that refuses it with DeepSeek says so.
template <class S> auto left(const S& s, int) -> decltype((int) s.unread().size()) { return (int) s.unread().size() - 1; }   // the prompt's rows it left, where there is such a thing
template <class S> int left(const S&, long) { return -1; }
void opening() {
    toy::V = 8, toy::candidates = 4;
    set("FNX_DS41_DRAW", "1"), set("FNX_DS41_DRAFT_FIRST", "1"), set("FNX_READ_TAIL", "5");
    std::string refused;
    try { Model model(""); Engine e(model, 1 << 16, 1); Session one(e, 5, 0, {99}, 77); }
    catch (const std::runtime_error& x) { refused = x.what(); }
    check(refused.empty() || refused.find("FNX_READ_TAIL") != std::string::npos, "a session is refused: " + refused);
    if (!refused.empty()) set("FNX_READ_TAIL", nullptr);
    Judge j{sampling(1)};
    std::mt19937_64 rng(9);
    long replies = 0, begun = 0, rows = 0, offered = 0, kept = 0;
    bool knows = false;
    for (uint64_t talk = 0; j.tokens < 400000; ++talk) {
        Model model("");
        Engine e(model, 1 << 16, 1);
        Session one(e, 5, 0, {99}, 77);
        Text x{1, 2, 3, 4, 5, 6, 7, 0, 1, 2};
        for (int turn = 0; turn < 40; ++turn) {
            GenStats st;
            Sampling s = sampling(1);
            s.seed = talk * 1000 + (uint64_t) turn;
            one.read(x, st);
            const int l = left(one, 0);
            knows = knows || l >= 0, begun += l > 0, rows += std::max(0, l), ++replies;
            one.generate(7, s, [&](int t) { j.see(x, t); x.push_back(t); }, nullptr, st);   // (two windows, or three)
            offered += st.drafts_offered, kept += st.drafts_accepted;
            for (uint64_t n = 1 + rng() % 3; n--;) x.push_back((int) (rng() % 8));   // what somebody answers
        }
    }
    set("FNX_DS41_DRAW", nullptr), set("FNX_DS41_DRAFT_FIRST", nullptr), set("FNX_READ_TAIL", nullptr);
    toy::V = 24, toy::candidates = 1 << 20;
    std::printf("  %ld replies, %ld of them begun with rows of the prompt, %.1f on average%s; %.0f%% of %ld drafts stood\n", replies, begun, (double) rows / (double) std::max(1l, begun),
                !refused.empty() ? " (this engine refuses them with DeepSeek)" : knows ? "" : " (this engine leaves none)", 100. * (double) kept / (double) offered, offered);
    check(!knows || !refused.empty() || begun > replies * 9 / 10, "nearly every reply had to begin with rows of the prompt");
    check(offered > 10000 && kept > 10000 && offered > kept, "the first windows had drafts, kept and lost");
    j.verdict("short replies");
}

void what_stays() {
    const auto s = requests();
    const std::vector<Sampling> greedy(5, sampling(0));
    const std::vector<std::vector<int>> two{{0, 1, 2}, {3, 4}};
    set("FNX_DS41_DRAW", nullptr);
    const Ran off = batch(s, two, 40000, 15, 3), off_greedy = batch(greedy, two, 40000, 15, 3);
    set("FNX_DS41_DRAW", "1");
    const Ran on = batch(s, two, 40000, 15, 3), on_greedy = batch(greedy, two, 40000, 15, 3), again = batch(s, two, 40000, 15, 3), other = batch(s, two, 40000, 15, 4);
    check(!off.drawn && !on_greedy.drawn && on.drawn > 1000, "who draws");
    check(off_greedy == on_greedy, "greedy requests write, offer and keep what they do without the switch");
    check(on == again, "the same seeds, the same text");
    check(on.text[0] != other.text[0], "other seeds, another text");
    check(off.text[0] != on.text[0], "drawn drafts give a sampled request another of its texts");
    const size_t least = std::min(on.text[4].size(), off.text[4].size());
    check(std::equal(on.text[4].begin(), on.text[4].begin() + (long) least, off.text[4].begin()), "a greedy lane beside drawing ones writes its own text");
    set("FNX_DS41_DRAW", nullptr);
}

// FNX_DRAFT_ODDS beside drawn drafts: it changes nothing, and its sums of min(p, q) say how often they stand
void odds() {
    const std::string path = "/tmp/drawn_drafts_test." + std::to_string(getpid()) + ".txt";
    const auto s = requests();
    const std::vector<std::vector<int>> two{{0, 1, 2}, {3, 4}};
    set("FNX_DS41_DRAW", "1");
    const Ran without = batch(s, two, 150000, 15, 3);
    set("FNX_DRAFT_ODDS", path.c_str());
    const Ran with = batch(s, two, 150000, 15, 3);
    set("FNX_DRAFT_ODDS", nullptr), set("FNX_DS41_DRAW", nullptr);
    check(without == with, "the log changes what lanes with drawn drafts write");
    std::ifstream f(path);
    double reached = 0, stood = 0, expected = 0, var = 0;
    for (std::string l; std::getline(f, l);) {
        std::istringstream in(l);
        std::string w;
        double skip;
        int lane, offered, kept;
        if (!(in >> w) || w[0] == '#') continue;
        check(w == "d", "a line says that its drafts were drawn");
        in >> lane >> skip >> skip >> skip >> offered >> kept;
        for (int j = 0; j <= kept && j < offered; ++j) {
            double p = 0;
            in >> w;
            for (int i = 0; i < 13; ++i) in >> skip, p = i == 2 ? skip : p;
            check(!in.fail() && w == "|", "a line of the log: " + l);
            ++reached, stood += j < kept, expected += p, var += p * (1 - p);
        }
    }
    std::remove(path.c_str());
    std::printf("  %.0f places reached: %.4f of the drawn drafts stood, %.4f by the log's sums, %+.1f standard errors\n", reached, stood / reached, expected / reached, (stood - expected) / std::sqrt(var));
    check(reached > 20000 && std::abs(stood - expected) < 4 * std::sqrt(var), "drawn drafts stand as often as the log says");
}

void refusals() {
    Model model("");
    Engine e(model, 512, 1);
    const auto refused = [&](const char* name, const char* value, BatchDrafts mode, const char* why) {
        set(name, value);
        std::string said;
        try { BatchDecoder dec(e, 5, 0, {99}, mode); }
        catch (const std::runtime_error& x) { said = x.what(); }
        set(name, nullptr);
        check(said.find(why) != std::string::npos, std::string(name) + "=" + value + ": '" + said + "'");
    };
    refused("FNX_DS41_DRAW", "2", BatchDrafts::block, "0 or 1");
    refused("FNX_DS41_DRAW", "1", BatchDrafts::lookup, "block source");
    refused("FNX_BLOCK_REACH", "0", BatchDrafts::block, "above 0");
    refused("FNX_BLOCK_REACH", "1.5", BatchDrafts::block, "above 0");
    const auto throws = [](auto f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; };
    check(throws([] { drawn_reach({0.5, 1.5}, 0.1, 5); }) && throws([] { drawn_reach({0.5}, 0, 5); }) && throws([] { drawn_reach({0.5}, 0.1, -1); }), "chances that are none");
    check(drawn_reach({0.9, 0.5, 0.9}, 0.4, 5) == std::vector<double>({0.9, 0.9 * 0.5, 0.9 * 0.5 * 0.9}) && drawn_reach({0.9, 0.4, 1}, 0.4, 5).size() == 1 && drawn_reach({0.9, 0.9}, 0.4, 1).size() == 1, "the places offered");
}
int run(const char* name, void (*part)()) {
    int bad = 0;
    try {
        std::printf("%s\n", name), part();
        std::printf("drawn_drafts_test: %d checks PASS\n", checks);
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "FAIL: %s\n", e.what()), bad = 1;
    }
    std::fflush(stdout);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    for (const char* name : {"FNX_DS41_DRAW", "FNX_BLOCK_REACH", "FNX_BLOCK_CONF", "FNX_BATCH_FIXED", "FNX_BATCH_TRACE", "FNX_DRAFT_ODDS", "FNX_DS41_BATCH_VERIFY_MS", "FNX_DS41_DRAFT_FIRST", "FNX_READ_TAIL", "FNX_BLOCK_LOOKUP"}) unsetenv(name);
    const std::pair<const char*, void (*)()> parts[] = {{"numbers", known_numbers}, {"draw", one_draw}, {"rules", rules}, {"window", window}, {"groups", groups}, {"lookups", lookups}, {"behind", behind}, {"session", session},
                                                        {"opening", opening}, {"stays", what_stays}, {"odds", odds}, {"refusals", refusals}};
    int bad = 0, ran = 0;
    for (const auto& [name, part] : parts) {
        if (only == "--parts") { std::printf("%s\n", name), ++ran; continue; }   // (for whoever runs them side by side)
        if (!only.empty() && only != name) continue;
        ++ran;
        if (!only.empty()) { bad += run(name, part); continue; }
        std::fflush(stdout);
        const pid_t child = fork();   // each in a process of its own: the engine reads some settings once
        if (child == 0) _exit(run(name, part));
        int status = 0;
        bad += child < 0 || waitpid(child, &status, 0) != child || status != 0;
    }
    if (!ran) std::fprintf(stderr, "FAIL: no part '%s'\n", only.c_str());
    return bad || !ran;
}
