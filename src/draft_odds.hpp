// FNX_DRAFT_ODDS=FILE: how often a block source's drafts stand, and how often drawn ones would have stood in their place. Numbers only: no token, no text.
//
// A draft that is the drafter's best token stands with p(d), the model's own probability of it. One drawn from the drafter's distribution q and judged by min(1, p / q) stands with
// the sum of min(p, q), and that sum is what DSpark's stated chance was trained on. Both are known for every drafted row of a window, however far the window got, so one run of
// best tokens tells what drawn ones would be worth.
//
// p is the row's distribution as the sampler makes it (penalties, top_k, top_p, min_p, temperature); q the drafter's best logits for the place (as many as it hands over, 64) through
// the same. A token that is not among them counts as one it never draws. Behind the first place both are those behind the best tokens before it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "block_source.hpp"
#include "env.hpp"
#include "session.hpp"

namespace fnx {

// a row's candidates with its penalties applied on the host, as k_topk_rows does on the cards, in its order: logit descending, token ascending
inline std::vector<std::pair<float, int>> penalized(std::vector<std::pair<float, int>> cand, const Engine::Penalties::Row& pen) {
    if (pen.counts.empty()) return cand;
    for (auto& [logit, token] : cand)
        for (const auto& [t, count] : pen.counts)
            if (t == token && count > 0) {
                logit = logit <= 0.f ? logit * pen.repeat : logit / pen.repeat;
                logit -= (float) count * pen.freq + pen.present;
            }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    return cand;
}

struct PlaceOdds {
    static constexpr double WARM[] = {0.5, 0.7, 0.85, 1.25, 1.6};   // the drafter's temperature, times the request's
    double said = 0;    // the source's stated chance for the place, if the ones before it stand
    double best = 0;    // p(d): what was offered stands
    double drawn = 0;   // a drawn one stands: the sum of min(p, q)
    double q1 = 0;      // the drafter's probability of what was offered
    double p1 = 0;      // the model's largest probability
    double warm[5] = {};           // drawn, with the drafter at those temperatures
    double two = 0, four = 0;      // drawn from the drafter's two or four best alone
    double second = 0;             // p of the drafter's second choice

    static PlaceOdds of(const BlockPosition& place, const std::vector<std::pair<float, int>>& row, const Sampling& s, const Engine::Penalties::Row& pen) {
        PlaceOdds o;
        const Dist p = make_dist(row, s), q = make_dist(penalized(place.candidates, pen), s);
        o.said = place.acceptance;
        o.best = p.prob(place.token);
        o.q1 = q.prob(place.token);
        for (double x : p.p) o.p1 = std::max(o.p1, x);
        std::vector<double> both(q.ids.size());   // the model's probability of each token the drafter holds
        for (size_t i = 0; i < both.size(); ++i) both[i] = p.prob(q.ids[i]);
        const auto stands = [&](double warm, size_t of) {   // a draw from the drafter's `of` best, its probabilities to the power 1 / warm
            double sum = 0, out = 0;
            for (size_t i = 0; i < std::min(of, both.size()); ++i) sum += std::pow(q.p[i], 1 / warm);
            for (size_t i = 0; i < std::min(of, both.size()); ++i) out += std::min(both[i], std::pow(q.p[i], 1 / warm) / sum);
            return out;
        };
        const size_t all = both.size();
        o.drawn = stands(1, all);
        for (int i = 0; i < 5; ++i) o.warm[i] = stands(WARM[i], all);
        o.two = stands(1, 2);
        o.four = stands(1, 4);
        if (all > 1) o.second = both[1];
        return o;
    }
};

// A line a window and lane: w LANE TOKENS_SO_FAR TEMPERATURE TOP_P OFFERED KEPT, then for each place offered | said best drawn q1 p1 warm[5] two four second
class DraftOdds {
public:
    explicit DraftOdds(const std::string& path) : f_(std::fopen(path.c_str(), "w"), &std::fclose) {
        if (!f_) throw std::runtime_error("FNX_DRAFT_ODDS: cannot write " + path);
        std::fprintf(f_.get(), "# w lane tokens temperature top_p offered kept | said best drawn q1 p1");
        for (double w : PlaceOdds::WARM) std::fprintf(f_.get(), " drawn*%.2f", w);
        std::fprintf(f_.get(), " two four second\n");
        std::fflush(f_.get());
    }
    // null: nobody asked. blocks: whether the drafts come from a block source, the only one that states chances and has a best token to offer
    static std::unique_ptr<DraftOdds> asked(bool blocks) {
        const char* path = std::getenv("FNX_DRAFT_ODDS");
        if (!path || !*path) return nullptr;
        if (!blocks) throw std::runtime_error("FNX_DRAFT_ODDS: only a block source's drafts have odds to log (FNX_BATCH_DRAFTS=block)");
#if FNX_DS41
        if (env_int("FNX_DS41_DRAFT_FAST", 0) != 0) throw std::runtime_error("FNX_DRAFT_ODDS needs the drafter's 64 best a place, which FNX_DS41_DRAFT_FAST=0 alone hands over");
#endif
        return std::make_unique<DraftOdds>(path);
    }
    // a sampled lane's window: its text so far, the drafts it offered and what the source said of them, its rows' candidates from its first row on, how many drafts stood
    void window(int lane, const std::vector<int>& ctx, const Sampling& s, const std::vector<int>& drafts, const BlockDraft& said, const std::vector<std::pair<float, int>>* rows, int kept) {
        if (said.size() < drafts.size()) throw std::logic_error("draft odds: a draft nobody said anything of");
        std::string line = fixed("w %d %zu %.3f %.3f", lane, ctx.size(), (double) s.temperature, (double) s.top_p) + fixed(" %zu %d", drafts.size(), kept);
        std::vector<int> seen;   // what the penalties count: the text's last tokens, then the drafts before the place
        if (penalizes(s)) seen.assign(ctx.size() > (size_t) s.pen_last_n ? ctx.end() - s.pen_last_n : ctx.begin(), ctx.end());
        for (size_t j = 0; j < drafts.size(); ++j) {
            if (said[j].token != drafts[j] || said[j].candidates.empty()) throw std::logic_error("draft odds: a draft that is not what the source said, or without its candidates");
            const PlaceOdds o = PlaceOdds::of(said[j], rows[j], s, penalizes(s) ? penalty_row(seen, s) : Engine::Penalties::Row{});
            line += fixed(" | %.4f %.4f %.4f %.4f %.4f", o.said, o.best, o.drawn, o.q1, o.p1);
            for (double x : o.warm) line += fixed(" %.4f", x);
            line += fixed(" %.4f %.4f %.4f", o.two, o.four, o.second);
            if (penalizes(s)) seen.push_back(drafts[j]);
        }
        std::fprintf(f_.get(), "%s\n", line.c_str());
        if (++lines_ % 32 == 0) std::fflush(f_.get());
    }

private:
    template <class... A> static std::string fixed(const char* format, A... a) {
        char out[96];
        const int n = std::snprintf(out, sizeof out, format, a...);
        return std::string(out, (size_t) std::max(0, std::min(n, (int) sizeof out - 1)));
    }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f_;
    long lines_ = 0;
};

}  // namespace fnx
