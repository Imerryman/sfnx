// FNX_DRAFT_EXTRA=1 (a block source's lanes, two groups of windows, three streams or more): while the other group's window is on its way and this group's next one is short, one row more in it is nearly free, for the
// stages wait for the wider of the two. Behind the plan, which stays as it is, one lane then has one draft more: the best word of its block that the plan left out, if its chance to be reached and to stand is 0.5 or
// more; else the first word behind the whole block, which its confidence kept out (FNX_BLOCK_CONF), if the block's reach times what has become of such words is 0.38 or more (0.48 from six rows on).
// What becomes of them is seen at no cost: the verifier's row behind the block says whether that word would have stood, offered or not.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fnx {

// The other group's window on its way; lanes 0: there is none, or a prompt waits to be read
struct Beside {
    int rows = 0, lanes = 0;
};

// How often a stream's words with a confidence under the cut came true: by twentieths of the confidence, the block's first word apart from the later ones. It begins 0.09 under the confidence, with the weight
// of 12 words, and forgets a fiftieth with each word. A reply begins anew.
class ExtraOdds {
public:
    static constexpr double DECAY = 0.98, WEIGHT = 12, UNDER = 0.09;
    static constexpr int BINS = 20;
    ExtraOdds() {
        for (int b = 0; b < BINS; ++b)
            for (int later = 0; later < 2; ++later) tried_[size_t(later)][size_t(b)] = WEIGHT, stood_[size_t(later)][size_t(b)] = WEIGHT * std::max(0.0, (b + 0.5) / BINS - UNDER);
    }
    double chance(double confidence, bool later) const { const size_t b = bin(confidence); return stood_[later][b] / tried_[later][b]; }
    int seen(double confidence, bool later) const { return seen_[later][bin(confidence)]; }   // how many words of that kind so far
    void learn(double confidence, bool later, double stood) {
        const size_t b = bin(confidence);
        ++seen_[later][b];
        tried_[later][b] = tried_[later][b] * DECAY + 1, stood_[later][b] = stood_[later][b] * DECAY + stood;
    }
private:
    static size_t bin(double c) { return size_t(std::clamp(int(c * BINS), 0, BINS - 1)); }
    std::array<std::array<double, BINS>, 2> tried_, stood_;
    std::array<std::array<int, BINS>, 2> seen_{};
};

// For a lab: what became of the rows more than planned, by what decided them, and early or late in a reply (from its 96th word on); and of the words that were watched, the block's first one apart from later ones
struct ExtraStats {
    enum By { left_out, begun, mixed, learnt, KINDS };   // under the cut: by the chance that it begins with, by both, or mostly by what the stream has seen (11 words of the kind and more weigh more than the beginning's 12)
    std::array<std::array<long, 2>, KINDS> rows{}, stood{};
    std::array<long, 2> watched{};
    std::array<double, 2> came{};
    static By by(int seen) { return seen == 0 ? begun : seen < 11 ? mixed : learnt; }
    static long all(const std::array<std::array<long, 2>, KINDS>& x) { long n = 0; for (const auto& k : x) n += k[0] + k[1]; return n; }
};

// A block's first word under the cut, and the words in front of it: the next window's row behind those says what became of it
struct ExtraProbe {
    int word = -1;            // -1: there is none
    double confidence = 0;
    std::vector<int> before;
};

// One lane's part in the choice: what the plan gives it, and what more there is
struct ExtraLane {
    int id = 0;
    bool block = false;                // its offer is the block's
    int planned = 0, offered = 0;      // drafts
    const std::vector<double>* reach = nullptr;
    bool room = false;                 // for one row more than planned: output, context, pages, K
    double behind = -1;                // the reach of the first word under the cut, where the block or nothing is offered whole; -1: there is none
};
struct Extra {
    int lane = -1;                     // of the vector; -1: no row more
    bool under = false;                // the word under the cut
    double reach = 0;
};
// T: the rows planned for this window
inline Extra choose_extra(const std::vector<ExtraLane>& lanes, int T, const Beside& beside, int most) {
    Extra best;
    if (beside.lanes < 1 || (int) lanes.size() + beside.lanes < 3 || T >= most || !(T <= 5 || (T < beside.rows && T < 11))) return best;
    const auto take = [&](size_t i, bool under, double r) {
        if (std::isfinite(r) && (best.lane < 0 || r > best.reach || (r == best.reach && lanes[i].id < lanes[size_t(best.lane)].id))) best = {int(i), under, r};
    };
    for (size_t i = 0; i < lanes.size(); ++i) {
        const ExtraLane& l = lanes[i];
        if (l.block && l.room && l.planned < l.offered && (*l.reach)[size_t(l.planned)] >= 0.5) take(i, false, (*l.reach)[size_t(l.planned)]);
    }
    if (best.lane >= 0) return best;
    const double least = T <= 5 ? 0.38 : 0.48;
    for (size_t i = 0; i < lanes.size(); ++i)
        if (lanes[i].room && lanes[i].planned == lanes[i].offered && lanes[i].behind >= least) take(i, true, lanes[i].behind);
    return best;
}

}  // namespace fnx
