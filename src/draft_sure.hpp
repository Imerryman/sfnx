// FNX_DRAFT_SURE=1: where a chain of the draft layer ends. How often a draft stands goes with how sharp the distribution is that it
// is drawn from: on six V100s, at temperature 0.6 and top-p 0.95, those with one token left stand 94% of the time, the others 31 to
// 71% (2026-12-23, 2,210 drafts of code and prose). One length for the whole text, the rule without this, drafts too far in the one
// place and stops too soon in the other.
//
// A place is drafted while that makes more tokens than its time makes elsewhere in the reply. What it is judged by is known before its
// token is drawn: the distribution's largest chance. So what is offered never depends on the token, and the reply's distribution stays
// the model's; a rule that looked at the drawn token's own chance would change it.
// The same holds for drafts taken back afterwards, by how long a chain became or to fit a window's layout: a chain is long because of the
// tokens drawn in it. Several lanes in a window (batch.cpp) could use this rule only if a layout is reached by drafting further.
#pragma once

#include <algorithm>
#include <array>

namespace fnx {

class SureChain {
public:
    // ms: a round without drafts, each row more, each call of the draft layer after the first; and what a round costs less when the
    // window before it stood whole and this one was under way already
    struct Cost {
        double round, row, call, ahead;
    };
    explicit SureChain(const Cost& c) : c_(c) {}

    // a chain begins with a draft from a distribution whose largest chance is `most`: always offered, so every level stays measured
    void begin(double most) { reach_ = promise(most); }
    // whether another call of the draft layer is worth its time, by the levels its places have been at
    bool more() const {
        double all = 0.0, gain = 0.0;
        for (double s : share_) all += s;
        for (size_t i = 0; i < LEVELS; ++i) gain += share_[i] / all * std::max(0.0, worth(stood_[i] / tried_[i]));
        return gain >= rate() * c_.call;
    }
    // whether the place that call has shown, `most` its largest chance, is offered. No draw before this
    bool offer(double most) {
        for (double& s : share_) s *= 0.98;
        share_[level(most)] += 0.02;
        const double p = promise(most);
        if (worth(p) < 0.0) return false;
        reach_ *= p;
        return true;
    }
    // the chance that a draft from such a distribution stands
    double promise(double most) const {
        const size_t i = level(most);
        return stood_[i] / tried_[i];
    }

    // a draft that was reached, from such a distribution, stood or did not
    void saw(double most, bool stood) {
        const size_t i = level(most);
        tried_[i] = tried_[i] * DECAY + 1.0;
        stood_[i] = stood_[i] * DECAY + (stood ? 1.0 : 0.0);
    }
    // a round of the reply, whatever drafted it: its tokens, rows after the first, calls after the first, and whether it was under way
    void round(int tokens, int rows, int calls, bool ahead) {
        got_ = got_ * DECAY + tokens;
        ms_ = ms_ * DECAY + c_.round + rows * c_.row + calls * c_.call - (ahead ? c_.ahead : 0.0);
    }

private:
    static constexpr size_t LEVELS = 6;
    static constexpr double DECAY = 0.97;
    static size_t level(double most) {
        constexpr std::array<double, LEVELS - 1> from{0.5, 0.8, 0.95, 0.99, 0.999};
        return (size_t) (std::upper_bound(from.begin(), from.end(), most) - from.begin());
    }
    double rate() const { return got_ / ms_; }
    // tokens a draft that stands with chance p would bring here, less those its row's time makes elsewhere, and less what the reply
    // loses when it is the one that falls: the next window's head start
    double worth(double p) const { return reach_ * p - rate() * (c_.row + c_.ahead * reach_ * (1.0 - p)); }

    Cost c_;
    double reach_ = 1.0;
    std::array<double, LEVELS> tried_{4, 4, 4, 4, 4, 4}, stood_{1.2, 1.7, 2.3, 2.5, 2.8, 3.8};   // a prior of four drafts a level
    std::array<double, LEVELS> share_{0.05, 0.14, 0.13, 0.10, 0.05, 0.53};
    double got_ = 2.5, ms_ = 15.0;
};

}  // namespace fnx
