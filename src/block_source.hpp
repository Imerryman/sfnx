// Batched block proposals, independent of a model's taps, block width and head.
#pragma once
#include <cmath>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
namespace fnx {
struct BlockRequest { int lane, pos, anchor; };
struct BlockPosition {
    int token = -1;
    float acceptance = 1;
    // Ranked logits for inspection. Proposals are deterministic: the rejection
    // sampler uses a point mass at token, not a draw from these candidates.
    std::vector<std::pair<float,int>> candidates;
};
using BlockDraft = std::vector<BlockPosition>;
class BlockSource {
public:
    virtual ~BlockSource() = default;
    virtual std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) = 0;
    // draft() in two halves, for who has something to launch behind it: begin() launches it and lets go of the lock, take() waits for it. False: this source does not have them, and nothing
    // has been launched. Between the two nothing else is asked of the source, and what take() throws draft() would have thrown.
    virtual bool begin(const std::vector<BlockRequest>&) { return false; }
    virtual std::vector<BlockDraft> take() { throw std::logic_error("block source: no draft has begun"); }
    // Whether the next draft() has its cards to itself: no target window is in flight until it returns.
    virtual void alone(bool) {}
    // The lock that whoever launches on the target's stream holds, for a source whose drafts go by that stream too: without it a launch of theirs can
    // end up in a graph that a draft records, and run again with every draft after.
    virtual void exclusive(std::function<std::unique_lock<std::mutex>()>) {}
    // A draft has failed in a way that no later one can be trusted after.
    virtual bool lost() const { return false; }
    // What draft() would otherwise record on first use, now.
    virtual void record() {}
};
inline float block_acceptance(float logit) {
    if (!std::isfinite(logit)) throw std::runtime_error("block source: nonfinite confidence");
    return logit >= 0 ? 1.f/(1.f+std::exp(-logit)) : std::exp(logit)/(1.f+std::exp(logit));
}
inline std::vector<double> block_reach(const BlockDraft& block, float threshold, int room) {
    if (!(threshold >= 0 && threshold <= 1) || room < 0) throw std::runtime_error("block source: invalid cut");
    std::vector<double> reach;
    double p=1;
    for (const auto& b:block) {
        if (int(reach.size()) == room) break;
        if (!std::isfinite(b.acceptance) || b.acceptance < 0 || b.acceptance > 1 || b.token < 0)
            throw std::runtime_error("block source: invalid position");
        if (b.acceptance < threshold) break;
        reach.push_back(p *= b.acceptance);
    }
    return reach;
}
// Both offers use cumulative reach, so their sums count expected accepted tokens.
inline double block_expected(const std::vector<double>& reach) {
    double n=0; for(double p:reach)n+=p; return n;
}
}
