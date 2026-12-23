// Batched block proposals, independent of a model's taps, block width and head.
#pragma once
#include <cmath>
#include <cstdlib>
#include <functional>
#include <memory>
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
// FNX_DRAFT_ODDS (draft_odds.hpp) wants to know what else the source had in mind: its best candidates a place, which nobody reads otherwise.
inline bool wants_candidates() {
    const char* path = std::getenv("FNX_DRAFT_ODDS");
    return path && *path;
}
class BlockSource {
public:
    virtual ~BlockSource() = default;
    virtual std::vector<BlockDraft> draft(const std::vector<BlockRequest>&) = 0;
    // Whether the next draft() has its cards to itself: no target window is in flight until it returns.
    virtual void alone(bool) {}
    // What keeps others from launching on the target's streams for as long as it lives, for a source whose drafts go by those streams too: without it a
    // launch of theirs can end up in a graph that a draft records, and run again with every draft after.
    using Hold = std::shared_ptr<void>;
    virtual void exclusive(std::function<Hold()>) {}
    // Once this returns the next draft() has all it reads. A source whose windows' rows come from another card waits here for everything on the stream they
    // come by: before anybody else may launch there, that is. draft() calls it if nobody did.
    virtual void gather() {}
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
