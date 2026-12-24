// Batched block proposals, independent of a model's taps, block width and head.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
namespace fnx {
// How a request's drafts are chosen. temperature 0: the source's best token at every place. Above: drawn from its own distribution at that temperature, by numbers made from the key
struct BlockDraw {
    float temperature = 0;
    uint64_t key = 0;
};
struct BlockRequest { int lane, pos, anchor; BlockDraw draw = {}; };
struct BlockPosition {
    int token = -1;
    float acceptance = 1;
    // Ranked logits for inspection. A best token is certain: the rejection
    // sampler uses a point mass at it, not a draw from these candidates. A drawn
    // one's distribution is what chances() says.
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
    // The lock that whoever launches on the target's stream holds, for a source whose drafts go by that stream too: without it a launch of theirs can
    // end up in a graph that a draft records, and run again with every draft after.
    virtual void exclusive(std::function<std::unique_lock<std::mutex>()>) {}
    // A draft has failed in a way that no later one can be trusted after.
    virtual bool lost() const { return false; }
    // What draft() would otherwise record on first use, now.
    virtual void record() {}
    // For a lane whose last drafts were drawn. keep: its first `places` are offered, so what they were drawn from has to outlive the next draft() (called before it, once).
    // chances: the source's probability of each of these tokens at one of them, given the drafts before it; waits for what keep() set going.
    virtual void keep(int lane, int places) { (void) lane, (void) places; throw std::runtime_error("block source: draws no drafts"); }
    virtual std::vector<double> chances(int lane, int place, const std::vector<int>& tokens) { (void) lane, (void) place, (void) tokens; throw std::runtime_error("block source: draws no drafts"); }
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
// How often a looked-up word stands behind a block whose words all stood and a looked-up word before it, by how many tokens agree there: 127 recorded replies to coding exercises, 2026-12-23,
// between what their thinking (0.83 to 0.97) and their answers (0.91 to 0.99) gave. Rates learnt while a reply goes on were worth no more
inline double behind_stands(int match) { return match < 12 ? 0.86 : match < 16 ? 0.89 : match < 24 ? 0.92 : match < 32 ? 0.95 : 0.985; }
// Each place's own chance as the source states it, given the ones before it.
inline std::vector<double> stated(const BlockDraft& block) {
    std::vector<double> c;
    for (const auto& b : block) {
        if (!std::isfinite(b.acceptance) || b.acceptance < 0 || b.acceptance > 1 || b.token < 0) throw std::runtime_error("block source: invalid position");
        c.push_back(b.acceptance);
    }
    return c;
}
// Both offers use cumulative reach, so their sums count expected accepted tokens.
inline double block_expected(const std::vector<double>& reach) {
    double n=0; for(double p:reach)n+=p; return n;
}
}
