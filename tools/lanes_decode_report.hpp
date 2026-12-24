#pragma once

#include <array>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../src/batch.hpp"

namespace fnx {

// Evidence for one lanes_decode block run, shared by the synchronous and grouped drivers.
class DsparkLaneReport {
public:
    DsparkLaneReport(int lanes, int max_drafts, bool clip_output)
        : lanes_((size_t) lanes), max_drafts_(max_drafts), clip_output_(clip_output) {}

    void record_offer(int i, const BatchLane& lane, std::optional<int> remaining) {
        Lane& row = lanes_[(size_t) i];
        // The first window starts with just the prompt's anchor. It produces one output before any
        // proposals can be used. A later window needs just its own anchor before it can verify drafts.
        const int anchors = row.settled ? 1 : 2;
        if (!clip_output_ || !remaining || *remaining < 1 || *remaining > anchors || lane.rows() != 1)
            proposal_required_ = true;
        row.pending = true;
        row.in_window = lane.block ? lane.rows() - 1 : 0;
    }

    void record_prefix(int i, int emitted) {
        Lane& row = lanes_[(size_t) i];
        if (emitted != 1) proposal_required_ = true;
        row.offered += row.in_window;
        if (row.in_window) ++row.prefixes.at((size_t) (emitted - 1));
        row.settled = true;
        row.pending = false;
    }

    void report(std::FILE* out = stdout) const {
        long total = 0;
        bool complete = !lanes_.empty();
        for (size_t i = 0; i < lanes_.size(); ++i) {
            const Lane& row = lanes_[i];
            total += row.offered;
            complete = complete && row.settled && !row.pending;
            std::fprintf(out, "DSpark lane %zu: %d proposals verified; committed prefix histogram", i, row.offered);
            int last = MAXT - 1;   // (a lookup behind the block takes a window past max_drafts_)
            while (last > max_drafts_ && !row.prefixes[(size_t) last]) --last;
            for (int k = 0; k <= last; ++k) std::fprintf(out, " %d=%ld", k, row.prefixes[(size_t) k]);
            std::fputc('\n', out);
        }
        if (!complete || (!total && proposal_required_))
            throw std::runtime_error("ds41 lanes_decode: no DSpark proposals reached target verification");
        if (!total) std::fputs("DSpark not exercised: no eligible proposal budget (anchor-only output cap control)\n", out);
    }

private:
    struct Lane {
        int offered = 0, in_window = 0;
        std::array<long, MAXT> prefixes{};
        bool settled = false, pending = false;
    };
    std::vector<Lane> lanes_;
    int max_drafts_;
    bool clip_output_, proposal_required_ = false;
};

}  // namespace fnx
