// A prompt read in passes of chunks (Engine::prefill: on one process, or on the first of two), and the rows the draft layer
// reads beside each chunk's (Engine::prefill_pass). Host-side: tools/pipe_chan_test.cpp runs both against a second process
// that waits for the rows as the last stage does, without cards.
#pragma once

#include <algorithm>
#include <functional>
#include <vector>

#include "pipe_chan.hpp"

namespace fnx {

struct PfChunk {
    std::vector<int> tokens;
    int after = -1;          // the token after its last row
    int set = 0;             // its host buffers' set
    bool embedded = false;   // its tokens' embeddings are in the set: this process embeds the prompt (the last of two gets rows)
};

struct PassSteps {
    // the chunks' rows into their sets, the first at row i of the prompt; on another thread while a pass runs
    std::function<void(size_t, const std::vector<PfChunk>&)> embed;
    std::function<void(const PipeMsg&)> tell;   // a pass to the last of two processes (empty: one process)
    std::function<bool()> late;                 // told after its windows (pipe_pass_told), asked before each pass
    // a pass on the cards; the call it is given (the next pass's embed) meanwhile
    std::function<void(const std::vector<PfChunk>&, const std::function<void()>&)> run;
    // after a pass that ran, as often as it had chunks: the rows that the lane holds of the read, all of this pass's among them. May run windows, or end the read by throwing, and then says so
    std::function<void(int)> report;
};

// How a prompt is cut
struct PassCut {
    size_t chunk = 0;       // the rows of a chunk, at most
    int per_pass = 1;       // the chunks of a pass, at most
    bool ramp = false;      // passes start at one chunk's rows and double
    // a pass of `even` rows or more (0: none) has two chunks at least, and chunks of one size: the cards compute one while the
    // other's sums cross between them, and in a pass of one chunk they wait for each
    size_t even = 0, group = 1;   // group: what that size is a multiple of (the rows of a tag)
    // from `tail` rows left on (0: never) a pass takes seven tenths of them at most. For the first of two processes: the last
    // has yet to read the whole last pass when the first is done with it
    size_t tail = 0;
    // a prompt of `brief` rows or fewer (0: none) goes in passes of one chunk, of about one size and `small` rows at most: the first of two processes reads one while the
    // last reads the one before (FNX_PF_BRIEF)
    size_t brief = 0, small = 0;
};
// the rows of every chunk of every pass of nt tokens
inline std::vector<std::vector<int>> pass_plan(size_t nt, const PassCut& c) {
    std::vector<std::vector<int>> plan;
    if (nt && nt <= c.brief) {
        const size_t most = std::max((size_t) 1, std::min(c.small, c.chunk) / c.group) * c.group, n = (nt + most - 1) / most;
        const size_t size = ((nt + n - 1) / n + c.group - 1) / c.group * c.group;
        for (size_t i = 0; i < nt; i += size) plan.push_back({(int) std::min(size, nt - i)});
        return plan;
    }
    const size_t per = (size_t) c.per_pass * c.chunk;
    size_t span = c.ramp ? c.chunk : per;
    for (size_t left = nt; left > 0; span = std::min(per, 2 * span)) {
        size_t rows = std::min(left, span), size = c.chunk;
        if (c.tail && left >= c.tail) rows = std::min(rows, std::max(c.group, left * 7 / 10 / c.group * c.group));
        if (c.even && rows >= c.even && c.per_pass > 1) {
            const size_t n = std::max((size_t) 2, (rows + c.chunk - 1) / c.chunk);
            size = std::min(size, ((rows + n - 1) / n + c.group - 1) / c.group * c.group);
        }
        plan.emplace_back();
        for (size_t i = 0; i < rows; i += size) plan.back().push_back((int) std::min(size, rows - i));
        left -= rows;
    }
    return plan;
}

// Whether one of a cut's settings (its even, tail or brief) changes how any prompt is cut, by a look at the lengths where it can: brief's own; else what is longer than those, from the tail's rows on for that one, and
// the few passes in which each comes up if it ever does
inline bool cuts_otherwise(const PassCut& c, size_t PassCut::*setting) {
    PassCut without = c;
    without.*setting = 0;
    const bool brief = setting == &PassCut::brief;
    const size_t full = (size_t) c.per_pass * c.chunk, from = brief ? 1 : std::max(c.brief + 1, setting == &PassCut::tail ? c.tail : 1);
    for (size_t nt = from, to = brief ? c.brief : from + 2 * (full + std::min(c.even, full)); nt <= to; ++nt)
        if (pass_plan(nt, c) != pass_plan(nt, without)) return true;
    return false;
}

// tokens (then `after`) pass by pass as `cut` says, their chunks' sets alternating between two passes'. The last stage is told
// a pass at a time, only of rows whose pass has started or is about to: a report's windows go through it, and it takes no
// call before it has read what it was told
inline void prompt_passes(const std::vector<int>& tokens, int after, const PassCut& cut, const PassSteps& f) {
    const size_t nt = tokens.size();
    const std::vector<std::vector<int>> plan = pass_plan(nt, cut);
    auto chunks_of = [&](size_t k, size_t i) {
        std::vector<PfChunk> ch;
        if (k < plan.size())
            for (const int n : plan[k]) {
                const size_t e = i + (size_t) n;
                ch.push_back({std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e), e < nt ? tokens[e] : after,
                              (int) (k & 1) * cut.per_pass + (int) ch.size(), true});
                i = e;
            }
        return ch;
    };
    std::vector<PfChunk> ch = chunks_of(0, 0);
    f.embed(0, ch);
    for (size_t i = 0, k = 0; k < plan.size(); ++k) {
        size_t span = 0;
        for (const int n : plan[k]) span += (size_t) n;
        std::vector<PfChunk> next = chunks_of(k + 1, i + span);
        pipe_pass_told(
            f.tell && f.late && f.late(),
            [&] {
                if (f.tell) f.tell(pipe_prefill_pass(ch));
            },
            [&] { f.run(ch, [&] { f.embed(i + span, next); }); },
            [&] {
                for (size_t j = 0; j < ch.size(); ++j) f.report((int) (i + span));
            });
        ch = std::move(next), i += span;
    }
}

// The draft layer over a pass's chunks, the first at cell pos: draft(j) once chunk j's rows are there. Row t of a chunk reads
// token t + 1's embedding: rows(set) + (t + 1) * Width, put there with the chunk's own (embedded) or here, and for its last
// row after(set)
template <int Width, class Rows, class After, class Embed, class Draft>
void prompt_drafts(const std::vector<PfChunk>& chunks, int pos, Rows rows, After after, Embed embed, Draft draft) {
    for (size_t j = 0; j < chunks.size(); ++j) {
        const PfChunk& c = chunks[j];
        const int n = (int) c.tokens.size();
        if (!c.embedded)
            for (int t = 1; t < n; ++t) embed(c.tokens[(size_t) t], pos + t, rows(c.set) + (size_t) t * Width);
        embed(c.after, pos + n, after(c.set));
        draft(j);
        pos += n;
    }
}

}  // namespace fnx
