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
    std::function<void(int)> report;            // after each chunk of a pass that ran: the rows read so far. May run windows, or end the read by throwing
};

// tokens (then `after`) in chunks of `chunk` rows, at most `per_pass` a pass, their sets alternating between two passes'; ramp:
// passes start at one chunk and double. The last stage is told a pass at a time, only of rows whose pass has started or is
// about to: a report's windows go through it, and it takes no call before it has read what it was told
inline void prompt_passes(const std::vector<int>& tokens, int after, size_t chunk, int per_pass, bool ramp, const PassSteps& f) {
    const size_t nt = tokens.size(), per = (size_t) per_pass * chunk;
    auto chunks_of = [&](size_t i0, int half, size_t span) {
        std::vector<PfChunk> ch;
        for (size_t i = i0; i < std::min(nt, i0 + span); i += chunk) {
            const size_t e = std::min(nt, i + chunk);
            ch.push_back({std::vector<int>(tokens.begin() + (long) i, tokens.begin() + (long) e), e < nt ? tokens[e] : after,
                          half * per_pass + (int) ch.size(), true});
        }
        return ch;
    };
    const size_t first = ramp ? chunk : per;
    std::vector<PfChunk> ch = chunks_of(0, 0, first);
    f.embed(0, ch);
    for (size_t i = 0, k = 0, span = first, grown = 0; i < nt; i += span, span = grown, ++k) {
        grown = std::min(per, 2 * span);
        std::vector<PfChunk> next = chunks_of(i + span, (int) ((k + 1) & 1), grown);
        pipe_pass_told(
            f.tell && f.late && f.late(),
            [&] {
                if (f.tell) f.tell(pipe_prefill_pass(ch));
            },
            [&] { f.run(ch, [&] { f.embed(i + span, next); }); },
            [&] {
                size_t e = i;
                for (const PfChunk& c : ch) f.report((int) (e += c.tokens.size()));
            });
        ch = std::move(next);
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
