// FNX_DS41_BULK_ROWS: what the engine and the load plan need of the bulk read (ds41_bulk_plan.hpp says what it is, ds41_bulk.cu does it).
#pragma once

#include "ds41_bulk_plan.hpp"
#include "ds41_model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace fnx {
struct CardBuf;
namespace ds41 {
struct Runtime;

// The room it takes in a card's scratch arena, whatever part of the chunk's rows the card keeps.
size_t bulk_bytes(const BulkOption&, const CardPlan&, const StagePlan&, int context);

// The present Engine's bulk reader. It has the cards' streams to itself while it reads: no window is in flight.
class Bulk {
public:
    Bulk(Runtime&, const BulkOption&, const std::vector<CardBuf*>& cards);
    ~Bulk();
    struct Read {
        int pos0 = 0;               // the current lane's position; its pages hold the rows to come
        std::vector<BulkChunk> chunks;   // bulk_chunks()
        // rows [row0, row0 + n) of the read: their embeddings [n][N] and Engram rows [n][2 * 6144], on any thread
        std::function<void(int row0, int n, float* emb, float* ple)> embed;
        std::function<bool()> go_on;   // asked before a chunk after the first is started; no: the ones started are finished (null: yes)
    };
    // The lane's state is then what the same rows leave through windows (to rounding), on the cards when this returns. How many rows. When
    // go_on stopped it short, rows whose layers were left out by their distance from the end planned are only good for reading on to there.
    int read(const Read&);
    int lane = 0;                   // the current lane's number, for the draft
    const std::vector<uint32_t>& picks() const;   // of the last read, [NL * NEXP]

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace ds41
}  // namespace fnx
