// FNX_DS41_BULK_ROWS: what the engine and the load plan need of the bulk read (ds41_bulk_plan.hpp says what it is, ds41_bulk.cu does it).
#pragma once

#include "ds41_bulk_plan.hpp"
#include "ds41_model.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace fnx {
struct CardBuf;
namespace ds41 {
struct Runtime;
struct BusyClock;

// The room it takes in a card's scratch arena, whatever part of the chunk's rows the card keeps.
size_t bulk_bytes(const BulkOption&, const CardPlan&, const StagePlan&, int context);

// The present Engine's bulk reader. No window is in flight as a read starts.
class Bulk {
public:
    Bulk(Runtime&, const BulkOption&, const std::vector<CardBuf*>& cards);
    ~Bulk();
    struct Read {
        int pos0 = 0;               // the current lane's position; its pages hold the rows to come
        std::vector<BulkChunk> chunks;   // bulk_chunks()
        // rows [row0, row0 + n) of the read: their embeddings [n][N], and one table's Engram rows, at their place in [n][2 * 6144]; on any thread
        std::function<void(int row0, int n, float* emb)> embed;
        std::function<void(int row0, int n, int table, float* ple)> engram;
        std::function<bool()> go_on;   // asked before a chunk after the first is started; no: the ones started are finished (null: yes)
        // Something else for the cards meanwhile (FNX_DS41_BULK_BESIDE), on the caller's thread and over and over: windows of other lanes,
        // launched and settled before it returns. false: nothing to do just now. Null: the read has the cards to itself.
        std::function<bool()> beside;
        // The second stage has launched the last of its rows up to here: told on the caller's thread at every chunk's end but the last's, for whoever watches a
        // long read. Nothing is committed yet. (null: nobody)
        std::function<void(int rows)> through;
        // The first chunk is on its way, and the second stage waits for it until this returns: on the caller's thread (null: nobody asks)
        std::function<void()> begun;
        // The first stage has launched all it does of the read, its picks are in first_picks(): on the caller's thread, no window under way. (null: nobody asks)
        std::function<void()> first_over;
        std::vector<float> heat;    // [NL * NEXP]: what was asked for before the read, for experts fetched ahead (FNX_DS41_BULK_FETCH); empty: not known
    };
    void settings(const BulkOption&);   // for the reads to come: all but the rows and the chunks at once, which have their room
    // The lane's state is then what the same rows leave through windows (to rounding), on the cards when this returns. How many rows. When
    // go_on stopped it short, rows whose layers were left out by their distance from the end planned are only good for reading on to there.
    int read(const Read&);
    // Whoever launches on a stage's cards holds its gate, for all of them together: a window's cards wait for each other inside their kernels,
    // and must find the read's launches before or after them alike.
    std::mutex& gate(int stage);
    const std::vector<uint32_t>& first_picks();   // [NL * NEXP]: the running read's in the first stage's layers (Read::first_over)
    std::exception_ptr beside_failed;   // what the last read's `beside` threw. The read was finished all the same.
    bool reading() const;
    int lane = 0;                   // the current lane's number, for the draft
    BusyClock* busy = nullptr;      // FNX_DS41_BUSY=1: takes the stages' times
    const std::vector<uint32_t>& picks() const;   // of the last read, [NL * NEXP]

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace ds41
}  // namespace fnx
