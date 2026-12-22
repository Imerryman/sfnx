// FNX_DS41_ADAPT=1: which experts are in VRAM follows the traffic, while windows run.
//
// A swap brings a cold expert (`in`) to a free slot on every card of its stage and takes a resident one (`out`) to its
// layer's free RAM slot. Threads of its own copy both ways while windows keep running on the old tables: a resident's
// bytes never change and nothing reads a free slot. The tables then flip between two windows, on all of the stage's cards
// at once. The two old places are free again once every window launched before the flip has settled.
//
// The window a flip comes before follows from the windows alone, never from how long a copy took (a late copy is waited
// for): the same requests in the same order get the same residency, and so the same tokens.
#pragma once

#include "ds41_model.hpp"
#include "env.hpp"
#include "expert_tier.hpp"
#include "numa_arena.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

// The free slots a stage's cards keep for swaps (FNX_TIER_INFLIGHT, 8), 0 with FNX_DS41_ADAPT unset: a fixed placement.
inline int adapt_option(bool full_pool, bool split, bool pack8) {
    const auto on = env_int("FNX_DS41_ADAPT", 0);
    if (on != 0 && on != 1) throw std::runtime_error("FNX_DS41_ADAPT: 0 or 1");
    if (!on) return 0;
    const int spares = tier::HeatOpts::from_env().inflight;
    if (!full_pool || !split || !pack8 || spares < 1 || env_int("FNX_TIER_ADMIT", 1) != 0)
        throw std::runtime_error("FNX_DS41_ADAPT=1 needs the full CPU pool, FNX_DS41_MX_SPLIT=1, packed CPU experts, FNX_TIER_ADMIT=0 and FNX_TIER_INFLIGHT >= 1");
    return spares;
}

// A card's slice of an expert as experts_split reads it (mx_split_planes): the 16-byte codes of gate's rows, then up's,
// then their scales; down's codes and scales the same way. gate, up and down take CardPlan::expert / 3 bytes each.
void planes_from_arena(const cpu::NumaArena&, const CardPlan&, int layer, int slot, uint8_t* gu, uint8_t* down);
void planes_to_arena(cpu::NumaArena&, const CardPlan&, int layer, int slot, const uint8_t* gu, const uint8_t* down);
void planes_from_blocks(const uint8_t* mxfp4, size_t blocks, uint8_t* planes);   // the GGUF's 17-byte blocks

// One card's part of a swap, copied on one of Residency's threads.
struct SliceCopy {
    int card = 0, buffer = 0;   // logical card; which of the staging buffers (0 .. spares - 1) the swap has
    size_t matrix = 0;          // bytes of gate, of up, of down
    uint8_t *in = nullptr, *out = nullptr;   // host: gate | up planes, then down's
    void *in_gu = nullptr, *in_down = nullptr;
    const void *out_gu = nullptr, *out_down = nullptr;
};
class CardCopies {
public:
    virtual ~CardCopies() = default;
    // Both finish before they return, and are called from several threads (one per card and buffer at a time).
    virtual void download(const SliceCopy&) = 0;   // out_gu, out_down to `out`
    virtual void upload(const SliceCopy&) = 0;     // `in` to in_gu, in_down
};

class Residency {
public:
    struct Options {
        tier::HeatOpts heat;    // inflight: swaps at once, and the free slots every card of a stage and the staging need
        int threads = 4;
        std::vector<int> cpus;  // where they may run; empty: wherever the caller may
    };
    struct Flip {
        int layer, in, out, slot, old;   // slot: in's place on each of the stage's cards; old: the one `out` leaves
    };
    struct Stats {
        uint64_t started = 0, flipped = 0, late = 0;   // late: flips that had to wait for a copy
        double late_ms = 0, copy_ms = 0;               // copy_ms: the threads' time, all of them
    };
    static size_t staging_bytes(int spares) { return 2 * size_t(spares) * EXPERT_BYTES; }

    // The loaded cards with their free slots (DeviceExpert layer -1, at the same indices on a stage's cards) and the packed
    // arena with a free slot for each layer that has cold experts.
    Residency(LoadPlan&, std::vector<LoadedCard>&, cpu::NumaArena&, CardCopies&, uint8_t* staging, const Options&);
    ~Residency();
    Residency(const Residency&) = delete;
    Residency& operator=(const Residency&) = delete;

    // All below on the engine's thread.
    void settled(const uint32_t* counts, int rows);    // a settled window's picks [NL * NEXP]
    // After window `launched` was launched, `oldest` being the oldest one not settled: free what no window reads any more
    // and start the swaps the settled picks ask for.
    void decide(long launched, long oldest);
    // Before stage `stage` gets window `ticket`: the swaps its cards' tables take first. The host's tables have them.
    const std::vector<Flip>& flips(int stage, long ticket);
    // No window is in flight and tickets start again: the swaps under way flip before the first one.
    void restart();
    void wait_copies();

    const Stats& stats() const { return stats_; }
    const tier::Admission& admission() const { return admission_; }
    const std::set<std::pair<int, int>>& moved() const { return moved_; }   // every (layer, expert) a swap has touched

private:
    struct Swap {
        int stage, layer, in, out;
        int cold, spare;      // RAM slots: in's, and the free one `out` goes to
        int slot, old;        // VRAM slots: the free one `in` goes to, and out's
        int buffer, left;     // left: cards not copied yet (under m_)
        long decided, at = -1;   // the window launched last when it started; the one it flipped before
    };
    struct Task {
        Swap* swap;
        int card;
    };
    LoadPlan& plan_;
    std::vector<LoadedCard>& cards_;
    cpu::NumaArena& arena_;
    CardCopies& copies_;
    uint8_t* staging_;
    tier::Admission admission_;
    std::list<Swap> swaps_;
    std::vector<std::vector<int>> free_slots_;   // by stage
    std::vector<int> free_ram_, free_buffers_;   // free_ram_: by layer, -1 none
    std::vector<tier::Swap> picked_;
    std::vector<Flip> flips_;
    std::set<std::pair<int, int>> moved_;
    Stats stats_;
    bool fresh_ = false;   // picks settled since the last decide

    std::mutex m_;
    std::condition_variable work_, done_;
    std::deque<Task> tasks_;
    std::exception_ptr error_;
    bool stop_ = false;
    std::vector<std::thread> threads_;

    int stage_of(int layer) const;
    void start(const tier::Swap&, long launched);
    bool wait(Swap&);   // true when it had to
    void retire(long oldest);
    void run(const std::vector<int>& cpus);
    void copy(const Swap&, int card);
};

}  // namespace fnx::ds41
