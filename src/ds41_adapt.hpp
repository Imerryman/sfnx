// FNX_DS41_ADAPT=1: which experts are in VRAM follows the traffic, while windows run.
//
// A session asks for few of a model's experts, and not the ones another asks for: ranked on a prompt's own windows, the same
// VRAM would leave the CPU a third to a tenth of the cold experts the placement a Model is loaded with does. A swap brings a
// cold expert (`in`) to a free slot on every card of its stage and lets a resident one (`out`) go. Only residents that have
// kept their place in RAM may go (FNX_DS41_ADAPT_BACKED a layer), so nothing is ever copied back: a swap is one upload, and `in` keeps
// its place in RAM for when its own turn comes. Windows keep running on the old tables meanwhile: a resident's bytes never change and
// nothing reads a free slot. The tables then flip between two windows, on all of the stage's cards at once. The slot `out` had is free
// again once every window launched before the flip has settled.
//
// With the experts' RAM page-locked (FNX_DS41_PIN=1) the cards order all that among themselves: a copy waits on its card for the
// stage's part of the window just launched, so that it uses the half of a round in which these cards have nothing else to do, and the
// flip waits there for the copy. Without, threads of its own copy through buffers that stay in their cache; they start at once, take
// links and RAM from the window that runs, and the flip waits for them on the host.
//
// The window a flip comes before follows from the windows alone, never from how long a copy took: the same requests in the same order
// get the same residency, and so the same tokens. (Two in flight have an order of their own: which of them ends first. Two runs of one
// setting parted by that.) It is the next one, or with another window still running, when neither stage has an idle half, the one after.
#pragma once

#include "ds41_tier_admit.hpp"
#include "ds41_model.hpp"
#include "env.hpp"
#include "numa_arena.hpp"
#include <algorithm>
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

struct AdaptOption {
    int swaps = 0;    // FNX_DS41_ADAPT_SWAPS: at once, and the free slots every card of a stage keeps for them; 0: a fixed placement
    int backed = 0;   // FNX_DS41_ADAPT_BACKED: residents a layer that are in RAM too
    int lead = 1;     // FNX_DS41_ADAPT_LEAD: Residency::Options::plus
};
inline AdaptOption adapt_option(bool full_pool, bool split, bool pack8) {
    const auto on = env_int("FNX_DS41_ADAPT", 0), swaps = env_int("FNX_DS41_ADAPT_SWAPS", 16), backed = env_int("FNX_DS41_ADAPT_BACKED", 32), lead = env_int("FNX_DS41_ADAPT_LEAD", 1);
    if (on != 0 && on != 1) throw std::runtime_error("FNX_DS41_ADAPT: 0 or 1");
    if (!on) return {};
    if (!full_pool || !split || !pack8 || tier_admit_option())
        throw std::runtime_error("FNX_DS41_ADAPT=1 needs the full CPU pool, FNX_DS41_MX_SPLIT=1, packed CPU experts and FNX_TIER_ADMIT=0");
    if (swaps < 1 || swaps > 64 || backed < 1 || backed > NEXP || lead < 0 || lead > 64)
        throw std::runtime_error("FNX_DS41_ADAPT_SWAPS: 1 to 64, FNX_DS41_ADAPT_BACKED: 1 to 384, FNX_DS41_ADAPT_LEAD: 0 to 64");
    return {int(swaps), int(backed), int(lead)};
}
// The residents of each layer that keep a place in RAM: the `backed` last of them in `rank` (best first), in layers with cold experts.
std::vector<std::vector<int>> backed_residents(const std::vector<std::vector<char>>& resident, const std::vector<ExpertId>& rank, int backed);

// A card's slice of an expert as experts_split reads it (mx_split_planes): the 16-byte codes of gate's rows, then up's,
// then their scales; down's codes and scales the same way. gate, up and down take CardPlan::expert / 3 bytes each.
void planes_from_arena(const cpu::NumaArena&, const CardPlan&, int layer, int slot, uint8_t* gu, uint8_t* down);
void planes_from_blocks(const uint8_t* mxfp4, size_t blocks, uint8_t* planes);   // the GGUF's 17-byte blocks

// The way to the cards, called by several threads, each with buffers of its own.
class CardCopies {
public:
    static constexpr int BUFFERS = 2;
    static constexpr size_t BUFFER = size_t(1) << 19;   // two a thread stay in its cache: the copies cost RAM one read of the expert
    virtual ~CardCopies() = default;
    // The cards order the copies themselves: the card's slice of the expert in the arena's slot `ram`, from there into its planes in the
    // card's slot `to`, queued when this returns or, at the latest, before window `due`, the first whose tables have it. Whoever flips the tables has the
    // card wait for the last copy into `to` first. False: the expert goes through the threads and buffers below, which costs a thread 14 ms and RAM two
    // writes of what is read.
    virtual bool queued() const { return false; }
    virtual void enqueue(int card, int layer, int ram, int to, void* gu, void* down, long due) { (void) card, (void) layer, (void) ram, (void) to, (void) gu, (void) down, (void) due; }
    virtual void hurry() {}    // no window is in flight and tickets start again: nothing that was put off waits any longer
    virtual void settle() {}   // all queued copies have arrived
    virtual uint8_t* buffer(int thread, int which) = 0;   // free: what was sent from it last has arrived
    // `bytes` of the buffer from `at` on to `dst` on a card; it may return before they are there.
    virtual void send(int thread, int which, size_t at, int card, void* dst, size_t bytes) = 0;
    virtual void finish(int thread) = 0;   // all this thread has sent has arrived
};

// FNX_DS41_ADAPT_IDLE=2: copies put off until their stage's cards have nothing to do. A swap at a time, the oldest first; and what found no pause goes beside
// the window before the one that reads it, as all of them did. Which experts move, and before which window, no pause has a say in. The engine's thread puts
// copies here, whoever launches on the stage takes them.
class CopiesPutOff {
public:
    struct Copy {
        int card, layer, ram, to;   // CardCopies::enqueue's
        void *gu, *down;
        long due;
    };
    void put(int stage, const Copy& c) {
        std::lock_guard<std::mutex> l(m_);
        by_stage_.at(size_t(stage)).push_back(c);
    }
    // The oldest swap's, one for each card of the stage; none: nothing waits.
    std::vector<Copy> one(int stage) {
        return take(stage, [](const Copy& c, const std::vector<Copy>& had) { return had.empty() || had.front().to == c.to; });
    }
    std::vector<Copy> until(int stage, long due) {
        return take(stage, [due](const Copy& c, const std::vector<Copy>&) { return c.due <= due; });
    }
    std::vector<Copy> all(int stage) { return until(stage, std::numeric_limits<long>::max()); }
    bool waits(int stage, int to) const {   // the copy into the cards' slot `to`
        std::lock_guard<std::mutex> l(m_);
        const auto& q = by_stage_.at(size_t(stage));
        return std::any_of(q.begin(), q.end(), [to](const Copy& c) { return c.to == to; });
    }

private:
    template <class Goes> std::vector<Copy> take(int stage, Goes goes) {
        std::lock_guard<std::mutex> l(m_);
        auto& q = by_stage_.at(size_t(stage));
        std::vector<Copy> out, stay;
        for (const auto& c : q) (goes(c, out) ? out : stay).push_back(c);
        q = std::move(stay);
        return out;
    }
    mutable std::mutex m_;
    std::array<std::vector<Copy>, 2> by_stage_;
};

class Residency {
public:
    struct Options {
        int swaps = 1, threads = 1;   // threads: none where the cards order the copies
        std::vector<int> cpus;  // where the threads may run; empty: wherever the caller may
        // A cold expert is brought in for a resident with `margin` times less heat, and `plus` less. Heat is picks, x `decay` a
        // window. On 14 prompts nothing was chosen on, 12 to 16 swaps a window left the CPU 30% fewer experts for code and 48%
        // fewer for other text; margins of 1.2 to 3 and decays of .94 to .99 came within 4% of that.
        float margin = 1.5f, plus = 1.f, decay = 0.97f;
    };
    struct Flip {
        int layer, in, out, slot, old;   // slot: in's place on each of the stage's cards; old: the one `out` leaves
    };
    struct Stats {
        uint64_t started = 0, flipped = 0, late = 0;   // late: flips that had to wait for a copy
        std::array<uint64_t, 2> by_stage{};            // the flips
        double late_ms = 0, copy_ms = 0;               // copy_ms: the threads' time, all of them
    };

    // The loaded cards with their free slots (DeviceExpert layer -1, at the same indices on a stage's cards), and the packed
    // arena that holds every cold expert and the backed residents.
    Residency(LoadPlan&, std::vector<LoadedCard>&, const cpu::NumaArena&, CardCopies&, const Options&);
    ~Residency();
    Residency(const Residency&) = delete;
    Residency& operator=(const Residency&) = delete;

    // All below on the engine's thread.
    // One load can do for Engines with other rules: fewer swaps at once than it left free slots for, and another `plus`.
    void rule(int swaps, float plus);
    void settled(const uint32_t* counts);    // a settled window's picks [NL * NEXP]
    // After window `launched` was launched, `oldest` being the oldest one not settled: free what no window reads any more
    // and start the swaps the settled picks ask for, on one stage or (-1) on all.
    void decide(long launched, long oldest, int stage = -1);
    // Before stage `stage` gets window `ticket`: the swaps its cards' tables take first. The host's tables have them.
    const std::vector<Flip>& flips(int stage, long ticket);
    // No window is in flight and tickets start again: the swaps under way flip before the first one.
    void restart();
    // No window is in flight and no Engine's tables exist: the placement the Model was loaded with, and no heat.
    void reset();
    // The same moment, for an Engine that moves nothing: it gets the placement the last window ran with. What had begun to move is let go: its copies
    // arrive, and nobody uses them.
    void drop();
    void wait_copies();

    const Stats& stats() const { return stats_; }
    const std::set<std::pair<int, int>>& moved() const { return moved_; }   // every (layer, expert) a swap has touched

private:
    struct Swap {
        int stage, layer, in, out;
        int slot, old;           // VRAM slots: the free one `in` goes to, and out's
        int left;                // cards not copied yet (under m_)
        long due, at = -1;       // the first window it may flip before; the one it did
    };
    struct Task {
        Swap* swap;
        int card;
    };
    LoadPlan& plan_;
    std::vector<LoadedCard>& cards_;
    const cpu::NumaArena& arena_;
    CardCopies& copies_;
    const Options o_;
    const std::vector<std::vector<char>> loaded_;
    std::list<Swap> swaps_;
    std::vector<std::vector<int>> free_slots_;   // by stage
    std::vector<float> heat_;                    // [NL * NEXP]
    std::vector<char> held_;                     // [NL * NEXP]: in a swap under way
    std::vector<Flip> flips_;
    std::set<std::pair<int, int>> moved_;
    Stats stats_;
    std::vector<char> fresh_;   // [stage]: picks settled since its last decide
    int at_once_;               // swaps on one stage
    float plus_;

    std::mutex m_;
    std::condition_variable work_, done_;
    std::deque<Task> tasks_;
    std::exception_ptr error_;
    bool stop_ = false;
    std::vector<std::thread> threads_;

    int stage_of(int layer) const;
    struct Best {
        float gain = 0;
        int in = -1, out = -1;
    };
    Best best(int layer) const;
    void start(int layer, int in, int out, long due);
    void flip(Swap&, long ticket);
    bool wait(Swap&);   // true when it had to
    void retire(long oldest);
    void finish();   // no window is in flight: the swaps under way take place now
    void run(int thread);
    void copy(const Swap&, int card, int thread);
};

}  // namespace fnx::ds41
