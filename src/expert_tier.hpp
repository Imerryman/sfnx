// The expert tier's policy on the host, for any model whose routed experts outnumber VRAM (Nano now, DeepSeek next):
// which experts VRAM holds at load (placement), and which cold expert to swap in between windows (heat admission).
// Plain functions and state, no CUDA: tools/tier_test.cpp holds them to Maya's predicted coverage and replays traffic
// through them; src/nano_tier.cu drives them for the engine.
//
// Placement (the idea of Maya's place_experts per-byte queue, src/ds4/ds4_model.cu:8584 and ds4_place.hpp at f8cbd3e,
// MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors; written anew here): each layer's route counts
// become shares smoothed as (1 - s) share + s / n (s = 0.1), and the budget goes to the experts with the highest smoothed
// share per byte across the layers. With every layer's shares sorted, that is Maya's queue: the next byte always goes to
// the layer whose next expert is worth the most, so a layer whose routes spread wider gets more of VRAM. One call per
// group of layers that shares a budget (a pipeline stage's cards).
//
// Admission (Maya's cache_queue rule, ds4_model.cu:14260, constants at :2060): every pick adds 1 to its expert's heat;
// every decay_rows window rows all heat is multiplied by decay. Between windows, per layer, the hottest cold expert
// picked in the last window replaces the layer's coldest resident when heat_in > margin * heat_out + plus: at most one
// swap a layer in flight, at most `inflight` swaps at once. A swap is one for one inside a layer, so every layer keeps its
// count of VRAM slots and of RAM slots (the arena's cold slots per layer are fixed), and a single cold pick never evicts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fnx::tier {

// ---------------------------------------------------------------- placement
struct PlaceLayer {
    double bytes = 0;            // one expert's bytes where the budget is counted (VRAM): > 0
    std::vector<double> count;   // route counts per expert (>= 0); all 0 (or empty share): spread evenly
};
struct PlaceOpts {
    double smooth = 0.1;   // share' = (1 - smooth) share + smooth / n (Maya: 0.1)
};
// keep[i][e]: layer i's expert e held within `budget` bytes: the highest smoothed share per byte first (ties: the lower
// layer, then the higher count, then the lower expert id), each expert taken while it fits. Throws on a bad layer
std::vector<std::vector<char>> place(const std::vector<PlaceLayer>& layers, double budget, const PlaceOpts& o = {});
// the smoothed share per byte place() ranks expert e of layer L by
double price(const PlaceLayer& L, int e, const PlaceOpts& o = {});
// the share of a layer's picks (by count) its kept experts take: a placement's static coverage
double coverage(const std::vector<double>& count, const std::vector<char>& keep);

// route profiles: FNX_ROUTE_COUNT's tallies, u32 [decode | prompt][nl][nexp] (data/expert-routes*.bin). Throws when the
// file is not exactly that many tallies
std::vector<uint32_t> read_profile(const std::string& path, int nl, int nexp);

// ---------------------------------------------------------------- heat admission
struct HeatOpts {
    double decay = 0.9;        // every decay_rows window rows every heat is multiplied by this
    int decay_rows = 256;
    double margin = 1.25;      // promote when heat_in > margin * heat_out + plus
    double plus = 1.0;
    int inflight = 8;          // swaps at once, every layer (and one a layer)
    // FNX_TIER_DECAY, FNX_TIER_DECAY_ROWS, FNX_TIER_MARGIN, FNX_TIER_PLUS, FNX_TIER_INFLIGHT over these (a bad value throws)
    static HeatOpts from_env();
};
struct Swap {
    int layer = -1, in = -1, out = -1;   // in: a cold expert into VRAM; out: the resident it replaces (into RAM)
};
class Admission {
public:
    // resident[l][e]: VRAM's experts now. A layer swaps only when it has both resident and cold experts
    Admission(std::vector<std::vector<char>> resident, const HeatOpts& o = {});
    // one window's picks, cnt[l * nexp + e] (every pick, VRAM and cold), and its rows (the decay counts rows)
    void window(const uint32_t* cnt, int rows);
    // between windows: the swaps to start now (each layer at most one in flight, inflight at once); their experts are
    // held until finish() or cancel()
    std::vector<Swap> tick();
    void tick(std::vector<Swap>& out);  // caller can reserve min(layers(), opts.inflight) and reuse it
    void finish(const Swap& s);   // the swap happened: in is resident, out is not
    void cancel(const Swap& s);   // it did not: both as they were
    bool resident(int l, int e) const { return res_[(size_t) l][(size_t) e] != 0; }
    float heat(int l, int e) const { return heat_[(size_t) l * nexp_ + e]; }
    int inflight() const { return inflight_; }
    int layers() const { return nl_; }
    int experts() const { return nexp_; }
    const std::vector<std::vector<char>>& residents() const { return res_; }
    uint64_t started = 0, finished = 0, cancelled = 0;

private:
    HeatOpts o_;
    int nl_ = 0, nexp_ = 0;
    std::vector<std::vector<char>> res_;
    std::vector<float> heat_;
    std::vector<uint32_t> last_;      // the last window's picks
    std::vector<char> layer_busy_;    // a swap of the layer in flight
    std::vector<char> swappable_;     // the layer has resident and cold experts
    int rows_ = 0;                    // rows since the last decay
    int inflight_ = 0;
    int next_ = 0;                    // the layer tick() looks at first (rotates, so no layer starves under the cap)
};

}  // namespace fnx::tier
