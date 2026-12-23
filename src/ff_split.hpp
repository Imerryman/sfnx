// The experts' FF split, chosen at load: a card's share of every routed expert's FF width in 32-value blocks, which is
// also its share of the experts' compute (every token reads every card's slice). FNX_FF_BLOCKS=a,b,... names one;
// FNX_FF_BLOCKS=auto has choose_ff_split pick one from each card's VRAM. Arithmetic only, no CUDA and no model: the
// loader fills the budget (Model, src/ff_split_gguf.hpp) and tools/ff_split_test.cpp checks the rule on the CPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

// "a,b,c,...": n counts, each from 1 to max_blocks, summing to total. what names the setting in the error
inline std::vector<int> parse_ff_blocks(const std::string& s, int n, int total, int max_blocks, const std::string& what = "FNX_FF_BLOCKS") {
    std::vector<int> v;
    size_t at = 0;
    const std::string want = what + ": " + std::to_string(n) + " comma-separated block counts, each 1 to " + std::to_string(max_blocks) +
                             ", summing to " + std::to_string(total) + " (or auto), not '" + s + "'";
    while (at <= s.size()) {
        const size_t end = std::min(s.find(',', at), s.size());
        const std::string w = s.substr(at, end - at);
        if (w.empty() || w.size() > 4 || w.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error(want);
        v.push_back(std::stoi(w));
        at = end + 1;
    }
    int sum = 0;
    for (int b : v) {
        if (b < 1 || b > max_blocks) throw std::runtime_error(want);
        sum += b;
    }
    if ((int) v.size() != n || sum != total) throw std::runtime_error(want);
    return v;
}

inline std::string blocks_str(const std::vector<int>& b) {
    std::string s;
    for (size_t i = 0; i < b.size(); ++i) s += (i ? "," : "") + std::to_string(b[i]);
    return s;
}

// What a card's VRAM must hold for a split, in bytes. A card with b blocks holds fixed[c] + b * (block_experts +
// block_other), the arena's reserve and the K/V pool's own pages (the same count on every card); what is left of
// avail[c] is its room
struct SplitBudget {
    std::vector<double> avail;   // each card's free VRAM before the load
    std::vector<double> fixed;   // what does not follow the FF slice: dense weights, decode and prompt buffers, the draft layer's dense part
    double block_experts = 0;    // the routed experts a block (every layer's slice of every expert) placed in VRAM
    double block_other = 0;      // the rest a block: the shared expert's slice, the draft layer's experts, the buffers sized by the slice
    double reserve = 0;          // FNX_ARENA_RESERVE_MIB
    double kv_min = 0;           // the K/V pool's own pages, at least (FNX_KV_MIN_POSITIONS and the lanes' blocks)
    int total = 0;               // FF / 32
    int max_blocks = 0;          // FF_MAX_BLOCKS
};

struct SplitChoice {
    std::vector<int> blocks;
    bool fits = false;          // every expert slice in VRAM, kv_min and the reserve beside it on every card
    std::vector<double> room;   // each card's VRAM past its weights and the reserve: K/V's (negative: that many bytes short)
    double kv_room() const { return room.empty() ? 0 : *std::min_element(room.begin(), room.end()); }
};

inline double split_room(const SplitBudget& s, int c, int b) {
    return s.avail[(size_t) c] - s.fixed[(size_t) c] - b * (s.block_experts + s.block_other) - s.reserve;
}

// The rule:
// (a) when some split leaves every card kv_min beside all its expert slices: of those, the one whose largest count is
//     smallest (the slowest card's share of the compute), then the one with the most K/V room on its tightest card,
//     then the most even (least sum of squares), then the first in card order (more blocks on earlier cards);
// (b) else blocks in proportion to each card's VRAM past fixed, the reserve and kv_min (none below 0), every card at
//     least one and at most max_blocks: the cards then put the same share of their slices in RAM, as the residency
//     rules place them (Model::choose_residency, the arena's VRAM-short rounds)
inline SplitChoice choose_ff_split(const SplitBudget& s) {
    const int n = (int) s.avail.size();
    if (n < 1 || (int) s.fixed.size() != n || s.total < n || s.max_blocks < 1 || (long) s.max_blocks * n < s.total)
        throw std::runtime_error("choose_ff_split: " + std::to_string(n) + " cards, " + std::to_string(s.total) + " blocks, at most " +
                                 std::to_string(s.max_blocks) + " a card: no split");
    SplitChoice best;
    long best_sq = 0;
    int best_max = 0;
    std::vector<int> b((size_t) n, 0);
    // every split, card by card; a card that cannot keep kv_min with its count cuts the branch
    auto walk = [&](auto&& self, int c, int left) -> void {
        if (c == n - 1) {
            if (left < 1 || left > s.max_blocks || split_room(s, c, left) < s.kv_min) return;
            b[(size_t) c] = left;
            int mx = 0;
            long sq = 0;
            double kv = 1e300;
            for (int i = 0; i < n; ++i) {
                mx = std::max(mx, b[(size_t) i]);
                sq += (long) b[(size_t) i] * b[(size_t) i];
                kv = std::min(kv, split_room(s, i, b[(size_t) i]));
            }
            const double best_kv = best.fits ? best.kv_room() : 0;
            if (!best.fits || mx < best_max || (mx == best_max && (kv > best_kv || (kv == best_kv && sq < best_sq)))) {
                best.fits = true;
                best.blocks = b;
                best.room.assign((size_t) n, 0);
                for (int i = 0; i < n; ++i) best.room[(size_t) i] = split_room(s, i, b[(size_t) i]);
                best_max = mx;
                best_sq = sq;
            }
            return;
        }
        // more blocks first, so a tie keeps the split with more on earlier cards
        for (int k = std::min(s.max_blocks, left - (n - 1 - c)); k >= 1; --k) {
            if (split_room(s, c, k) < s.kv_min) continue;
            b[(size_t) c] = k;
            self(self, c + 1, left - k);
        }
    };
    walk(walk, 0, s.total);
    if (best.fits) return best;
    // (b): in proportion to what each card has for expert slices
    std::vector<double> w((size_t) n), x((size_t) n);
    double sw = 0;
    for (int c = 0; c < n; ++c) {
        w[(size_t) c] = std::max(0.0, s.avail[(size_t) c] - s.fixed[(size_t) c] - s.reserve - s.kv_min);
        sw += w[(size_t) c];
    }
    for (int c = 0; c < n; ++c) {
        x[(size_t) c] = sw > 0 ? s.total * w[(size_t) c] / sw : (double) s.total / n;
        b[(size_t) c] = std::max(1, std::min(s.max_blocks, (int) std::floor(x[(size_t) c])));
    }
    int sum = 0;
    for (int v : b) sum += v;
    while (sum != s.total) {   // the largest remainder takes one, or the smallest gives one; ties to the earlier card
        int pick = -1;
        for (int c = 0; c < n; ++c) {
            const double r = x[(size_t) c] - b[(size_t) c];
            if (sum < s.total ? b[(size_t) c] < s.max_blocks && (pick < 0 || r > x[(size_t) pick] - b[(size_t) pick])
                              : b[(size_t) c] > 1 && (pick < 0 || r < x[(size_t) pick] - b[(size_t) pick]))
                pick = c;
        }
        if (pick < 0) throw std::runtime_error("choose_ff_split: no card can take or give a block");
        b[(size_t) pick] += sum < s.total ? 1 : -1;
        sum += sum < s.total ? 1 : -1;
    }
    best.blocks = b;
    best.fits = false;
    best.room.assign((size_t) n, 0);
    for (int c = 0; c < n; ++c) best.room[(size_t) c] = split_room(s, c, b[(size_t) c]);
    return best;
}

// One line on the choice: the split, why, and each card's expected VRAM for K/V (fits) or experts short (does not)
inline std::string describe_split(const SplitBudget& s, const SplitChoice& ch, double page_bytes) {
    const double mib = 1024.0 * 1024.0;
    char buf[256];
    std::string per;
    for (size_t c = 0; c < ch.blocks.size(); ++c) {
        const double r = ch.room[c];
        if (ch.fits) std::snprintf(buf, sizeof buf, "%s%.0f", c ? " / " : "", r / mib);
        else std::snprintf(buf, sizeof buf, "%s%.0f", c ? " / " : "", std::max(0.0, s.kv_min - r) / mib);
        per += buf;
    }
    std::string out = "FF split " + blocks_str(ch.blocks) + " (auto): ";
    if (ch.fits) {
        const double pages = page_bytes > 0 ? std::floor(ch.kv_room() / page_bytes) : 0;
        std::snprintf(buf, sizeof buf,
                      "every expert slice fits in VRAM beside %.0f MiB of K/V and the %.0f MiB reserve; expected VRAM for K/V %s MiB "
                      "(the own pool ~%.0f pages, the tightest card's)",
                      s.kv_min / mib, s.reserve / mib, per.c_str(), pages);
    } else {
        std::snprintf(buf, sizeof buf,
                      "the experts do not fit in VRAM beside %.0f MiB of K/V and the %.0f MiB reserve: blocks in proportion to "
                      "each card's room, expected experts short %s MiB (to RAM, coldest first)",
                      s.kv_min / mib, s.reserve / mib, per.c_str());
    }
    return out + buf;
}

}  // namespace fnx
