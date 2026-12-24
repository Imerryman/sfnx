// Pool sizing shared by the engine and its CPU capacity report. Pages count positions across all lanes; extra
// lanes' recurrent states and QSA rings take separate blocks of pages.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <stdexcept>
#include <vector>
#include "model.hpp"

namespace fnx {
struct KvLayerSlots {
    int lo, hi;
    bool draft;
    int count() const {
        int n = draft;
        for (int l = lo; l < hi; ++l) n += is_attn(l);
        return std::max(1, n); // even a stage with only recurrent layers needs pages for its lane blocks
    }
    int draft_slot() const {
        if (!draft) throw std::runtime_error("mtp_attach: this process owns no draft K/V slot");
        return count() - 1;
    }
    int slot(int layer) const {
        if (layer < lo || layer >= hi || !is_attn(layer)) return -1;
        int n = 0;
        for (int l = lo; l < layer; ++l) n += is_attn(l);
        return n;
    }
};
// Both processes need the same position budget. The larger layout sets it; allocating more positions on the
// smaller stage cannot help a request and would keep memory that its experts can use.
inline int kv_pipeline_slots(int lo, int hi) {
    if (lo == 0 && hi == NL) return KvLayerSlots{lo, hi, true}.count();
    const int cut = lo ? lo : hi;
    return std::max(KvLayerSlots{0, cut, false}.count(), KvLayerSlots{cut, NL, true}.count());
}
inline int kv_context_pages(int max_ctx, int page_pos, double ratio) {
    return (int) ((max_ctx / page_pos + 2) * ratio);
}

inline int kv_lane_pages(size_t page, int ring_rows, int lo, int hi) {
    const size_t ring = (size_t) ring_rows * 128 * sizeof(uint16_t);
    int most = 0;
    for (int c = 0; c < NCARD; ++c) {
        int nv = 0;
        for (int v = 0; v < NVH; ++v) nv += vhead_card(NCARD, v) == c;
        const int conv = (2 * khead_count(NCARD, c) + nv) * HS;
        size_t bytes = (size_t) 9 * D * 4 + ring + 256 * 64;
        for (int l = lo; l < hi; ++l)
            bytes += is_attn(l) ? ring : (size_t) nv * HS * HS * 4 + (size_t) 2 * 3 * conv * 4;
        most = std::max(most, (int) ((bytes + page - 1) / page));
    }
    return most;
}

// Where a lane's own block of n pages (its recurrent states and raw-key rings) goes among the free ones, -1: no run of n.
// The highest below `own`, since conversations take low pages first. Else, in what an arena has lent, the lowest: a block
// stays as long as the engine, and with it its slots and every one below stay lent.
inline int kv_block_start(std::vector<int> free, int n, int own) {
    std::sort(free.begin(), free.end());
    int start = -1;
    for (size_t i = 0; i + (size_t) n <= free.size(); ++i) {
        const int last = free[i + (size_t) n - 1];
        if (last - free[i] != n - 1) continue;
        if (last >= own && start >= 0) break;
        start = free[i];
        if (last >= own) break;
    }
    return start;
}
// The first page past every one in use, `base` at least: an arena may give back what lies from there on. A lane holds its
// conversation's `pages` and its own block (block_n pages from block0), which stays when the conversation is reset
template<class Lanes>
int kv_pool_top(int base, const Lanes& lanes) {
    int top = base;
    for (const auto& lane : lanes) {
        if (lane.block_n > 0) top = std::max(top, lane.block0 + lane.block_n);
        for (int page : lane.pages) top = std::max(top, page + 1);
    }
    return top;
}

// The save/restore spans, shared with the model-free layout check. Unowned layers have null device pointers;
// exclude them before even forming an offset into their convolution histories.
template<class Card, class Weights>
std::vector<std::pair<char*, size_t>> kv_state_pieces(const KvLayerSlots& layout, Card& b, const Weights& w,
        bool mtp, int pos, bool kv, unsigned hist_half, const std::vector<int>& pages, int ring_rows, int page_pos) {
    std::vector<std::pair<char*, size_t>> v;
    const size_t ring_bytes = (size_t) ring_rows * 128 * sizeof(uint16_t);
    for (int l = layout.lo; l < layout.hi; ++l) {
        if (is_attn(l)) {
            v.emplace_back((char*) b.qsa_ring[l], ring_bytes);
        } else {
            v.emplace_back((char*) b.S[l], (size_t) w.nv() * HS * HS * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    }
    v.emplace_back((char*) b.ple_hist, (size_t) 9 * D * sizeof(float));
    if (mtp) v.emplace_back((char*) b.mtp_qsa_ring, ring_bytes);
    if (kv)
        for (int i = 0; i <= pos / page_pos && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * b.pg.page), b.pg.page * sizeof(uint16_t));
    return v;
}
}  // namespace fnx
