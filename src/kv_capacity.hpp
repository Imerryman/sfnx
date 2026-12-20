// Pool sizing shared by the engine and its CPU capacity report. Pages count positions across all lanes; extra
// lanes' recurrent states and QSA rings take separate blocks of pages.
#pragma once
#include <algorithm>
#include <cstddef>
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
}  // namespace fnx
