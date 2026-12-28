// The scalar statement of a VTQ T2.5 CPU projection.
#pragma once

#include <algorithm>

#include "vtq_units.hpp"

namespace fnx::cpu::vtq_ref {

inline float project(const uint8_t* tile, size_t tile_stride, int row, int first, int groups,
                     const int8_t* q, size_t q_stride, const float* scales) {
    float acc = 0;
    for (int u = 0; u < groups;) {
        int16_t w[vtq::BLOCK];
        vtq::decode(tile, row, w);
        const float d = vtq::unit_scale(vtq::scale_bits(tile, row));
        const int count = std::min(groups - u, vtq::FF_PER_BLOCK - first);
        for (int j = 0; j < count; ++j, ++u)
            acc += float(vtq::sum(w + vtq::VALUES * (first + j), q + u * q_stride)) * (d * scales[u]);
        first = 0;
        if (u < groups) tile += tile_stride;
    }
    return acc;
}

}  // namespace fnx::cpu::vtq_ref
