#pragma once

#include "model.hpp"
#include "pf_ring_plan.hpp"

namespace fnx {

constexpr int PICK_W = 2 * TOPK + 1;   // 32-bit words a row: expert IDs, weights and the shared expert's logit
constexpr size_t pf_ring_share_rows(int rows) { return ((size_t) rows + NCARD - 1) / NCARD; }

// Extra fixed VRAM per card in mode 3: ring_two and the side stream's hyper-connection and router scratch.
constexpr size_t pf_mode3_bytes(int rows) {
    const size_t share = pf_ring_share_rows(rows);
    const size_t ring = sizeof(uint16_t) * N * ((2 * NCARD - 1) * share + 2 * rows)
                      + sizeof(unsigned) * (2 * (size_t) rows * PICK_W + 2 * pf_ring_steps(NCARD));
    const size_t side = sizeof(uint16_t) * ((size_t) (LR + HC) * D + share * (D + LR))
                      + sizeof(float) * share * (HC + LR + HC + D + N + NEXP + 1 + TOPK)
                      + sizeof(int) * share * TOPK;
    return ring + side;
}

}  // namespace fnx
