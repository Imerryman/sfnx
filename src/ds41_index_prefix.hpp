// Engine opt-in for the indexer's exact top-k selection. The input order key
// already encodes the validity mask. Never infer validity from a context cap.
#pragma once

#include "env.hpp"

namespace fnx::ds41_attn {

inline bool index_prefix_option() {
    const auto flag = env_int("FNX_DS41_INDEX_PREFIX", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_INDEX_PREFIX: expected 0 or 1");
    return flag == 1;
}

struct TopExtent {
    int end = 0;
    bool identity = true;

    // Each thread visits a strictly increasing subsequence of columns.
#ifdef __CUDACC__
    __host__ __device__
#endif
    void visit(int column, int id, bool valid) {
        if (valid) {
            end = column + 1;
            identity = identity && id == column;
        }
    }

    // Each column was visited once, so count == end excludes every hole.
    // In that case the valid global IDs are already in output order.
#ifdef __CUDACC__
    __host__ __device__
#endif
    bool direct(int count, int k) const {
        return identity && count == end && end <= k;
    }
};

}  // namespace fnx::ds41_attn
