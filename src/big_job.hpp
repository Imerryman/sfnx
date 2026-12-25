// The prompt paths' expert jobs: up to PF_JOB rows of one expert. Plain C++, so that what deals them out is tested without a card.
#pragma once

#include <cstdint>

namespace fnx {

constexpr int PF_JOB = 64;
struct BigJob {
    int w;
    int n;
    int y[PF_JOB];
    int out[PF_JOB];
};
// A row of a card's, and where the CPU has left what it computed for it (ds41_bulk.cu, FNX_DS41_BULK_ROW_LIST)
struct CpuRow {
    uint16_t row = 0, count = 0;   // on its card; how many of at[]
    uint16_t at[6] = {};           // rows of the pool's output, in the order in which they are added
};
static_assert(sizeof(CpuRow) == 16);

}  // namespace fnx
