// The prompt paths' expert jobs: up to PF_JOB rows of one expert. Plain C++, so that what deals them out is tested without a card.
#pragma once

#include "model.hpp"

namespace fnx {

// one matrix (or one expert's matrix) applied to up to MAXT activation rows
struct Job {
    int w;              // matrix index: an expert, or 0
    int n;              // rows of the job
    int y[MAXT];        // activation rows (q8_1)
    int out[MAXT];      // output rows
};

constexpr int PF_JOB = 64;
struct BigJob {
    int w;
    int n;
    int y[PF_JOB];
    int out[PF_JOB];
};

}  // namespace fnx
