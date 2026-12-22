// The prompt paths' expert jobs: up to PF_JOB rows of one expert. Plain C++, so that what deals them out is tested without a card.
#pragma once

namespace fnx {

constexpr int PF_JOB = 64;
struct BigJob {
    int w;
    int n;
    int y[PF_JOB];
    int out[PF_JOB];
};

}  // namespace fnx
