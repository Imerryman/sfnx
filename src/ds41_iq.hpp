// DeepSeek's routed experts in the file's i-quants (src/iq_units.hpp has their layout) on a card: what the engine calls for a layer whose
// matrices are not both MXFP4. The kernels are ds41_iq_kernels.cu's; the prompt path's products are bulk::experts' (ds41_bulk_kernels.hpp).
#pragma once

#include "ds41_kernels.hpp"
#include "iq_units.hpp"
#include "numa_arena.hpp"

#include <stdexcept>

namespace fnx::ds41 {

// A layer's: gate and up are of one kind, down of its own; mx(): experts_split's. An MXFP4 matrix is in two planes (FNX_DS41_MX_SPLIT=1, which
// such a file needs).
using ExpertKinds = cpu::LayerKinds;

// experts_split for such a layer: the same jobs, rows of x, h between the products and outputs. gu.ep[e]: where expert e's slot begins
// (iq::slot), dn.ep[e]: its down units, the D-blocks behind them (null: a cold expert's, no work). fb0: the card's first FF block.
// The terms are iq_units.hpp's; a row's bits do not depend on T, on the other rows of its job or on the jobs beside it.
// Gate and up in IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS, down in IQ2_XXS, IQ3_XXS or IQ3_S, or either in MXFP4: what UD-Q2_K_XL has, others are
// refused by name.
// jobs has njobs_cap places, one a pick at least (a launch reads that many); what lies behind the first njobs does not count.
// g and u stay inside the kernel that makes h of them: gu_f32 gets them only with keep (a test's), and may be null without it
void experts_iq(ExpertKinds kinds, const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T, cudaStream_t st, bool keep = false);

// Same dispatch inputs as experts_iq, with vtq::slot for the two weights.
void experts_vtq(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                 const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T,
                 cudaStream_t st, bool keep = false);

// Scratch for x and h is sized by vtq::act_bytes for each row set.
enum class VtqWindowTune { DEFAULT, FAST, FAST_FOUR_CTAS };
void experts_vtq_pre4s(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                       const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq,
                       void* xrot, void* hrot, float* part, int ps, int T, cudaStream_t st, bool keep = false,
                       VtqWindowTune tune = VtqWindowTune::DEFAULT);

}  // namespace fnx::ds41
