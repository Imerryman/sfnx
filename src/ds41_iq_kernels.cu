// The routed experts in i-quants for decode windows (ds41_iq.hpp): ds41_iq.cuh's kernels and what launches them. An MXFP4 matrix of such a
// layer, and h between the products, take ds41_kernels.cu's own.
#include "ds41_iq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "ds41_iq_tables.hpp"

namespace fnx::ds41 {

namespace {

#include "ds41_iq.cuh"

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 ") + what + ": " + cudaGetErrorString(e));
}
void need(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("ds41 experts_iq: " + what);
}
// The rows a block takes: up to four times `least`, as long as a card of 80 SMs still gets four blocks an SM for a window's most jobs. More rows
// share a block's start; how a row's terms are added does not depend on it. wide (an experiment): two blocks an SM are enough
int block_rows(int rows, int jobs, int least, bool wide) {
    int n = 4 * least;
    while (n > least && rows / n * jobs < (wide ? 160 : 320)) n /= 2;
    return n;
}
// Experiments, for the compact signs (V 1) alone. blocks: six blocks an SM at one row a job, three at more than two. shared: x in shared memory
template <iq::Kind K, int V>
void go_gu(const IqArgs& a, int jobs, int cap, cudaStream_t st, bool blocks, bool shared, bool wide) {
    const int rows = block_rows(2 * a.ffs, jobs, IQ_GU_ROWS, wide);
    const dim3 grid(2 * a.ffs / rows, jobs);
    if constexpr (V == 1) {
        if (shared) {
            switch (cap) {
                case 1: k_iq_gu<K, 1, V, 4, true><<<grid, IQ_THREADS, iq_gu_smem<K, V>(1, true), st>>>(a, rows); break;
                case 2: k_iq_gu<K, 2, V, 4, true><<<grid, IQ_THREADS, iq_gu_smem<K, V>(2, true), st>>>(a, rows); break;
                default: k_iq_gu<K, 4, V, 3, true><<<grid, IQ_THREADS, iq_gu_smem<K, V>(4, true), st>>>(a, rows);
            }
            return;
        }
        if (blocks && cap != 2) {
            if (cap == 1) k_iq_gu<K, 1, V, 6><<<grid, IQ_THREADS, iq_gu_smem<K, V>(1), st>>>(a, rows);
            else k_iq_gu<K, 4, V, 3><<<grid, IQ_THREADS, iq_gu_smem<K, V>(4), st>>>(a, rows);
            return;
        }
    }
    switch (cap) {
        case 1: k_iq_gu<K, 1, V><<<grid, IQ_THREADS, iq_gu_smem<K, V>(1), st>>>(a, rows); break;
        case 2: k_iq_gu<K, 2, V><<<grid, IQ_THREADS, iq_gu_smem<K, V>(2), st>>>(a, rows); break;
        default: k_iq_gu<K, 4, V><<<grid, IQ_THREADS, iq_gu_smem<K, V>(4), st>>>(a, rows);
    }
}
template <iq::Kind K, int V, bool H = false>
void go_dn(const IqArgs& a, int jobs, int cap, int n, cudaStream_t st, bool blocks, bool wide) {
    const int rows = block_rows(N, jobs, IQ_DN_ROWS, wide), nb = a.ffs / 32;
    const dim3 grid(N / rows, jobs);
    if constexpr (V == 1 && !H)
        if (blocks && cap != 2) {
            if (cap == 1) k_iq_dn<K, 1, V, H, 6><<<grid, IQ_THREADS, iq_dn_smem<K, V>(1, n, nb), st>>>(a, rows);
            else k_iq_dn<K, 4, V, H, 3><<<grid, IQ_THREADS, iq_dn_smem<K, V>(4, n, nb), st>>>(a, rows);
            return;
        }
    switch (cap) {
        case 1: k_iq_dn<K, 1, V, H><<<grid, IQ_THREADS, iq_dn_smem<K, V>(1, n, nb), st>>>(a, rows); break;
        case 2: k_iq_dn<K, 2, V, H><<<grid, IQ_THREADS, iq_dn_smem<K, V>(2, n, nb), st>>>(a, rows); break;
        default: k_iq_dn<K, 4, V, H><<<grid, IQ_THREADS, iq_dn_smem<K, V>(4, n, nb), st>>>(a, rows);
    }
}

}  // namespace

void experts_iq(ExpertKinds kinds, const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const int8_t* xq,
                const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T, cudaStream_t st, int way) {
    need(T >= 1 && T <= TMAX, std::to_string(T) + " rows (1.." + std::to_string(TMAX) + ")");
    need(ffs > 0 && ffs % 32 == 0 && fb0 >= 0 && fb0 * 32 + ffs <= FF, "FF blocks " + std::to_string(fb0) + " .. " + std::to_string(fb0 + ffs / 32));
    need((gu.p || gu.ep) && (dn.p || dn.ep) && jobs && njobs && njobs_cap >= 1 && picks >= 1 && xq && xd && topw && gu_f32 && hq && part && ps >= N, "its arguments");
    need((size_t) xq % 16 == 0 && (size_t) hq % 16 == 0, "16-byte aligned rows");
    const int n = std::min(T, JOB_ROWS), cap = n <= 2 ? n : 4;
    const int v = way & IQ_WORDS ? 0 : way & IQ_ARITH ? 2 : 1;
    const bool in_place = way & IQ_H_IN_PLACE && kinds.dn != iq::Kind::MXFP4;
    const bool blocks = way & IQ_BLOCKS, shared = way & IQ_X_SHARED, wide = way & IQ_WIDE;
    const auto* h = static_cast<const int8_t*>(hq);
    IqArgs a{};
    a.fb0 = fb0, a.ffs = ffs, a.jobs = jobs, a.njobs = njobs, a.x = xq, a.xd = xd, a.gu = gu_f32, a.h = h, a.out = part, a.os = ps, a.once = way & IQ_ONCE, a.per = iq_per(ffs / 32);
    a.hd = reinterpret_cast<const float*>(h + (size_t) picks * ffs), a.pw = topw, a.lim = lim;
    a.base = static_cast<const char*>(gu.p), a.stride = gu.stride, a.ep = gu.ep;
    switch (kinds.gu) {
        case iq::Kind::MXFP4: experts_split_gu(gu, ffs, jobs, njobs, njobs_cap, xq, xd, gu_f32, T, st); break;
        case iq::Kind::IQ2_XXS: v == 0 ? go_gu<iq::Kind::IQ2_XXS, 0>(a, njobs_cap, cap, st, blocks, shared, wide) : v == 1 ? go_gu<iq::Kind::IQ2_XXS, 1>(a, njobs_cap, cap, st, blocks, shared, wide) : go_gu<iq::Kind::IQ2_XXS, 2>(a, njobs_cap, cap, st, blocks, shared, wide); break;
        case iq::Kind::IQ2_XS: v == 0 ? go_gu<iq::Kind::IQ2_XS, 0>(a, njobs_cap, cap, st, blocks, shared, wide) : v == 1 ? go_gu<iq::Kind::IQ2_XS, 1>(a, njobs_cap, cap, st, blocks, shared, wide) : go_gu<iq::Kind::IQ2_XS, 2>(a, njobs_cap, cap, st, blocks, shared, wide); break;
        case iq::Kind::IQ2_S: v == 0 ? go_gu<iq::Kind::IQ2_S, 0>(a, njobs_cap, cap, st, blocks, shared, wide) : go_gu<iq::Kind::IQ2_S, 1>(a, njobs_cap, cap, st, blocks, shared, wide); break;   // (1 and 2 are the same here)
        case iq::Kind::IQ3_XXS: go_gu<iq::Kind::IQ3_XXS, 1>(a, njobs_cap, cap, st, blocks, shared, wide); break;   // (and all three here)
        default: need(false, std::string("no kernel for gate and up in ") + iq::name(kinds.gu));
    }
    ck("experts_iq: gate and up");
    if (!in_place) experts_split_h(gu, ffs, jobs, njobs, njobs_cap, picks, topw, lim, gu_f32, hq, st);
    a.base = static_cast<const char*>(dn.p), a.stride = dn.stride, a.ep = dn.ep;
    switch (kinds.dn) {
        case iq::Kind::MXFP4: experts_split_down(dn, ffs, jobs, njobs, njobs_cap, picks, hq, part, ps, T, st); break;
        case iq::Kind::IQ2_XXS: in_place ? go_dn<iq::Kind::IQ2_XXS, 1, true>(a, njobs_cap, cap, n, st, blocks, wide) : v == 0 ? go_dn<iq::Kind::IQ2_XXS, 0>(a, njobs_cap, cap, n, st, blocks, wide) : v == 1 ? go_dn<iq::Kind::IQ2_XXS, 1>(a, njobs_cap, cap, n, st, blocks, wide) : go_dn<iq::Kind::IQ2_XXS, 2>(a, njobs_cap, cap, n, st, blocks, wide); break;
        case iq::Kind::IQ3_XXS: in_place ? go_dn<iq::Kind::IQ3_XXS, 1, true>(a, njobs_cap, cap, n, st, blocks, wide) : go_dn<iq::Kind::IQ3_XXS, 1>(a, njobs_cap, cap, n, st, blocks, wide); break;
        case iq::Kind::IQ3_S: in_place ? go_dn<iq::Kind::IQ3_S, 1, true>(a, njobs_cap, cap, n, st, blocks, wide) : v == 0 ? go_dn<iq::Kind::IQ3_S, 0>(a, njobs_cap, cap, n, st, blocks, wide) : go_dn<iq::Kind::IQ3_S, 1>(a, njobs_cap, cap, n, st, blocks, wide); break;
        default: need(false, std::string("no kernel for down in ") + iq::name(kinds.dn));
    }
    ck("experts_iq: down");
}

}  // namespace fnx::ds41
