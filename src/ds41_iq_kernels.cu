// The routed experts in i-quants for decode windows (ds41_iq.hpp): ds41_iq.cuh's kernels and what launches them: gate, up and h at once, then down. Gate and up in
// MXFP4 beside an i-quant's down would take ds41_kernels.cu's own.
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
template <iq::Kind K>
void go_guh(const IqArgs& a, int jobs, int cap, cudaStream_t st) {
    const dim3 grid(a.ffs / 32, jobs);
    switch (cap) {
        case 1: k_iq_guh<K, 1><<<grid, IQ_THREADS, iq_guh_smem<K>(1), st>>>(a); break;
        case 2: k_iq_guh<K, 2><<<grid, IQ_THREADS, iq_guh_smem<K>(2), st>>>(a); break;
        default: k_iq_guh<K, 4><<<grid, IQ_THREADS, iq_guh_smem<K>(4), st>>>(a);
    }
}
// Rows a block: the fastest of 128, 256 and 512 on a card, 832 columns wide (256 or 512 in windows of three rows and more took the down product 17% longer). How a row's terms are
// added does not depend on it
constexpr int dn_rows(int cap) { return cap == 2 ? 256 : 128; }
template <iq::Kind K>
void go_dn(const IqArgs& a, int jobs, int cap, int n, cudaStream_t st) {
    const int rows = dn_rows(cap), nb = a.ffs / 32;
    const dim3 grid(N / rows, jobs);
    switch (cap) {
        case 1: k_iq_dn<K, 1><<<grid, IQ_THREADS, iq_dn_smem<K>(1, n, nb), st>>>(a, rows); break;
        case 2: k_iq_dn<K, 2><<<grid, IQ_THREADS, iq_dn_smem<K>(2, n, nb), st>>>(a, rows); break;
        default: k_iq_dn<K, 4><<<grid, IQ_THREADS, iq_dn_smem<K>(4, n, nb), st>>>(a, rows);
    }
}

// down in MXFP4 beside gate and up in an i-quant: experts_split_down's sums, dealt out by the window's picks
template <int CAP> void go_mx(const IqArgs& a, dim3 grid, int lanes, size_t smem, cudaStream_t st) {
    switch (lanes) {
        case 8: k_iq_dn_mx<CAP, 8><<<grid, IQ_THREADS, smem, st>>>(a); break;
        case 16: k_iq_dn_mx<CAP, 16><<<grid, IQ_THREADS, smem, st>>>(a); break;
        default: k_iq_dn_mx<CAP, 32><<<grid, IQ_THREADS, smem, st>>>(a);
    }
}
void go_dn_mx(const IqArgs& a, int picks, int cap, int n, cudaStream_t st) {
    const int nb = a.ffs / 32, lanes = iq_mx_lanes(nb);
    const dim3 grid(N / IQ_MX_ROWS, picks);
    const size_t smem = iq_mx_smem(n, nb);
    cap == 1 ? go_mx<1>(a, grid, lanes, smem, st) : cap == 2 ? go_mx<2>(a, grid, lanes, smem, st) : go_mx<4>(a, grid, lanes, smem, st);
}

}  // namespace

void experts_iq(ExpertKinds kinds, const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks, const int8_t* xq,
                const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T, cudaStream_t st, bool keep, bool bulk) {
    need(T >= 1 && T <= TMAX, std::to_string(T) + " rows (1.." + std::to_string(TMAX) + ")");
    need(ffs > 0 && ffs % 32 == 0 && fb0 >= 0 && fb0 * 32 + ffs <= FF, "FF blocks " + std::to_string(fb0) + " .. " + std::to_string(fb0 + ffs / 32));
    need((gu.p || gu.ep) && (dn.p || dn.ep) && jobs && njobs && njobs_cap >= 1 && picks >= 1 && xq && xd && topw && (gu_f32 || !keep && kinds.gu != iq::Kind::MXFP4) && hq && part &&
         ps >= N, "its arguments");
    need((size_t) xq % 16 == 0 && (size_t) hq % 16 == 0, "16-byte aligned rows");
    need(bulk ? njobs_cap <= picks : picks <= njobs_cap && picks <= TMAX * TOPK, "more picks than its jobs can have");   // (a job has a pick at least: its place in the list is one of them)
    const int n = std::min(T, JOB_ROWS), cap = n <= 2 ? n : 4;
    IqArgs a{};
    a.fb0 = fb0, a.ffs = ffs, a.jobs = jobs, a.njobs = njobs, a.x = xq, a.xd = xd, a.pw = topw, a.lim = lim, a.gu = keep ? gu_f32 : nullptr, a.h = static_cast<int8_t*>(hq), a.out = part, a.os = ps, a.per = iq_per(ffs / 32);
    a.hd = reinterpret_cast<float*>(a.h + (size_t) picks * ffs);
    a.base = static_cast<const char*>(gu.p), a.stride = gu.stride, a.ep = gu.ep;
    switch (kinds.gu) {
        case iq::Kind::MXFP4:
            experts_split_gu(gu, ffs, jobs, njobs, njobs_cap, xq, xd, gu_f32, T, st);
            experts_split_h(gu, ffs, jobs, njobs, njobs_cap, picks, topw, lim, gu_f32, hq, st);
            break;
        case iq::Kind::IQ2_XXS: go_guh<iq::Kind::IQ2_XXS>(a, njobs_cap, cap, st); break;
        case iq::Kind::IQ2_XS: go_guh<iq::Kind::IQ2_XS>(a, njobs_cap, cap, st); break;
        case iq::Kind::IQ2_S: go_guh<iq::Kind::IQ2_S>(a, njobs_cap, cap, st); break;
        case iq::Kind::IQ3_XXS: go_guh<iq::Kind::IQ3_XXS>(a, njobs_cap, cap, st); break;
        default: need(false, std::string("no kernel for gate and up in ") + iq::name(kinds.gu));
    }
    ck("experts_iq: gate, up and h");
    a.base = static_cast<const char*>(dn.p), a.stride = dn.stride, a.ep = dn.ep;
    switch (kinds.dn) {
        case iq::Kind::MXFP4:
            // The by-pick grid has the window's fixed job capacity. The original
            // per-job window kernel uses the same MXFP4 sum tree.
            if (bulk) experts_split_down(dn, ffs, jobs, njobs, njobs_cap, picks, hq, part, ps, T, st);
            else go_dn_mx(a, picks, cap, n, st);
            break;
        case iq::Kind::IQ2_XXS: go_dn<iq::Kind::IQ2_XXS>(a, njobs_cap, cap, n, st); break;
        case iq::Kind::IQ3_XXS: go_dn<iq::Kind::IQ3_XXS>(a, njobs_cap, cap, n, st); break;
        case iq::Kind::IQ3_S: go_dn<iq::Kind::IQ3_S>(a, njobs_cap, cap, n, st); break;
        default: need(false, std::string("no kernel for down in ") + iq::name(kinds.dn));
    }
    ck("experts_iq: down");
}

}  // namespace fnx::ds41
