#include "ds41_iq.hpp"
#include "ds41_bulk_kernels.hpp"
#include "vtq_units.hpp"

#include <cuda_fp16.h>
#include <mma.h>

namespace fnx {
void vtq_dense_tiles(const __half*, int, int, const BigJob*, const int*, int, const __half*, float*, cudaStream_t);
}

namespace fnx::ds41 {
namespace {

#include "ds41_vtq.cuh"
#include "ds41_vtq_pre.cuh"
#include "ds41_vtq_bulk_decode.cuh"

constexpr int VTQ_BULK_ROWS = 32, VTQ_BULK_THREADS = 128, VTQ_BULK_LD = vtq::BLOCK + 16;
template <bool DOWN>
__global__ void __launch_bounds__(VTQ_BULK_THREADS) k_vtq_bulk(bulk::Experts w, const BigJob* jobs, const int* njobs,
                                                              const __half* x, float* out) {
    using namespace nvcuda;
    const int ji = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (ji >= *njobs) return;
    const BigJob& job = jobs[ji];
    const uint8_t* weight = vtq_expert({w.base, w.stride, w.ep}, job.w);
    if (!weight) return;
    const int row0 = int(blockIdx.x) * VTQ_BULK_ROWS;
    const int row = row0 + warp * 8 + lane % 8, stream = lane / 8;
    const int first = DOWN ? w.fb0 : 0;
    const int b0 = vtq::dn_first(first), blocks = vtq::dn_count(first, first + w.cols / 32);
    const int n = job.n, nt = (n + 15) / 16;
    const int row_group = warp % 2, token_group = warp / 2 * 2;
    __shared__ VtqBook books[8];
    __shared__ __align__(32) __half sw[VTQ_BULK_ROWS][VTQ_BULK_LD];
    __shared__ __align__(32) __half sx[PF_JOB][VTQ_BULK_LD];
    __shared__ __align__(32) float sums[4][16 * 16];
    if (tid < 8) books[tid] = VTQ_BOOKS.bank[tid];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) wmma::fill_fragment(acc[i], 0.f);
    __syncthreads();
#pragma unroll 1
    for (int b = 0; b < blocks; ++b) {
        const int col0 = (b0 + b) * vtq::BLOCK - first * 32;
        __half* ws = sw[warp * 8 + lane % 8];
        if (row < w.rows) {
            const size_t at = DOWN ? vtq::dn_tile(b, row / 8, w.rows) : vtq::gu_tile(row / 8, b, N);
            const VtqWeights u = vtq_unpack(vtq_load(weight + at, stream, lane % 8), books);
            vtq_put_half<0>(u, ws, stream, col0, w.cols);
            vtq_put_half<1>(u, ws, stream, col0, w.cols);
        } else {
#pragma unroll
            for (int k = 0; k < 32; ++k) ws[stream * 32 + k] = __float2half_rn(0.f);
        }
        for (int i = tid; i < nt * 16 * vtq::BLOCK; i += VTQ_BULK_THREADS) {
            const int token = i / vtq::BLOCK, k = i % vtq::BLOCK, col = col0 + k;
            sx[token][k] = token < n && unsigned(col) < unsigned(w.cols)
                ? x[size_t(job.y[token]) * w.cols + col] : __float2half_rn(0.f);
        }
        __syncthreads();
        if (token_group < nt) {
#pragma unroll 1
            for (int k = 0; k < vtq::BLOCK; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, &sw[row_group * 16][k], VTQ_BULK_LD);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (token_group + i >= nt) break;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> z;
                    wmma::load_matrix_sync(z, &sx[(token_group + i) * 16][k], VTQ_BULK_LD);
                    wmma::mma_sync(acc[i], a, z, acc[i]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (token_group + i >= nt) break;
        wmma::store_matrix_sync(sums[warp], acc[i], 16, wmma::mem_col_major);
        __syncwarp();
        for (int j = lane; j < 16 * 16; j += 32) {
            const int token = (token_group + i) * 16 + j / 16, r = row0 + row_group * 16 + j % 16;
            if (token < n && r < w.rows) out[size_t(job.out[token]) * w.rows + r] = sums[warp][j];
        }
        __syncwarp();
    }
}

template <int CAP, bool FAST = false, int RESIDENT = 2>
void vtq_pre_products(VtqArgs a, MxExperts dn, int cap, const VtqAct* xr, VtqAct* hr, cudaStream_t st) {
    k_vtq_window_pre<false, CAP, FAST, RESIDENT><<<dim3(a.ffs / 32, cap), VTQ_THREADS, sizeof(VtqAct) * CAP * VTQ_KU, st>>>(a, xr, hr);
    a.w = dn;
    k_vtq_window_pre<true, CAP, FAST, RESIDENT><<<dim3(N / 64, cap), VTQ_THREADS, sizeof(VtqAct) * CAP * (a.ffs / 32), st>>>(a, hr, nullptr);
}

void vtq_done(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("ds41 VTQ_T2P5 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void experts_vtq(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                 const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq, float* part, int ps, int T,
                 cudaStream_t st, bool keep) {
    if (T < 1 || T > TMAX || ffs < 32 || ffs > FF || ffs % 32 || fb0 < 0 || fb0 > (FF - ffs) / 32)
        throw std::logic_error("ds41 experts_vtq: invalid VTQ_T2P5 window or FF slice");
    if ((!gu.p && !gu.ep) || (!dn.p && !dn.ep) || !jobs || !njobs || picks < 1 || picks > T * TOPK || picks > njobs_cap ||
        !xq || !xd || !topw || (keep && !gu_f32) || !hq || !part || ps < N)
        throw std::logic_error("ds41 experts_vtq: invalid VTQ_T2P5 buffers or jobs");
    auto* h = static_cast<int8_t*>(hq);
    auto* hd = reinterpret_cast<float*>(h + size_t(picks) * ffs);
    VtqArgs a{gu, fb0, ffs, jobs, njobs, xq, xd, topw, lim, keep ? gu_f32 : nullptr, h, hd, part, ps};
    const int rows = T == 1 ? 1 : VTQ_PASS;
    k_vtq_window<false><<<dim3(ffs / 32, njobs_cap), VTQ_THREADS, sizeof(VtqAct) * rows * VTQ_KU, st>>>(a);
    vtq_done("gate, up and h");
    a.w = dn;
    k_vtq_window<true><<<dim3(N / 64, njobs_cap), VTQ_THREADS, sizeof(VtqAct) * rows * (ffs / 32), st>>>(a);
    vtq_done("down");
}

void experts_vtq_pre4s(const MxExperts& gu, const MxExperts& dn, int fb0, int ffs, const Job* jobs, const int* njobs, int njobs_cap, int picks,
                       const int8_t* xq, const float* xd, const float* topw, float lim, float* gu_f32, void* hq,
                       void* xrot, void* hrot, float* part, int ps, int T, cudaStream_t st, bool keep, VtqWindowTune tune) {
    if (!xrot || !hrot || T < 1 || T > TMAX || ffs < 32 || ffs > FF || ffs % 32 || fb0 < 0 || fb0 > (FF - ffs) / 32 ||
        (!gu.p && !gu.ep) || (!dn.p && !dn.ep) || !jobs || !njobs || picks < 1 || picks > T * TOPK || picks > njobs_cap ||
        !xq || !xd || !topw || (keep && !gu_f32) || !hq || !part || ps < N)
        throw std::logic_error("ds41 experts_vtq_pre4s: invalid VTQ_T2P5 window, FF slice or scratch");
    static_assert(sizeof(VtqAct) == vtq::ACT_BYTES);
    auto* h = static_cast<int8_t*>(hq);
    auto* hd = reinterpret_cast<float*>(h + size_t(picks) * ffs);
    auto* xr = static_cast<VtqAct*>(xrot);
    auto* hr = static_cast<VtqAct*>(hrot);
    const VtqArgs a{gu, fb0, ffs, jobs, njobs, xq, xd, topw, lim, keep ? gu_f32 : nullptr, h, hd, part, ps};
    k_vtq_pre_x<<<T * VTQ_KU / 4, 128, 0, st>>>(xr, xq, xd, T * VTQ_KU);
    if (tune == VtqWindowTune::FAST_FOUR_CTAS) {
        if (T == 1) vtq_pre_products<1, true, 4>(a, dn, njobs_cap, xr, hr, st);
        else vtq_pre_products<2, true, 4>(a, dn, njobs_cap, xr, hr, st);
    } else if (tune == VtqWindowTune::FAST) {
        if (T == 1) vtq_pre_products<1, true>(a, dn, njobs_cap, xr, hr, st);
        else if (T == 2) vtq_pre_products<2, true>(a, dn, njobs_cap, xr, hr, st);
        else vtq_pre_products<4, true>(a, dn, njobs_cap, xr, hr, st);
    } else {
        if (T == 1) vtq_pre_products<1>(a, dn, njobs_cap, xr, hr, st);
        else if (T == 2) vtq_pre_products<2>(a, dn, njobs_cap, xr, hr, st);
        else vtq_pre_products<4>(a, dn, njobs_cap, xr, hr, st);
    }
    vtq_done("pretransformed window");
}

void bulk::experts_vtq(const Experts& w, const BigJob* jobs, const int* njobs_dev, int njobs,
                       const uint16_t* x, float* out, cudaStream_t st) {
    const bool down = w.form == ExpertForm::VTQ_COLS;
    if (down ? w.cols > FF || w.fb0 < 0 || w.fb0 > (FF - w.cols) / 32 : w.form != ExpertForm::VTQ_ROWS || w.cols != N)
        throw std::logic_error("ds41 bulk experts: invalid VTQ_T2P5 form or FF slice");
    const dim3 grid((w.rows + VTQ_BULK_ROWS - 1) / VTQ_BULK_ROWS, njobs);
    const auto* xh = reinterpret_cast<const __half*>(x);
    if (down) k_vtq_bulk<true><<<grid, VTQ_BULK_THREADS, 0, st>>>(w, jobs, njobs_dev, xh, out);
    else k_vtq_bulk<false><<<grid, VTQ_BULK_THREADS, 0, st>>>(w, jobs, njobs_dev, xh, out);
    vtq_done("bulk experts");
}

void bulk::experts_vtq_staged(const Experts& w, const BigJob* jobs, const int* njobs_dev, int njobs, VtqBulkBatch batch,
                              const VtqBulkScratch& temp, const uint16_t* x, float* out, cudaStream_t st) {
    const bool down = w.form == ExpertForm::VTQ_COLS;
    if ((!w.base && !w.ep) || (!down && (w.form != ExpertForm::VTQ_ROWS || w.cols != N)) ||
        (down && (w.cols > FF || w.fb0 < 0 || w.fb0 > (FF - w.cols) / 32)) ||
        w.rows < 8 || w.rows % 8 || w.cols < 32 || w.cols % 32 || !jobs || !x || !out ||
        batch.count < 1 || batch.count > VTQ_DECODE_GROUP || njobs < 1 || njobs > temp.job_capacity ||
        !temp.weights || temp.weight_values < size_t(batch.count) * w.rows * w.cols || !temp.jobs || !temp.live || !temp.active)
        throw std::logic_error("ds41 bulk VTQ_T2P5: invalid staged expert batch or scratch");
    const auto clear = [&](void* p, size_t bytes) {
        if (const auto e = cudaMemsetAsync(p, 0, bytes, st); e != cudaSuccess)
            throw std::runtime_error(std::string("ds41 bulk VTQ_T2P5 staging: ") + cudaGetErrorString(e));
    };
    clear(temp.live, sizeof(int));
    clear(temp.active, sizeof(unsigned));
    k_vtq_group_jobs<<<njobs, 64, 0, st>>>(jobs, njobs_dev, batch, w.ep, temp.jobs, temp.live, temp.active);
    const int blocks = down ? vtq::dn_count(w.fb0, w.fb0 + w.cols / 32) : w.cols / 128;
    const dim3 grid(w.rows / 8, blocks, batch.count);
    auto* decoded = reinterpret_cast<__half*>(temp.weights);
    if (down) k_vtq_predecode<true><<<grid, 128, 0, st>>>(w, batch, temp.active, decoded);
    else k_vtq_predecode<false><<<grid, 128, 0, st>>>(w, batch, temp.active, decoded);
    fnx::vtq_dense_tiles(decoded, w.rows, w.cols, temp.jobs, temp.live, njobs, reinterpret_cast<const __half*>(x), out, st);
    vtq_done("staged bulk experts");
}

}  // namespace fnx::ds41
