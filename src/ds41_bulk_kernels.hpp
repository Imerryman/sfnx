// What a prompt read in bulk (ds41_bulk.cu) launches beside the windows' kernels: the same maths over hundreds or thousands of rows at a
// time, on the tensor cores where a matrix is large. Weights and activations go in as fp16 and sums are kept as fp32, where the windows
// multiply int8 weights with int8 activations: closer to the weights' own values, and not the windows' bits.
#pragma once

#include "ds41_attn.hpp"
#include "kernels.hpp"
#include "model.hpp"

#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace fnx::ds41::bulk {

// err's bit 2 (a sum that is not finite) also says that a value was past fp16's range.
void to_f16(const float* x, int xs, int n, int T, uint16_t* y, unsigned* err, cudaStream_t);   // rows of n, xs apart in x, packed in y

// ---- matrices of the model, Q8_0 in the split layout, as fp16
void q8_f16(const Q8S& w, int cols, int row0, int rows, uint16_t* out, cudaStream_t);
// out[t][0 .. rows) = W x[t], x's rows xs apart and out's os
void gemm(cublasHandle_t, const uint16_t* W, int rows, int cols, const uint16_t* x, int xs, int T, float* out, int os);
void gemm_f32(cublasHandle_t, const float* W, int rows, int cols, const float* x, int T, float* out);

// ---- the routed experts, a launch's jobs (ds41_bulk_plan.hpp) on the tensor cores
enum class ExpertForm {
    PLANES,        // in VRAM, codes then scales (FNX_DS41_MX_SPLIT=1)
    BLOCKS,        // in VRAM, the GGUF's 17-byte blocks
    PACKED_ROWS,   // gate and up as the CPU's arena packs them, eight rows a group, straight from RAM
    PACKED_COLS,   // and down: a run of 5,120 rows for every 32 columns
};
struct Experts {
    const void* base = nullptr;          // expert job.w at ep[job.w], or at base + job.w * stride
    size_t stride = 0;
    const char* const* ep = nullptr;
    int rows = 0, cols = 0;
    ExpertForm form = ExpertForm::PLANES;
};
// out[job.out[j]][0 .. rows) = expert x x[job.y[j]]; njobs: how many there are, on the card too
void experts(const Experts& w, const BigJob* jobs, const int* njobs_dev, int njobs, const uint16_t* x, float* out, cudaStream_t);
// the same for jobs of up to 8 rows (tiles 1) or 16 (2), in a quarter or half of the tensor cores' instructions (ds41_moe_short.cuh; FNX_DS41_SHORT_JOBS): the same bits. Not for BLOCKS
void experts_short(const Experts& w, const BigJob* jobs, int njobs, int tiles, const uint16_t* x, float* out, cudaStream_t);
// h = silu(min(g, lim)) clamp(u, -lim, lim) times the pick's weight (pw null: 1), from rows of gate then up
void swiglu(const float* gu, int ffs, int P, const float* pw, float lim, uint16_t* h, cudaStream_t);
// row[i] of bo takes the outputs item[at[i] .. at[i + 1])
void add_items(float* bo, const float* part, const int* row, const int* at, const int* item, int n, cudaStream_t);

// ---- sums over the cards and with the CPU's part
void add(float* dst, const float* a, const float* b, size_t n, cudaStream_t);            // dst = a + b
void add_f16(uint16_t* y, const float* a, const uint16_t* b, size_t n, unsigned* err, cudaStream_t);   // y = a + b (b null: a)
void add_to(float* dst, const float* a, const uint16_t* b, size_t n, cudaStream_t);
// `rows` rows of `bytes` (whole words) out of page-locked host memory, `apart` bytes from one to the next there and packed on the card, by a
// kernel's own loads. A card takes its copies through one engine and in order: a small one that everything waits for stands behind all the
// experts queued before it.
void fetch(void* dst, const void* host, size_t bytes, cudaStream_t, int rows = 1, size_t apart = 0);
void add_rows(float* dst, const float* src, const unsigned char* on, int T, cudaStream_t);   // the rows of N that `on` marks
// What the CPU has left of a layer in page-locked memory: [piece][row][N] from each of its parts, a piece `apart` rows behind the last
struct CpuRows {
    static constexpr int PARTS = 4;
    const float* out[PARTS] = {};
    int parts = 0;
    const unsigned char* on = nullptr;   // [piece][row]: the piece has something for the row (what is not marked is not read)
    int pieces = 0, apart = 0;
};
// FNX_DS41_BULK_ROWS_ONCE: added to T rows by one launch, piece by piece and part by part: the same sums as by a launch for each
void add_rows(float* dst, const CpuRows&, int T, cudaStream_t);
// FNX_DS41_BULK_ROW_LIST: the same by a list of the rows that have anything (bulk_cpu_rows; `on` is not looked at): nothing is asked of the others, and a row's parts are on their way across the bus together
void add_row_list(float* dst, const CpuRows&, const CpuRow* rows, int n, cudaStream_t);

// ---- a lane's rings: a chunk's rows go through rings of their own, longer than the lane's 256
struct LaneAt {
    ds41_attn::Window* ring = nullptr;
    float *raw_a = nullptr, *raw_g = nullptr;
    ds41_attn::Compressed* const* pages = nullptr;
    ds41_attn::IndexKey* const* keys = nullptr;
};
void rows_of(ds41_attn::Row* out, int* visible, const LaneAt& at, int pos0, int ratio, int T, cudaStream_t);
// n records of `bytes` for positions pos0 .. pos0 + n - 1 from a ring of `from` to one of `to`
void ring_move(const void* src, int from, void* dst, int to, int pos0, int n, int bytes, cudaStream_t);
// the compressed row and index key that positions pos0 .. pos0 + T - 1 complete, packed one position after another
void records(char* packed, ds41_attn::Compressed* const* pages, ds41_attn::IndexKey* const* keys, int pos0, int ratio, int T, bool unpack, cudaStream_t);
void scale(float* x, size_t n, float by, cudaStream_t);

}  // namespace fnx::ds41::bulk
