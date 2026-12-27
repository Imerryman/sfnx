// DeepSeek-ViT's 64-wide, unmasked attention. One warp owns 16 queries.
// FP32 softmax and running output. Tensor cores multiply normalized half
// operands with FP32 accumulation; split each operand to recover its low bits.
#include <mma.h>
#include <math_constants.h>
#include <mutex>

namespace ds41_attention {
using namespace nvcuda;
constexpr int width = 64;
constexpr int tile = 16;
constexpr int warps = 4;
constexpr float split_scale = 2048.f;

struct View {
    const char * data;
    size_t row, head, batch;

    __device__ const float * at(int position, int h) const {
        return reinterpret_cast<const float *>(data + position * row + h * head);
    }
};

struct alignas(32) Packed {
    half values[2][tile * width];
    float scale;
};

struct alignas(32) Scratch {
    half q[2][tile * width];
    half p[2][tile * tile];
    float scores[tile * tile], product[tile * tile];
    float maximum[tile], total[tile], decay[tile];
};

static __device__ void split_tile(View source, int first, int head, int n, half (&out)[2][tile * width],
                                  int lane, float & scale) {
    float values[tile * width / 32];
    float maximum = 0.f;
    for (int j = 0; j < tile * width / 32; ++j) {
        const int index = 32 * j + lane;
        const int pos = first + index / width;
        values[j] = pos < n ? source.at(pos, head)[index % width] : 0.f;
        maximum = fmaxf(maximum, fabsf(values[j]));
    }
    for (int delta = 16; delta; delta /= 2) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    // Power of two preserves the FP32 significands. The exponent clamp only
    // matters for subnormal maxima, for which the half pair retains zero.
    const int exponent = maximum > 0.f ? max(-126, min(127, ilogbf(maximum))) : 0;
    scale = ldexpf(1.f, exponent);
    for (int j = 0; j < tile * width / 32; ++j) {
        const int index = 32 * j + lane;
        const float x = ldexpf(values[j], -exponent);
        const auto high = __float2half_rn(x);
        out[0][index] = high;
        out[1][index] = __float2half_rn((x - __half2float(high)) * split_scale);
    }
    __syncwarp();
}

static __global__ void pack_inputs(View k, View v, Packed * keys, Packed * values, int n, int tiles) {
    k.data += blockIdx.z * k.batch;
    v.data += blockIdx.z * v.batch;
    const int index = (blockIdx.z * gridDim.x + blockIdx.x) * tiles + blockIdx.y;
    const int first = blockIdx.y * tile;
    float k_scale, v_scale;
    split_tile(k, first, blockIdx.x, n, keys[index].values, threadIdx.x, k_scale);
    split_tile(v, first, blockIdx.x, n, values[index].values, threadIdx.x, v_scale);
    if (threadIdx.x == 0) {
        keys[index].scale = k_scale;
        values[index].scale = v_scale;
    }
}

using Accumulator = wmma::fragment<wmma::accumulator, tile, tile, tile, float>;

template<typename BLayout>
static __device__ void accumulate(Accumulator & high, Accumulator & low,
                                  const half * a, const half * a_low, int a_stride,
                                  const half * b, const half * b_low, int b_stride) {
    wmma::fragment<wmma::matrix_a, tile, tile, tile, half, wmma::row_major> a0, a1;
    wmma::fragment<wmma::matrix_b, tile, tile, tile, half, BLayout> b0, b1;
    wmma::load_matrix_sync(a0, a, a_stride);
    wmma::load_matrix_sync(a1, a_low, a_stride);
    wmma::load_matrix_sync(b0, b, b_stride);
    wmma::load_matrix_sync(b1, b_low, b_stride);
    wmma::mma_sync(high, a0, b0, high);
    wmma::mma_sync(low, a0, b1, low);
    wmma::mma_sync(low, a1, b0, low);
    // The omitted low-by-low term is second order in half rounding.
}

static __global__ void fused(View q, const Packed * keys, const Packed * values,
                             float * out, int n, int heads, int tiles, float scale) {
#if __CUDA_ARCH__ >= 700
    __shared__ Scratch block[warps];
    const int lane = threadIdx.x;
    const int first_query = (blockIdx.x * warps + threadIdx.y) * tile;
    const int head = blockIdx.y;
    if (first_query >= n) return;
    q.data += blockIdx.z * q.batch;
    out += blockIdx.z * n * heads * width;
    auto & s = block[threadIdx.y];
    float q_scale;
    split_tile(q, first_query, head, n, s.q, lane, q_scale);
    if (lane < tile) {
        s.maximum[lane] = -CUDART_INF_F;
        s.total[lane] = 0.f;
    }
    Accumulator output[width / tile];
    for (auto & fragment : output) wmma::fill_fragment(fragment, 0.f);
    __syncwarp();
    for (int first_key = 0; first_key < n; first_key += tile) {
        const int packed = (blockIdx.z * heads + head) * tiles + first_key / tile;
        const auto & k = keys[packed];
        const auto & v = values[packed];
        Accumulator high, low;
        wmma::fill_fragment(high, 0.f);
        wmma::fill_fragment(low, 0.f);
        for (int d = 0; d < width; d += tile) {
            accumulate<wmma::col_major>(high, low, s.q[0] + d, s.q[1] + d, width,
                                        k.values[0] + d, k.values[1] + d, width);
        }
        const float qk_scale = scale * q_scale * k.scale;
        for (int i = 0; i < high.num_elements; ++i) {
            high.x[i] = fmaf(low.x[i], 1.f / split_scale, high.x[i]) * qk_scale;
        }
        wmma::store_matrix_sync(s.scores, high, tile, wmma::mem_row_major);
        __syncwarp();
        if (lane < tile) {
            const int valid = min(tile, n - first_key);
            const int base = lane * tile;
            float next = s.maximum[lane];
            for (int j = 0; j < valid; ++j) next = fmaxf(next, s.scores[base + j]);
            const float decay = expf(s.maximum[lane] - next);
            float sum = 0.f;
            for (int j = 0; j < tile; ++j) {
                const float p = j < valid ? expf(s.scores[base + j] - next) : 0.f;
                const auto p_high = __float2half_rn(p);
                s.p[0][base + j] = p_high;
                s.p[1][base + j] = __float2half_rn((p - __half2float(p_high)) * split_scale);
                sum += p;
            }
            s.maximum[lane] = next;
            s.total[lane] = fmaf(s.total[lane], decay, sum);
            s.decay[lane] = decay;
        }
        __syncwarp();
        for (int d = 0; d < width; d += tile) {
            wmma::fill_fragment(high, 0.f);
            wmma::fill_fragment(low, 0.f);
            accumulate<wmma::row_major>(high, low, s.p[0], s.p[1], tile, v.values[0] + d, v.values[1] + d, width);
            for (int i = 0; i < high.num_elements; ++i) {
                high.x[i] = fmaf(low.x[i], 1.f / split_scale, high.x[i]) * v.scale;
            }
            wmma::store_matrix_sync(s.product, high, tile, wmma::mem_row_major);
            wmma::store_matrix_sync(s.scores, output[d / tile], tile, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < tile * tile; i += 32) {
                s.scores[i] = fmaf(s.scores[i], s.decay[i / tile], s.product[i]);
            }
            __syncwarp();
            wmma::load_matrix_sync(output[d / tile], s.scores, tile, wmma::mem_row_major);
            __syncwarp();
        }
    }
    for (int d = 0; d < width; d += tile) {
        wmma::store_matrix_sync(s.scores, output[d / tile], tile, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < tile * tile; i += 32) {
            const int pos = first_query + i / tile;
            if (pos < n) out[(pos * heads + head) * width + d + i % tile] = s.scores[i] / s.total[i / tile];
        }
        __syncwarp();
    }
#endif
}
} // namespace ds41_attention

static bool ggml_cuda_ds41_attention_supported(const ggml_tensor * op) {
    const auto * q = op->src[0];
    const auto * k = op->src[1];
    const auto * v = op->src[2];
    if (!q || !k || !v || !ggml_are_same_shape(q, k) || !ggml_are_same_shape(q, v)) return false;
    for (const auto * t : {q, k, v}) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) return false;
    }
    return q->ne[0] == ds41_attention::width && q->ne[1] > 0 && q->ne[1] <= 9216 &&
        q->ne[2] == 16 && q->ne[3] >= 1 && q->ne[3] <= 2 && op->type == GGML_TYPE_F32 &&
        op->ne[0] == q->ne[0] && op->ne[1] == q->ne[2] && op->ne[2] == q->ne[1] &&
        op->ne[3] == q->ne[3] && ggml_is_contiguous(op);
}

static void ggml_cuda_ds41_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace ds41_attention;
    GGML_ASSERT(ggml_cuda_ds41_attention_supported(dst));
    static std::once_flag announced;
    std::call_once(announced, [] { std::fprintf(stderr, "sfnx-vision: using fused CUDA attention\n"); });
    const int n = dst->ne[2], heads = dst->ne[1], batch = dst->ne[3];
    const auto view = [](const ggml_tensor * t) {
        return View{static_cast<const char *>(t->data), t->nb[1], t->nb[2], t->nb[3]};
    };
    float scale;
    memcpy(&scale, dst->op_params + GGML_INTERNAL_OP_PARAMS, sizeof(scale));
    const int tiles = (n + tile - 1) / tile;
    ggml_cuda_pool_alloc<Packed> keys(ctx.pool(), size_t(batch) * heads * tiles);
    ggml_cuda_pool_alloc<Packed> values(ctx.pool(), size_t(batch) * heads * tiles);
    pack_inputs<<<dim3(heads, tiles, batch), 32, 0, ctx.stream()>>>(
        view(dst->src[1]), view(dst->src[2]), keys.get(), values.get(), n, tiles);
    fused<<<dim3((n + tile * warps - 1) / (tile * warps), heads, batch), dim3(32, warps), 0, ctx.stream()>>>(
        view(dst->src[0]), keys.get(), values.get(), static_cast<float *>(dst->data), n, heads, tiles, scale);
}
