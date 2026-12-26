// The packed quad kernel and the test-local FP32 clone with the same phase instrumentation.
#pragma once
namespace {
using namespace fnx::ds41;

template <Site AT = PLAIN>
__device__ __forceinline__ void put_quad(unsigned long long* p, const float4& v, unsigned* err, bool witness = false) {
    unsigned short h[4];
    const bool k0 = f32_to_half_bits(v.x, h[0]), k1 = f32_to_half_bits(v.y, h[1]);
    const bool k2 = f32_to_half_bits(v.z, h[2]), k3 = f32_to_half_bits(v.w, h[3]);
    unsigned long long bits;
    if (!(k0 && k1 && k2 && k3)) {
        atomicOr(err, 2u);
        bits = pack_half_quad(0, 0, 0, 0);   // valid placeholder: a peer can finish
    } else bits = pack_half_quad(h[0], h[1], h[2], h[3]);
    put_word<AT>(p, bits, witness);
}
__device__ __forceinline__ float4 quad_of(unsigned long long bits) {
    if (!bits) return make_float4(0.f, 0.f, 0.f, 0.f);
    unsigned short h[4];
    unpack_half_quad(bits, h);
    return make_float4(half_bits_to_float(h[0]), half_bits_to_float(h[1]), half_bits_to_float(h[2]), half_bits_to_float(h[3]));
}
template <Site AT = PLAIN>
__device__ __forceinline__ float4 take_quad(unsigned long long* p, Patience& patience, bool witness = false) {
    return quad_of(take_word<AT>(p, patience, witness));
}
__device__ __forceinline__ float4 round_quad(const float4& s, unsigned long long& packed, unsigned* err) {
    unsigned short h[4];
    const bool k0 = f32_to_half_bits(s.x, h[0]), k1 = f32_to_half_bits(s.y, h[1]);
    const bool k2 = f32_to_half_bits(s.z, h[2]), k3 = f32_to_half_bits(s.w, h[3]);
    if (!(k0 && k1 && k2 && k3)) {
        atomicOr(err, 2u);
        h[0] = h[1] = h[2] = h[3] = 0;
    }
    packed = pack_half_quad(h[0], h[1], h[2], h[3]);
    return make_float4(half_bits_to_float(h[0]), half_bits_to_float(h[1]), half_bits_to_float(h[2]), half_bits_to_float(h[3]));
}

// Same three lines in both diagnostic kernels: a block-local clock at the start, after scatter, owner reduction
// and the broadcast writes of the reduced words, and after the gather receives them. No global barrier between the
// phases; the intervals overlap. The first interval includes the broadcasts the gather will read; the second
// covers only gather receive/write tail.
__device__ __forceinline__ void phase_start(unsigned long long& t0) {
    __syncthreads();
    if (threadIdx.x == 0) t0 = clock64();
}
__device__ __forceinline__ void phase_mid(unsigned long long& t1) {
    __syncthreads();
    if (threadIdx.x == 0) t1 = clock64();
}
__device__ __forceinline__ void phase_end(unsigned long long* diag, unsigned long long t0, unsigned long long t1) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const size_t at = size_t(blockIdx.x) * 3;
        diag[at + 0] = t0;
        diag[at + 1] = t1;
        diag[at + 2] = clock64();
    }
}

template <bool DIAG>
static __global__ void sum_quad(StageRing r, float* x, int T, const unsigned* tagp, int call, unsigned long long* diag) {
    const size_t in0 = size_t(call & 1) * PB_STEPS * r.pitch * PQ_LEN;
    const size_t ag0 = size_t(call & 1) * r.pitch * PQ_WORDS;
    const int data = gridDim.x - (r.apart ? 1 : 0);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = data * blockDim.x;
    const int lo = r.card * PQ_LEN;
    float4* v = reinterpret_cast<float4*>(x);
    Patience patience(r.err);
    if (r.apart && int(blockIdx.x) == data) {
        Turns t = r.turns;
        t.tag = tagp;
        witness_apart(t, r.card, PCARDS, call & 1, call, patience);
        return;
    }
    unsigned long long t0 = 0, t1 = 0;
    if constexpr (DIAG) phase_start(t0);
    for (int e = tid; e < PB_STEPS * T * PQ_LEN; e += nt) {   // my part of the others' chunks
        const int row = e / PQ_LEN, j = e - row * PQ_LEN, s = row / T, t = row - s * T;
        const int c = (r.card + PB_STEPS - s) % PCARDS;
        const float4 mine = v[size_t(t) * PQ_WORDS + c * PQ_LEN + j];
        put_quad<AT_SUM>(r.peer_in[c] + in0 + (size_t(s) * r.pitch + t) * PQ_LEN + j, mine, r.err, !r.apart && !t && !j);
    }
    for (int e = tid; e < T * PQ_LEN; e += nt) {   // my chunk: sum in the owner's order, round once, keep decoded
        const int t = e / PQ_LEN, j = e - t * PQ_LEN;
        const size_t at = size_t(t) * PQ_WORDS + lo + j;
        float4 sum = v[at];
#pragma unroll
        for (int s = 0; s < PB_STEPS; ++s) {
            const float4 other = take_quad<AT_SUM>(r.in + in0 + (size_t(s) * r.pitch + t) * PQ_LEN + j, patience, !r.apart && !t && !j);
            sum.x += other.x; sum.y += other.y; sum.z += other.z; sum.w += other.w;
        }
        unsigned long long packed = 0;
        const float4 kept = round_quad(sum, packed, r.err);
        v[at] = kept;
#pragma unroll
        for (int k = 1; k < PCARDS; ++k) put_word<PLAIN>(r.peer_ag[(r.card + k) % PCARDS] + ag0 + at, packed);
    }
    if constexpr (DIAG) phase_mid(t1);
    for (int e = tid; e < T * PQ_WORDS; e += nt) {
        const int j = e % PQ_WORDS;
        if (j < lo || j >= lo + PQ_LEN) v[e] = take_quad<PLAIN>(r.ag + ag0 + e, patience);
    }
    if constexpr (DIAG) phase_end(diag, t0, t1);
}

// Test-local clone of the production pairs<4> kernel, with the diagnostic clock calls in the same places.
static __global__ void pairs_diag(StageRing r, float* x, int T, const unsigned* tagp, int call, unsigned long long* diag) {
    const size_t in0 = size_t(call & 1) * PB_STEPS * r.pitch * PB_LEN;
    const size_t ag0 = size_t(call & 1) * r.pitch * PB_WORDS;
    const int data = gridDim.x - (r.apart ? 1 : 0);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = data * blockDim.x, lo = r.card * PB_LEN;
    float2* v = reinterpret_cast<float2*>(x);
    Patience patience(r.err);
    if (r.apart && int(blockIdx.x) == data) {
        Turns t = r.turns;
        t.tag = tagp;
        witness_apart(t, r.card, PCARDS, call & 1, call, patience);
        return;
    }
    unsigned long long t0 = 0, t1 = 0;
    phase_start(t0);
    for (int e = tid; e < PB_STEPS * T * PB_LEN; e += nt) {
        const int row = e / PB_LEN, j = e - row * PB_LEN, s = row / T, t = row - s * T;
        const int c = (r.card + PB_STEPS - s) % PCARDS;
        const float2 mine = v[size_t(t) * PB_WORDS + c * PB_LEN + j];
        put_pair<AT_SUM>(r.peer_in[c] + in0 + (size_t(s) * r.pitch + t) * PB_LEN + j, mine.x, mine.y, r.err, !r.apart && !t && !j);
    }
    for (int e = tid; e < T * PB_LEN; e += nt) {
        const int t = e / PB_LEN, j = e - t * PB_LEN;
        const size_t at = size_t(t) * PB_WORDS + lo + j;
        float2 sum = v[at];
#pragma unroll
        for (int s = 0; s < PB_STEPS; ++s) {
            const float2 other = take_pair<AT_SUM>(r.in + in0 + (size_t(s) * r.pitch + t) * PB_LEN + j, patience, !r.apart && !t && !j);
            sum.x += other.x; sum.y += other.y;
        }
        v[at] = sum;
#pragma unroll
        for (int k = 1; k < PCARDS; ++k) put_pair(r.peer_ag[(r.card + k) % PCARDS] + ag0 + at, sum.x, sum.y, r.err);
    }
    phase_mid(t1);
    for (int e = tid; e < T * PB_WORDS; e += nt) {
        const int j = e % PB_WORDS;
        if (j < lo || j >= lo + PB_LEN) v[e] = take_pair(r.ag + ag0 + e, patience);
    }
    phase_end(diag, t0, t1);
}

inline size_t quad_in_words(int pitch) { return size_t(2) * PB_STEPS * pitch * PQ_LEN; }
inline size_t quad_ag_words(int pitch) { return size_t(2) * pitch * PQ_WORDS; }
inline void quad_clear(const StageRing& r) {
    if (cudaMemset(r.in, 0, quad_in_words(r.pitch) * 8) != cudaSuccess || cudaMemset(r.ag, 0, quad_ag_words(r.pitch) * 8) != cudaSuccess ||
        cudaStreamSynchronize(0) != cudaSuccess)
        throw std::runtime_error("ds41 payload ring: clear");
    turns_clear(r.turns, 2);
}
inline int payload_blocks(int T, bool apart) { return std::min(40, T * (N / 2) / 256) + (apart ? 1 : 0); }

// Device-side converter probe: returns each half bit pattern, or 0x10000 when the conversion rejects the value.
static __global__ void conv_half_probe(const float* in, unsigned* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned short h = 0;
        out[i] = f32_to_half_bits(in[i], h) ? unsigned(h) : 0x10000u;
    }
}
inline void check_payload_ring(const StageRing& r, float* x, int T, const unsigned* tag, int call) {
    if (r.count != PCARDS || r.card < 0 || r.card >= PCARDS || T < 1 || T > r.pitch || call < 0 || call >= 255 || !r.in || !r.ag || !r.err || !tag || !x)
        throw std::runtime_error("ds41 payload ring: invalid geometry or buffers");
    for (int c = 0; c < PCARDS; ++c)
        if (!r.peer_in[c] || !r.peer_ag[c]) throw std::runtime_error("ds41 payload ring: a peer's buffers missing");
}
inline void launch_quad(const StageRing& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st) {
    check_payload_ring(r, x, T, tag, call);
    sum_quad<false><<<payload_blocks(T, r.apart), 256, 0, st>>>(r, x, T, tag, call, nullptr);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void launch_quad_diag(const StageRing& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st, unsigned long long* diag) {
    check_payload_ring(r, x, T, tag, call);
    if (!diag) throw std::runtime_error("ds41 payload ring: no diagnostic buffer");
    sum_quad<true><<<payload_blocks(T, r.apart), 256, 0, st>>>(r, x, T, tag, call, diag);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void launch_pairs_diag(const StageRing& r, float* x, int T, const unsigned* tag, int call, cudaStream_t st, unsigned long long* diag) {
    check_payload_ring(r, x, T, tag, call);
    if (!diag) throw std::runtime_error("ds41 payload ring: no diagnostic buffer");
    pairs_diag<<<payload_blocks(T, r.apart), 256, 0, st>>>(r, x, T, tag, call, diag);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}   // anonymous namespace
