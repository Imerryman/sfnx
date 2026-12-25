// A long prompt chunk's rows dealt out between the cards (src/pf_rows.cuh, FNX_PF_HC_ROWS=2 and 3) on NCARD cards, without a model:
//   halves     two chunks whose half rounds run beside each other's work, on two streams a card and in the order in which the prompt path launches them (prefill.cu, behind).
//              A card makes a chunk's output, gets the sum of its own rows, makes something of them and takes everybody's. Every card ends with the same bits, every row is
//              what its card made of the true sum within the roundings on the way, and what was picked for it comes through whole. As fp16 and as 8-bit blocks
//   attention  the cards' partial results of a chunk's attention as fp16 (attn_prompt_pack, FNX_PF_ATT_F16), merged: what the fp32 ones give, within the rounding of V's own type,
//              a card with none of a row's positions among them
//   first      before all of that, as nothing of cuBLAS is on the cards yet: the first prompt that stood still for good (2026-12-25), 256 rows in two chunks, 32 rows a card. A card's
//              product comes behind its part of the sum, and its launch loads a kernel, which holds the thread until the card is idle. With every card's part launched before any
//              product (prefill.cu, ring_goes) the thread is through
// `pf_rows_test held` does that alone and as it was, a card's part and its product in one round over the cards: the thread has to be held then, or `first` shows nothing on this box.
// Exit 1 at the first that is not so.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/kernels.hpp"
#include "../src/modules.hpp"
#include "../src/pf_rows.cuh"

using namespace fnx;

namespace {

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
__host__ __device__ inline unsigned stirred(unsigned a) {
    a ^= a >> 16, a *= 0x7feb352du, a ^= a >> 15, a *= 0x846ca68bu;
    return a ^ a >> 16;
}
__host__ __device__ inline unsigned drawn(int a, int b, int c, unsigned e) { return stirred(e * 31u + stirred((unsigned) (a * 1009 + b * 101 + c))); }
// what card c has at value e of chunk j's output in half h (-2 to 2), and word k of what a row's card picks for it before half h
__host__ __device__ inline float given(int c, int h, int j, unsigned e) { return (float) ((int) (drawn(c, h, j, e) % 4001u) - 2000) * 1e-3f; }
__host__ __device__ inline unsigned pick(int h, int j, unsigned k) { return drawn(77, h, j, k) & 0x3fffffffu; }   // (any of them a finite float)

static __global__ void k_give(float* x, int first, int n, int c, int h, int j) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) x[e] = given(c, h, j, (unsigned) (first + e));
}
// the stand-in for the hyper-connection read: half of it and one more
static __global__ void k_made(const float* x, int n, float* made, __half* h) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        if (x) made[e] = .5f * x[e] + 1.f;
        if (h) h[e] = __float2half(made[e]);
    }
}
static __global__ void k_pick(int r0, int rows, int h, int j, int* topi, float* topw, float* logits) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < rows * PICK_W; e += gridDim.x * blockDim.x) {
        const int t = e / PICK_W, k = e % PICK_W;
        const unsigned v = pick(h, j, (unsigned) ((r0 + t) * PICK_W + k));
        if (k < TOPK) topi[t * TOPK + k] = (int) v;
        else if (k < 2 * TOPK) topw[t * TOPK + k - TOPK] = __uint_as_float(v);
        else logits[(size_t) t * (NEXP + 1) + NEXP] = __uint_as_float(v);
    }
}
// bad += the picks that are not every row's, and the values whose fp32 and fp16 do not belong together
static __global__ void k_look(const int* topi, const float* topw, const float* logits, int rows, int h, int j, const float* x, const __half* xh, int n, unsigned* bad) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        if (__half_as_ushort(__float2half(x[e])) != __half_as_ushort(xh[e])) atomicAdd(bad, 1u);
        if (e >= rows * PICK_W) continue;
        const int t = e / PICK_W, k = e % PICK_W;
        const unsigned got = k < TOPK ? (unsigned) topi[t * TOPK + k] : __float_as_uint(k < 2 * TOPK ? topw[t * TOPK + k - TOPK] : logits[(size_t) t * (NEXP + 1) + NEXP]);
        if (got != pick(h, j, (unsigned) e)) atomicAdd(bad, 1u);
    }
}
// a card that is late with its work
static __global__ void k_idle(unsigned clocks) {
    const long long t0 = clock64();
    while (clock64() - t0 < clocks) {}
}

struct Ring {
    __half *send = nullptr, *in[NCARD - 1][2] = {}, *ag[2] = {};
    __half *nin[NCARD - 1][2] = {}, *nag[2] = {};
    unsigned *flags = nullptr, *nflags = nullptr;
    int next_dev = 0;
    std::vector<PfRingOp> deal[2];
    unsigned *picks[2] = {}, *npicks[2] = {};
};
struct Card {
    cudaStream_t st = nullptr, rs = nullptr;   // the work's; the rounds', which has priority
    cudaEvent_t go[2], done[2];
    Ring r[2];
    float *x[2] = {}, *made = nullptr, *mixed = nullptr;
    __half* xh = nullptr;
    RowPicks own, all;
    unsigned *err = nullptr, *bad = nullptr;
    unsigned seq = 0, last[2] = {};
    std::vector<__half*> kept;   // what the halves took, one after the other
};
constexpr int ROWS = 4096, HALVES = 4;
std::vector<Card> cards((size_t) NCARD);
void on(int c) { ckc(cudaSetDevice(c), "set"); }
template <class T> T* room(size_t n) {   // zeroed, for good
    void* p = nullptr;
    ckc(cudaMalloc(&p, n * sizeof(T)), "malloc"), ckc(cudaMemset(p, 0, n * sizeof(T)), "memset"), ckc(cudaDeviceSynchronize(), "memset");
    return static_cast<T*>(p);
}

void set_up() {
    for (int c = 0; c < NCARD; ++c) {
        on(c);
        for (int k = 0; k < NCARD; ++k)
            if (k != c) ckc(cudaDeviceEnablePeerAccess(k, 0), "peer access");
        load_modules();   // (a first launch out of a module waits for the card, and this one may be waiting for another)
        Card& a = cards[(size_t) c];
        int least = 0, greatest = 0;
        ckc(cudaDeviceGetStreamPriorityRange(&least, &greatest), "priorities");
        ckc(cudaStreamCreateWithFlags(&a.st, cudaStreamNonBlocking), "stream"), ckc(cudaStreamCreateWithPriority(&a.rs, cudaStreamNonBlocking, greatest), "stream");
        const size_t share = (size_t) (ROWS + NCARD - 1) / NCARD;
        for (int j = 0; j < 2; ++j) {
            ckc(cudaEventCreate(&a.go[j]), "event"), ckc(cudaEventCreate(&a.done[j]), "event");
            Ring& r = a.r[j];
            r.send = room<__half>(share * N), r.flags = room<unsigned>(2 * PF_RING_STEPS);
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.in[h][k] = room<__half>(share * N);
                r.ag[k] = room<__half>((size_t) ROWS * N), r.picks[k] = room<unsigned>((size_t) ROWS * PICK_W);
            }
            r.deal[0] = pf_deal_plan(NCARD, c, false), r.deal[1] = pf_deal_plan(NCARD, c, true);
            a.x[j] = room<float>((size_t) ROWS * N);
        }
        a.made = room<float>(share * N), a.mixed = room<float>((size_t) ROWS * N), a.xh = room<__half>((size_t) ROWS * N);
        a.own = {room<int>(share * TOPK), room<float>(share * TOPK), room<float>(share * (NEXP + 1))};
        a.all = {room<int>((size_t) ROWS * TOPK), room<float>((size_t) ROWS * TOPK), room<float>((size_t) ROWS * (NEXP + 1))};
        a.err = room<unsigned>(1), a.bad = room<unsigned>(1);
        for (int k = 0; k < 2 * HALVES; ++k) a.kept.push_back(room<__half>((size_t) ROWS * N));
    }
    for (int c = 0; c < NCARD; ++c)
        for (int j = 0; j < 2; ++j) {
            Ring& r = cards[(size_t) c].r[j];
            const Ring& n = cards[(size_t) ((c + 1) % NCARD)].r[j];
            for (int k = 0; k < 2; ++k) {
                for (int h = 0; h < NCARD - 1; ++h) r.nin[h][k] = n.in[h][k];
                r.nag[k] = n.ag[k], r.npicks[k] = n.picks[k];
            }
            r.nflags = n.flags, r.next_dev = (c + 1) % NCARD;
        }
}

// what the prompt path does behind half h of chunk j (h 0: before the first): prefill.cu, behind
enum class Phase { Sum, Read, Gather };
void behind(int c, int j, int C, int h, bool q8, Phase phase) {
    on(c);
    Card& a = cards[(size_t) c];
    Ring& r = a.r[j];
    if (phase == Phase::Sum) {
        ckc(cudaEventRecord(a.go[j], a.st), "go"), ckc(cudaStreamWaitEvent(a.rs, a.go[j], 0), "go");
        if (h) pf_ring_half(r, c, false, a.x[j], C, ++a.seq, false, q8, a.err, a.rs);
        return;
    }
    if (phase == Phase::Read && h < HALVES) {
        const int part = pf_ring_part(NCARD, c), r0 = row_lo(C, part), nr = row_lo(C, part + 1) - r0;
        const unsigned seq = a.last[j] = ++a.seq;
        if (!h) k_give<<<grid_for((size_t) nr * N), 256, 0, a.rs>>>(a.made, r0 * N, nr * N, 99, 0, j);
        k_made<<<grid_for((size_t) nr * N), 256, 0, a.rs>>>(h ? a.x[j] + (size_t) r0 * N : nullptr, nr * N, a.made, pf_rows_at(r, seq, (size_t) r0, q8));
        pf_rows_in(r, seq, a.made, (size_t) r0, nr, q8, a.rs);
        k_pick<<<grid_for((size_t) nr * PICK_W), 256, 0, a.rs>>>(r0, nr, h, j, a.own.topi, a.own.topw, a.own.logits);
        pf_picks_in(r, seq, a.own, (size_t) r0, nr, a.rs);
    }
    if (phase == Phase::Gather) {
        if (h < HALVES) pf_ring_half(r, c, true, nullptr, C, a.last[j], true, q8, a.err, a.rs);
        ckc(cudaEventRecord(a.done[j], a.rs), "done");
    }
}

// whether the thread that launches it all is through within ten seconds. together: each card's product right behind its part of the sum
bool first(bool together) {
    constexpr int C = 128;
    std::vector<cublasHandle_t> blas((size_t) NCARD);
    std::vector<float*> W, out;
    for (int c = 0; c < NCARD; ++c) {
        on(c);
        check(cublasCreate(&blas[(size_t) c]) == CUBLAS_STATUS_SUCCESS && cublasSetStream(blas[(size_t) c], cards[(size_t) c].rs) == CUBLAS_STATUS_SUCCESS, "cublas");
        W.push_back(room<float>((size_t) N * (NEXP + 1))), out.push_back(room<float>((size_t) C * (NEXP + 1)));
    }
    const auto through = std::make_shared<std::atomic<int>>(0);   // 1: it is, 2: with an error
    std::thread([=] {
        try {
            const auto part = [&](int c, int j) {
                Card& a = cards[(size_t) c];
                on(c);
                k_give<<<grid_for((size_t) C * N), 256, 0, a.st>>>(a.x[j], 0, C * N, c, 0, j);
                ckc(cudaEventRecord(a.go[j], a.st), "go"), ckc(cudaStreamWaitEvent(a.rs, a.go[j], 0), "go");
                pf_ring_half(a.r[j], c, false, a.x[j], C, ++a.seq, false, false, a.err, a.rs);
            };
            const auto product = [&](int c, int j) {   // the router's, over the card's rows
                on(c);
                const float one = 1.f, none = 0.f;
                const int part = pf_ring_part(NCARD, c), r0 = row_lo(C, part), nr = row_lo(C, part + 1) - r0;
                check(cublasSgemm(blas[(size_t) c], CUBLAS_OP_T, CUBLAS_OP_N, NEXP + 1, nr, N, &one, W[(size_t) c], N, cards[(size_t) c].x[j] + (size_t) r0 * N, N, &none, out[(size_t) c],
                                  NEXP + 1) == CUBLAS_STATUS_SUCCESS, "sgemm");
            };
            for (int j = 0; j < 2; ++j) {
                if (together)
                    for (int c = 0; c < NCARD; ++c) part(c, j), product(c, j);
                else
                    pf_beside_submit(NCARD, [&](int c) { part(c, j); }, [&](int c) { product(c, j); }, [](int) {}, [&](int c, bool) {
                        on(c);
                        Card& a = cards[(size_t) c];
                        pf_ring_release(a.r[j], false, a.seq, a.rs);
                    });
            }
            *through = 1;
        } catch (const std::exception& e) {
            std::printf("FAIL %s\n", e.what()), std::fflush(stdout), *through = 2;
        }
    }).detach();
    for (const auto t0 = std::chrono::steady_clock::now(); !*through && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10);) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    check(*through != 2, "the first products");
    if (*through)
        for (int c = 0; c < NCARD; ++c) on(c), ckc(cudaDeviceSynchronize(), "the first products");
    return *through;
}

void halves(int first_rows, int second_rows, bool q8, unsigned draw) {
    const int rows[] = {first_rows, second_rows};
    const std::string when = std::to_string(first_rows) + " and " + std::to_string(second_rows) + " rows " + (q8 ? "in 8 bits" : "as fp16");
    const int late = (int) (draw % (unsigned) NCARD);
    const auto t0 = std::chrono::steady_clock::now();
    const auto round = [&](int j, int h) {
        pf_beside_submit(NCARD, [&](int c) { behind(c, j, rows[j], h, q8, Phase::Sum); }, [&](int c) { behind(c, j, rows[j], h, q8, Phase::Read); },
                         [&](int c) { behind(c, j, rows[j], h, q8, Phase::Gather); }, [&](int c, bool gather) {
            on(c);
            Card& a = cards[(size_t) c];
            if (gather ? h < HALVES : h != 0) pf_ring_release(a.r[j], gather, a.seq, a.rs);
        });
    };
    for (int j = 0; j < 2; ++j) round(j, 0);
    for (int h = 0; h < HALVES; ++h)
        for (int j = 0; j < 2; ++j) {
            const int C = rows[j];
            for (int c = 0; c < NCARD; ++c) {
                on(c);
                Card& a = cards[(size_t) c];
                pf_beside_take([&] { ckc(cudaStreamWaitEvent(a.st, a.done[j], 0), "done"); }, [&] {
                    pf_rows_out(a.r[j], a.last[j], C, q8, a.xh, a.mixed, a.st);
                    pf_picks_out(a.r[j], a.last[j], C, a.all, a.st);
                });
                k_look<<<grid_for((size_t) C * N), 256, 0, a.st>>>(a.all.topi, a.all.topw, a.all.logits, C, h, j, a.mixed, a.xh, C * N, a.bad);
                ckc(cudaMemcpyAsync(a.kept[(size_t) (2 * h + j)], a.xh, (size_t) C * N * sizeof(__half), cudaMemcpyDeviceToDevice, a.st), "keep");
                if (c == late) k_idle<<<1, 1, 0, a.st>>>(1000000u * (1u + draw % 7u));   // 0.7 to 5 ms
                k_give<<<grid_for((size_t) C * N), 256, 0, a.st>>>(a.x[j], 0, C * N, c, h, j);
            }
            round(j, h + 1);
        }
    for (int c = 0; c < NCARD; ++c) {
        Card& a = cards[(size_t) c];
        on(c);
        // a wait on another card has no limit of its own: whoever stands still is said so, not waited for
        while (cudaStreamQuery(a.rs) == cudaErrorNotReady || cudaStreamQuery(a.st) == cudaErrorNotReady)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) std::printf("FAIL card %d stands still, %s\n", c, when.c_str()), std::fflush(stdout), std::_Exit(1);
        ckc(cudaStreamSynchronize(a.rs), "rounds"), ckc(cudaStreamSynchronize(a.st), "work");
        unsigned bad[2] = {};
        ckc(cudaMemcpy(&bad[0], a.bad, 4, cudaMemcpyDeviceToHost), "bad"), ckc(cudaMemcpy(&bad[1], a.err, 4, cudaMemcpyDeviceToHost), "err");
        check(!bad[0], std::to_string(bad[0]) + " picks or values on card " + std::to_string(c) + " are not what they should be, " + when);
        check(!bad[1], "error bits " + std::to_string(bad[1]) + " on card " + std::to_string(c) + ", " + when);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // the roundings of partial sums up to 2 (NCARD - 1), halved, then the row's own up to 1 + NCARD: as fp16, or in steps of its block's 127th
    const float sums = .002f * NCARD, most = q8 ? sums + (1.f + NCARD) / 254.f + .003f : sums;
    float worst = 0.f;
    for (int h = 0; h < HALVES; ++h)
        for (int j = 0; j < 2; ++j) {
            const int C = rows[j];
            std::vector<unsigned short> first((size_t) C * N), other(first.size());
            for (int c = 0; c < NCARD; ++c) {
                ckc(cudaMemcpy((c ? other : first).data(), cards[(size_t) c].kept[(size_t) (2 * h + j)], first.size() * 2, cudaMemcpyDeviceToHost), "kept");
                check(!c || !std::memcmp(first.data(), other.data(), first.size() * 2), "cards 0 and " + std::to_string(c) + " have other rows in half " + std::to_string(h) + " of chunk " + std::to_string(j) + ", " + when);
            }
            for (size_t e = 0; e < first.size(); e += 7) {
                float want = 0.f;
                if (h)
                    for (int c = 0; c < NCARD; ++c) want += given(c, h - 1, j, (unsigned) e);
                want = h ? .5f * want + 1.f : given(99, 0, j, (unsigned) e);
                const float off = std::fabs(__half2float(__ushort_as_half(first[e])) - want);
                worst = std::max(worst, off);
                check(off <= most, "row " + std::to_string(e / N) + ", value " + std::to_string(e % N) + " in half " + std::to_string(h) + " of chunk " + std::to_string(j) + " is " + std::to_string(off) + " off, " + when);
            }
        }
    std::vector<float> x((size_t) std::max(first_rows, second_rows) * N);
    for (int c = 0; c < NCARD; ++c)   // behind the last half a card keeps the sum of its own rows
        for (int j = 0; j < 2; ++j) {
            const int C = rows[j];
            const int part = pf_ring_part(NCARD, c);
            const size_t lo = (size_t) row_lo(C, part) * N, hi = (size_t) row_lo(C, part + 1) * N;
            ckc(cudaMemcpy(x.data() + lo, cards[(size_t) c].x[j] + lo, (hi - lo) * 4, cudaMemcpyDeviceToHost), "sums");
            for (size_t e = lo; e < hi; e += 7) {
                float want = 0.f;
                for (int k = 0; k < NCARD; ++k) want += given(k, HALVES - 1, j, (unsigned) e);
                check(std::fabs(x[e] - want) <= sums, "card " + std::to_string(c) + "'s own sum of value " + std::to_string(e) + ", " + when);
            }
        }
    std::printf("halves: %s, %d halves of two chunks, card %d late: %.1f ms, the same bits on every card, at most %.4f off: ok\n", when.c_str(), HALVES, late, ms, worst);
}

// A host launch error after card zero's gather is queued must leave its stream able to drain.
void gather_failure() {
    struct LaunchFailed {};
    const unsigned seq = ++cards[0].seq;
    try {
        pf_beside_submit(NCARD, [](int) {}, [](int) {}, [&](int c) {
            if (c == 1) throw LaunchFailed{};
            on(c);
            Card& a = cards[(size_t) c];
            pf_ring_half(a.r[0], c, true, nullptr, 128, seq, false, false, a.err, a.rs);
        }, [&](int c, bool gather) {
            on(c);
            Card& a = cards[(size_t) c];
            pf_ring_release(a.r[0], gather, seq, a.rs);
        });
        check(false, "a gather launch error did not propagate");
    } catch (const LaunchFailed&) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (int c = 0; c < NCARD; ++c) {
            on(c);
            cudaError_t status;
            while ((status = cudaStreamQuery(cards[(size_t) c].rs)) == cudaErrorNotReady) {
                check(std::chrono::steady_clock::now() < deadline, "a peer stayed blocked after a gather launch error");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ckc(status, "gather launch error");
        }
    }
}

// a head's partial result: the sum of weights and their maximum, and the weighted sum of V rows of up to 4. One in five of a card's rows has no positions there
static __global__ void k_partial(float* part, int n, int wide, int c, int heads) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        const int r = e / wide, i = e % wide, t = r / heads;
        const bool none = drawn(c, 5, 5, (unsigned) t) % 5u == 0u;
        const float z = none ? 0.f : .1f + (float) (drawn(c, 6, 6, (unsigned) r) % 3000u) * .01f;
        part[e] = i == HD ? (none ? -INFINITY : (float) (drawn(c, 7, 7, (unsigned) r) % 1000u) * .01f - 5.f) : i == HD + 1 ? z : 2.f * given(c, 8, 8, (unsigned) e) * z;
    }
}
void attention() {
    constexpr int C = 700;
    const int heads = (int) (attn_prompt_block_floats(1) / (HD + 2));
    const size_t blk = attn_prompt_block_floats(C), blk16 = attn_prompt_packed_halves(C), out = (size_t) C * heads * HD;
    std::vector<float*> part, recv, gate, a, b;
    std::vector<uint16_t*> pack, recv16;
    for (int c = 0; c < NCARD; ++c) {
        on(c);
        part.push_back(room<float>(NCARD * blk)), recv.push_back(room<float>((NCARD - 1) * blk)), gate.push_back(room<float>((size_t) C * NQH * 2 * HD));
        a.push_back(room<float>(out)), b.push_back(room<float>(out)), pack.push_back(room<uint16_t>((NCARD - 1) * blk16)), recv16.push_back(room<uint16_t>((NCARD - 1) * blk16));
        // (block k is for card k: its rows are the same ones, so whether a card has positions of one does not depend on the block)
        for (int k = 0; k < NCARD; ++k) k_partial<<<grid_for(blk), 256, 0, cards[(size_t) c].st>>>(part.back() + (size_t) k * blk, (int) blk, HD + 2, c, heads);
        k_give<<<grid_for((size_t) C * NQH * 2 * HD), 256, 0, cards[(size_t) c].st>>>(gate.back(), 0, C * NQH * 2 * HD, 9, 9, 9);
        ckc(cudaDeviceSynchronize(), "partials");
    }
    for (int c = 0; c < NCARD; ++c)
        for (int d = 1; d < NCARD; ++d) {   // as pf_attn_send has them
            const int k = (c + d) % NCARD, slot = (c - k + NCARD) % NCARD - 1;
            on(c);
            attn_prompt_pack(part[(size_t) c] + (size_t) k * blk, pack[(size_t) c] + (size_t) (d - 1) * blk16, C, cards[(size_t) c].st);
            ckc(cudaMemcpyPeerAsync(recv[(size_t) k] + (size_t) slot * blk, k, part[(size_t) c] + (size_t) k * blk, c, blk * sizeof(float), cards[(size_t) c].st), "partials");
            ckc(cudaMemcpyPeerAsync(recv16[(size_t) k] + (size_t) slot * blk16, k, pack[(size_t) c] + (size_t) (d - 1) * blk16, c, blk16 * sizeof(uint16_t), cards[(size_t) c].st), "packed");
            ckc(cudaDeviceSynchronize(), "exchange");
        }
    float worst = 0.f;
    size_t seen = 0;
    for (int c = 0; c < NCARD; ++c) {
        on(c);
        const cudaStream_t s = cards[(size_t) c].st;
        attn_prompt_merge(part[(size_t) c] + (size_t) c * blk, recv[(size_t) c], gate[(size_t) c], a[(size_t) c], C, c, s);
        attn_prompt_merge(part[(size_t) c] + (size_t) c * blk, reinterpret_cast<const float*>(recv16[(size_t) c]), gate[(size_t) c], b[(size_t) c], C, c, s, true);
        ckc(cudaDeviceSynchronize(), "merge");
        std::vector<float> x(out), y(out);
        ckc(cudaMemcpy(x.data(), a[(size_t) c], out * 4, cudaMemcpyDeviceToHost), "merged"), ckc(cudaMemcpy(y.data(), b[(size_t) c], out * 4, cudaMemcpyDeviceToHost), "merged");
        for (size_t e = 0; e < out; ++e) {
            bool any = false;
            for (int k = 0; k < NCARD && !any; ++k) any = drawn(k, 5, 5, (unsigned) (e / HD / (size_t) heads)) % 5u != 0u;
            if (!any) continue;   // (nobody has a position of that row: no such row in a prompt)
            check(std::isfinite(x[e]) && std::isfinite(y[e]), "a result that is no number, card " + std::to_string(c));
            worst = std::max(worst, std::fabs(x[e] - y[e])), ++seen;
        }
        check(worst <= .0012f, "the packed results are " + std::to_string(worst) + " off on card " + std::to_string(c));
    }
    check(seen > out, "rows with positions");
    std::printf("attention: %d rows, %d heads a card, %zu values: at most %.5f off the fp32 results: ok\n", C, heads, seen, worst);
}

}  // namespace

int main(int argc, char** argv) {
    const bool held = argc > 1 && !std::strcmp(argv[1], "held");
    try {
        int n = 0;
        ckc(cudaGetDeviceCount(&n), "cards");
        check(n >= NCARD, "wants " + std::to_string(NCARD) + " cards, there are " + std::to_string(n));
        set_up();
        if (held) {
            check(!first(true), "a card's sum and product launched together went through: cuBLAS's kernels were there (CUDA_MODULE_LOADING?), and this shows nothing");
            std::puts("held: the first products right behind each card's part of the sum: the thread has not come back in 10 s, as it stood still in the engine: ok");
            std::fflush(stdout);
            std::_Exit(0);
        }
        check(first(false), "the thread is held at a first product, though every card's part of the sum is launched");
        std::puts("first: every card's part of the sum, then the first products: through: ok");
        unsigned draw = 3;
        for (const int C : {257, 1000, 2047, ROWS, 700})
            for (const bool q8 : {false, true}) halves(C, C - 3, q8, draw += 5);
        gather_failure();
        attention();
        std::puts("pf_rows_test: ok");
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        std::fflush(stdout);
        std::_Exit(1);   // (a card may still wait for another)
    }
    std::fflush(stdout);
    std::_Exit(0);
}

FNX_CODE_MODULE
