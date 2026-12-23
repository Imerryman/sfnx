// attn_bench: a decode window's attention over one card's K/V (k_attn_part, through attn_part_lanes), by how many positions'
// rows it loads before it stores the first (FNX_ATTN_AHEAD). For int8 and fp16 pages, short contexts (every position) and
// long ones (512 of the blocks, as the selection keeps them), 1 to 16 rows: the partials bit for bit those of one at a time,
// then the time. One card, as card 0 of the build's NCARD; no model. Exit 1 on a bit that differs
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "../src/kernels.hpp"
#include "../src/kv_capacity.hpp"

using namespace fnx;

static void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> static T* up(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    ck(cudaDeviceSynchronize(), "copy");
    return p;
}

int main() {
    std::mt19937 rng(5);
    std::normal_distribution<float> d(0.f, 1.f);
    auto rnd = [&](size_t n) {
        std::vector<float> h(n);
        for (float& v : h) v = d(rng);
        return h;
    };
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event"), ck(cudaEventCreate(&b), "event");
    const size_t floats = attn_scratch_floats(0);
    float* scratch = up(std::vector<float>(floats));
    float* qg = up(rnd((size_t) MAXT * NQH * 2 * HD));
    int bad = 0;
    for (const bool q8 : {true, false})
        for (const int n : {300, 1500, 30000}) {
            const int pages = n / KVP_POS + 1;
            const size_t page = kvp_slot(0, q8);
            uint16_t* pool = up(std::vector<uint16_t>((size_t) pages * page));
            std::vector<int> order((size_t) pages);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            int* pt = up(order);
            const KvPages g{pt, page, kvp_rows(0), q8};
            uint16_t *kc = pool, *vc = pool + kvp_rows_halves(0, q8);
            int* at = up(std::vector<int>(1));
            for (int p = 0; p < n; p += MAXT) {
                float *k = up(rnd((size_t) MAXT * NKVH * HD)), *v = up(rnd((size_t) MAXT * NKVH * HD));
                ck(cudaMemcpy(at, &p, 4, cudaMemcpyHostToDevice), "position"), ck(cudaDeviceSynchronize(), "position");
                kv_append(k, v, kc, vc, g, 0, std::min(MAXT, n - p), at, st);
                ck(cudaStreamSynchronize(st), "rows"), cudaFree(k), cudaFree(v);
            }
            // the rows at the last positions, each with every position up to its own, or 512 blocks of them, this card's
            std::vector<int> pos((size_t) MAXT), cells((size_t) MAXT * qsa_maxsel()), count((size_t) MAXT, -1);
            for (int t = 0; t < MAXT; ++t) {
                pos[(size_t) t] = n - MAXT + t;
                const int blocks = (pos[(size_t) t] + 1) / 4;
                if (blocks <= QSA_TOP_K / 4) continue;
                std::vector<int> all((size_t) blocks);
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                std::sort(all.begin(), all.begin() + QSA_TOP_K / 4);
                int m = 0;
                for (int j = 0; j < QSA_TOP_K / 4; ++j)
                    if (kv_card(all[(size_t) j]) == 0)
                        for (int k = 0; k < 4; ++k) cells[(size_t) t * qsa_maxsel() + m++] = kv_local_block(all[(size_t) j]) * 4 + k;
                count[(size_t) t] = m;
            }
            int *dpos = up(pos), *dcells = up(cells), *dcount = up(count);
            std::vector<const int*> rows(2 * MAXT);
            for (int t = 0; t < MAXT; ++t) rows[(size_t) t] = dpos + t, rows[(size_t) MAXT + t] = pt;
            const int** drows = up(rows);
            const LaneRows lr{drows, drows + MAXT};
            for (const int T : {1, 2, 3, 4, 6, 8, 12, 16}) {
                std::vector<float> want;
                std::printf("%s, %5d positions, %2d rows:", q8 ? "int8" : "fp16", n, T);
                for (const int ahead : {1, 8, 16, 32}) {
                    attn_ahead(ahead);
                    ck(cudaMemset(scratch, 0, floats * 4), "clear"), ck(cudaDeviceSynchronize(), "clear");
                    attn_part_lanes(qg, kc, vc, g, lr, T, scratch, st, dcells, dcount, 0);
                    ck(cudaStreamSynchronize(st), "attention");
                    std::vector<float> got(floats);
                    ck(cudaMemcpy(got.data(), scratch, floats * 4, cudaMemcpyDeviceToHost), "back");
                    if (ahead == 1) want = got;
                    const bool same = !std::memcmp(got.data(), want.data(), floats * 4);
                    bad += !same;
                    ck(cudaEventRecord(a, st), "event");
                    for (int i = 0; i < 100; ++i) attn_part_lanes(qg, kc, vc, g, lr, T, scratch, st, dcells, dcount, 0);
                    ck(cudaEventRecord(b, st), "event"), ck(cudaEventSynchronize(b), "sync");
                    float ms;
                    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
                    std::printf("  %d: %5.1f us%s", ahead, 10 * ms, same ? "" : " OTHER BITS");
                }
                std::puts("");
            }
            cudaFree(pool), cudaFree(pt), cudaFree(at), cudaFree(dpos), cudaFree(dcells), cudaFree(dcount), cudaFree(drows);
        }
    std::puts(bad ? "WRONG" : "the same partials, bit for bit");
    return bad ? 1 : 0;
}
