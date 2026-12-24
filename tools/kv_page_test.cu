// The actual paged K/V append kernel: compact process pages against full pages, byte for byte, with permuted tables
// across page boundaries. All logical cards run on GPU 0, so this fits pair3 without the model.
#include "../src/kernels.hpp"
#include "../src/kv_capacity.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace fnx;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* alloc(size_t n) { T* p; ck(cudaMalloc(&p, n * sizeof(T))); return p; }
}
int main() {
    try {
        for (bool q8 : {false, true}) {
            for (const KvLayerSlots k : {KvLayerSlots{0, 34, false}, KvLayerSlots{34, NL, true}}) {
                const size_t slot = kvp_slot(0, q8), half = kvp_rows_halves(0, q8);
                const size_t small_page = slot * k.count(), full_page = slot * KVP_SLOTS;
                uint16_t* small = alloc<uint16_t>(3 * small_page);
                uint16_t* full = alloc<uint16_t>(3 * full_page);
                int *pt = alloc<int>(3), *pos = alloc<int>(1);
                const int table[] = {2, 0, 1};
                ck(cudaMemcpy(pt, table, sizeof table, cudaMemcpyHostToDevice));
                float* input = alloc<float>(2 * MAXT * NKVH * HD);
                std::vector<float> host(2 * MAXT * NKVH * HD);
                for (size_t i = 0; i < host.size(); ++i) host[i] = ((int) (i % 997) - 498) * .007f;
                ck(cudaMemcpy(input, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
                KvPages sg{pt, small_page, kvp_rows(0), q8}, fg{pt, full_page, kvp_rows(0), q8};
                for (int c = 0; c < NCARD; ++c) {
                    ck(cudaMemset(small, 0xa5, 3 * small_page * 2));
                    ck(cudaMemset(full, 0xa5, 3 * full_page * 2));
                    for (int l = 0; l <= NL; ++l) {
                        const int s = l == NL ? (k.draft ? k.count() - 1 : -1) : k.slot(l);
                        if (s < 0) continue;
                        const int f = l == NL ? KVP_SLOTS - 1 : l / 4;
                        for (int p = 0; p < 3 * KVP_POS; p += MAXT) {
                            ck(cudaMemcpy(pos, &p, sizeof p, cudaMemcpyHostToDevice));
                            kv_append(input, input + MAXT * NKVH * HD, small + s * slot, small + s * slot + half, sg, c, MAXT, pos, nullptr);
                            kv_append(input, input + MAXT * NKVH * HD, full + f * slot, full + f * slot + half, fg, c, MAXT, pos, nullptr);
                        }
                    }
                    ck(cudaDeviceSynchronize());
                    std::vector<uint16_t> a(3 * small_page), b(3 * full_page);
                    ck(cudaMemcpy(a.data(), small, a.size() * 2, cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(b.data(), full, b.size() * 2, cudaMemcpyDeviceToHost));
                    for (int l = 0; l <= NL; ++l) {
                        const int s = l == NL ? (k.draft ? k.count() - 1 : -1) : k.slot(l);
                        if (s < 0) continue;
                        const int f = l == NL ? KVP_SLOTS - 1 : l / 4;
                        for (int p = 0; p < 3; ++p)
                            if (std::memcmp(a.data() + p * small_page + s * slot, b.data() + p * full_page + f * slot, slot * 2))
                                throw std::runtime_error("kv_page_test: compact/full bytes differ");
                    }
                }
                ck(cudaFree(input)); ck(cudaFree(pos)); ck(cudaFree(pt)); ck(cudaFree(full)); ck(cudaFree(small));
            }
        }
        std::puts("kv_page_test: OK (f16/q8, both processes, every card, permuted pages)");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
