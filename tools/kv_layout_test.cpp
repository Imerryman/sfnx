// Page addressing for every possible two-process cut, both row formats, and shuffled per-lane tables. CPU only.
#include "../src/kv_capacity.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("kv_layout_test: layout mismatch"); }
}
int main() {
    using namespace fnx;
    try {
        const KvLayerSlots full{0, NL, true};
        int all = 1;
        for (int l = 0; l < NL; ++l) all += is_attn(l);
        check(full.count() == all);
        for (int cut = 1; cut < NL; ++cut) {
            const KvLayerSlots first{0, cut, false}, last{cut, NL, true};
            check(kv_pipeline_slots(first.lo, first.hi) == kv_pipeline_slots(last.lo, last.hi));
            check(kv_pipeline_slots(first.lo, first.hi) == std::max(first.count(), last.count()));
            for (const auto k : {first, last}) {
                for (bool q8 : {false, true}) {
                    const size_t rows = 48 / NCARD * 4, width = NKVH * HD;
                    const size_t half = q8 ? rows * width / 2 + rows * width / 32 : rows * width;
                    const size_t slot = 2 * half + 48 / NCARD * 128, page = k.count() * slot;
                    // Each byte written through K, V or pooled offsets stays inside this slot of the selected page.
                    const int pt[] = {2, 0, 3, 1};
                    std::vector<int> owner(4 * k.count(), -1);
                    int local = 0;
                    for (int l = 0; l < NL; ++l) {
                        const int s = k.slot(l);
                        if (l < k.lo || l >= k.hi || !is_attn(l)) { check(s == -1); continue; }
                        check(s == local++);
                        for (int p = 0; p < 4; ++p) {
                            const size_t base = pt[p] * page + s * slot;
                            check(base + half <= pt[p] * page + (s + 1) * slot);
                            check(base + 2 * half + 48 / NCARD * 128 == pt[p] * page + (s + 1) * slot);
                            const int at = pt[p] * k.count() + s;
                            check(owner[at] == -1);
                            owner[at] = l;
                        }
                    }
                    check(k.count() == std::max(1, local + (int) k.draft));
                    if (k.draft) check(k.count() - 1 == local);
                    const int block = kv_lane_pages(page * 2, 8192, k.lo, k.hi);
                    check(block > 0);
                }
            }
            int first_attn = 0;
            for (int l = 0; l < cut; ++l) first_attn += is_attn(l);
            check(first.count() + last.count() == all + (first_attn == 0 ? 1 : 0));
        }
        // Freeze production geometry and q8 rounding, independently of process compaction.
#if !FNX_35B && !FNX_27B && !FNX_NANO && !FNX_DS41
        const size_t rows = 48 / NCARD * 4;
        const size_t fp16 = 13 * (2 * rows * 512 + 48 / NCARD * 128);
        const size_t q8 = 13 * (2 * (rows * 256 + rows * 16) + 48 / NCARD * 128);
        check(kv_context_pages(262144, 192, (double) fp16 / q8) == 2506);
        check(KvLayerSlots{0, 34, false}.count() == 8);
        check(KvLayerSlots{34, NL, true}.count() == 5);
        check(kv_context_pages(262144, 192, (double) fp16 / (q8 / 13 * 8)) == 4072);
        for (int l = 0; l < NL; ++l) check(full.slot(l) == (is_attn(l) ? l / 4 : -1));
#endif
        std::puts("kv_layout_test: OK (every layer cut, f16/q8, shuffled pages, draft slot)");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
