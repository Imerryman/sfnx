// CPU only; uses the engine's page geometry and pool sizing. No CUDA context or model load.
// kv_capacity [--legacy] [ARENA_BASE_PAGES ARENA_CAP_PAGES] (four-card prod startup line, when available).
#include "../src/kernels.hpp"
#include "../src/kv_capacity.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    using namespace fnx;
    static_assert(!FNX_35B && !FNX_27B && !FNX_NANO && !FNX_DS41, "Flash-Next report");
    const bool legacy = argc > 1 && !std::strcmp(argv[1], "--legacy");
    if (legacy) { --argc; ++argv; }
    if (argc != 1 && argc != 3) return 2;
    const int ctx = 262144, lanes = 6;
    for (int which = 0; which < 3; ++which) {
        if ((which < 2 && NCARD != 4) || (which == 2 && NCARD != 2)) continue;
        const int lo = which == 2 ? 34 : 0, hi = which == 1 ? 34 : NL;
        const KvLayerSlots k{lo, hi, which != 1};
        const int slots = legacy ? KVP_SLOTS : k.count();
        const size_t page = slots * kvp_slot(0, true) * 2;
        const int budget_slots = legacy ? KVP_SLOTS : kv_pipeline_slots(lo, hi);
        const int cp = kv_context_pages(ctx, KVP_POS, (double) kvp_page(0, false) / (budget_slots * kvp_slot(0, true)));
        const int block = kv_lane_pages(page, 8192, lo, hi);
        const int np = cp + (lanes - 1) * block;
        const int total = (cp - lanes) * KVP_POS; // one look-ahead page per lane
        const int each = std::min(ctx, (cp / lanes - 1) * KVP_POS);
        std::printf("%s: %d cards layers [%d,%d), %zu B/page, %d context pages, %d pages/lane block, %d allocated pages, %.2f MiB/card; usable total %d, equal 6-lane %d/lane\n",
                    which == 0 ? "four-card fixed (arena off)" : which == 1 ? "first" : "last", NCARD, lo, hi, page, cp, block, np,
                    np * (double) page / 1048576, total, each);
        if (which == 0 && argc == 3) {
            for (int a = 1; a <= 2; ++a) {
                const int pages = std::atoi(argv[a]) - (lanes - 1) * block;
                std::printf("prod arena %s: usable pool total %d, configured total %d, equal 6-lane %d/lane (configured cap %d)\n", a == 1 ? "own" : "cap",
                            (pages - lanes) * KVP_POS, std::min(lanes * ctx, (pages - lanes) * KVP_POS), std::min(ctx, (pages / lanes - 1) * KVP_POS), ctx);
            }
        }
    }
}
