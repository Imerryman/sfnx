// Page addressing for every possible two-process cut, both row formats, and shuffled per-lane tables. CPU only.
#include "../src/kv_capacity.hpp"
#include "../src/kernels.hpp"
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("kv_layout_test: layout mismatch"); }

// Only local layers have buffers, as in an actual staged engine. Call the production span builder directly.
void saved_spans(const fnx::KvLayerSlots& layout) {
    using namespace fnx;
    struct Weights { int nv() const { return 1; } int conv_ch() const { return 1; } } w;
    struct Card {
        std::vector<uint16_t*> qsa_ring = std::vector<uint16_t*>(NL, nullptr);
        std::vector<float*> S = std::vector<float*>(NL, nullptr), chist = std::vector<float*>(NL, nullptr);
        float* ple_hist;
        uint16_t *mtp_qsa_ring, *pool;
        struct { size_t page = 128; } pg;
    } b;
    std::vector<uint16_t> ring(2048 * 128), pool(4 * b.pg.page);
    std::vector<float> core(HS * HS), conv(6), ple(9 * D);
    b.ple_hist = ple.data();
    b.mtp_qsa_ring = layout.draft ? ring.data() : nullptr;
    b.pool = pool.data();
    for (int l = layout.lo; l < layout.hi; ++l) {
        if (is_attn(l)) b.qsa_ring[l] = ring.data();
        else { b.S[l] = core.data(); b.chist[l] = conv.data(); }
    }
    for (bool kv : {false, true}) for (unsigned half : {0u, 1u}) {
        const auto spans = kv_state_pieces(layout, b, w, layout.draft, 193, kv, half, {2, 0, 3}, 2048, 192);
        size_t at = 0;
        auto expect = [&](void* p, size_t bytes) {
            check(at < spans.size() && spans[at].first == p && spans[at].second == bytes);
            ++at;
        };
        for (int l = 0; l < NL; ++l) {
            if (l < layout.lo || l >= layout.hi) continue;
            if (is_attn(l)) expect(ring.data(), ring.size() * 2);
            else { expect(core.data(), core.size() * 4); expect(conv.data() + 3 * half, 12); }
        }
        expect(ple.data(), ple.size() * 4);
        if (layout.draft) expect(ring.data(), ring.size() * 2);
        if (kv) { expect(pool.data() + 2 * b.pg.page, b.pg.page * 2); expect(pool.data(), b.pg.page * 2); }
        check(at == spans.size());
        for (const auto& span : spans) check(span.first != nullptr && span.second > 0);
    }
}
}
// A lane's own block that an arena lent the room for, through a reset, a give-back and a second lend: what lies under it is
// never given back, so no expert is copied over the lane's states (Engine::add_lane, arena_reclaim).
static void lane_blocks() {
    using namespace fnx;
    struct Lane { int block0 = -1, block_n = 0; std::vector<int> pages; };
    constexpr int OWN = 10;
    std::vector<Lane> lanes(1);
    lanes[0].pages = {0, 1, 2, 3, 4, 5, 6, 7};
    check(kv_pool_top(OWN, lanes) == OWN);
    check(kv_block_start({8, 9}, 4, OWN) == -1);        // no run: the arena lends the block's pages at its top
    lanes.push_back({OWN, 4, {}});
    check(kv_pool_top(OWN, lanes) == 14);
    lanes[1].pages = {8, 9, 14, 15, 16};                // its conversation, past the block after a second lend
    check(kv_pool_top(OWN, lanes) == 17);
    lanes[1].pages.clear();                             // reset: the block stays where it is
    lanes[0].pages.clear();
    check(kv_pool_top(OWN, lanes) == 14);
    lanes[0].pages = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14};   // and the next lend goes on from its end
    check(kv_pool_top(OWN, lanes) == 15);
    // among free pages the highest of the pool's own; past them the lowest lent, so that the least stays lent for good
    check(kv_block_start({9, 7, 8, 1, 2, 3, 4, 5}, 3, OWN) == 7);
    check(kv_block_start({3, 2, 1, 20, 21, 22, 23, 14, 15, 16}, 3, OWN) == 1);
    check(kv_block_start({1, 2, 20, 21, 22, 23, 14, 15, 16}, 3, OWN) == 14);
    check(kv_block_start({8, 9, 10, 11, 20, 21, 22}, 3, OWN) == 8);
    check(kv_block_start({5, 6, 9}, 3, INT32_MAX) == -1 && kv_block_start({5, 6, 7, 11, 12, 13}, 3, INT32_MAX) == 11);
}
int main() {
    using namespace fnx;
    try {
        lane_blocks();
        const KvLayerSlots full{0, NL, true};
        int all = 1;
        for (int l = 0; l < NL; ++l) all += is_attn(l);
        check(full.count() == all);
#if !FNX_NANO && !FNX_DS41 && !FNX_27B
        check(full.count() == KVP_SLOTS);
        // FNX_QSA_SPLIT: from the first row on that sees more blocks than are kept, to the last one whose blocks' numbers fit in 16 bits
        check(!qsa_split_takes(QSA_TOP_K + 3) && qsa_split_takes(QSA_TOP_K + 4));
        check(qsa_split_takes(QSA_SPLIT_END + 3) && (QSA_SPLIT_END + 3) / 4 - 1 == UINT16_MAX && !qsa_split_takes(QSA_SPLIT_END + 4));
        for (bool q8 : {false, true}) for (int c=0;c<NCARD;++c) {
            check(kvp_page(c,q8) == kvp_page(0,q8));
            check(kvp_page(c,q8) == (size_t) full.count() * kvp_slot(c,q8));
        }
#endif
        saved_spans(full);
        for (int cut = 1; cut < NL; ++cut) {
            const KvLayerSlots first{0, cut, false}, last{cut, NL, true};
            check(kv_pipeline_slots(first.lo, first.hi) == kv_pipeline_slots(last.lo, last.hi));
            check(kv_pipeline_slots(first.lo, first.hi) == std::max(first.count(), last.count()));
            bool refused=false;
            try { (void) first.draft_slot(); } catch(const std::runtime_error&) { refused=true; }
            check(refused);
            check(last.draft_slot()==last.count()-1);
            for (const auto k : {first, last}) {
                saved_spans(k);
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
        std::puts("kv_layout_test: OK (every layer cut, f16/q8, shuffled pages, draft slot, local saved-state spans)");
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
