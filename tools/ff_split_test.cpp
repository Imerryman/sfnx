// The experts' FF split (src/ff_split.hpp), on the CPU alone:
//   1. FNX_FF_BLOCKS lists: good ones parsed, bad ones refused, and this build's default split and maximum in range
//      (four cards of Flash-Next: 7,7,3,3, 8,8,2,2 and 9,9,1,1 cover the FF width in whole blocks under FF_CARD_MAX);
//   2. the auto rule on the V100 box's numbers (2 x 32 GB + 2 x 16 GB, calibrated from its 8,8,2,2 and 7,7,3,3 loads,
//      the budgets tools/split_plan prints for the GGUFs): UD-IQ4_XS fits in VRAM with every expert (7,7,3,3, the
//      smallest largest count), UD-Q4_K_XL does not (blocks in proportion: 7,7,3,3, card 2 and 3 short);
//   3. the rule's edges: equal cards split evenly, a tie goes to the most K/V room then the most even, too little
//      VRAM for anything still gives every card a block, the maximum holds.
// Exit 0 when all pass; each failure printed.
#include <cmath>
#include <unistd.h>
#include <sys/wait.h>
#include <cstdio>
#include <string>
#include <vector>

#include "../src/ff_split_gguf.hpp"
#include "../src/model.hpp"   // card_split.hpp: this build's split settings

using namespace fnx;

static int fails = 0;
static void check(bool ok, const std::string& m) {
    if (!ok) {
        std::printf("FAIL: %s\n", m.c_str());
        ++fails;
    }
}
static bool refused(const std::string& s, int n, int total, int mx) {
    try {
        parse_ff_blocks(s, n, total, mx);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

constexpr double MiB = 1024.0 * 1024.0;

// the box: cudaMemGetInfo's totals (32510 / 16160 MiB) less ~300 MiB of context before the load
static SplitBudget v100_box(double dense_mib, double block_experts_mib, double block_other_mib) {
    SplitBudget b;
    b.avail = {32210 * MiB, 32210 * MiB, 15860 * MiB, 15860 * MiB};
    b.fixed.assign(4, (dense_mib + 2800) * MiB);   // FNX_SPLIT_OVERHEAD_MIB's default
    b.block_experts = block_experts_mib * MiB;
    b.block_other = block_other_mib * MiB;
    b.reserve = 512 * MiB;
    // a 262144 context and 6 lanes (sfnx --batch 6): 1367 pages + 5 x 70 lane blocks, 838656 B a page (int8 K/V)
    b.kv_min = (1367 + 5 * 70) * 838656.0;
    b.total = 20;
    b.max_blocks = 12;
    return b;
}

static void show(const char* what, const SplitBudget& b, const SplitChoice& ch) {
    std::printf("%s: %s\n", what, describe_split(b, ch, 838656.0).c_str());
}

int main() {
    {
        SplitEnv e;
        const std::map<std::string, Tensor> empty;
        const std::vector<double> avail(NCARD, 32 * 1024 * MiB);
        const auto base = ff_split_budget(empty, avail, e);
        e.pf_mode3 = true;
        const auto beside = ff_split_budget(empty, avail, e);
        check(beside.b.fixed[0] - base.b.fixed[0] == pf_mode3_bytes(e.pf_rows) && beside.b.block_other == base.b.block_other,
              "mode 3's extra ring and scratch must be charged once per card");
    }

    // Each child derives the actual cached stage table from its environment, before any parent table is read.
    for (int side=0; side<(PROCS_IMPLEMENTED ? 3 : 1); ++side) {
        const pid_t pid=fork();
        if(pid==0) {
            unsetenv("FNX_STAGES");
            unsetenv("FNX_LAYERS");
            unsetenv("FNX_PIPE_SHM");
            unsetenv("FNX_ARENA");
            unsetenv("FNX_EXPERT_RAM_GIB");
            unsetenv("FNX_ARENA_RESERVE_MIB");
            unsetenv("FNX_AHEAD");
            if(side) {
                setenv("FNX_PIPE_SHM","/dev/shm/ff_split_config_test",1);
                setenv("FNX_LAYERS",(side==1 ? "0,34" : "34,"+std::to_string(NL)).c_str(),1);
            }
            const auto e=split_env(8192,6,true);
            const bool ok=e.max_ctx==8192 && e.lanes==6 && e.layer_lo==(side==2 ? 34 : 0) &&
                e.layer_hi==(side==1 ? 34 : NL) && e.head==(side!=1);
            // unset, one process lends and keeps its coldest 3 GiB (Flash-Next's prod); a stage has neither
            const bool def=e.lends==!side && e.ram_gib==(side || FNX_35B ? 0 : 3);
            setenv("FNX_ARENA",side ? "1" : "0",1);
            const bool asked=split_env(8192,6,true).lends==(side!=0);
            // windows ahead are the first stage's: it holds more back for their graphs, and only it
            const bool held=split_env(8192,6,true).reserve_mib==512;
            setenv("FNX_AHEAD","1",1);
            const bool ahead=split_env(8192,6,true).reserve_mib==(side==1 ? 768 : 512);
            _exit(ok && def && asked && held && ahead ? 0 : 1);
        }
        int status=0;
        check(pid>0 && waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0,"split_env derives real process layer/head ownership");
    }
    {
        std::map<std::string, Tensor> tensors;
        auto add = [&](const std::string& name, size_t bytes) { Tensor t; t.nbytes = bytes; tensors.emplace(name, t); };
        for (int l = 0; l < NL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add(p + "ffn_up_exps.weight", 100 * FF_BLOCKS);
            add(p + "ffn_up_shexp.weight", 10 * FF_BLOCKS);
            add(p + "attn_q.weight", 200 * NCARD);
            add(p + "attn_norm.weight", 20);
        }
        add("output.weight", 300 * NCARD);
        add("output_hc_norm.weight", 10);
        add("output_hc_down.weight", 10);
        add("output_hc_up.weight", 10);
        add("blk." + std::to_string(NL) + ".ffn_up_exps.weight", 17 * FF_BLOCKS);
        SplitEnv full;
        full.ram_gib = 0;
        full.block_buf_mib = 0;
        full.overhead_mib = 0;
        SplitEnv first = full, last = full;
        first.layer_hi = last.layer_lo = 34;
        first.head = false;
        const std::vector<double> avail(NCARD, 1e12);
        const auto a = ff_split_budget(tensors, avail, first), b = ff_split_budget(tensors, avail, last), all = ff_split_budget(tensors, avail, full);
        check(a.b.block_experts == 3400 && b.b.block_experts == (NL - 34) * 100, "each process budgets only its experts");
        check(a.experts_full + b.experts_full == all.experts_full, "process experts partition the full model");
        check(a.dense == 34 * 220 && b.dense == (NL - 34) * 220 + 330, "only last process budgets the head");
        check(a.b.block_other == 340 && b.b.block_other == all.b.block_other - 340, "only last process budgets draft experts");
        check(a.page_bytes < all.page_bytes && b.page_bytes < all.page_bytes, "process pages hold only owned attention and draft slots");
        std::puts("process FF budgets: owned experts/dense/shared, head/draft only last, local lane states: ok");
    }

    // Freeze the integration contract against the engine's independently measured CPU capacity report.
    // A smaller page buys more positions, so reserving only max_ctx / 192 compact pages underestimates VRAM.
#if !FNX_35B && !FNX_27B && !FNX_NANO && !FNX_DS41
    {
        const std::map<std::string, Tensor> empty;
        const std::vector<double> avail(NCARD, 1e12);
        SplitEnv full;
        full.lanes = 6;
        const auto base = ff_split_budget(empty, avail, full);
        if (NCARD == 4) {
            check(base.page_bytes == 718848 && base.kv_min_pages == 1367 + 5 * 81,
                  "stages off retain the original auto planner minimum");
        }
        // a stage that lends (FNX_ARENA=1 with two processes) needs only the smallest own pool beside its experts, as one
        // process does: the pool grows into their slots past it
        for (const int cut : {34, 38}) {
            SplitEnv first = full, last = full;
            first.layer_hi = last.layer_lo = cut;
            first.head = false;
            for (auto stage : {first, last}) {
                check(ff_split_budget(empty, avail, stage).kv_min_pages == 1367 + 5 * split_lane_block_pages(stage),
                      "a lending stage reserves the context's pages and its lanes' blocks");
                stage.kv_min_positions = 1048576;
                check(ff_split_budget(empty, avail, stage).kv_min_pages == 5463 + 5 * split_lane_block_pages(stage),
                      "and the pages asked for");
            }
        }
        for (bool q8 : {false, true}) {
            SplitEnv first = full, last = full;
            first.layer_hi = last.layer_lo = 34;
            first.head = false;
            first.q8 = last.q8 = q8;
            first.lends = last.lends = false;
            for (auto stage : {first, last}) {
                const auto cost = ff_split_budget(empty, avail, stage);
                const int ctx = cost.kv_min_pages - 5 * split_lane_block_pages(stage);
                check(ctx == (q8 ? 4072 : 2221), "both stage ranges reserve the expanded f16/q8 context pool");
                stage.kv_min_positions = 0;
                check(ff_split_budget(empty, avail, stage).b.kv_min == cost.b.kv_min,
                      "a smaller minimum cannot underbudget a fixed staged allocation");
                stage.kv_min_positions = 1048576;
                check(ff_split_budget(empty, avail, stage).kv_min_pages == 5463 + 5 * split_lane_block_pages(stage),
                      "a larger explicit minimum is retained");
            }
            const auto a = ff_split_budget(empty, avail, first), b = ff_split_budget(empty, avail, last);
            if (q8 && NCARD == 4)
                check(a.page_bytes == 442368 && a.kv_min_pages == 4542 && a.b.kv_min == 4542.0 * 442368,
                      "four-card first process reserves all 4072 context and five 94-page lane blocks");
            if (q8 && NCARD == 2)
                check(b.page_bytes == 552960 && b.kv_min_pages == 4327 && b.b.kv_min == 4327.0 * 552960,
                      "two-card last process reserves all 4072 context and five 51-page lane blocks");
        }
    }
#endif

    // 1. lists
    {
        const auto v = parse_ff_blocks("8,8,2,2", 4, 20, 12);
        check(v == std::vector<int>({8, 8, 2, 2}), "8,8,2,2 parsed");
        check(parse_ff_blocks("9,9,1,1", 4, 20, 12) == std::vector<int>({9, 9, 1, 1}), "9,9,1,1 parsed");
        check(parse_ff_blocks("7,7,3,3", 4, 20, 12) == std::vector<int>({7, 7, 3, 3}), "7,7,3,3 parsed");
        check(parse_ff_blocks("7,7,6", 3, 20, 12) == std::vector<int>({7, 7, 6}), "three cards parsed");
        for (const char* bad : {"7,7,3", "7,7,3,3,0", "0,10,5,5", "13,5,1,1", "a,b,c,d", "7,7,3,3,", ",7,7,3,3", " 7,7,3,3", "7;7;3;3",
                                "7,7,3,4", "-1,9,6,6", "", "auto", "7,,10,3", "99999,1,1,1"})
            check(refused(bad, 4, 20, 12), std::string("'") + bad + "' refused");
        // this build: its default split covers FF in whole blocks within the maximum, and the even rule still gives
        // split_check's slices (card_split.hpp's static asserts hold, or this would not compile)
        int at = 0;
        for (int c = 0; c < NCARD; ++c) {
            check(ff_default_blocks(c) >= 1 && ff_default_blocks(c) <= FF_MAX_BLOCKS, "default split card " + std::to_string(c) + " in range");
            at += ff_default_blocks(c);
        }
        check(at == FF_BLOCKS, "the default split covers FF");
        check(FF_CARD_MAX == 32 * FF_MAX_BLOCKS && FF_MAX_BLOCKS * 32 <= FF, "FF_CARD_MAX is the maximum's width");
#ifndef FNX_FF_BLOCKS
        for (int c = 0; c < NCARD; ++c) check(32 * ff_default_blocks(c) == ff_hi(NCARD, c) - ff_lo(NCARD, c), "even default = ff_lo/ff_hi");
#endif
        if (NCARD == 4 && FF_BLOCKS == 20 && FF_MAX_BLOCKS >= 9)   // Flash-Next on four cards (the 27B's maximum is the even 5)
            for (const char* s : {"7,7,3,3", "8,8,2,2", "9,9,1,1"}) {
                const auto b = parse_ff_blocks(s, NCARD, FF_BLOCKS, FF_MAX_BLOCKS);   // what Model::pick_ff_split takes
                int lo = 0;
                for (int c = 0; c < NCARD; ++c) {
                    check(32 * b[(size_t) c] <= FF_CARD_MAX, std::string(s) + ": card " + std::to_string(c) + " under FF_CARD_MAX");
                    lo += 32 * b[(size_t) c];
                }
                check(lo == FF, std::string(s) + " covers FF");
            }
    }
    // 2. the box. Bytes from tools/split_plan on the GGUFs' headers: UD-IQ4_XS's routed experts 2881.9 MiB a block,
    // UD-Q4_K_XL's 3672.5; a block's other bytes the shared expert (10.2 / 12.0), the draft layer's Q4_0 experts (67.5)
    // and the prompt path's buffers (13.7); the dense weights a card 1685 / 1847 MiB
    {
        const SplitBudget xs = v100_box(1685, 2881.9, 10.2 + 67.5 + 13.7);   // FNX_EXPERT_RAM_GIB=0
        const SplitChoice ch = choose_ff_split(xs);
        show("UD-IQ4_XS, every expert in VRAM", xs, ch);
        check(ch.fits, "XS fits in VRAM");
        check(ch.blocks == std::vector<int>({7, 7, 3, 3}), "XS: 7,7,3,3 (8,8,2,2 fits too, its largest count is more), got " + blocks_str(ch.blocks));
        // the 16 GB cards' room: 15860 - 4485 - 3 x 2973.3 - 512 = 1943 MiB, the own pool ~2429 pages
        check(std::fabs(ch.room[2] / MiB - 1943.1) < 2 && std::fabs(ch.room[0] / MiB - 6400.1) < 2, "XS rooms");
        // the same at FNX_EXPERT_RAM_GIB=3 (3 GiB of 56.3 out of VRAM): still 7,7,3,3
        const SplitChoice ch3 = choose_ff_split(v100_box(1685, 2881.9 * (1 - 3.0 / 56.29), 91.4));
        check(ch3.fits && ch3.blocks == std::vector<int>({7, 7, 3, 3}), "XS at 3 GiB in RAM: 7,7,3,3, got " + blocks_str(ch3.blocks));

        const SplitBudget xl = v100_box(1847, 3672.5, 12.0 + 67.5 + 13.7);
        const SplitChoice cl = choose_ff_split(xl);
        show("UD-Q4_K_XL, every expert in VRAM", xl, cl);
        check(!cl.fits, "XL does not fit in VRAM");
        check(cl.blocks == std::vector<int>({7, 7, 3, 3}), "XL: in proportion 7,7,3,3, got " + blocks_str(cl.blocks));
        check(cl.room[2] < cl.room[0] && cl.room[0] < xl.kv_min, "XL: every card short of the K/V's minimum, the 16 GB ones most");
        const SplitChoice cl3 = choose_ff_split(v100_box(1847, 3672.5 * (1 - 3.0 / 71.73), 93.2));
        show("UD-Q4_K_XL, 3 GiB in RAM", v100_box(1847, 3672.5 * (1 - 3.0 / 71.73), 93.2), cl3);
        check(!cl3.fits && cl3.blocks == std::vector<int>({7, 7, 3, 3}), "XL at 3 GiB in RAM: 7,7,3,3, got " + blocks_str(cl3.blocks));
    }
    // 3. edges
    {
        SplitBudget b;
        b.avail.assign(4, 20000 * MiB);
        b.fixed.assign(4, 3000 * MiB);
        b.block_experts = 2000 * MiB;
        b.block_other = 100 * MiB;
        b.reserve = 512 * MiB;
        b.kv_min = 1000 * MiB;
        b.total = 20;
        b.max_blocks = 12;
        const SplitChoice e = choose_ff_split(b);
        check(e.fits && e.blocks == std::vector<int>({5, 5, 5, 5}), "equal cards: 5,5,5,5, got " + blocks_str(e.blocks));
        // three cards, 20 blocks: 7,7,6 (the largest 7 either way; the even rule's order)
        SplitBudget t = b;
        t.avail.assign(3, 20000 * MiB);
        t.fixed.assign(3, 3000 * MiB);
        const SplitChoice e3 = choose_ff_split(t);
        check(e3.fits && e3.blocks == std::vector<int>({7, 7, 6}), "three equal cards: 7,7,6, got " + blocks_str(e3.blocks));
        // one card with more: the tie at the smallest largest count goes to the most room on the tightest card
        SplitBudget u = b;
        u.avail = {24000 * MiB, 20000 * MiB, 20000 * MiB, 20000 * MiB};
        const SplitChoice eu = choose_ff_split(u);
        check(eu.fits && eu.blocks == std::vector<int>({5, 5, 5, 5}), "a bigger card 0: still 5,5,5,5 (max 5), got " + blocks_str(eu.blocks));
        // nothing fits: proportional, every card at least one
        SplitBudget s = b;
        s.avail = {9000 * MiB, 9000 * MiB, 4000 * MiB, 4000 * MiB};
        const SplitChoice es = choose_ff_split(s);
        int sum = 0;
        for (int x : es.blocks) sum += x, check(x >= 1 && x <= 12, "short: every card 1 to 12");
        check(!es.fits && sum == 20, "short: 20 blocks, got " + blocks_str(es.blocks));
        check(es.blocks == std::vector<int>({9, 9, 1, 1}), "short: cards 2, 3 with no room keep one, got " + blocks_str(es.blocks));
        // the maximum binds: one huge card cannot take more than max_blocks
        SplitBudget m = b;
        m.avail = {200000 * MiB, 9000 * MiB, 9000 * MiB, 9000 * MiB};
        m.max_blocks = 9;
        const SplitChoice em = choose_ff_split(m);
        for (int x : em.blocks) check(x <= 9, "max 9 holds, got " + blocks_str(em.blocks));
        bool threw = false;
        try {
            SplitBudget z = b;
            z.max_blocks = 4;   // 4 cards x 4 < 20
            choose_ff_split(z);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "no split under the maximum: refused");
    }
    if (fails) {
        std::printf("%d failed\n", fails);
        return 1;
    }
    std::printf("ff_split_test: all passed (NCARD %d, FF blocks %d, default %s, max %d)\n", NCARD, FF_BLOCKS,
                [] {
                    std::vector<int> d;
                    for (int c = 0; c < NCARD; ++c) d.push_back(ff_default_blocks(c));
                    return blocks_str(d);
                }().c_str(),
                FF_MAX_BLOCKS);
    return 0;
}
