// The auto FF split a GGUF would get, on the CPU alone (no CUDA, no card touched): the budget Model::Model reads
// (src/ff_split_gguf.hpp) for cards with the given free VRAM, and src/ff_split.hpp's choice.
//   bin/split_plan MODEL.gguf FREE_MIB,FREE_MIB,... [MAX_CTX [LANES]]
// FREE_MIB: each card's free VRAM before the load (cudaMemGetInfo's free in a fresh process: its total less ~300 MiB
// of context on a V100). MAX_CTX (default 262144) and LANES (default 1) as sfnx --max-context and --batch; the
// settings the split reads (FNX_EXPERT_RAM_GIB, FNX_KV_MIN_POSITIONS, FNX_ARENA_RESERVE_MIB, FNX_SPLIT_OVERHEAD_MIB,
// FNX_SPLIT_BLOCK_MIB, FNX_KV8, FNX_PF_ROWS) from the environment. Prints the budget, then the line the loader prints.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/ff_split.hpp"
#include "../src/ff_split_gguf.hpp"

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "usage: split_plan MODEL.gguf FREE_MIB,FREE_MIB,... [MAX_CTX [LANES]]\n");
        return 2;
    }
    try {
        std::vector<double> avail;
        for (const std::string& f : [&] {
                 std::vector<std::string> v;
                 std::string s = argv[2];
                 for (size_t at = 0; at <= s.size();) {
                     const size_t e = std::min(s.find(',', at), s.size());
                     v.push_back(s.substr(at, e - at));
                     at = e + 1;
                 }
                 return v;
             }())
            avail.push_back(std::stod(f) * 1048576.0);
        if ((int) avail.size() != fnx::NCARD)
            throw std::runtime_error("FREE_MIB: " + std::to_string(fnx::NCARD) + " cards (this build's FNX_NCARD), " + std::to_string(avail.size()) + " given");
        const int max_ctx = argc > 3 ? std::atoi(argv[3]) : 262144, lanes = argc > 4 ? std::atoi(argv[4]) : 1;
        const fnx::Gguf g(argv[1]);
        const fnx::SplitEnv e = fnx::split_env(max_ctx, lanes, true);
        const fnx::SplitCost c = fnx::ff_split_budget(g, avail, e);
        const double MiB = 1048576.0;
        std::printf("model %s\n", argv[1]);
        std::printf("  routed experts %.2f GiB (%.1f MiB a block of %d), %.1f GiB of them in RAM (FNX_EXPERT_RAM_GIB): %.1f MiB a block in VRAM\n",
                    c.experts_full / (1024 * MiB), c.experts_full / fnx::FF_BLOCKS / MiB, fnx::FF_BLOCKS, e.ram_gib, c.b.block_experts / MiB);
        std::printf("  a block's other bytes %.1f MiB (the shared expert, the draft layer's experts, the prompt path's buffers)\n", c.b.block_other / MiB);
        std::printf("  a card's dense weights %.1f MiB + overhead %.0f MiB = fixed %.1f MiB\n", c.dense / MiB, e.overhead_mib, c.b.fixed[0] / MiB);
        std::printf("  K/V: %.0f B a page, at least %d pages (%.1f MiB: %lld positions, %d lanes, %d pages a lane's block); reserve %.0f MiB\n",
                    c.page_bytes, c.kv_min_pages, c.b.kv_min / MiB, e.kv_min_positions >= 0 ? e.kv_min_positions : (long long) max_ctx, e.lanes,
                    fnx::split_lane_block_pages(e), e.reserve_mib);
        const fnx::SplitChoice ch = fnx::choose_ff_split(c.b);
        std::printf("fnx: %s\n", fnx::describe_split(c.b, ch, c.page_bytes).c_str());
        for (int k = 0; k < fnx::NCARD; ++k)
            std::printf("  card %d: %d blocks, %.0f MiB for K/V past the reserve (%.0f pages)\n", k, ch.blocks[(size_t) k], ch.room[(size_t) k] / MiB,
                        ch.room[(size_t) k] / c.page_bytes);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "split_plan: %s\n", ex.what());
        return 1;
    }
    return 0;
}
