// Nano's loader contract on a real file, on the CPU (no card is touched): the GGUF's blocks, every tensor against what
// the engine is written for (src/nano_model.hpp), the split over the build's cards and the weights each card would
// hold. With a draft GGUF of its own (Unsloth ships the draft block apart), its output head and embeddings must be
// the main GGUF's byte for byte, as the draft runs with the trunk's.
//   make FNX_MODEL=nano bin/nano_probe && bin/nano_probe MODEL.gguf [DRAFT.gguf]
// FNX_PROBE_STAGES=k[,k...]: also a two-stage pipeline's shares (src/pipe.hpp) for each split k: stage 1 blocks [0, k)
// on the first count of FNX_PROBE_STAGE_CARDS (default 4,2), stage 2 blocks [k, NL), the head and the draft block on the
// second, each card's weights (the K/V pool and the row buffers come on top)
#include "../src/gguf.hpp"
#include "../src/nano_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fnx;
using namespace fnx::nano;

namespace {

double gib(size_t b) { return (double) b / (1ull << 30); }

void same_bytes(const Gguf& m, const Gguf& d, const char* name) {
    const Tensor& a = m.t(name);
    const Tensor& b = d.t(name);
    if (a.nbytes != b.nbytes || std::memcmp(a.data, b.data, a.nbytes) != 0)
        throw std::runtime_error(std::string("nano: the draft GGUF's ") + name + " is not the main GGUF's (" +
                                 std::to_string(a.nbytes) + " bytes against " + std::to_string(b.nbytes) +
                                 "): the draft block runs with the trunk's head and embeddings");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [DRAFT.gguf]\n", argv[0]);
        return 2;
    }
    try {
        const Gguf g(argv[1]);
        const Layout main = layout_of(g);
        std::unique_ptr<Gguf> dg;
        Layout draft;
        if (argc == 3) {
            dg = std::make_unique<Gguf>(argv[2]);
            draft = layout_of(*dg);
        }
        const Plan p = plan(main, dg ? &draft : nullptr, FNX_NCARD);
        if (dg) {
            same_bytes(g, *dg, "output.weight");
            same_bytes(g, *dg, "token_embd.weight");
        }
        int gdp = 0, mqa = 0, moe = 0, dense = 0;
        for (const Block& b : p.blocks) {
            (b.mixer == Mixer::GDP ? gdp : mqa) += 1;
            if (b.ffn == Ffn::MOE) ++moe;
            if (b.ffn == Ffn::DENSE) ++dense;
        }
        std::printf("nano: %s (%d shard%s)\n", argv[1], g.shards(), g.shards() == 1 ? "" : "s");
        std::printf("  %zu blocks: %d GDP, %d MQA; %d MoE, %d dense FFN, %zu without\n", p.blocks.size(), gdp, mqa, moe,
                    dense, p.blocks.size() - (size_t) (moe + dense));
        std::printf("  pattern %s  (G GDP, A MQA; E experts, - dense FFN, . none)\n", p.pattern().c_str());
        std::printf("  draft block %d: %s\n", p.draft_block,
                    p.draft == Draft::NONE ? "none" : p.draft == Draft::MAIN ? "in the main GGUF" : argv[2]);
        std::printf("  context %d, rms eps %g, indexer eps %g, expert scale %g\n", p.ctx_train, p.eps_rms, p.eps_ln,
                    p.expert_scale);
        std::printf("  %d cards: %.2f GiB copied on each", FNX_NCARD, gib(p.copied_bytes));
        if (p.draft != Draft::NONE) std::printf(", draft block %.2f GiB a card", gib(p.draft_bytes));
        std::printf("\n");
        for (size_t s = 0; s < p.cards.size(); ++s) {
            const CardSplit& c = p.cards[s];
            std::printf("  card %zu: GDP heads %d-%d, query heads %d-%d, experts' FF %d-%d, dense FF %d-%d, vocab %d-%d: "
                        "%.2f GiB\n", s, c.gh0, c.gh1 - 1, c.q0, c.q1 - 1, c.fe0, c.fe1 - 1, c.fd0, c.fd1 - 1, c.v0,
                        c.v1 - 1, gib(c.bytes));
        }
        if (const char* ks = std::getenv("FNX_PROBE_STAGES")) {
            int n1 = 4, n2 = 2;
            if (const char* cs = std::getenv("FNX_PROBE_STAGE_CARDS"))
                if (std::sscanf(cs, "%d,%d", &n1, &n2) != 2) throw std::runtime_error("FNX_PROBE_STAGE_CARDS: two card counts, a,b");
            const Plan p1 = plan(main, dg ? &draft : nullptr, n1), p2 = plan(main, dg ? &draft : nullptr, n2);
            const int nb = (int) p.blocks.size();
            std::printf("  pipeline stages: stage 1 = blocks [0, k) on %d cards, stage 2 = blocks [k, %d), the head%s on %d cards "
                        "(weights; the K/V pool and row buffers come on top)\n", n1, nb, p.draft != Draft::NONE ? " and the draft block" : "", n2);
            std::stringstream in(ks);
            for (std::string w; std::getline(in, w, ',');) {
                const int k = std::atoi(w.c_str());
                if (k < 1 || k >= nb) throw std::runtime_error("FNX_PROBE_STAGES: splits in 1.." + std::to_string(nb - 1) + ", not '" + w + "'");
                auto kinds = [&](int lo, int hi) {
                    int moe = 0, dense = 0, none = 0, mqa = 0;
                    for (int l = lo; l < hi; ++l) {
                        const Block& b = p.blocks[(size_t) l];
                        moe += b.ffn == Ffn::MOE, dense += b.ffn == Ffn::DENSE, none += b.ffn == Ffn::NONE, mqa += b.mixer == Mixer::MQA;
                    }
                    char t[96];
                    std::snprintf(t, sizeof t, "%2d blocks (%2d MoE, %d dense, %d none; %d MQA)", hi - lo, moe, dense, none, mqa);
                    return std::string(t);
                };
                std::string c1, c2;
                for (int c = 0; c < n1; ++c) {
                    size_t b = 0;
                    for (int l = 0; l < k; ++l) b += p1.block_bytes[(size_t) l][(size_t) c];
                    char t[16];
                    std::snprintf(t, sizeof t, " %.2f", gib(b));
                    c1 += t;
                }
                for (int c = 0; c < n2; ++c) {
                    size_t b = p2.head_bytes[(size_t) c] + p2.draft_bytes;
                    for (int l = k; l < nb; ++l) b += p2.block_bytes[(size_t) l][(size_t) c];
                    char t[16];
                    std::snprintf(t, sizeof t, " %.2f", gib(b));
                    c2 += t;
                }
                std::printf("  k=%d: stage 1 %s, GiB a card%s | stage 2 %s + head%s, GiB a card%s\n", k, kinds(0, k).c_str(), c1.c_str(),
                            kinds(k, nb).c_str(), p.draft != Draft::NONE ? " + draft" : "", c2.c_str());
            }
        }
        std::printf("nano: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
