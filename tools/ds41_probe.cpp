// ds41's loader contract on the real files, on the CPU (no card is touched; only the headers are read, the files
// mapped): the file roles and what each brings, the blocks and compress_ratios, the Engram tables, DSpark against the
// trunk (its tokenizer's tokens string for string), and the plan of the build's cards. The eight-card CPU example
// assumes four 32 GiB cards followed by four 16 GiB cards. The real loader checks CUDA's own inventory.
//   make FNX_MODEL=ds41 FNX_NCARD=6 bin/ds41_probe
//   bin/ds41_probe --main SHARD... [--engram FILE...] [--dspark FILE]
// A single --main shard named "-0000N-of-0000M" stands for its set's shards on the disk (an absent shard's tensors
// must then come from another file: our Q4 set's shard 8, its Engram table, comes from Maya's Engram file).
// FNX_PROBE_STAGES=a..b or a,b,...: also the 4+2 plan with stage 2 from each of those layers, each card's weights.
#include "../src/ds41_model.hpp"
#include "../src/ds41_engram_source.hpp"
#include "../src/gguf.hpp"
#include "../src/gguf_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fnx;
using namespace fnx::ds41;

namespace {

double gib(size_t b) { return (double) b / (1ull << 30); }
double gb(double b) { return b / 1e9; }

const char* role_name(Role r) { return r == Role::MAIN ? "main" : r == Role::ENGRAM ? "Engram" : "DSpark"; }

std::string shards(const std::vector<FileDesc>& f) {
    std::string s;
    for (size_t i = 0; i < f.size(); ++i) s += (i ? "," : "") + std::to_string(f[i].no + 1);
    return f.empty() ? "none" : s + " of " + std::to_string(f[0].count);
}

template <class V>
std::string ints(const V& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s;
}

std::vector<int> parse_stages(const char* s) {
    std::vector<int> v;
    std::string w(s);
    const size_t dots = w.find("..");
    auto one = [&](const std::string& x) {
        char* end = nullptr;
        const long k = std::strtol(x.c_str(), &end, 10);
        if (x.empty() || *end || k < 1 || k >= NL)
            throw std::runtime_error("FNX_PROBE_STAGES: stage 2's first layer in 1.." + std::to_string(NL - 1) + ", not '" + x + "'");
        return (int) k;
    };
    if (dots != std::string::npos) {
        const int a = one(w.substr(0, dots)), b = one(w.substr(dots + 2));
        for (int k = a; k <= b; ++k) v.push_back(k);
    } else {
        std::stringstream in(w);
        for (std::string x; std::getline(in, x, ',');) v.push_back(one(x));
    }
    if (v.empty()) throw std::runtime_error("FNX_PROBE_STAGES: no layer");
    return v;
}

void print_cards(const Plan& p) {
    for (const StagePlan& s : p.stages) {
        std::printf("    stage %d: cards %d-%d (node%d), layers %d-%d (%d)%s; %lld of %lld routed experts in VRAM (%.1f%%)\n",
                    (int) (&s - &p.stages[0]) + 1, s.card0, s.card0 + s.ncard - 1, p.cards[(size_t) s.card0].node, s.lo, s.hi - 1,
                    s.hi - s.lo, s.head ? " + the head" : "", (long long) s.resident, (long long) s.experts, 100.0 * s.resident / s.experts);
        if (!s.rows_from.empty() || !s.picks_from.empty() || s.candidates)
            std::printf("      crossing with each window's rows: compressed rows and index keys of layer(s) %s; picks of layer(s) %s; %s\n",
                        s.rows_from.empty() ? "-" : ints(s.rows_from).c_str(), s.picks_from.empty() ? "-" : ints(s.picks_from).c_str(),
                        s.candidates ? "layer 20's candidate blocks" : "no candidate blocks");
        for (int k = s.card0; k < s.card0 + s.ncard; ++k) {
            const CardPlan& c = p.cards[(size_t) k];
            std::printf("      card %d (%zu GiB): groups %d-%d (heads %d-%d), FF blocks %2d-%2d (%2d of %d)%s: dense %.2f GiB (copied %.2f, "
                        "slices %.2f, head %.2f), keep %.2f GiB, usable %.1f GiB; an expert's slice %.2f MB, room for %lld\n",
                        c.dev, c.vram >> 30, c.g0, c.g1 - 1, c.g0 * GRP_H, c.g1 * GRP_H - 1, c.fb0, c.fb1 - 1,
                        c.fb1 - c.fb0, FFB, c.v1 > c.v0 ? (", vocab " + std::to_string(c.v0) + "-" + std::to_string(c.v1 - 1)).c_str() : "",
                        gib(c.dense()), gib(c.copied), gib(c.sliced), gib(c.head), gib(c.keep), gib(c.usable), c.expert / 1e6,
                        (long long) c.room);
        }
    }
    double vram = 0, all = 0;
    for (const StagePlan& s : p.stages) {
        double bytes = 0;
        for (int l = s.lo; l < s.hi; ++l) bytes += (double) NEXP * (double) expert_bytes(p, l);
        vram += (double) s.resident * bytes / (double) s.experts;   // (of their mean size, where they differ)
        all += bytes;
    }
    std::printf("    routed experts: %.1f GB in VRAM, %.1f GB (%.1f GiB) in RAM\n", gb(vram), gb(all - vram), (all - vram) / (1ull << 30));
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> mf, ef, df;
    std::vector<std::string>* at = nullptr;
    bool bad = false;
    for (int a = 1; a < argc; ++a) {
        const std::string w = argv[a];
        if (w == "--main") at = &mf;
        else if (w == "--engram") at = &ef;
        else if (w == "--dspark") at = &df;
        else if (at) at->push_back(w);
        else bad = true;
    }
    if (bad || mf.empty() || df.size() > 1) {
        std::fprintf(stderr, "usage: %s --main SHARD... [--engram FILE...] [--dspark FILE]\n", argv[0]);
        return 2;
    }
    try {
        if (std::any_of(ef.begin(), ef.end(), engram_index_path))
            throw std::runtime_error("--engram requires GGUF donors. Use bin/ds41_engram_check --scan INDEX for FP8 tables.");
        if (mf.size() == 1) mf = split_shards_present(mf[0]);
        if (mf.empty()) throw std::runtime_error("ds41_probe: no shard of the main set on the disk");
        const Gguf mg(mf);
        const Layout main = layout_of(mg);
        std::unique_ptr<Gguf> eg, dg;
        Layout engram, dspark;
        if (!ef.empty()) eg = std::make_unique<Gguf>(ef), engram = layout_of(*eg);
        if (!df.empty()) dg = std::make_unique<Gguf>(df), dspark = layout_of(*dg);
        const int l0 = L0_DEFAULT;
        const Plan p = plan(main, eg ? &engram : nullptr, dg ? &dspark : nullptr, stages_for(FNX_NCARD, l0),
                            FNX_NCARD == 8 ? example_eight_cards() : std::vector<Card>{});
        // DSpark runs with the trunk's embeddings and head: its tokens must be the trunk's, string for string
        if (dg && dg->tokens() != mg.tokens()) throw std::runtime_error("ds41: DSpark's tokenizer.ggml.tokens are not the main GGUF's");

        std::printf("ds41: the files\n");
        for (const RoleInfo& r : p.roles) {
            std::printf("  %-6s %zu file%s (shards %s), %zu tensors, %.2f GB", role_name(r.role), r.files.size(), r.files.size() == 1 ? "" : "s",
                        shards(r.files).c_str(), r.tensors, gb((double) r.bytes));
            if (!r.absent.empty() && r.role == Role::MAIN)
                std::printf("; absent: shard%s %s (%lld tensor%s: the Engram table, from the Engram file)", r.absent.size() == 1 ? "" : "s",
                            ints(r.absent).c_str(), (long long) r.missing, r.missing == 1 ? "" : "s");
            else if (!r.absent.empty())
                std::printf("; the rest of its set (shard%s %s, %lld tensors) not read", r.absent.size() == 1 ? "" : "s", ints(r.absent).c_str(),
                            (long long) r.missing);
            std::printf("\n");
        }
        for (const std::string& f : mf) std::printf("    main: %s\n", f.c_str());
        for (const std::string& f : ef) std::printf("    Engram: %s\n", f.c_str());
        for (const std::string& f : df) std::printf("    DSpark: %s\n", f.c_str());

        std::printf("ds41: %zu blocks\n", p.blocks.size());
        std::printf("  pattern %s  (. window only, K K/V and index source, C also the candidate source, I index source, r reads its sources')\n",
                    p.pattern().c_str());
        std::printf("  compress_ratios (%zu: %d trunk + %d DSpark) %s\n", p.ratios.size(), NL, DS_BLOCKS, ints(p.ratios).c_str());
        for (size_t l = 0; l < p.blocks.size(); ++l) {
            const Block& b = p.blocks[l];
            if (b.ratio == 0) {
                std::printf("  block %2zu: window %d only, theta %.0f%s\n", l, WIN, p.rope_base,
                            b.engram >= 0 ? (", Engram before it (table " + std::to_string(b.engram) + ")").c_str() : "");
                continue;
            }
            const char* kv = !b.kv_own ? "reads them" : b.ratio > 1 ? "makes them, gated, and the index keys" : "makes them, ungated, and the index keys";
            std::printf("  block %2zu: ratio %d: window %d + layer %d's compressed rows (%s); layer %d's picks (%s)%s%s; theta %.0f, YaRN x%.0f\n", l,
                        b.ratio, WIN, b.kv_src, kv, b.idx_src, b.idx_own ? "scores its own" : "reuses them", b.cand_src ? ", keeps the candidate blocks" : "",
                        b.cand_use ? ", within layer 20's candidates" : "", p.crope_base, p.yarn_factor);
            if (b.engram >= 0) std::printf("            Engram before it (table %d)\n", b.engram);
        }
        std::printf("  eps %g, hc eps %g, expert scale %g, SwiGLU clamps %g (routed) %g (shared), context %d, YaRN x%g from %d (betas %g/%g)\n",
                    p.eps, p.hc_eps, p.expert_scale, p.clamp_exp.empty() ? 0.0 : p.clamp_exp[0], p.clamp_shexp.empty() ? 0.0 : p.clamp_shexp[0],
                    p.ctx_train, p.yarn_factor, p.yarn_orig, p.yarn_beta_fast, p.yarn_beta_slow);

        const ArraySum& tm = main.sums.at("deepseek41.engram.token_map");
        std::printf("ds41: Engram (ple.*) before blocks 1 and 14: n-grams 2-4 x %d heads, rows of %d; pad token %d\n", EG_HEADS, EG_DIM, p.eg_pad_token);
        std::printf("  token_map: %lld ids in %lld-%lld, %lld distinct, hash %016llx\n", (long long) tm.n, (long long) tm.min, (long long) tm.max,
                    (long long) tm.distinct, (unsigned long long) tm.hash);
        for (int l = 0; l < EG_LAYERS; ++l) {
            int64_t rows = 0;
            for (int h = 0; h < EG_COLS; ++h) rows += p.eg_vocab[(size_t) (l * EG_COLS + h)];
            std::printf("  table %d: multipliers %s; primes %lld..%lld; offsets from %lld; %lld rows\n", l,
                        ints(std::vector<int64_t>(p.eg_mult.begin() + l * EG_NGRAM, p.eg_mult.begin() + (l + 1) * EG_NGRAM)).c_str(),
                        (long long) p.eg_vocab[(size_t) (l * EG_COLS)], (long long) p.eg_vocab[(size_t) (l * EG_COLS + EG_COLS - 1)],
                        (long long) p.eg_off[(size_t) (l * EG_COLS)], (long long) rows);
        }
        std::printf("  the rows: %s, %s %s, %.2f GB, read from the disk a row at a time\n", role_name(p.engram.from),
                    p.engram.per_layer ? "two per-layer tables" : "one table of both layers' rows", type_name(p.engram.type).c_str(),
                    gb((double) p.engram.bytes));
        if (p.dspark)
            std::printf("ds41: DSpark: %d blocks of %d drafts, %d experts (%d a token), fed layers 37-39; %.2f GB dense, %.2f GB experts (placed by WP11); "
                        "tokens the trunk's (%zu)\n", DS_BLOCKS, DS_BLOCK, DS_NEXP, DS_TOPK, gb((double) p.dspark_dense), gb((double) p.dspark_experts),
                        mg.tokens().size());

        if (FNX_NCARD == 8) std::puts("CPU estimate only, assuming 4x32 GiB then 4x16 GiB before DSpark and runtime reserves");
        std::printf("ds41: %d cards (FNX_NCARD)%s\n", FNX_NCARD, FNX_NCARD > 4 ? (", stage 2 from layer " + std::to_string(l0)).c_str() : "");
        print_cards(p);
        if (const char* ks = std::getenv("FNX_PROBE_STAGES")) {
            std::printf("ds41: 4+2 cards by stage 2's first layer (FNX_PROBE_STAGES=%s)\n", ks);
            for (int k : parse_stages(ks)) {
                std::printf("  stage 2 from layer %d\n", k);
                print_cards(plan(main, eg ? &engram : nullptr, dg ? &dspark : nullptr, stages_for(6, k)));
            }
        }
        std::printf("ds41: ok\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
