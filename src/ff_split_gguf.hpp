// The auto FF split's budget from a GGUF (src/ff_split.hpp has the rule): what every card holds whatever its slice,
// what one block of the experts' FF width costs a card, and the K/V pool's smallest own pool. CPU only, no CUDA:
// Model::Model fills it before any weight is placed, and tools/split_plan.cpp prints it for a GGUF on any box.
//
// Estimates, not the loader's own accounting: the tensors' bytes as the GGUF holds them (the experts' down matrices as
// the loader repacks them), plus the engine's buffers as two calibrated constants. Calibrated on UD-IQ4_XS on
// 2 x 32 GB + 2 x 16 GB V100s (8,8,2,2 and 7,7,3,3 loads): FNX_SPLIT_OVERHEAD_MIB, the card's cost past its dense
// weights (the engine's decode and prompt buffers, cuBLAS, the draft layer's dense part, peers' mappings), and the
// prompt path's buffers a block. A low estimate costs nothing worse than today: the arena's VRAM-short rounds move
// more experts to RAM (src/engine.cu)
#pragma once

#include "env.hpp"
#include "ff_split.hpp"
#include "gguf.hpp"
#include "model.hpp"
#include "pipe.hpp"
#include "kv_capacity.hpp"
#include "pf_rows_layout.hpp"

#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {

// What the engine the split is for will be asked to hold (Model reads it from set_split_context, else the environment)
struct SplitEnv {
    int layer_lo = 0, layer_hi = NL; // this process owns [lo, hi)
    bool head = true;              // the vocabulary and draft layer are here
    int max_ctx = 262144;           // the engine's context (sfnx --max-context; FNX_MAX_CTX)
    int lanes = 1;                  // its lanes (sfnx --batch; FNX_LANES)
    bool mtp = true;                // a draft layer loads beside the model (sfnx always)
    long long kv_min_positions = -1;   // FNX_KV_MIN_POSITIONS; -1: max_ctx
    double ram_gib = 0;             // FNX_EXPERT_RAM_GIB: the coldest experts' bytes every card leaves in RAM
    double reserve_mib = 512;       // FNX_ARENA_RESERVE_MIB (arena_reserve_mib)
    double overhead_mib = 2800;     // FNX_SPLIT_OVERHEAD_MIB
    double block_buf_mib = -1;      // FNX_SPLIT_BLOCK_MIB: the buffers a block adds past its weights; -1: the prompt path's estimate
    bool q8 = true;                 // FNX_KV8
    bool lends = true;              // the arena: the K/V pool grows into the experts' slots (Model::choose_residency)
    bool pf_mode3 = false;          // FNX_PF_HC_ROWS=3
    int pf_rows = 4096;             // FNX_PF_ROWS
};

namespace split_detail {
inline double env_num(const char* k, double def, double lo, double hi) {
    const char* s = std::getenv(k);
    if (!s) return def;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end || !(v >= lo && v <= hi))
        throw std::runtime_error(std::string(k) + ": a number from " + std::to_string((long long) lo) + " to " + std::to_string((long long) hi) +
                                 ", not '" + s + "'");
    return v;
}
}  // namespace split_detail

// The environment's part of a SplitEnv: the settings the engine and the residency read later, read the same way
inline SplitEnv split_env(int max_ctx, int lanes, bool mtp) {
    using split_detail::env_num;
    SplitEnv e;
    e.max_ctx = max_ctx;
    e.lanes = std::max(1, lanes);
    e.mtp = mtp;
    if (procs()) {
        e.layer_lo = local_stage().lo;
        e.layer_hi = local_stage().hi;
        e.head = !remote_next();
    }
    if (std::getenv("FNX_KV_MIN_POSITIONS")) e.kv_min_positions = (long long) env_num("FNX_KV_MIN_POSITIONS", 0, 0, 1 << 30);
#if FNX_35B
    e.ram_gib = 0;
#else
    e.ram_gib = procs() ? 0 : 3;
#endif
    if (const char* a = std::getenv("FNX_ARENA")) e.lends = std::strcmp(a, "0") != 0;
    else e.lends = !procs();
    if (const char* r = std::getenv("FNX_EXPERT_RAM_GIB")) e.ram_gib = std::strcmp(r, "off") ? env_num("FNX_EXPERT_RAM_GIB", 0, 0, 1e6) : 0;
    e.reserve_mib = env_num("FNX_ARENA_RESERVE_MIB", arena_reserve_mib(), 0, 1 << 20);
    e.overhead_mib = env_num("FNX_SPLIT_OVERHEAD_MIB", e.overhead_mib, 0, 1 << 20);
    e.block_buf_mib = env_num("FNX_SPLIT_BLOCK_MIB", -1, -1, 1 << 16);
    if (const char* k = std::getenv("FNX_KV8")) e.q8 = std::strcmp(k, "0") != 0;
    e.pf_rows = (int) env_num("FNX_PF_ROWS", 4096, MAXT, 8192);
#if !FNX_27B && !FNX_NANO && !FNX_DS41
    e.pf_mode3 = env_int("FNX_PF_HC_ROWS", 0) == 3;
#endif
    return e;
}

// a K/V page's bytes on a card, as kernels.hpp's kvp_page (a page is the same size on every card: 48 / NCARD local blocks)
inline double split_page_bytes(bool q8) {
    const double rows = 48.0 / NCARD * 4, row = (double) NKVH * HD;
    const double halves = q8 ? rows * row / 2 + rows * row / 32 : rows * row;
    return (double) (NL / 4 + 1) * (2 * halves + 48.0 / NCARD * 128) * 2;   // QSA's keys: the card's own blocks'
}

inline double split_process_page_bytes(const SplitEnv& e) {
    return split_page_bytes(e.q8) / (NL / 4 + 1) * KvLayerSlots{e.layer_lo, e.layer_hi, e.head}.count();
}

// Engine::lane_block_pages: a lane's recurrent states, conv histories and QSA rings, in pages (the most any card needs)
inline int split_lane_block_pages(const SplitEnv& e) {
    return kv_lane_pages((size_t) split_process_page_bytes(e), std::max(2048, 2 * e.pf_rows), e.layer_lo, e.layer_hi);
}

struct SplitCost {
    SplitBudget b;
    double page_bytes = 0;
    int kv_min_pages = 0;
    double experts_full = 0;      // every routed expert's bytes, a block's worth times FF / 32 (the residency's GiB count these)
    double dense = 0;             // the tightest card's dense weights (fixed less the overhead)
};

// The budget for cards with avail[c] bytes free
inline SplitCost ff_split_budget(const std::map<std::string, Tensor>& tensors, const std::vector<double>& avail, const SplitEnv& e) {
    const double MiB = 1024.0 * 1024.0;
    SplitCost out;
    SplitBudget& b = out.b;
    b.avail = avail;
    b.total = FF_BLOCKS;
    b.max_blocks = FF_MAX_BLOCKS;
    b.reserve = e.reserve_mib * MiB;
    static const std::regex exps(R"(^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$)"), shexp(R"(^blk\.(\d+)\.ffn_(gate|up|down)_shexp\.weight$)"),
        by_head(R"(\.(attn_qkv|attn_gate|attn_q|attn_output|ssm_out|ssm_alpha|ssm_beta|ssm_conv1d|ssm_a|ssm_dt|ssm_ba)(\.weight|\.bias)?$)");
    double block_experts = 0, block_shexp = 0, copied = 0, split = 0, mtp_block = 0;
    for (const auto& [name, t] : tensors) {
        std::smatch m;
        if (name.rfind("blk.", 0) == 0) {
            const int l = std::stoi(name.substr(4));
            if (l < NL ? (l < e.layer_lo || l >= e.layer_hi) : !e.head) continue;
        }
        if (!e.head && (name == "output.weight" || name.rfind("output_", 0) == 0)) continue;
        if (std::regex_match(name, m, exps)) {
            const bool draft = std::stoi(m[1]) >= NL;   // the 35B's draft layer, blk.NL
            double blk;
            if (m[2] == "down") {   // N rows a matrix, 32 columns of each a block; repacked as the loader does
                // quant_host.hpp's down_repack: Q5_K / Q6_K to 28-byte KS blocks, Q2_0 to 10-byte Q2_0S ones
                const TypeInfo ti = type_info(t.type);
                const double per32 = t.type == T_Q2_0                       ? Q2S_BLOCK_BYTES
                                     : t.type == T_Q5_K || t.type == T_Q6_K ? KS_BLOCK_BYTES
                                                                            : (double) ti.bytes * 32 / ti.block;
                blk = (double) t.ne[1] * t.ne[2] * per32;
            } else {
                blk = (double) t.nbytes / FF_BLOCKS;   // 32 of the FF rows of every expert
            }
            (draft ? mtp_block : block_experts) += blk;
        } else if (std::regex_match(name, m, shexp)) {
            if (std::stoi(m[1]) < NL) block_shexp += (double) t.nbytes / FF_BLOCKS;
        } else if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") {
            // RAM: the embedding rows are gathered on the host, the n-gram table read from the disk
        } else if (name.rfind("blk.", 0) == 0 && std::stoi(name.substr(4)) >= NL) {
            // the 35B's draft layer's dense part: in the overhead with Flash-Next's (Strata's dense.bin)
        } else if (name == "output.weight" || std::regex_search(name, by_head)) {
            split += (double) t.nbytes;   // by heads or by vocabulary: a card's share
        } else {
            copied += (double) t.nbytes;   // every card holds it whole: norms, routers, hyper-connections, the indexer
        }
    }
#if !FNX_35B
    // Flash-Next's draft layer (Strata's files): experts as Q4_0 blocks whichever FNX_MTP_EXPERTS, gate, up and down
    if (e.mtp && e.head) mtp_block = (double) NEXP * 3 * 32 * N / 32 * 18;
#else
    if (!e.mtp || !e.head) mtp_block = 0;
#endif
    // the prompt path's per-block buffers (prefill.cu, the FFN phase's pairs: gate|up and down rows of every pick)
    const double pf_block = (double) e.pf_rows * (TOPK * 2 * 32 * 4 + 2 * 32 * 4 + 32 * 2 + TOPK * 32 * 2);
    out.experts_full = block_experts * FF_BLOCKS;
    const double ram = std::min(out.experts_full, e.ram_gib * 1024 * MiB);
    b.block_experts = block_experts * (1.0 - ram / std::max(1.0, out.experts_full));
    b.block_other = block_shexp + mtp_block + (e.block_buf_mib >= 0 ? e.block_buf_mib * MiB : pf_block);
    out.dense = copied + split / NCARD;
    b.fixed.assign(avail.size(), out.dense + e.overhead_mib * MiB + (e.pf_mode3 ? pf_mode3_bytes(e.pf_rows) : 0));
    out.page_bytes = split_process_page_bytes(e);
    const long long pos = e.kv_min_positions >= 0 ? e.kv_min_positions : e.max_ctx;
    int ctx_pages = (int) (pos / 192 + 2);
    if (!e.lends && (e.layer_lo != 0 || e.layer_hi != NL)) {
        // A staged engine without the arena allocates the whole expanded pool before serving. A smaller
        // FNX_KV_MIN_POSITIONS cannot shrink that allocation. The full-model f16 budget sets the position
        // count through the larger process's slot count; only local slots consume VRAM here.
        const double slot = split_page_bytes(e.q8) / (NL / 4 + 1);
        const double ratio = split_page_bytes(false) / (kv_pipeline_slots(e.layer_lo, e.layer_hi) * slot);
        ctx_pages = std::max(ctx_pages, kv_context_pages(e.max_ctx, 192, ratio));
    }
    out.kv_min_pages = ctx_pages + (e.lanes - 1) * split_lane_block_pages(e);
    b.kv_min = out.kv_min_pages * out.page_bytes;
    return out;
}

inline SplitCost ff_split_budget(const Gguf& g, const std::vector<double>& avail, const SplitEnv& e) {
    return ff_split_budget(g.tensors(), avail, e);
}

}  // namespace fnx
