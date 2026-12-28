#include "ds41_model.hpp"
#include "ds41_engram_fp8.hpp"
#include "ds41_draft_cards.hpp"
#include "ds41_vtq_format.hpp"
#include "env.hpp"
#include "quant_host.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <set>
#include <stdexcept>

namespace fnx::ds41 {

namespace {

const std::string P = "deepseek41.";   // the trunk's keys
const std::string Q = "dflash.";       // DSpark's
const std::string TABLE_ALL = "per_layer_token_embd.weight";   // Unsloth's Engram table, both layers' rows
constexpr char SHARED_GATE[] = "ffn_gate_shexp.weight", SHARED_UP[] = "ffn_up_shexp.weight";

constexpr int EG_LAYER[EG_LAYERS] = {1, 14};                    // ple.layers
constexpr int KV_SOURCES[] = {2, 8, 14, 20};                    // attention.kv_source_layers
constexpr int IDX_SOURCES[] = {2, 8, 14, 20, 24, 28, 32, 36};   // attention.indexer.source_layers
constexpr int CAND_SOURCE = 20;
constexpr int DS_TARGETS[] = {37, 38, 39};                      // dspark.target_layers: their stream means feed DSpark
// ple.layer_multipliers: the official engram.py's (numpy's PCG64 seeded 10007 x layer, odd and below
// 2^63 / 99092 / 2 so a compressed id times one cannot overflow int64), which nothing here can recompute; layer 1's
// four, then layer 14's
constexpr int64_t EG_MULT[EG_LAYERS * EG_NGRAM] = {76632096046245, 4839876093313, 35959672319349, 73987337458391,
                                                   67716810739261, 51510806800915, 30921347202721, 82619226485591};

std::string name_of(int b, const char* t) { return "blk." + std::to_string(b) + "." + t; }
std::string table_name(int l) { return name_of(EG_LAYER[l], "engram_embd.weight"); }

// the types a role takes: norms, the router, biases, sinks, the stream mixes and the Engram gate in f32; the matrices
// in Q8_0, Q6_K or a 16-bit or f32 copy of the checkpoint (Unsloth's UD-Q4_K_XL: Q8_0; UD-Q2_K_XL: all of the first three; DSpark: BF16), Q8_0 on
// the cards; the trunk's routed experts as DeepSeek ships them or in an i-quant (EXPERT), DSpark's as shipped; the Engram table in a format whose rows
// the host dequantizes
// (ds41 WP11: DSpark's Markov head, BF16 as the checkpoint ships it: the draft head reads its rows as BF16)
enum class Ty : uint8_t { F32, DENSE, MXFP4, EXPERT, TABLE, BF16 };
bool type_ok(Ty want, uint32_t t) {
    iq::Kind k;
    switch (want) {
        case Ty::F32: return t == T_F32;
        case Ty::DENSE: return t == T_Q8_0 || t == T_Q6_K || t == T_F16 || t == T_BF16 || t == T_F32;
        case Ty::MXFP4: return t == T_MXFP4;
        case Ty::EXPERT: return t == T_VTQ_T2P5 || iq::kind_of(t, k);
        case Ty::TABLE: return t == T_Q6_K || t == T_Q8_0;
        case Ty::BF16: return t == T_BF16;
    }
    return false;
}
const char* ty_name(Ty t) {
    switch (t) {
        case Ty::F32: return "F32";
        case Ty::DENSE: return "Q8_0, Q6_K, F16, BF16 or F32";
        case Ty::MXFP4: return "MXFP4";
        case Ty::EXPERT: return "MXFP4, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or VTQ_T2P5";
        case Ty::TABLE: return "Q6_K or Q8_0";
        case Ty::BF16: return "BF16";
    }
    return "?";
}

// how a tensor divides over a stage's cards (CardPlan): whole on each; by output group; by FF block (the shared
// expert's slices); the routed experts by FF block (counted apart: only the resident ones are on a card); by output
// row (the last stage's); in host memory (the embeddings); on the disk (the Engram table, read a row at a time)
enum class Share : uint8_t { COPY, GROUP, FFB, EXPERT, VOCAB, HOST, DISK };

struct Want {
    Ty ty;
    int64_t ne[4];
    Share share;
    int layer;       // the trunk block it belongs to; -1 the head (output rows and norm) or none
    bool optional;   // may be absent (the VL router bias: text never reads it)
};

struct Contract {
    std::map<std::string, Want> w;
    void add(const std::string& name, Ty ty, std::initializer_list<int64_t> ne, Share sh, int layer, bool optional = false) {
        Want x{ty, {1, 1, 1, 1}, sh, layer, optional};
        int d = 0;
        for (int64_t v : ne) x.ne[d++] = v;
        w[name] = x;
    }
};

std::string shape(const int64_t (&ne)[4]) {
    int n = 4;
    while (n > 1 && ne[n - 1] == 1) --n;
    std::string s = "[";
    for (int d = 0; d < n; ++d) s += (d ? ", " : "") + std::to_string(ne[d]);
    return s + "]";
}

template <class V>
std::string list(const V& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

std::string num(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%.9g", v);
    return b;
}

struct Errs {
    std::vector<std::string> v;
    void add(std::string s) { v.push_back(std::move(s)); }
};

// an integer key that must be want
void key_is(const Layout& L, const std::string& key, int64_t want, const char* what, Errs& e) {
    auto it = L.ints.find(key);
    if (it == L.ints.end())
        e.add(key + ": missing (want the integer " + std::to_string(want) + ", " + what + ")");
    else if (it->second != want)
        e.add(key + " = " + std::to_string(it->second) + ", want " + std::to_string(want) + " (" + what + ")");
}

// a float key that must be want at the GGUF's f32 width
void f32_is(const Layout& L, const std::string& key, double want, const char* what, Errs& e) {
    auto it = L.floats.find(key);
    if (it == L.floats.end())
        e.add(key + ": missing (want " + num(want) + ", " + what + ")");
    else if ((float) it->second != (float) want)
        e.add(key + " = " + num(it->second) + ", want " + num(want) + " (" + what + ")");
}

void str_is(const Layout& L, const std::string& key, const std::string& want, const char* what, Errs& e) {
    auto it = L.strs.find(key);
    if (it == L.strs.end())
        e.add(key + ": missing (want '" + want + "', " + what + ")");
    else if (it->second != want)
        e.add(key + " is '" + it->second + "', want '" + want + "' (" + what + ")");
}

// an integer array that must be want; false when it is not
template <class V>
bool array_is(const Layout& L, const std::string& key, const V& want, const char* what, Errs& e) {
    const std::vector<int64_t> w(std::begin(want), std::end(want));
    auto it = L.arrays.find(key);
    if (it == L.arrays.end()) {
        e.add(key + ": missing (want " + list(w) + ", " + what + ")");
        return false;
    }
    if (it->second == w) return true;
    if (it->second.size() != w.size())
        e.add(key + ": " + std::to_string(it->second.size()) + " values, want " + std::to_string(w.size()) + " (" + what + ")");
    else
        e.add(key + " = " + list(it->second) + ", want " + list(w) + " (" + what + ")");
    return false;
}

// a float array of one positive finite value a block
std::vector<float> per_block_floats(const Layout& L, const std::string& key, int n, const char* what, Errs& e) {
    auto it = L.float_arrays.find(key);
    if (it == L.float_arrays.end()) {
        e.add(key + ": missing (want " + std::to_string(n) + " floats, " + what + ")");
        return {};
    }
    if ((int) it->second.size() != n) {
        e.add(key + ": " + std::to_string(it->second.size()) + " values, want one a block (" + std::to_string(n) + ", " + what + ")");
        return {};
    }
    std::vector<float> v;
    for (size_t i = 0; i < it->second.size(); ++i) {
        const double x = it->second[i];
        if (!(x > 0) || !std::isfinite(x)) e.add(key + "[" + std::to_string(i) + "] = " + num(x) + ", want a positive clamp");
        v.push_back((float) x);
    }
    return v;
}

// a key both files carry, which must be alike
void same_int(const Layout& D, const std::string& dk, const Layout& M, const std::string& mk, const char* what, Errs& e) {
    auto d = D.ints.find(dk);
    auto m = M.ints.find(mk);
    if (m == M.ints.end()) return;   // the main GGUF's own check names it
    if (d == D.ints.end())
        e.add(dk + ": missing (want the main GGUF's " + mk + " " + std::to_string(m->second) + ", " + what + ")");
    else if (d->second != m->second)
        e.add(dk + " = " + std::to_string(d->second) + ", the main GGUF's " + mk + " " + std::to_string(m->second) + " (" + what + ")");
}
void same_f32(const Layout& D, const std::string& dk, const Layout& M, const std::string& mk, const char* what, Errs& e) {
    auto d = D.floats.find(dk);
    auto m = M.floats.find(mk);
    if (m == M.floats.end()) return;
    if (d == D.floats.end())
        e.add(dk + ": missing (want the main GGUF's " + mk + " " + num(m->second) + ", " + what + ")");
    else if ((float) d->second != (float) m->second)
        e.add(dk + " = " + num(d->second) + ", the main GGUF's " + mk + " " + num(m->second) + " (" + what + ")");
}
void same_array(const Layout& D, const std::string& dk, const std::vector<int64_t>& want, const std::string& from, const char* what,
                Errs& e) {
    auto d = D.arrays.find(dk);
    if (d == D.arrays.end())
        e.add(dk + ": missing (want " + from + " " + list(want) + ", " + what + ")");
    else if (d->second != want)
        e.add(dk + " = " + list(d->second) + ", " + from + " " + list(want) + " (" + what + ")");
}

// keys of the file's architecture the engine does not read are refused by name: the official code and llama.cpp
// branch on their keys (a hash-routed layer, another gating, another compression), so a key the engine does not read
// may be a change to the model's math it would not make
void unknown_keys(const Layout& L, const std::string& prefix, const char* const* known, size_t n, const char* who, Errs& e) {
    for (const std::string& k : L.keys) {
        if (k.compare(0, prefix.size(), prefix) != 0) continue;
        bool ok = false;
        for (size_t i = 0; i < n && !ok; ++i) ok = k == prefix + known[i];
        if (!ok) e.add(std::string(who) + k + ": a key the engine does not read (it may change the model's math)");
    }
}

void arch_is(const Layout& L, const char* want, const char* who, Errs& e) {
    auto a = L.strs.find("general.architecture");
    if (a == L.strs.end() || a->second != want)
        e.add(std::string(who) + "general.architecture is " + (a == L.strs.end() ? std::string("missing") : "'" + a->second + "'") +
              ", want '" + want + "'");
}

// every deepseek41.* key the main GGUF carries and the engine reads (vocab_size, when a converter writes it)
const char* const KNOWN_KEYS[] = {
    "block_count", "context_length", "embedding_length", "embedding_length_out", "vocab_size",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.layer_norm_rms_epsilon", "attention.q_lora_rank", "attention.sliding_window",
    "attention.output_group_count", "attention.output_lora_rank", "attention.compress_ratios",
    "attention.compress_rope_freq_base", "attention.kv_source_layers", "attention.indexer.head_count",
    "attention.indexer.key_length", "attention.indexer.top_k", "attention.indexer.source_layers",
    "attention.indexer.candidate_source_layer", "attention.indexer.candidate_top_k_blocks",
    "attention.indexer.candidate_block_size", "rope.dimension_count", "rope.freq_base", "rope.scaling.type",
    "rope.scaling.factor", "rope.scaling.original_context_length", "rope.scaling.yarn_beta_fast",
    "rope.scaling.yarn_beta_slow", "expert_count", "expert_used_count", "expert_feed_forward_length",
    "expert_shared_count", "expert_weights_scale", "expert_weights_norm", "expert_gating_func", "swiglu_clamp_exp",
    "swiglu_clamp_shexp", "hyper_connection.count", "hyper_connection.sinkhorn_iterations", "hyper_connection.epsilon",
    "hash_layer_count", "ple.layers", "ple.ngram_size", "ple.heads_per_ngram", "embedding_length_per_layer_input",
    "ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes", "engram.vocab_size", "engram.pad_token_id",
    "engram.compressed_vocab_size", "engram.token_map", "dspark.block_size", "dspark.noise_token_id",
    "dspark.target_layers", "dspark.markov_rank", "dspark.expert_count", "dspark.expert_used_count",
};

// every dflash.* key DSpark's GGUF carries and the engine reads
const char* const KNOWN_DS_KEYS[] = {
    "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length", "rope.dimension_count",
    "rope.freq_base", "attention.layer_norm_rms_epsilon", "attention.q_lora_rank", "attention.sliding_window",
    "expert_count", "expert_used_count", "expert_feed_forward_length", "expert_shared_count", "expert_weights_scale",
    "expert_weights_norm", "expert_gating_func", "swiglu_clamp_exp", "swiglu_clamp_shexp",
    "attention.output_group_count", "attention.output_lora_rank", "attention.compress_ratios",
    "hyper_connection.count", "hyper_connection.sinkhorn_iterations", "hyper_connection.epsilon",
    "hyper_connection.single_pass", "block_size", "target_layers", "sample_from_anchor", "has_confidence_head",
};

bool is_prime(int64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (int64_t d = 3; d * d <= n; d += 2)
        if (n % d == 0) return false;
    return true;
}

// the Engram heads' sizes as the official EngramLayout.from_args draws them: for each layer, each n-gram order and
// each head, the smallest prime above engram.vocab_size - 1 not drawn before (so the 48 smallest primes from 16M, in
// order); each layer's 24 heads' rows lie back to back
std::vector<int64_t> engram_primes() {
    std::vector<int64_t> v;
    std::set<int64_t> seen;
    for (int l = 0; l < EG_LAYERS; ++l)
        for (int o = 0; o < EG_NGRAM - 1; ++o) {
            int64_t cur = EG_PRIME_FROM - 1;
            for (int h = 0; h < EG_HEADS; ++h) {
                int64_t c = cur + 1;
                while (!is_prime(c) || seen.count(c)) ++c;
                seen.insert(c);
                v.push_back(c);
                cur = c;
            }
        }
    return v;
}

// the keys of the main GGUF, with the engine's values; the structure keys (blocks, compression, sources, Engram
// layers) also give the blocks, so the plan stops after these when one of them is off
void model_keys(const Layout& L, Plan& p, Errs& e, bool& structure_ok, bool fp8_engram) {
    unknown_keys(L, P, KNOWN_KEYS, sizeof KNOWN_KEYS / sizeof *KNOWN_KEYS, "", e);
    arch_is(L, "deepseek41", "", e);
    const size_t before = e.v.size();
    key_is(L, P + "block_count", NL, "trunk blocks: DSpark's are its own GGUF's", e);
    std::vector<int> ratios;
    for (int l = 0; l < NRATIO; ++l) ratios.push_back(l < 2 || l >= NL ? 0 : l < CAND_SOURCE ? 2 : 1);
    array_is(L, P + "attention.compress_ratios", ratios, "40 trunk blocks and 3 DSpark blocks: the window only, 2:1 pooled rows, a row a token", e);
    array_is(L, P + "attention.kv_source_layers", KV_SOURCES, "the blocks that make compressed rows and index keys", e);
    array_is(L, P + "attention.indexer.source_layers", IDX_SOURCES, "the blocks that pick rows", e);
    key_is(L, P + "attention.indexer.candidate_source_layer", CAND_SOURCE, "the block that keeps candidate blocks", e);
    array_is(L, P + "ple.layers", EG_LAYER, "the blocks Engram feeds", e);
    structure_ok = e.v.size() == before;
    if (structure_ok) p.ratios.assign(ratios.begin(), ratios.end());

    if (auto c = L.ints.find(P + "context_length"); c != L.ints.end()) p.ctx_train = (int) std::min<int64_t>(c->second, 1 << 30);
    key_is(L, P + "context_length", 1 << 20, "the trained context: YaRN's 65536 x 16", e);
    key_is(L, P + "embedding_length", N, "a residual stream's width", e);
    key_is(L, P + "embedding_length_out", D, "the four streams", e);
    if (L.ints.count(P + "vocab_size")) key_is(L, P + "vocab_size", VOCAB, "the vocabulary", e);
    key_is(L, P + "attention.head_count", NQH, "query heads", e);
    key_is(L, P + "attention.head_count_kv", 1, "one row a token, both K and V", e);
    key_is(L, P + "attention.key_length", HD, "the K/V row's width", e);
    key_is(L, P + "attention.value_length", HD, "the K/V row's width: V is K", e);
    key_is(L, P + "attention.q_lora_rank", QLR, "the query LoRA's rank", e);
    key_is(L, P + "attention.sliding_window", WIN, "the raw window", e);
    key_is(L, P + "attention.output_group_count", NGRP, "the output LoRA's groups", e);
    key_is(L, P + "attention.output_lora_rank", OLR, "the output LoRA's rank", e);
    key_is(L, P + "rope.dimension_count", NROPE, "the K/V row's rotary dims, its last 64", e);
    f32_is(L, P + "rope.freq_base", 10000, "window-only blocks' theta", e);
    f32_is(L, P + "attention.compress_rope_freq_base", 160000, "compressed blocks' theta", e);
    str_is(L, P + "rope.scaling.type", "yarn", "compressed blocks' scaling", e);
    f32_is(L, P + "rope.scaling.factor", 16, "YaRN's factor", e);
    key_is(L, P + "rope.scaling.original_context_length", 65536, "YaRN's original context", e);
    f32_is(L, P + "rope.scaling.yarn_beta_fast", 32, "YaRN's fast beta", e);
    f32_is(L, P + "rope.scaling.yarn_beta_slow", 1, "YaRN's slow beta", e);
    f32_is(L, P + "attention.layer_norm_rms_epsilon", 1e-20, "every RMS norm's: their statistics in f32", e);
    key_is(L, P + "attention.indexer.head_count", IDX_H, "indexer heads", e);
    key_is(L, P + "attention.indexer.key_length", IDX_D, "the indexer's key width", e);
    key_is(L, P + "attention.indexer.top_k", IDX_TOP, "rows a query picks", e);
    key_is(L, P + "attention.indexer.candidate_top_k_blocks", CAND_TOP, "candidate blocks kept", e);
    key_is(L, P + "attention.indexer.candidate_block_size", CAND_BLOCK, "rows a candidate block", e);
    key_is(L, P + "expert_count", NEXP, "routed experts", e);
    key_is(L, P + "expert_used_count", TOPK, "experts a token", e);
    key_is(L, P + "expert_feed_forward_length", FF, "an expert's FF width", e);
    key_is(L, P + "expert_shared_count", 1, "shared experts", e);
    f32_is(L, P + "expert_weights_scale", 1.5, "the chosen experts' weights after normalizing", e);
    key_is(L, P + "expert_weights_norm", 1, "the chosen experts' weights normalized", e);
    key_is(L, P + "expert_gating_func", 4, "sqrt(softplus) scores", e);
    key_is(L, P + "hyper_connection.count", HC, "residual streams", e);
    key_is(L, P + "hyper_connection.sinkhorn_iterations", SINKHORN, "the mixes' Sinkhorn rounds", e);
    f32_is(L, P + "hyper_connection.epsilon", 1e-6, "the Sinkhorn rounds' eps", e);
    key_is(L, P + "hash_layer_count", 0, "hash-routed blocks: V4's, none in V4.1", e);
    p.clamp_exp = per_block_floats(L, P + "swiglu_clamp_exp", NL, "the routed experts' SwiGLU clamp", e);
    p.clamp_shexp = per_block_floats(L, P + "swiglu_clamp_shexp", NL, "the shared expert's SwiGLU clamp", e);
    auto fl = [&](const std::string& k) { auto it = L.floats.find(k); return it == L.floats.end() ? 0.0 : it->second; };
    p.eps = (float) fl(P + "attention.layer_norm_rms_epsilon");
    p.hc_eps = (float) fl(P + "hyper_connection.epsilon");
    p.expert_scale = (float) fl(P + "expert_weights_scale");
    p.rope_base = fl(P + "rope.freq_base");
    p.crope_base = fl(P + "attention.compress_rope_freq_base");
    p.yarn_factor = fl(P + "rope.scaling.factor");
    p.yarn_beta_fast = fl(P + "rope.scaling.yarn_beta_fast");
    p.yarn_beta_slow = fl(P + "rope.scaling.yarn_beta_slow");
    if (auto o = L.ints.find(P + "rope.scaling.original_context_length"); o != L.ints.end()) p.yarn_orig = (int) std::min<int64_t>(o->second, 1 << 30);

    // Engram: the hash's constants, the official layout's
    key_is(L, P + "ple.ngram_size", EG_NGRAM, "n-grams of 2 to 4 tokens", e);
    key_is(L, P + "ple.heads_per_ngram", EG_HEADS, "heads an n-gram order", e);
    key_is(L, P + "embedding_length_per_layer_input", EG_DIM, "an Engram row's width", e);
    key_is(L, P + "engram.vocab_size", EG_PRIME_FROM, "where the heads' primes start", e);
    key_is(L, P + "engram.pad_token_id", 2, "the n-grams' pad token, <|pad|>: not the tokenizer's pad 1", e);
    key_is(L, P + "engram.compressed_vocab_size", EG_IDS, "the compressed token ids", e);
    if (array_is(L, P + "ple.layer_multipliers", EG_MULT, "the hash's multipliers, 4 a layer: the official engram.py's", e))
        p.eg_mult.assign(std::begin(EG_MULT), std::end(EG_MULT));
    const std::vector<int64_t> primes = engram_primes();
    if (array_is(L, P + "ple.head_vocab_sizes", primes, "the heads' sizes: the 48 smallest primes from engram.vocab_size, as the official layout draws them", e))
        p.eg_vocab = primes;
    if (auto it = L.arrays.find(P + "ple.head_offsets"); it == L.arrays.end()) {
        e.add(P + "ple.head_offsets: missing (48 offsets: the heads' rows back to back)");
    } else if (it->second.size() != primes.size()) {
        e.add(P + "ple.head_offsets: " + std::to_string(it->second.size()) + " values, want " + std::to_string(primes.size()) +
              " (24 heads a layer)");
    } else {
        int64_t at = 0;
        bool ok = true;
        for (size_t i = 0; i < primes.size() && ok; ++i) {
            if (it->second[i] != at) {
                e.add(P + "ple.head_offsets[" + std::to_string(i) + "] = " + std::to_string(it->second[i]) + ", want " + std::to_string(at) +
                      " (the heads' rows back to back, both layers' in one run)");
                ok = false;
            }
            at += primes[i];
        }
        if (ok) p.eg_off = it->second;
    }
    if (auto pad = L.ints.find(P + "engram.pad_token_id"); pad != L.ints.end()) p.eg_pad_token = (int) pad->second;
    if (auto it = L.sums.find(P + "engram.token_map"); it == L.sums.end()) {
        if (!fp8_engram || L.keys.count(P + "engram.token_map"))
            e.add(P + "engram.token_map: expected a compressed id for each of the 129280 tokens");
    } else {
        const ArraySum& s = it->second;
        if (s.n != VOCAB) e.add(P + "engram.token_map: " + std::to_string(s.n) + " ids, want one a token (" + std::to_string(VOCAB) + ")");
        if (s.min < 0 || s.max >= EG_IDS)
            e.add(P + "engram.token_map: ids " + std::to_string(s.min) + " to " + std::to_string(s.max) + ", want them in 0 to " +
                  std::to_string(EG_IDS - 1) + " (below compressed_vocab_size)");
        else if (s.distinct != EG_IDS)
            e.add(P + "engram.token_map: " + std::to_string(s.distinct) + " distinct ids, want every one of the " + std::to_string(EG_IDS) +
                  " (the official map numbers each normalized text in turn)");
    }

    // DSpark's constants, held here against its own GGUF's (dspark_keys)
    key_is(L, P + "dspark.block_size", DS_BLOCK, "drafts a block", e);
    key_is(L, P + "dspark.noise_token_id", DS_NOISE, "the block's filler token, <|System|>'s id", e);
    array_is(L, P + "dspark.target_layers", DS_TARGETS, "the blocks whose input streams feed DSpark", e);
    key_is(L, P + "dspark.markov_rank", DS_MARKOV, "the draft head's bigram rank", e);
    key_is(L, P + "dspark.expert_count", DS_NEXP, "DSpark's routed experts", e);
    key_is(L, P + "dspark.expert_used_count", DS_TOPK, "DSpark's experts a token", e);

    if (auto t = L.sums.find("tokenizer.ggml.tokens"); t == L.sums.end())
        e.add("tokenizer.ggml.tokens: no length and hash (a layout from before tools/gguf_layout.py wrote them)");
    else if (t->second.n != VOCAB)
        e.add("tokenizer.ggml.tokens: " + std::to_string(t->second.n) + " tokens, want the vocabulary's " + std::to_string(VOCAB));
}

// The streaming encoder records only part of the configuration. The omitted
// fields below are those of the exact checkpoint revision named by its header.
void vtq_model_keys(const Layout& L, Plan& p, Errs& e) {
    const std::string prefix = "deepseek_v41.";
    const char* const known[] = {
        "source_revision", "vtq_tier", "block_count", "embedding_length", "vocab_size",
        "context_length", "attention.head_count", "attention.key_length", "attention.q_lora_rank",
        "attention.o_lora_rank", "attention.o_groups", "hyper_connection.count", "expert_count",
        "expert_used_count", "expert_feed_forward_length",
    };
    unknown_keys(L, prefix, known, std::size(known), "VTQ_T2P5: ", e);
    str_is(L, prefix + "source_revision", VTQ_REVISION, "the checkpoint whose configuration was pinned", e);
    str_is(L, prefix + "vtq_tier", "VTQ_T2P5", "the supported VTQ tier", e);
    const std::pair<const char*, int> expected[] = {
        {"block_count", NL}, {"embedding_length", N}, {"vocab_size", VOCAB}, {"context_length", 1 << 20},
        {"attention.head_count", NQH}, {"attention.key_length", HD}, {"attention.q_lora_rank", QLR},
        {"attention.o_lora_rank", OLR}, {"attention.o_groups", NGRP}, {"hyper_connection.count", HC},
        {"expert_count", NEXP}, {"expert_used_count", TOPK}, {"expert_feed_forward_length", FF},
    };
    for (const auto& [key, value] : expected) key_is(L, prefix + key, value, "the pinned checkpoint", e);
    const auto tok = L.sums.find("tokenizer.ggml.tokens");
    if (tok == L.sums.end() || tok->second.n != VOCAB)
        e.add("VTQ_T2P5: tokenizer.ggml.tokens must hold the pinned vocabulary");
    for (int l = 0; l < NRATIO; ++l) p.ratios.push_back(l < 2 || l >= NL ? 0 : l < CAND_SOURCE ? 2 : 1);
    p.ctx_train = 1 << 20;
    p.eps = 1e-20f;
    p.hc_eps = 1e-6f;
    p.expert_scale = 1.5f;
    p.rope_base = 10000;
    p.crope_base = 160000;
    p.yarn_factor = 16;
    p.yarn_beta_fast = 32;
    p.yarn_beta_slow = 1;
    p.yarn_orig = 65536;
    p.clamp_exp.assign(NL, 10.0f);
    p.clamp_shexp = p.clamp_exp;
    p.eg_mult.assign(std::begin(EG_MULT), std::end(EG_MULT));
    p.eg_vocab = engram_primes();
    p.eg_pad_token = 2;
    int64_t offset = 0;
    for (int64_t n : p.eg_vocab) {
        p.eg_off.push_back(offset);
        offset += n;
    }
}

bool architecture(const Layout& layout, const char* name) {
    const auto it = layout.strs.find("general.architecture");
    return it != layout.strs.end() && it->second == name;
}
Layout vtq_core_layout(const Layout& source) {
    Layout out = source;
    out.tensors.clear();
    for (const auto& [name, t] : source.tensors) {
        const auto engine_name = vtq_tensor_name(name, false);
        if (!out.tensors.emplace(engine_name, t).second)
            throw std::runtime_error("ds41 VTQ_T2P5: two tensors for " + engine_name);
        if (vtq_tensor_name(engine_name, true) != name)
            throw std::runtime_error("ds41 VTQ_T2P5: invalid file tensor name " + name);
    }
    return out;
}

// the blocks from the structure keys, by the official rule: a block reads the latest K/V source and index source at or
// below it, which must compress alike; the candidate source's later index sources pick within its blocks
std::vector<Block> blocks_of(const std::vector<int>& ratios, Errs& e) {
    std::vector<Block> b((size_t) NL);
    const std::set<int> kv(std::begin(KV_SOURCES), std::end(KV_SOURCES)), idx(std::begin(IDX_SOURCES), std::end(IDX_SOURCES));
    int last_kv = -1, last_idx = -1;
    for (int l = 0; l < NL; ++l) {
        const int r = ratios[(size_t) l];
        if ((kv.count(l) || idx.count(l)) && r == 0) e.add("block " + std::to_string(l) + ": a source block with compress ratio 0");
        if (kv.count(l)) last_kv = l;
        if (idx.count(l)) last_idx = l;
        if (r == 0) continue;
        if (last_kv < 0 || last_idx < last_kv || ratios[(size_t) last_kv] != r || ratios[(size_t) last_idx] != r) {
            e.add("block " + std::to_string(l) + ": compress ratio " + std::to_string(r) + " without K/V and index sources of that ratio at or below it");
            continue;
        }
        Block& x = b[(size_t) l];
        x.ratio = r, x.kv_src = last_kv, x.idx_src = last_idx, x.kv_own = last_kv == l, x.idx_own = last_idx == l;
        x.cand_src = l == CAND_SOURCE;
        x.cand_use = x.idx_own && l > CAND_SOURCE;
    }
    for (int k = 0; k < EG_LAYERS; ++k) b[(size_t) EG_LAYER[k]].engram = k;
    return b;
}

// a block's tensors: attention, its compressor and indexer when it owns them, Engram's projections, the router and the
// experts, the stream mixes. The draft's blocks (draft) are window-only with DSpark's experts and no VL bias
void block_tensors(Contract& c, const std::string& b, const Block& x, int layer, bool draft, bool vtq_source = false) {
    const int nexp = draft ? DS_NEXP : NEXP;
    c.add(b + "attn_norm.weight", Ty::F32, {N}, Share::COPY, layer);
    c.add(b + "attn_q_a.weight", Ty::DENSE, {N, QLR}, Share::COPY, layer);
    c.add(b + "attn_q_a_norm.weight", Ty::F32, {QLR}, Share::COPY, layer);
    c.add(b + "attn_q_b.weight", Ty::DENSE, {QLR, NQH * HD}, Share::GROUP, layer);
    c.add(b + "attn_kv.weight", Ty::DENSE, {N, HD}, Share::COPY, layer);
    c.add(b + "attn_kv_a_norm.weight", Ty::F32, {HD}, Share::COPY, layer);
    c.add(b + "attn_sinks.weight", Ty::F32, {NQH}, Share::COPY, layer);
    c.add(b + "attn_output_a.weight", Ty::DENSE, {NQH * HD / NGRP, NGRP * OLR}, Share::GROUP, layer);
    c.add(b + "attn_output_b.weight", Ty::DENSE, {NGRP * OLR, N}, Share::GROUP, layer);
    if (x.kv_own) {
        c.add(b + "attn_compressor_kv.weight", Ty::DENSE, {N, HD}, Share::COPY, layer);
        c.add(b + "attn_compressor_norm.weight", Ty::F32, {HD}, Share::COPY, layer);
        if (x.ratio > 1) c.add(b + "attn_compressor_gate.weight", Ty::DENSE, {N, HD}, Share::COPY, layer);
        c.add(b + "indexer.attn_k.weight", Ty::DENSE, {HD, IDX_D}, Share::COPY, layer);
        c.add(b + "indexer.k_norm.weight", Ty::F32, {IDX_D}, Share::COPY, layer);
    }
    if (x.idx_own) {
        c.add(b + "indexer.attn_q_b.weight", Ty::DENSE, {QLR, IDX_H * IDX_D}, Share::COPY, layer);
        c.add(b + "indexer.proj.weight", Ty::DENSE, {N, IDX_H}, Share::COPY, layer);
    }
    if (x.engram >= 0) {
        c.add(b + "engram_gate.weight", Ty::F32, {N, HC}, Share::COPY, layer);
        if (vtq_source) c.add(b + "engram_k.weight", Ty::F32, {N, HC}, Share::HOST, layer);
        c.add(b + "engram_kv.weight", Ty::DENSE, {EG_COLS * EG_DIM, N * (HC + 1)}, Share::COPY, layer);
    }
    c.add(b + "ffn_norm.weight", Ty::F32, {N}, Share::COPY, layer);
    c.add(b + "ffn_gate_inp.weight", Ty::F32, {N, nexp}, Share::COPY, layer);
    c.add(b + "exp_probs_b.bias", Ty::F32, {nexp}, Share::COPY, layer);
    c.add(b + "exp_probs_b_vl.bias", Ty::F32, {nexp}, Share::COPY, layer, true);
    c.add(b + SHARED_GATE, Ty::DENSE, {N, FF}, Share::FFB, layer);
    c.add(b + SHARED_UP, Ty::DENSE, {N, FF}, Share::FFB, layer);
    c.add(b + "ffn_down_shexp.weight", Ty::DENSE, {FF, N}, Share::FFB, layer);
    const Ty experts = draft ? Ty::MXFP4 : Ty::EXPERT;
    c.add(b + "ffn_gate_exps.weight", experts, {N, FF, nexp}, Share::EXPERT, layer);
    c.add(b + "ffn_up_exps.weight", experts, {N, FF, nexp}, Share::EXPERT, layer);
    c.add(b + "ffn_down_exps.weight", experts, {FF, N, nexp}, Share::EXPERT, layer);
    for (const char* part : {"attn", "ffn"}) {
        const std::string h = b + "hc_" + part + "_";
        c.add(h + "fn.weight", Ty::F32, {D, HC_MIX}, Share::COPY, layer);
        c.add(h + "base.weight", Ty::F32, {HC_MIX}, Share::COPY, layer);
        c.add(h + "scale.weight", Ty::F32, {3}, Share::COPY, layer);
    }
}

void hold_to(const Layout& L, const Contract& c, const std::string& who, Errs& e) {
    for (const auto& [name, want] : c.w) {
        auto it = L.tensors.find(name);
        if (it == L.tensors.end()) {
            if (!want.optional) e.add(who + ": no tensor " + name + " (" + ty_name(want.ty) + " " + shape(want.ne) + ")");
            continue;
        }
        const TensorDesc& t = it->second;
        if (!type_ok(want.ty, t.type)) e.add(who + ": " + name + " is " + type_name(t.type) + ", want " + ty_name(want.ty));
        bool same = true;
        for (int d = 0; d < 4; ++d) same = same && t.ne[d] == want.ne[d];
        if (!same) e.add(who + ": " + name + " is " + shape(t.ne) + ", want " + shape(want.ne));
    }
    for (const auto& [name, t] : L.tensors)
        if (!c.w.count(name)) e.add(who + ": tensor " + name + " (" + type_name(t.type) + " " + shape(t.ne) + ") is not one the engine knows");
}

size_t nbytes(const TensorDesc& t) {
    const TypeInfo ti = type_info(t.type);
    return (size_t) (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] / ti.block) * (size_t) ti.bytes;
}

// what a whole tensor of the contract takes on a card: a dense matrix is Q8_0 there
size_t card_bytes(const TensorDesc& t, Ty ty) { return ty == Ty::DENSE ? (size_t) (t.ne[0] / 32 * t.ne[1]) * 34 : nbytes(t); }

// a stage's routed experts are of one size in the file DeepSeek shipped; where they are not, their mean
size_t mean_expert(const Plan& p, int lo, int hi) {
    size_t all = 0;
    for (int l = lo; l < hi; ++l) all += expert_bytes(p, l);
    return all / (size_t) (hi - lo);
}

std::string shard_list(const std::vector<int>& absent, int64_t count) {
    std::string s;
    for (size_t i = 0; i < absent.size(); ++i) s += (i ? (i + 1 == absent.size() ? " and " : ", ") : "") + std::to_string(absent[i]);
    return s + " of " + std::to_string(count);
}

// the files a layout came from: one split set (some of its shards, or all), each shard once
RoleInfo files_of(const Layout& L, Role role, const std::string& who, Errs& e) {
    RoleInfo r;
    r.role = role;
    r.files = L.files;
    r.tensors = L.tensors.size();
    if (L.files.empty()) {
        e.add(who + ": the layout lists no files (tools/gguf_layout.py writes them)");
        return r;
    }
    const FileDesc& f0 = L.files[0];
    std::set<int64_t> seen;
    int64_t held = 0;
    bool ok = true;
    for (size_t i = 0; i < L.files.size(); ++i) {
        const FileDesc& f = L.files[i];
        held += f.held;
        if (f.count != f0.count || f.tensors != f0.tensors) {
            e.add(who + ": file " + std::to_string(i + 1) + " is of a set of " + std::to_string(f.count) + " shards and " + std::to_string(f.tensors) +
                  " tensors, the first file's of " + std::to_string(f0.count) + " and " + std::to_string(f0.tensors));
            ok = false;
        } else if (f.no < 0 || f.no >= f.count) {
            e.add(who + ": file " + std::to_string(i + 1) + " is shard " + std::to_string(f.no + 1) + " of " + std::to_string(f.count));
            ok = false;
        } else if (!seen.insert(f.no).second) {
            e.add(who + ": shard " + std::to_string(f.no + 1) + " of " + std::to_string(f.count) + " given twice");
            ok = false;
        }
    }
    if (!ok) return r;
    for (int64_t s = 0; s < f0.count; ++s)
        if (!seen.count(s)) r.absent.push_back((int) s + 1);
    r.missing = f0.tensors - held;
    if (held != (int64_t) L.tensors.size())
        e.add(who + ": the files hold " + std::to_string(held) + " tensors, the layout lists " + std::to_string(L.tensors.size()));
    if (r.missing < 0)
        e.add(who + ": the files hold " + std::to_string(held) + " tensors, more than their set's " + std::to_string(f0.tensors));
    return r;
}

// DSpark's keys: its own (dflash.*), the main GGUF's where both carry one, and the main GGUF's dspark.* constants.
// ds41 WP11: every dflash.* key is also pinned to the value the draft forward is written for (src/ds41_dspark.hpp and
// the official DSparkBlock / forward_spec, model.py:1022-1159, 1277-1285), so a wrong value is named against the engine's
// even when the main GGUF carries the same one; the tokenizer's scalars must be the main GGUF's too
void dspark_keys(const Layout& D, const Layout& M, Errs& e, Plan& p) {
    const char* who = "DSpark: ";
    unknown_keys(D, Q, KNOWN_DS_KEYS, sizeof KNOWN_DS_KEYS / sizeof *KNOWN_DS_KEYS, who, e);
    arch_is(D, "dflash", who, e);
    Errs d;
    const bool vtq = p.vtq_source;
    if (vtq) str_is(D, "general.version", "1214", "the VTQ trunk's checkpoint", d);
    {   // DSpark's compiled shapes and the shared trunk constants.
        const int ratios[DS_BLOCKS] = {0, 0, 0};
        key_is(D, Q + "context_length", vtq ? p.ctx_train : 1 << 20, "the trained context, the trunk's", d);
        f32_is(D, Q + "rope.freq_base", vtq ? p.rope_base : 10000, "its blocks' theta: window only, plain (no YaRN)", d);
        f32_is(D, Q + "attention.layer_norm_rms_epsilon", vtq ? p.eps : 1e-20, "every RMS norm's, the trunk's", d);
        key_is(D, Q + "expert_count", DS_NEXP, "DSpark's routed experts: its router is compiled for 128", d);
        key_is(D, Q + "expert_used_count", DS_TOPK, "DSpark's experts a token: its router picks 3", d);
        f32_is(D, Q + "expert_weights_scale", vtq ? p.expert_scale : 1.5, "the chosen experts' weights after normalizing", d);
        if (vtq)
            array_is(D, Q + "attention.compress_ratios", std::vector<int>(p.ratios.begin() + NL, p.ratios.end()),
                     "the VTQ plan's window-only draft blocks", d);
        else
            array_is(D, Q + "attention.compress_ratios", ratios, "DSpark's blocks attend to the window alone", d);
        f32_is(D, Q + "hyper_connection.epsilon", vtq ? p.hc_eps : 1e-6, "the Sinkhorn rounds' eps", d);
        key_is(D, Q + "block_size", DS_BLOCK, "drafts a block: the anchor and 4 noise tokens", d);
        array_is(D, Q + "target_layers", DS_TARGETS, "the trunk blocks whose input streams feed fc", d);
        key_is(D, "tokenizer.ggml.mask_token_id", DS_NOISE, "the block's noise token, <|System|>'s id", d);
        for (const char* k : {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"})
            same_int(D, k, M, k, "the trunk's tokenizer", d);
        // The trunk formats the prompt. The draft sees token ids and its own fixed noise token.
        if (!vtq)
            for (const char* k : {"tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"})
                same_int(D, k, M, k, "the trunk's tokenizer", d);
        for (const char* k : {"tokenizer.ggml.model", "tokenizer.ggml.pre"}) {
            auto ds = D.strs.find(k), ms = M.strs.find(k);
            if (ms == M.strs.end()) continue;
            if (ds == D.strs.end())
                d.add(std::string(k) + ": missing (want the main GGUF's '" + ms->second + "')");
            else if (ds->second != ms->second)
                d.add(std::string(k) + " is '" + ds->second + "', the main GGUF's '" + ms->second + "' (the trunk's tokenizer)");
        }
        if (auto t = D.sums.find("tokenizer.ggml.tokens"); t != D.sums.end() && t->second.n != VOCAB)
            d.add("tokenizer.ggml.tokens: " + std::to_string(t->second.n) + " tokens, want the vocabulary's " + std::to_string(VOCAB));
    }
    key_is(D, Q + "block_count", DS_BLOCKS, "DSpark's blocks: compress_ratios' last 3", d);
    same_int(D, Q + "context_length", M, P + "context_length", "the trained context", d);
    key_is(D, Q + "embedding_length", N, "a residual stream's width", d);
    key_is(D, Q + "feed_forward_length", FF, "its shared expert's FF width", d);
    key_is(D, Q + "attention.head_count", NQH, "query heads", d);
    key_is(D, Q + "attention.head_count_kv", 1, "one row a token, both K and V", d);
    key_is(D, Q + "attention.key_length", HD, "the K/V row's width", d);
    key_is(D, Q + "attention.value_length", HD, "the K/V row's width: V is K", d);
    key_is(D, Q + "rope.dimension_count", NROPE, "the K/V row's rotary dims", d);
    same_f32(D, Q + "rope.freq_base", M, P + "rope.freq_base", "window-only blocks' theta", d);
    same_f32(D, Q + "attention.layer_norm_rms_epsilon", M, P + "attention.layer_norm_rms_epsilon", "the RMS norms' eps", d);
    key_is(D, Q + "attention.q_lora_rank", QLR, "the query LoRA's rank", d);
    key_is(D, Q + "attention.sliding_window", WIN, "the window: its rings", d);
    same_int(D, Q + "expert_count", M, P + "dspark.expert_count", "DSpark's routed experts", d);
    same_int(D, Q + "expert_used_count", M, P + "dspark.expert_used_count", "DSpark's experts a token", d);
    key_is(D, Q + "expert_feed_forward_length", FF, "an expert's FF width", d);
    key_is(D, Q + "expert_shared_count", 1, "shared experts", d);
    same_f32(D, Q + "expert_weights_scale", M, P + "expert_weights_scale", "the chosen experts' weights after normalizing", d);
    key_is(D, Q + "expert_weights_norm", 1, "the chosen experts' weights normalized", d);
    key_is(D, Q + "expert_gating_func", 4, "sqrt(softplus) scores", d);
    p.ds_clamp_exp = per_block_floats(D, Q + "swiglu_clamp_exp", DS_BLOCKS, "the routed experts' SwiGLU clamp", d);
    p.ds_clamp_shexp = per_block_floats(D, Q + "swiglu_clamp_shexp", DS_BLOCKS, "the shared expert's SwiGLU clamp", d);
    key_is(D, Q + "attention.output_group_count", NGRP, "the output LoRA's groups", d);
    key_is(D, Q + "attention.output_lora_rank", OLR, "the output LoRA's rank", d);
    if (auto r = M.arrays.find(P + "attention.compress_ratios"); r != M.arrays.end() && (int) r->second.size() == NRATIO)
        same_array(D, Q + "attention.compress_ratios", std::vector<int64_t>(r->second.begin() + NL, r->second.end()),
                   "the main GGUF's compress_ratios' last 3", "window-only blocks", d);
    key_is(D, Q + "hyper_connection.count", HC, "residual streams", d);
    key_is(D, Q + "hyper_connection.sinkhorn_iterations", SINKHORN, "the mixes' Sinkhorn rounds", d);
    same_f32(D, Q + "hyper_connection.epsilon", M, P + "hyper_connection.epsilon", "the Sinkhorn rounds' eps", d);
    key_is(D, Q + "hyper_connection.single_pass", 1, "the V4.1 draft's single pass of the streams", d);
    same_int(D, Q + "block_size", M, P + "dspark.block_size", "drafts a block", d);
    if (auto t = M.arrays.find(P + "dspark.target_layers"); t != M.arrays.end())
        same_array(D, Q + "target_layers", t->second, "the main GGUF's dspark.target_layers", "a draft of another checkpoint", d);
    key_is(D, Q + "sample_from_anchor", 1, "the block starts at the trunk's sampled token", d);
    key_is(D, Q + "has_confidence_head", 1, "the confidence head (conf_proj)", d);
    same_int(D, "tokenizer.ggml.mask_token_id", M, P + "dspark.noise_token_id", "the block's filler token", d);
    auto dt = D.sums.find("tokenizer.ggml.tokens"), mt = M.sums.find("tokenizer.ggml.tokens");
    if (dt == D.sums.end())
        d.add("tokenizer.ggml.tokens: no length and hash (a layout from before tools/gguf_layout.py wrote them)");
    else if (mt != M.sums.end() && (dt->second.n != mt->second.n || dt->second.hash != mt->second.hash)) {
        char h[80];
        std::snprintf(h, sizeof h, " (%lld tokens, hash %016llx; the main GGUF's %lld, %016llx)", (long long) dt->second.n,
                      (unsigned long long) dt->second.hash, (long long) mt->second.n, (unsigned long long) mt->second.hash);
        d.add(std::string("tokenizer.ggml.tokens are not the main GGUF's") + h + ": a draft of another checkpoint");
    }
    for (auto& s : d.v) e.add(who + s);
}

void dspark_contract(Contract& c) {
    const Block window{};   // ratio 0: no compressor, no indexer
    for (int b = 0; b < DS_BLOCKS; ++b) block_tensors(c, name_of(b, ""), window, -1, true);
    c.add("fc.weight", Ty::DENSE, {(int64_t) (sizeof DS_TARGETS / sizeof *DS_TARGETS) * N, N}, Share::COPY, -1);
    c.add("enc.output_norm.weight", Ty::F32, {N}, Share::COPY, -1);
    c.add("output_norm.weight", Ty::F32, {N}, Share::COPY, -1);
    c.add("markov_w1.weight", Ty::BF16, {DS_MARKOV, VOCAB}, Share::COPY, -1);   // ds41 WP11: rows of 256 a token (the rank)
    c.add("markov_w2.weight", Ty::BF16, {DS_MARKOV, VOCAB}, Share::COPY, -1);
    c.add("conf_proj.weight", Ty::F32, {N + DS_MARKOV, 1}, Share::COPY, -1);
}

[[noreturn]] void fail(const Errs& e) {
    std::string m = "ds41: the files are not the DeepSeek-V4.1-Flash the engine is written for (" + std::to_string(e.v.size()) + " problem" +
                    (e.v.size() == 1 ? "" : "s") + "):";
    const size_t shown = e.v.size() < 40 ? e.v.size() : 40;
    for (size_t i = 0; i < shown; ++i) m += "\n  " + e.v[i];
    if (shown < e.v.size()) m += "\n  ... and " + std::to_string(e.v.size() - shown) + " more";
    throw std::runtime_error(m);
}

int run_lo(int total, int n, int c) { return c * (total / n) + (c < total % n ? c : total % n); }

// choose_ff_split's rule (b) (src/ff_split.hpp on the prod line, auto-split 31998ee): blocks in proportion to each
// card's room past its fixed weights and keep (none below 0), every card at least one, the largest remainder taking
// one (or the smallest giving one) until they sum, ties to the earlier card. Rule (a), the fewest blocks on the busiest
// card when every expert fits, never applies: a stage's experts are 3-4x its VRAM. Once the base branch carries
// ff_split.hpp, call choose_ff_split with these budgets instead
std::vector<int> ff_blocks(const std::vector<double>& room, int total) {
    const int n = (int) room.size();
    std::vector<double> w((size_t) n), x((size_t) n);
    double sw = 0;
    for (int c = 0; c < n; ++c) sw += w[(size_t) c] = std::max(0.0, room[(size_t) c]);
    std::vector<int> b((size_t) n);
    int sum = 0;
    for (int c = 0; c < n; ++c) {
        x[(size_t) c] = sw > 0 ? total * w[(size_t) c] / sw : (double) total / n;
        b[(size_t) c] = std::max(1, std::min(total - (n - 1), (int) std::floor(x[(size_t) c])));
        sum += b[(size_t) c];
    }
    while (sum != total) {
        int pick = -1;
        for (int c = 0; c < n; ++c) {
            const double r = x[(size_t) c] - b[(size_t) c];
            if (sum < total ? (pick < 0 || r > x[(size_t) pick] - b[(size_t) pick])
                            : b[(size_t) c] > 1 && (pick < 0 || r < x[(size_t) pick] - b[(size_t) pick]))
                pick = c;
        }
        b[(size_t) pick] += sum < total ? 1 : -1;
        sum += sum < total ? 1 : -1;
    }
    return b;
}

}  // namespace

void ff_refine(std::vector<int>& blocks, const std::function<int64_t(int card, int blocks)>& holds) {
    const int n = (int) blocks.size();
    std::vector<std::map<int, int64_t>> known((size_t) n);
    const auto at = [&](int c, int b) {
        const auto [i, fresh] = known[(size_t) c].try_emplace(b);
        if (fresh) i->second = holds(c, b);
        return i->second;
    };
    const auto rank = [&](const std::vector<int>& b) {   // the tightest card's first, then the next's
        std::vector<int64_t> v;
        for (int c = 0; c < n; ++c) v.push_back(at(c, b[(size_t) c]));
        std::sort(v.begin(), v.end());
        return v;
    };
    for (auto now = rank(blocks);;) {
        auto best = blocks;
        for (int from = 0; from < n; ++from)
            for (int to = 0; to < n; ++to) {
                if (from == to || blocks[(size_t) from] < 2) continue;
                auto b = blocks;
                --b[(size_t) from], ++b[(size_t) to];
                if (auto r = rank(b); r > now) now = std::move(r), best = std::move(b);
            }
        if (best == blocks) return;
        blocks = std::move(best);
    }
}

size_t expert_bytes(const Plan& p, int l) {
    const cpu::LayerKinds k = p.kinds_of(l);
    return k.slot(0, FFB, N, N).bytes;
}
size_t expert_bytes(const Plan& p, int l, const CardPlan& c) {
    const cpu::LayerKinds k = p.kinds_of(l);
    return k.slot(c.fb0, c.fb1, N, N).bytes;
}
size_t vtq_arena_extra_bytes(int parts) {
    size_t bytes = 0;
    for (int part = 1; part < parts; ++part)
        if (run_lo(FFB, parts, part) % vtq::FF_PER_BLOCK) bytes += vtq::dn_block(N);
    return bytes;
}
bool experts_mxfp4(const Plan& p) {
    return std::all_of(p.kinds.begin(), p.kinds.end(), [](const cpu::LayerKinds& k) { return k.mx(); });
}

bool stage_vtq(const Plan& p, const StagePlan& st) {
    for (int l = st.lo; l < st.hi; ++l)
        if (p.kinds_of(l).vtq()) return true;
    return false;
}

bool experts_vtq(const Plan& p) {
    return std::any_of(p.kinds.begin(), p.kinds.end(), [](const cpu::LayerKinds& k) { return k.vtq(); });
}

std::vector<Card> box_cards() {
    const size_t GB32 = (size_t) 32 << 30, GB16 = (size_t) 16 << 30;
    return {{0, 0, GB32}, {1, 0, GB32}, {2, 0, GB16}, {3, 0, GB16}, {4, 1, GB16}, {5, 1, GB16}};
}

std::vector<Card> example_eight_cards() {
    std::vector<Card> cards;
    for (int k = 0; k < 8; ++k) cards.push_back({k, k / 4, size_t(k < 4 ? 32 : 16) << 30});
    return cards;
}

std::vector<StageSpec> stages_for(int ncard, int l0) {
    if (ncard == 6 || ncard == 8) return {{4, 0}, {ncard - 4, l0}};
    return {{ncard, 0}};
}

size_t usable_vram(const Card& c) { return (size_t) ((c.vram > ((size_t) 20 << 30) ? 31.2 : 15.2) * (double) (1ull << 30)); }

size_t keep_estimate(const Card& c, bool later) {
    const bool big = c.vram > ((size_t) 20 << 30);
    const double gb = 0.6 + (big ? 1.8 : later ? 1.9 : 1.5) + (later ? 0.6 : 1.0) + 0.5;
    return (size_t) (gb * 1e9);
}

std::string Plan::pattern() const {
    std::string s;
    for (const Block& b : blocks)
        s += b.ratio == 0 ? '.' : b.cand_src ? 'C' : b.kv_own ? 'K' : b.idx_own ? 'I' : 'r';
    return s;
}

std::string Plan::ratio_row() const {
    std::string s;
    for (int r : ratios) s += (char) ('0' + r);
    return s;
}

Plan engram_metadata_plan(const Layout& core) {
    Errs e;
    Plan p;
    p.vtq_source = architecture(core, VTQ_ARCH);
    if (p.vtq_source) vtq_model_keys(core, p, e);
    else {
        bool structure_ok = false;
        model_keys(core, p, e, structure_ok, true);
    }
    if (!e.v.empty()) fail(e);
    return p;
}

Plan plan(const Layout& source, const Layout* engram, const Layout* dspark, const std::vector<StageSpec>& stages,
          const std::vector<Card>& eight, bool fp8_engram) {
    Errs e;
    Plan p;
    p.vtq_source = architecture(source, VTQ_ARCH);
    if (dspark && architecture(*dspark, VTQ_DSPARK_ARCH))
        throw std::runtime_error("ds41: VTQ_T2P5 DSpark sidecar (deepseek_v41_dspark) is unsupported; use the 1214 dflash DSpark");
    const Layout decoded = p.vtq_source ? vtq_core_layout(source) : Layout{};
    const Layout& main = p.vtq_source ? decoded : source;

    if (p.vtq_source && (engram || source.tensors.count(TABLE_ALL)))
        throw std::runtime_error(VTQ_ENGRAM_ERROR);

    // Validate the stage extents before sizing or indexing a card vector.
    if (stages.empty() || stages.size() > 2) throw std::runtime_error("ds41: expected one or two stages");
    int ncard = 0;
    for (const StageSpec& s : stages) {
        if (s.cards <= 0 || s.cards > 8 - ncard) throw std::runtime_error("ds41: invalid stage card count");
        ncard += s.cards;
    }
    if (!ncard_ok(ncard))
        e.add("FNX_NCARD=" + std::to_string(ncard) + " (" + std::to_string(stages.size()) +
              " stage(s)): ds41 runs on 4, 4+2 or 4+4 cards");
    else if (stages[0].cards != 4 || stages[0].lo != 0)
        e.add("stage 1 has " + std::to_string(stages[0].cards) + " cards from layer " + std::to_string(stages[0].lo) +
              ": the first stage is node0's four cards from layer 0");
    else if (ncard == 8) {
        // 27 suits four large cards on node 0. With two large and two small on each node, 20 gives the nodes the same number of
        // layers and a like share of their experts in VRAM, and only a row's streams go from one to the other: layer 20 makes the
        // compressed rows, the picks and the candidates that all later layers read. From 21 on the first stage hands those over.
        if (stages[1].lo < CAND_SOURCE || stages[1].lo >= NL) e.add("4+4 requires the head stage's first layer in 20 to 39");
        if (eight.size() != 8) throw std::runtime_error("ds41: eight cards require an explicit inventory");
        int big = 0;
        for (int k = 0; k < 8; ++k) {
            const auto& c = eight[k];
            if (c.dev != k || c.node != k / 4) e.add("4+4 requires logical cards in node 0 then node 1 order");
            if (c.vram == (size_t(32) << 30)) ++big;
            else if (c.vram != (size_t(16) << 30)) e.add("4+4 requires 16 or 32 GiB cards");
        }
        if (big != 4 || eight[0].vram != (size_t(32) << 30))
            e.add("4+4 requires four 32 GiB cards including logical CUDA 0 (a supported draft owner)");
    } else if (stages.size() == 2 && (stages[1].cards != 2 || stages[1].lo < 1 || stages[1].lo >= NL))
        e.add("stage 2 has " + std::to_string(stages[1].cards) + " cards from layer " + std::to_string(stages[1].lo) +
              ": the second stage is node1's two cards, from a layer in 1 to " + std::to_string(NL - 1));

    if (ncard != 8 && !eight.empty()) e.add("the explicit inventory is for 4+4 only");

    // the main GGUF's keys and its blocks
    bool structure_ok = false;
    if (p.vtq_source) {
        vtq_model_keys(main, p, e);
        structure_ok = true;
    } else {
        model_keys(main, p, e, structure_ok, fp8_engram);
    }
    if (!structure_ok) fail(e);
    p.blocks = blocks_of(p.ratios, e);

    // the files: the main set, the Engram table's file, DSpark's
    RoleInfo mi = files_of(main, Role::MAIN, "main", e);
    if (!main.files.empty() && main.files[0].no != 0)
        e.add("main: the first file is shard " + std::to_string(main.files[0].no + 1) + " of " + std::to_string(main.files[0].count) +
              ": shard 1, which holds the metadata, comes first");
    Contract c;
    c.add("token_embd.weight", Ty::DENSE, {N, VOCAB}, Share::HOST, -1);
    c.add("output.weight", Ty::DENSE, {N, VOCAB}, Share::VOCAB, -1);
    c.add("output_norm.weight", Ty::F32, {N}, Share::COPY, -1);
    for (int l = 0; l < NL; ++l) block_tensors(c, name_of(l, ""), p.blocks[(size_t) l], l, false, p.vtq_source);
    const int64_t rows_all = p.eg_off.size() == p.eg_vocab.size() && !p.eg_off.empty() ? p.eg_off.back() + p.eg_vocab.back() : 0;
    int64_t rows_layer[EG_LAYERS] = {0, 0};
    if (rows_all)
        for (int l = 0; l < EG_LAYERS; ++l)
            for (int h = 0; h < EG_COLS; ++h) rows_layer[l] += p.eg_vocab[(size_t) (l * EG_COLS + h)];
    const bool main_table = main.tensors.count(TABLE_ALL) != 0;
    if (main_table) c.add(TABLE_ALL, Ty::TABLE, {EG_DIM, rows_all}, Share::DISK, -1);
    hold_to(main, c, "main", e);
    p.kinds.resize((size_t) NL);
    for (int l = 0; l < NL; ++l) {
        const auto type = [&](const char* t) {
            const auto it = main.tensors.find(name_of(l, t));
            return it == main.tensors.end() ? (uint32_t) T_MXFP4 : it->second.type;   // (missing or of another type: hold_to has said so)
        };
        const uint32_t gate = type("ffn_gate_exps.weight"), up = type("ffn_up_exps.weight");
        if (gate != up) e.add("main: block " + std::to_string(l) + "'s experts have gate in " + type_name(gate) + " and up in " + type_name(up) + ": the kernels take both in one type");
        const uint32_t down = type("ffn_down_exps.weight");
        auto& kinds = p.kinds[size_t(l)];
        if (p.vtq_source || gate == T_VTQ_T2P5 || up == T_VTQ_T2P5 || down == T_VTQ_T2P5) {
            kinds.t2p5 = true;
            if (gate != T_VTQ_T2P5 || up != T_VTQ_T2P5 || down != T_VTQ_T2P5)
                e.add("main: block " + std::to_string(l) + " requires VTQ_T2P5 for all three routed matrices (gate " +
                      type_name(gate) + ", up " + type_name(up) + ", down " + type_name(down) + ")");
        } else {
            iq::kind_of(gate, kinds.gu);
            iq::Kind down_kind = iq::Kind::MXFP4;
            iq::kind_of(down, down_kind);
            kinds.dn = down_kind;
        }
    }
    p.roles.push_back(mi);

    // the Engram table: from the main set or from the Engram file, never both; the file's tables must be the rows the
    // main GGUF's heads address (each layer's head sizes summed, or both layers' for Unsloth's one table)
    if (main_table) {
        const TensorDesc& t = main.tensors.at(TABLE_ALL);
        p.engram = {Role::MAIN, false, t.type, {t.ne[1], 0}, 0};
    }
    if (fp8_engram) {
        if (main_table || engram)
            e.add("FP8 Engram index cannot be used with a GGUF Engram table");
        const auto map = main.sums.find(P + "engram.token_map");
        if (map != main.sums.end() && map->second.hash != EG_FP8_MAP_HASH)
            e.add(P + "engram.token_map: does not match the publisher's FP8 Engram token map");
        if (map == main.sums.end() && (main.keys.count(P + "engram.token_map") || main.arrays.count(P + "engram.token_map")))
            e.add(P + "engram.token_map: expected a compressed id for each of the 129280 tokens");
        p.engram.fp8 = true;
        for (int l = 0; l < EG_LAYERS; ++l) {
            if (rows_layer[l] != EG_FP8_ROWS[l])
                e.add("FP8 Engram layer " + std::to_string(EG_LAYER[l]) + ": core head sizes do not span the publisher's table");
            p.engram.rows[l] = EG_FP8_ROWS[l];
            p.engram.bytes += size_t(EG_FP8_ROWS[l]) * (EG_DIM + EG_SCALE_COLS);
        }
    } else if (engram) {
        RoleInfo ei = files_of(*engram, Role::ENGRAM, "Engram file", e);
        bool per_layer = false;
        for (int l = 0; l < EG_LAYERS; ++l) per_layer = per_layer || engram->tensors.count(table_name(l));
        const bool all = engram->tensors.count(TABLE_ALL) != 0;
        for (const auto& [name, t] : engram->tensors) {
            if (name != TABLE_ALL && name != table_name(0) && name != table_name(1))
                e.add("Engram file: tensor " + name + " (" + type_name(t.type) + " " + shape(t.ne) + ") is not an Engram table");
            if (main.tensors.count(name)) e.add("tensor " + name + " is in both the main set and the Engram file");
        }
        if (per_layer && all) e.add("Engram file: both per-layer tables and " + TABLE_ALL + ": give one");
        if (engram->tensors.count(table_name(0)) && engram->tensors.count(table_name(1)) &&
            engram->tensors.at(table_name(0)).type != engram->tensors.at(table_name(1)).type)
            e.add("Engram file: " + table_name(0) + " is " + type_name(engram->tensors.at(table_name(0)).type) + ", " + table_name(1) + " " +
                  type_name(engram->tensors.at(table_name(1)).type) + ": the host reads both tables' rows in one format (EngramTable::type)");
        if (!per_layer && !all)
            e.add("Engram file: no Engram table (" + table_name(0) + " and " + table_name(1) + ", or " + TABLE_ALL + ")");
        if (main_table && (per_layer || all))
            e.add("the Engram table comes from both the main set (" + TABLE_ALL + ") and the Engram file (" +
                  (all ? TABLE_ALL : table_name(0) + ", " + table_name(1)) + "): give one");
        Contract ec;
        if (per_layer) {
            for (int l = 0; l < EG_LAYERS; ++l) ec.add(table_name(l), Ty::TABLE, {EG_DIM, rows_layer[l]}, Share::DISK, -1);
        } else if (all) {
            ec.add(TABLE_ALL, Ty::TABLE, {EG_DIM, rows_all}, Share::DISK, -1);
        }
        if (rows_all) {
            // the proof that the file's table is the main GGUF's: shapes against its head sizes and offsets
            Errs te;
            for (const auto& [name, want] : ec.w) {
                auto it = engram->tensors.find(name);
                if (it == engram->tensors.end()) {
                    te.add("no tensor " + name + " (" + ty_name(want.ty) + " " + shape(want.ne) + ")");
                    continue;
                }
                const TensorDesc& t = it->second;
                if (!type_ok(want.ty, t.type)) te.add(name + " is " + type_name(t.type) + ", want " + ty_name(want.ty) + " (rows the host dequantizes)");
                if (t.ne[0] != EG_DIM || t.ne[2] != 1 || t.ne[3] != 1)
                    te.add(name + " is " + shape(t.ne) + ", want rows of " + std::to_string(EG_DIM));
                else if (t.ne[1] != want.ne[1])
                    te.add(name + " has " + std::to_string(t.ne[1]) + " rows, the main GGUF's heads " +
                           (name == TABLE_ALL ? std::string("of both layers") : "of layer " + name.substr(4, name.find('.', 4) - 4)) + " span " +
                           std::to_string(want.ne[1]) + " (the table is another model's)");
            }
            for (auto& s : te.v) e.add("Engram file: " + s);
        }
        if (per_layer || all) {
            const TensorDesc& t = engram->tensors.at(per_layer ? (engram->tensors.count(table_name(0)) ? table_name(0) : table_name(1)) : TABLE_ALL);
            p.engram = {Role::ENGRAM, per_layer, t.type, {0, 0}, 0};
            for (int l = 0; l < EG_LAYERS; ++l)
                if (per_layer && engram->tensors.count(table_name(l))) p.engram.rows[l] = engram->tensors.at(table_name(l)).ne[1];
            if (!per_layer) p.engram.rows[0] = engram->tensors.at(TABLE_ALL).ne[1];
        }
        p.roles.push_back(ei);
    } else if (!main_table && !p.vtq_source) {
        e.add("no Engram table: the main set lacks " + TABLE_ALL + " and no Engram file was given");
    }
    // a main set's absent shards: only the Engram table may come from elsewhere, one tensor in the main set's own form
    if (p.vtq_source && (!mi.absent.empty() || mi.missing != 0))
        e.add("main: incomplete VTQ_T2P5 core shard set (" + shard_list(mi.absent, main.files.empty() ? 0 : main.files[0].count) + ")");
    if (mi.missing > 0 && !p.vtq_source) {
        const std::string sh = "main: shard " + shard_list(mi.absent, main.files.empty() ? 0 : main.files[0].count) + " absent (" +
                               std::to_string(mi.missing) + " tensor" + (mi.missing == 1 ? "" : "s") + ")";
        if (!engram && !fp8_engram)
            e.add(sh + " and no Engram file: only the Engram table may come from another file");
        else if (main_table)
            e.add(sh + ", yet the main set holds the Engram table: what the absent shards hold is missing");
        else if (mi.missing != 1)
            e.add(sh + ": only the Engram table (one tensor in the main set's own form, " + TABLE_ALL + ") may come from another file");
    }

    if (dspark && experts_vtq(p) && !p.vtq_source)
        e.add("DSpark with VTQ_T2P5 experts requires the official 1214 VTQ core");
    if (dspark) {
        dspark_keys(*dspark, main, e, p);
        if (p.vtq_source) {
            const auto head = main.tensors.find("output.weight");
            if (head != main.tensors.end() && head->second.type != T_Q8_0 && head->second.type != T_Q6_K)
                e.add("DSpark: the VTQ trunk's output.weight must be Q8_0 or Q6_K");
        }
        RoleInfo di = files_of(*dspark, Role::DSPARK, "DSpark", e);
        if (di.missing != 0 || !di.absent.empty()) e.add("DSpark: shard " + shard_list(di.absent, dspark->files.empty() ? 0 : dspark->files[0].count) + " absent");
        Contract dc;
        dspark_contract(dc);
        hold_to(*dspark, dc, "DSpark", e);
        p.roles.push_back(di);
        p.dspark = true;
    }
    if (!e.v.empty()) fail(e);

    // what the files hold
    for (RoleInfo& r : p.roles) {
        const Layout& L = r.role == Role::MAIN ? main : r.role == Role::ENGRAM ? *engram : *dspark;
        for (const auto& [name, t] : L.tensors) r.bytes += nbytes(t);
    }
    if (p.engram.from == Role::MAIN) p.engram.bytes = nbytes(main.tensors.at(TABLE_ALL));
    else if (engram)
        for (const auto& [name, t] : engram->tensors) p.engram.bytes += nbytes(t);
    if (dspark)
        for (const auto& [name, t] : dspark->tensors) (t.type == T_MXFP4 ? p.dspark_experts : p.dspark_dense) += nbytes(t);
    if (dspark) {
        Contract dc;
        dspark_contract(dc);
        for (const auto& [name, want] : dc.w) {
            if (want.optional) continue;  // text-only DSpark does not upload the VL bias
            const auto& t = dspark->tensors.at(name);
            p.dspark_device_weights += want.ty == Ty::DENSE ? size_t(t.ne[0] / 32) * t.ne[1] * 34
                                                           : std::max<size_t>(256, nbytes(t));
        }
        // The head uses split Q8_0 and the embedding is copied in its original row format.
        const auto& emb = main.tensors.at("token_embd.weight");
        if (emb.type == T_Q8_0 || (p.vtq_source && emb.type == T_BF16))
            p.dspark_device_weights += card_bytes(main.tensors.at("output.weight"), Ty::DENSE) + nbytes(emb);
        else
            p.dspark_device_weights = 0;  // the probe can still describe the files
    }

    // the stages and cards: groups evenly, FF blocks by room, the vocabulary over the last stage
    const std::vector<Card> box = ncard == 8 ? eight : box_cards();
    int card0 = 0;
    for (size_t s = 0; s < stages.size(); ++s) {
        StagePlan sp;
        sp.lo = stages[s].lo;
        sp.hi = s + 1 < stages.size() ? stages[s + 1].lo : NL;
        sp.card0 = card0, sp.ncard = stages[s].cards;
        sp.head = s + 1 == stages.size();
        sp.experts = (int64_t) (sp.hi - sp.lo) * NEXP;
        const bool later = s > 0;
        std::set<int> rows_from, picks_from;
        for (int l = sp.lo; l < sp.hi; ++l) {
            const Block& b = p.blocks[(size_t) l];
            if (b.kv_src >= 0 && b.kv_src < sp.lo) rows_from.insert(b.kv_src);
            if (b.idx_src >= 0 && b.idx_src < sp.lo) picks_from.insert(b.idx_src);
            if (b.cand_use && CAND_SOURCE < sp.lo) sp.candidates = true;
        }
        sp.rows_from.assign(rows_from.begin(), rows_from.end());
        sp.picks_from.assign(picks_from.begin(), picks_from.end());
        // what each card holds whatever its FF share: copied tensors, its attention groups, its head rows; then the
        // blocks by what is left of the card for experts, then the shared expert's slices
        std::vector<CardPlan> cs;
        std::vector<double> room;
        for (int k = 0; k < sp.ncard; ++k) {
            CardPlan cp;
            const Card& hw = box[(size_t) (card0 + k)];
            cp.dev = hw.dev, cp.node = hw.node, cp.stage = (int) s, cp.vram = hw.vram;
            cp.usable = usable_vram(hw), cp.keep = keep_estimate(hw, later);
            cp.g0 = run_lo(NGRP, sp.ncard, k), cp.g1 = run_lo(NGRP, sp.ncard, k + 1);
            if (sp.head) cp.v0 = run_lo(VOCAB, sp.ncard, k), cp.v1 = run_lo(VOCAB, sp.ncard, k + 1);
            for (const auto& [name, want] : c.w) {
                auto it = main.tensors.find(name);
                if (it == main.tensors.end()) continue;
                const size_t b = card_bytes(it->second, want.ty);
                const bool here = want.layer >= sp.lo && want.layer < sp.hi;
                if (want.layer < 0 && sp.head) {
                    if (want.share == Share::VOCAB) cp.head += b / VOCAB * (size_t) (cp.v1 - cp.v0);
                    else if (want.share == Share::COPY) cp.head += b;
                } else if (here && want.share == Share::COPY) {
                    cp.copied += b;
                } else if (here && want.share == Share::GROUP) {
                    cp.sliced += b / NGRP * (size_t) (cp.g1 - cp.g0);
                }
            }
            room.push_back((double) cp.usable - (double) cp.dense() - (double) cp.keep);
            cs.push_back(cp);
        }
        const std::vector<int> blocks = ff_blocks(room, FFB);
        const size_t expert = mean_expert(p, sp.lo, sp.hi);
        int fb = 0;
        sp.resident = sp.experts;
        for (int k = 0; k < sp.ncard; ++k) {
            CardPlan& cp = cs[(size_t) k];
            cp.fb0 = fb, cp.fb1 = fb + blocks[(size_t) k];
            fb = cp.fb1;
            for (int l = sp.lo; l < sp.hi; ++l)
                for (const char* t : {SHARED_GATE, SHARED_UP, "ffn_down_shexp.weight"})
                    cp.sliced += card_bytes(main.tensors.at(name_of(l, t)), Ty::DENSE) / FFB * (size_t) (cp.fb1 - cp.fb0);
            if (experts_vtq(p)) {
                size_t bytes = 0;
                for (int l = sp.lo; l < sp.hi; ++l) bytes += expert_bytes(p, l, cp);
                cp.expert = bytes / size_t(sp.hi - sp.lo);
            } else {
                cp.expert = expert / FFB * (size_t) (cp.fb1 - cp.fb0);
            }
            const double left = (double) cp.usable - (double) cp.dense() - (double) cp.keep;
            cp.room = left > 0 ? (int64_t) (left / (double) cp.expert) : 0;
            sp.resident = std::min(sp.resident, cp.room);
            p.cards.push_back(cp);
        }
        p.stages.push_back(sp);
        card0 += sp.ncard;
    }
    return p;
}

}  // namespace fnx::ds41

// WP9a: the same contract drives allocation sizes and file slices; no engine dependency.
namespace fnx {
namespace {
int ds41_context = 32768, ds41_lanes = 6;
}
void set_split_context(int context, int lanes, bool mtp) {
    if (context < 1 || context > (1 << 20) || lanes < 1 || lanes > ds41::DS_MAX_LANES || mtp)
        throw std::runtime_error("ds41: invalid split context, lanes, or draft requested before WP11");
    ds41_context = context;
    ds41_lanes = lanes;
}
}  // namespace fnx
namespace fnx::ds41 {
namespace {
template<class TensorMeta>
Slice slice_of(const std::string& name, const TensorMeta& t, const Want& w, const CardPlan& c, int expert = -1) {
    Slice s;
    s.name = name;
    s.layer = w.layer;
    s.expert = expert;
    s.rows = (int)t.ne[1];
    s.cols = (int)t.ne[0];
    if (w.share == Share::VOCAB) {
        s.r0 = c.v0;
        s.rows = c.v1 - c.v0;
    }
    if (w.share == Share::GROUP) {
        if (name.find("attn_output_b.") != std::string::npos) {
            s.c0 = c.g0 * OLR;
            s.cols = (c.g1 - c.g0) * OLR;
        } else {
            const int unit = (int)t.ne[1] / NGRP;
            s.r0 = c.g0 * unit;
            s.rows = (c.g1 - c.g0) * unit;
        }
    }
    if (w.share == Share::FFB || w.share == Share::EXPERT) {
        if (name.find("ffn_down_") != std::string::npos) {
            s.c0 = c.fb0 * 32;
            s.cols = (c.fb1 - c.fb0) * 32;
        } else {
            s.r0 = c.fb0 * 32;
            s.rows = (c.fb1 - c.fb0) * 32;
        }
    }
    s.type = w.ty == Ty::DENSE ? (uint32_t) T_Q8_0 : t.type;
    if (w.share == Share::EXPERT && t.type == T_VTQ_T2P5) {
        const auto slot = vtq::slot(c.fb0, c.fb1, N, N);
        s.bytes = name.find("ffn_down_") != std::string::npos ? slot.bytes - slot.down : slot.up;
        return s;
    }
    iq::Kind k = iq::Kind::MXFP4;
    if (w.share == Share::EXPERT && iq::kind_of(t.type, k) && k != iq::Kind::MXFP4) {   // whole units, and down's D-blocks behind its own
        const size_t blocks = size_t(c.fb1 - c.fb0);
        const bool down = name.find("ffn_down_") != std::string::npos;
        s.bytes = down ? blocks * iq::dn_unit(k, N) + size_t(iq::d_count(c.fb0, c.fb1)) * iq::d_block(k, N) : blocks * iq::gu_unit(k, N);
        return s;
    }
    const TypeInfo ti = type_info(s.type);
    s.bytes = (size_t)s.rows * s.cols / ti.block * ti.bytes;
    return s;
}
}  // namespace
Plan prefix_plan(const Plan& base, const Gguf& g, int hi, int cut, bool one) {
    if(cut && (cut<21 || cut>=hi))throw std::runtime_error("ds41 range stages: cut must be in 21..HI-1");
    if (hi < 1 || hi > NL) throw std::runtime_error("ds41 prefix: hi outside 1..40");
    Plan p = base;
    p.stages.resize(1);
    auto& st = p.stages[0];
    st = StagePlan{};
    st.hi = cut?cut:hi; st.ncard = (one||cut)?1:2; st.head = !cut && hi == NL; st.experts = int64_t(st.hi) * NEXP;
    if(cut){StagePlan tail;tail.lo=cut;tail.hi=hi;tail.card0=1;tail.ncard=1;tail.head=hi==NL;tail.experts=int64_t(hi-cut)*NEXP;
        tail.rows_from={20};tail.picks_from={p.blocks[cut].idx_src};tail.candidates=true;p.stages.push_back(tail);}
    p.cards.resize(one&&!cut?1:2);
    Contract ct;
    ct.add("output.weight", Ty::DENSE, {N, VOCAB}, Share::VOCAB, -1);
    ct.add("output_norm.weight", Ty::F32, {N}, Share::COPY, -1);
    for (int l = 0; l < hi; ++l) block_tensors(ct, name_of(l, ""), p.blocks[l], l, false, p.vtq_source);
    for (int k = 0; k < int(p.cards.size()); ++k) {
        const auto& range=p.stages[cut?k:0];
        auto& c = p.cards[k]; c = CardPlan{};c.stage=cut?k:0;
        c.dev = k; c.node = 1; c.vram = size_t(16) << 30;
        c.usable = usable_vram({k, 1, c.vram});
        c.g0 = range.ncard==1?0:4*k; c.g1 = range.ncard==1?8:4*(k+1); c.fb0 = range.ncard==1?0:36*k; c.fb1 = range.ncard==1?72:36*(k+1);
        if (range.head) { c.v0 = range.ncard==1?0:k*VOCAB/2; c.v1 = range.ncard==1?VOCAB:(k+1)*VOCAB/2; }
        for (const auto& [name, w] : ct.w) {
            if (w.layer < 0 ? !range.head : w.layer<range.lo || w.layer>=range.hi) continue;
            const auto* t = g.find(p.vtq_source ? vtq_tensor_name(name, true) : name); if (!t) continue;
            const auto s = slice_of(name, *t, w, c);
            if (w.share == Share::EXPERT || w.share == Share::HOST) continue;
            if (w.layer < 0) c.head += s.bytes;
            else if (w.share == Share::COPY) c.copied += s.bytes;
            else c.sliced += s.bytes;
        }
        if (experts_vtq(p)) {
            for (int l = range.lo; l < range.hi; ++l) c.expert += expert_bytes(p, l, c);
            c.expert /= size_t(range.hi - range.lo);
        } else {
            c.expert = mean_expert(p, range.lo, range.hi) / range.ncard;
        }
    }
    return p;
}
int dspark_owner(const char* setting, bool enabled, int ncard, int head_lead) {
    if (!enabled) {
        if (setting) throw std::runtime_error("ds41: FNX_DSPARK_DEVICE requires FNX_DSPARK");
        return -1;
    }
    if (ncard == 8) {   // on the first stage's lead card, or the last one's: there a draft never runs beside a window
        if (head_lead != 4 || (setting && std::strcmp(setting, "0") && std::strcmp(setting, "4")))
            throw std::runtime_error("ds41: 4+4 requires DSpark on logical CUDA 0 or 4 and head lead 4");
        return setting && *setting == '4' ? head_lead : 0;
    }
    if (!setting) return head_lead;
    int owner = -1;
    const char* end = setting + std::strlen(setting);
    const auto result = std::from_chars(setting, end, owner);
    if (result.ec != std::errc{} || result.ptr != end || *setting == '-' || owner < 0 || owner >= ncard)
        throw std::runtime_error("ds41: FNX_DSPARK_DEVICE must be a logical device in the target card set (0.." + std::to_string(ncard - 1) + ")");
    return owner;
}

size_t dspark_buffer_bytes(int lanes, size_t scratch_bytes) {
    if (lanes < 1 || lanes > DS_MAX_LANES) throw std::runtime_error("DSpark: 1.." + std::to_string(DS_MAX_LANES) + " lanes");
    const size_t rings = size_t(lanes) * DS_BLOCKS * (DS_RING * DS_WINDOW_BYTES + sizeof(void*));
    const size_t inputs = DS_SEED_ROWS * ((DS_TAP_W + N) * sizeof(float) + 2 * sizeof(int)) + DS_LANES * 3 * sizeof(int);
    const size_t outputs = DS_ROWS * (66 * sizeof(int) + 68 * sizeof(float));  // 64 candidates, token/confidence and penalties
    const size_t fixed = rings + inputs + outputs;
    if (scratch_bytes > std::numeric_limits<size_t>::max() - fixed) throw std::runtime_error("DSpark: buffer size overflow");
    return scratch_bytes + fixed;
}

DraftPlacement dspark_placement(const Plan& p, int owner, int lanes, size_t scratch_bytes) {
    if (owner == -1) return {};
    if (p.cards.size() == 8 && owner != 0 && owner != p.stages.back().card0) throw std::runtime_error("ds41: 4+4 DSpark requires logical CUDA 0 or 4");
    if (owner < 0 || owner >= int(p.cards.size()) || p.cards[owner].dev != owner || !p.dspark || !p.dspark_device_weights || !scratch_bytes)
        throw std::runtime_error("ds41: invalid DSpark placement or weights (DSpark needs supported target head and embedding weights)");
    const auto& head = p.stages.back();
    if (!head.head || head.lo > DS_TARGET0) throw std::runtime_error("ds41: DSpark needs layers 37..39 on the head stage");
    DraftPlacement draft{owner, head.card0, p.dspark_device_weights, dspark_buffer_bytes(lanes, scratch_bytes)};
    const size_t usable = p.cards[owner].usable;
    if (draft.weights >= usable || draft.buffers >= usable - draft.weights || DS_GRAPH_MARGIN >= usable - draft.weights - draft.buffers)
        throw std::runtime_error("ds41: DSpark reserve exceeds usable VRAM on logical CUDA " + std::to_string(owner));
    if (draft_cards_option()) {
        if (env_int("FNX_DS41_DRAFT_AHEAD", 0) != 1 || env_int("FNX_DS41_DRAFT_FAST", 0) < 1) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs FNX_DS41_DRAFT_AHEAD=1 and FNX_DS41_DRAFT_FAST=1 or 2");
        if (owner != head.card0 || head.ncard < 2 || head.ncard > MEET_CARDS) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 needs the drafter on the last stage's first card, and two to four cards there");
        int most = 0;
        for (int k = head.card0 + 1; k < head.card0 + head.ncard; ++k) most = std::max(most, p.cards[k].v1 - p.cards[k].v0);
        draft.part = draft_card_weights(most) + draft_card_buffers(most) + DRAFT_CARD_MARGIN;
        for (int k = head.card0 + 1; k < head.card0 + head.ncard; ++k)
            if (p.cards[k].usable <= draft.part) throw std::runtime_error("ds41: no room for the drafter's part on logical CUDA " + std::to_string(k));
    }
    return draft;
}

int load_context() { return ds41_context; }
int pool_positions(int context, int lanes) {
    const int each = (context + PAGE_POSITIONS - 1) / PAGE_POSITIONS * PAGE_POSITIONS;
    const auto n = env_int("FNX_DS41_POOL_POSITIONS", 0);
    if (!n) return each * lanes;
    if (n < each || n % PAGE_POSITIONS || n > (1 << 30))
        throw std::runtime_error("FNX_DS41_POOL_POSITIONS: a multiple of " + std::to_string(PAGE_POSITIONS) + ", one lane's context (" + std::to_string(each) + ") at least");
    return int(std::min<long long>(n, (long long) each * lanes));
}
LoadPlan load_plan(const Plan& p, const Gguf& g, int context, int lanes, const std::vector<ExpertId>& ranked) {
    return load_plan(p, layout_of(g), context, lanes, ranked);
}

DeviceStaging device_staging_plan(const char* setting, bool full_cpu_pool, const char* prefill) {
    if (!setting || std::strcmp(setting, "0") == 0) return DeviceStaging::keep;
    if (std::strcmp(setting, "1") != 0) throw std::runtime_error("FNX_DS41_OMIT_DEVICE_STAGING: 0 or 1");
    if (!full_cpu_pool || (prefill && std::strcmp(prefill, "simple") != 0))
        throw std::runtime_error("FNX_DS41_OMIT_DEVICE_STAGING=1 requires the full DS41 CPU pool and ordinary prefill");
    return DeviceStaging::omit_for_ordinary_pool;
}

LoadPlan load_plan(const Plan& base, const Layout& source, int context, int lanes, const std::vector<ExpertId>& ranked,
                   int draft_owner, size_t draft_scratch, DeviceStaging staging, const WindowNeed& need) {
    const Layout decoded = base.vtq_source ? vtq_core_layout(source) : Layout{};
    const Layout& g = base.vtq_source ? decoded : source;
    if (!context) context = ds41_context;
    if (!lanes) lanes = ds41_lanes;
    if (context < 1 || context > base.ctx_train || lanes < 1 || lanes > DS_MAX_LANES)
        throw std::runtime_error("ds41 load: context outside trained range or lanes outside 1.." + std::to_string(DS_MAX_LANES));
    LoadPlan out;
    out.model = base;
    auto& p = out.model;
    out.draft = dspark_placement(base, draft_owner, lanes, draft_scratch);
    if (out.draft.enabled()) p.cards[draft_owner].usable -= out.draft.reserve();
    if (out.draft.part)
        for (int k = p.stages.back().card0 + 1; k < p.stages.back().card0 + p.stages.back().ncard; ++k) p.cards[k].usable -= out.draft.part;
    out.context = context;
    out.lanes = lanes;
    out.pool = pool_positions(context, lanes);
    out.resident.assign(NL, std::vector<char>(NEXP, 0));
    out.memory.resize(p.cards.size());
    out.slices.resize(p.cards.size());
    Contract ct;
    ct.add("output.weight", Ty::DENSE, {N, VOCAB}, Share::VOCAB, -1);
    ct.add("output_norm.weight", Ty::F32, {N}, Share::COPY, -1);
    for (int l = 0; l < NL; ++l) block_tensors(ct, name_of(l, ""), p.blocks[l], l, false, p.vtq_source);
    auto tensor = [&](const std::string& name) -> const TensorDesc* {
        auto it = g.tensors.find(name);
        return it == g.tensors.end() ? nullptr : &it->second;
    };
    auto fixed = [&](const CardPlan& c, std::vector<Slice>* slices) {
        const auto& st = p.stages[c.stage];
        Memory m;
        auto add_dense = [&](const std::string& name, const TensorDesc& t, const Want& w, bool stack_shared_up = false) {
            auto s = slice_of(name, t, w, c);
            s.stack_shared_up = stack_shared_up;
            m.weights += s.bytes;
            const auto pad = [](size_t bytes) { return (256 - bytes % 256) % 256; };
            m.padding += s.type == T_Q8_0 ? pad(s.bytes / 34 * 32) + pad(s.bytes / 34 * 2) : pad(s.bytes);
            if (slices) slices->push_back(std::move(s));
        };
        for (const auto& [name, w] : ct.w) {
            if (w.share == Share::EXPERT || w.share == Share::HOST || (w.layer < 0 ? !st.head : w.layer < st.lo || w.layer >= st.hi)) continue;
            const auto* t = tensor(name);
            if (!t) continue;  // only the contract's optional VL bias
            if (w.share == Share::FFB) {
                const auto gate_name = name_of(w.layer, SHARED_GATE), up_name = name_of(w.layer, SHARED_UP);
                if (name == gate_name) {
                    if (const auto* up = tensor(up_name)) {
                        add_dense(name, *t, w, true);
                        add_dense(up_name, *up, ct.w.at(up_name));
                        continue;
                    }
                } else if (name == up_name && tensor(gate_name)) continue;
            }
            add_dense(name, *t, w);
        }
        // Packed pages are replicated within each stage, including sources received across the stage boundary.
        std::set<int> sources(st.rows_from.begin(), st.rows_from.end());
        for (int l = st.lo; l < st.hi; ++l)
            if (p.blocks[l].kv_own) sources.insert(l);
        for (int l : sources) {
            // the rows, then each lane's table of its pages
            const size_t each = ((size_t)context + PAGE_POSITIONS - 1) / PAGE_POSITIONS * PAGE_POSITIONS, a_page = size_t(256) * p.blocks[l].ratio;
            m.pages += out.pool / a_page * 256 * (288 + 68) + (size_t)lanes * (each / a_page) * 2 * sizeof(void*);
        }
        m.rings = (size_t)lanes * (st.hi - st.lo) * 256 * 544;
        for (int l = st.lo; l < st.hi; ++l)
            if (p.blocks[l].kv_own) m.rings += (size_t)lanes * 256 * HD * 4 * (p.blocks[l].ratio > 1 ? 2 : 1);
        // Concrete buffer reservations for WP9/WP10: twin 4096-row residuals, q/attention, FF and ring workspace.
        const size_t rows = 4096, heads = (c.g1 - c.g0) * GRP_H, ff = (c.fb1 - c.fb0) * 32;
        m.staging = 2 * 256ull * 1024 * 1024;
        m.scratch = 2 * rows * D * 4 + rows * (heads * HD * 2 + QLR + N * 4 + ff * 3) * 4;
        // Tile attention to 128 queries and index scores to 16384 entries (WP8).
        m.scratch += 128 * heads * 8 * 514 * 4 + 128 * 16384 * 4;
        // Twin prompt ring partials and double-buffered pipeline residuals.
        m.rings += 2 * rows * N * 4 + 2 * 16 * D * 4;
        if (st.head) m.scratch += rows * (c.v1 - c.v0) * 4;
        if (!need && stage_vtq(p, st)) {
            constexpr int window_rows = 64;
            m.scratch += vtq::act_bytes(window_rows, N) + vtq::act_bytes(window_rows * TOPK, int(ff)) + 32;
        }
        if (need) {
            const WindowBytes w = need(c, st);
            m.rings += w.ring;
            m.rings -= 2 * rows * N * 4 + 2 * 16 * D * 4;
            m.scratch = w.scratch;
            m.staging = 0;
        }
        for (size_t bytes : {m.pages, m.rings, m.staging, m.scratch}) m.padding += (256 - bytes % 256) % 256;
        return m;
    };
    const bool vtq = experts_vtq(p);
    const auto mean_expert_bytes = [&](const CardPlan& c, const StagePlan& st) {
        size_t bytes = 0;
        for (int l = st.lo; l < st.hi; ++l) bytes += expert_bytes(p, l, c);
        return bytes / size_t(st.hi - st.lo);
    };
    if (out.draft.enabled() && (draft_owner != out.draft.tap_card || p.cards.size() == 8)) {
        // Reuse the FF apportionment on the owner's stage with its real fixed bytes at this context and lane count.
        // Shared weights, FF scratch and routed weights all grow with the number of blocks assigned below.
        const auto& st = p.stages[p.cards[draft_owner].stage];
        std::vector<double> room;
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            auto c = p.cards[k];
            c.fb1 = c.fb0;
            room.push_back(double(c.usable) - double(fixed(c, nullptr).total()));
        }
        auto blocks = ff_blocks(room, FFB);
        if (need)
            ff_refine(blocks, [&](int i, int n) {
                auto c = p.cards[st.card0 + i];
                const size_t block = c.expert / size_t(c.fb1 - c.fb0);
                c.fb1 = c.fb0 + n;
                const size_t expert = vtq ? mean_expert_bytes(c, st) : block * size_t(n);
                const size_t bytes = fixed(c, nullptr).total();
                return bytes < c.usable ? int64_t((c.usable - bytes) / expert) : int64_t(0);
            });
        int first = 0;
        for (int i = 0; i < st.ncard; ++i) {
            auto& c = p.cards[st.card0 + i];
            const int previous = c.fb1 - c.fb0;
            c.fb0 = first;
            c.fb1 = first += blocks[i];
            c.expert = vtq ? mean_expert_bytes(c, st) : c.expert / previous * blocks[i];
            c.sliced = fixed(c, nullptr).weights - c.copied - c.head;
        }
    }
    if (p.vision_card >= 0) {
        const auto& st = p.stages.at(p.cards.at(size_t(p.vision_card)).stage);
        std::vector<int> blocks;
        for (int k = st.card0; k < st.card0 + st.ncard; ++k)
            blocks.push_back(p.cards[k].fb1 - p.cards[k].fb0);
        // Keep the legacy split unless a transfer lets the tightest card hold more.
        ff_refine(blocks, [&](int i, int n) {
            auto c = p.cards[st.card0 + i];
            c.fb0 = 0;
            c.fb1 = n;
            auto memory = fixed(c, nullptr);
            if (staging == DeviceStaging::omit_for_ordinary_pool) memory.staging = 0;
            const size_t bytes = memory.total();
            return bytes < c.usable ? int64_t((c.usable - bytes) / mean_expert_bytes(c, st)) : int64_t(0);
        });
        int first = 0;
        for (int i = 0; i < st.ncard; ++i) {
            auto& c = p.cards[st.card0 + i];
            c.fb0 = first;
            c.fb1 = first += blocks[i];
            c.expert = mean_expert_bytes(c, st);
            c.sliced = fixed(c, nullptr).weights - c.copied - c.head;
        }
    }
    for (size_t k = 0; k < p.cards.size(); ++k) {
        auto& c = p.cards[k];
        auto& m = out.memory[k];
        m = fixed(c, &out.slices[k]);
        // Ordinary pool windows have no reader of the device staging region. Apply the credit
        // after DSpark FF apportionment so the opt-in cannot change the existing weight partition.
        if (staging == DeviceStaging::omit_for_ordinary_pool) m.staging = 0;  // already 256-byte aligned
        c.keep = m.total() - m.weights;
        if (m.weights != c.dense()) throw std::runtime_error("ds41: dense allocation disagrees with contract");
    }
    std::vector<ExpertId> order = ranked;
    std::vector<std::vector<char>> seen(NL, std::vector<char>(NEXP, 0));
    for (const auto& id : order) {
        if (id.layer < 0 || id.layer >= NL || id.expert < 0 || id.expert >= NEXP || seen[id.layer][id.expert]++)
            throw std::runtime_error("ds41 rank: invalid or duplicate layer/expert");
    }
    for (int e = 0; e < NEXP; ++e)
        for (int l = 0; l < NL; ++l)
            if (!seen[l][e]) order.push_back({l, e});
    std::vector<size_t> extra(p.cards.size(), 0);
    if (const char* text = std::getenv("FNX_EXPERT_RAM_EXTRA")) {
        const char* at = text;
        for (size_t k = 0; k < extra.size(); ++k) {
            char* end = nullptr;
            long v = std::strtol(at, &end, 10);
            if (end == at || v < 0 || v > NL * NEXP || (k + 1 == extra.size() ? *end != 0 : *end != ','))
                throw std::runtime_error("ds41 FNX_EXPERT_RAM_EXTRA: one nonnegative count per logical card");
            extra[k] = (size_t)v;
            at = end + 1;
        }
    }
    for (size_t si = 0; si < p.stages.size(); ++si) {
        const auto& st = p.stages[si];
        size_t count = (size_t)st.experts;
        std::vector<size_t> left;   // by the stage's cards: bytes for experts
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            const size_t fixed = out.memory[k].total();
            const auto& c = p.cards[k];
            if (fixed >= c.usable) throw std::runtime_error("ds41 load: fixed buffers exceed usable VRAM on logical CUDA " + std::to_string(c.dev));
            out.model.cards[k].room = (int64_t)((c.usable - fixed) / c.expert);
            left.push_back(c.usable - fixed > extra[k] * c.expert ? c.usable - fixed - extra[k] * c.expert : 0);
        }
        // ds41 WP9c: a diagnostic cap on a stage's resident experts, so a short prefix still misses (the full-pin
        // backing comparison on pair3, whose cold set must fit its memory cap)
        if (const char* cap = std::getenv("FNX_DS41_RESIDENT_MAX")) {
            char* end = nullptr;
            const long v = std::strtol(cap, &end, 10);
            if (end == cap || *end || v < 0) throw std::runtime_error("ds41 FNX_DS41_RESIDENT_MAX: a nonnegative count");
            count = std::min(count, (size_t)v);
        }
        // Down the order while every card of the stage has room for its slice. Where the experts differ in size a smaller one may still fit behind one that did not.
        std::vector<std::vector<size_t>> slice(size_t(st.hi - st.lo));
        for (int l = st.lo; l < st.hi; ++l)
            for (int k = st.card0; k < st.card0 + st.ncard; ++k) slice[size_t(l - st.lo)].push_back(expert_bytes(p, l, p.cards[k]));
        size_t taken = 0;
        for (const auto& id : order) {
            if (id.layer < st.lo || id.layer >= st.hi) continue;
            if (taken == count) break;
            const auto& need_ = slice[size_t(id.layer - st.lo)];
            bool fits = true;
            for (size_t k = 0; k < left.size(); ++k) fits = fits && need_[k] <= left[k];
            if (!fits) continue;
            for (size_t k = 0; k < left.size(); ++k) left[k] -= need_[k];
            out.resident[id.layer][id.expert] = 1;
            ++taken;
        }
        out.model.stages[si].resident = (int64_t)taken;
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            // A resident slot is gate | up | down, each in Nano's native MXFP4 row/column slice layout or iq::slot's.
            const char* matrices[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            for (int l = st.lo; l < st.hi; ++l)
                for (int e = 0; e < NEXP; ++e)
                    if (out.resident[l][e]) {
                        for (const char* matrix : matrices) {
                            const auto name = name_of(l, matrix);
                            auto s = slice_of(name, g.tensors.at(name), ct.w.at(name), p.cards[k], e);
                            out.memory[k].experts += s.bytes;
                            out.slices[k].push_back(s);
                        }
                    }
        }
    }
    return out;
}
EngramView::EngramView(const Plan& p, const Gguf& main, const Gguf* donor) {
    if (p.engram.fp8) throw std::runtime_error("ds41 FP8 Engram row source missing");
    if (p.engram.from == Role::ENGRAM && !donor) throw std::runtime_error("ds41 Engram donor missing");
    const Gguf& file = p.engram.from == Role::MAIN ? main : *donor;
    if (p.vtq_source && !main.has("deepseek41.engram.token_map"))
        throw std::runtime_error("ds41 VTQ_T2P5: the core omits Engram metadata and requires the original FP8 Engram source");
    token_map = main.ia("deepseek41.engram.token_map");
    for (int l = 0; l < EG_LAYERS; ++l) {
        tables[l] = &file.t(p.engram.per_layer ? table_name(l) : TABLE_ALL);
        const auto& t = *tables[l];
        if (t.type != p.engram.type || t.ne[0] != EG_DIM) throw std::runtime_error("ds41 Engram type/width mismatch");
        set_rows(p, l, t.ne[1]);
    }
}
void EngramView::set_rows(const Plan& p, int layer, int64_t rows) {
    const int first = layer * EG_COLS;
    const int64_t base = p.engram.per_layer ? p.eg_off.at(first) : 0;
    for (int h = 0; h < EG_COLS; ++h) {
        const int i = first + h;
        const int64_t offset = p.eg_off.at(i);
        sizes[i] = p.eg_vocab.at(i);
        if (base < 0 || offset < base || sizes[i] < 1 || offset - base > rows || sizes[i] > rows - (offset - base))
            throw std::runtime_error("ds41 Engram offset exceeds mapped table");
        offsets[i] = offset - base;
    }
}
int64_t EngramView::row_index(int layer, int head, int64_t index) const {
    if (layer < 0 || layer >= EG_LAYERS || head < 0 || head >= EG_COLS) throw std::runtime_error("ds41 Engram layer/head out of range");
    const int i = layer * EG_COLS + head;
    if (index < 0 || index >= sizes[i]) throw std::runtime_error("ds41 Engram row out of range");
    return offsets[i] + index;
}
const uint8_t* EngramView::row(int layer, int head, int64_t index) const {
    const auto at = row_index(layer, head, index);
    if (!tables[layer]) throw std::runtime_error("ds41 Engram GGUF row source missing");
    return tables[layer]->data + at * tables[layer]->row_bytes();
}
std::vector<ColdRange> cold_ranges(const LoadPlan& p, const Gguf& g, int stage) {
    const auto& st = p.model.stages.at(stage);
    std::vector<ColdRange> out;
    const char* names[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (int l = st.lo; l < st.hi; ++l)
        for (int e = 0; e < NEXP; ++e)
            if (!p.resident[l][e]) {
                for (int m = 0; m < 3; ++m) {
                    const auto& t = g.t(name_of(l, names[m]));
                    const size_t bytes = t.nbytes / NEXP;
                    out.push_back({l, e, m, t.shard, t.offset + (size_t)e * bytes, bytes});
                }
            }
    return out;
}
bool expert_empty(const Tensor& t, int e) {
    const size_t one = t.nbytes / size_t(t.ne[2]);
    const uint8_t* p = t.data + size_t(e) * one;
    return std::all_of(p, p + std::min<size_t>(one, 4096), [](uint8_t x) { return x == 0; });
}
int empty_experts(const Plan& p, const Gguf& g) {
    int n = 0;
    for (const auto& st : p.stages)
        for (int l = st.lo; l < st.hi; ++l)
            for (int e = 0; e < NEXP; ++e) n += expert_empty(g.t(name_of(l, "ffn_gate_exps.weight")), e);
    return n;
}
const uint8_t* expert_at(const Tensor& t, int e) {
    const int n = int(t.ne[2]);
    if (e < 0 || e >= n) throw std::runtime_error("ds41 invalid expert index: " + t.name);
    int from = e;
    if (env_int("FNX_DS41_EMPTY_EXPERTS", 0) == 1)
        for (int i = 0; i < n && expert_empty(t, from); ++i) from = (e + i + 1) % n;
    return t.data + size_t(from) * (t.nbytes / size_t(n));
}
namespace {
std::vector<uint8_t> file_slice(const Tensor& t, const Slice& s) {
    const auto ti = type_info(t.type);
    if (s.r0 < 0 || s.rows < 1 || s.r0 + s.rows > t.ne[1] || s.c0 < 0 || s.cols < 1 || s.c0 + s.cols > t.ne[0] || s.c0 % ti.block ||
        s.cols % ti.block || s.expert < -1 || s.expert >= t.ne[2])
        throw std::runtime_error("ds41 invalid tensor slice: " + s.name);
    const size_t rb = (size_t)s.cols / ti.block * ti.bytes;
    const size_t cb = (size_t)s.c0 / ti.block * ti.bytes;
    const uint8_t* first = s.expert < 0 ? t.data : expert_at(t, s.expert);
    std::vector<uint8_t> h(s.bytes);
    for (int r = 0; r < s.rows; ++r) std::memcpy(h.data() + (size_t)r * rb, first + (s.r0 + r) * t.row_bytes() + cb, rb);
    return h;
}
struct Q8Planes {
    std::vector<uint8_t> q, d;
    explicit Q8Planes(const std::vector<uint8_t>& h) : q(h.size() / 34 * 32), d(h.size() / 34 * 2) {
        for (size_t b = 0; b < h.size() / 34; ++b) {
            std::memcpy(d.data() + b * 2, h.data() + b * 34, 2);
            std::memcpy(q.data() + b * 32, h.data() + b * 34 + 2, 32);
        }
    }
};
}  // namespace

std::vector<uint8_t> dense_slice(const Tensor& t, const Slice& s) {
    if (t.type == T_Q8_0) return file_slice(t, s);
    if (s.type != T_Q8_0 || s.expert != -1 || s.r0 < 0 || s.rows < 1 || s.r0 + s.rows > t.ne[1] || s.c0 < 0 || s.cols < 1 || s.c0 + s.cols > t.ne[0] || s.c0 % 32 || s.cols % 32)
        throw std::runtime_error("ds41 invalid dense slice: " + s.name);
    const size_t rb = size_t(s.cols) / 32 * 34;
    std::vector<uint8_t> h(size_t(s.rows) * rb);
    std::vector<float> row;
    for (int r = 0; r < s.rows; ++r) dense_row(t, s.r0 + r, row), quant_q8_0(row.data() + s.c0, s.cols, h.data() + size_t(r) * rb);
    return h;
}
std::vector<uint8_t> vtq_slice(const Tensor& t, const Slice& s) {
    const bool down = s.name.find("ffn_down_") != std::string::npos;
    const int first = down ? s.c0 : s.r0, count = down ? s.cols : s.rows;
    if (t.type != T_VTQ_T2P5 || !t.data || s.expert < 0 || s.expert >= t.ne[2] ||
        t.ne[0] != (down ? FF : N) || t.ne[1] != (down ? N : FF) || t.ne[3] != 1 ||
        (down ? (s.r0 != 0 || s.rows != N) : (s.c0 != 0 || s.cols != N)) ||
        first < 0 || count <= 0 || count > FF || first > FF - count || first % 32 || count % 32)
        throw std::runtime_error("ds41 invalid VTQ_T2P5 expert slice: " + s.name);
    const int fb0 = first / 32, fb1 = (first + count) / 32;
    const auto at = vtq::slot(fb0, fb1, N, N);
    if (s.bytes != (down ? at.bytes - at.down : at.up) ||
        t.nbytes != t.row_bytes() * size_t(t.ne[1]) * size_t(t.ne[2]))
        throw std::runtime_error("ds41 VTQ_T2P5 expert slice of another size: " + s.name);
    const uint8_t* m = expert_at(t, s.expert);
    std::vector<uint8_t> h(s.bytes);
    if (down) {
        for (int i = 0; i < vtq::dn_count(fb0, fb1); ++i)
            vtq::pack_dn(m, N, FF, vtq::dn_first(fb0) + i, h.data() + size_t(i) * vtq::dn_block(N));
    } else {
        for (int i = fb0; i < fb1; ++i)
            vtq::pack_gu(m + size_t(i) * vtq::gu_unit(N), N, h.data() + size_t(i - fb0) * vtq::gu_unit(N));
    }
    return h;
}

std::vector<uint8_t> iq_slice(const Tensor& t, const Slice& s) {
    iq::Kind k = iq::Kind::MXFP4;
    const bool down = s.name.find("ffn_down_") != std::string::npos;
    const int b0 = (down ? s.c0 : s.r0) / 32, b1 = b0 + (down ? s.cols : s.rows) / 32;
    if (!iq::kind_of(t.type, k) || k == iq::Kind::MXFP4 || s.expert < 0 || s.expert >= t.ne[2] || t.ne[0] != (down ? FF : N) || t.ne[1] != (down ? N : FF) || b0 < 0 || b1 <= b0 || b1 > FFB)
        throw std::runtime_error("ds41 invalid expert slice: " + s.name);
    const uint8_t* m = expert_at(t, s.expert);
    std::vector<uint8_t> h(s.bytes);
    const size_t unit = down ? iq::dn_unit(k, N) : iq::gu_unit(k, N), d = down ? iq::d_block(k, N) : 0, units = size_t(b1 - b0) * unit;
    if (h.size() != units + size_t(iq::d_count(b0, b1)) * d) throw std::runtime_error("ds41 expert slice of another size: " + s.name);
    for (int b = b0; b < b1; ++b) {
        uint8_t* to = h.data() + size_t(b - b0) * unit;
        if (down) iq::pack_dn(k, m, N, FF, b, to);
        else iq::pack_gu(k, m + size_t(b) * 32 * t.row_bytes(), N, to);
    }
    for (int b = iq::d_first(b0); down && b < iq::d_first(b0) + iq::d_count(b0, b1); ++b) iq::pack_d(k, m, N, FF, b, h.data() + units + size_t(b - iq::d_first(b0)) * d);
    return h;
}

namespace {
std::vector<uint8_t> packed_expert_slice(const Tensor& t, const Slice& s) {
    if (t.type == T_VTQ_T2P5) return vtq_slice(t, s);
    if (t.type == T_MXFP4) return file_slice(t, s);
    return iq_slice(t, s);
}
}  // namespace

std::vector<uint8_t> expert_on_card(const Plan& p, const Gguf& g, const CardPlan& c, int l, int e) {
    Contract ct;
    block_tensors(ct, name_of(l, ""), p.blocks.at(size_t(l)), l, false, p.vtq_source);
    std::vector<uint8_t> all;
    for (const char* matrix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
        const auto name = name_of(l, matrix);
        const auto& t = g.t(name);
        const auto s = slice_of(name, t, ct.w.at(name), c, e);
        const auto h = packed_expert_slice(t, s);
        all.insert(all.end(), h.begin(), h.end());
    }
    return all;
}

std::array<DeviceTensor, 2> load_shared_q8(const Tensor& gate, const Slice& gs, const Tensor& up, const Slice& us,
                                          const std::function<void*(size_t)>& reserve,
                                          const std::function<void(void*, const void*, size_t)>& upload) {
    const size_t qbytes = size_t(gs.rows) * N, dbytes = qbytes / 16;
    if (!gs.stack_shared_up || us.stack_shared_up || gs.name != name_of(gs.layer, SHARED_GATE) ||
        us.name != name_of(gs.layer, SHARED_UP) || gs.layer != us.layer || gs.expert != -1 || us.expert != -1 ||
        gs.type != T_Q8_0 || us.type != T_Q8_0 || gs.r0 != us.r0 || gs.rows != us.rows ||
        gs.r0 < 0 || gs.r0 % 32 || gs.rows <= 0 || gs.rows % 32 || gs.rows > FF || gs.r0 > FF - gs.rows ||
        gs.c0 || us.c0 || gs.cols != N || us.cols != N || gs.bytes != qbytes + dbytes || us.bytes != gs.bytes ||
        qbytes % 256 || dbytes % 256)
        throw std::runtime_error("ds41: invalid shared gate/up stack: " + gs.name + ", " + us.name);

    // The FF slice consists of 32-row blocks. Each half of each plane is already arena-aligned.
    auto* q = static_cast<uint8_t*>(reserve(2 * qbytes));
    auto* d = static_cast<uint8_t*>(reserve(2 * dbytes));
    auto put = [&](const Tensor& t, const Slice& s, uint8_t* codes, uint8_t* scales) {
        const Q8Planes h(dense_slice(t, s));
        upload(codes, h.q.data(), qbytes);
        upload(scales, h.d.data(), dbytes);
        return DeviceTensor{s, T_Q8_0, nullptr, codes, scales};
    };
    return {put(gate, gs, q, d), put(up, us, q + qbytes, d + dbytes)};
}

void require_shared_q8_stack(const LoadedCard& card, const DeviceTensor& gate, const DeviceTensor& up, int layer, int row0, int rows) {
    const auto names = [&] { return gate.slice.name + ", " + up.slice.name; };
    if (gate.type != T_Q8_0 || up.type != T_Q8_0 || !gate.slice.stack_shared_up || up.slice.stack_shared_up)
        throw std::runtime_error("ds41: shared expert requires a packed Q8_0 gate/up pair: " + names());
    if (rows <= 0 || rows > FF || rows % 32 || row0 < 0 || row0 > FF - rows || row0 % 32)
        throw std::runtime_error("ds41: invalid shared expert FF split: " + names());
    const size_t qbytes = size_t(rows) * N, dbytes = qbytes / 16;
    const auto matches = [&](const Slice& s) {
        return s.layer == layer && s.expert == -1 && s.r0 == row0 && s.rows == rows &&
               s.c0 == 0 && s.cols == N && s.bytes == qbytes + dbytes;
    };
    if (!matches(gate.slice) || !matches(up.slice) || gate.p || up.p)
        throw std::runtime_error("ds41: invalid shared expert gate/up slices: " + names());

    // Compare device addresses without forming pointers outside an allocation.
    const auto base = reinterpret_cast<uintptr_t>(card.arena);
    const auto q = reinterpret_cast<uintptr_t>(gate.q), d = reinterpret_cast<uintptr_t>(gate.d);
    const auto uq = reinterpret_cast<uintptr_t>(up.q), ud = reinterpret_cast<uintptr_t>(up.d);
    const auto in_arena = [&](uintptr_t addr, size_t bytes) {
        return addr >= base && addr - base <= card.used && bytes <= card.used - (addr - base);
    };
    if (!base || q % 16 || d % alignof(uint16_t) || !in_arena(q, 2 * qbytes) || !in_arena(d, 2 * dbytes) ||
        uq < q || uq - q != qbytes || ud < d || ud - d != dbytes ||
        (q <= d ? d - q < 2 * qbytes : q - d < 2 * dbytes))
        throw std::runtime_error("ds41: invalid shared expert gate/up planes: " + names());
}
}  // namespace fnx::ds41

#ifdef FNX_DS41_LOADER
#include <chrono>
#include "ds41_cold_alloc.hpp"
#include "ds41_load_threads.hpp"
#include <cuda_runtime.h>
#include "ds41_attn.hpp"
static_assert(sizeof(fnx::ds41_attn::Window) == 544 && sizeof(fnx::ds41_attn::Compressed) == 288 && sizeof(fnx::ds41_attn::IndexKey) == 68);
namespace fnx::ds41 {
namespace {
std::vector<uint8_t> core_file_slice(bool vtq_source, const Gguf& g, const Tensor& t, const Slice& s) {
    if (s.expert >= 0) return packed_expert_slice(t, s);
    auto h = file_slice(t, s);
    if (vtq_source && s.name == name_of(s.layer, "engram_gate.weight")) {
        const auto& k = g.t(name_of(s.layer, "engram_k.weight"));
        fold_vtq_engram_gate(h.data(), k.data, h.size() / sizeof(float));
    }
    return h;
}
void gpu_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void* alloc(LoadedCard& c, size_t bytes, const void* h = nullptr) {
    const size_t rounded = (bytes + 255) / 256 * 256;
    if (rounded > c.memory.total() - c.used) throw std::runtime_error("ds41 arena plan exhausted");
    void* p = (uint8_t*)c.arena + c.used;
    c.used += rounded;
    if (h) gpu_check(cudaMemcpy(p, h, bytes, cudaMemcpyHostToDevice), "ds41 upload");
    return p;
}
uint64_t checksum(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace
CardLoader::CardLoader(const LoadPlan& p, const Gguf& g, int stage, const std::vector<int>& devices) : vtq_source_(p.model.vtq_source) {
    // ds41 WP9d: -1 loads both in-process stages in logical card order.
    const int card0=stage<0?0:p.model.stages.at(stage).card0;
    const int ncard=stage<0?int(p.model.cards.size()):p.model.stages.at(stage).ncard;
    if ((int)devices.size() != ncard) throw std::runtime_error("ds41 load: stage device count mismatch");
    std::set<int> unique(devices.begin(), devices.end());
    if (unique.size() != devices.size()) throw std::runtime_error("ds41 load: duplicate device");
    try {
        cards.resize(devices.size());
        // Each card's arena, slices and views are its own, so a card a thread changes no byte of the plan. The cards of a
        // stage take different slices of the same experts in the same order and share the page cache's reads.
        const int threads = load_threads();
        constexpr size_t ahead = 3 * 16;   // slices: 16 experts, 300 MB of reads in flight
        parallel_for(size_t(ncard), threads ? ncard : 0, [&](size_t i) {
            auto& c = cards[i];
            c.logical = card0 + int(i);
            c.device = devices[i];
            c.memory = p.memory[c.logical];
            c.slot_of.assign(NL * NEXP, -1);
            gpu_check(cudaSetDevice(c.device), "ds41 device");
            size_t total = 0;
            gpu_check(cudaMemGetInfo(&c.free_before, &total), "ds41 free before");
            if (c.memory.total() > c.free_before) throw std::runtime_error("ds41 load: plan exceeds free device memory");
            gpu_check(cudaMalloc(&c.arena, c.memory.total()), "ds41 card arena");
            c.allocations.push_back(c.arena);
            const auto& slices = p.slices[c.logical];
            for (size_t j = 0; j < slices.size(); ++j) {
                const auto& s = slices[j];
                const auto& t = g.t(p.model.vtq_source ? vtq_tensor_name(s.name, true) : s.name);
                if (threads && s.expert >= 0 && j + ahead < slices.size() && slices[j + ahead].expert >= 0) {
                    const auto& later = slices[j + ahead];
                    const auto& lt = g.t(vtq_source_ ? vtq_tensor_name(later.name, true) : later.name);
                    const size_t eb = lt.ne[1] * lt.row_bytes();
                    read_ahead(lt.data + size_t(later.expert) * eb, eb);
                }
                if (s.stack_shared_up) {
                    const auto& up = slices.at(++j);
                    auto gu = load_shared_q8(t, s, g.t(up.name), up, [&](size_t bytes) { return alloc(c, bytes); },
                                             [](void* dst, const void* src, size_t bytes) {
                                                 gpu_check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "ds41 upload");
                                             });
                    for (auto& view : gu) c.tensors.push_back(std::move(view));
                    continue;
                }
                DeviceTensor dt;
                dt.slice = s;
                dt.type = s.type;
                if (s.type == T_Q8_0) {
                    const Q8Planes split(dense_slice(t, s));
                    dt.q = alloc(c, split.q.size(), split.q.data());
                    dt.d = alloc(c, split.d.size(), split.d.data());
                } else {
                    const auto h = core_file_slice(p.model.vtq_source, g, t, s);
                    dt.p = alloc(c, h.size(), h.data());
                }
                if (s.expert >= 0) {
                    if (s.name.find("ffn_gate_exps.") != std::string::npos) {
                        c.slot_of[s.layer * NEXP + s.expert] = (int)c.experts.size();
                        c.experts.push_back({s.layer, s.expert, dt.p, nullptr, p.model.kinds_of(s.layer)});
                    } else {
                        auto& slot = c.experts.back();
                        if (slot.layer != s.layer || slot.expert != s.expert) throw std::runtime_error("ds41 slot order mismatch");
                        if (s.name.find("ffn_up_exps.") != std::string::npos && (uint8_t*)slot.gu + s.bytes != dt.p)
                            throw std::runtime_error("ds41 gate/up slot is not contiguous");
                        if (s.name.find("ffn_down_exps.") != std::string::npos) slot.down = dt.p;
                    }
                }
                c.tensors.push_back(dt);
            }
            if (c.memory.pages) c.pages = alloc(c, c.memory.pages);
            c.rings = alloc(c, c.memory.rings);
            if (c.memory.staging) c.staging = alloc(c, c.memory.staging);
            c.scratch = alloc(c, c.memory.scratch);
            if (c.used != c.memory.total()) throw std::runtime_error("ds41 arena allocation total differs from plan");
            gpu_check(cudaDeviceSynchronize(), "ds41 sync");
            gpu_check(cudaMemGetInfo(&c.free_after, &total), "ds41 free after");
        });
    } catch (...) {
        release();
        throw;
    }
}
void CardLoader::release() noexcept {
    for (auto& c : cards) {
        if (cudaSetDevice(c.device) != cudaSuccess) {
            std::fprintf(stderr, "ds41: cannot select device on release\n");
            continue;
        }
        for (void* p : c.allocations)
            if (cudaFree(p) != cudaSuccess) std::fprintf(stderr, "ds41: cudaFree failed\n");
        c.allocations.clear();
    }
}
CardLoader::~CardLoader() { release(); }
void CardLoader::verify(const Gguf& g) const {
    parallel_for(cards.size(), load_threads() ? int(cards.size()) : 0, [&](size_t i) {   // a card a thread, as they were loaded
        const auto& c = cards[i];
        gpu_check(cudaSetDevice(c.device), "ds41 verify device");
        size_t samples = 0;
        for (const auto& dt : c.tensors) {
            // Check first, middle and final rows against freshly sliced mmap bytes. Q8 codes/scales are reinterleaved. An i-quant expert's matrix, whole.
            const auto& s = dt.slice;
            const auto& t = g.t(vtq_source_ ? vtq_tensor_name(s.name, true) : s.name);
            if (s.expert >= 0 && s.type != T_MXFP4) {
                const auto want = packed_expert_slice(t, s);
                std::vector<uint8_t> h(want.size());
                gpu_check(cudaMemcpy(h.data(), dt.p, h.size(), cudaMemcpyDeviceToHost), "ds41 check expert");
                if (h != want) throw std::runtime_error("ds41 bytes differ: " + s.name + " expert " + std::to_string(s.expert));
                ++samples;
                continue;
            }
            const auto expected = s.type == T_Q8_0 ? dense_slice(t, s) : core_file_slice(vtq_source_, g, t, s);
            const auto ti = type_info(dt.type);
            const size_t rb = (size_t)s.cols / ti.block * ti.bytes;
            for (int r : {0, s.rows / 2, s.rows - 1}) {
                std::vector<uint8_t> h(rb);
                if (dt.type == T_Q8_0) {
                    const size_t blocks = rb / 34, off = (size_t)r * blocks;
                    std::vector<uint8_t> q(blocks * 32), d(blocks * 2);
                    gpu_check(cudaMemcpy(q.data(), (uint8_t*)dt.q + off * 32, q.size(), cudaMemcpyDeviceToHost), "ds41 check codes");
                    gpu_check(cudaMemcpy(d.data(), (uint8_t*)dt.d + off * 2, d.size(), cudaMemcpyDeviceToHost), "ds41 check scales");
                    for (size_t b = 0; b < blocks; ++b) {
                        std::memcpy(h.data() + b * 34, d.data() + b * 2, 2);
                        std::memcpy(h.data() + b * 34 + 2, q.data() + b * 32, 32);
                    }
                } else
                    gpu_check(cudaMemcpy(h.data(), (uint8_t*)dt.p + (size_t)r * rb, rb, cudaMemcpyDeviceToHost), "ds41 check native");
                if (checksum(h.data(), rb) != checksum(expected.data() + (size_t)r * rb, rb))
                    throw std::runtime_error("ds41 checksum mismatch: " + s.name + " expert " + std::to_string(s.expert));
                ++samples;
            }
        }
        std::printf("card %d device %d: %zu tensors, %zu row checks PASS\n", c.logical, c.device, c.tensors.size(), samples);
    });
}
std::unique_ptr<cpu::NumaArena> fill_cold(const LoadPlan& p, const Gguf& g, int stage, const std::vector<int>& nodes, bool pack8,
                                          const std::vector<std::vector<int>>& also) {
    const auto& st = p.model.stages.at(stage);
    std::vector<int> slots(NL, 0);
    for (int l = st.lo; l < st.hi; ++l) {
        for (int e = 0; e < NEXP; ++e)
            if (!p.resident[l][e]) ++slots[l];
        if (!also.empty()) slots[l] += int(also.at(l).size());
    }
    cpu::ExpertShape shape;
    shape.k_in = N;
    shape.ff = FF;
    shape.n_out = N;
    shape.nexp = NEXP;
    auto options = cold_alloc_options();
    options.pack8 = pack8;
    using Clock = std::chrono::steady_clock;
    const auto start = options.paced_parts ? Clock::now() : Clock::time_point{};
    auto arena = std::make_unique<cpu::NumaArena>(shape, nodes, slots, options, p.model.kinds);
    if (options.paced_parts) {
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        std::fprintf(stderr, "ds41: paced cold arena, %d parts, 64 MiB steps, allocation %.3f s\n", arena->parts(), elapsed);
        for (int i = 0; i < arena->parts(); ++i) {
            const auto pm = arena->placement(i, 4096);
            std::fprintf(stderr, "ds41: paced part %d node %d before fill: checked=%d pages=%zu local=%zu remote=%zu "
                                 "absent=%zu unknown=%zu (%s: %s)\n", i, arena->node(i), (int) pm.checked, pm.pages, pm.on_node,
                         pm.elsewhere, pm.absent, pm.unknown, pm.method.c_str(), pm.detail.c_str());
        }
    }
    struct Item {
        int layer, expert, slot;
    };
    std::vector<Item> cold;
    for (int l = st.lo; l < st.hi; ++l) {
        int slot = 0;
        for (int e = 0; e < NEXP; ++e)
            if (!p.resident[l][e]) {
                cold.push_back({l, e, slot});
                arena->set_slot(l, e, slot++);
            }
        if (!also.empty())
            for (int e : also.at(l)) {
                if (!p.resident[l][e]) throw std::runtime_error("ds41: a cold expert twice in RAM");
                cold.push_back({l, e, slot});
                arena->set_slot(l, e, slot++);
            }
    }
    // A slot is written by one item alone, so the order the threads take them in does not matter.
    const int threads = load_threads();
    parallel_for(cold.size(), threads, [&](size_t i) {
        const auto [l, e, slot] = cold[i];
        const uint8_t* m[3];
        const char* names[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (int k = 0; k < 3; ++k) {
            const auto& t = g.t(name_of(l, names[k]));
            m[k] = expert_at(t, e);
            if (threads) read_ahead(m[k], t.nbytes / NEXP);
        }
        arena->fill(l, slot, m[0], m[1], m[2]);
    });
    return arena;
}
}  // namespace fnx::ds41
#endif
