#include "ds41_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>

namespace fnx::ds41 {

namespace {

const std::string P = "deepseek41.";   // the trunk's keys
const std::string Q = "dflash.";       // DSpark's
const std::string TABLE_ALL = "per_layer_token_embd.weight";   // Unsloth's Engram table, both layers' rows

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
// in Q8_0 or a 16-bit or f32 copy of the checkpoint (Unsloth's UD-Q4_K_XL: Q8_0; DSpark: BF16); the routed experts as
// DeepSeek ships them; the Engram table in a format whose rows the host dequantizes
enum class Ty : uint8_t { F32, DENSE, MXFP4, TABLE };
bool type_ok(Ty want, uint32_t t) {
    switch (want) {
        case Ty::F32: return t == T_F32;
        case Ty::DENSE: return t == T_Q8_0 || t == T_F16 || t == T_BF16 || t == T_F32;
        case Ty::MXFP4: return t == T_MXFP4;
        case Ty::TABLE: return t == T_Q6_K || t == T_Q8_0;
    }
    return false;
}
const char* ty_name(Ty t) {
    switch (t) {
        case Ty::F32: return "F32";
        case Ty::DENSE: return "Q8_0, F16, BF16 or F32";
        case Ty::MXFP4: return "MXFP4";
        case Ty::TABLE: return "Q6_K or Q8_0";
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
void model_keys(const Layout& L, Plan& p, Errs& e, bool& structure_ok) {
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
        e.add(P + "engram.token_map: missing (a compressed id for each of the 129280 tokens)");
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
void block_tensors(Contract& c, const std::string& b, const Block& x, int layer, bool draft) {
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
        c.add(b + "engram_kv.weight", Ty::DENSE, {EG_COLS * EG_DIM, N * (HC + 1)}, Share::COPY, layer);
    }
    c.add(b + "ffn_norm.weight", Ty::F32, {N}, Share::COPY, layer);
    c.add(b + "ffn_gate_inp.weight", Ty::F32, {N, nexp}, Share::COPY, layer);
    c.add(b + "exp_probs_b.bias", Ty::F32, {nexp}, Share::COPY, layer);
    c.add(b + "exp_probs_b_vl.bias", Ty::F32, {nexp}, Share::COPY, layer, true);
    c.add(b + "ffn_gate_shexp.weight", Ty::DENSE, {N, FF}, Share::FFB, layer);
    c.add(b + "ffn_up_shexp.weight", Ty::DENSE, {N, FF}, Share::FFB, layer);
    c.add(b + "ffn_down_shexp.weight", Ty::DENSE, {FF, N}, Share::FFB, layer);
    c.add(b + "ffn_gate_exps.weight", Ty::MXFP4, {N, FF, nexp}, Share::EXPERT, layer);
    c.add(b + "ffn_up_exps.weight", Ty::MXFP4, {N, FF, nexp}, Share::EXPERT, layer);
    c.add(b + "ffn_down_exps.weight", Ty::MXFP4, {FF, N, nexp}, Share::EXPERT, layer);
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

// DSpark's keys: its own (dflash.*), the main GGUF's where both carry one, and the main GGUF's dspark.* constants
void dspark_keys(const Layout& D, const Layout& M, Errs& e) {
    const char* who = "DSpark: ";
    unknown_keys(D, Q, KNOWN_DS_KEYS, sizeof KNOWN_DS_KEYS / sizeof *KNOWN_DS_KEYS, who, e);
    arch_is(D, "dflash", who, e);
    Errs d;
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
    per_block_floats(D, Q + "swiglu_clamp_exp", DS_BLOCKS, "the routed experts' SwiGLU clamp", d);
    per_block_floats(D, Q + "swiglu_clamp_shexp", DS_BLOCKS, "the shared expert's SwiGLU clamp", d);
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
    c.add("markov_w1.weight", Ty::DENSE, {DS_MARKOV, VOCAB}, Share::COPY, -1);
    c.add("markov_w2.weight", Ty::DENSE, {DS_MARKOV, VOCAB}, Share::COPY, -1);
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

std::vector<Card> box_cards() {
    const size_t GB32 = (size_t) 32 << 30, GB16 = (size_t) 16 << 30;
    return {{0, 0, GB32}, {1, 0, GB32}, {2, 0, GB16}, {3, 0, GB16}, {4, 1, GB16}, {5, 1, GB16}};
}

std::vector<StageSpec> stages_for(int ncard, int l0) {
    if (ncard == 6) return {{4, 0}, {2, l0}};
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

Plan plan(const Layout& main, const Layout* engram, const Layout* dspark, const std::vector<StageSpec>& stages) {
    Errs e;
    Plan p;

    // the stages: node0's four cards, then node1's two
    int ncard = 0;
    for (const StageSpec& s : stages) ncard += s.cards;
    if (!ncard_ok(ncard) || stages.empty() || stages.size() > 2)
        e.add("FNX_NCARD=" + std::to_string(ncard) + " (" + std::to_string(stages.size()) +
              " stage(s)): ds41 runs on 4 cards (one stage, node0's) or 6 (two: node0's four and node1's two)");
    else if (stages[0].cards != 4 || stages[0].lo != 0)
        e.add("stage 1 has " + std::to_string(stages[0].cards) + " cards from layer " + std::to_string(stages[0].lo) +
              ": the first stage is node0's four cards from layer 0");
    else if (stages.size() == 2 && (stages[1].cards != 2 || stages[1].lo < 1 || stages[1].lo >= NL))
        e.add("stage 2 has " + std::to_string(stages[1].cards) + " cards from layer " + std::to_string(stages[1].lo) +
              ": the second stage is node1's two cards, from a layer in 1 to " + std::to_string(NL - 1));

    // the main GGUF's keys and its blocks
    bool structure_ok = false;
    model_keys(main, p, e, structure_ok);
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
    for (int l = 0; l < NL; ++l) block_tensors(c, name_of(l, ""), p.blocks[(size_t) l], l, false);
    const int64_t rows_all = p.eg_off.size() == p.eg_vocab.size() && !p.eg_off.empty() ? p.eg_off.back() + p.eg_vocab.back() : 0;
    int64_t rows_layer[EG_LAYERS] = {0, 0};
    if (rows_all)
        for (int l = 0; l < EG_LAYERS; ++l)
            for (int h = 0; h < EG_COLS; ++h) rows_layer[l] += p.eg_vocab[(size_t) (l * EG_COLS + h)];
    const bool main_table = main.tensors.count(TABLE_ALL) != 0;
    if (main_table) c.add(TABLE_ALL, Ty::TABLE, {EG_DIM, rows_all}, Share::DISK, -1);
    hold_to(main, c, "main", e);
    p.roles.push_back(mi);

    // the Engram table: from the main set or from the Engram file, never both; the file's tables must be the rows the
    // main GGUF's heads address (each layer's head sizes summed, or both layers' for Unsloth's one table)
    if (main_table) {
        const TensorDesc& t = main.tensors.at(TABLE_ALL);
        p.engram = {Role::MAIN, false, t.type, {t.ne[1], 0}, 0};
    }
    if (engram) {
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
    } else if (!main_table) {
        e.add("no Engram table: the main set lacks " + TABLE_ALL + " and no Engram file was given");
    }
    // a main set's absent shards: only the Engram table may come from elsewhere, one tensor in the main set's own form
    if (mi.missing > 0) {
        const std::string sh = "main: shard " + shard_list(mi.absent, main.files.empty() ? 0 : main.files[0].count) + " absent (" +
                               std::to_string(mi.missing) + " tensor" + (mi.missing == 1 ? "" : "s") + ")";
        if (!engram)
            e.add(sh + " and no Engram file: only the Engram table may come from another file");
        else if (main_table)
            e.add(sh + ", yet the main set holds the Engram table: what the absent shards hold is missing");
        else if (mi.missing != 1)
            e.add(sh + ": only the Engram table (one tensor in the main set's own form, " + TABLE_ALL + ") may come from another file");
    }

    if (dspark) {
        dspark_keys(*dspark, main, e);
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
    else
        for (const auto& [name, t] : engram->tensors) p.engram.bytes += nbytes(t);
    if (dspark)
        for (const auto& [name, t] : dspark->tensors) (t.type == T_MXFP4 ? p.dspark_experts : p.dspark_dense) += nbytes(t);

    // the stages and cards: groups evenly, FF blocks by room, the vocabulary over the last stage
    const std::vector<Card> box = box_cards();
    const size_t expert_layer = nbytes(main.tensors.at("blk.0.ffn_gate_exps.weight")) + nbytes(main.tensors.at("blk.0.ffn_up_exps.weight")) +
                                nbytes(main.tensors.at("blk.0.ffn_down_exps.weight"));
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
                const size_t b = nbytes(it->second);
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
        int fb = 0;
        sp.resident = sp.experts;
        for (int k = 0; k < sp.ncard; ++k) {
            CardPlan& cp = cs[(size_t) k];
            cp.fb0 = fb, cp.fb1 = fb + blocks[(size_t) k];
            fb = cp.fb1;
            for (int l = sp.lo; l < sp.hi; ++l)
                for (const char* t : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                    cp.sliced += nbytes(main.tensors.at(name_of(l, t))) / FFB * (size_t) (cp.fb1 - cp.fb0);
            cp.expert = expert_layer / NEXP / FFB * (size_t) (cp.fb1 - cp.fb0);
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
