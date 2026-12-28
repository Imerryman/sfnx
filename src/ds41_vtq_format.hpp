// Names written by the official-checkpoint VTQ stream encoder. Device tensors
// keep the engine's names so both sources drive the same dense kernels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace fnx::ds41 {

inline constexpr char VTQ_ARCH[] = "deepseek_v41";
inline constexpr char VTQ_DSPARK_ARCH[] = "deepseek_v41_dspark";
inline constexpr char VTQ_REVISION[] = "8108c1f477ea07125394e8be834696f6f9b13cfe";
inline void check_vtq_draft(std::string_view arch) {
    if (arch == VTQ_DSPARK_ARCH)
        throw std::runtime_error("ds41: VTQ_T2P5 DSpark sidecar (deepseek_v41_dspark) is unsupported. Use the 1214 DFlash DSpark or unset FNX_DSPARK");
}
inline constexpr char VTQ_ENGRAM_ERROR[] = "ds41: VTQ_T2P5 requires an FP8 Engram safetensors index in FNX_DS41_ENGRAM. GGUF Engram donors are unsupported";
inline void check_vtq_load_options(std::string_view arch, bool vision, std::string_view engram) {
    if (arch != VTQ_ARCH) return;
    if (vision) throw std::runtime_error("ds41: --vision is unsupported with VTQ_T2P5");
    constexpr std::string_view suffix = ".safetensors.index.json";
    if (engram.size() < suffix.size() || engram.substr(engram.size() - suffix.size()) != suffix)
        throw std::runtime_error(VTQ_ENGRAM_ERROR);
}
inline constexpr std::pair<std::string_view, std::string_view> VTQ_NAMES[] = {
    {"attn_sink", "attn_sinks.weight"},
    {"attn_kv_norm.weight", "attn_kv_a_norm.weight"},
    {"attn_o_a.weight", "attn_output_a.weight"},
    {"attn_o_b.weight", "attn_output_b.weight"},
    {"indexer.q_b.weight", "indexer.attn_q_b.weight"},
    {"indexer.weights_proj.weight", "indexer.proj.weight"},
    {"indexer.k.weight", "indexer.attn_k.weight"},
    {"ffn_gate_inp.bias", "exp_probs_b.bias"},
    {"ffn_gate_inp.bias_vl", "exp_probs_b_vl.bias"},
    {"hc_attn_fn", "hc_attn_fn.weight"},
    {"hc_attn_base", "hc_attn_base.weight"},
    {"hc_attn_scale", "hc_attn_scale.weight"},
    {"hc_ffn_fn", "hc_ffn_fn.weight"},
    {"hc_ffn_base", "hc_ffn_base.weight"},
    {"hc_ffn_scale", "hc_ffn_scale.weight"},
    {"engram_q.weight", "engram_gate.weight"},
};
inline std::string vtq_tensor_name(const std::string& name, bool to_file) {
    if (name.compare(0, 4, "blk.") != 0) return name;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return name;
    const std::string_view rest(name.data() + dot + 1, name.size() - dot - 1);
    for (const auto& [from, to] : VTQ_NAMES)
        if (rest == (to_file ? to : from))
            return name.substr(0, dot + 1) + std::string(to_file ? from : to);
    return name;
}

// Dense conversions for the official core.
inline void fold_vtq_engram_gate(uint8_t* query, const uint8_t* key, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const size_t offset = i * sizeof(float);
        float q, k;
        std::memcpy(&q, query + offset, sizeof q);
        std::memcpy(&k, key + offset, sizeof k);
        const float product = q * k;
        std::memcpy(query + offset, &product, sizeof product);
    }
}

inline void bf16_embedding_row(const uint8_t* row, float* out, int cols) {
    for (int i = 0; i < cols; ++i) {
        const uint32_t bits = uint32_t(row[2 * i]) << 16 | uint32_t(row[2 * i + 1]) << 24;
        std::memcpy(out + i, &bits, sizeof bits);
    }
}

}  // namespace fnx::ds41
