// Names written by the official-checkpoint VTQ stream encoder. Device tensors
// keep the engine's names so both sources drive the same dense kernels.
#pragma once

#include <string>
#include <string_view>
#include <utility>

namespace fnx::ds41 {

inline constexpr char VTQ_ARCH[] = "deepseek_v41";
inline constexpr char VTQ_DSPARK_ARCH[] = "deepseek_v41_dspark";
inline constexpr char VTQ_REVISION[] = "8108c1f477ea07125394e8be834696f6f9b13cfe";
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

}  // namespace fnx::ds41
