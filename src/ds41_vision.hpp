#pragma once
#include "ds41_model.hpp"
#include "ds41_prefill_plan.hpp"
#include "gguf.hpp"

namespace fnx::ds41 {

inline const char* router_bias(bool picture) {
    return picture ? "exp_probs_b_vl.bias" : "exp_probs_b.bias";
}

inline void check_vision_model(const Gguf& model) {
    const auto& tokens = model.tokens();
    if (tokens.size() <= IMAGE_ID || tokens[IMAGE_ID] != "<｜deepseek_image｜>")
        throw std::runtime_error("DS41 --vision needs <｜deepseek_image｜> at tokenizer ID " + std::to_string(IMAGE_ID));
    for (int l = 0; l < NL; ++l)
        (void) model.t("blk." + std::to_string(l) + "." + router_bias(true));
}

// Limit a span to the next change of row type or the caller's checkpoint.
inline size_t vision_span_end(const std::vector<int>& tokens, size_t start, size_t limit) {
    const bool picture = image_cell(tokens[start]);
    return size_t(std::find_if(tokens.begin() + start + 1, tokens.begin() + limit, [picture](int id) {
        return image_cell(id) != picture;
    }) - tokens.begin());
}

// A staged window has a single routing bias. Picture rows use ordinary
// windows, even when text has a wider graph.
inline size_t image_window_end(const std::vector<int>& tokens, size_t start, int width) {
    const bool picture = image_cell(tokens[start]);
    const size_t end = start + prompt_chunk(tokens.size() - start, picture ? MAXT : width);
    const size_t rows = vision_span_end(tokens, start, end) - start;
    return start + (rows == WIDE_PROMPT ? rows : std::min<size_t>(rows, MAXT));
}

} // namespace fnx::ds41
