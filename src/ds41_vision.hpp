#pragma once
#include "block_source.hpp"
#include "ds41_model.hpp"
#include "ds41_prefill_plan.hpp"
#include "env.hpp"
#include "gguf.hpp"

#include <functional>

namespace fnx::ds41 {

// The serving flag decides whether the reserved card's stage should be re-apportioned.
void set_vision_widths(bool enabled);

inline const char* router_bias(bool picture) {
    return picture ? "exp_probs_b_vl.bias" : "exp_probs_b.bias";
}

inline bool vision_drafts() { return env_flag("FNX_DS41_VISION_DRAFTS"); }
inline bool vision_resume_bulk() { return env_flag("FNX_DS41_VISION_RESUME_BULK"); }
inline bool vision_bulk() { return env_flag("FNX_DS41_VISION_BULK"); }

// A resumed picture read keeps its per-window callback. Report a bulk span
// through that same callback only after the lane has booked the committed rows.
template<class Read>
int read_bulk_span(bool picture, bool allow_picture, bool plain, bool resume, int offset,
                   const std::function<void(int)>& progress, Read read) {
    if ((picture && !allow_picture) || !(plain || resume)) return 0;
    const int rows = read();
    if (rows && resume && progress) progress(offset + rows);
    return rows;
}

// The request owns the embeddings through prefill(). Resolve their addresses
// before the bulk worker starts, while the reading lane is still current.
template<class Images>
std::vector<const float*> snapshot_picture_rows(const std::vector<int>& tokens, int first, size_t width, const Images& images) {
    std::vector<const float*> rows;
    rows.reserve(tokens.size());
    auto im = images.begin();
    for (size_t t = 0; t < tokens.size(); ++t) {
        if (!image_cell(tokens[t])) throw std::logic_error("ds41 bulk: a picture span contains text");
        const int pos = first + int(t);
        while (im != images.end() && pos >= im->cell + im->n) ++im;
        if (im == images.end() || pos < im->cell || !im->rows)
            throw std::runtime_error("ds41 bulk: image cell " + std::to_string(pos) + " without its embedding row");
        rows.push_back(im->rows + size_t(pos - im->cell) * width);
    }
    return rows;
}

inline bool image_draft_token(int token) { return image_cell(token) || token == IMAGE_ID; }

inline size_t text_after_picture(const std::vector<int>& tokens) {
    return size_t(std::find_if(tokens.rbegin(), tokens.rend(), image_draft_token).base() - tokens.begin());
}

inline void cut_picture_draft(BlockDraft& block) {
    block.erase(std::find_if(block.begin(), block.end(), [](const BlockPosition& row) {
        return image_draft_token(row.token);
    }), block.end());
}

inline bool seed_draft_window(bool picture) { return !picture || vision_drafts(); }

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

// Dispatch consecutive picture and text spans, stopping on a short read.
template <class Read>
void read_vision_spans(const std::vector<int>& tokens, Read read) {
    for (size_t start = 0; start < tokens.size();) {
        const size_t end = vision_span_end(tokens, start, tokens.size());
        if (!read(start, end, image_cell(tokens[start]))) return;
        start = end;
    }
}

template <class Window>
size_t mark_picture_window(Window& window, const std::vector<int>& tokens) {
    const size_t rows = std::count_if(tokens.begin(), tokens.end(), image_cell);
    window.picture = rows != 0;
    return rows;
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
