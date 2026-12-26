// Which hyper-connection matrices of a model file FNX_HC_SHARE cannot take: the read the cards share is of Q8_0 ones, and a 16-bit GGUF's have the plain read alone
// (hc_read). Asked before any card loads, for the read itself would only say so at the first request.
#pragma once
#include "gguf.hpp"

#include <cstdlib>
#include <string>

namespace fnx {

// the first of them and its type, "" if there is none. Of the `layers` and the head: the draft layer's are another file's, held as Q8_0 or refused there. (The norms, and
// inject rows that are a tensor of their own, both reads take alike)
inline std::string hc_not_q8(const Gguf& g, int layers) {
    for (const auto& [name, t] : g.tensors()) {
        std::string role = name;
        if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            if (dot == std::string::npos || std::atoi(name.c_str() + 4) >= layers) continue;
            role = name.substr(dot + 1);
        }
        for (const char* r : {"hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_up.weight",
                              "hc_ffn_down_inject.weight", "output_hc_down.weight", "output_hc_up.weight"})
            if (role == r && t.type != T_Q8_0) return name + " is " + type_name(t.type);
    }
    return "";
}

}  // namespace fnx
