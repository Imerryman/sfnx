#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fnx::ds41 {

inline bool engram_index_path(std::string_view path) {
    constexpr std::string_view suffix = ".safetensors.index.json";
    return path.size() >= suffix.size() && path.substr(path.size() - suffix.size()) == suffix;
}

struct EngramSource {
    std::string index;
    std::vector<std::string> donors;
};

inline EngramSource engram_source(std::string_view text) {
    if (text.empty()) throw std::runtime_error("ds41: FNX_DS41_ENGRAM needs an index or GGUF donors");
    EngramSource source;
    auto remaining = text;
    // Keep accepting a trailing comma on a GGUF donor list.
    while (!remaining.empty()) {
        const auto comma = remaining.find(',');
        const auto file = remaining.substr(0, comma);
        if (file.empty()) throw std::runtime_error("ds41: empty path in FNX_DS41_ENGRAM");
        source.donors.emplace_back(file);
        if (comma == std::string_view::npos) break;
        remaining.remove_prefix(comma + 1);
    }
    if (std::any_of(source.donors.begin(), source.donors.end(), engram_index_path)) {
        if (source.donors.size() != 1 || source.donors.front() != text)
            throw std::runtime_error("ds41: FNX_DS41_ENGRAM takes one .safetensors.index.json path or a list of GGUF donors");
        return {std::string(text), {}};
    }
    return source;
}

}  // namespace fnx::ds41
