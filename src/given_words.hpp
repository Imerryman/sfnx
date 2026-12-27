#pragma once
#include <cstddef>
#include <vector>

namespace fnx {
// Replace the picked tokens with recorded ones while the drafted prefix agrees.
inline int give_words(const std::vector<int>& words, size_t at, const int* rows, int n, std::vector<int>& picks) {
    int kept = 0;
    while (kept < n && at + size_t(kept) < words.size() && (!kept || rows[kept] == picks[size_t(kept - 1)])) {
        picks[size_t(kept)] = words[at + size_t(kept)];
        ++kept;
    }
    return kept;
}
}
