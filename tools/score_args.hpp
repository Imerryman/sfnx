// What a run that scores a given text is asked for (fnx_run's mode logits, and logits= in lanes_decode), read whole or refused: a width that is no number must not become one.
#pragma once
#include "../src/env.hpp"
#include <stdexcept>
#include <string>

// rows a window: 1 to most, or 0 for 1, 2 .. most by turns
inline int score_rows(const std::string& s, int most) {
    long long n = 0;
    if (!fnx::parse_whole(s.c_str(), n) || n < 0 || n > most)
        throw std::runtime_error("windows of '" + s + "' rows: 1 to " + std::to_string(most) + ", or 0 for each of them by turns");
    return int(n);
}
// "last:N": the prompt's own last N tokens are what is scored. 0: s names a file
inline int score_last(const std::string& s) {
    if (s.compare(0, 5, "last:")) return 0;
    long long n = 0;
    if (!fnx::parse_whole(s.c_str() + 5, n) || n < 1 || n > 1000000) throw std::runtime_error("'" + s + "': last:N, a whole number of tokens from 1 on");
    return int(n);
}
