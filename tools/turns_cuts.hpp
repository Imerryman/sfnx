// The reads of the lab's `turns=` run (tools/fnx_run.cpp): a line `held read` each, how many tokens a lane holds before it and how many it reads to. The first is what comes before
// the turns, `0 N`. Refused here, and not found out when a run has measured nothing: a list without a turn, one that does not fit the text, and, where the answers are to be held
// to the text, a read with nothing behind it. tools/ds41_contract_test.cpp.
#pragma once

#include <algorithm>
#include <istream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct TurnsCuts {
    std::vector<std::pair<int, int>> reads;   // the first read, then a turn's each
    std::vector<int> behind;                  // [turn from 0]: of the tokens forced behind its read so many have one after them in the text, to hold the answer to
};

// tokens: the text's. forced: how many are to go through windows behind each read. judged: their answers are held to the text (FNX_TURNS_TABLE)
inline TurnsCuts turns_cuts(std::istream& in, size_t tokens, int forced, bool judged) {
    TurnsCuts c;
    const auto no = [&](const std::string& why) { return std::runtime_error("turns: line " + std::to_string(c.reads.size() + 1) + " of the cuts: " + why); };
    long long held, read, at = 0;
    while (in >> held) {
        if (!(in >> read)) throw no("not two numbers");
        if (c.reads.empty() ? held != 0 : held < at) throw no(c.reads.empty() ? "the first read begins at 0" : "it begins before the read above has ended");
        if (read <= held || read >= (long long) tokens) throw no("reads to " + std::to_string(read) + " of " + std::to_string(tokens) + " tokens");
        if (!c.reads.empty()) {
            const long long after = (long long) tokens - 1 - read;
            if (judged && after < 1) throw no("the text ends where it does, there is nothing to hold an answer to");
            c.behind.push_back(int(std::min<long long>(forced, after)));
        }
        c.reads.push_back({int(held), int(read)}), at = read + 1;
    }
    if (!in.eof()) throw no("not two numbers");
    if (c.reads.size() < 2) throw no(c.reads.empty() ? "there is none" : "a turn behind the first read is missing");
    return c;
}
