// What the lab's `turns=` run (tools/fnx_run.cpp) is asked to read, and the table it writes for serve/ds41/read_gate.py. tools/ds41_contract_test.cpp.
#pragma once

#include <algorithm>
#include <cstdio>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The list of reads: a line `held read` each, how many tokens a lane holds before it and how many it reads to. The first is what comes before the turns, `0 N`. Refused
// here, and not found out when a run has measured nothing: a list without a turn, one that does not fit the text, and, where the answers are to be held to the text, a
// read with nothing behind it.
struct TurnsCuts {
    std::vector<std::pair<int, int>> reads;   // the first read, then a turn's each
    std::vector<int> behind;                  // [turn from 0]: of the tokens forced behind its read so many have one after them in the text, to hold the answer to
};

// An arm that has experts change places first goes over so many tokens of other text, from here on: what the turn holds, but for its last 17 tokens
constexpr int TURNS_MOVED = 83;   // (sixteen windows of five, three of one)
inline int turns_moved_from(size_t turn, int held) { return int((1000 + 500 * turn) % size_t(std::max(1, held - 100))); }

// Where the windows before a turn are too few for the experts under way to arrive, so many of one token follow, as far as the text goes: they are taken back
inline int turns_settling(size_t tokens, int held) { return int(std::min<long long>(3, (long long) tokens - held)); }

// tokens: the text's. forced: how many are to go through windows behind each read. judged: their answers are held to the text (FNX_TURNS_TABLE). moved: an arm is
// one of those above
inline TurnsCuts turns_cuts(std::istream& in, size_t tokens, int forced, bool judged, bool moved = false) {
    TurnsCuts c;
    const auto no = [&](const std::string& why) { return std::runtime_error("turns: read " + std::to_string(c.reads.size() + 1) + " of the cuts: " + why); };
    long long at = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        long long held, read;
        std::string more;
        std::istringstream two(line);
        if (!(two >> held >> read) || two >> more) throw no("not two numbers: '" + line + "'");
        const bool again = c.reads.size() > 1 && held == c.reads.back().first;   // (from the very place where the one above began)
        if (c.reads.empty() ? held != 0 : held < at && !again) throw no(c.reads.empty() ? "the first begins at 0" : "it begins before the one above has ended");
        if (read <= held || read >= (long long) tokens) throw no("reads to " + std::to_string(read) + " of " + std::to_string(tokens) + " tokens");
        if (!c.reads.empty()) {
            const long long after = (long long) tokens - 1 - read;
            if (judged && after < 1) throw no("the text ends where it does, there is nothing to hold an answer to");
            if (moved && held < TURNS_MOVED) throw no("an arm that moves experts reads " + std::to_string(TURNS_MOVED) + " tokens before it, and there are " + std::to_string(held));
            c.behind.push_back(int(std::min<long long>(forced, after)));
        }
        c.reads.push_back({int(held), int(read)}), at = read + 1;
    }
    if (in.bad()) throw no("the list cannot be read");
    if (c.reads.size() < 2) throw no(c.reads.empty() ? "there is none" : "a turn behind the first read is missing");
    return c;
}

// The table: what was read, its arms, how many tokens behind each read are to come, a line for each of these and each arm and repeat. Behind the last it writes "# end"
// itself: without that line a run has not got to its end, and nobody may judge it.
class TurnsTable {
    std::FILE* f_;
    long left_;   // lines to come
    void end_() {
        if (!left_) std::fputs("# end\n", f_);
    }

public:
    struct Row {
        size_t turn;           // from 1
        int rows, held;        // read, and held before that
        int token;             // behind the read, from 0
        size_t arm;
        int rep;
        double cost, entropy;  // of the text's next token, of the answer (nat)
        long top;              // the answer's first choice
        double lead;           // over its second (nat)
        std::vector<double> kl;   // [arm]: KL(that arm's answer | this one)
    };
    TurnsTable(std::FILE* f, const std::string& what, const std::vector<std::string>& arms, const std::vector<int>& behind, int reps) : f_(f), left_(0) {
        std::fprintf(f_, "# %s: turn, rows read, tokens held, token behind them, arm, repeat, what the text's next token costs (nat), entropy, first choice, its lead over the second (nat), KL to it from "
                     "every arm\n", what.c_str());
        for (size_t i = 0; i < arms.size(); ++i) std::fprintf(f_, "# arm %zu %s\n", i, arms[i].c_str());
        std::fprintf(f_, "# reads");
        for (int tokens : behind) std::fprintf(f_, " %d", tokens), left_ += long(tokens) * long(arms.size()) * reps;
        std::fprintf(f_, "\n");
        end_();
        std::fflush(f_);
    }
    void row(const Row& r) {
        if (left_ <= 0) throw std::logic_error("turns: a line more in the table than it was to have");
        std::fprintf(f_, "%zu %d %d %d %zu %d %.6f %.4f %ld %.4f", r.turn, r.rows, r.held, r.token, r.arm, r.rep, r.cost, r.entropy, r.top, r.lead);
        for (double d : r.kl) std::fprintf(f_, " %.4e", d);
        std::fprintf(f_, "\n");
        --left_;
        end_();
    }
    bool flush() { return !std::fflush(f_) && !std::ferror(f_); }
    bool whole() { return flush() && !left_; }   // every line is there, and the disk took them
};
