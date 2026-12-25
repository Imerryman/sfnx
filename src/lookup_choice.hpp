// Lookup or drafter, stream by stream, when both have words on offer (batch.cpp, a block source's lanes). Without a setting: the latest place with the same three words, its odds by position alone, and
// the source that expects more words. Two settings change what a lookup finds and what its first word is trusted with; no more rows are offered than before, and the planner stays as it is.
//
//   FNX_LOOKUP_AGREE=1     the longest match. Its first word's odds go by its length: a table's, and from the 20th try on what the stream has seen of that class (3-4, 5-8, 9 and more words). If the
//                          drafter begins with the same word, the larger of the two chances counts; if with another one that it gives 0.7 or more, the drafter is taken, unless 9 words or more agree
//   FNX_LOOKUP_SUPPORT=1   of the 64 last places the longest match, 32 words at most, of equal ones the one whose next word most of them have. Two kinds of match have first-word counts of their own:
//                          a doubtful one, 3 to 5 words where the places or the drafter say another word, which offers one word until it has stood in more than 55 of 100; and a sure one, 8 words or more
//                          and nobody says another
// Both: the second one's search and its two kinds, and the first one's odds and comparison for the rest.
#pragma once

#include <algorithm>
#include <array>

#include "lookup_index.hpp"

namespace fnx {

struct LookupRules {
    bool agree = false, support = false;
    bool on() const { return agree || support; }
};

// How often the first word behind the longest match came true, by the match's length: 55,000 windows of four coding agents, 1,970 replies, 24 December 2026
inline double lookup_stands(int len) {
    return len < 4 ? 0.46 : len < 5 ? 0.58 : len < 6 ? 0.69 : len < 9 ? 0.76 : len < 12 ? 0.81 : len < 16 ? 0.875 : len < 48 ? 0.92 : 0.97;
}

// What a stream has seen of its lookups' first words. A reply begins anew.
struct LookupOdds {
    enum Kind { plain, doubtful, sure };
    struct Pick {   // what one lookup is taken for; it is kept until its first word has been checked
        int cls = -1;
        Kind kind = plain;
    };
    static constexpr int OWN = 20;          // tries of a class before its own average counts
    static constexpr double DECAY = 0.99;   // of the two kinds' counts
    std::array<int, 3> tried{}, stood{};
    double doubt_tried = 8, doubt_stood = 3, sure_tried = 8, sure_stood = 7;

    static int cls(int len) { return len < 5 ? 0 : len < 9 ? 1 : 2; }
    double own(int len) const { const size_t c = size_t(cls(len)); return tried[c] >= OWN ? double(stood[c]) / tried[c] : lookup_stands(len); }

    void learn(const Pick& p, bool ok) {
        if (p.cls >= 0) ++tried[size_t(p.cls)], stood[size_t(p.cls)] += ok;
        if (p.kind == doubtful) doubt_tried = doubt_tried * DECAY + 1, doubt_stood = doubt_stood * DECAY + ok;
        if (p.kind == sure) sure_tried = sure_tried * DECAY + 1, sure_stood = sure_stood * DECAY + ok;
    }
};

struct LookupView {
    LookupOdds::Pick pick;
    double first = -1;     // the chance of its first word; -1: as the counts by position have it
    int most = 1 << 30;    // so many words at most
    bool drafter = false;  // the drafter is taken, whatever is expected of either
};

// What to make of a match whose first word is `word`, beside a drafter that says `says` with chance `chance` (-1: it has nothing). pooled: that word's chance by the counts by position.
inline LookupView view_lookup(const LookupRules& on, const LookupOdds& odds, const LookupMatch& m, int word, int says, double chance, double pooled) {
    LookupView v;
    if (!m.len || !on.on()) return v;
    const bool other = says >= 0 && says != word;
    if (on.support) {
        const bool split = m.votes < m.of;
        if (m.len <= 5 && (split || other)) {
            v.pick.kind = LookupOdds::doubtful;
            v.first = odds.doubt_stood / odds.doubt_tried;
            if (v.first <= 0.55) v.most = 1;
        } else if (m.len >= 8 && !split && !other) {
            v.pick.kind = LookupOdds::sure;
            v.first = odds.sure_stood / odds.sure_tried;
        }
    }
    if (on.agree) {
        v.pick.cls = LookupOdds::cls(m.len);
        if (v.first < 0) v.first = odds.own(m.len);
        if (says >= 0 && !other) v.first = std::max(v.first < 0 ? pooled : v.first, chance);
        if (other && chance >= double(0.7f) && m.len < 9) v.drafter = true;   // (a float, as the drafter gives it)
    }
    return v;
}

}  // namespace fnx
