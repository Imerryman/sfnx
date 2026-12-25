// The last stage's first card counts a window's kept words itself, and the draft behind the window begins from its count, without the host (FNX_DS41_CARD_DRAFT=1; ds41_card_count.cuh).
//
// What BatchDecoder::settle_rows (batch.cpp) does with a window's candidates, for streams without penalties whose drafts are fixed words, a block's or a lookup's: make_dist and draw (session.cpp) in double precision,
// with the same random numbers in the same order, drawn from a copy of each stream's generator. The host settles a window as ever, and only ITS words go out. Then it holds its requests to the card's: a draft that
// began from anything else is dropped, and made again if the stream goes on. So a wrong count costs time and never a word.
//
// Plain C++ and CUDA: the card's kernel and the host's test run the same function.
#pragma once
#include "cpu_mailbox.hpp"   // FNX_HD
#include "ds41_model.hpp"
#include "model.hpp"
#include <cmath>
namespace fnx::ds41 {
// (no initial values in here: a block of the kernel keeps these in its shared memory)
struct CardLane {          // a stream of the window
    int lane, pos;         // its number, and its first row's position
    int r0, rows;          // its rows in the window: the word it goes on from, then its drafts
    int top_k;             // 0: no cut
    float temperature, top_p, min_p, log_min_p;   // (the logarithm is the host's own)
};
struct CardCount {         // what the card needs of a window, page-locked and fetched with its other inputs
    int lanes, rows;
    int wrong;             // a lab's, for the first stream: CARD_WORD, another word; CARD_UNDER, one row fewer than stands; CARD_OVER, one more. Where there is no such row, another word
    CardLane lane[DS_LANES];
    int word[MAXT];        // each row's own word
    int given[MAXT];       // the word that will stand behind the row where a reply is given beforehand (given_replies.hpp); -1: it is picked
    double draw[MAXT];     // each stream's random numbers in the order in which settle_rows takes them, from its first row's place on: never more than it has rows
};
enum CardWrong : int { CARD_RIGHT = 0, CARD_WORD = 1, CARD_UNDER = 2, CARD_OVER = 3 };
struct RowSays {
    int keep;              // the draft behind this row stands
    int word;              // else the reply goes on with this one
};
constexpr int COUNT_CARDS = 4, COUNT_BEST = 64;
struct CardLists {         // each card's best words of the rows, best first, as top_tokens has them: equal ones by their number, but +0 before -0, which are equal: [row][each], in that card's memory
    const float* v[COUNT_CARDS] = {};
    const int* id[COUNT_CARDS] = {};
    int cards = 0;
    int each = 0;          // 64 where a stream draws its words, 1 where all take the best
};
// Row a of stream s, whose word, given and draw begin at the stream's first row. v, id: the row's n best words, the best first. p: room for n numbers, e2's own will do. e1[i] = exp(v[i] - v[0]) and
// e2[i] = exp(v[i] * inv - v[0] * inv), in double precision, with inv = 1.0 / temperature: only a stream that draws needs them (row_draws), and a card makes them side by side
FNX_HD bool row_draws(const CardLane& s, const int* given) { return s.temperature > 0.f && given[0] < 0; }
template <class V, class I, class E, class P>
FNX_HD RowSays card_row(const CardLane& s, const V& v, const I& id, int n, int a, const int* word, const int* given, const double* draw, const E& e1, const E& e2, P& p) {
    const bool more = a + 1 < s.rows;
    const int next = more ? word[a + 1] : -1;
    RowSays r{0, 0};
    if (given[0] >= 0) {   // (give_words)
        r.keep = more && given[a + 1] >= 0 && given[a] == next, r.word = given[a];
        return r;
    }
    if (!(s.temperature > 0.f)) {
        r.keep = more && id[0] == next, r.word = id[0];
        return r;
    }
    // make_dist
    const int k = s.top_k <= 0 || s.top_k > n ? n : s.top_k;
    int keep = k;
    if (s.top_p < 1.f) {
        double sum = 0.0, cum = 0.0;
        for (int i = 0; i < k; ++i) sum += e1[i];
        for (int i = 0; i < k; ++i) {
            cum += e1[i] / sum;
            if (cum >= (double) s.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0.f) {
        const float thresh = v[0] + s.log_min_p;
        for (int i = 1; i < keep; ++i)
            if (v[i] < thresh) {
                keep = i;
                break;
            }
    }
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) p[i] = e2[i], sum += p[i];
    int at = -1;   // the draft's place among them
    for (int i = 0; i < keep; ++i) {
        p[i] = p[i] / sum;
        if (at < 0 && more && id[i] == next) at = i;
    }
    double u = draw[a];
    double part = 1.0;
    if (more) {
        if (u < (at < 0 ? 0.0 : p[at])) {
            r.keep = 1, r.word = next;
            return r;
        }
        double rest = 0.0;   // max(0, p - q): the draft's own share goes, the others keep theirs
        for (int i = 0; i < keep; ++i)
            if (i != at) rest += p[i];
        if (rest > 1e-12) part = rest;
        else at = -1;
        u = draw[a + 1];
    } else at = -1;
    double cum = 0.0;
    r.word = id[keep - 1];
    for (int i = 0; i < keep; ++i) {
        const double q = i == at ? 0.0 : p[i];
        cum += part == 1.0 ? q : q / part;
        if (u < cum) {
            r.word = id[i];
            break;
        }
    }
    return r;
}
// A card puts +0 before -0, whatever their numbers; for the host's sort they are equal, and the lower number comes first. v, id: n words in order but for that
template <class V, class I>
FNX_HD void level_words(V& v, I& id, int n) {
    for (int i = 1; i < n; ++i)
        for (int j = i; j > 0 && v[j] == v[j - 1] && id[j] < id[j - 1]; --j) {
            const float x = v[j];
            const int w = id[j];
            v[j] = v[j - 1], id[j] = id[j - 1], v[j - 1] = x, id[j - 1] = w;
        }
}
// What stream s's rows say together: how many of its rows stand (its first one always does), and the word behind them
template <class Says>
FNX_HD int card_kept(const CardLane& s, const Says& says, int* word) {
    int a = 0;
    while (a + 1 < s.rows && says[s.r0 + a].keep) ++a;
    *word = says[s.r0 + a].word;
    return a + 1;
}
}  // namespace fnx::ds41
