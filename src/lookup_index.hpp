// Where in a lane's own text its last three words stood before, and which of those places agrees with it farthest back. lookup_drafts (session.cpp) takes the latest place and walks back through the
// whole text to find it, up to 200,000 words where there is none. Here every word knows the last place before it that ends with the same three, so a search looks at those places only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fnx {

// The place whose words are to be offered. at: the first of them. len: how many words agree before it, 3 or more; 0: there is no such place. Of the `of` places that agree as far, `votes` go on with
// the word that stands at `at`.
struct LookupMatch {
    int at = 0, len = 0, votes = 0, of = 0;
};

class LookupIndex {
public:
    static constexpr int N = 3, LEAST = 3;   // LEAST: the fewest words a lookup offers, where there are as many (session.cpp LOOKUP_MIN)

    // The text is another one from here on: `now` instead of `was`, which was followed to its end or not. What they have in common stays, as with the next turn of a conversation.
    void begin(const std::vector<int>& was, const std::vector<int>& now) {
        const size_t most = std::min({was.size(), now.size(), before_.size()});
        const size_t same = size_t(std::mismatch(was.begin(), was.begin() + long(most), now.begin()).first - was.begin());
        while (before_.size() > same) {   // the last place first, so each head is what it was before that one came
            const int e = int(before_.size()) - 1;
            if (e + 1 >= N) last_[hash(was, e)] = before_[size_t(e)];
            before_.pop_back();
        }
        follow(now);
    }
    // the words that have come since; the ones before are as they were
    void follow(const std::vector<int>& text) {
        if (text.size() < before_.size()) throw std::logic_error("lookup index: the text has become shorter");
        if (last_.empty()) last_.assign(size_t(1) << BITS, -1);
        if (before_.empty()) before_.reserve(text.size() + 4096);   // (once: at every window it would be a copy of the whole index)
        for (int e = int(before_.size()); e < int(text.size()); ++e) {
            if (e + 1 < N) { before_.push_back(-1); continue; }
            int& last = last_[hash(text, e)];
            before_.push_back(std::exchange(last, e));
        }
    }
    size_t size() const { return before_.size(); }

    // Of the last `places` places where the text's last three words stood before, the one that agrees farthest back, `most` words at most; of equal ones the latest, or with `vote` the latest of those
    // that go on with the word most of them have. A word from `images` on is no word to go on with.
    LookupMatch find(const std::vector<int>& text, int places, int most, bool vote, int images) const {
        LookupMatch best;
        const int end = int(text.size()) - 1;
        if (text.size() != before_.size()) throw std::logic_error("lookup index: words of the text that it has not seen");
        if (end < N) return best;
        const int* t = text.data();
        std::vector<LookupMatch> says;   // one a word: its latest place and how many have it
        int steps = STEPS;
        for (int e = before_[size_t(end)]; e >= N - 1 && places > 0 && steps > 0; e = before_[size_t(e)], --steps) {
            if (t[e] != t[end] || t[e - 1] != t[end - 1] || t[e - 2] != t[end - 2]) continue;   // (another three with the same hash)
            --places;
            if (t[e + 1] >= images) continue;
            int m = N;
            while (m < most && m <= e && t[e - m] == t[end - m]) ++m;
            if (m < best.len) continue;
            if (m > best.len) {
                best = {e + 1, m, 1, 1};
                says.clear();
                if (vote) says.push_back(best);
                else if (m == most) break;   // (none agrees farther, and the later one goes first)
                continue;
            }
            ++best.of;
            if (!vote) { best.votes += t[e + 1] == t[best.at]; continue; }
            const auto it = std::find_if(says.begin(), says.end(), [&](const LookupMatch& s) { return t[s.at] == t[e + 1]; });
            if (it == says.end()) says.push_back({e + 1, m, 1, 1});
            else ++it->votes;
        }
        if (vote && !says.empty()) {
            const int of = best.of;
            best = *std::max_element(says.begin(), says.end(), [](const LookupMatch& a, const LookupMatch& b) { return a.votes < b.votes; });   // (of equal ones the first, whose place is the latest)
            best.of = of;
        }
        return best;
    }

private:
    static constexpr int BITS = 16, STEPS = 4096;
    std::vector<int> last_, before_;   // the last place of each hash; for each word the place before it with its hash
    static size_t hash(const std::vector<int>& t, int e) {
        uint64_t h = uint32_t(t[size_t(e)]);
        h = h * 0x9E3779B97F4A7C15ull + uint32_t(t[size_t(e) - 1]);
        h = h * 0x9E3779B97F4A7C15ull + uint32_t(t[size_t(e) - 2]);
        h *= 0x9E3779B97F4A7C15ull;
        return size_t(h >> (64 - BITS));
    }
};

// The words to offer: as many as lookup_drafts offers for a match of that length, up to the first image.
inline std::vector<int> lookup_words(const std::vector<int>& text, const LookupMatch& m, int lk, int images) {
    std::vector<int> r;
    if (m.len) r.assign(text.begin() + m.at, text.begin() + long(std::min(text.size(), size_t(m.at) + size_t(std::min(lk, std::max(LookupIndex::LEAST, m.len))))));
    r.erase(std::find_if(r.begin(), r.end(), [&](int t) { return t >= images; }), r.end());
    return r;
}

}  // namespace fnx
