// Where the read of a prompt stops on its way, for what a conversation cache keeps of it (Session::read). One plan, asked before a lane is chosen
// and again for the read itself. Host arithmetic: tools/batch_plan_test.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace fnx {

constexpr size_t ROOT_MIN = 1024;   // a first message (system prompt and tools) this long is parked on its own
// a parked first message carries checkpoints this far apart inside it: a prompt whose first message changes near its
// end (pi's system prompt ends with the AGENTS.md files) starts from the last one before the change
constexpr size_t ROOT_STEP = 4096;
// A bulk read (FNX_DS41_BULK_ROWS) pays for every stop with its last 2,414 rows through every layer: half as many, none near the message's end.
// And a stop a few tokens on costs a window of its own (40 ms of a turn's 650), when the state the lane holds already is as good.
constexpr size_t STOP_NEAR = 32;
// FNX_SHARED_CHECKPOINT=1: a prompt that begins like a conversation the cache holds, for so many tokens more than it can start from, stops where the
// two part, less a few that may agree by chance, if that is within the first user's text: agents of one project find its instructions there, far behind
// the system message's end. (Farther on it is a conversation whose reply came back changed, and nobody else will begin like it.) That beginning is parked
// on its own unless it is longer than SHARED_MOST: such a copy would push others out, and the conversation's own checkpoint has to do.
constexpr size_t SHARED_MIN = 1024, SHARED_BACK = 16, SHARED_MOST = 65536;

struct StopRules {
    int turn = 0;               // the token before a user's text
    int answer = 0;             // the one before a reply, where it is another (0: it is not)
    int system[2][2] = {};      // the two tokens a system or developer message opens a prompt with: what other conversations share. A first user
                                // message stays with its conversation (copying it on its own cost 2 s of a 114k read)
    bool inside = false;        // the first message is parked by a read that starts inside it, too
    bool bulk = false;          // reads go in bulk
    bool at_end = false;        // FNX_PROMPT_CHECKPOINT: the lane's state is kept where every read ends (Session::read)
    bool here = false;          // the read goes on from a place whose state nobody holds, as where one was stopped: what belongs to it counts as well
    std::vector<size_t> shared; // FNX_SHARED_CHECKPOINT: how many of its tokens each conversation of the cache begins with
};
struct Stops {
    std::vector<size_t> at;     // ascending, the read's end last
    size_t root = 0;            // of these, where the first message ends that is to be parked as a conversation of its own (0: none is)
    size_t shared = 0;          // and where what it has in common with another conversation ends (0: no stop for that)
};
// the last user's turn that begins at token at + 1 or later and before `body`; 0: none
inline size_t last_turn(const std::vector<int>& prompt, int turn, size_t at, size_t body) {
    for (size_t i = body; i-- > at + 1;)
        if (prompt[i] == turn) return i;
    return 0;
}
// A read from `at` to the prompt's last token but one: at its last message boundary and at `keep` for a checkpoint each, and at its first
// message's end. unfinished: the lane's last read was stopped on its way to there (Engine::read_to; 0: it was not), and it is good for nothing
// before it has come that far: no stop comes earlier.
inline Stops read_stops(const std::vector<int>& prompt, size_t at, int keep, int unfinished, bool caching, const StopRules& r) {
    const size_t body = prompt.size() - 1;
    Stops s;
    const auto ahead = [&](size_t x, size_t near = 0) { return x > at + near || (r.here && x == at); };
    if (caching) {
        // With the state kept at every read's end, a client that sends its last message changed goes on from the end of the prompt before: that
        // message and one reply again. A bulk read then need not stop at the message for it, which costs it many cold experts a second time.
        if (const size_t i = last_turn(prompt, r.turn, r.here ? at - 1 : at, body); i && ahead(i, r.bulk ? STOP_NEAR : 0) && !(r.bulk && r.at_end)) s.at.push_back(i);
        if (keep > 0 && ahead((size_t) keep) && (size_t) keep < body) s.at.push_back((size_t) keep);
        const bool system = body > 1 && std::any_of(std::begin(r.system), std::end(r.system), [&](const int (&t)[2]) { return prompt[0] == t[0] && prompt[1] == t[1]; });
        if (system && (at == 0 || r.inside)) {
            const size_t end = size_t(std::find(prompt.begin() + 1, prompt.begin() + long(body), r.turn) - prompt.begin());
            if (end < body && end >= ROOT_MIN && ahead(end) && end >= (size_t) unfinished) {
                s.root = end;
                s.at.push_back(end);
                const size_t step = r.bulk ? 2 * ROOT_STEP : ROOT_STEP, clear = r.bulk ? ROOT_STEP : 1;
                for (size_t k = step; k + clear <= end; k += step)
                    if (ahead(k)) s.at.push_back(k);
            }
        }
        const auto mark = [&](size_t i) {
            while (i < body && prompt[i] != r.turn && (!r.answer || prompt[i] != r.answer)) ++i;
            return i;
        };
        // the longest of them that parts before anybody has answered (one that goes on into the reply does not hide it)
        size_t parts = 0;
        if (!r.shared.empty()) {
            const size_t answered = mark(mark(1) + 1);
            for (const size_t x : r.shared)
                if (x < body && x <= answered) parts = std::max(parts, x);
        }
        if (parts > SHARED_BACK) {
            const size_t end = parts - SHARED_BACK;
            size_t from = at;   // what the next one could start from without it
            for (size_t x : s.at)
                if (x <= end) from = std::max(from, x);
            if (end >= from + SHARED_MIN && end >= (size_t) unfinished) s.at.push_back(s.shared = end);
        }
        s.at.erase(std::remove_if(s.at.begin(), s.at.end(), [&](size_t x) { return x < (size_t) unfinished; }), s.at.end());
    }
    std::sort(s.at.begin(), s.at.end());
    s.at.erase(std::unique(s.at.begin(), s.at.end()), s.at.end());
    s.at.push_back(body);
    return s;
}

}  // namespace fnx
