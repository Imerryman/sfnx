// lane_tables (src/lane_tables.hpp) without a card. A card here begins as one of a pipeline stage does, with its lanes and no room for anything else, and every
// address in the tables a window's kernels go by has to be one of the lanes' own or to lie in room that was made for it. Room that a caller is supposed to have made
// shows here: a compiler does not mind it, and on a card the kernels read from address zero.
#include "../src/lane_tables.hpp"
#include "../src/row_table.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

using namespace fnx;

namespace {

int fails = 0;
void check(bool ok, const std::string& what) {
    if (!ok && ++fails <= 20) std::printf("FAIL: %s\n", what.c_str());
}

constexpr int COLS = 3;   // as many as any model has (ds41's third: the lane's state on its card)
struct Lane {
    const int *ctl, *pt, *own;
    std::vector<float*> S, chist;
    float* ple_hist;
    std::vector<uint16_t*> ring;
};
void lane_row_extra(const int** rows, int r, const Lane& l) { rows[2 * MAXT + r] = l.own; }
struct Card {
    std::vector<Lane> lanes;
    int* row_pos = nullptr;
    std::vector<const int**> lane_rows = std::vector<const int**>(2, nullptr), seg_ctl = lane_rows;
    std::vector<float**> lane_gdn = std::vector<float**>(2, nullptr);
    std::vector<int*> seg_row0 = std::vector<int*>(2, nullptr);
};
struct Rows {   // row_segs' (engine_common.cu), for these counts
    std::vector<int> r0, order, row_lane;
};

struct Room {
    std::map<uintptr_t, size_t> made;   // address: bytes
    std::vector<std::unique_ptr<char[]>> held;
    template <class T> void make(T*& p, size_t n) {
        if (p) return;
        held.emplace_back(new char[n * sizeof(T)]());
        p = reinterpret_cast<T*>(held.back().get());
        made[(uintptr_t) p] = n * sizeof(T);
    }
    bool has(const void* p, size_t bytes) const {
        auto it = made.upper_bound((uintptr_t) p);
        if (it == made.begin()) return false;
        --it;
        return (uintptr_t) p + bytes <= it->first + it->second;
    }
    template <class T> void put(T* to, const std::vector<T>& from, const char* what) {
        const bool fits = has(to, from.size() * sizeof(T));
        check(fits, std::string(what) + ": copied to where no room was made");
        if (fits) std::memcpy(to, from.data(), from.size() * sizeof(T));
    }
};

// the tables as the kernels of a window of T rows go by them
void look(const Card& b, const Room& room, bool step, size_t gi, const std::vector<int>& lanes, const Rows& sg, int T, const std::string& at) {
    for (const void* p : {(const void*) b.lane_rows[gi], (const void*) b.lane_gdn[gi]}) check(p, at + ": a table was not made");
    if (!step) check(b.seg_ctl[gi] && b.seg_row0[gi], at + ": a segment table was not made");
    if (fails) return;
    if (!step) check(room.has(b.row_pos, (size_t) MAXT * sizeof(int)), at + ": no room for the rows' positions, which every window writes there");
    for (int r = 0; r < MAXT; ++r) {
        const int *pos = b.lane_rows[gi][r], *pt = b.lane_rows[gi][MAXT + r], *own = b.lane_rows[gi][2 * MAXT + r];
        const std::string row = at + ", row " + std::to_string(r);
        if (r >= T) {
            check(!pos && !pt && !own, row + ": past the window, and not empty");
            continue;
        }
        const Lane& L = b.lanes[(size_t) lanes[(size_t) (step ? r : sg.row_lane[(size_t) r])]];
        check(step ? pos == L.ctl : pos == b.row_pos + r && room.has(pos, sizeof(int)), row + ": its position is read where nothing is");
        check(pt == L.pt && own == L.own, row + ": another lane's pages or state");
    }
    for (int s = 0; s < (int) lanes.size(); ++s) {
        const int i = step ? s : sg.order[(size_t) s];
        const Lane& L = b.lanes[(size_t) lanes[(size_t) i]];
        for (int l = 0; l < NL; ++l)
            check(b.lane_gdn[gi][l * MAXT + s] == L.S[(size_t) l] && b.lane_gdn[gi][(NL + l) * MAXT + s] == L.chist[(size_t) l],
                  at + ", segment " + std::to_string(s) + ", layer " + std::to_string(l) + ": another lane's recurrent state");
        if (!step) check(b.seg_ctl[gi][s] == L.ctl && b.seg_row0[gi][s] == sg.r0[(size_t) i], at + ", segment " + std::to_string(s) + ": another lane's");
    }
}

// row_table's (FNX_GRAPH_BY_ROWS): every row by its lane's position, pages and keys, every segment by its lane's state, and nothing behind the window's last ones, where
// the kernels of a graph made for more lanes look too
void look(const Card& b, const RowTable& t, const std::vector<int>& lanes, const std::vector<int>& counts, const std::string& at) {
    int r = 0;
    for (int s = 0; s < MAXT; ++s) {
        const std::string seg = at + ", segment " + std::to_string(s);
        if (s >= (int) lanes.size()) {
            bool empty = !t.count[s] && !t.row0[s] && !t.ctl[s] && !t.ple[s];
            for (int l = 0; l < NL; ++l) empty = empty && !t.S[l][s] && !t.hist[l][s];
            check(empty, seg + ": past the window, and not empty");
            continue;
        }
        const Lane& L = b.lanes[(size_t) lanes[(size_t) s]];
        check(t.row0[s] == r && t.count[s] == counts[(size_t) s], seg + ": rows " + std::to_string(t.row0[s]) + " and " + std::to_string(t.count[s]) + " more");
        check(t.ctl[s] == L.ctl && t.ple[s] == L.ple_hist, seg + ": another lane's position or history");
        for (int l = 0; l < NL; ++l) check(t.S[l][s] == L.S[(size_t) l] && t.hist[l][s] == L.chist[(size_t) l], seg + ", layer " + std::to_string(l) + ": another lane's recurrent state");
        for (int k = 0; k < counts[(size_t) s]; ++k, ++r) {
            bool same = t.pos[r] == b.row_pos + r && t.pt[r] == L.pt;
            for (int l = 0; l < NL; ++l) same = same && t.ring[l][r] == L.ring[(size_t) l];
            check(same, seg + ", row " + std::to_string(r) + ": another lane's pages or keys, or its position from elsewhere");
        }
    }
    for (; r < MAXT; ++r) {
        bool empty = !t.pos[r] && !t.pt[r];
        for (int l = 0; l < NL; ++l) empty = empty && !t.ring[l][r];
        check(empty, at + ", row " + std::to_string(r) + ": past the window, and not empty");
    }
}

}  // namespace

int main() {
    std::mt19937 rng(1);
    std::vector<int> words(1 << 16);
    std::vector<float> values(1 << 16);
    size_t w = 0, v = 0;
    int windows = 0;
    RowTable table{};
    for (const auto& [lanes, counts] : std::vector<std::pair<std::vector<int>, std::vector<int>>>{{{}, {}}, {{0}, {}}, {{0}, {0}}, {{0}, {MAXT + 1}}, {{0, 0}, {MAXT, 1}}}) {
        Card b;
        b.lanes.push_back({&words[0], &words[2], &words[100], std::vector<float*>(NL), std::vector<float*>(NL), nullptr, std::vector<uint16_t*>(NL)});
        bool refused = false;
        try {
            row_table(table, b, lanes, counts);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        check(refused, "row_table: " + std::to_string(lanes.size()) + " lanes and " + std::to_string(counts.size()) + " row counts that make no window, taken");
    }
    {   // a row count's graph is found by its lanes' number and the experts' place, and never by a set of lanes (those keys begin with a lane, 0 or more)
        std::vector<std::vector<int>> keys;
        for (int lanes = 1; lanes <= MAXT; ++lanes)
            for (const int cached : {0, 1}) keys.push_back(row_graph_key(lanes, cached));
        std::sort(keys.begin(), keys.end());
        check(std::adjacent_find(keys.begin(), keys.end()) == keys.end() && keys.back()[0] < 0, "row_graph_key: two graphs under one key, or one that a set of lanes could have");
    }
    for (int card = 0; card < 200; ++card) {
        Card b;
        Room room;
        w = v = 0;
        for (int i = 0; i < 6; ++i) {
            Lane L{&words[w], &words[w + 2], &words[w + 100], {}, {}, &values[v++], {}};
            w += 200;
            for (int l = 0; l < NL; ++l) L.ring.push_back(l % 4 == 3 ? reinterpret_cast<uint16_t*>(&values[v++]) : nullptr);
            for (int l = 0; l < NL; ++l) L.S.push_back(l % 4 == 3 ? nullptr : &values[v++]), L.chist.push_back(l % 4 == 3 ? nullptr : &values[v++]);   // (an attention layer has none)
            b.lanes.push_back(L);
        }
        for (int n = 0; n < 6; ++n, ++windows) {   // the first window of a card is a step's or verify_rows', and in either graph's place
            const bool step = rng() % 2;
            const size_t gi = rng() % 2;
            std::vector<int> lanes{0, 1, 2, 3, 4, 5};
            std::shuffle(lanes.begin(), lanes.end(), rng);
            lanes.resize(1 + rng() % lanes.size());
            std::vector<int> counts(lanes.size(), 1);
            for (int more = step ? 0 : (int) (rng() % (size_t) (MAXT - (int) lanes.size() + 1)); more > 0; --more) ++counts[rng() % counts.size()];
            Rows sg;
            int T = 0;
            for (int i = 0; i < (int) counts.size(); ++i) {
                sg.r0.push_back(T), sg.order.push_back(i), T += counts[(size_t) i];
                sg.row_lane.insert(sg.row_lane.end(), (size_t) counts[(size_t) i], i);
            }
            std::stable_sort(sg.order.begin(), sg.order.end(), [&](int x, int y) { return counts[(size_t) x] < counts[(size_t) y]; });
            const Card before = b;
            lane_tables(b, step, gi, lanes, sg, T, COLS, room);
            const std::string at = std::string(step ? "step" : "verify_rows") + " " + std::to_string(n) + " of card " + std::to_string(card);
            look(b, room, step, gi, lanes, sg, T, at);
            check(!before.row_pos || b.row_pos == before.row_pos, at + ": the rows' positions moved, and the graphs made before know the old place");
            check(!before.lane_rows[gi] || b.lane_rows[gi] == before.lane_rows[gi], at + ": a table moved that a graph knows by its address");
            row_table(table, b, lanes, counts);   // (over what the window before left there)
            look(b, table, lanes, counts, "row_table " + std::to_string(n) + " of card " + std::to_string(card));
        }
    }
    if (fails) {
        std::printf("lane_tables_test: %d failures\n", fails);
        return 1;
    }
    std::printf("lane_tables_test: ok (%d windows on 200 cards that began with nothing but their lanes)\n", windows);
}
