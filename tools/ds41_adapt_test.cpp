// Residency (src/ds41_adapt.*) without a card or a model: the two layouts' conversions against a scalar reference, then
// swaps under one and two windows in flight, with "cards" in host memory. What a window was launched with must hold the
// right bytes until it settles, whatever the copies' timing, and that timing must not change which window a flip precedes.
#include "../src/ds41_adapt.hpp"
#include "../src/gguf_layout.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace fnx;
using namespace fnx::ds41;

constexpr size_t MX = 17;
constexpr int card_count = FNX_NCARD, spares = 3;
constexpr int hot = 3, cold = 3, live = hot + cold;   // experts 0 .. live - 1 of a test layer exist; no other is ever picked
const std::vector<int> layers = card_count > 4 ? std::vector<int>{1, 2, 26, 29, 31} : std::vector<int>{1, 2, 26};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

const Plan& test_plan() {
    static const Plan p = [] {
        const std::string dir = std::string(FNX_DIR) + "/data/ds41-layout/";
        const auto main = read_layout(dir + "unsloth-UD-Q4_K_XL.txt");
        const auto engram = read_layout(dir + "maya-engram-Q6_K.txt");
        const auto draft = read_layout(dir + "dspark-BF16.txt");
        const auto base = plan(main, &engram, &draft, stages_for(card_count, L0_DEFAULT),
                               card_count == 8 ? example_eight_cards() : std::vector<Card>{});
        return load_plan(base, main, 4096, 6, {}, card_count == 8 ? 0 : card_count == 6 ? 5 : 1, 72 << 20).model;
    }();
    return p;
}

// A block of expert e's matrix m as the GGUF has it, its scale first (gate, up: row of FF, block of N / 32; down: row of N,
// block of FF / 32): 17 bytes that differ from every other block's.
using Block = std::array<uint8_t, 24>;
Block mx_block(int l, int e, int m, int row, int block) {
    uint64_t h = ((uint64_t(l) * NEXP + e) * 3 + m) * N + row;
    h = h * FFB * 4 + block;
    std::array<uint64_t, 3> v;
    for (auto& x : v) {   // splitmix64
        uint64_t z = h += 0x9e3779b97f4a7c15ull;
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ z >> 27) * 0x94d049bb133111ebull;
        x = z ^ z >> 31;
    }
    Block b;
    std::memcpy(b.data(), v.data(), sizeof b);
    return b;
}
void native(uint8_t* dst, int l, int e, int m) {
    for (int r = 0; r < (m == 2 ? N : FF); ++r)
        for (int b = 0; b < (m == 2 ? FFB : N / 32); ++b, dst += MX) std::memcpy(dst, mx_block(l, e, m, r, b).data(), MX);
}

// One block of a card's planes: gate | up (m 0, 1) or down (m 2).
void check_block(const CardPlan& cp, const uint8_t* gu, const uint8_t* down, int l, int e, int m, int row, int block, const char* where) {
    const int nb = cp.fb1 - cp.fb0, width = m == 2 ? nb : N / 32;
    const size_t blocks = m == 2 ? size_t(N) * nb : size_t(2) * nb * 32 * (N / 32), at = (size_t(m == 1 ? nb * 32 : 0) + row) * width + block;
    const uint8_t* p = m == 2 ? down : gu;
    const int frow = m == 2 ? row : cp.fb0 * 32 + row, fblock = m == 2 ? cp.fb0 + block : block;
    const Block q = mx_block(l, e, m, frow, fblock);
    bool ok = p[blocks * 16 + at] == q[0];
    // Value i: the low half of byte i % 16 for i < 16, the high half after that. In a plane: nibble i.
    for (int i = 0; i < 32; ++i) ok = ok && (p[at * 16 + i / 2] >> (i % 2 * 4) & 15) == (i < 16 ? q[1 + i] & 15 : q[1 + i - 16] >> 4);
    if (!ok) throw std::runtime_error(std::string(where) + ": layer " + std::to_string(l) + " expert " + std::to_string(e) + " matrix " + std::to_string(m) +
                    " row " + std::to_string(row) + " block " + std::to_string(block));
}
void check_some(const CardPlan& cp, const uint8_t* gu, const uint8_t* down, int l, int e, int n, std::mt19937& g, const char* where) {
    const int nb = cp.fb1 - cp.fb0;
    for (int i = 0; i < n; ++i) {
        const int m = int(g() % 3);
        check_block(cp, gu, down, l, e, m, int(g() % (m == 2 ? N : nb * 32)), int(g() % (m == 2 ? nb : N / 32)), where);
    }
}

struct Traffic {
    int depth;         // windows in flight
    unsigned timing;   // seed of the copies' delays; 0 none
    int fail = -1;     // this copy throws
};

struct HostCards final : CardCopies {   // cards in host memory
    std::mutex m;
    std::mt19937 g;
    bool delays;
    int calls = 0, fail;
    explicit HostCards(const Traffic& t) : g(t.timing), delays(t.timing != 0), fail(t.fail) {}
    void before() {
        int us = 0;
        {
            std::lock_guard<std::mutex> lk(m);
            if (calls++ == fail) throw std::runtime_error("injected copy failure");
            if (delays && g() % 4 == 0) us = int(g() % 12000);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
    void download(const SliceCopy& c) override {
        before();
        std::memcpy(c.out, c.out_gu, 2 * c.matrix), std::memcpy(c.out + 2 * c.matrix, c.out_down, c.matrix);
    }
    void upload(const SliceCopy& c) override {
        before();
        std::memcpy(c.in_gu, c.in, 2 * c.matrix), std::memcpy(c.in_down, c.in + 2 * c.matrix, c.matrix);
    }
};

struct Fixture {
    LoadPlan plan;
    std::vector<LoadedCard> cards{card_count};
    std::vector<std::unique_ptr<uint8_t[]>> buffers;
    std::unique_ptr<cpu::NumaArena> arena;
    std::unique_ptr<uint8_t[]> staging{new uint8_t[Residency::staging_bytes(spares)]};
    std::vector<std::vector<int>> table;   // each card's device table: slot of [NL * NEXP]
    HostCards copies;
    std::unique_ptr<Residency> residency;
    std::vector<std::array<int, 7>> history;   // ticket, stage, the flip
    std::mt19937 g{7};

    explicit Fixture(const Traffic& t) : copies(t) {
        plan.model = test_plan();
        plan.resident.assign(NL, std::vector<char>(NEXP, 1));   // a layer without data never swaps
        std::vector<int> slots(NL, 0);
        for (int l : layers) {
            for (int e = 0; e < NEXP; ++e) plan.resident[l][e] = e < hot;
            slots[l] = cold + 1;
        }
        cpu::AllocOpts opts;
        opts.hugetlb = opts.thp = false;
        opts.touch_threads = 1;
        opts.pack8 = true;
        const int node = cpu::topology().nodes.at(0);
        arena = std::make_unique<cpu::NumaArena>(cpu::ExpertShape{N, FF, N, NEXP}, std::vector<int>{node, node}, slots, opts);
        for (int k = 0; k < card_count; ++k) {
            cards[k].logical = k;
            cards[k].slot_of.assign(size_t(NL) * NEXP, -1);
        }
        std::vector<uint8_t> file(EXPERT_BYTES);
        const size_t whole = EXPERT_BYTES / 3;
        for (int l : layers)
            for (int e = 0; e < live; ++e) {
                for (int m = 0; m < 3; ++m) native(file.data() + m * whole, l, e, m);
                // Every expert goes through a RAM slot; the residents' leave it again.
                const int s = e < hot ? cold : e - hot;
                arena->fill(l, s, file.data(), file.data() + whole, file.data() + 2 * whole);
                if (e >= hot) arena->set_slot(l, e, s);
                const auto& st = stage(l);
                for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                    const auto& cp = plan.model.cards[k];
                    if (e < hot) {
                        cards[k].slot_of[l * NEXP + e] = int(cards[k].experts.size());
                        auto* p = room(k, l, e);
                        planes_from_arena(*arena, cp, l, s, p, p + cp.expert / 3 * 2);
                    }
                }
            }
        for (int k = 0; k < card_count; ++k)
            for (int i = 0; i < spares; ++i) room(k, -1, -1);
        for (const auto& c : cards) table.push_back(c.slot_of);
        Residency::Options o;
        o.heat.margin = 1.25, o.heat.plus = 1, o.heat.decay = 0.5, o.heat.decay_rows = 24, o.heat.inflight = spares;
        o.threads = 3;
        residency = std::make_unique<Residency>(plan, cards, *arena, copies, staging.get(), o);
    }
    uint8_t* room(int k, int l, int e) {
        const size_t bytes = plan.model.cards[k].expert;
        buffers.emplace_back(new uint8_t[bytes]);
        auto* p = buffers.back().get();
        std::memset(p, 0xcd, bytes);
        cards[k].experts.push_back({l, e, p, p + bytes / 3 * 2});
        return p;
    }
    const StagePlan& stage(int l) const {
        for (const auto& st : plan.model.stages)
            if (l >= st.lo && l < st.hi) return st;
        throw std::runtime_error("no stage");
    }

    // A window as the engine runs one: a part a stage, its tables as they are when the part is launched.
    struct Window {
        long ticket;
        std::vector<uint32_t> counts;
        std::vector<std::vector<int>> seen;   // the cards' tables, for the stages launched
    };
    std::deque<Window> windows;

    void part(Window& w, int s) {
        const auto& st = plan.model.stages[s];
        for (const auto& f : residency->flips(s, w.ticket)) {
            history.push_back({int(w.ticket), s, f.layer, f.in, f.out, f.slot, f.old});
            for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                require(table[k][f.layer * NEXP + f.in] < 0 && table[k][f.layer * NEXP + f.out] == f.old, "a flip the tables cannot take");
                table[k][f.layer * NEXP + f.in] = f.slot, table[k][f.layer * NEXP + f.out] = -1;
            }
        }
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            require(table[k] == cards[k].slot_of, "the host's table differs from the card's");
            w.seen[k] = table[k];
        }
        check(w, s, 6);
    }
    // Everything the window can read: its VRAM slots, and the RAM slots the CPU would look up for its cold picks now.
    void check(const Window& w, int s, int samples) {
        const auto& st = plan.model.stages[s];
        for (int l : layers) {
            if (l < st.lo || l >= st.hi) continue;
            for (int e = 0; e < live; ++e)
                for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                    const auto& cp = plan.model.cards[k];
                    const int slot = w.seen[k][l * NEXP + e];
                    if (slot >= 0) {
                        const auto& x = cards[k].experts[slot];
                        check_some(cp, (const uint8_t*) x.gu, (const uint8_t*) x.down, l, e, samples, g, "VRAM slot of a running window");
                        continue;
                    }
                    const int ram = arena->slot_of(l, e);
                    require(ram >= 0, "a cold expert of a running window has no RAM slot");
                    // packed: group r / 8 of a row's block k, scale r % 8, then byte x of rows j and j + 4
                    const int b = cp.fb0 + int(g() % (cp.fb1 - cp.fb0)), row = int(g() % 32), kb = int(g() % (N / 32)), x = int(g() % 16);
                    const int p = b < arena->b1(0) ? 0 : 1, r = row % 8;
                    const uint8_t* u = arena->unit(p, l, 1, b - arena->b0(p), ram) + size_t(row / 8 * 8) * (N / 32) * MX + size_t(kb) * 8 * MX;
                    const Block q = mx_block(l, e, 1, b * 32 + row, kb);
                    require(u[r] == q[0] && u[8 + r % 4 * 32 + r / 4 * 16 + x] == q[1 + x], "RAM slot of a running window");
                }
        }
    }
    void launch(long ticket) {
        Window w{ticket, std::vector<uint32_t>(size_t(NL) * NEXP), std::vector<std::vector<int>>(card_count)};
        for (int l : layers) {
            const int centre = int(ticket / 9 + l) % live;   // the hot set moves
            for (int i = 0; i < 24; ++i) ++w.counts[l * NEXP + (centre + int(g() % 4 == 0 ? g() % live : g() % 2)) % live];
        }
        windows.push_back(std::move(w));
        part(windows.back(), 0);
        residency->decide(ticket, windows.front().ticket);
    }
    void rest(Window& w) {
        for (size_t s = 1; s < plan.model.stages.size(); ++s)
            if (w.seen[plan.model.stages[s].card0].empty()) part(w, int(s));
    }
    void settle() {
        auto& w = windows.front();
        rest(w);
        for (size_t s = 0; s < plan.model.stages.size(); ++s) check(w, int(s), 6);
        residency->settled(w.counts.data(), 4);
        windows.pop_front();
    }
    void run(int n, int depth, long first = 1) {
        for (long t = first; t < first + n; ++t) {
            if (depth == 2 && !windows.empty()) rest(windows.back());   // the older window is on every stage before the next
            launch(t);
            while (int(windows.size()) >= depth) settle();
        }
        while (!windows.empty()) settle();
    }
    // At rest: each expert in exactly one place, whole.
    void check_all() {
        residency->restart();
        residency->wait_copies();
        std::vector<uint8_t> planes(EXPERT_BYTES);
        for (int l : layers) {
            const auto& st = stage(l);
            for (int e = 0; e < live; ++e)
                for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                    const auto& cp = plan.model.cards[k];
                    const int slot = cards[k].slot_of[l * NEXP + e], ram = arena->slot_of(l, e), nb = cp.fb1 - cp.fb0;
                    require((slot >= 0) != (ram >= 0) && bool(plan.resident[l][e]) == (slot >= 0) && residency->admission().resident(l, e) == (slot >= 0),
                            "an expert in no place or in two");
                    const uint8_t *gu = planes.data(), *down = gu + cp.expert / 3 * 2;
                    if (slot >= 0) gu = (const uint8_t*) cards[k].experts[slot].gu, down = (const uint8_t*) cards[k].experts[slot].down;
                    else planes_from_arena(*arena, cp, l, ram, planes.data(), planes.data() + cp.expert / 3 * 2);
                    for (int m = 0; m < 3; ++m)
                        for (int r = 0; r < (m == 2 ? N : nb * 32); r += 1 + (r * 7 + e) % 5)
                            for (int b = 0; b < (m == 2 ? nb : N / 32); ++b) check_block(cp, gu, down, l, e, m, r, b, slot >= 0 ? "VRAM at rest" : "RAM at rest");
                }
        }
    }
};

void conversions() {
    const auto& p = test_plan();
    std::vector<int> slots(NL, 0);
    slots[3] = 2;
    cpu::AllocOpts opts;
    opts.hugetlb = opts.thp = false;
    opts.touch_threads = 1;
    opts.pack8 = true;
    const int node = cpu::topology().nodes.at(0);
    const size_t whole = EXPERT_BYTES / 3;
    std::vector<uint8_t> file(EXPERT_BYTES), planes(EXPERT_BYTES), slice, again;
    for (int m = 0; m < 3; ++m) native(file.data() + m * whole, 3, 5, m);
    for (const int parts : {1, 2, 3}) {
        cpu::NumaArena a({N, FF, N, NEXP}, std::vector<int>(size_t(parts), node), slots, opts);
        a.fill(3, 0, file.data(), file.data() + whole, file.data() + 2 * whole);
        double from = 0, to = 0;
        for (const auto& st : p.stages) {
            for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                const auto& cp = p.cards[k];
                const int nb = cp.fb1 - cp.fb0;
                const size_t matrix = cp.expert / 3;
                std::fill(planes.begin(), planes.end(), uint8_t(0xcd));
                const auto t0 = std::chrono::steady_clock::now();
                planes_from_arena(a, cp, 3, 0, planes.data(), planes.data() + 2 * matrix);
                const auto t1 = std::chrono::steady_clock::now();
                planes_to_arena(a, cp, 3, 1, planes.data(), planes.data() + 2 * matrix);
                from += std::chrono::duration<double, std::milli>(t1 - t0).count();
                to += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                for (int m = 0; m < 3; ++m)
                    for (int r = 0; r < (m == 2 ? N : nb * 32); ++r)
                        for (int b = 0; b < (m == 2 ? nb : N / 32); ++b) check_block(cp, planes.data(), planes.data() + 2 * matrix, 3, 5, m, r, b, "planes");
                for (size_t i = cp.expert; i < planes.size(); ++i) require(planes[i] == 0xcd, "planes past the card's slice");
                // The file's own blocks to the same planes.
                slice.clear();
                for (int m = 0; m < 2; ++m) {
                    const auto* rows = file.data() + m * whole + size_t(cp.fb0) * 32 * (N / 32) * MX;
                    slice.insert(slice.end(), rows, rows + matrix);
                }
                again.assign(cp.expert, 0);
                planes_from_blocks(slice.data(), 2 * matrix / MX, again.data());
                slice.clear();
                for (int r = 0; r < N; ++r) {
                    const auto* row = file.data() + 2 * whole + (size_t(r) * FFB + cp.fb0) * MX;
                    slice.insert(slice.end(), row, row + size_t(nb) * MX);
                }
                planes_from_blocks(slice.data(), matrix / MX, again.data() + 2 * matrix);
                require(!std::memcmp(again.data(), planes.data(), cp.expert), "planes_from_blocks");
            }
            // Slot 1 got every card's slice of the stage: the whole expert, as fill packs it.
            for (int part = 0; part < parts; ++part)
                for (int m = 0; m < 3; ++m)
                    for (int b = 0; b < a.nbp(part); ++b)
                        require(!std::memcmp(a.unit(part, 3, m, b, 0), a.unit(part, 3, m, b, 1), a.unit_bytes(m)), "planes back to the arena");
        }
        std::printf("conversions, %d parts: every block of %zu cards PASS; an expert %.2f ms from the arena, %.2f ms back (one thread)\n", parts,
                    p.cards.size(), from / p.stages.size(), to / p.stages.size());
    }
    cpu::AllocOpts plain = opts;
    plain.pack8 = false;
    cpu::NumaArena a({N, FF, N, NEXP}, {node}, slots, plain);
    bool refused = false;
    try { planes_from_arena(a, p.cards[0], 3, 0, planes.data(), planes.data()); } catch (const std::exception&) { refused = true; }
    require(refused, "an unpacked arena was read as packed");
}

std::vector<std::array<int, 7>> traffic(const Traffic& t, int windows) {
    Fixture f(t);
    f.run(windows, t.depth);
    f.check_all();
    // The tickets start again with a new Engine, on the placement the last one left.
    f.run(windows / 4, t.depth);
    f.check_all();
    const auto& s = f.residency->stats();
    require(s.flipped > uint64_t(windows / 8) && s.started >= s.flipped, "the traffic made too few swaps to test anything");
    std::printf("traffic, %d in flight, copy delays %u: %llu swaps in %d windows, %llu waited for (%.0f ms) PASS\n", t.depth, t.timing,
                (unsigned long long) s.flipped, windows + windows / 4, (unsigned long long) s.late, s.late_ms);
    return f.history;
}
}  // namespace

int main() try {
    conversions();
    for (int depth : {1, 2}) {
        const auto a = traffic({depth, 0}, 80), b = traffic({depth, 1}, 80), c = traffic({depth, 2}, 80);
        require(a == b && a == c, "the copies' timing changed when an expert moved");
    }
    {
        Fixture f({1, 0, 9});
        std::string what;
        try { f.run(80, 1); } catch (const std::exception& e) { what = e.what(); }
        require(what == "injected copy failure", "a failed copy went on: '" + what + "'");
        what.clear();
        try { f.residency->wait_copies(); } catch (const std::exception& e) { what = e.what(); }
        require(what == "injected copy failure", "the failure was forgotten");
        std::printf("a failed copy stops the engine, every time PASS\n");
    }
    std::printf("ds41_adapt_test: PASS\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ds41_adapt_test: FAIL: %s\n", e.what());
    return 1;
}
