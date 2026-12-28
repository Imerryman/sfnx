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
#include <map>
#include <memory>
#include <random>
#include <string_view>

namespace {
using namespace fnx;
using namespace fnx::ds41;

constexpr size_t MX = 17;
constexpr int card_count = FNX_NCARD, spares = 3;
constexpr int hot = 4, cold = 3, live = hot + cold;   // experts 0 .. live - 1 of a test layer exist; no other is ever picked
constexpr int backed = 2;   // residents a layer that are in RAM too: hot - backed .. hot - 1 at first, and only they may leave
const std::vector<int> mx_layers = card_count > 4 ? std::vector<int>{1, 2, 26, 29, 31} : std::vector<int>{1, 2, 26};
const std::vector<int> q2_layers = {1, 4, 12, 17, 22, 26, 31};   // of UD-Q2_K_XL, one of each of its pairs of types

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

const Plan& test_plan(bool q2 = false) {
    static const auto make = [](const char* file) {
        const std::string dir = std::string(FNX_DIR) + "/data/ds41-layout/";
        const auto main = read_layout(dir + file);
        const auto engram = read_layout(dir + "maya-engram-Q6_K.txt");
        const auto draft = read_layout(dir + "dspark-BF16.txt");
        const auto base = plan(main, &engram, &draft, stages_for(card_count, L0_DEFAULT),
                               card_count == 8 ? example_eight_cards() : std::vector<Card>{});
        return load_plan(base, main, 4096, 6, {}, card_count == 8 ? 0 : card_count == 6 ? 5 : 1, 72 << 20).model;
    };
    static const Plan mx = make("unsloth-UD-Q4_K_XL.txt"), other = make("unsloth-UD-Q2_K_XL.txt");
    return q2 ? other : mx;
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

// Expert e's matrices in the types of its layer as the GGUF has them, and what a card's slot holds of them, made from them by itself.
using Matrices = std::array<std::vector<uint8_t>, 3>;
Matrices matrices(const cpu::LayerKinds& kinds, int l, int e) {
    Matrices v;
    for (int m = 0; m < 3; ++m) {
        const auto kind = m == 2 ? kinds.dn : kinds.gu;
        if (kind == iq::Kind::MXFP4) {
            v[size_t(m)].resize(EXPERT_BYTES / 3), native(v[size_t(m)].data(), l, e, m);
            continue;
        }
        v[size_t(m)].resize(size_t(N) * FF / iq::BLOCK * iq::block_bytes(kind));
        std::mt19937_64 g(uint64_t((l * NEXP + e) * 3 + m));
        for (size_t i = 0; i + 8 <= v[size_t(m)].size(); i += 8) {
            const uint64_t x = g();
            std::memcpy(&v[size_t(m)][i], &x, 8);
        }
    }
    return v;
}
std::vector<uint8_t> slot_of_file(const CardPlan& cp, const cpu::LayerKinds& kinds, const Matrices& v) {
    const auto at = iq::slot(kinds.gu, kinds.dn, cp.fb0, cp.fb1, N, N);
    std::vector<uint8_t> s(at.bytes), slice;
    const int nb = cp.fb1 - cp.fb0;
    if (kinds.gu == iq::Kind::MXFP4) {
        for (int m = 0; m < 2; ++m) slice.insert(slice.end(), v[size_t(m)].begin() + long(cp.fb0) * N * 17, v[size_t(m)].begin() + long(cp.fb1) * N * 17);
        planes_from_blocks(slice.data(), slice.size() / MX, s.data());
    } else
        for (int m = 0; m < 2; ++m)
            for (int b = 0; b < nb; ++b)
                iq::pack_gu(kinds.gu, v[size_t(m)].data() + size_t(cp.fb0 + b) * 32 * (N / iq::BLOCK) * size_t(iq::block_bytes(kinds.gu)), N, s.data() + size_t(m) * at.up + size_t(b) * iq::gu_unit(kinds.gu, N));
    if (kinds.dn == iq::Kind::MXFP4) {
        slice.clear();
        for (int r = 0; r < N; ++r) slice.insert(slice.end(), v[2].begin() + (long(r) * FFB + cp.fb0) * long(MX), v[2].begin() + (long(r) * FFB + cp.fb1) * long(MX));
        planes_from_blocks(slice.data(), slice.size() / MX, s.data() + at.down);
    } else {
        for (int b = 0; b < nb; ++b) iq::pack_dn(kinds.dn, v[2].data(), N, FF, cp.fb0 + b, s.data() + at.down + size_t(b) * iq::dn_unit(kinds.dn, N));
        for (int b = cp.fb0 / 8; b <= (cp.fb1 - 1) / 8; ++b) iq::pack_d(kinds.dn, v[2].data(), N, FF, b, s.data() + at.d + size_t(b - cp.fb0 / 8) * iq::d_block(kinds.dn, N));
    }
    return s;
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
    bool queued = false;   // the cards order the copies, and there are no threads
    bool q2 = false;       // the file with experts of seven sizes
};

struct HostCards final : CardCopies {   // cards in host memory
    static constexpr int THREADS = 3;
    std::mutex m;
    std::mt19937 g;
    bool delays;
    int calls = 0, fail;
    struct Sent {
        void* dst;
        const uint8_t* src;
        size_t bytes;
    };
    // What is on its way from a buffer arrives when the buffer is asked for again, or at finish: a use before that shows.
    std::array<std::array<std::vector<Sent>, BUFFERS>, THREADS> way;
    std::array<std::unique_ptr<uint8_t[]>, THREADS> host;
    // Queued on the cards: by card and slot, whatever is not there yet arrives when a flip waits for it, some of it sooner.
    const bool on_cards;
    const cpu::NumaArena* arena = nullptr;
    const std::vector<CardPlan>* plans = nullptr;
    struct Queued {
        int layer, ram;
        void *gu, *down;
    };
    std::vector<std::map<int, Queued>> queue{card_count};
    long now = 0;            // the window launched last, and whether an older one runs beside it
    bool beside = false;
    std::vector<std::map<int, long>> due{card_count};   // when the last copy into a slot may be flipped in; 0: any time
    bool queued() const override { return on_cards; }
    void enqueue(int card, int layer, int ram, int to, void* gu, void* down) override {
        auto& q = queue.at(size_t(card));
        require(!q.count(to), "a copy into a slot whose last one nobody waited for");
        q[to] = {layer, ram, gu, down};
        due[size_t(card)][to] = now ? now + (beside ? 2 : 1) : 0;
        if (delays && g() % 3 == 0) arrive(card, to);
    }
    void arrive(int card, int to) {
        auto& q = queue.at(size_t(card));
        const auto it = q.find(to);
        if (it == q.end()) return;
        slot_from_arena(*arena, plans->at(size_t(card)), it->second.layer, it->second.ram, static_cast<uint8_t*>(it->second.gu));   // (its down lies behind: room())
        q.erase(it);
    }
    void settle() override {
        for (int k = 0; k < card_count; ++k)
            while (!queue[size_t(k)].empty()) arrive(k, queue[size_t(k)].begin()->first);
    }
    explicit HostCards(const Traffic& t) : g(t.timing), delays(t.timing != 0), fail(t.fail), on_cards(t.queued) {
        for (auto& h : host) h.reset(new uint8_t[BUFFERS * BUFFER]);
    }
    void before() {
        int us = 0;
        {
            std::lock_guard<std::mutex> lk(m);
            if (calls++ == fail) throw std::runtime_error("injected copy failure");
            if (delays && g() % 64 == 0) us = int(g() % 12000);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(us));
    }
    uint8_t* buffer(int thread, int which) override {
        auto* p = host.at(size_t(thread)).get() + size_t(which) * BUFFER;
        for (const auto& x : way[size_t(thread)].at(size_t(which))) std::memcpy(x.dst, x.src, x.bytes);
        way[size_t(thread)][size_t(which)].clear();
        std::memset(p, 0xee, BUFFER);
        return p;
    }
    void send(int thread, int which, size_t at, int, void* dst, size_t bytes) override {
        before();
        require(at + bytes <= BUFFER && bytes > 0, "a piece outside its buffer");
        way[size_t(thread)][size_t(which)].push_back({dst, host[size_t(thread)].get() + size_t(which) * BUFFER + at, bytes});
    }
    void finish(int thread) override {
        for (int i = 0; i < BUFFERS; ++i) buffer(thread, i);
    }
};

struct Fixture {
    const bool q2;
    const std::vector<int>& layers;
    std::map<std::array<int, 3>, std::vector<uint8_t>> want;   // q2: a slot by card, layer and expert
    LoadPlan plan;
    std::vector<LoadedCard> cards{card_count};
    std::vector<std::unique_ptr<uint8_t[]>> buffers;
    std::unique_ptr<cpu::NumaArena> arena;
    std::vector<std::vector<int>> table;   // each card's device table: slot of [NL * NEXP]
    HostCards copies;
    std::unique_ptr<Residency> residency;
    std::vector<std::array<int, 7>> history;   // ticket, stage, the flip
    std::mt19937 g{7};

    explicit Fixture(const Traffic& t) : q2(t.q2), layers(t.q2 ? q2_layers : mx_layers), copies(t) {
        plan.model = test_plan(q2);
        plan.resident.assign(NL, std::vector<char>(NEXP, 1));   // a layer without data never swaps
        std::vector<int> slots(NL, 0);
        for (int l : layers) {
            for (int e = 0; e < NEXP; ++e) plan.resident[l][e] = e < hot || e >= live;   // (the rest: residents that are not in RAM, and stay)
            slots[l] = cold + backed + 1;   // the last one is this test's own way in
        }
        cpu::AllocOpts opts;
        opts.hugetlb = opts.thp = false;
        opts.touch_threads = 1;
        opts.pack8 = true;
        const int node = cpu::topology().nodes.at(0);
        arena = std::make_unique<cpu::NumaArena>(cpu::ExpertShape{N, FF, N, NEXP}, std::vector<int>{node, node}, slots, opts, plan.model.kinds);
        for (int k = 0; k < card_count; ++k) {
            cards[k].logical = k;
            cards[k].slot_of.assign(size_t(NL) * NEXP, -1);
        }
        for (int l : layers)
            for (int e = 0; e < live; ++e) {
                const auto file = matrices(plan.model.kinds_of(l), l, e);
                const int s = e >= hot ? e - hot : e >= hot - backed ? cold + e - (hot - backed) : cold + backed;
                arena->fill(l, s, file[0].data(), file[1].data(), file[2].data());
                if (e >= hot - backed) arena->set_slot(l, e, s);
                const auto& st = stage(l);
                for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                    const auto& cp = plan.model.cards[k];
                    if (q2) want[{k, l, e}] = slot_of_file(cp, plan.model.kinds_of(l), file);
                    if (e < hot) {
                        cards[k].slot_of[l * NEXP + e] = int(cards[k].experts.size());
                        slot_from_arena(*arena, cp, l, s, room(k, l, e, plan.model.kinds_of(l)));
                    }
                }
            }
        for (int k = 0; k < card_count; ++k)
            for (const auto& kinds : free_slots(plan.model, plan.model.cards[k].stage, spares)) room(k, -1, -1, kinds);
        for (const auto& c : cards) table.push_back(c.slot_of);
        Residency::Options o;
        o.margin = 1.25, o.plus = 1, o.decay = 0.8, o.swaps = spares, o.threads = t.queued ? 0 : HostCards::THREADS;
        copies.arena = arena.get(), copies.plans = &plan.model.cards;
        residency = std::make_unique<Residency>(plan, cards, *arena, copies, o);
    }
    uint8_t* room(int k, int l, int e, const cpu::LayerKinds& kinds) {
        const auto& cp = plan.model.cards[k];
        const auto at = iq::slot(kinds.gu, kinds.dn, cp.fb0, cp.fb1, N, N);
        buffers.emplace_back(new uint8_t[at.bytes]);
        auto* p = buffers.back().get();
        std::memset(p, 0xcd, at.bytes);
        cards[k].experts.push_back({l, e, p, p + at.down, kinds});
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
                if (copies.on_cards) {   // (its card waits for the copy)
                    const long due = copies.due[size_t(k)].at(f.slot);
                    require(!due || due == w.ticket, "a flip before another window than the plan's");
                    copies.arrive(k, f.slot);
                }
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
                    if (q2) {
                        check_q2(k, l, e, slot, samples);
                        continue;
                    }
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
    // some of the slot's bytes, or of a gate's or up's unit in RAM where these are of an i-quant
    void check_q2(int k, int l, int e, int slot, int samples) {
        const auto& s = want.at({k, l, e});
        const auto& kinds = plan.model.kinds_of(l);
        const auto& cp = plan.model.cards[k];
        for (int i = 0; i < samples; ++i) {
            if (slot >= 0) {
                require(cards[k].experts[size_t(slot)].kinds == kinds, "an expert in a slot of another size");
                const size_t at = g() % (s.size() - 64);
                require(!std::memcmp(static_cast<const uint8_t*>(cards[k].experts[size_t(slot)].gu) + at, s.data() + at, 64), "VRAM slot of a running window");
                continue;
            }
            const int ram = arena->slot_of(l, e), m = int(g() % 2), b = cp.fb0 + int(g() % unsigned(cp.fb1 - cp.fb0)), p = b < arena->b1(0) ? 0 : 1;
            require(ram >= 0, "a cold expert of a running window has no RAM slot");
            const size_t unit = iq::gu_unit(kinds.gu, N), at = g() % (unit - 64), first = size_t(m) * iq::slot(kinds.gu, kinds.dn, cp.fb0, cp.fb1, N, N).up + size_t(b - cp.fb0) * unit;
            require(!std::memcmp(arena->unit(p, l, m, b - arena->b0(p), ram) + at, s.data() + first + at, 64), "RAM slot of a running window");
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
        copies.now = ticket, copies.beside = windows.size() > 1;
        if (windows.size() == 1) return residency->decide(ticket, ticket);
        for (size_t s = 0; s < plan.model.stages.size(); ++s) residency->decide(ticket, windows.front().ticket, int(s));   // each stage in its own turn
    }
    void rest(Window& w) {
        for (size_t s = 1; s < plan.model.stages.size(); ++s)
            if (w.seen[plan.model.stages[s].card0].empty()) part(w, int(s));
    }
    void settle() {
        auto& w = windows.front();
        rest(w);
        for (size_t s = 0; s < plan.model.stages.size(); ++s) check(w, int(s), 6);
        residency->settled(w.counts.data());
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
    // At rest: each expert in VRAM or not, those that are not in RAM, and as many residents there as at first; every copy whole.
    void check_all() {
        residency->restart();
        for (auto& d : copies.due)
            for (auto& [slot, at] : d) at = 0;
        copies.now = 0;
        residency->wait_copies();
        std::vector<uint8_t> planes(EXPERT_BYTES);
        for (int l : layers) {
            const auto& st = stage(l);
            int residents = 0, both = 0;
            for (int e = 0; e < live; ++e) {
                residents += plan.resident[l][e], both += plan.resident[l][e] && arena->slot_of(l, e) >= 0;
                for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                    const auto& cp = plan.model.cards[k];
                    const int slot = cards[k].slot_of[l * NEXP + e], ram = arena->slot_of(l, e), nb = cp.fb1 - cp.fb0;
                    require(bool(plan.resident[l][e]) == (slot >= 0) && (slot >= 0 || ram >= 0), "an expert in no place");
                    if (q2) {
                        const auto& s = want.at({k, l, e});
                        std::vector<uint8_t> got(s.size());
                        require(slot < 0 || !std::memcmp(cards[k].experts[size_t(slot)].gu, s.data(), s.size()), "VRAM at rest");
                        if (ram >= 0) slot_from_arena(*arena, cp, l, ram, got.data());
                        require(ram < 0 || got == s, "RAM at rest");
                        continue;
                    }
                    for (const bool vram : {true, false}) {
                        if (vram ? slot < 0 : ram < 0) continue;
                        const uint8_t *gu = planes.data(), *down = gu + cp.expert / 3 * 2;
                        if (vram) gu = (const uint8_t*) cards[k].experts[slot].gu, down = (const uint8_t*) cards[k].experts[slot].down;
                        else planes_from_arena(*arena, cp, l, ram, planes.data(), planes.data() + cp.expert / 3 * 2);
                        for (int m = 0; m < 3; ++m)
                            for (int r = 0; r < (m == 2 ? N : nb * 32); r += 1 + (r * 7 + e) % 5)
                                for (int b = 0; b < (m == 2 ? nb : N / 32); ++b) check_block(cp, gu, down, l, e, m, r, b, vram ? "VRAM at rest" : "RAM at rest");
                    }
                }
            }
            require(residents == hot && both == backed, "the residents, or those also in RAM, are not as many as at first");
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
        double from = 0;
        for (const auto& st : p.stages) {
            for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
                const auto& cp = p.cards[k];
                const int nb = cp.fb1 - cp.fb0;
                const size_t matrix = cp.expert / 3;
                std::fill(planes.begin(), planes.end(), uint8_t(0xcd));
                const auto t0 = std::chrono::steady_clock::now();
                planes_from_arena(a, cp, 3, 0, planes.data(), planes.data() + 2 * matrix);
                const auto t1 = std::chrono::steady_clock::now();
                from += std::chrono::duration<double, std::milli>(t1 - t0).count();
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
        }
        std::printf("conversions, %d parts: every block of %zu cards PASS; an expert %.2f ms from the arena (one thread)\n", parts, p.cards.size(), from / p.stages.size());
    }
    cpu::AllocOpts plain = opts;
    plain.pack8 = false;
    cpu::NumaArena a({N, FF, N, NEXP}, {node}, slots, plain);
    bool refused = false;
    try { planes_from_arena(a, p.cards[0], 3, 0, planes.data(), planes.data()); } catch (const std::exception&) { refused = true; }
    require(refused, "an unpacked arena was read as packed");
}

void options() {
    const auto with = [](const char* on, const char* swaps, const char* backed, const char* admit) {
        setenv("FNX_DS41_ADAPT", on, 1), setenv("FNX_DS41_ADAPT_SWAPS", swaps, 1), setenv("FNX_DS41_ADAPT_BACKED", backed, 1), setenv("FNX_TIER_ADMIT", admit, 1);
        return adapt_option(true, true, true);
    };
    const auto refused = [&](const char* on, const char* swaps, const char* backed, const char* admit) {
        try { with(on, swaps, backed, admit); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    require(with("0", "16", "32", "1").swaps == 0 && with("1", "8", "24", "0").swaps == 8 && with("1", "8", "24", "0").backed == 24, "the options");
    require(refused("2", "16", "32", "0") && refused("1", "0", "32", "0") && refused("1", "65", "32", "0") && refused("1", "16", "0", "0") && refused("1", "16", "32", "1"),
            "an option that cannot work was taken");
    require(with("1", "8", "24", "0").lead == 1, "a newcomer's lead, unset");
    setenv("FNX_DS41_ADAPT_LEAD", "3", 1);
    require(with("1", "8", "24", "0").lead == 3, "a newcomer's lead");
    setenv("FNX_DS41_ADAPT_LEAD", "65", 1);
    require(refused("1", "16", "32", "0"), "a lead nothing ever has was taken");
    for (const char* k : {"FNX_DS41_ADAPT", "FNX_DS41_ADAPT_SWAPS", "FNX_DS41_ADAPT_BACKED", "FNX_DS41_ADAPT_LEAD", "FNX_TIER_ADMIT"}) unsetenv(k);
    // Backed: the last residents in rank order, no more than asked for, none where nothing is cold.
    std::vector<std::vector<char>> resident(3, std::vector<char>(6, 1));
    resident[0] = {1, 0, 1, 1, 0, 1}, resident[2] = {0, 1, 0, 0, 0, 0};
    std::vector<ExpertId> rank;
    for (int e : {3, 0, 5, 1, 2, 4})
        for (int l : {2, 0, 1}) rank.push_back({l, e});
    const auto b = backed_residents(resident, rank, 2);
    require(b == std::vector<std::vector<int>>{{2, 5}, {}, {1}}, "the residents backed by RAM");
    std::printf("options and the residents backed by RAM PASS\n");
}

// A swap needs a free slot of its layer's size, and UD-Q2_K_XL's experts have seven.
void slots() {
    const auto &q2 = test_plan(true), &mx = test_plan();
    for (int s = 0; s < int(q2.stages.size()); ++s) {
        const auto& st = q2.stages[size_t(s)];
        const auto free = free_slots(q2, s, 16);
        for (int l = st.lo; l < st.hi; ++l) require(std::count(free.begin(), free.end(), q2.kinds_of(l)) >= 2, "a layer without two free slots of its size");
        require(free.size() >= 16 && free.size() <= 16 + 2 * 7 && free_slots(mx, s, 16).size() == 16, "the free slots of a stage");
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) {
            const auto &a = q2.cards[size_t(k)], &b = mx.cards[size_t(k)];
            const size_t other = moving_bytes(q2, a, 16), room = moving_bytes(mx, b, 16);
            require(room == 18 * b.expert, "the room for moves of MXFP4 experts: sixteen slots and two on their way");
            require(other * size_t(b.fb1 - b.fb0) < room * size_t(a.fb1 - a.fb0), "sixteen moves of the smaller file's experts take more room, a block, than MXFP4's");
        }
    }
    std::printf("free slots for experts of seven sizes PASS\n");
}

uint64_t unfinished = 0;   // swaps under way as an Engine left, all kinds of traffic together
std::vector<std::array<int, 7>> traffic(const Traffic& t, int windows) {
    Fixture f(t);
    f.run(windows, t.depth);
    f.check_all();
    // The tickets start again with a new Engine, on the placement the last one left.
    f.run(windows / 4, t.depth);
    f.check_all();
    // An Engine that moves nothing: it has the placement the last window of the one before ran with, not one that no window has seen yet.
    f.run(windows / 4, t.depth);
    for (long n = windows / 4 + 1; f.residency->stats().started == f.residency->stats().flipped && n < windows; ++n) f.run(1, t.depth, n);   // (until it has)
    unfinished += f.residency->stats().started - f.residency->stats().flipped;
    const auto placed = f.plan.resident;
    const uint64_t seen = f.residency->stats().flipped;
    f.residency->drop();
    require(f.plan.resident == placed && f.residency->stats().flipped == seen, "a swap no window had seen took place for an Engine that moves nothing");
    for (size_t k = 0; k < f.cards.size(); ++k) require(f.cards[k].slot_of == f.table[k], "the cards' tables are not those of the last window");
    for (size_t s = 0; s < f.plan.model.stages.size(); ++s) require(f.residency->flips(int(s), 1000).empty(), "a swap left over for an Engine that moves nothing");
    f.check_all();
    for (size_t k = 0; k < f.cards.size(); ++k) f.table[k] = f.cards[k].slot_of;
    // and on the one of the load, when asked
    const uint64_t swapped = f.residency->stats().flipped;
    f.residency->reset();
    for (int l : f.layers)
        for (int e = 0; e < live; ++e) require(bool(f.plan.resident[l][e]) == (e < hot), "reset left an expert where the traffic had put it");
    f.check_all();
    for (size_t k = 0; k < f.cards.size(); ++k) f.table[k] = f.cards[k].slot_of;   // a new Engine makes its tables from the host's
    f.run(windows / 4, t.depth);
    f.check_all();
    const auto& s = f.residency->stats();
    require(s.flipped > swapped, "nothing moved after a reset");
    require(s.flipped > uint64_t(windows / 8) && s.started >= s.flipped, "the traffic made too few swaps to test anything");
    std::printf("traffic%s, %d in flight, %s, copy delays %u: %llu swaps in %d windows, %llu waited for (%.0f ms) PASS\n", t.q2 ? " with experts of seven sizes" : "", t.depth,
                t.queued ? "queued on the cards" : "by threads", t.timing,
                (unsigned long long) s.flipped, windows + windows / 2, (unsigned long long) s.late, s.late_ms);
    return f.history;
}
// Engines with rules of their own on one kind of load.
void rules() {
    const auto run = [](int swaps, float plus) {
        Fixture f({2, 0, -1, true});
        f.residency->rule(swaps, plus);
        f.run(80, 2);
        f.check_all();
        const auto& s = f.residency->stats();
        require(s.by_stage[0] + s.by_stage[1] == s.flipped, "the flips of the stages are not all there are");
        return f.history;
    };
    const auto most = [](const std::vector<std::array<int, 7>>& flips) {   // of one stage before one window
        std::map<std::pair<int, int>, int> n;
        int top = 0;
        for (const auto& f : flips) top = std::max(top, ++n[{f[0], f[1]}]);
        return top;
    };
    const auto all = run(spares, 1), one = run(1, 1);
    require(most(all) > 1 && most(one) == 1, "a rule of one swap at once: " + std::to_string(most(one)) + ", and " + std::to_string(most(all)) + " without it");
    require(run(spares, 8).size() < all.size(), "a longer lead moved as many experts");
    require(run(spares, 1e6f).empty(), "an expert came in without the lead it needs");
    bool refused = false;
    try { run(spares + 1, 1); } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a rule of more swaps at once than the load has free slots");
    std::printf("rules of an Engine's own: %zu experts moved, %zu one at a time PASS\n", all.size(), one.size());
}
// A minimal GGUF with two experts per matrix. Only the second expert contains bytes.
void vtq_slot_copy() {
    cpu::LayerKinds kind;
    kind.t2p5 = true;
    const cpu::ExpertShape shape{N, FF, N, 1};
    cpu::AllocOpts opts;
    opts.pack8 = true;
    const int node = cpu::topology().nodes.at(0);
    cpu::NumaArena arena(shape, {node, node, node, node}, {1}, opts, {kind});
    std::array<std::vector<uint8_t>, 3> file;
    std::mt19937 rng(65);
    constexpr size_t matrix_bytes = vtq::gu_unit(N) * FFB;
    for (auto& matrix : file) {
        matrix.resize(matrix_bytes);
        for (auto& byte : matrix) byte = uint8_t(rng());
    }
    arena.fill(0, 0, file[0].data(), file[1].data(), file[2].data());

    std::vector<uint8_t> header;
    const auto put = [&](auto value) {
        const auto* raw = reinterpret_cast<const uint8_t*>(&value);
        header.insert(header.end(), raw, raw + sizeof value);
    };
    put(uint32_t(0x46554747));
    put(uint32_t(3));
    put(uint64_t(file.size()));
    put(uint64_t(0));
    const char* const names[] = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"};
    for (size_t m = 0; m < file.size(); ++m) {
        const std::string_view name = names[m];
        put(uint64_t(name.size()));
        header.insert(header.end(), name.begin(), name.end());
        put(uint32_t(3));
        put(uint64_t(m == 2 ? FF : N));
        put(uint64_t(m == 2 ? N : FF));
        put(uint64_t(2));
        put(uint32_t(T_VTQ_T2P5));
        put(uint64_t(2 * m * matrix_bytes));
    }
    header.resize((header.size() + 31) / 32 * 32);
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> gguf(std::tmpfile(), std::fclose);
    require(bool(gguf) && std::fwrite(header.data(), 1, header.size(), gguf.get()) == header.size(), "write a VTQ GGUF header");
    for (const auto& matrix : file) {
        require(std::fseek(gguf.get(), long(matrix_bytes), SEEK_CUR) == 0 &&
                std::fwrite(matrix.data(), 1, matrix.size(), gguf.get()) == matrix.size(),
                "write the second expert to the VTQ GGUF");
    }
    require(std::fflush(gguf.get()) == 0, "flush the VTQ GGUF");
    const Gguf mapped("/proc/self/fd/" + std::to_string(fileno(gguf.get())));
    Plan plan;
    plan.vtq_source = true;
    plan.blocks.resize(1);
    plan.kinds = {kind};
    for (const auto& [first, end] : {std::pair{0, 26}, std::pair{26, 52}, std::pair{52, 62},
                                    std::pair{62, 72}, std::pair{1, 71}}) {
        CardPlan card;
        card.fb0 = first;
        card.fb1 = end;
        const auto at = kind.slot(first, end, N, N);
        std::vector<uint8_t> got(at.bytes);
        slot_from_arena(arena, card, 0, 0, got.data());
        const auto expect = expert_on_card(plan, mapped, card, 0, 1);
        require(got == expect, "VTQ expert_on_card and arena bytes at FF blocks " +
                                std::to_string(first) + " to " + std::to_string(end));
    }
    std::puts("VTQ GGUF slices and arena move bytes PASS");
}
// Moves of UD-Q2_K_XL's experts, on the cards' own order of copies
void sizes() {
    const auto a = traffic({1, 0, -1, true, true}, 60), b = traffic({1, 1, -1, true, true}, 60);
    require(a == b, "the copies' timing changed when an expert of the other file moved");
    traffic({2, 2, -1, true, true}, 60);
    bool refused = false;
    try { Fixture f({1, 0, -1, false, true}); } catch (const std::runtime_error&) { refused = true; }
    require(refused, "experts in i-quants moved by threads");
}
}  // namespace

// `sizes` alone: what experts of several sizes add, a third of the whole
int main(int argc, char** argv) try {
    if (argc == 2 && !std::strcmp(argv[1], "vtq")) {
        vtq_slot_copy();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "sizes")) {
        slots(), sizes();
        std::printf("ds41_adapt_test: PASS (sizes alone)\n");
        return 0;
    }
    require(argc == 1, "ds41_adapt_test [sizes|vtq]");
    vtq_slot_copy();
    options();
    slots();
    conversions();
    rules();
    for (int depth : {1, 2}) {
        const auto a = traffic({depth, 0}, 80), b = traffic({depth, 1}, 80), c = traffic({depth, 2}, 80);
        require(a == b && a == c, "the copies' timing changed when an expert moved");
        const auto d = traffic({depth, 0, -1, true}, 80), e = traffic({depth, 1, -1, true}, 80);
        require(d == e && a == d, "copies queued on the cards moved other experts");
    }
    require(unfinished > 0, "no Engine left a swap under way: nothing tested");
    sizes();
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
