// Model-free reference for DS41 expert movement. The CUDA build uses the same transaction and the production
// pinned allocator/copies on one device, with separate allocations for every logical card.
#include "../src/ds41_migration.hpp"
#include "../src/gguf_layout.hpp"
#ifdef FNX_DS41_MIGRATION_GPU
#include "../src/ds41_migration_cuda.cuh"
#endif
#include <cstdio>
#include <cstdlib>
#include <utility>

#ifndef FNX_DS41_MIGRATION_GPU
namespace {
size_t heap_allocations = 0;
}
void* operator new(size_t bytes) {
    ++heap_allocations;
    if (void* p = std::malloc(std::max(bytes, size_t(1)))) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete[](p); }
#endif

namespace {
using namespace fnx;
using namespace fnx::ds41;
using fnx::tier::Swap;

constexpr int mx = 17;
constexpr size_t mx_unit = size_t(N) * mx;
constexpr int card_count = FNX_NCARD;
constexpr int cut = card_count > 4 ? L0_DEFAULT : NL;
constexpr std::array<int, (card_count > 4 ? 4 : 2)> layers =
#if FNX_NCARD > 4
    {1, 2, 29, 31};
#else
    {1, 2};
#endif

void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

template<class Run>
void require_error(Run run, const char* what) {
    try { run(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(what);
}

const Plan& test_plan() {
    static const Plan p = [] {
        const std::string dir = std::string(FNX_DIR) + "/data/ds41-layout/";
        const auto main = read_layout(dir + "unsloth-UD-Q4_K_XL.txt");
        const auto engram = read_layout(dir + "maya-engram-Q6_K.txt");
        const auto draft = read_layout(dir + "dspark-BF16.txt");
        const auto base = plan(main, &engram, &draft, stages_for(card_count, L0_DEFAULT),
                               card_count == 8 ? example_eight_cards() : std::vector<Card>{});
        const int owner = card_count == 8 ? 0 : card_count == 6 ? 5 : 1;
        const auto load = load_plan(base, main, 4096, 6, {}, owner, 72 << 20);
        const auto& before = base.cards[owner];
        const auto& after = load.model.cards[owner];
        require(after.fb1 - after.fb0 < before.fb1 - before.fb0, "DSpark did not change its owner's FF slice");
        return load.model;
    }();
    return p;
}

// Independent byte reference. Byte 0 of every block is its own E8M0 scale.
uint8_t weight(int l, int e, int m, int row, int block, int byte) {
    uint32_t h = uint32_t(((l * NEXP + e) * 3 + m) * N + row);
    h = (h ^ (uint32_t(block) * 0x9e3779b9u + uint32_t(byte))) * 0x85ebca6bu;
    return uint8_t(((h ^ (h >> 13)) * 0xc2b2ae35u) >> 24);
}

void native(uint8_t* dst, int l, int e, int matrix) {
    const int rows = matrix == 2 ? N : FF, blocks = matrix == 2 ? FFB : N / 32;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < blocks; ++b)
            for (int x = 0; x < mx; ++x)
                *dst++ = weight(l, e, matrix, r, b, x);
}

void reference_card(uint8_t* dst, const CardPlan& cp, int l, int e, int m) {
    const int rows = m == 2 ? N : cp.fb1 * 32, blocks = m == 2 ? cp.fb1 : N / 32;
    for (int r = m == 2 ? 0 : cp.fb0 * 32; r < rows; ++r)
        for (int b = m == 2 ? cp.fb0 : 0; b < blocks; ++b)
            for (int x = 0; x < mx; ++x)
                *dst++ = weight(l, e, m, r, b, x);
}

struct Storage {
    static void release(void* ptr) noexcept {
#ifdef FNX_DS41_MIGRATION_GPU
        cudaFree(ptr);
#else
        std::free(ptr);
#endif
    }
    std::unique_ptr<void, decltype(&release)> memory{nullptr, &release};
    explicit Storage(size_t bytes) {
#ifdef FNX_DS41_MIGRATION_GPU
        void* ptr = nullptr;
        MigrationCuda::check(cudaMalloc(&ptr, bytes), "test device allocation");
#else
        void* ptr = std::malloc(bytes);
        if (!ptr) throw std::bad_alloc();
#endif
        memory.reset(ptr);
    }
    uint8_t* get() const { return static_cast<uint8_t*>(memory.get()); }

    static void write(void* dst, const void* src, size_t bytes) {
#ifdef FNX_DS41_MIGRATION_GPU
        MigrationCuda::check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "test initial upload");
#else
        std::memcpy(dst, src, bytes);
#endif
    }
    static void read(void* dst, const void* src, size_t bytes) {
#ifdef FNX_DS41_MIGRATION_GPU
        MigrationCuda::check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "test readback");
#else
        std::memcpy(dst, src, bytes);
#endif
    }
};

#ifdef FNX_DS41_MIGRATION_GPU
struct ProbeRow {
    int slot;
    uint8_t gate, up, down;
};

__global__ void probe_rows(MigrationTables tables, int layer, size_t plane, ProbeRow* out) {
    const int e = threadIdx.x, at = layer * NEXP + e;
    const int slot = static_cast<const int*>(tables.slots)[at];
    const auto* gu = reinterpret_cast<const uint8_t*>(static_cast<const char* const*>(tables.gu)[at]);
    const auto* down = reinterpret_cast<const uint8_t*>(static_cast<const char* const*>(tables.down)[at]);
    out[e] = {slot, gu ? gu[0] : uint8_t{}, gu ? gu[plane] : uint8_t{}, down ? down[0] : uint8_t{}};
}

struct StreamProbe {
    Storage output{3 * sizeof(ProbeRow)};
    cudaStream_t stream = nullptr;
    StreamProbe() { MigrationCuda::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "test probe stream"); }
    ~StreamProbe() { cudaStreamDestroy(stream); }

    void check(MigrationTables tables, int l, int slot, int expert, const CardPlan& cp) {
        probe_rows<<<1, 3, 0, stream>>>(tables, l, cp.expert / 3, reinterpret_cast<ProbeRow*>(output.get()));
        MigrationCuda::check(cudaGetLastError(), "test residency probe launch");
        MigrationCuda::check(cudaStreamSynchronize(stream), "test residency probe sync");
        std::array<ProbeRow, 3> rows;
        Storage::read(rows.data(), output.get(), sizeof(rows));
        for (int e = 0; e < int(rows.size()); ++e) {
            const auto& row = rows[e];
            require(row.slot == (e == expert ? slot : -1), "GPU consumer saw a stale slot");
            if (e == expert) {
                require(row.gate == weight(l, e, 0, cp.fb0 * 32, 0, 0) &&
                        row.up == weight(l, e, 1, cp.fb0 * 32, 0, 0) &&
                        row.down == weight(l, e, 2, 0, cp.fb0, 0), "GPU consumer saw stale scale bytes");
            }
        }
    }
};
#endif

struct Workspace {
    enum Mode { ok, no_heap, no_pin, bad_alignment };
    static inline Mode mode = ok;
    static inline size_t live = 0, allocations = 0, bytes = 0;
    static inline uint8_t* raw = nullptr;

    static uint8_t* allocate(size_t n) {
        if (mode == no_heap) throw std::bad_alloc();
        if (mode == no_pin) throw std::runtime_error("injected portable pin failure");
        require(!raw, "workspace allocation growth");
#ifdef FNX_DS41_MIGRATION_GPU
        raw = MigrationCuda::allocate(n);
#else
        raw = static_cast<uint8_t*>(std::malloc(n + (mode == bad_alignment)));
        if (!raw) throw std::bad_alloc();
#endif
        std::memset(raw, 0xcd, n);
        ++allocations;
        ++live;
        bytes = n;
        return raw + (mode == bad_alignment);
    }

    static void release(uint8_t*) noexcept {
#ifdef FNX_DS41_MIGRATION_GPU
        MigrationCuda::release(raw);
#else
        std::free(raw);
#endif
        raw = nullptr;
        --live;
    }
};

struct Copies {
    int moves = 0, tables = 0, fail_move = -1, fail_table = -1;
#ifdef FNX_DS41_MIGRATION_GPU
    MigrationCuda cuda;
#endif
    void select(int device) {
#ifdef FNX_DS41_MIGRATION_GPU
        cuda.select(device);
#else
        (void)device;
#endif
    }
    void download(void* dst, const void* src, size_t n, const char* what) {
        if (++moves == fail_move) throw std::runtime_error("injected demotion copy failure");
#ifdef FNX_DS41_MIGRATION_GPU
        cuda.download(dst, src, n, what);
#else
        (void)what;
        std::memcpy(dst, src, n);
#endif
    }
    void upload(void* dst, const void* src, size_t n, const char* what) {
        if (std::strstr(what, "flip")) {
            if (++tables == fail_table) throw std::runtime_error("injected publication failure");
        } else if (++moves == fail_move) {
            throw std::runtime_error("injected promotion copy failure");
        }
#ifdef FNX_DS41_MIGRATION_GPU
        cuda.upload(dst, src, n, what);
#else
        std::memcpy(dst, src, n);
#endif
    }
};

tier::HeatOpts heat_options() {
    tier::HeatOpts opts;
    opts.margin = 2;
    opts.plus = 4;
    return opts;
}

struct Fixture {
    LoadPlan plan;
    std::vector<LoadedCard> cards{card_count};
    std::vector<Storage> buffers;
    std::array<MigrationTables, card_count> tables{};
#ifdef FNX_DS41_MIGRATION_GPU
    StreamProbe probe;
#endif
    std::unique_ptr<cpu::NumaArena> arena;
    std::unique_ptr<Migration> migration;
    std::unique_ptr<tier::Admission> actual, baseline;
    std::vector<Swap> swaps;
    std::vector<uint32_t> heat = std::vector<uint32_t>(migration_entries);
    std::array<std::array<int, 2>, NL> cold{};
    std::array<int, NL> resident{};
    std::vector<uint8_t> expected = std::vector<uint8_t>(3 * mx_unit * FFB);
    std::vector<uint8_t> observed = std::vector<uint8_t>(expected.size());

    Fixture() {
        plan.model = test_plan();
        plan.slices.resize(card_count);
        plan.resident.assign(NL, std::vector<char>(NEXP));
        // Layers without fixture data are completely resident in the policy, hence cannot swap.
        for (int l = 0; l < NL; ++l) plan.resident[l].assign(NEXP, 1);
        std::vector<int> slots(NL, 0);
        for (int l : layers) {
            plan.resident[l].assign(NEXP, 0);
            plan.resident[l][0] = 1;
            slots[l] = 2;
            cold[l] = {1, 2};
        }
        cpu::AllocOpts opts;
        opts.hugetlb = opts.thp = false;
        opts.touch_threads = 1;
        const int node = cpu::topology().nodes.at(0);
        arena = std::make_unique<cpu::NumaArena>(cpu::ExpertShape{N, FF, N, NEXP}, std::vector<int>{node, node}, slots, opts);
        for (int l : layers)
            for (int slot = 0; slot < 2; ++slot) {
                const size_t plane = mx_unit * FFB;
                for (int m = 0; m < 3; ++m) native(expected.data() + m * plane, l, cold[l][slot], m);
                arena->fill(l, slot, expected.data(), expected.data() + plane, expected.data() + 2 * plane);
                arena->set_slot(l, cold[l][slot], slot);
            }
        const auto& p = plan.model;
        for (int k = 0; k < card_count; ++k) {
            auto& lc = cards[k];
            lc.logical = k;
            lc.slot_of.assign(migration_entries, -1);
            const auto& cp = p.cards[k];
            const auto& stage = p.stages[cp.stage];
            const size_t plane = cp.expert / 3;
            // A non-routed entry precedes the routed suffix in both views.
            plan.slices[k].push_back({"dense"});
            lc.tensors.push_back({plan.slices[k][0]});
            for (int l : layers) {
                if (l < stage.lo || l >= stage.hi) continue;
                lc.slot_of[l * NEXP] = int(lc.experts.size());
                auto* ptr = buffers.emplace_back(cp.expert).get();
                lc.experts.push_back({l, 0, ptr, ptr + 2 * plane});
                const char* suffix[] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
                for (int m = 0; m < 3; ++m) {
                    Slice slice;
                    slice.name = "blk." + std::to_string(l) + "." + suffix[m];
                    slice.layer = l;
                    slice.expert = 0;
                    slice.bytes = plane;
                    if (m < 2) {
                        slice.r0 = cp.fb0 * 32;
                        slice.rows = (cp.fb1 - cp.fb0) * 32;
                        slice.cols = N;
                    } else {
                        slice.rows = N;
                        slice.c0 = cp.fb0 * 32;
                        slice.cols = (cp.fb1 - cp.fb0) * 32;
                    }
                    plan.slices[k].push_back(slice);
                    lc.tensors.push_back({slice, T_MXFP4, ptr + m * plane});
                    reference_card(expected.data(), cp, l, 0, m);
                    Storage::write(ptr + m * plane, expected.data(), plane);
                }
            }
            Migration::check_card(plan, k, lc);
            auto* slots_device = buffers.emplace_back(migration_entries * sizeof(int)).get();
            auto* gu_device = buffers.emplace_back(migration_entries * sizeof(char*)).get();
            auto* dn_device = buffers.emplace_back(migration_entries * sizeof(char*)).get();
            tables[k] = {slots_device, gu_device, dn_device};
            std::vector<const char*> gu(migration_entries), dn(migration_entries);
            for (const auto& ex : lc.experts) {
                gu[ex.layer * NEXP] = static_cast<const char*>(ex.gu);
                dn[ex.layer * NEXP] = static_cast<const char*>(ex.down);
            }
            Storage::write(slots_device, lc.slot_of.data(), migration_entries * sizeof(int));
            Storage::write(gu_device, gu.data(), migration_entries * sizeof(char*));
            Storage::write(dn_device, dn.data(), migration_entries * sizeof(char*));
        }
        migration = std::make_unique<Migration>(p, Workspace::allocate, Workspace::release);
        actual = std::make_unique<tier::Admission>(plan.resident, heat_options());
        baseline = std::make_unique<tier::Admission>(plan.resident, heat_options());
        swaps.reserve(heat_options().inflight);
#ifdef FNX_DS41_MIGRATION_GPU
        MigrationCuda::check(cudaDeviceSynchronize(), "test initial tables sync");
#endif
    }

    void expect_cold_maps() const {
        for (int l : layers) {
            require(arena->slot_of(l, resident[l]) == -1, "resident expert still in cold slot");
            for (int s = 0; s < 2; ++s) {
                require(arena->expert_of(l, s) == cold[l][s] && arena->slot_of(l, cold[l][s]) == s, "cold slot changed");
            }
        }
    }

    void step(Copies& copies, size_t expected_swaps) {
        const auto heap_before = Workspace::allocations;
#ifndef FNX_DS41_MIGRATION_GPU
        const auto cpp_before = heap_allocations;
#endif
        actual->window(heat.data(), 1);
        actual->tick(swaps);
#ifndef FNX_DS41_MIGRATION_GPU
        require(heap_allocations == cpp_before, "reused policy tick allocated");
#endif
        baseline->window(heat.data(), 1);
        const auto reference = baseline->tick();
        require(reference.size() == expected_swaps && swaps.size() == reference.size(), "policy swap count");
        std::array<bool, 2> dirty{};
        int expected_copies = 0;
        for (size_t i = 0; i < reference.size(); ++i) {
            const auto b = reference[i], a = swaps[i];
            require(b.layer == a.layer && b.in == a.in && b.out == a.out, "policy swap order");
            require(resident[b.layer] == b.out, "baseline demotion");
            auto& ram = cold[b.layer];
            const auto it = std::find(ram.begin(), ram.end(), b.in);
            require(it != ram.end(), "baseline promotion");
            *it = b.out;
            resident[b.layer] = b.in;
            const int si = b.layer >= cut;
            dirty[si] = true;
            expected_copies += 4 * plan.model.stages[si].ncard;
            baseline->finish(b);
        }
#ifndef FNX_DS41_MIGRATION_GPU
        const auto cpp_move_before = heap_allocations;
#endif
        const auto move_before = copies.moves, table_before = copies.tables;
        migration->run(plan, cards, *arena, *actual, swaps, copies, [&](size_t k) {
            require(copies.moves - move_before == expected_copies, "published before all weight transfers");
            require(plan.resident == baseline->residents(), "published before the host placement was committed");
            expect_cold_maps();
            for (const auto sw : reference) {
                const int slot = arena->slot_of(sw.layer, sw.out);
                require(arena->unit(0, sw.layer, 0, 0, slot)[0] == weight(sw.layer, sw.out, 0, 0, 0, 0),
                        "published before cold writeback");
            }
            return tables[k];
        }, [](TickPart) {});
#ifndef FNX_DS41_MIGRATION_GPU
        require(heap_allocations == cpp_move_before, "migration or publication allocated");
#endif
        require(Workspace::allocations == heap_before && Workspace::live == 1, "migration workspace grew");
        require(actual->residents() == baseline->residents() && plan.resident == baseline->residents(), "residency mismatch");
        require(copies.moves - move_before == expected_copies, "weight copy count");
        require(copies.tables - table_before == 3 * (4 * dirty[0] + (card_count - 4) * dirty[1]), "more than one publication per changed card");
        verify();
        std::fill(heat.begin(), heat.end(), 0);
    }

    void verify() {
#ifdef FNX_DS41_MIGRATION_GPU
        // Read the device publication from a nonblocking stream before any default-stream readback.
        for (int k = 0; k < card_count; ++k) {
            const auto& cp = plan.model.cards[k];
            const auto& stage = plan.model.stages[cp.stage];
            int slot = 0;
            for (int l : layers)
                if (l >= stage.lo && l < stage.hi) probe.check(tables[k], l, slot++, resident[l], cp);
        }
#endif
        expect_cold_maps();
        for (int l : layers)
            for (int s = 0; s < 2; ++s)
                for (int p = 0; p < arena->parts(); ++p)
                    for (int m = 0; m < 3; ++m)
                        for (int b = 0; b < arena->nbp(p); ++b) {
                            const auto* unit = arena->unit(p, l, m, b, s);
                            const int global = arena->b0(p) + b;
                            for (int r = 0; r < (m == 2 ? N : 32); ++r)
                                for (int block = 0; block < (m == 2 ? 1 : N / 32); ++block)
                                    for (int x = 0; x < mx; ++x)
                                        require(*unit++ == weight(l, cold[l][s], m, m == 2 ? r : 32 * global + r,
                                                                  m == 2 ? global : block, x), "cold byte mismatch");
                        }
        std::vector<int> slots(migration_entries);
        std::vector<const char*> gu(migration_entries), down(migration_entries);
        for (int k = 0; k < card_count; ++k) {
            const auto& cp = plan.model.cards[k];
            const auto& stage = plan.model.stages[cp.stage];
            const auto& lc = cards[k];
            Storage::read(slots.data(), tables[k].slots, slots.size() * sizeof(int));
            Storage::read(gu.data(), tables[k].gu, gu.size() * sizeof(char*));
            Storage::read(down.data(), tables[k].down, down.size() * sizeof(char*));
            int slot = 0;
            for (int l = 0; l < NL; ++l) {
                const bool in_stage = l >= stage.lo && l < stage.hi;
                const bool tracked = std::find(layers.begin(), layers.end(), l) != layers.end();
                for (int e = 0; e < NEXP; ++e) {
                    const int id = l * NEXP + e;
                    const bool hot = in_stage && tracked && resident[l] == e;
                    require(slots[id] == (hot ? slot : -1) && slots[id] == lc.slot_of[id], "GPU/host slot map mismatch");
                    require(gu[id] == (hot ? lc.experts[slot].gu : nullptr) &&
                            down[id] == (hot ? lc.experts[slot].down : nullptr), "GPU pointer row mismatch");
                }
                if (!in_stage || !tracked) continue;
                const auto& expert = lc.experts[slot++];
                require(expert.layer == l && expert.expert == resident[l], "loader expert row mismatch");
                const size_t plane = cp.expert / 3;
                for (int m = 0; m < 3; ++m) {
                    const auto* ptr = m == 2 ? static_cast<const uint8_t*>(expert.down) :
                                               static_cast<const uint8_t*>(expert.gu) + m * plane;
                    reference_card(expected.data(), cp, l, resident[l], m);
                    Storage::read(observed.data(), ptr, plane);
                    require(std::memcmp(expected.data(), observed.data(), plane) == 0, "GPU weight/scale byte mismatch");
                }
            }
            require(plan.slices[k].front().expert == -1 && lc.tensors.front().slice.expert == -1, "dense metadata changed");
            Migration::check_card(plan, k, lc);
        }
    }
};

void parity() {
    Fixture f;
    size_t max_pack = 0;
    for (const auto& cp : f.plan.model.cards)
        max_pack = std::max(max_pack, 3 * mx_unit * size_t(cp.fb1 - cp.fb0));
    require(Workspace::bytes == EXPERT_BYTES + max_pack + migration_entries * (sizeof(int) + 2 * sizeof(char*)),
            "staging byte accounting");
    require(Workspace::bytes <= 2 * EXPERT_BYTES + migration_entries * (sizeof(int) + 2 * sizeof(char*)),
            "staging exceeds bounded payload");
    Copies copies;
    f.step(copies, 0);
    f.heat[layers[0] * NEXP + 1] = 64;
    f.step(copies, 1);
    for (size_t i = 0; i < layers.size(); ++i) f.heat[layers[i] * NEXP + (i == 0 ? 0 : 2)] = 4096;
    f.step(copies, layers.size());
    for (size_t i = 0; i < layers.size(); ++i) f.heat[layers[i] * NEXP + (i == 0 ? 1 : 0)] = 262144;
    f.step(copies, layers.size());
    f.step(copies, 0);
}

#ifndef FNX_DS41_MIGRATION_GPU
void allocation_failures() {
    const auto plan = test_plan();
    if (card_count == 8) {
        auto oversized = plan;
        // Cover all 40 layers and 72 blocks per stage, but exceed the publication mask.
        oversized.stages.back().hi = NL - 1;
        StagePlan extra;
        extra.lo = NL - 1;
        extra.hi = NL;
        extra.card0 = 8;
        extra.ncard = 1;
        oversized.stages.push_back(extra);
        CardPlan ninth;
        ninth.stage = 2;
        ninth.fb1 = FFB;
        ninth.expert = EXPERT_BYTES;
        oversized.cards.push_back(ninth);
        require_error([&] { Migration::bytes_for(oversized); }, "nine-card staging accepted");
    }
    for (auto mode : {Workspace::no_heap, Workspace::no_pin, Workspace::bad_alignment}) {
        Workspace::mode = mode;
        require_error([&] { Migration m(plan, Workspace::allocate, Workspace::release); }, "failed staging accepted");
        require(Workspace::live == 0 && !Workspace::raw, "failed staging leaked");
    }
    Workspace::mode = Workspace::ok;
}

void transaction_failure(int move, int table) {
    Fixture f;
    Copies copies;
    copies.fail_table = table;
    copies.fail_move = move;
    for (int l : layers) f.heat[l * NEXP + 1] = 64;
    require_error([&] { f.step(copies, layers.size()); }, "injected transaction failure did not propagate");
    require_error([&] { f.migration->require_healthy(); }, "failed Model remained runnable");
    const int moves = copies.moves, tables = copies.tables;
    require_error([&] {
        f.migration->run(f.plan, f.cards, *f.arena, *f.actual, {}, copies,
                         [&](size_t k) { return f.tables[k]; }, [](TickPart) {});
    }, "failed Model accepted another tick");
    require(moves == copies.moves && tables == copies.tables && Workspace::live == 1, "failed transaction reused staging");
    f.migration.reset();
    require(Workspace::live == 0, "failed Model teardown leaked staging");
}
#endif
}  // namespace

int main() {
    try {
        parity();
        require(Workspace::live == 0, "normal Model teardown leaked staging");
#ifndef FNX_DS41_MIGRATION_GPU
        allocation_failures();
        transaction_failure(5, -1);  // demotion on the second card, after a completed overwrite
        transaction_failure(4, -1);  // promotion down, after promotion GU
        transaction_failure(-1, 2);  // second publication copy
        if (card_count == 8) transaction_failure(-1, 24);  // final table on logical card 7
        require(Workspace::live == 0, "failed Model teardown leaked staging");
#endif
        std::printf("PASS: DS41 migration on %d logical cards\n", card_count);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DS41 migration: %s\n", e.what());
        return 1;
    }
}
