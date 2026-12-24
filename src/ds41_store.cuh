// FNX_DS41_STORE=MIB: more experts in the room that a stage's even cut leaves (included by ds41_prefill.cu; 0, the default: none).
//
// All experts of a stage are cut alike over its cards, in whole blocks of 32 FF columns, and one counts only where every card has its slice. So the card that is full first decides for all, and the narrow ones
// keep about a gigabyte that nobody uses. Here the next experts of the ranking are cut over the narrow cards alone, and stay. A window's router takes them for experts in VRAM (SLOT_STORE on the cards that have
// them, SLOT_ELSEWHERE on the others: ds41_kernels.hpp), and those cards make them in a second launch, in time that they would have waited at the sum. For a bulk read, the CPU pool and the exchange of experts
// they are what they were: the CPU's, in RAM.
//
// It is filled last, once an Engine has its graphs, from what the cards then have free above MIB: whatever else wants room has it first, and there may be none left. Its Engine frees it.
#pragma once
#include "ds41_adapt.hpp"
#include "ds41_impl.hpp"
#include "ds41_runtime.hpp"
#include "ds41_tier.hpp"
#include "owned.hpp"
#include <cstring>

namespace fnx {
namespace {
constexpr size_t STORE_MOST = 512;   // experts a stage
struct StoreStage {
    int lo = 0, hi = 0;
    std::vector<int> cards;               // those that hold it, by their logical numbers
    std::vector<ds41::ExpertId> experts;  // the best first
};
size_t store_slice(int blocks) { return size_t(3) * size_t(blocks) * N * 17; }   // gate, up and down as codes and scales
size_t store_room(const CardBuf& b, size_t keep, size_t slice) {                 // slices that fit above what is to stay free
    size_t free = 0, total = 0;
    ck(cudaSetDevice(b.dev), "ds41 store device"), ck(cudaMemGetInfo(&free, &total), "ds41 store room");
    return free > keep ? (free - keep) / slice : 0;
}
// The FF blocks of the i-th of n cards
int store_block(int i, int n) { return ds41::FFB * i / n; }

// Before the graphs: which cards and experts at most, the tables that the graphs read, and in which layers there is a launch
std::vector<StoreStage> store_plan(const std::vector<CardBuf*>& cards, ds41::Runtime& rt, size_t keep) {
    if (!rt.cpu_tier || !rt.mx_split || !ds41::pool_direct(rt).arena->packed8())
        throw std::runtime_error("FNX_DS41_STORE: needs the CPU pool with packed experts and the cards' in planes (FNX_DS41_MX_SPLIT=1)");
    std::vector<StoreStage> out;
    const auto rank = ds41::pool_rank(rt.plan.model);
    for (const auto& st : rt.plan.model.stages) {
        StoreStage s{st.lo, st.hi, {}, {}};
        int widest = 0;
        for (int k = st.card0; k < st.card0 + st.ncard; ++k) widest = std::max(widest, cards[size_t(k)]->ffs);
        for (int k = st.card0; k < st.card0 + st.ncard; ++k)
            if (2 * cards[size_t(k)]->ffs <= widest) s.cards.push_back(k);   // (done long before the widest in every window)
        const int n = int(s.cards.size());
        if (!n) continue;
        size_t most = STORE_MOST;
        for (int i = 0; i < n; ++i) most = std::min(most, store_room(*cards[size_t(s.cards[size_t(i)])], keep, store_slice(store_block(i + 1, n) - store_block(i, n))));
        for (const auto& e : rank)
            if (s.experts.size() < most && e.layer >= st.lo && e.layer < st.hi && !ds41::pool_has(rt, e.layer, e.expert)) s.experts.push_back(e);
        if (s.experts.empty()) continue;
        for (int i = 0; i < n; ++i) {
            CardBuf& b = *cards[size_t(s.cards[size_t(i)])];
            ck(cudaSetDevice(b.dev), "ds41 store device");
            auto& t = b.store;
            t.ffs = 32 * (store_block(i + 1, n) - store_block(i, n));
            const size_t picks = size_t(rt.prompt_rows) * TOPK;
            t.gu = dalloc<const char*>(NL * NEXP), t.dn = dalloc<const char*>(NL * NEXP);
            t.f32 = dalloc<float>(picks * 2 * size_t(t.ffs)), t.h = dalloc<int4>(picks * size_t(t.ffs + t.ffs / 8) / 16 + 1);
            t.layers.assign(NL, 0);
            for (const auto& e : s.experts) t.layers[size_t(e.layer)] = 1;
        }
        out.push_back(std::move(s));
    }
    return out;
}

// Behind the graphs, with nothing running: as many as there is room for now. The first and the last on each card are held to the file
void store_fill(const std::vector<CardBuf*>& cards, ds41::Runtime& rt, const Gguf& g, const std::vector<StoreStage>& plan, size_t keep) {
    const auto& p = rt.plan.model;
    const cpu::NumaArena& arena = *ds41::pool_direct(rt).arena;
    std::vector<ds41::ExpertId> held;
    for (const auto& s : plan) {
        const int n = int(s.cards.size());
        size_t count = s.experts.size();
        for (int k : s.cards) count = std::min(count, store_room(*cards[size_t(k)], keep, store_slice(cards[size_t(k)]->store.ffs / 32)));
        for (int i = 0; i < n && count; ++i) {
            CardBuf& b = *cards[size_t(s.cards[size_t(i)])];
            auto cp = p.cards[size_t(s.cards[size_t(i)])];
            cp.fb0 = store_block(i, n), cp.fb1 = store_block(i + 1, n), cp.expert = store_slice(cp.fb1 - cp.fb0);
            const size_t slice = cp.expert, dn = slice / 3 * 2;
            ck(cudaSetDevice(b.dev), "ds41 store device");
            char* mem = dalloc<char>(count * slice);
            std::vector<uint8_t> host(slice), file, want;
            std::vector<const char*> gu(size_t(NL) * NEXP), down(size_t(NL) * NEXP);
            for (size_t j = 0; j < count; ++j) {
                const auto& e = s.experts[j];
                ds41::planes_from_arena(arena, cp, e.layer, arena.slot_of(e.layer, e.expert), host.data(), host.data() + dn);
                if (!j || j + 1 == count) {
                    file.resize(slice), want.resize(slice);
                    ds41::expert_slice(g, cp, e.layer, e.expert, (char*) file.data(), (char*) file.data() + dn);
                    ds41::planes_from_blocks(file.data(), dn / 17, want.data()), ds41::planes_from_blocks(file.data() + dn, (slice - dn) / 17, want.data() + dn);
                    if (std::memcmp(host.data(), want.data(), slice)) throw std::runtime_error("ds41 store: expert " + std::to_string(e.expert) + " of layer " + std::to_string(e.layer) + " is not as in the file");
                }
                ck(cudaMemcpy(mem + j * slice, host.data(), slice, cudaMemcpyHostToDevice), "ds41 store expert");
                const size_t at = size_t(e.layer) * NEXP + size_t(e.expert);
                gu[at] = mem + j * slice, down[at] = mem + j * slice + dn;
            }
            ck(cudaMemcpy(b.store.gu, gu.data(), gu.size() * sizeof(char*), cudaMemcpyHostToDevice), "ds41 store table");
            ck(cudaMemcpy(b.store.dn, down.data(), down.size() * sizeof(char*), cudaMemcpyHostToDevice), "ds41 store table");
            ck(cudaDeviceSynchronize(), "ds41 store sync");
        }
        const auto& st = *std::find_if(p.stages.begin(), p.stages.end(), [&](const ds41::StagePlan& x) { return x.lo == s.lo; });
        for (int k = st.card0; count && k < st.card0 + st.ncard; ++k) {   // the slot tables last: from here on a window finds them
            CardBuf& b = *cards[size_t(k)];
            const int here = std::count(s.cards.begin(), s.cards.end(), k) ? ds41::SLOT_STORE : ds41::SLOT_ELSEWHERE;
            ck(cudaSetDevice(b.dev), "ds41 store device");
            for (size_t j = 0; j < count; ++j) ck(cudaMemcpy(b.ec.slot_of + size_t(s.experts[j].layer) * NEXP + s.experts[j].expert, &here, sizeof here, cudaMemcpyHostToDevice), "ds41 store slots");
            ck(cudaDeviceSynchronize(), "ds41 store sync");
        }
        held.insert(held.end(), s.experts.begin(), s.experts.begin() + std::ptrdiff_t(count));
        std::string on;
        for (int k : s.cards) on += (on.empty() ? "" : ", ") + std::to_string(k);
        std::fprintf(stderr, "ds41 store: %zu more experts of layers %d to %d on cards %s, %.0f MiB each; %zu MiB to stay free there\n", count, s.lo, s.hi - 1, on.c_str(),
                     double(count * store_slice(cards[size_t(s.cards[0])]->store.ffs / 32)) / 1048576., keep >> 20);
    }
    for (const auto& e : held) ds41::adapt_leave(rt, e.layer, e.expert, true);
    own([&rt, held] { for (const auto& e : held) ds41::adapt_leave(rt, e.layer, e.expert, false); });
}
}  // namespace
}  // namespace fnx
