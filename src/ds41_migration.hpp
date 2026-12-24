// The DS41 pool's drained transaction. The CUDA adapter uses blocking copies from portable pinned storage.
#pragma once

#include "ds41_model.hpp"
#include "expert_tier.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string_view>

namespace fnx::ds41 {

enum class TickPart { fence, heat_io, policy, gather, d2h, repack, h2d, writeback, publish, count };

constexpr size_t migration_entries = size_t(NL) * NEXP;
struct MigrationTables {
    void* slots;
    void* gu;
    void* down;
};

// One expert's demotion packs, one widest-card promotion pack, and one card's publication tables.
// A Model's layout and resident slot addresses are fixed across its Engines.
class Migration {
public:
    using Alloc = uint8_t* (*)(size_t);
    using Free = void (*)(uint8_t*) noexcept;

    static size_t bytes_for(const Plan& plan) {
        size_t largest = 0;
        int card = 0, layer = 0;
        for (size_t si = 0; si < plan.stages.size(); ++si) {
            const auto& stage = plan.stages[si];
            if (stage.card0 != card || stage.ncard <= 0 || stage.ncard > int(plan.cards.size()) - card ||
                stage.lo != layer || stage.hi <= layer || stage.hi > NL)
                throw std::runtime_error("ds41 migration: invalid stage range");
            int block = 0;
            for (; card < stage.card0 + stage.ncard; ++card) {
                const auto& part = plan.cards[card];
                if (part.stage != int(si) || part.fb0 != block || part.fb1 <= block || part.fb1 > FFB ||
                    part.expert != 3 * unit_bytes * size_t(part.fb1 - block))
                    throw std::runtime_error("ds41 migration: invalid MXFP4 card slice");
                block = part.fb1;
                largest = std::max(largest, part.expert);
            }
            if (block != FFB) throw std::runtime_error("ds41 migration: stage does not cover every FF block");
            layer = stage.hi;
        }
        if (card == 0 || card != int(plan.cards.size()) || card > max_cards)
            throw std::runtime_error("ds41 migration: invalid card count");
        return EXPERT_BYTES + largest + sizeof(HostTables);
    }

    Migration(const Plan& plan, Alloc alloc, Free release)
        : storage_(alloc(bytes_for(plan)), release) {
        if (!storage_ || reinterpret_cast<uintptr_t>(storage_.get()) % alignof(HostTables))
            throw std::runtime_error("ds41 migration: invalid staging allocation");
        tables_ = new (storage_.get()) HostTables;
    }

    void require_healthy() const {
        if (failed_) throw std::runtime_error("ds41 migration: an earlier tick failed; reload the Model");
    }

    // The loader appends three routed tensors per slot after the dense tensors. Check the suffix once
    // when the Engine attaches, so a swap updates the two triples and the slot by index.
    static void check_card(const LoadPlan& plan, int card, const LoadedCard& loaded) {
        const auto& slices = plan.slices.at(card);
        const auto& cp = plan.model.cards.at(card);
        const auto& stage = plan.model.stages.at(cp.stage);
        const size_t count = loaded.experts.size() * 3;
        if (loaded.slot_of.size() != migration_entries || slices.size() < count || loaded.tensors.size() < count)
            throw std::runtime_error("ds41 migration: invalid loader slot table");
        const size_t unit = cp.expert / 3;
        const int first = cp.fb0 * 32, width = (cp.fb1 - cp.fb0) * 32;
        constexpr std::array<std::string_view, 3> names{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
        for (size_t slot = 0; slot < loaded.experts.size(); ++slot) {
            const auto& ex = loaded.experts[slot];
            if (ex.layer < stage.lo || ex.layer >= stage.hi || ex.expert < 0 || ex.expert >= NEXP ||
                loaded.slot_of[ex.layer * NEXP + ex.expert] != int(slot) || !ex.gu || !ex.down)
                throw std::runtime_error("ds41 migration: invalid loaded expert slot");
            for (size_t m = 0; m < 3; ++m) {
                const auto& tensor = loaded.tensors[loaded.tensors.size() - count + 3 * slot + m];
                const auto& slice = slices[slices.size() - count + 3 * slot + m];
                const auto matches = [&](const Slice& s) {
                    return s.layer == ex.layer && s.expert == ex.expert && s.bytes == unit &&
                           s.r0 == (m == 2 ? 0 : first) && s.rows == (m == 2 ? N : width) &&
                           s.c0 == (m == 2 ? first : 0) && s.cols == (m == 2 ? width : N);
                };
                const void* address = m == 2 ? ex.down : static_cast<const uint8_t*>(ex.gu) + m * unit;
                if (!matches(slice) || !matches(tensor.slice) ||
                    slice.name.find(names[m]) == std::string::npos || tensor.slice.name != slice.name ||
                    tensor.type != T_MXFP4 || tensor.p != address)
                    throw std::runtime_error("ds41 migration: invalid loaded MXFP4 tensor triple");
            }
        }
    }

    // Copies returns only after it has finished with the supplied host bytes. Every consumer is
    // drained before this call. If any step fails, callers must refuse further windows with this Model.
    template<class Copies, class Tables, class Mark>
    void run(LoadPlan& plan, std::vector<LoadedCard>& cards, cpu::NumaArena& arena, tier::Admission& admission,
             const std::vector<tier::Swap>& swaps, Copies& copies, Tables device_tables, Mark mark) {
        require_healthy();
        try {
            if (cards.size() != plan.model.cards.size() || cards.size() > max_cards)
                throw std::runtime_error("ds41 migration: wrong publication card count");
            std::array<bool, max_cards> dirty{};
            for (auto sw : swaps) {
                const auto& stage = stage_for(plan.model, sw.layer);
                const int layer = sw.layer, in = layer * NEXP + sw.in, out = layer * NEXP + sw.out;
                const int cold = arena.slot_of(layer, sw.in);
                if (cold < 0 || arena.slot_of(layer, sw.out) != -1)
                    throw std::runtime_error("ds41 migration: invalid cold slot");
                for (int card = stage.card0; card < stage.card0 + stage.ncard; ++card) {
                    const auto& cp = plan.model.cards[card];
                    const auto& loaded = cards[card];
                    const int slot = loaded.slot_of[out];
                    if (slot < 0 || loaded.slot_of[in] != -1)
                        throw std::runtime_error("ds41 migration: invalid resident slot");
                    auto& ex = loaded.experts.at(slot);
                    const auto new_pack = promotion(cp);
                    const auto old_pack = demotion(cp);
                    const auto units = arena_units(arena, cp, layer, cold);
                    gate_up<true>(new_pack, units);
                    mark(TickPart::gather);
                    copies.select(loaded.device);
                    copies.download(old_pack.gu, ex.gu, 2 * old_pack.matrix, "pool demote GU");
                    copies.download(old_pack.down, ex.down, old_pack.matrix, "pool demote down");
                    mark(TickPart::d2h);
                    down<true>(new_pack, units);
                    mark(TickPart::repack);
                    copies.upload(ex.gu, new_pack.gu, 2 * new_pack.matrix, "pool promote GU");
                    copies.upload(ex.down, new_pack.down, new_pack.matrix, "pool promote down");
                    mark(TickPart::h2d);
                }
                // All GPU weight overwrites have completed. The cold slot stays on the same NUMA parts.
                for (int card = stage.card0; card < stage.card0 + stage.ncard; ++card) {
                    const auto& cp = plan.model.cards[card];
                    const auto pack = demotion(cp);
                    const auto units = arena_units(arena, cp, layer, cold);
                    gate_up<false>(pack, units);
                    down<false>(pack, units);
                }
                mark(TickPart::writeback);
                for (int card = stage.card0; card < stage.card0 + stage.ncard; ++card) {
                    auto& loaded = cards[card];
                    auto& planned = plan.slices[card];
                    const int slot = loaded.slot_of[out];
                    const size_t tail = 3 * (loaded.experts.size() - size_t(slot));
                    loaded.experts[slot].expert = sw.in;
                    for (size_t m = 0; m < 3; ++m) {
                        loaded.tensors[loaded.tensors.size() - tail + m].slice.expert = sw.in;
                        planned[planned.size() - tail + m].expert = sw.in;
                    }
                    loaded.slot_of[in] = slot;
                    loaded.slot_of[out] = -1;
                    dirty[card] = true;
                }
                arena.set_slot(layer, sw.in, -1);
                arena.set_slot(layer, sw.out, cold);
                admission.finish(sw);
                plan.resident[layer][sw.in] = 1;
                plan.resident[layer][sw.out] = 0;
                mark(TickPart::publish);
            }
            for (size_t card = 0; card < cards.size(); ++card) {
                if (!dirty[card]) continue;
                const auto& loaded = cards[card];
                for (size_t i = 0; i < migration_entries; ++i) {
                    const int slot = loaded.slot_of[i];
                    const auto* ex = slot < 0 ? nullptr : &loaded.experts[slot];
                    tables_->slots[i] = slot;
                    tables_->gu[i] = ex ? static_cast<const char*>(ex->gu) : nullptr;
                    tables_->down[i] = ex ? static_cast<const char*>(ex->down) : nullptr;
                }
                const auto dev = device_tables(card);
                copies.select(loaded.device);
                copies.upload(dev.gu, tables_->gu.data(), sizeof(tables_->gu), "pool GU flip");
                copies.upload(dev.down, tables_->down.data(), sizeof(tables_->down), "pool down flip");
                copies.upload(dev.slots, tables_->slots.data(), sizeof(tables_->slots), "pool slot flip");
                mark(TickPart::publish);
            }
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

private:
    static constexpr size_t mx_bytes = 17, unit_bytes = size_t(N) * mx_bytes;
    static constexpr int max_cards = 8;
    struct HostTables {
        std::array<int, migration_entries> slots;
        std::array<const char*, migration_entries> gu, down;
    };
    static_assert(3 * unit_bytes * FFB == EXPERT_BYTES && unit_bytes % alignof(HostTables) == 0);
    struct Pack {
        uint8_t *gu, *down;
        size_t matrix;
        int blocks;
    };
    using Units = std::array<std::array<uint8_t*, FFB>, 3>;
    std::unique_ptr<uint8_t, Free> storage_;
    HostTables* tables_;
    bool failed_ = false;

    static const StagePlan& stage_for(const Plan& plan, int layer) {
        for (const auto& st : plan.stages)
            if (layer >= st.lo && layer < st.hi) return st;
        throw std::runtime_error("ds41 migration: layer outside the loaded stages");
    }

    static Pack pack(uint8_t* base, const CardPlan& cp) {
        const int blocks = cp.fb1 - cp.fb0;
        const size_t matrix = size_t(blocks) * unit_bytes;
        return {base, base + 2 * matrix, matrix, blocks};
    }
    Pack promotion(const CardPlan& cp) const { return pack(storage_.get() + sizeof(HostTables) + EXPERT_BYTES, cp); }
    Pack demotion(const CardPlan& cp) const { return pack(storage_.get() + sizeof(HostTables) + size_t(cp.fb0) * 3 * unit_bytes, cp); }

    static Units arena_units(cpu::NumaArena& arena, const CardPlan& cp, int layer, int slot) {
        Units units{};
        for (int p = 0; p < arena.parts(); ++p) {
            const int first = std::max(cp.fb0, arena.b0(p)), last = std::min(cp.fb1, arena.b1(p));
            for (int block = first; block < last; ++block)
                for (int m = 0; m < 3; ++m)
                    units[m][block - cp.fb0] = arena.unit(p, layer, m, block - arena.b0(p), slot);
        }
        return units;
    }

    template<bool ToCard>
    static void gate_up(Pack pack, const Units& units) {
        for (int m = 0; m < 2; ++m)
            for (int b = 0; b < pack.blocks; ++b) {
                auto* host = pack.gu + m * pack.matrix + b * unit_bytes;
                auto* cold = units[m][b];
                if constexpr (ToCard) std::memcpy(host, cold, unit_bytes);
                else std::memcpy(cold, host, unit_bytes);
            }
    }

    template<bool ToCard>
    static void down(Pack pack, const Units& units) {
        auto* host = pack.down;
        for (int row = 0; row < N; ++row)
            for (int b = 0; b < pack.blocks; ++b, host += mx_bytes) {
                auto* cold = units[cpu::NumaArena::DOWN][b] + row * mx_bytes;
                if constexpr (ToCard) std::memcpy(host, cold, mx_bytes);
                else std::memcpy(cold, host, mx_bytes);
            }
    }
};

}  // namespace fnx::ds41
