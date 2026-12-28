#pragma once

#include "ds41_vtq_units_test.hpp"
#include "../src/ds41_model.hpp"
#include "../src/gguf_layout.hpp"

#include <cstdlib>

inline void check_vtq_layout(const std::string& dir) {
    using namespace fnx::ds41;
    using fnx::read_layout;
    using fnx::type_info;
    using fnx::T_F16;
    using fnx::T_F32;
    using fnx::T_MXFP4;
    using fnx::T_Q8_0;
    using fnx::T_VTQ_T2P5;
    namespace vtq = fnx::vtq;
    const auto require = [](bool cond, const char* what) {
        if (!cond) throw std::runtime_error(what);
    };
    const auto refuses = [&](const auto& f, const char* why) {
        try {
            f();
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(why) != std::string::npos) return;
            throw;
        }
        throw std::runtime_error(std::string("VTQ layout accepted a file with ") + why);
    };
    const std::string stem = dir + "official-VTQ-T2P5";
    const auto core = read_layout(stem + ".txt");
    const auto draft = read_layout(stem + "-dspark.txt");
    const auto stages = stages_for(8, 20);
    const std::vector<Card> inventory = {
        {0, 0, 32ull << 30}, {1, 0, 32ull << 30}, {2, 0, 16ull << 30}, {3, 0, 16ull << 30},
        {4, 1, 32ull << 30}, {5, 1, 32ull << 30}, {6, 1, 16ull << 30}, {7, 1, 16ull << 30},
    };
    const auto p = plan(core, nullptr, nullptr, stages, inventory);
    require(p.vtq_source && !p.dspark && p.roles.size() == 1 && p.roles.front().tensors == 1044 &&
            p.roles.front().files.size() == 12 && p.roles.front().absent.empty(), "VTQ core plan and shards");
    for (int l = 0; l < NL; ++l)
        require(p.kinds_of(l).vtq() && !p.kinds_of(l).mx() && expert_bytes(p, l) == 11612160,
                "VTQ layer kind and expert size");
    const auto loads = load_plan(p, core, 512, 2, {}, dspark_owner(nullptr, false, 8, 4));
    require(!loads.draft.enabled() && !loads.draft.reserve(), "VTQ 4+4 without DSpark has no draft reserve");
    for (size_t i = 0; i < p.cards.size(); ++i) {
        const auto& c = p.cards[i];
        const auto at = vtq::slot(c.fb0, c.fb1, N, N);
        require(c.expert == at.bytes && at.bytes * loads.model.stages[c.stage].resident == loads.memory[i].experts,
                "VTQ expert and card allocation sizes");
        for (const auto& s : loads.slices[i])
            if (s.expert >= 0)
                require(s.type == T_VTQ_T2P5 &&
                        s.bytes == (s.name.find("ffn_down_") == std::string::npos ? at.up : at.bytes - at.down),
                        "VTQ resident slice bytes");
    }
    require(draft.tensors.at("mtp.0.main_proj.weight").type == T_Q8_0 &&
            draft.tensors.at("mtp.2.markov_head.embed.weight").type == T_F16 &&
            draft.tensors.at("mtp.2.markov_head.head.weight").type == T_Q8_0 &&
            draft.tensors.at("mtp.2.confidence_head.proj.weight").type == T_F32,
            "VTQ DSpark projection and head types");
    refuses([&] { plan(core, nullptr, &draft, stages, inventory); }, "VTQ_T2P5 DSpark sidecar");
    const auto served_draft = read_layout(dir + "dspark-BF16.txt");
    const auto paired = plan(core, nullptr, &served_draft, stages, inventory, true);
    require(paired.dspark && paired.engram.fp8 && paired.dspark_device_weights > size_t(N) * VOCAB * 2,
            "VTQ with FP8 Engram and the 1214 dflash DSpark");
    auto q8_core = core;
    q8_core.tensors.at("token_embd.weight").type = T_Q8_0;
    const auto q8 = plan(q8_core, nullptr, &served_draft, stages, inventory, true);
    require(paired.dspark_device_weights - q8.dspark_device_weights == size_t(N) * VOCAB * (2 * 32 - 34) / 32,
            "DSpark reserves the exact BF16 embedding bytes");
    setenv("FNX_DS41_DRAFT_CARDS", "1", 1);
    setenv("FNX_DS41_DRAFT_AHEAD", "1", 1);
    setenv("FNX_DS41_DRAFT_FAST", "2", 1);
    const auto drafted = load_plan(paired, core, 8192, 1, {}, dspark_owner("4", true, 8, 4), 128ull << 20);
    unsetenv("FNX_DS41_DRAFT_CARDS");
    unsetenv("FNX_DS41_DRAFT_AHEAD");
    unsetenv("FNX_DS41_DRAFT_FAST");
    require(drafted.draft.owner == 4 && drafted.draft.tap_card == 4 && drafted.draft.weights == paired.dspark_device_weights &&
            drafted.draft.part > 0, "VTQ 4+4 DSpark owner, taps and split head");
    for (size_t i = 0; i < paired.cards.size(); ++i) {
        const auto& c = drafted.model.cards[i];
        require(c.expert == vtq::slot(c.fb0, c.fb1, N, N).bytes &&
                drafted.memory[i].total() + (i == 4 ? drafted.draft.reserve() : i > 4 ? drafted.draft.part : 0) <= paired.cards[i].usable,
                "VTQ 4+4 DSpark rebalanced expert bytes and VRAM");
    }
    auto bad_draft = served_draft;
    bad_draft.floats.at("dflash.rope.freq_base") = 160000;
    refuses([&] { plan(core, nullptr, &bad_draft, stages, inventory, true); }, "dflash.rope.freq_base");
    bad_draft = served_draft;
    ++bad_draft.sums.at("tokenizer.ggml.tokens").hash;
    refuses([&] { plan(core, nullptr, &bad_draft, stages, inventory, true); }, "tokenizer.ggml.tokens are not the main GGUF's");
    bad_draft = served_draft;
    bad_draft.tensors.at("blk.0.ffn_gate_exps.weight").type = T_VTQ_T2P5;
    refuses([&] { plan(core, nullptr, &bad_draft, stages, inventory, true); }, "VTQ_T2P5, want MXFP4");

    auto wrong = core;
    wrong.tensors.at("blk.0.ffn_down_exps.weight").type = T_MXFP4;
    refuses([&] { plan(wrong, nullptr, nullptr, stages, inventory); }, "requires VTQ_T2P5 for all three");
    wrong = core;
    wrong.tensors.at("blk.0.ffn_norm.weight").type = T_F16;
    refuses([&] { plan(wrong, nullptr, nullptr, stages, inventory); }, "ffn_norm.weight is F16, want F32");
    wrong = core;
    wrong.files.pop_back();
    wrong.tensors.erase("blk.39.ffn_up_exps.weight");
    refuses([&] { plan(wrong, nullptr, nullptr, stages, inventory); }, "incomplete VTQ_T2P5 core shard set");

    std::ifstream offsets(stem + "-offsets.tsv");
    std::ifstream samples(stem + "-samples.bin", std::ios::binary);
    require(bool(offsets) && bool(samples), "VTQ real header offsets and samples");
    std::string tag, file, name;
    uint64_t size, data0, off;
    int count;
    size_t nfile = 0, sample_blocks = 0;
    std::set<std::string> seen;
    const auto check_extent = [](uint64_t off, uint64_t bytes, uint64_t size) {
        if (off % 32 != 0) throw std::runtime_error("unaligned VTQ tensor offset");
        if (off > size || bytes > size - off) throw std::runtime_error("truncated VTQ shard");
    };
    while (offsets >> tag >> file >> size >> data0 >> count) {
        const bool is_draft = nfile == core.files.size();
        require(tag == "f" && nfile <= core.files.size() && data0 % 32 == 0 && data0 < size,
                "VTQ shard inventory");
        const auto& desc = is_draft ? draft : core;
        require(count == desc.files.at(is_draft ? 0 : nfile).held, "VTQ tensor count by shard");
        uint64_t end = data0;
        for (int i = 0; i < count; ++i) {
            require(bool(offsets >> tag >> name >> off) && tag == "t" && seen.insert(name).second,
                    "VTQ tensor inventory by shard");
            const auto& t = desc.tensors.at(name);
            const auto type = type_info(t.type);
            const uint64_t row = uint64_t(t.ne[0] / type.block) * type.bytes;
            const uint64_t expert = row * t.ne[1], bytes = expert * t.ne[2] * t.ne[3];
            require(t.ne[0] % type.block == 0 && off == (end - data0 + 31) / 32 * 32,
                    "VTQ contiguous aligned tensor intervals");
            check_extent(data0 + off, bytes, size);
            end = data0 + off + bytes;
            if ((name.find("blk.0.ffn_") == 0 && t.type == T_VTQ_T2P5) || name == "blk.39.ffn_gate_exps.weight") {
                for (int e : {0, NEXP - 1}) {
                    const uint64_t expert_start = data0 + off + uint64_t(e) * expert;
                    uint8_t block[vtq::BLOCK_BYTES];
                    for (int b = 0; b < 8; ++b) {
                        require(bool(samples.read(reinterpret_cast<char*>(block), sizeof block)) &&
                                vtq::read16(block) != 0 && expert_start + size_t(b + 1) * sizeof block <= end,
                                "VTQ real layer/expert block");
#ifdef FNX_VTQ_REFERENCE
                        float decoded[vtq::BLOCK], want[vtq::BLOCK];
                        vx::quant::vtq::dequant_block<vx::quant::vtq::kVTQ_T2P5>(block, want);
                        vtq::decode_block(block, decoded);
                        require(std::equal(std::begin(decoded), std::end(decoded), want),
                                "VTQ real expert decode against CUDAXceed");
#endif
                        ++sample_blocks;
                    }
                }
            }
        }
        require(end == size, "VTQ last tensor ends at shard size");
        refuses([&] { check_extent(data0 + off, end - data0 - off, size - 1); }, "truncated VTQ shard");
        refuses([&] { check_extent(data0 + off + 1, end - data0 - off, size); }, "unaligned VTQ tensor offset");
        ++nfile;
    }
    require(nfile == 13 && seen.size() == 1125 && sample_blocks == 64 && samples.peek() == std::char_traits<char>::eof(),
            "VTQ core and draft fixture coverage");
}
