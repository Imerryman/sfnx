#pragma once

#include <tuple>

#include "ds41_vtq_units_test.hpp"
#include "../src/ds41_iq_prices.hpp"
#include "../src/ds41_model.hpp"
#include "../src/ds41_vtq_format.hpp"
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
    const auto mx_file = read_layout(dir + "unsloth-UD-Q4_K_XL.txt");
    const auto mx_donor = read_layout(dir + "maya-engram-Q6_K.txt");
    const auto stages = stages_for(8, 20);
    const std::vector<Card> inventory = {
        {0, 0, 32ull << 30}, {1, 0, 32ull << 30}, {2, 0, 16ull << 30}, {3, 0, 16ull << 30},
        {4, 1, 32ull << 30}, {5, 1, 32ull << 30}, {6, 1, 16ull << 30}, {7, 1, 16ull << 30},
    };
    const auto p = plan(core, nullptr, nullptr, stages, inventory);
    const auto mx = plan(mx_file, &mx_donor, nullptr, stages, inventory);
    require(experts_mxfp4(mx) && p.ratios == mx.ratios && p.blocks.size() == mx.blocks.size(),
            "VTQ compression ratios match the MXFP4 core");
    const auto block_fields = [](const Block& b) {
        return std::tie(b.ratio, b.kv_src, b.idx_src, b.kv_own, b.idx_own, b.cand_src, b.cand_use, b.engram);
    };
    for (size_t l = 0; l < p.blocks.size(); ++l)
        require(block_fields(p.blocks[l]) == block_fields(mx.blocks[l]), "VTQ block topology matches the MXFP4 core");
    require(std::tie(p.eps, p.hc_eps, p.expert_scale, p.clamp_exp, p.clamp_shexp) ==
            std::tie(mx.eps, mx.hc_eps, mx.expert_scale, mx.clamp_exp, mx.clamp_shexp),
            "VTQ eps, expert scale and clamps match the MXFP4 core");
    require(std::tie(p.rope_base, p.crope_base, p.yarn_factor, p.yarn_beta_fast, p.yarn_beta_slow, p.yarn_orig, p.ctx_train) ==
            std::tie(mx.rope_base, mx.crope_base, mx.yarn_factor, mx.yarn_beta_fast, mx.yarn_beta_slow, mx.yarn_orig, mx.ctx_train),
            "VTQ RoPE and YaRN match the MXFP4 core");
    require(std::tie(p.eg_mult, p.eg_vocab, p.eg_off, p.eg_pad_token) ==
            std::tie(mx.eg_mult, mx.eg_vocab, mx.eg_off, mx.eg_pad_token),
            "VTQ Engram layout and multipliers match the MXFP4 core");

    constexpr std::pair<const char*, const char*> names[] = {
        {"attn_sink", "attn_sinks.weight"},
        {"attn_kv_norm.weight", "attn_kv_a_norm.weight"},
        {"attn_o_a.weight", "attn_output_a.weight"},
        {"attn_o_b.weight", "attn_output_b.weight"},
        {"indexer.q_b.weight", "indexer.attn_q_b.weight"},
        {"indexer.weights_proj.weight", "indexer.proj.weight"},
        {"indexer.k.weight", "indexer.attn_k.weight"},
        {"ffn_gate_inp.bias", "exp_probs_b.bias"},
        {"ffn_gate_inp.bias_vl", "exp_probs_b_vl.bias"},
        {"hc_attn_fn", "hc_attn_fn.weight"},
        {"hc_attn_base", "hc_attn_base.weight"},
        {"hc_attn_scale", "hc_attn_scale.weight"},
        {"hc_ffn_fn", "hc_ffn_fn.weight"},
        {"hc_ffn_base", "hc_ffn_base.weight"},
        {"hc_ffn_scale", "hc_ffn_scale.weight"},
        {"engram_q.weight", "engram_gate.weight"},
    };
    static_assert(std::size(names) == std::size(VTQ_NAMES));
    for (const auto& [file, engine] : names) {
        const std::string source = std::string("blk.14.") + file, dest = std::string("blk.14.") + engine;
        if (vtq_tensor_name(source, false) != dest || vtq_tensor_name(dest, true) != source)
            throw std::runtime_error("VTQ tensor rename " + source + " to " + dest);
    }

    float query[] = {2.0f, -3.0f, 0.5f, -4.0f};
    const float key[] = {-4.0f, -0.5f, 8.0f, 0.0f};
    fold_vtq_engram_gate(reinterpret_cast<uint8_t*>(query), reinterpret_cast<const uint8_t*>(key), std::size(query));
    require(query[0] == -8.0f && query[1] == 1.5f && query[2] == 4.0f && query[3] == 0.0f && std::signbit(query[3]),
            "VTQ Engram gate product");
    const uint8_t bf16[] = {0x00, 0x3f, 0xc0, 0xbf, 0x01, 0x00, 0x00, 0x80};
    float embedding[4];
    bf16_embedding_row(bf16, embedding, 4);
    uint32_t embedding_bits[4];
    std::memcpy(embedding_bits, embedding, sizeof embedding_bits);
    require(embedding_bits[0] == 0x3f000000 && embedding_bits[1] == 0xbfc00000 &&
            embedding_bits[2] == 0x00010000 && embedding_bits[3] == 0x80000000, "VTQ BF16 embedding row");

    refuses([&] { plan(core, &mx_donor, nullptr, stages, inventory); }, "VTQ_T2P5 requires an FP8 Engram");
    refuses([] { check_vtq_load_options(VTQ_ARCH, true, "model.safetensors.index.json"); },
            "--vision is unsupported with VTQ_T2P5");
    refuses([] { check_vtq_draft(VTQ_DSPARK_ARCH); }, "VTQ_T2P5 DSpark sidecar");
    check_vtq_draft("dflash");
    refuses([] { check_vtq_load_options(VTQ_ARCH, false, "donor.gguf"); }, "GGUF Engram donors are unsupported");
    refuses([] { check_vtq_load_options(VTQ_ARCH, false, ""); }, "VTQ_T2P5 requires an FP8 Engram");
    check_vtq_load_options(VTQ_ARCH, false, "model.safetensors.index.json");
    check_vtq_load_options("deepseek41", true, "donor.gguf");

    const auto sample_cost = iq_prices(BulkCost{}, p.kinds_of(0), expert_bytes(p, 0));
    require(sample_cost.least_us == double(expert_bytes(p, 0)) / 133e3 &&
            sample_cost.cpu_us(1) == 465 && sample_cost.cpu_us(2) == 524 &&
            sample_cost.cpu_us(4) == 673 && sample_cost.cpu_us(8) == 963 &&
            sample_cost.cpu_us(3) == 598.5 && sample_cost.cpu_us(9) == 1035.5,
            "VTQ measured pool prices and interpolation");
    require(vtq_arena_extra_bytes(1) == 0 && vtq_arena_extra_bytes(2) == 0 &&
            vtq_arena_extra_bytes(3) == 0 && vtq_arena_extra_bytes(4) == 2 * vtq::dn_block(N),
            "VTQ RAM budget for duplicated down blocks");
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
        require(c.copied == mx.cards[i].copied && c.sliced == mx.cards[i].sliced && c.head == mx.cards[i].head &&
                loads.memory[i].weights == mx.cards[i].dense(), "VTQ dense bytes by card match the MXFP4 core");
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
                        if (sample_blocks == 0)
                            std::printf("CUDAXceed T2.5 first sample: %016llx\n",
                                        static_cast<unsigned long long>(ds41_vtq_test::hash_decoded_block(want)));
                        require(std::equal(std::begin(decoded), std::end(decoded), want),
                                "VTQ real expert decode against CUDAXceed");
#endif
                        if (sample_blocks == 0) {
#ifndef FNX_VTQ_REFERENCE
                            float decoded[vtq::BLOCK];
                            vtq::decode_block(block, decoded);
#endif
                            require(ds41_vtq_test::hash_decoded_block(decoded) == ds41_vtq_test::FIRST_SAMPLE_HASH,
                                    "VTQ first official expert block decode hash");
                        }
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
