// Mistral 5 Flash's file contract (src/nano_model.cpp with FNX_FLASH=1) on the CPU, against the layouts of ggml-org's MXFP4 GGUF and its
// draft file (data/flash-layout, from their headers) on every card count, and against those layouts broken one way at a time. What Flash
// shares with Nano is broken in tools/nano_contract_test.cpp; here is what differs, and that a Nano file is refused.
//   make -f flash.mk bin/flash_contract_test && bin/flash_contract_test
#include "../src/model.hpp"
#include "../src/nano_layout.hpp"

#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace fnx::nano;   // the contract's names; model.hpp has some of them too, as fnx::
using fnx::T_BF16, fnx::T_F16, fnx::T_F32, fnx::T_Q4_K, fnx::T_Q8_0, fnx::Tensor;
static_assert(FNX_FLASH, "build with FNX_FLASH=1 (flash.mk)");

namespace {

int fails = 0;
void failed(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++fails;
}
const std::string DIR = std::string(FNX_DIR) + "/data/";

void passes(const std::string& name, const Layout& m, const Layout* d, int ncard, Draft want) {
    try {
        const Plan p = plan(m, d, ncard);
        // the blocks the shared code is compiled for (model.hpp) are the file's
        if ((int) p.blocks.size() != fnx::NL) failed(name + ": " + std::to_string(p.blocks.size()) + " blocks, compiled for " + std::to_string(fnx::NL));
        for (int l = 0; l < fnx::NL && l < (int) p.blocks.size(); ++l) {
            const Block& b = p.blocks[(size_t) l];
            if ((b.mixer == Mixer::MQA) != fnx::nano_mqa(l) || (b.ffn == Ffn::DENSE) != fnx::nano_dense(l) || (b.ffn == Ffn::NONE) != fnx::nano_noffn(l))
                failed(name + ": block " + std::to_string(l) + " is not the one compiled");
        }
        if (p.draft != want) failed(name + ": the draft block's source");
        int gh = 0, q = 0, fe = 0, fd = 0, v = 0;
        for (const CardSplit& c : p.cards) {
            if (c.gh0 != gh || c.q0 != q || c.fe0 != fe || c.fd0 != fd || c.v0 != v) failed(name + ": the cards' runs do not join");
            if (c.gh1 <= c.gh0 || c.q1 <= c.q0 || c.fe1 <= c.fe0 || c.fd1 <= c.fd0 || c.fe0 % 32 || c.fd0 % 32) failed(name + ": an empty or unaligned run");
            gh = c.gh1, q = c.q1, fe = c.fe1, fd = c.fd1, v = c.v1;
        }
        if ((int) p.cards.size() != ncard || gh != GH || q != NQH || fe != FFE || fd != FFD || v != VOCAB) failed(name + ": the runs do not cover the model");
    } catch (const std::exception& e) {
        failed(name + ": refused: " + e.what());
    }
}
void refused(const std::string& name, const Layout& m, const Layout* d, const std::string& want) {
    try {
        plan(m, d, 6);
        failed(name + ": passed, want '" + want + "'");
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(want) == std::string::npos) failed(name + ": refused without '" + want + "': " + e.what());
    }
}

void small_values() {
    const uint16_t half[3] = {0x3f80, 0xbe80, 0x0000};   // 1, -0.25, 0
    const float whole[3] = {1.0f, -0.25f, 0.0f};
    Tensor t;
    t.name = "t", t.type = T_BF16, t.ne[0] = 3, t.data = (const uint8_t*) half, t.nbytes = 6;
    if (values(t, 3) != std::vector<float>(whole, whole + 3)) failed("BF16 values");
    t.type = T_F32, t.data = (const uint8_t*) whole, t.nbytes = 12;
    if (values(t, 3) != std::vector<float>(whole, whole + 3)) failed("F32 values");
    for (int k = 0; k < 2; ++k) {
        Tensor u = t;
        if (k) u.type = T_F16, u.nbytes = 6;
        try {
            values(u, k ? 3 : 4);
            failed(k ? "F16 values read" : "a tensor of another size read");
        } catch (const std::runtime_error&) {
        }
    }
}

}  // namespace

int main() {
    try {
        const Layout go = read_layout(DIR + "flash-layout/ggml-org-MXFP4.txt"), dr = read_layout(DIR + "flash-layout/ggml-org-mtp-MXFP4.txt");
        for (int n : {2, 3, 4, 6, 8}) {
            const std::string c = " on " + std::to_string(n) + " cards";
            passes("ggml-org with its draft GGUF" + c, go, &dr, n, Draft::FILE);
            passes("ggml-org alone" + c, go, nullptr, n, Draft::NONE);
        }
        const auto broken = [&](const std::string& name, const std::function<void(Layout&, Layout&)>& f, const std::string& msg) {
            Layout m = go, d = dr;
            f(m, d);
            refused(name, m, &d, msg);
        };
        const std::string K = "nemochonk.";
        broken("Nano's bias on the scores", [&](Layout& m, Layout&) { m.strs[K + "router_bias_space"] = "score"; }, "router_bias_space is 'score', want 'logit'");
        broken("no decay floor", [&](Layout& m, Layout&) { m.keys.erase(K + "ssm.decay_min"), m.floats.erase(K + "ssm.decay_min"); }, "ssm.decay_min is missing, want -20");
        broken("another decay floor", [&](Layout& m, Layout&) { m.floats[K + "ssm.decay_min"] = -10; }, "ssm.decay_min is -10.000000, want -20");
        broken("a draft file without the floor", [&](Layout&, Layout& d) { d.floats.erase(K + "ssm.decay_min"); }, "draft GGUF: nemochonk.ssm.decay_min is missing");
        broken("a draft block with a shortcut norm", [](Layout&, Layout& d) { d.tensors["blk.52.ffn_pre_exp_norm.weight"] = {T_F32, {N, 1, 1, 1}}; },
               "blk.52.ffn_pre_exp_norm.weight (F32 [5632]) is not one the engine knows");
        broken("a trunk block without it", [](Layout& m, Layout&) { m.tensors.erase("blk.4.ffn_pre_exp_norm.weight"); }, "no tensor blk.4.ffn_pre_exp_norm.weight");
        broken("a Q8_0 stream mix", [](Layout& m, Layout&) { m.tensors["blk.7.hc_attn_mix.weight"].type = T_Q8_0; }, "blk.7.hc_attn_mix.weight is Q8_0, want F32, F16 or BF16");
        broken("Nano's latent width", [](Layout& m, Layout&) { m.tensors["blk.9.ffn_latent_down.weight"].ne[1] = 768; }, "blk.9.ffn_latent_down.weight is [5632, 768], want [5632, 1536]");
        broken("Q4_K experts", [](Layout& m, Layout&) { m.tensors["blk.4.ffn_up_exps.weight"].type = T_Q4_K; }, "blk.4.ffn_up_exps.weight is Q4_K, want MXFP4");
        broken("a draft file of other blocks", [&](Layout&, Layout& d) { d.arrays[K + "attention.head_count_kv"][2] = 1; }, "attention.head_count_kv: block 2 differs");
        {   // the five-block test model tools/gguf_cut.py makes: the draft block inside, as block 5. This build's blocks are not compared with it
            Layout c = go;
            for (auto it = c.tensors.begin(); it != c.tensors.end();)
                it = it->first.rfind("blk.", 0) == 0 && std::stoi(it->first.substr(4)) >= 5 ? c.tensors.erase(it) : std::next(it);
            for (const auto& [n, t] : dr.tensors)
                if (n.rfind("blk.52.", 0) == 0) c.tensors["blk.5." + n.substr(7)] = t;
            for (const char* k : {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"}) {
                const std::vector<int64_t>& v = dr.arrays.at(K + k);
                std::vector<int64_t> w(v.begin(), v.begin() + 5);
                w.push_back(v.back());
                c.arrays[K + k] = w;
            }
            c.ints[K + "block_count"] = 6, c.ints[K + "nextn_predict_layers"] = 1, c.keys.insert(K + "nextn_predict_layers");
            const Plan p = plan(c, nullptr, 4);
            if (p.pattern() != "G-G-G.AEGE" || p.draft != Draft::MAIN || p.draft_block != 5) failed("the five-block model: " + p.pattern());
        }
        const Layout nano = read_layout(DIR + "nano-layout/ggml-org-MXFP4.txt");
        refused("Nano's file", nano, nullptr, "flash: the GGUF is not the Flash the engine is written for");
        small_values();
    } catch (const std::exception& e) {
        failed(std::string("threw: ") + e.what());
    }
    if (fails) return std::printf("flash_contract_test: %d failed\n", fails), 1;
    std::printf("flash_contract_test: ok\n");
    return 0;
}
