// ds41's loader contract (src/ds41_model.cpp) on the CPU, against the layouts of the files we run (data/ds41-layout:
// Unsloth's UD-Q4_K_XL without its shard 8, Maya's Engram tables from her XS-IQ1_S set's shards 4-5, Unsloth's DSpark;
// and the shard 8 we do not keep, Unsloth's Engram table), on four cards, four plus two and four plus four, and against those layouts
// broken one way at a time, each refused with its own reason. It also holds src/model.hpp's ds41 names and card_split.hpp's tables to the build: their static_asserts
// compile here.
//   make FNX_MODEL=ds41 FNX_NCARD=4 bin/ds41_contract_test && bin/ds41_contract_test
#include "../src/ds41_model.hpp"
#include "../src/ds41_four_plus_four.hpp"
#include "../src/ds41_engram_readers.hpp"
#include "ds41_engram_fp8_test.hpp"
#include "../src/ds41_routed_tiles.hpp"
#include "../src/ds41_index_warp.hpp"
#include "../src/ds41_index_prefix.hpp"
#include "../src/ds41_score_grid.hpp"
#include "../src/ds41_window_option.hpp"
#include "../src/ds41_counts.hpp"
#include "../src/ds41_tries.hpp"
#include "../src/ds41_sets.hpp"
#include "../src/ds41_attn_tree.hpp"
#include "../src/batch_drafts.hpp"
#include "../src/ds41_copy_list.hpp"
#include "../src/ds41_load_options.hpp"
#include "../src/ds41_prefill_plan.hpp"
#include "../src/ds41_bulk_plan.hpp"
#include "../src/ds41_expert_form.hpp"
#include "../src/ds41_iq_prices.hpp"
#include "../src/ds41_busy.hpp"
#include "../src/ds41_bulk_flow.hpp"
#include "../src/ds41_crew.hpp"
#include "../src/ds41_host_cpus.hpp"
#include "../src/ds41_prompt_pipeline.hpp"
#include "../src/ds41_vision.hpp"
#include "sfnx_images.hpp"
#include "../src/ds41_route_report.hpp"
#include "../src/ds41_server_pair.hpp"
#include "../src/ds41_admit_overlap.hpp"
#include "../src/ds41_draft_cards.hpp"
#include "../src/pipe.hpp"
#include "../src/pipe_sched.hpp"
#include "../src/gguf_layout.hpp"
#include "turns.hpp"
#include "../src/model.hpp"
#include "ds41_request_diff.hpp"
#include "score_args.hpp"
#include "ds41_vtq_layout_test.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <regex>
#include <set>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <sys/wait.h>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>

// fnx's shared names (src/model.hpp) and ds41's overlap (NL, N, ...): ds41's are the test's, fnx's are named
using namespace fnx::ds41;
using fnx::FileDesc;
using fnx::Layout;
using fnx::TensorDesc;
using fnx::read_layout;
using fnx::T_IQ4_NL;
using fnx::T_MXFP4;
using fnx::T_Q4_K;
using fnx::T_Q6_K;
using fnx::T_Q8_0;

static_assert(fnx::N == fnx::ds41::N && fnx::NL == fnx::ds41::NL && fnx::NEXP == fnx::ds41::NEXP && fnx::TOPK == fnx::ds41::TOPK &&
                  fnx::FF == fnx::ds41::FF && fnx::NQH == fnx::ds41::NQH && fnx::NVH == fnx::ds41::NGRP,
              "src/model.hpp's ds41 names are ds41's");
static_assert(fnx::ds41::ncard_ok(fnx::NCARD), "the Makefile builds ds41 for 4, 6 or 8 cards");

namespace {

int fails = 0, checks = 0;
void failed(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++fails;
}

const std::string DIR = std::string(FNX_DIR) + "/data/ds41-layout/";
// the official SharedAttentionRuntime's layout of the 40 blocks (config.json compress_ratios, kv_source_layer_ids,
// index_source_layer_ids, candidate_source_layer_id), in the plan's letters
const std::string PAT = "..KrrrrrKrrrrrKrrrrrCrrrIrrrIrrrIrrrIrrr";
const std::string RATIOS = "0022222222222222222211111111111111111111000";
const char* const TABLE_ALL = "per_layer_token_embd.weight";

// Unsloth's shard 8 of the UD-Q4_K_XL set, which we do not keep (209 GB): its layout from the first MB of the file on
// the Hub, one tensor, both Engram tables' rows back to back (data/ds41-layout/unsloth-UD-Q4_K_XL-shard8.txt)
Layout shard8;
void add_shard8(Layout& m) {
    for (const auto& [name, t] : shard8.tensors) m.tensors[name] = t;
    m.files.insert(m.files.end(), shard8.files.begin(), shard8.files.end());
}

// the plan's stages and cards: runs that join and cover each stage's groups and FF blocks, the vocabulary over the
// last stage, every card some room, a stage's resident experts its tightest card's
void sound(const std::string& name, const Plan& p, size_t nstage) {
    if (p.pattern() != PAT) failed(name + ": pattern " + p.pattern());
    if (p.ratio_row() != RATIOS) failed(name + ": compress ratios " + p.ratio_row());
    if (p.stages.size() != nstage) failed(name + ": " + std::to_string(p.stages.size()) + " stages");
    size_t k = 0;
    int lo = 0;
    for (const StagePlan& s : p.stages) {
        if (s.lo != lo || s.hi <= s.lo || (int) k != s.card0) failed(name + ": the stages' layers or cards do not join");
        lo = s.hi;
        int g = 0, fb = 0, v = 0;
        int64_t least = s.experts;
        for (int c = 0; c < s.ncard; ++c, ++k) {
            const CardPlan& cp = p.cards[k];
            if (cp.g0 != g || cp.fb0 != fb || cp.v0 != v || cp.g1 <= cp.g0 || cp.fb1 <= cp.fb0) failed(name + ": a card's runs do not join");
            g = cp.g1, fb = cp.fb1, v = cp.v1;
            if (cp.room <= 0 || cp.expert == 0 || cp.dense() == 0) failed(name + ": card " + std::to_string(cp.dev) + " has no room for experts");
            least = std::min(least, cp.room);
        }
        if (g != NGRP || fb != FFB || v != (s.head ? VOCAB : 0)) failed(name + ": the runs do not cover a stage");
        if (s.resident != least || s.resident <= 0) failed(name + ": a stage's resident experts");
    }
    if (lo != NL || k != p.cards.size()) failed(name + ": the stages do not cover the model");
}

Plan passes(const std::string& name, const Layout& m, const Layout* e, const Layout* d, const std::vector<StageSpec>& st) {
    ++checks;
    try {
        Plan p = plan(m, e, d, st);
        sound(name, p, st.size());
        return p;
    } catch (const std::exception& x) {
        failed(name + ": refused: " + x.what());
        return Plan{};
    }
}

void refused(const std::string& name, const Layout& m, const Layout* e, const Layout* d, const std::vector<StageSpec>& st,
             const std::string& want) {
    ++checks;
    try {
        plan(m, e, d, st);
        failed(name + ": passed, want '" + want + "'");
    } catch (const std::exception& x) {
        if (std::string(x.what()).find(want) == std::string::npos) failed(name + ": refused without '" + want + "': " + x.what());
    }
}

// Model-width mapped rows. Each tensor, row and block has its own code/scale pattern.
struct SharedFixture {
    static constexpr int layers[] = {0, L0_DEFAULT, 2};
    std::string path;
    SharedFixture() {
        const char* tmp = std::getenv("TMPDIR");
        path = std::string(tmp && *tmp ? tmp : "/tmp") + "/ds41-shared-XXXXXX";
        const int fd = mkstemp(path.data());
        if (fd < 0) throw std::runtime_error("cannot create shared expert fixture");
        close(fd);
    }
    ~SharedFixture() { std::remove(path.c_str()); }

    static std::string tensor_name(int i) {
        return "blk." + std::to_string(layers[i / 2]) + (i % 2 ? ".ffn_up_shexp.weight" : ".ffn_gate_shexp.weight");
    }
    void write() const {
        std::ofstream out(path, std::ios::binary);
        auto put = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        put(uint32_t{0x46554747});  // GGUF
        put(uint32_t{3});
        put(uint64_t{6});
        put(uint64_t{0});
        size_t offset = 0;
        size_t bytes[6] = {};
        for (int i = 0; i < 6; ++i) {
            const auto name = tensor_name(i);
            put(uint64_t{name.size()});
            out.write(name.data(), name.size());
            put(uint32_t{2});
            put(uint64_t{N});
            put(uint64_t{FF});
            put(uint32_t{i == 5 ? fnx::T_F16 : T_Q8_0});
            put(uint64_t{offset});
            bytes[i] = size_t(N) * FF / 32 * (i == 5 ? 64 : 34);
            offset += bytes[i];
        }
        while (out && size_t(out.tellp()) % 32) out.put(0);
        for (int i = 0; i < 5; ++i) {
            uint8_t row[N / 32 * 34];
            for (int r = 0; r < FF; ++r) {
                for (int b = 0; b < N / 32; ++b) {
                    row[b * 34] = uint8_t(19 * r + 11 * b + (r >> 8));
                    row[b * 34 + 1] = 0x28 + i;
                    for (int q = 0; q < 32; ++q) row[b * 34 + 2 + q] = uint8_t(37 * i + 3 * r + 7 * b + 5 * q + (r >> 8));
                }
                out.write(reinterpret_cast<const char*>(row), sizeof(row));
            }
        }
        out.seekp(bytes[5] - 1, std::ios::cur);
        out.put(0);
        out.close();
        if (!out) throw std::runtime_error("cannot write shared expert fixture");
    }
};

void test_shared_load(Plan p4, Plan p6) {
    SharedFixture fixture;
    fixture.write();
    const fnx::Gguf g(fixture.path);
    for (Plan* p : {&p4, &p6}) {
        for (auto& stage : p->stages) stage.experts = 0;
        for (auto& c : p->cards) {
            const auto& st = p->stages[c.stage];
            c.copied = c.sliced = c.head = 0;
            for (int i = 0; i < 6; ++i)
                if (const int l = SharedFixture::layers[i / 2]; st.lo <= l && l < st.hi)
                    c.sliced += size_t(N) / 32 * 34 * 32 * (c.fb1 - c.fb0);   // (Q8_0 on the cards, the F16 one too)
        }
        const auto load = load_plan(*p, g, 256, 1);
        for (size_t k = 0; k < p->cards.size(); ++k) {
            const auto& c = p->cards[k];
            const auto& st = p->stages[c.stage];
            const auto& slices = load.slices[k];
            const int row0 = c.fb0 * 32, rows = (c.fb1 - c.fb0) * 32;
            const size_t code_bytes = size_t(rows) * N, scale_bytes = code_bytes / 16;
            std::string label = "shared load " + std::to_string(p->cards.size()) + " cards, card " + std::to_string(k);
            for (int i = 0; i < 6; i += 2) {
                const int l = SharedFixture::layers[i / 2];
                const auto gate = SharedFixture::tensor_name(i), up = SharedFixture::tensor_name(i + 1);
                auto gs = std::find_if(slices.begin(), slices.end(), [&](const Slice& s) { return s.name == gate; });
                auto us = std::find_if(slices.begin(), slices.end(), [&](const Slice& s) { return s.name == up; });
                ++checks;
                if (l < st.lo || l >= st.hi) {
                    if (gs != slices.end() || us != slices.end()) failed(label + ": loaded another stage's pair");
                    continue;
                }
                const bool rounded = i == 4;   // up is F16 in the file
                if (gs == slices.end() || us == slices.end() || us->stack_shared_up || !gs->stack_shared_up || gs + 1 != us || gs->type != T_Q8_0 || us->type != T_Q8_0) {
                    failed(label + ": pair plan for layer " + std::to_string(l));
                    continue;
                }
                // Stand in for the card arena and the synchronous H2D writes. Check both named views and
                // the bytes the gate base exposes to the kernel against the original interleaved GGUF.
                std::vector<uint8_t> arena(gs->bytes + us->bytes);
                LoadedCard card;
                card.arena = arena.data();
                card.used = arena.size();
                auto reject_setup = [&](const DeviceTensor& a, const DeviceTensor& b, const char* expected) {
                    ++checks;
                    try {
                        require_shared_q8_stack(card, a, b, l, row0, rows);
                        failed(label + ": setup accepted " + expected);
                    } catch (const std::runtime_error& e) {
                        if (std::string(e.what()).find(expected) == std::string::npos)
                            failed(label + ": unexpected setup refusal: " + e.what());
                    }
                };
                size_t used = 0;
                const auto gu = load_shared_q8(g.t(gate), *gs, g.t(up), *us, [&](size_t n) {
                    if (n > arena.size() - used) throw std::runtime_error("shared load exceeded original allocation");
                    used += n;
                    return arena.data() + used - n;
                }, [](void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); });
                if (used != arena.size() || gu[0].q != arena.data() || gu[0].d != arena.data() + 2 * code_bytes ||
                    gu[1].q != arena.data() + code_bytes || gu[1].d != arena.data() + 2 * code_bytes + scale_bytes)
                    failed(label + ": arena accounting or view offsets");
                ++checks;
                require_shared_q8_stack(card, gu[0], gu[1], l, row0, rows);
                if (p == &p4 && k == 0 && l == 0) {
                    auto bad_gate = gu[0], bad_up = gu[1];
                    bad_gate.slice.stack_shared_up = false;
                    reject_setup(bad_gate, gu[1], "requires a packed Q8_0 gate/up pair");
                    bad_gate = gu[0];
                    --bad_gate.slice.rows;
                    reject_setup(bad_gate, gu[1], "invalid shared expert gate/up slices");
                    bad_up.q = gu[0].q;
                    reject_setup(gu[0], bad_up, "invalid shared expert gate/up planes");
                    bad_up = gu[1];
                    bad_up.d = gu[0].d;
                    reject_setup(gu[0], bad_up, "invalid shared expert gate/up planes");
                    --card.used;
                    reject_setup(gu[0], gu[1], "invalid shared expert gate/up planes");
                }
                if (rounded) {
                    const auto a = gu[0], b = DeviceTensor{*us, g.t(up).type, arena.data() + gs->bytes};
                    reject_setup(a, b, "requires a packed Q8_0 gate/up pair");
                }
                for (int m = 0; m < (rounded ? 1 : 2); ++m) {
                    const auto& t = g.t(m == 0 ? gate : up);
                    const auto& v = gu[m];
                    bool equal = v.slice.name == t.name && v.slice.r0 == c.fb0 * 32 &&
                                 v.slice.rows == (c.fb1 - c.fb0) * 32 && v.slice.cols == N && v.type == T_Q8_0 && !v.p;
                    const auto* src = t.data + size_t(c.fb0) * 32 * t.row_bytes();
                    const auto* q = static_cast<const uint8_t*>(v.q);
                    const auto* d = static_cast<const uint8_t*>(v.d);
                    for (size_t b = 0; equal && b < code_bytes / 32; ++b)
                        equal = std::memcmp(q + 32 * b, src + 34 * b + 2, 32) == 0 &&
                                std::memcmp(d + 2 * b, src + 34 * b, 2) == 0;
                    if (!equal) failed(label + ": changed logical bytes or slice of " + t.name);
                }
            }
        }
    }
}

// A dense matrix in another type than Q8_0: every slice has the blocks that ggml's rounding of the whole row gives; an expert's matrix in an i-quant: the
// units of its FF blocks, and down's D-blocks from the one its first FF block lies in.
void test_other_types() {
    std::mt19937 g(1223);
    const auto tensor = [](const char* name, uint32_t type, int cols, int rows, const std::vector<uint8_t>& data) {
        fnx::Tensor t;
        t.name = name, t.type = type, t.ne[0] = cols, t.ne[1] = rows, t.n_dims = 2, t.data = data.data(), t.nbytes = data.size();
        return t;
    };
    constexpr int cols = 1024, rows = 12;
    for (const uint32_t type : {T_Q6_K, fnx::T_BF16, fnx::T_F16, fnx::T_F32, T_Q8_0}) {
        const auto ti = fnx::type_info(type);
        std::vector<uint8_t> data(size_t(cols) * rows / ti.block * ti.bytes);
        for (auto& x : data) x = uint8_t(g());
        for (size_t b = 0; b < data.size(); b += size_t(ti.bytes)) {   // (finite scales and values)
            const uint16_t d = uint16_t(0x1c00 + g() % 0x1000);
            if (type == T_Q6_K) std::memcpy(&data[b + 208], &d, 2);
            if (type == T_Q8_0 || type == fnx::T_F16) std::memcpy(&data[b], &d, 2);
            if (type == fnx::T_BF16) data[b + 1] &= 0x3f;
            if (type == fnx::T_F32) data[b + 3] &= 0x3f;
        }
        const auto t = tensor("blk.3.attn_kv.weight", type, cols, rows, data);
        std::vector<uint8_t> whole = data;
        if (type != T_Q8_0) {
            const auto y = fnx::dequant(t);
            whole.resize(size_t(cols) * rows / 32 * 34);
            fnx::quant_q8_0(y.data(), int64_t(y.size()), whole.data());
        }
        for (const auto [r0, n, c0, c] : {std::array<int, 4>{0, rows, 0, cols}, {3, 5, 0, cols}, {0, rows, 96, 32}, {7, 4, 512, 416}}) {
            Slice s;
            s.name = t.name, s.type = T_Q8_0, s.r0 = r0, s.rows = n, s.c0 = c0, s.cols = c, s.bytes = size_t(n) * c / 32 * 34;
            const auto h = dense_slice(t, s);
            bool same = h.size() == s.bytes;
            for (int r = 0; same && r < n; ++r) same = !std::memcmp(&h[size_t(r) * c / 32 * 34], &whole[(size_t(r0 + r) * cols + c0) / 32 * 34], size_t(c) / 32 * 34);
            ++checks;
            if (!same) failed("a dense slice of " + fnx::type_name(type) + ": rows " + std::to_string(r0) + ", columns " + std::to_string(c0));
        }
    }
    namespace iq = fnx::iq;
    for (const uint32_t type : {fnx::T_IQ2_XXS, fnx::T_IQ2_XS, fnx::T_IQ2_S, fnx::T_IQ3_XXS, fnx::T_IQ3_S}) {
        iq::Kind k{};
        if (!iq::kind_of(type, k)) failed(fnx::type_name(type) + " is no i-quant of an expert");
        std::vector<uint8_t> data(size_t(2) * N * FF / 256 * iq::block_bytes(k));   // two experts
        for (size_t i = 0; i < data.size(); i += 4) {
            const uint32_t x = g();
            std::memcpy(&data[i], &x, std::min<size_t>(4, data.size() - i));
        }
        for (const bool down : {false, true}) {
            auto t = tensor(down ? "blk.3.ffn_down_exps.weight" : "blk.3.ffn_up_exps.weight", type, down ? FF : N, down ? N : FF, data);
            t.ne[2] = 2, t.n_dims = 3;
            for (const auto& [b0, b1] : {std::pair<int, int>{0, FFB}, {19, 48}, {60, 72}, {31, 32}, {8, 16}}) {
                Slice s;
                s.name = t.name, s.type = type, s.layer = 3, s.expert = 1;
                (down ? s.c0 : s.r0) = b0 * 32, (down ? s.cols : s.rows) = (b1 - b0) * 32, (down ? s.rows : s.cols) = N;
                const size_t unit = down ? iq::dn_unit(k, N) : iq::gu_unit(k, N), d = iq::d_block(k, N);
                const int blocks = down ? (b1 - 1) / 8 - b0 / 8 + 1 : 0;
                s.bytes = size_t(b1 - b0) * unit + size_t(blocks) * d;
                const auto h = iq_slice(t, s);
                const uint8_t* m = data.data() + data.size() / 2;
                std::vector<uint8_t> want(unit);
                bool same = h.size() == s.bytes;
                for (int b = b0; same && b < b1; ++b) {
                    if (down) iq::pack_dn(k, m, N, FF, b, want.data());
                    else iq::pack_gu(k, m + size_t(b) * 32 * t.row_bytes(), N, want.data());
                    same = !std::memcmp(&h[size_t(b - b0) * unit], want.data(), unit);
                }
                want.resize(std::max(unit, d));
                for (int b = 0; same && b < blocks; ++b) iq::pack_d(k, m, N, FF, b0 / 8 + b, want.data()), same = !std::memcmp(&h[size_t(b1 - b0) * unit + size_t(b) * d], want.data(), d);
                ++checks;
                if (!same) failed(std::string("an expert's slice in ") + iq::name(k) + (down ? ", down" : ", up") + ": FF blocks " + std::to_string(b0) + " to " + std::to_string(b1));
            }
        }
    }
    // An expert that was never written is known by its first 4 KB; where a stand-in is asked for, the next one that is there takes its place
    {
        const size_t one = 64 * 66;
        std::vector<uint8_t> data(5 * one, 0);
        data[0] = 1, data[3 * one + 4095] = 1, data[4 * one + 4096] = 1;   // experts 0 and 3 are there; of 4 only what nobody looks at
        auto t = tensor("blk.3.ffn_gate_exps.weight", fnx::T_IQ2_XXS, 256, 64, data);
        t.ne[2] = 5, t.n_dims = 3;
        const auto at = [&](int e) { return int((expert_at(t, e) - t.data) / ptrdiff_t(one)); };
        const auto all = [&](const char* what, std::array<int, 5> want) {
            ++checks;
            for (int e = 0; e < 5; ++e)
                if (at(e) != want[size_t(e)]) return failed(std::string(what) + ": expert " + std::to_string(e) + " is taken from " + std::to_string(at(e)));
        };
        ++checks;
        if (expert_empty(t, 0) || !expert_empty(t, 1) || !expert_empty(t, 2) || expert_empty(t, 3) || !expert_empty(t, 4)) failed("which experts are empty");
        all("empty experts as they are", {0, 1, 2, 3, 4});
        setenv("FNX_DS41_EMPTY_EXPERTS", "1", 1);
        all("a stand-in's empty experts", {0, 3, 3, 3, 0});
        data.assign(data.size(), 0), t.data = data.data();
        all("a stand-in without an expert", {0, 1, 2, 3, 4});
        std::vector<uint8_t> two(size_t(2) * N * FF / 256 * 66, 0);
        for (size_t i = 0; i < two.size() / 2; ++i) two[i] = uint8_t(g());
        auto q = tensor("blk.3.ffn_up_exps.weight", fnx::T_IQ2_XXS, N, FF, two);
        q.ne[2] = 2, q.n_dims = 3;
        Slice s;
        s.name = q.name, s.type = q.type, s.layer = 3, s.expert = 0, s.rows = FF, s.cols = N, s.bytes = size_t(FFB) * iq::gu_unit(iq::Kind::IQ2_XXS, N);
        const auto there = iq_slice(q, s);
        s.expert = 1;
        ++checks;
        if (iq_slice(q, s) != there) failed("a slice of a stand-in's empty expert");
        unsetenv("FNX_DS41_EMPTY_EXPERTS");
        ++checks;
        if (const auto h = iq_slice(q, s); !std::all_of(h.begin(), h.end(), [](uint8_t x) { return x == 0; })) failed("an empty expert's slice without the setting");
    }
}

// Real read-only GGUF mappings with a compact vocabulary per head. Use the production
// view for both address calculations, including layer-relative donor offsets.
void write_engram(const std::string& path, Plan& p, uint32_t type) {
    const bool split = type == T_Q6_K;
    p.engram.type = type;
    p.engram.per_layer = split;
    p.engram.from = split ? Role::ENGRAM : Role::MAIN;
    const int tensors = split ? EG_LAYERS : 1;
    for (int i = 0; i < EG_LAYERS * EG_COLS; ++i) {
        p.eg_vocab.at(i) = 29;
        p.eg_off.at(i) = i * 29;
    }
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto name = [&](const std::string& text) { put(uint64_t(text.size())); out.write(text.data(), text.size()); };
    put(uint32_t{0x46554747});
    put(uint32_t{3});
    put(uint64_t(tensors));
    put(uint64_t{1});
    name("deepseek41.engram.token_map");
    put(uint32_t{9});  // GGUF array of int32
    put(uint32_t{5});
    put(uint64_t{VOCAB});
    for (int i = 0; i < VOCAB; ++i) put(int32_t((i * 31) % EG_IDS));
    const size_t rows = EG_LAYERS * EG_COLS * 29 / tensors;
    const size_t bytes = rows * (split ? 210 : 34 * (EG_DIM / 32));
    for (int t = 0; t < tensors; ++t) {
        name(split ? (t ? "blk.14.engram_embd.weight" : "blk.1.engram_embd.weight") : TABLE_ALL);
        put(uint32_t{2});
        put(uint64_t{EG_DIM});
        put(uint64_t(rows));
        put(type);
        put(uint64_t(bytes * t));
    }
    while (out && size_t(out.tellp()) % 32) out.put(0);
    std::vector<uint8_t> data(bytes * tensors);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(79*i + i/113);
    for (size_t i = split ? 208 : 0; i < data.size(); i += split ? 210 : 34) {
        data[i] = 0;
        data[i + 1] = 0x38;
    }
    out.write(reinterpret_cast<const char*>(data.data()), data.size());
    out.close();
    if (!out) throw std::runtime_error("cannot write Engram fixture");
}

template <int W, bool tiled>
void check_passes(int n) {
    std::vector<int> visited;
    int passes = 0;
    for (JobPass<W, tiled> pass; pass.valid(n); pass.advance()) {
        if (++passes > fnx::MAXT) throw std::runtime_error("nonterminating job pass");
        for (int j = 0; j < W; ++j)
            if (pass.row(j) < n) visited.push_back(pass.row(j));
    }
    ++checks;
    if (int(visited.size()) != n || passes != (n+W-1)/W) failed("MXFP4 job length");
    for (int i = 0; i < int(visited.size()); ++i)
        if (visited[i] != i) failed("MXFP4 job gap or overlap");
}

// Exercise the actual serving coordinator and the production ticket scheduler.
// Device work and the token returned by each lane are scripted.
struct PairEngine {
    fnx::PipeSched pipe{2, 2};
    int free = 6, pos = 15;
    int in_flight() const { return pipe.in_flight(); }
    int lane() const { return 5; }
    int lanes() const { return 6; }
    int lane_pos(int id) const {
        if (id < 0 || id >= lanes()) failed("invalid lane position lookup");
        return pos;
    }
    int max_ctx() const { return 64; }
    int free_pages() const { return free; }
    int lane_pages(int id) const {
        if (id < 0 || id >= lanes()) failed("invalid lane page lookup");
        return 1;
    }
};
struct PairLane {
    struct { float temperature = 0; } s;
    int lane = 0;
    int rows() const { return 6; }
};
struct PairSlot {
    PairLane bl;
    int lane = 0, sat_out = 0, produced = 1, rounds = 0, paired_rounds = 0, max_new = 4;
    bool decoding = true, paused = false;
};
struct PairDecoder {
    PairEngine& e;
    std::string order;
    std::vector<std::vector<int>> launches;
    struct Pending { unsigned ticket; std::vector<int> limits; };
    struct Result { bool eos; };
    void fit(const std::vector<PairLane*>& lanes, const std::vector<int>& limits) {
        if (lanes.size() < (e.in_flight() ? 1u : 2u) || lanes.size() > 3 || limits.size() != lanes.size()) failed("pair fit size");
        order += "F";
    }
    Pending launch(const std::vector<PairLane*>& lanes, const std::vector<int>& limits) {
        std::vector<int> ids;
        for (auto* l : lanes) ids.push_back(l->lane);
        launches.push_back(ids);
        order += "L";
        return {e.pipe.launch(ids), limits};
    }
    std::vector<Result> settle(Pending& pending, const std::vector<int>& limits, std::function<void(int,int)> emit) {
        if (limits != pending.limits) failed("limits changed after launch");
        order += "S";
        const auto ids = e.pipe.get(pending.ticket).lanes;
        e.pipe.due(pending.ticket);
        e.pipe.finished(pending.ticket);
        std::vector<Result> out;
        for (size_t r = 0; r < ids.size(); ++r) {
            const int id = ids[r];
            if (limits[r] != (id == 4 ? 1 : 3)) failed("lane budget changed");
            emit((int) r, 100 + id);
            if (id == 2) emit((int) r, 202);
            out.push_back({id == 1});
        }
        e.pipe.committed(pending.ticket);
        return out;
    }
};

void test_admit_overlap() {
    auto expect = [](bool ok, const char* why) { ++checks; if (!ok) failed(why); };
    const char* key = "FNX_DS41_ADMIT_OVERLAP";
    unsetenv(key);
    expect(!admit_overlap_option(false, 1, false), "overlap enabled by default");
    setenv("FNX_CPU_POOL","1",1);
    setenv("FNX_TIER_ADMIT","0",1);
    unsetenv("FNX_DS41_PREFILL");
    unsetenv("FNX_DS41_COLD");
    auto option = [&](bool paired=true, int stride=1, bool loaded=true) {
        try { return int(admit_overlap_option(paired, stride, loaded)); }
        catch (const std::runtime_error&) { return -1; }
    };
    for (const char* v : {"0", "2", "", "1x", "-1", "4294967297", "1"}) {
        setenv(key, v, 1);
        expect(option() == (!std::strcmp(v,"1") ? 1 : !std::strcmp(v,"0") ? 0 : -1), "overlap option");
    }
    expect(option(true, 1, false) == -1, "missing loaded CPU tier");
    setenv("FNX_DS41_COLD", "copy", 1);
    expect(!pool_enabled() && option() == -1, "copy must override CPU_POOL=1");
    setenv("FNX_DS41_COLD", "pool", 1);
    expect(pool_enabled() && option() == 1, "explicit pool refused");
    unsetenv("FNX_DS41_COLD");
    expect(option(false) == -1 && option(true, 2) == -1, "unsupported overlap cadence");
    setenv("FNX_DS41_PREFILL","fast",1);
    expect(option() == -1, "fast overlap");
    setenv("FNX_DS41_PREFILL","simple",1);
    expect(option() == 1, "simple overlap");
    setenv("FNX_TIER_ADMIT","1",1);
    expect(option() == -1, "moving overlap");
    unsetenv("FNX_TIER_ADMIT");
    expect(option() == 1, "experts stay unless they are told to move");
    setenv("FNX_TIER_ADMIT","0",1);
    unsetenv("FNX_CPU_POOL");
    expect(option() == -1, "device copy overlap");
    unsetenv(key);
    unsetenv("FNX_TIER_ADMIT");
    unsetenv("FNX_DS41_PREFILL");

    std::function<void(int)> hook;
    for (bool enabled : {false, true})
        for (bool images : {false, true}) {
            int n = 0;
            try {
                ScopedPromptHook scoped(hook, enabled, images, [&](int i) { n += i; });
                if (hook) hook(16);
                throw 1;  // simulated BYIELD or STOP
            } catch (int) {}
            expect(!hook && n == (enabled && !images ? 16 : 0), "hook scope or image admission");
        }

    using Ticket = AdmissionTicket<PairDecoder>;
    for (int width = 0; width <= 5; ++width) {
        PairEngine engine;
        PairDecoder dec{engine, {}, {}};
        Ticket pending;
        std::vector<PairSlot> slots(6);
        for (int i = 0; i < 6; ++i) {
            slots[i].decoding = i > 0 && i <= width;
            slots[i].lane = slots[i].bl.lane = 5-i;
            if (i == 1) slots[i].max_new = 2;
        }
        const auto first = engine.pipe.launch({5});
        const auto pages = [](int p) { return p/16 + 1; };
        int stopped = -1;
        auto submit = [&]() {
            pending.launch(engine, dec, slots, 0, width == 2 ? 1 : 16, pages,
                           [&](int i) { return i == stopped; });
        };
        if (width == 3) {
            auto fallback = [&]() {
                submit();
                expect(!pending.active() && dec.order.empty() && engine.in_flight() == 1, "overlap fallback mutation");
            };
            stopped = 2; fallback(); stopped = -1;
            slots[4].paused = true; fallback(); slots[4].paused = false;
            slots[3].sat_out = 1; fallback(); slots[3].sat_out = 0;
            slots[1].bl.s.temperature = .5f; fallback(); slots[1].bl.s.temperature = 0;
            engine.free = 2; fallback(); engine.free = 3;
            engine.pos = 60; fallback(); engine.pos = 15;
            for (int invalid : {5,4,6,67,-1}) {
                slots[2].lane = slots[2].bl.lane = invalid;
                bool refused = false;
                try { submit(); } catch (const std::runtime_error&) { refused = true; }
                expect(refused && !pending.active() && dec.order.empty(), "duplicate or out-of-range prompt or decoder lane");
            }
            slots[2].lane = slots[2].bl.lane = 3;
        }
        submit();
        const bool paired = width >= 1 && width <= 3;
        expect(pending.active() == paired && engine.in_flight() == (paired ? 2 : 1), "overlap width");
        expect(engine.pipe.due(first) == std::vector<fnx::PipeSched::Part>{{first,1}}, "later stage order");
        engine.pipe.finished(first);
        engine.pipe.committed(first);
        if (!paired) {
            expect(!engine.in_flight() && dec.order.empty(), "non-eligible changed decode");
            continue;
        }
        std::vector<int> lanes;
        for (int i=1; i<=width; ++i) lanes.push_back(5-i);
        expect(pending.width() == width && pending.prompt_rows() == (width == 2 ? 1 : 16), "overlap shape");
        expect(dec.launches == std::vector<std::vector<int>>{lanes}, "overlap group order");
        std::vector<int> seen, done;
        stopped = 1;   // a stop during GPU work cannot strand the second ticket
        pending.settle(engine, dec, slots, [&](int i, int t) {
            expect(t == 105-i || (i == 3 && t == 202), "overlap BT routing");
            seen.push_back(i);
        }, [&](int i, bool eos) {
            expect(!engine.in_flight() && i == stopped && !eos, "overlap finish before drain or wrong slot");
            done.push_back(i);
        });
        const std::vector<int> emitted{1,2,3,3};
        expect(seen == std::vector<int>(emitted.begin(), emitted.begin()+(width == 3 ? 4 : width)), "overlap BT order");
        expect(done == std::vector<int>{1} && dec.order == "FLS" && !pending.active() && !engine.in_flight(), "overlap settlement");
        for (int i=0; i<6; ++i)
            expect(slots[i].rounds == (i >= 1 && i <= width) && !slots[i].paired_rounds &&
                   slots[i].produced == 1 + (int)std::count(seen.begin(), seen.end(), i), "overlap bookkeeping");
        // Reuse the first ticket and a different decoder slot. Lane 1 now emits EOS.
        for (int i=1; i<=5; ++i) slots[i].decoding = i == 4;
        const auto next = engine.pipe.launch({5});
        submit();
        engine.pipe.due(next);
        engine.pipe.finished(next);
        engine.pipe.committed(next);
        pending.settle(engine, dec, slots, [&](int i, int t) { expect(i == 4 && t == 101, "reuse emit"); },
                       [&](int i, bool eos) { expect(i == 4 && eos && !engine.in_flight(), "reuse EOS"); done.push_back(i); });
        expect(done == std::vector<int>({1,4}) && !pending.active() && !engine.in_flight(), "overlap ticket reuse");
    }
}

void test_admission_progress() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const char* key = "FNX_DS41_ADMIT_STRIDE";
    unsetenv(key);
    expect(admission_stride(true) == 1 && admission_stride(false) == 1, "admission default");
    for (int stride : {1, 2}) {
        expect(pace_admission(stride, 0, false) == (stride == 2), "BGEN pace");
        expect(!pace_admission(stride, 0, true), "BGENI pace");
        expect(!pace_admission(stride, -1, false) && !pace_admission(stride, -1, true), "solo pace");
    }
    for (bool pair : {false, true}) {
        for (const char* v : {"1", "2", "0", "", "-1", "3", "2x", "4294967298"}) {
            setenv(key, v, 1);
            const int want = !std::strcmp(v, "1") ? 1 : pair && !std::strcmp(v, "2") ? 2 : 0;
            try {
                const int got = admission_stride(pair);
                expect(want && want == got, "admission switch");
            } catch (const std::runtime_error&) { expect(!want, "valid admission stride refused"); }
        }
    }
    unsetenv(key);
    std::vector<PairSlot> slots(6);
    int stopped = -1;
    using namespace std::chrono;
    AdmissionProgress pace;
    const steady_clock::time_point start{};
    auto skip = [&](int done, int dt) {
        return pace.defer(done, 97, start + milliseconds(dt), slots, [&](int i) { return i == stopped; });
    };
    expect(!skip(16, 20), "first progress skipped");
    const auto end = steady_clock::time_point::max();
    const auto live = [](int) { return false; };
    pace.served(steady_clock::time_point::min());
    expect(!pace.defer(16, 97, end, slots, live), "elapsed clock range overflow");
    pace.served(end - milliseconds(299));
    expect(pace.defer(16, 97, end, slots, live), "threshold addition overflow");
    pace.served(end);
    expect(!skip(16, 100), "clock regression");
    pace.served(start);
    expect(skip(32, 299) && !skip(48, 299), "deferred twice");
    pace.served(start);
    expect(!skip(64, 300), "late progress skipped");
    pace.served(start);
    expect(!skip(96, 12), "final progress skipped");
    pace.served(start);
    stopped = 4;
    expect(!skip(32, 10), "cancelled slot skipped");
    stopped = -1;
    pace.served(start);
    slots[2].sat_out = 1;
    expect(!skip(32, 10), "waiting slot skipped");
    slots[2].sat_out = 0;
    pace.served(start);
    slots[3].bl.s.temperature = 0.2f;
    expect(!skip(32, 10), "sampling slot skipped");
    slots[3].bl.s.temperature = 0;
    for (auto& s : slots) s.decoding = false;
    pace.served(start);
    expect(!skip(32, 10), "no live slots");
    slots[1].decoding = true;
    slots[5].paused = true;
    pace.served(start);
    expect(!skip(32, 10), "paused slot skipped");
    slots[5].paused = false;
    for (int body = 1; body <= 257; ++body) {
        AdmissionProgress read;
        const int chunks = (body + 15) / 16;
        for (int chunk = 1; chunk <= chunks; ++chunk) {
            const auto now = start + milliseconds(120 * chunk);
            const bool defer = read.defer(std::min(16 * chunk, body), body + 1, now, slots, [](int) { return false; });
            expect(defer == (chunk < chunks && chunk % 2 == 0), "admission cadence or final partial chunk");
            if (!defer) read.served(now);
        }
    }
}

void test_paired_server() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const char* key = "FNX_DS41_SERVER_PAIR";
    unsetenv(key);
    expect(!paired_server_option(), "pair enabled by default");
    for (const char* v : {"0", "1", "", " 1", "2", "-1", "1x", "4294967297"}) {
        setenv(key, v, 1);
        const bool yes = !std::strcmp(v,"1");
        const bool valid = yes || !std::strcmp(v,"0");
        try {
            const bool selected = paired_server_option();
            expect(valid && selected == yes, "pair flag");
        } catch (const std::runtime_error&) { expect(!valid, "valid pair flag refused"); }
    }
    unsetenv(key);
    for (int n = 3; n <= 7; ++n)
        for (bool block : {false, true})
            for (int stages : {1,2})
                for (int tickets : {1,2}) {
                    bool ok = true;
                    try { require_pair_support(block, n, stages, tickets); }
                    catch (const std::runtime_error&) { ok = false; }
                    expect(ok == (block && n >= 4 && n <= 6 && stages == 2 && tickets == 2), "pair setup");
                }

    for (int n : {3,4,5,6}) {
        PairEngine engine;
        PairDecoder dec{engine, {}, {}};
        std::vector<PairSlot> slots(6);
        std::vector<int> ids{4,1,3,5,0,2};
        ids.resize(n);
        for (int i = 0; i < 6; ++i) {
            slots[i].lane = slots[i].bl.lane = 5-i;
            if (slots[i].lane == 4) slots[i].max_new = 2;
        }
        std::vector<int> seen, done;
        auto step = [&]() {
            return paired_server_step(engine, dec, slots, ids, [](int p) { return p / 16 + 1; },
                [&](int id, int token) {
                    expect(token == 105-id || (id == 3 && token == 202), "wrong BT destination");
                    seen.push_back(id);
                }, [&](int id, bool eos) {
                    expect(!engine.in_flight() && ((id == 4 && eos) || (id == 1 && !eos)), "unsafe finish");
                    done.push_back(id);
                });
        };
        if (n == 3) {
            expect(!step() && dec.order.empty(), "small tail split");
            continue;
        }
        slots[5].bl.s.temperature = 0.5f;
        expect(!step(), "mixed sampling split");
        slots[5].bl.s.temperature = 0;
        slots[3].paused = true;
        expect(!step(), "paused lane split");
        slots[3].paused = false;
        slots[3].sat_out = 1;
        expect(!step(), "starved lane split");
        slots[3].sat_out = 0;
        engine.free = n - 1;
        expect(!step(), "insufficient pages");
        engine.free = n;
        engine.pos = 60;
        expect(!step(), "context overflow");
        engine.pos = 15;
        const auto ticket = engine.pipe.launch({0});
        expect(!step() && engine.in_flight() == 1, "pending input");
        engine.pipe.due(ticket);
        engine.pipe.finished(ticket);
        engine.pipe.committed(ticket);
        ids[1] = ids[0];
        bool refused = false;
        try { step(); } catch (const std::runtime_error&) { refused = true; }
        expect(refused && !engine.in_flight(), "duplicate lane");
        ids[1] = 1;
        slots[1].lane = slots[1].bl.lane = engine.lanes();
        refused = false;
        try { step(); } catch (const std::runtime_error&) { refused = true; }
        expect(refused && !engine.in_flight(), "out-of-range paired lane");
        slots[1].lane = slots[1].bl.lane = 4;
        expect(dec.order.empty() && seen.empty() && done.empty(), "fallback changed state");
        expect(step() && !engine.in_flight() && dec.order == "FFLLSS", "ticket lifecycle");
        // Input slots 4,1,3,5,0,2 map to native lanes 1,4,2,0,5,3.
        std::vector<std::vector<int>> groups{{1,2}, {4,0}};
        if (n >= 5) groups[0].push_back(5);
        if (n == 6) groups[1].push_back(3);
        expect(dec.launches == groups, "wrong membership of paired tickets");
        expect(done == std::vector<int>({4,1}) && (int) seen.size() == n+1, "EOS and cap accounting");
        std::vector<int> order{4,3,3};
        if (n >= 5) order.push_back(0);
        order.insert(order.end(), {1,5});
        if (n == 6) order.push_back(2);
        expect(seen == order, "paired slot parity or emission order");
        for (int i = 0; i < 6; ++i) {
            const bool ran = std::find(ids.begin(), ids.end(), i) != ids.end();
            const auto& s = slots[i];
            expect(s.rounds == int(ran) && s.paired_rounds == int(ran) &&
                   s.produced == 1 + (ran ? (i == 3 ? 2 : 1) : 0), "cross-slot bookkeeping");
        }
    }
}

void test_prompt_pipeline() {
    auto require = [](bool ok, const char* why) { ++checks; if (!ok) failed(why); };
    auto refuse = [&](auto action) {
        bool rejected = false;
        try { action(); } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "prompt chain should be refused");
    };
    const char* mode = "FNX_DS41_PROMPT_PIPELINE";
    unsetenv(mode);
    unsetenv("FNX_TIER_ADMIT");
    unsetenv("FNX_DS41_PREFILL");
    unsetenv("FNX_DS41_ADMIT_OVERLAP");
    unsetenv("FNX_GRAPH_SLOTS");
    require(!prompt_pipeline_option(false), "default chain disabled");
    setenv(mode, "0", 1);
    require(!prompt_pipeline_option(false), "explicit chain disabled");
    for (auto value : {"", "-1", "2", "1x"}) {
        setenv(mode, value, 1);
        refuse([] { prompt_pipeline_option(true); });
    }
    setenv(mode, "1", 1);
    setenv("FNX_TIER_ADMIT", "1", 1);
    refuse([] { prompt_pipeline_option(true); });
    unsetenv("FNX_TIER_ADMIT");
    require(prompt_pipeline_option(true), "the chain with nothing said about the older admission");
    setenv("FNX_TIER_ADMIT", "0", 1);
    refuse([] { prompt_pipeline_option(false); });
    for (auto setting : {"FNX_GRAPH_SLOTS","FNX_DS41_ADMIT_OVERLAP","FNX_DS41_PREFILL","FNX_TIER_ADMIT"}) {
        setenv(setting, "1", 1);
        refuse([] { prompt_pipeline_option(true); });
        unsetenv(setting);
    }
    setenv("FNX_TIER_ADMIT", "0", 1);
    setenv("FNX_GRAPH_SLOTS", "2", 1);
    require(prompt_pipeline_option(true), "two graph buckets");
    if (fnx::NCARD == 6 || fnx::NCARD == 8) {
        unsetenv("FNX_STAGES");
        unsetenv("FNX_STAGE_SLOTS");
        require(fnx::stages_default().empty(), "expected a fresh stage default");
        for (auto width : {"16", "32"}) {
            setenv("FNX_DS41_PROMPT_ROWS", width, 1);
            require(prompt_width_option(true) == std::atoi(width), "prompt width before loader");
            const auto& t = prompt_stage_table(prompt_pipeline_option(true));
            require(&t == &fnx::stages() && fnx::nstages() == 2 && fnx::stage_slots() == 2 &&
                    t.st[0].c0 == 0 && t.st[0].nc == 4 && t.st[0].lo == 0 && t.st[0].hi == 27 &&
                    t.st[1].c0 == 4 && t.st[1].nc == fnx::NCARD - 4 && t.st[1].lo == 27 && t.st[1].hi == 40 &&
                    prompt_stage_cut(t) == L0_DEFAULT, "unset FNX_STAGES must retain the correct two-stage table");
        }
        unsetenv("FNX_DS41_PROMPT_ROWS");
        std::printf("DS41 prompt loader default 4+%d and two slots at widths 16/32: PASS\n", fnx::NCARD - 4);
    }
    unsetenv(mode);
    unsetenv("FNX_GRAPH_SLOTS");
    unsetenv("FNX_TIER_ADMIT");
    for (int width : {16,32}) {
        require(!chained_windows(false,false,false,false,2047,width), "off chain");
        require(!chained_windows(true,true,false,false,2047,width), "progress bypass");
        require(!chained_windows(true,false,true,false,2047,width), "admission bypass");
        require(!chained_windows(true,false,false,true,2047,width), "dump bypass");
        for (int n : {0,width,2*width-1,2*width,2*width+1,3*width,2047}) {
            const int count = chained_windows(true,false,false,false,n,width);
            require(count == (n < 2*width ? 0 : n/width), "chain tail");
            if (!count) continue;
            fnx::PipeSched pipe(2,2);
            std::vector<int> history{1,2,3,4,5}, previous;
            int next=0, finished=0, issued=0;
            auto launch = [&](int i) {
                require(i == next++ && finished == std::max(0,i-1), "chain depth");
                std::vector<int> tokens(width);
                for (int j=0;j<width;++j) tokens[j]=6+i*width+j;
                const auto* prefix=i?&previous:nullptr;
                for (int pos=0;pos<5+(i+1)*width;++pos)
                    if (prompt_input(history,prefix,tokens,pos)!=pos+1) failed("chain history across tile seam");
                const unsigned pred = i?pipe.tickets().front().id:0;
                if (i) {
                    require(issued==i, "first stage would run before earlier ticket submitted");
                    refuse([&] { pipe.launch({3}); });
                    refuse([&] { pipe.prompt_slot(pred,4); });
                    refuse([&] { pipe.prompt_slot(pred+1,3); });
                }
                previous=tokens;
                auto id=i?pipe.prompt_successor(pred,3):pipe.launch({3});
                require(pipe.get(id).slot==i%2 && pipe.get(id).lanes==std::vector<int>{3}, "chain slot and lane");
                refuse([&] { pipe.prompt_slot(id,3); });
                return id;
            };
            auto submit = [&](unsigned t) {
                require(t==unsigned(++issued) && finished==issued-1, "submit out of order");
                require(pipe.due(t)==std::vector<fnx::PipeSched::Part>{{t,1}}, "stage submission");
            };
            auto finish = [&](unsigned t) {
                require(int(t)==++finished && next==std::min(count,finished+1), "settle out of order");
                require(pipe.due(t).empty(), "late submission");
                pipe.finished(t);
                refuse([&] { pipe.prompt_slot(t,3); });
                pipe.committed(t);
                for(int j=0;j<width;++j) history.push_back(6+(finished-1)*width+j);
            };
            prompt_chain(count, launch, submit, finish);
            require(finished==count && !pipe.in_flight() && int(history.size())==5+count*width,"chain drain");
        }
    }
    for (auto shape : {std::pair{2,1},std::pair{3,2},std::pair{2,2}}) {
        fnx::PipeSched pipe(shape.first,shape.second);
        auto id=pipe.launch(shape==std::pair{2,2}?std::vector<int>{0,1}:std::vector<int>{0});
        pipe.due(id);
        refuse([&] { pipe.prompt_successor(id,0); });
        require(pipe.in_flight()==1,"refused continuation changed queue");
    }
}

// The FF blocks of a stage: whatever they start from, as many experts as the best split of all has, no block lost
void ff_split_refined() {
    unsigned s = 7;
    const auto rnd = [&](int n) { s = s * 1664525u + 1013904223u; return int((s >> 8) % unsigned(n)); };
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    int better = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const int n = 2 + rnd(3), total = 24 + rnd(49);
        std::vector<double> room;
        for (int c = 0; c < n; ++c) room.push_back(6000 + rnd(20000));
        // a block of an expert takes 1 (GB / 1000) of a card, and one more of the split 40 to 90 of its buffers
        std::vector<int> per;
        for (int c = 0; c < n; ++c) per.push_back(40 + rnd(51));
        const auto holds = [&](int c, int b) { return int64_t(std::max(0., room[size_t(c)] - double(per[size_t(c)]) * b) / b); };
        const auto count = [&](const std::vector<int>& b) { int64_t m = INT64_MAX; for (int c = 0; c < n; ++c) m = std::min(m, holds(c, b[size_t(c)])); return m; };
        std::vector<int> b(size_t(n), total / n);
        b[0] += total - total / n * n;
        const auto before = count(b);
        ff_refine(b, holds);
        int64_t most = 0;
        std::vector<int> x(size_t(n), 1);
        const std::function<void(int, int)> all = [&](int c, int left) {
            if (c == n - 1) { x[size_t(c)] = left; most = std::max(most, count(x)); return; }
            for (int k = 1; k <= left - (n - 1 - c); ++k) x[size_t(c)] = k, all(c + 1, left - k);
        };
        all(0, total);
        expect(std::accumulate(b.begin(), b.end(), 0) == total && *std::min_element(b.begin(), b.end()) >= 1, "every FF block on a card");
        expect(count(b) == most, "the split with the most experts");
        better += count(b) > before;
    }
    expect(better > 100, "splits that could be better were not");
}
// FNX_DS41_BULK_ROWS: the chunks, and a layer's picks dealt out: each to one side, once, with its row and weight
void bulk_plan() {
    using fnx::PF_JOB;
    namespace cpu = fnx::cpu;
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const auto refuse = [&](auto action) {
        bool threw = false;
        try { action(); } catch (const std::runtime_error&) { threw = true; }
        expect(threw, "a setting or a pick that has to be refused");
    };
    const auto with = [](const char* rows, const char* least, const char* copy, bool pool = true, bool compact = true) {
        for (auto [k, v] : {std::pair{"FNX_DS41_BULK_ROWS", rows}, {"FNX_DS41_BULK_LEAST", least}, {"FNX_DS41_BULK_COPY", copy}})
            if (v) setenv(k, v, 1); else unsetenv(k);
        return bulk_option(pool, compact);
    };
    expect(with(nullptr, nullptr, nullptr).rows == 0 && with("2048", nullptr, nullptr).least == BULK_LEAST && with("2048", nullptr, nullptr).copy == 1, "bulk option");
    for (const char* rows : {"256", "2000", "8448", "-512"}) refuse([&] { with(rows, nullptr, nullptr); });
    refuse([&] { with("2048", "31", nullptr); });
    refuse([&] { with("2048", nullptr, "3"); });
    for (const char* v : {"0", "3"}) setenv("FNX_DS41_BULK_AT_ONCE", v, 1), refuse([&] { with("2048", nullptr, nullptr); });
    setenv("FNX_DS41_BULK_AT_ONCE", "2", 1);
    expect(with("2048", nullptr, nullptr).at_once == 2 && with(nullptr, nullptr, nullptr).at_once == 1, "chunks at once");
    unsetenv("FNX_DS41_BULK_AT_ONCE");
    for (const char* v : {"-1", "385"}) setenv("FNX_DS41_BULK_BESIDE", v, 1), refuse([&] { with("2048", nullptr, nullptr); });
    setenv("FNX_DS41_BULK_BESIDE", "8", 1);
    for (const char* v : {"-1", "1048577"}) setenv("FNX_DS41_BULK_BESIDE_FROM", v, 1), refuse([&] { with("2048", nullptr, nullptr); });
    setenv("FNX_DS41_BULK_BESIDE_FROM", "1024", 1);
    expect(with("2048", nullptr, nullptr).beside_from == 1024, "FNX_DS41_BULK_BESIDE_FROM");
    unsetenv("FNX_DS41_BULK_BESIDE");
    refuse([&] { with("2048", nullptr, nullptr); });   // (beside nothing)
    unsetenv("FNX_DS41_BULK_BESIDE_FROM"), setenv("FNX_DS41_BULK_BESIDE", "8", 1);
    expect(!with("2048", nullptr, nullptr).beside_from, "beside every read, if nothing is said");
    unsetenv("FNX_DS41_BULK_BESIDE");
    // a value out of its range is refused where what it belongs to is off, too
    const std::pair<const char*, const char*> wrongs[] = {{"FNX_DS41_BULK_BESIDE_FROM", "-1"}, {"FNX_DS41_BULK_BESIDE", "385"}, {"FNX_DS41_BULK_QUICK", "8"}, {"FNX_DS41_BULK_SKIP", "3"},
                                                          {"FNX_DS41_BULK_AT_ONCE", "3"}, {"FNX_DS41_BULK_CPU_US", "x"}, {"FNX_DS41_BULK_SHARED_PCT", "0"}, {"FNX_DS41_ADAPT_LEAD", "65"},
                                                          {"FNX_DS41_ADAPT_SWAPS", "0"}, {"FNX_DS41_ADAPT_BACKED", "385"}};
    const auto off = [&] { with(nullptr, nullptr, nullptr), bulk_share_option(false), adapt_option(true, true, true); };
    off();
    for (const auto& [name, value] : wrongs) setenv(name, value, 1), refuse(off), unsetenv(name);
    setenv("FNX_DS41_BULK_BESIDE", "8", 1);
    expect(with("2048", nullptr, nullptr).beside == 8 && with(nullptr, nullptr, nullptr).beside == 0, "a read beside windows");
    unsetenv("FNX_DS41_BULK_BESIDE");
    for (int n : {1, 7, 8, 9, 61, 200})   // the CPU's experts in pieces: each in one, none much larger than asked for unless there is no room for more
        for (int most : {0, 1, 4, 21}) {
            std::vector<int> all(static_cast<size_t>(n)), back;
            std::iota(all.begin(), all.end(), 100);
            const auto cut = bulk_pieces(all, 8, most);
            for (const auto& p : cut) expect(!p.empty(), "an empty piece"), back.insert(back.end(), p.begin(), p.end());
            expect(back == all && int(cut.size()) == std::clamp((n + 7) / 8, 1, std::max(1, most)) && bulk_pieces(all, 0, most).size() == 1, "the CPU's pieces");
        }
    refuse([&] { with("2048", nullptr, nullptr, false); });
    refuse([&] { with("2048", nullptr, nullptr, true, false); });
    const auto o = with("2048", nullptr, nullptr);
    with(nullptr, nullptr, nullptr);
    for (size_t n : {size_t(0), size_t(BULK_LEAST - 1), size_t(BULK_LEAST), size_t(2047), size_t(2048), size_t(2049), size_t(13584), size_t(131071)}) {
        auto whole = o;
        whole.skip = 0;
        std::vector<int> c;
        for (const auto& k : bulk_chunks(n, whole)) c.push_back(k.rows), expect(k.whole && k.kept(NL - 1) == k.rows && k.kept(NL) == k.rows, "every row through every layer");
        size_t all = 0;
        for (int r : c) all += size_t(r), expect(r <= o.rows && r >= BULK_LEAST, "a chunk's rows");
        expect(all == (n < size_t(BULK_LEAST) ? 0 : n) && (c.empty() || *std::max_element(c.begin(), c.end()) - *std::min_element(c.begin(), c.end()) <= 1), "whole reads in even chunks");
        for (int G : {2, 4})
            for (int r : c) {
                int at = 0;
                for (int p = 0; p < G; ++p) expect(bulk_lo(r, G, p) == at, "parts one after another"), at = bulk_lo(r, G, p + 1);
                expect(at == r && r - bulk_lo(r, G, G - 1) >= 8, "every part has rows");
            }
    }
    // The rows a read may skip, against a walk of what reads what: from everything the next token, the draft and later reads use, back
    // through the windows of 128 and the compressed rows of each layer's source.
    expect(rows_needed(SHARED_ROWS + 1) == 2414 && rows_needed(NL - 1) == 128 && rows_needed(NL) == 0, "the tail");
    for (size_t n : {size_t(BULK_LEAST), size_t(127), size_t(129), size_t(600), size_t(2047), size_t(2413), size_t(2415), size_t(4097), size_t(4200), size_t(9000)}) {
        const int L = int(n);
        // out[l]: rows whose output of layer l something needs; in[l]: whose input (a row's K/V in the windows, its compressed row)
        std::vector<std::vector<char>> in(NL, std::vector<char>(n, 0)), out(NL, std::vector<char>(n, 0));
        for (int l = 0; l < NL; ++l)
            for (int t = std::max(0, L - 128); t < L; ++t) in[size_t(l)][size_t(t)] = 1;   // the windows of the tokens to come, the draft's taps
        for (int l : {2, 8, 14, 20})
            for (int t = 0; t < L; ++t) in[size_t(l)][size_t(t)] = 1;                      // and every compressed row
        for (int l = NL - 1; l >= 0; --l) {
            for (int t = 0; t < L; ++t)
                if (out[size_t(l)][size_t(t)])   // its own streams and the window before it at this layer (its picks' rows are needed anyway)
                    for (int u = std::max(0, t - 127); u <= t; ++u) in[size_t(l)][size_t(u)] = 1;
            if (l) out[size_t(l) - 1] = in[size_t(l)];
        }
        size_t at = 0, work = 0;
        const auto chunks = bulk_chunks(n, o);
        std::vector<std::vector<char>> asks;   // [chunk][layer]: a stage that begins with the layer has experts to compute for the chunk, by the walk
        {   // and the same chunks through every layer, for holding one to the other
            auto all = o;
            all.skip = 2;
            const auto same = bulk_chunks(n, all);
            expect(same.size() == chunks.size() && std::equal(same.begin(), same.end(), chunks.begin(), [](const BulkChunk& a, const BulkChunk& b) { return a.rows == b.rows && a.whole; }), "the skip's chunks, whole");
        }
        for (const auto& c : chunks) {
            const int end = int(at) + c.rows;
            expect(c.rows >= BULK_LEAST && c.rows <= o.rows && c.behind == L - end && c.kept(0) == c.rows, "a chunk");
            for (int l = 0; l < NL; ++l) {
                expect(c.kept(l + 1) <= c.kept(l), "a row that comes back");
                for (int t = int(at); t < end; ++t) {   // what goes into a layer, and what comes out of it, is what something reads: no less and no more
                    expect(bool(in[size_t(l)][size_t(t)]) == (t >= end - c.kept(l)), "the rows that go into a layer");
                    expect(bool(out[size_t(l)][size_t(t)]) == (t >= end - c.kept(l + 1)), "the rows a layer answers");
                }
                work += size_t(c.kept(l + 1));
            }
            bool any = false;
            asks.emplace_back(NL, 0);
            for (int l = NL - 1; l >= 0; --l) {   // a stage that begins with layer l: it has experts to compute if one of its layers answers a row of the chunk
                for (int t = end - c.rows; t < end; ++t) any = any || out[size_t(l)][size_t(t)];
                expect(c.experts_from(l) == any, "whether a stage computes experts for a chunk");
                asks.back()[size_t(l)] = any;
            }
            at += size_t(c.rows);
        }
        expect(at == n && !chunks.empty(), "the whole read");
        for (const int cut : {20, 22, 27})   // the pool's time is shared while the other stage computes experts for the chunk beside, and only then
            for (int c = 0; c < int(chunks.size()); ++c) {
                expect(bulk_cpu_share(chunks, c, false, cut) == (c && asks[size_t(c) - 1][size_t(cut)] ? 0.5 : 1), "the first stage's share of the CPU");
                expect(bulk_cpu_share(chunks, c, true, cut) == (c + 1 < int(chunks.size()) && asks[size_t(c) + 1][0] ? 0.5 : 1), "the second stage's share of the CPU");
            }
        if (n == 9000)   // cut at 20 the second stage keeps an early chunk's rows and asks for nothing; near the end it asks for some
            expect(chunks[0].kept(20) == chunks[0].rows && bulk_cpu_share(chunks, 1, false, 20) == 1 && bulk_cpu_share(chunks, int(chunks.size()) - 1, false, 20) == 0.5, "the CPU's share, early and late");
        if (n == 9000) expect(double(work) / double(n * NL) < .57, "a long read's early rows stop half way");
    }
    // The draft begins from a prompt's last 128 rows, whichever chunks have them: small ones too (FNX_DS41_BULK_SHARED), with a read that is stopped behind
    // any chunk and taken up by a prompt that goes as far or somewhat further.
    for (int rows : {64, 100, 127, 200, 512, 4096})
        for (int skip : {1, 0})
            for (int n = BULK_LEAST; n < 1400; n += n < 300 ? 1 : 97)
                for (int more : {0, 1, 40, 130})
                    for (int stop = -1; stop + 1 < (n + rows - 1) / rows; ++stop) {
                        auto small = o;
                        small.rows = rows, small.skip = skip;
                        std::vector<char> seeded(size_t(n + more), 0);
                        const auto read = [&](int from, int to, int last) {
                            const auto chunks = bulk_chunks(size_t(to - from), small);
                            if (chunks.empty()) std::fill(seeded.begin() + from, seeded.begin() + to, char(1));   // (in windows, which seed every row)
                            int at = from;
                            for (size_t c = 0; c < chunks.size(); ++c) {
                                at += chunks[c].rows;
                                const int all = std::min(chunks[c].kept(NL - 1), BULK_TAPS);
                                if (chunks[c].seeds(stop >= 0)) std::fill(seeded.begin() + at - all, seeded.begin() + at, char(1));
                                if (int(c) == last) return at;
                            }
                            return to;
                        };
                        const int at = read(0, stop < 0 ? n + more : n, stop);
                        if (at < n + more) read(at, n + more, -1);
                        expect(std::count(seeded.end() - std::min(n + more, BULK_TAPS), seeded.end(), 1) == std::min(n + more, BULK_TAPS), "a hole in the rows the draft begins from");
                    }
    // a lane has the page of the reply's first token before the prompt's rows are read
    for (int pos : {0, 1, 511, 512, 20480})
        for (size_t n : {size_t(1), size_t(511), size_t(512), size_t(1024), size_t(61440)}) {
            const auto pages = [](int positions) { return (positions + 511) / 512; };
            expect(pages(read_room(pos, n, 1 << 20)) >= pages(pos + int(n) + 1), "a first token without a page");
            expect(read_room(pos, n, pos + int(n)) == pos + int(n), "a page past the context");
        }
    unsigned s = 12345;
    const auto rnd = [&](int n) { s = s * 1664525u + 1013904223u; return int((unsigned long long) (s >> 4) * unsigned(n) >> 28); };
    for (int C : {1, 31, 33, 700, 2048}) {
        std::vector<int> ex(size_t(C) * TOPK);
        std::vector<float> w(ex.size());
        for (int t = 0; t < C; ++t)
            for (int k = 0; k < TOPK; ++k) {   // six experts a row, few of them popular
                int e = 0;
                do e = rnd(3) ? rnd(40) : rnd(NEXP);
                while (std::find(&ex[size_t(t) * TOPK], &ex[size_t(t) * TOPK] + k, e) != &ex[size_t(t) * TOPK] + k);
                ex[size_t(t * TOPK + k)] = e, w[size_t(t * TOPK + k)] = float(t * TOPK + k + 1);
            }
        BulkPicks p;
        p.set(ex.data(), C);
        const auto vram = [](int e) { return e % 5 < 3; };
        for (int copy : {0, 1, 2}) {
            const auto d = bulk_split(p.count, vram, {}, copy);
            std::vector<int> side(NEXP, 0);
            for (int e = 0; e < NEXP; ++e) side[size_t(e)] += p.count[size_t(e)] && vram(e);
            for (int e : d.copied) side[size_t(e)] += 1;
            for (int e : d.cpu) side[size_t(e)] += 1;
            for (int e = 0; e < NEXP; ++e) expect(side[size_t(e)] == (p.count[size_t(e)] ? 1 : 0), "an expert on one side");
            expect(copy != 0 || d.copied.empty(), "nothing copied");
            expect(copy != 2 || d.cpu.empty(), "all copied");
            for (size_t i = 1; i < d.copied.size(); ++i) expect(p.count[size_t(d.copied[i - 1])] >= p.count[size_t(d.copied[i])], "the most rows first");
            if (copy == 1 && !d.copied.empty() && !d.cpu.empty())
                expect(p.count[size_t(d.copied.back())] >= p.count[size_t(*std::max_element(d.cpu.begin(), d.cpu.end(), [&](int a, int b) { return p.count[size_t(a)] < p.count[size_t(b)]; }))],
                       "no busier expert left to the CPU");
            // both sides' lists together hold every pick once
            std::vector<int> got(ex.size(), 0);
            std::vector<int> on;
            for (int e = 0; e < NEXP; ++e)
                if (p.count[size_t(e)] && vram(e)) on.push_back(e);
            on.insert(on.end(), d.copied.begin(), d.copied.end());
            for (auto l : bulk_launches(p, w.data(), on, 256, [&](int i) { return on[size_t(i)]; })) {
                if (copy) {   // and with the jobs put by size, for the kernels of few rows (FNX_DS41_SHORT_JOBS): the same jobs, each kernel's together, all that is below holds as before
                    const auto s = bulk_by_size(l, {});
                    expect(s.longs >= 0 && size_t(s.longs + s.middle + s.shorts) == l.gu.size() && (!s.middle || s.middle >= SHORT_JOBS_FROM) && (!s.shorts || s.shorts >= SHORT_JOBS_FROM), "jobs by size: how many");
                    for (int i = 0; i < int(l.gu.size()); ++i) {
                        const int most = i < s.longs ? PF_JOB : i < s.longs + s.middle ? 16 : 8;
                        expect(l.gu[size_t(i)].n <= most, "jobs by size: a job past its kernel's rows");
                    }
                    int few = 0;
                    for (const auto& g : l.gu) few += g.n <= 8;
                    expect(few < SHORT_JOBS_FROM ? !s.shorts : s.shorts == few, "jobs by size: every short one, or none");
                }
                expect(l.picks() <= 256 && l.gu.size() == l.dn.size() && l.at.size() == l.row.size() + 1 && int(l.item.size()) == l.picks(), "a launch's lists");
                std::vector<int> row_of(size_t(l.picks()), -1);
                for (size_t i = 0; i < l.row.size(); ++i) {
                    expect(!i || l.row[i] > l.row[i - 1], "rows in order");
                    for (int k = l.at[i]; k < l.at[i + 1]; ++k) expect(row_of[size_t(l.item[size_t(k)])] == -1 && (k == l.at[i] || l.item[size_t(k)] > l.item[size_t(k) - 1]), "a place in one row"), row_of[size_t(l.item[size_t(k)])] = l.row[i];
                }
                for (size_t j = 0; j < l.gu.size(); ++j) {
                    const auto &a = l.gu[j], &b = l.dn[j];
                    expect(a.w == b.w && a.n == b.n && a.n >= 1 && a.n <= PF_JOB, "a job");
                    for (int i = 0; i < a.n; ++i) {
                        const int q = int(l.w[size_t(a.out[i])]) - 1;   // the weight says which pick it is
                        expect(a.out[i] == b.y[i] && b.y[i] == b.out[i] && a.y[i] == q / TOPK && row_of[size_t(a.out[i])] == a.y[i] && ex[size_t(q)] == a.w, "a pick's place");
                        ++got[size_t(q)];
                    }
                }
            }
            const auto c = bulk_cpu(p, w.data(), d.cpu, [](int e) { return 1000 + e; });
            expect(int(c.first.size()) == (C + 31) / 32 + 1 && c.first.back() == int(c.ent.size()) && c.slot.size() == c.ent.size(), "the CPU's batches");
            int rows = 0;
            std::vector<unsigned char> seen(size_t(C), 0);
            for (size_t b = 0; b + 1 < c.first.size(); ++b)
                for (int i = c.first[b]; i < c.first[b + 1]; ++i) {
                    const auto& m = c.ent[size_t(i)];
                    expect(m.n >= 1 && m.n <= cpu::MB_ENT_ROWS && c.slot[size_t(i)] == 1000 + m.expert && (i == c.first[b] || m.expert > c.ent[size_t(i) - 1].expert), "an entry");
                    rows += m.n;
                    for (int k = 0; k < m.n; ++k) {
                        const int t = int(b) * 32 + m.row[k], q = int(m.w[k]) - 1;
                        expect(t < C && q / TOPK == t && ex[size_t(q)] == m.expert && (!k || m.row[k] > m.row[k - 1]), "an entry's row");
                        seen[size_t(t)] = 1, ++got[size_t(q)];
                    }
                }
            expect(rows == c.entry_rows && seen == c.on, "rows with a part of the CPU's");
            expect(std::all_of(got.begin(), got.end(), [](int n) { return n == 1; }), "every pick once");
        }
    }
    // The buffers for copied experts: three, and up to six as long as a card's room is not a byte larger for them than with three; and none left out that fits
    for (const size_t each : {size_t(1) << 20, size_t(4 * 3 * 18 * 17) * N, size_t(4 * 3 * 36 * 17) * N})
        for (const size_t taken : {size_t(0), each / 2, 5 * each, 9 * each + 256})
            for (size_t room = 0; room <= 20 * each; room += each / 4) {
                const int n = bulk_raws(room, taken, each);
                const auto end = [&, base = taken](int k) { return std::max(room, base + size_t(k) * each); };
                expect(n >= 3 && n <= 6 && end(n) == end(3), "more room for copied experts than three buffers take");
                expect(n == 6 || end(n + 1) > end(3), "a buffer for copied experts that would have cost nothing");
            }
    {   // an expert of a row or three costs its read whoever has it: none of those are copied, and of the busy ones as many as shorten the wait
        std::vector<int> count(NEXP, 0);
        const auto none = [](int) { return false; };
        BulkCost c;
        c.cpu_share = 1, c.least_us = 141, c.each_us = 65, c.row_us = 22.5;
        for (int e = 0; e < 80; ++e) count[size_t(e)] = 1 + e % 3;
        expect(bulk_split(count, none, c, 1).copied.empty(), "a copy that RAM has no time for");
        // where the next layer's matrices go as fp16: in order, none over another or past an array's end, and what fits nowhere is left out
        const size_t N_ = N, kv = N_ * 512, qa = N_ * 1280, qb = size_t(2) * 4096 * 1280, oa = size_t(2) * 1024 * 4096, ob = N_ * 2048, gu = N_ * 2 * 832, dn = N_ * 832;
        const std::vector<size_t> layer{kv, qa, qb, oa, ob, gu, dn};
        // how many of the seven, in millions of values 2.6, 6.6, 10.5, 8.4, 10.5, 8.5 and 4.3, find a place behind so many rows (room for 10.24 and 5.12 thousand values a free row)
        for (const auto& [rows, places] : {std::pair{32, size_t(7)}, {100, size_t(7)}, {190, size_t(7)}, {512, size_t(7)}, {1024, size_t(6)}, {2048, size_t(4)}, {3000, size_t(3)}, {4000, size_t(0)}, {4096, size_t(0)}}) {
            const size_t left = size_t(4096 - rows) * N_;
            const std::array<size_t, 2> room{2 * left, left};
            const auto at = bulk_places(room, layer);
            std::array<size_t, 2> next{};
            size_t in = 0;
            for (size_t i = 0; i < layer.size(); ++i) {
                if (at[i].first < 0) {
                    expect(next[0] + layer[i] > room[0] && next[1] + layer[i] > room[1], "a matrix left out that would have fitted");
                    continue;
                }
                const auto a = size_t(at[i].first);
                expect(at[i].second == next[a] && at[i].second % 128 == 0 && at[i].second + layer[i] <= room[a], "a matrix over another, or past the array's end");
                next[a] = at[i].second + layer[i], ++in;
            }
            expect(in == places, "how many of a layer's matrices find a place behind a chunk's rows");
        }
        const auto odd = bulk_places({300, 1000}, {100, 200, 0, 128, 900, 1});
        expect(odd == std::vector<std::pair<int, size_t>>{{0, 0}, {1, 0}, {-1, 0}, {0, 128}, {-1, 0}, {1, 256}}, "places in whole pages of 128");
        for (int e = 0; e < 6; ++e) count[size_t(e) * 7] = 40;
        const auto d = bulk_split(count, none, c, 1);
        const double all = double(d.copied.size() + d.cpu.size()) * c.least_us;
        expect(d.copied.size() >= 4 && d.copied.size() <= 6 && d.copied[0] == 0 && std::max(d.copy_us, d.cpu_us) <= std::max(all, 6 * c.copy_us), "the busy experts copied");
        expect(c.cpu_us(1) == c.least_us && c.cpu_us(3) == c.least_us && c.cpu_us(10) == 290, "the pool's prices");
        setenv("FNX_DS41_BULK_CPU_US", "141,65,22.5", 1);
        const auto o = with("2048", nullptr, nullptr);
        expect(o.cpu_least == 141 && o.cpu_each == 65 && o.cpu_row == 22.5, "other prices");
        const auto near = bulk_prices(o, BULK_PRICED), far = bulk_prices(o, BULK_PRICED + 1), was = bulk_prices(BulkOption{}, 190);
        expect(near.cpu_us(2) == 141 && near.cpu_us(10) == 290 && far.cpu_us(2) == was.cpu_us(2) && far.least_us == 0, "for short chunks only");
        setenv("FNX_DS41_BULK_CPU_US", "141,65,22.5,1600", 1);
        const auto longer = with("2048", nullptr, nullptr);
        expect(bulk_prices(longer, 1600).cpu_us(2) == 141 && bulk_prices(longer, 1601).least_us == 0, "for chunks as long as one says");
        for (const char* v : {"", "1,2", "1,2,3,4", "1,2,3,9000", "1,2,3,", "1,2,3,600x", "1,2,0", "1,2,0,600", "a,b,c", "1,2,3x", "inf,65,22.5", "141,inf,22.5", "141,65,inf", "nan,65,22.5", "141,65,nan"}) setenv("FNX_DS41_BULK_CPU_US", v, 1), refuse([&] { with("2048", nullptr, nullptr); });
        unsetenv("FNX_DS41_BULK_CPU_US");
        for (const char* v : {"-1", "8", "16", "31"}) setenv("FNX_DS41_BULK_QUICK", v, 1), refuse([&] { with("2048", nullptr, nullptr); });
        setenv("FNX_DS41_BULK_QUICK", "7", 1), expect(with("2048", nullptr, nullptr).quick == 7, "all three");
        unsetenv("FNX_DS41_BULK_QUICK");
        with(nullptr, nullptr, nullptr);
    }
    BulkPicks p;
    const int wrong[TOPK] = {0, 1, 2, 3, 4, NEXP};
    refuse([&] { p.set(wrong, 1); });
}

// Which reads can be held to the same one stopped behind its first chunk (FNX_DS41_BULK_AGAINST=3), against a walk over the borders that knows nothing of bulk_chunks
void bulk_stops() {
    const auto expect = [](bool ok, const std::string& what) { ++checks; if (!ok) failed(what); };
    BulkOption o;
    o.least = 32;
    const auto refusal = [&](long n, int rows, int from = 20) { o.rows = rows; return bulk_stop_refusal(size_t(n), o, from); };
    const auto is = [&](const std::string& said, const std::string& wanted) { expect(said == wanted, "a refusal: " + said); };
    // 24 December: 13,584 rows in chunks of 2,048 left other bits behind a stop, on main as on a branch; 4 x 3,396, 7 x 1,940 and 7 x 1,939 did not
    is(refusal(13584, 2048), "13584 rows in chunks of up to 2048 tell nothing about a stop: behind it the border at row 3881 moves to 3880. The first 13583 would");
    is(refusal(21006, 2048), "21006 rows in chunks of up to 2048 tell nothing about a stop: behind it the border at row 3819 moves to 3818 (the first of 3 that move). The first 21004 would");
    for (const auto& [n, rows] : {std::pair{13584, 4096}, {13580, 2048}, {13573, 2048}}) is(refusal(n, rows), "");
    is(refusal(4096, 2048), "4096 rows in chunks of up to 2048 tell nothing about a stop: no border moves, but the chunk behind it is dealt out as if the CPU pool were its own");
    is(refusal(2048, 2048), "2048 rows in chunks of up to 2048 tell nothing about a stop: they are one chunk");
    o.least = 4000;
    is(refusal(5000, 2048), "5000 rows in chunks of up to 2048 tell nothing about a stop: the 3334 left behind it are too few for a bulk read and go through windows");
    // the check itself is in a CUDA file: it asks before its first read, with the copies there really are
    std::ifstream file(std::string(FNX_DIR) + "/src/ds41_prefill.cu");
    const std::string source{std::istreambuf_iterator<char>(file), {}};
    size_t place = source.find("std::string Engine::bulk_compare(");
    for (const char* step : {"if (against == 3) {", ".pinned) o.copy = 0;", "= ds41::bulk_stop_refusal(prompt.size(), o, ", "throw std::runtime_error(", "const auto read = [&](bool in_bulk) {"})
        expect((place = source.find(step, place)) != std::string::npos, std::string("the lab's check without, or not in its place: ") + step);
    enum Kind { SAME, SINGLE, FEW, MOVES, ALONE, WHOLE, KINDS };
    long seen[KINDS] = {}, offered = 0;
    for (const int rows : {512, 1024, 2048, 4096})
        for (const int copy : {0, 1, 2})
            for (const int skip : {1, 0})
                for (const int least : {32, 3000})
                    for (const int from : {20, 22}) {
                        o.copy = copy, o.skip = skip, o.least = least;
                        std::string border;   // the first that moves
                        bool alone = false;
                        const auto walk = [&](long n) {
                            const long k = (n + rows - 1) / rows, first = n / k, left = n - first, m = (left + rows - 1) / rows;
                            long moved = 0;
                            border.clear();
                            for (long c = 1; c < k - 1; ++c)
                                if (const long a = n * (c + 1) / k, b = first + left * c / m; a != b && !moved++) border = "the border at row " + std::to_string(a) + " moves to " + std::to_string(b);
                            if (moved > 1) border += " (the first of " + std::to_string(moved) + " that move)";
                            // the first chunk has experts for the second stage where fewer rows are behind it than that stage's second layer reaches back
                            alone = copy == 1 && left < 128 + 127 * (39 - (from + 1));
                            return skip != 1 ? WHOLE : k < 2 ? SINGLE : left < least ? FEW : moved ? MOVES : alone ? ALONE : SAME;
                        };
                        for (long n = least; n < 30000; n += n < 5000 ? 101 : 1009) {
                            const auto said = refusal(n, rows, from);
                            const Kind kind = walk(n);
                            const char* const words[] = {"", "one chunk", "too few", border.c_str(), "no border moves", "leaves the lane whole"};
                            ++seen[kind];
                            expect(said.empty() == (kind == SAME) && said.find(words[kind]) != std::string::npos, "why a read tells nothing about a stop: " + said);
                            expect((said.find("(the first of") != std::string::npos) == (kind == MOVES && border.back() == ')'), "how many borders move: " + said);
                            long fits = kind == MOVES && !alone ? n - 1 : 0;   // the longest that will do; for want of rows none does
                            while (fits > 0 && walk(fits) != SAME) --fits;
                            const size_t at = said.find("The first ");
                            expect(at == std::string::npos ? !fits : std::atol(said.c_str() + at + 10) == fits, "the length it offers, " + std::to_string(fits) + ": " + said), offered += fits > 0;
                        }
                    }
    expect(*std::min_element(seen, seen + KINDS) > 100 && offered > 100, "every kind of read");
}
// FNX_DS41_BUSY: every moment of a stage counts for one thing, held against a walk over the milliseconds
void busy_log() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    BusyLog day;   // two windows through both stages, a draft after them
    day.stage[0].windows = {{40, 70}, {0, 30}}, day.stage[1].windows = {{30, 40}, {70, 80}};
    day.stage[0].window_wait = 10, day.drafts = {{80, 85}}, day.pool_ms = 25;
    const auto is = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    auto s = day.share(0, 0, 100);
    expect(is(s.compute, .5) && is(s.cpu, .1) && is(s.draft, .05) && is(s.other, .2) && is(s.still, .15), "stage 0's time");
    s = day.share(1, 0, 100);
    expect(is(s.compute, .2) && is(s.cpu, 0) && is(s.draft, 0) && is(s.other, .6) && is(s.still, .2), "stage 1's time");
    expect(day.text(0, 100).find("stage 0 compute 50% wait-cpu 10% draft 5% wait-other-stage 20% idle 15%") == 0 && day.text(0, 100).find("cpu pool busy 25% of 100 ms; windows 2, a pass 30.0 and 10.0 ms") != std::string::npos, "the line of it");
    expect(day.share(0, 5, 5).compute == 0, "no time at all");
    unsigned seed = 11;
    const auto draw = [&](int n) { return int((seed = seed * 1103515245u + 12345u) >> 16) % n; };
    for (int round = 0; round < 300; ++round) {
        BusyLog log;
        log.draft_stage = draw(2);
        const auto spans = [&] {
            Spans v;
            for (int i = draw(5); i-- > 0;) { const int a = draw(60); v.push_back({double(a), double(a + draw(20))}); }
            return v;
        };
        for (auto& st : log.stage) {
            st.windows = spans(), st.reads = spans();
            for (const auto& [a, b] : st.reads) st.works.push_back({a, a + 1}), st.works.push_back({b - 2, b});
        }
        log.drafts = spans();
        const int from = draw(10), to = 50 + draw(30);
        for (int k = 0; k < 2; ++k) {
            const auto in = [](const Spans& v, int t) { return std::any_of(v.begin(), v.end(), [&](const auto& x) { return t >= x.first && t < x.second; }); };
            int n[5] = {};
            for (int t = from; t < to; ++t) {
                const auto &me = log.stage[k], &they = log.stage[1 - k];
                if (in(me.windows, t)) ++n[0];
                else if (in(me.reads, t)) ++n[in(me.works, t) ? 0 : 1];
                else if (k == log.draft_stage && in(log.drafts, t)) ++n[2];
                else ++n[in(they.windows, t) || in(they.reads, t) ? 3 : 4];
            }
            const auto r = log.share(k, from, to);
            const double all = to - from;
            expect(is(r.compute, n[0] / all) && is(r.cpu, n[1] / all) && is(r.draft, n[2] / all) && is(r.other, n[3] / all) && is(r.still, n[4] / all), "random days");
        }
    }
}

// A bulk read's order of things with cards that only look whether it is kept (ds41_bulk_flow.hpp): a table's rows are whole when a stage gets them, a hand is written again
// only when both stages are through with it, a chunk never overtakes the one before it in the first stage, the second has them in order, and the caller hears of every
// chunk that is through while the next one is on its way. Then reads that stop between chunks, and whoever may fail.
struct FlowCards {
    static constexpr int LAYERS = 5, ROWS = 64;   // the layers 1 and 3 fetch the tables 0 and 1
    const int n, ways, hands;
    const bool late;
    std::vector<int> rows, ends;
    std::vector<std::vector<float>> emb, ple;     // [hand]
    std::vector<std::atomic<int>> layers, first_done, second_done;   // [chunk]
    std::atomic<int> told{0}, wrong{0};
    int reports = 0, throw_at = -1;               // (throw_at: the chunk where the one named by `fails` does)
    std::string fails;
    BulkWork work;
    FlowCards(int n_, int ways_, bool late_, uint32_t seed)
        : n(n_), ways(ways_), hands(ways_ + 1), late(late_), emb(size_t(hands), std::vector<float>(ROWS, -1)), ple(size_t(hands), std::vector<float>(2 * ROWS, -1)), layers(size_t(n_)),
          first_done(size_t(n_)), second_done(size_t(n_)) {
        std::mt19937 rng(seed);
        for (int c = 0; c < n; ++c) rows.push_back(10 + int(rng() % 90)), ends.push_back((c ? ends.back() : 0) + rows.back());
        const auto nap = [seed](int c, int what) { if (const auto t = (seed * 31u + uint32_t(c) * 17u + uint32_t(what) * 7u) % 5; t > 1) std::this_thread::sleep_for(std::chrono::microseconds(60 * t)); };
        const auto look = [this](bool ok) { if (!ok) ++wrong; };
        const auto may_fail = [this](const char* who, int c) { if (fails == who && c == throw_at) throw std::runtime_error(who); };
        const auto write = [nap](float* to, float v, int c, int what) {   // half of it, a pause, the rest
            std::fill(to, to + ROWS / 2, v), nap(c, what), std::fill(to + ROWS / 2, to + ROWS, v);
        };
        const auto all = [](const float* from, float v) { return std::all_of(from, from + ROWS, [&](float x) { return x == v; }); };
        work.free = [=](int c) { may_fail("free", c), look(second_done[size_t(c - hands)] && first_done[size_t(c - hands)]); };
        work.embed = [=](int c) { may_fail("embed", c), write(emb[size_t(c % hands)].data(), float(c), c, 1); };
        work.engram = [=](int c, int e) { may_fail("engram", c), write(ple[size_t(c % hands)].data() + e * ROWS, float(100 * c + e), c, 2 + e); };
        work.first = [=](int way, int c) {
            look(way == c % ways && all(emb[size_t(c % hands)].data(), float(c)));
            for (int l = 0; l < LAYERS; ++l) {
                if (l == 2) may_fail("first", c);
                if (ways > 1) flow->before(c, l), look(!c || layers[size_t(c) - 1] > l);
                if (l & 1) look(all(flow->table(c, l / 2, ple[size_t(c % hands)].data() + l / 2 * ROWS), float(100 * c + l / 2)));
                nap(c, 5 + l), layers[size_t(c)] = l + 1;
                flow->rows_in(c, l);
            }
            first_done[size_t(c)] = 1;
        };
        work.second = [=](int c) {
            may_fail("second", c);
            look(first_done[size_t(c)] && (!c || second_done[size_t(c) - 1]) && all(emb[size_t(c % hands)].data(), float(c)));
            for (int ms = 0; c && told < ends[size_t(c) - 1] && fails.empty(); ++ms) {   // it is not through before the caller has been told of the one before it
                if (ms == 3000) { look(false); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            nap(c, 11), second_done[size_t(c)] = 1;
        };
        work.through = [=](int r) {
            may_fail("through", reports);
            look(reports < n - 1 && r == ends[size_t(reports)]), ++reports, told = r;
        };
    }
    BulkFlow* flow = nullptr;
    std::atomic<bool> broken{false};
};
void bulk_flow() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const auto run = [&](FlowCards& cards, std::string* why = nullptr, int no_thread = -1) {   // how many chunks; why: what failed
        BulkFlow flow(cards.broken, cards.rows, cards.ways, cards.hands, 2, cards.late);
        cards.flow = &flow;
        if (no_thread >= 0)
            flow.thread = [no_thread](std::function<void()> f) mutable {
                if (!no_thread--) throw std::runtime_error("no thread");
                return std::thread(std::move(f));
            };
        const int n = flow.run(cards.work);
        if (why && flow.failed()) try { std::rethrow_exception(flow.failed()); } catch (const std::exception& e) { *why = e.what(); }
        else if (flow.failed()) ++cards.wrong;
        if (why && flow.beside_failed) *why += "beside";
        bool refused = false;
        try { BulkFlow next(cards.broken, cards.rows, cards.ways, cards.hands, 2, cards.late); } catch (const std::runtime_error&) { refused = true; }
        expect(cards.broken == bool(flow.failed()) && refused == cards.broken, "a read that failed is the last one; one that was stopped, or beside which something failed, is not");
        return n;
    };
    uint32_t seed = 0;
    for (const int ways : {1, 2})
        for (const bool late : {false, true})
            for (int n = 1; n <= 6; ++n) {
                for (int round = 0; round < 6; ++round) {
                    FlowCards cards(n, ways, late, ++seed);
                    expect(run(cards) == n && !cards.wrong && cards.reports == n - 1, "a bulk read's order, and a word after every chunk but the last");
                    if (cards.wrong) return;   // (one is enough: each that waits for a word in vain takes seconds)
                }
                for (int stop = 1; stop < n; ++stop) {   // it is asked twice a chunk: whether to go on, and before that whether to look the next one's rows up
                    FlowCards cards(n, ways, late, ++seed);
                    int asked = 0;
                    cards.work.go_on = [&] { return ++asked != 2 * stop; };
                    // (its last chunk may have been told of while it was still to go on)
                    expect(run(cards) == stop && !cards.wrong && (cards.reports == stop - 1 || cards.reports == stop), "a bulk read stopped between two chunks");
                }
                {   // others at the cards meanwhile; and when they fail the read is finished first
                    FlowCards cards(n, ways, late, ++seed);
                    int turns = 0;
                    std::string why;
                    cards.work.beside = [&] { if (++turns == 3) throw std::runtime_error("theirs"); return turns & 1; };
                    expect(run(cards, &why) == n && !cards.wrong && why == (turns >= 3 ? "beside" : ""), "what runs beside a read");
                }
                for (const char* who : {"free", "embed", "engram", "first", "second", "through"})
                    for (int at = 0; at < n; ++at) {
                        if (!std::strcmp(who, "free") && at < ways + 1) continue;
                        if (!std::strcmp(who, "through") && at == n - 1) continue;
                        FlowCards cards(n, ways, late, ++seed);
                        cards.fails = who, cards.throw_at = at;
                        std::string why;
                        run(cards, &why);
                        expect(why == who, "a bulk read that failed says who did");
                    }
                for (int k = 0; k < ways + 2; ++k) {
                    FlowCards cards(n, ways, late, ++seed);
                    cards.fails = "nobody";
                    std::string why;
                    run(cards, &why, k);
                    expect(why == "no thread", "a thread that cannot start ends the read, and the others with it");
                }
            }
    // Chunks that end one right after the other, while the caller is busy with something else: it hears of every one's end, in order, but the last's. None goes through the
    // second stage before the caller, all of them given out, is with that other thing; and it comes back from there when all of them are through
    for (const int n : {2, 3, 5}) {
        std::atomic<bool> busy{false}, over{false};   // over: the second stage's thread has nothing left to do
        const auto until = [](const std::atomic<bool>& it) { while (!it) std::this_thread::sleep_for(std::chrono::microseconds(50)); };
        std::vector<int> heard, ends;
        for (int c = 1; c < n; ++c) ends.push_back(10 * c);
        BulkWork work;
        work.free = work.embed = [](int) {};
        work.engram = work.first = [](int, int) {};
        work.second = [&](int) { until(busy); };
        work.beside = [&] { busy = true, until(over); return false; };
        work.through = [&](int rows) { heard.push_back(rows); };
        std::atomic<bool> broken{false};
        BulkFlow flow(broken, std::vector<int>(size_t(n), 10), n, n + 1, 2, false);   // (all of them at once: nothing to wait for before the last is given out)
        int threads = 0;
        flow.thread = [&](std::function<void()> f) {
            const bool second = ++threads == n + 2;
            return std::thread([&over, second, f] { f(); if (second) over = true; });
        };
        expect(flow.run(work) == n && !flow.failed() && busy && heard == ends, "chunks that end together are told of one by one");
        try { BulkFlow late(broken, {5}, 1, 2, 2, false); throw std::runtime_error("a card, behind the last chunk"); } catch (const std::runtime_error&) {}
        expect(broken, "what fails where the cards are waited for ends it, too");
    }
    for (const auto& w : std::vector<std::pair<int, int>>{{0, 1}, {1, 1}, {2, 2}}) {
        bool refused = false;
        std::atomic<bool> broken{false};
        try { BulkFlow bad(broken, {5}, w.first, w.second, 2, false); } catch (const std::logic_error&) { refused = true; }
        expect(refused, "a bulk read without a hand to spare");
    }
}

// The lab's list of reads: what it says, and what must not pass for a run that has measured something
void turns_lists() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const auto of = [](const char* text, size_t tokens, bool judged = true, bool moved = false) { std::istringstream in(text); return turns_cuts(in, tokens, 32, judged, moved); };
    const auto refused = [&](const char* text, size_t tokens, const char* why, bool judged = true, bool moved = false) {
        try { of(text, tokens, judged, moved); } catch (const std::runtime_error& e) { return std::strstr(e.what(), why) != nullptr; }
        return false;
    };
    using Reads = std::vector<std::pair<int, int>>;
    const auto c = of("0 100\n150 300\n\n 340\t480 \r\n", 500);
    expect(c.reads == Reads{{0, 100}, {150, 300}, {340, 480}} && c.behind == std::vector<int>{32, 19} && of("0 100\n150 300", 500).reads == Reads{{0, 100}, {150, 300}}, "a list of reads, and what is known behind each");
    expect(refused("", 500, "there is none") && refused("0 100\n", 500, "a turn behind the first read is missing"), "a list without a turn");
    expect(refused("0 100\n150 499\n", 500, "nothing to hold an answer to") && of("0 100\n150 499\n", 500, false).behind == std::vector<int>{0}, "a read with nothing behind it");
    expect(refused("0 100\n150 500\n", 500, "reads to 500 of 500") && refused("0 100\n150 150\n", 500, "reads to 150"), "a read past the text, or of nothing");
    expect(refused("5 100\n150 200\n", 500, "begins at 0") && refused("0 100\n100 200\n", 500, "before the one above"), "reads out of order");
    for (const char* last : {"150 x\n", "x 200\n", "150 200\n300", "150 200\n99999999999999999999", "150 200\n99999999999999999999 300", "150 200\n300 99999999999999999999", "150 200 7\n", "150 20.5\n"})
        expect(refused(("0 100\n" + std::string(last)).c_str(), 500, "not two numbers"), "a line that is no read, the last one too");
    // an arm that has experts change places goes over other text of the conversation first, all of it before the turn
    expect(refused("0 4\n5 8\n", 20, "83 tokens before it, and there are 5", true, true) && of("0 4\n5 8\n", 20).reads.size() == 2 && of("0 70\n83 90\n", 100, true, true).reads.size() == 2, "a turn too early for it");
    for (int held = TURNS_MOVED; held < 3000; ++held)
        for (size_t turn : {1, 2, 7, 40})
            if (const int from = turns_moved_from(turn, held); from < 0 || from + TURNS_MOVED > held) return expect(false, "other text past the turn");
}

// The windows between a turn's reads and what comes before it stay within the text
void turns_windows() {
    for (int held = 1; held < 100; ++held) {
        ++checks;
        const int n = turns_settling(100, held);
        if (n != (held < 97 ? 3 : 100 - held)) return failed("three windows to settle in, or as many as the text has tokens for");
    }
}

// The lab's table (serve/ds41/test_read_gate.py reads the same one): it ends when every line that was to come has, and not before
void turns_tables() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::tmpfile(), std::fclose);
    const auto text = [&] {
        std::string s;
        std::rewind(file.get());
        for (int c; (c = std::fgetc(file.get())) != EOF;) s += char(c);
        return s;
    };
    TurnsTable table(file.get(), "ids.bin a.cuts", {"-", "FNX_X=1"}, {2, 1}, 1);
    std::string lines;
    for (const auto& [turn, token] : std::vector<std::pair<int, int>>{{1, 0}, {1, 1}, {2, 0}})
        for (int arm = 0; arm < 2; ++arm) {
            expect(!table.whole() && text().find("# end") == std::string::npos, "a table that lacks a line has no end");
            table.row({size_t(turn), 190, 4000 * turn, token, size_t(arm), 0, 1.25 + arm, 0.5, 7, 2, {0.001 * arm, 0.001 - 0.001 * arm}});
            lines += std::to_string(turn) + " 190 " + std::to_string(4000 * turn) + " " + std::to_string(token) + (arm ? " 1 0 2.250000 0.5000 7 2.0000 1.0000e-03 0.0000e+00\n" : " 0 0 1.250000 0.5000 7 2.0000 0.0000e+00 1.0000e-03\n");
        }
    expect(table.whole() && text() == "# ids.bin a.cuts: turn, rows read, tokens held, token behind them, arm, repeat, what the text's next token costs (nat), entropy, first choice, its lead over the second (nat), KL to it "
                                      "from every arm\n# arm 0 -\n# arm 1 FNX_X=1\n# reads 2 1\n" + lines + "# end\n", "the lab's table, line for line");
    bool threw = false;
    try { table.row({3, 1, 1, 0, 0, 0, 0, 0, 0, 0, {}}); } catch (const std::logic_error&) { threw = true; }
    expect(threw, "a line more than it was to have");
}

// The thread beside a bulk read: every job once, whether it watched or slept; a failure comes out of the join, and the next job runs
void errand() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    Errand thread;
    int done = 0;   // (nobody but the job touches it between start and join)
    for (int watch : {0, 1, 1000})
        for (int k = 0; k < 3000; ++k) {
            thread.watch_us = watch;
            const int add = k % 7;
            thread.start([&, add] { done += add; });
            thread.join();
            if (k % 1000 == 999) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    expect(done == 3 * (3000 / 7 * 21 + 0 + 1 + 2 + 3), "every job, once");
    bool threw = false;
    thread.start([] { throw std::runtime_error("two"); });
    try { thread.join(); } catch (const std::runtime_error& e) { threw = !std::strcmp(e.what(), "two"); }
    expect(threw, "a job that failed");
    thread.start([&] { done = 1; });
    threw = false;
    try { thread.start([] {}); } catch (const std::logic_error&) { threw = true; }
    thread.join(), thread.join();
    expect(threw && done == 1, "the job after a failure, and one job at a time");
    HoldBack back;
    try {
        CpuPart part(&thread, back);
        part.start([&] { std::this_thread::sleep_for(std::chrono::milliseconds(3)); done = 10; });
        throw 1;
    } catch (int) {}
    expect(done == 10, "joined on the way out of a scope that failed");
    for (int k = 0; k < 200; ++k) {
        Errand brief;
        brief.watch_us = k % 2 * 1000;
        if (k % 4 > 1) brief.start([&] { ++done; }), brief.join();
    }
    expect(done == 110, "threads that go watching, asleep, and without ever a job");
}

// FNX_DS41_HOST_CPUS: threads that nothing has pinned go to its CPUs, a pinned one stays, and unset again they are back
// The profile that is served, on eight cards one of its own, taken by what the engine and the server read their settings with, in a process of its own: only the
// front end's keys used to be checked, and it started no engine. (Four cards have no pool to serve from.)
constexpr const char* SERVED = fnx::NCARD == 8 ? "serve/sfnx-ds41-8card.json" : "serve/sfnx-ds41.json";
// What f answers with these settings alone, in a process of its own: a load settles the stages for the one it is in.
int apart(const std::vector<std::pair<std::string, std::string>>& env, const std::function<int()>& f) {
    std::fflush(stdout);
    const pid_t child = fork();
    if (!child) {
        std::vector<std::string> had;
        for (char** e = environ; *e; ++e)
            if (!std::strncmp(*e, "FNX_", 4)) had.emplace_back(*e, std::strchr(*e, '='));
        for (const auto& name : had) unsetenv(name.c_str());
        for (const auto& [name, value] : env) setenv(name.c_str(), value.c_str(), 1);
        const int answer = f();
        std::fflush(stdout), _exit(answer);
    }
    int status = -1;
    return child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
// What an engine of the profile's size would have of its settings (stands_of in ds41_prefill.cu): the last stage's cards for the drafter, six lanes of 262,144 positions
Stands as_it_would_stand(const LoadOptions& o, int lanes = 6, int context = 262144) {
    return stands(o.split, o.bulk, draft_cards_option() ? fnx::stage(fnx::nstages() - 1).nc : 1, pool_positions(context, lanes), lanes);
}
// Whether an engine starts with them, as far as that can be said without a card or a file.
bool starts(const std::vector<std::pair<std::string, std::string>>& env, bool say) {
    return !apart(env, [&]() -> int {
        const char* wrong = nullptr;
        try {
            const auto o = load_options(0);
            if (!o.cpu_pool || !o.adapt.swaps || !o.bulk.rows || !o.split || !o.compact || o.drafter < 0 || fnx::nstages() != 2) wrong = "is not the fast one";
            const bool pair = paired_server_option();
            if (!server_pipe_option(pair, fnx::nstages(), fnx::windows_at_once()) || !server_slots_option()) wrong = "does not keep every stream in a slot, two groups at once";
            server_prompt_pairs_option(o.pipeline && o.prompt_rows == WIDE_PROMPT, false, admission_stride(pair));
            bulk_share_option(o.bulk.rows > 0), solo_routes_option(o.cpu_pool), reserve_option();
            settings_fit(tries_option(), tile_rows_option(), as_it_would_stand(o));
            if (read_line_option(o.bulk.rows && o.bulk.beside).how != (fnx::NCARD == 8 ? 2 : 0)) wrong = "does not have short reads one behind the other as it was tried";
            if (fnx::batch_drafts_option(std::getenv("FNX_BATCH_DRAFTS")) != fnx::BatchDrafts::block || !std::getenv("FNX_DSPARK")) wrong = "has no block drafts";
        } catch (const std::exception& e) {
            if (say) std::printf("%s: %s\n", SERVED, e.what());
            wrong = "is refused";
        }
        if (wrong && say) std::printf("%s: the served profile %s\n", SERVED, wrong);
        return wrong != nullptr;
    });
}
std::vector<std::pair<std::string, std::string>> served_env() {
    std::ifstream file(std::string(FNX_DIR) + "/" + SERVED);
    const std::string all((std::istreambuf_iterator<char>(file)), {});
    const size_t from = all.find("\"env\""), to = all.find('}', from);
    std::vector<std::pair<std::string, std::string>> env;
    if (from != std::string::npos && to != std::string::npos) {
        const std::string text = all.substr(from + 5, to - from - 5);
        const std::regex pair("\"([A-Z0-9_]+)\"\\s*:\\s*\"([^\"]*)\"");
        for (std::sregex_iterator i(text.begin(), text.end(), pair), end; i != end; ++i) env.emplace_back((*i)[1], (*i)[2]);
    }
    return env;
}
void served_profile() {
    if (fnx::NCARD < 6) return;
    const auto env = served_env();
    ++checks;
    if (env.empty() || !starts(env, true)) return failed(std::string(SERVED) + " starts no engine");
    const std::string beyond = std::to_string(fnx::NCARD);
    const std::pair<const char*, const char*> wrongs[] = {{"FNX_DSPARK_DEVICE", beyond.c_str()}, {"FNX_DSPARK_DEVICE", "one"}, {"FNX_DS41_BULK_BESIDE_FROM", "-1"}, {"FNX_DS41_ADAPT_LEAD", "65"}};
    for (const auto& wrong : wrongs) {   // the same with one of its settings wrong
        auto other = env;
        const auto at = std::find_if(other.begin(), other.end(), [&](const auto& e) { return e.first == wrong.first; });
        if (at == other.end()) other.emplace_back(wrong);
        else at->second = wrong.second;
        ++checks;
        if (starts(other, false)) failed(std::string("the served profile starts with ") + wrong.first + "=" + wrong.second);
    }
}
// FNX_DS41_COLD=copy: a list that no router can have written fails its window with a reason, it used to end the process.
void copy_lists() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    const auto fault = [](std::vector<int> list, int layer, int entries) { return copy_list_fault(list.data(), layer, entries) != nullptr; };
    const int first = 3 * NEXP, last = 4 * NEXP - 1, most = fnx::MAXT * TOPK;
    std::vector<int> full(size_t(most) + 1, first);
    full[0] = most;
    expect(!fault({0}, 3, 1) && !fault({2, first, last}, 3, 2) && !fault(full, 3, most), "lists of a layer's own experts");
    expect(fault({-1}, 3, 8) && fault({most + 1}, 3, 1 << 20), "a length that no window has");
    expect(fault({2, first, last}, 3, 1), "more than the ring holds");
    expect(fault({2, first, last + 1}, 3, 8) && fault({1, first - 1}, 3, 8), "an expert of another layer");
    // and a Model whose lists nobody looks at is not loaded: its cold experts all page-locked, and no CPU pool. (Eight cards have none without the pool, whatever the backing.)
    for (const auto& [backing, answer] : {std::pair{"ring", 0}, {"full", 1}})
        expect(apart({{"FNX_DS41_COLD", "copy"}, {"FNX_DS41_ENGRAM", "none"}, {"FNX_DS41_BACKING", backing}}, [] {
                   try { load_options(0); } catch (const std::exception& e) { return std::strstr(e.what(), "copy lists") ? 1 : 2; }
                   return 0;
               }) == (fnx::NCARD == 8 ? 2 : answer), "FNX_DS41_BACKING without the CPU pool");
    // what the card then copies by: nothing where the list was wrong, else as it was
    std::vector<int> bad{-1, first}, good{2, first, last};
    expect(take_copy_list(bad.data(), 3, 8) && bad[0] == 0 && !take_copy_list(good.data(), 3, 8) && good == std::vector<int>({2, first, last}), "a wrong list is an empty one from then on");
}
void host_threads() {
    const auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    for (const char* v : {"17", "", "3,", "5-4", "a,b", "3,4000", "1-", ",1,2"}) {
        bool threw = false;
        try { cpu_list(v); } catch (const std::runtime_error&) { threw = true; }
        expect(threw, "a CPU list that has to be refused");
    }
    const auto l = cpu_list("17,35,53-55");
    expect(CPU_COUNT(&l) == 5 && CPU_ISSET(17, &l) && CPU_ISSET(35, &l) && CPU_ISSET(54, &l), "a CPU list");
    cpu_set_t mine;
    CPU_ZERO(&mine);
    expect(sched_getaffinity(0, sizeof mine, &mine) == 0, "this thread's CPUs");
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &mine)) cpus.push_back(c);
    if (cpus.size() < 3) return;   // nothing to choose from
    std::atomic<int> ready{0};
    std::atomic<bool> stop{false};
    pid_t loose = 0, pinned = 0;
    const auto wait = [&] { ++ready; while (!stop) std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
    std::thread a([&] { loose = gettid(); wait(); });
    std::thread b([&] {
        pinned = gettid();
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpus[0], &one);
        sched_setaffinity(0, sizeof one, &one);
        wait();
    });
    while (ready < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto where = [](pid_t t) { cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(t, sizeof s, &s); return s; };
    setenv("FNX_DS41_HOST_CPUS", (std::to_string(cpus[1]) + "," + std::to_string(cpus[2])).c_str(), 1);
    host_cpus();
    auto s = where(loose), p = where(pinned), me = where(0);
    expect(CPU_COUNT(&s) == 2 && CPU_ISSET(cpus[1], &s) && CPU_ISSET(cpus[2], &s) && CPU_EQUAL(&s, &me), "threads nothing has pinned on the CPUs asked for");
    expect(CPU_COUNT(&p) == 1 && CPU_ISSET(cpus[0], &p), "a pinned thread left where it is");
    unsetenv("FNX_DS41_HOST_CPUS");
    host_cpus();
    s = where(loose), p = where(pinned);
    expect(CPU_EQUAL(&s, &mine) && CPU_COUNT(&p) == 1, "and back where they were");
    stop = true;
    a.join(), b.join();
}

void test_prompt_width() {
    auto expect = [](bool ok, const char* why) { ++checks; if (!ok) failed(why); };
    auto refuse = [&](auto action) {
        bool rejected = false;
        try { action(); } catch (const std::runtime_error&) { rejected = true; }
        expect(rejected, "accepted unsupported wide prompt");
    };
    const char* key = "FNX_DS41_PROMPT_ROWS";
    unsetenv(key);
    unsetenv("FNX_TIER_ADMIT");
    unsetenv("FNX_DS41_ADMIT_OVERLAP");
    unsetenv("FNX_DS41_PREFILL");
    expect(prompt_width_option(false) == 16, "default prompt width");
    setenv(key, "32", 1);
    setenv("FNX_TIER_ADMIT", "1", 1);
    refuse([] { prompt_width_option(true); });
    unsetenv("FNX_TIER_ADMIT");
    expect(prompt_width_option(true) == 32, "wide prompts with nothing said about the older admission");
    setenv("FNX_TIER_ADMIT", "0", 1);
    refuse([] { prompt_width_option(false); });
    setenv("FNX_DS41_PREFILL", "fast", 1);
    refuse([] { prompt_width_option(true); });
    setenv("FNX_DS41_PREFILL", "simple", 1);
    setenv("FNX_DS41_ADMIT_OVERLAP", "1", 1);
    refuse([] { prompt_width_option(true); });
    setenv("FNX_DS41_ADMIT_OVERLAP", "0", 1);
    expect(prompt_width_option(true) == 32, "explicit prompt width");
    // What window graphs take of a card, against the 1,024 MiB the default leaves and the moving experts' 180. One took 9.2 on a card with 27 layers.
    unsetenv("FNX_DS41_GRAPH_BY_ROWS");
    unsetenv("FNX_GRAPH_SLOTS");
    using fnx::graph_slots;
    const auto four = fnx::one_stage(4, 40), six = fnx::parse_stages("0-3:0-27,4-5:27-40", 6, 40);
    const auto alone = graph_room(four, 1), rows = graph_room(six, 2), rows4 = graph_room(six, 4);
    expect(!alone.by_rows && alone.slots == 1 && alone.slots == graph_slots(false, 1), "four cards in one stage keep one graph a size");
    require_graph_room(alone, 180, 1024);   // (throws when it refuses: four cards loaded with nothing set)
    expect(alone.mib >= 90 + 34 * 12.6, "a graph of all 40 layers is larger");   // (9.2 with 27 of them, 5.5 with 13)
    expect(rows.by_rows && rows.slots == graph_slots(true, 2) && rows.mib >= 90 + 32 * 9.2, "one a row count and window");
    expect(rows4.mib >= 90 + 64 * 9.2 && rows4.mib > rows.mib, "four windows in flight have a graph each of every size");
    require_graph_room(rows4, 180, 1024);
    refuse([&] { require_graph_room(rows, 180, rows.mib + 179); });
    setenv("FNX_GRAPH_SLOTS", "4", 1);
    refuse([&] { require_graph_room(graph_room(four, 1), 0, 1024); });
    setenv("FNX_DS41_GRAPH_BY_ROWS", "0", 1);
    expect(graph_room(six, 2).mib >= 90 + 136 * 9.2, "four of each size for lanes alone and four for several (a server died of the 80th)");
    refuse([&] { require_graph_room(graph_room(six, 2), 0, 1024); });
    unsetenv("FNX_GRAPH_SLOTS");
    expect(!graph_by_rows_option(2), "a graph a split when asked for");
    setenv("FNX_DS41_GRAPH_BY_ROWS", "2", 1);
    refuse([] { graph_by_rows_option(2); });
    unsetenv("FNX_DS41_GRAPH_BY_ROWS");
    // two windows of one size in flight need two graphs of it: the second launch would find none
    setenv("FNX_GRAPH_SLOTS", "1", 1);
    refuse([] { graph_by_rows_option(2); });
    expect(graph_by_rows_option(1), "one graph a size for one window at a time");
    setenv("FNX_GRAPH_SLOTS", "2", 1);
    expect(graph_by_rows_option(2), "two for two");
    unsetenv("FNX_GRAPH_SLOTS");
    struct {
        long mib = 500;
        void warm_graphs() { mib -= 3; }
        long vram_left() const { return mib; }
    } cards;
    expect(warm_then_measure(cards) == 497, "what is left is looked at once the warm-up has taken its part");
    expect(reserve_option() == 128, "the reserve");
    for (const char* mib : {"15", "0", "-1"}) {
        setenv("FNX_DS41_RESERVE_MIB", mib, 1);
        refuse([] { reserve_option(); });
    }
    setenv("FNX_DS41_RESERVE_MIB", "16", 1);
    expect(reserve_option() == 16, "the least reserve");
    unsetenv("FNX_DS41_RESERVE_MIB");
    bulk_plan();
    bulk_stops();
    errand();
    copy_lists();
    served_profile();
    bulk_flow();
    turns_lists();
    turns_windows();
    turns_tables();
    host_threads();
    busy_log();
    expect(state_holder(2, 0, 0) == 0 && state_holder(0, 0, 0) == 0 && state_holder(1, 0, 1) == 1 && state_holder(2, 0, 1) == 0 && state_holder(4, 4, 4) == 4 && state_holder(5, 4, 0) == 4 &&
               state_holder(3, 0, -1) == 0, "a saved lane's rows of the draft go with the drafter's card");
    ff_split_refined();
    for (auto value : {"0", "1", "17", "31", "33", "64", "-1", "32x", ""}) {
        setenv(key, value, 1);
        refuse([] { prompt_width_option(true); });
    }
    for (auto name : {key, "FNX_TIER_ADMIT", "FNX_DS41_ADMIT_OVERLAP", "FNX_DS41_PREFILL"}) unsetenv(name);
    for (int width : {16, 32}) {
        for (int n = 0; n <= 4096; ++n) {
            int at = 0, windows = 0, wide = 0;
            while (at < n) {
                const int rows = prompt_chunk(n - at, width);
                const bool full = rows == 32;
                if (rows < 1 || rows > n - at || rows > width) { failed("bad prompt chunk"); return; }
                const int bucket = prompt_bucket(rows, full, width);
                int copied = 0;
                prompt_tiles(rows, [&](int r, int count) {
                    if (r != copied || count < 1 || count > 16) failed("gap in prompt tiles");
                    copied += count;
                });
                if (copied != rows || bucket != (full ? 0 : rows)) failed("prompt bucket or projection span");
                ++windows;
                wide += full;
                at += rows;
            }
            const int large = width == 32 ? n / 32 : 0;
            expect(at == n && wide == large && windows == large + (n - large * 32 + 15) / 16, "prompt window geometry");
        }
    }
    refuse([] { prompt_bucket(32, true, 16); });
    refuse([] { prompt_bucket(16, true, 32); });
    refuse([] { prompt_chunk(100, 31); });
    for (int n : {-1, 0, 17, 31, 32, 33, 64}) {
        refuse([=] { prompt_bucket(n, false, 32); });
        if (n != 32) refuse([=] { prompt_tiles(n, [](int, int){}); });
    }
}

void test_attn_tree() {
    namespace da = fnx::ds41_attn;
    const char* key = "FNX_DS41_ATTN_TREE";
    unsetenv(key);
    ++checks;
    if (da::attn_tree_option()) failed("attention tree default");
    for (const char* value : {"0", "1", "", " 1", "1x", "4294967297", "2", "-1"}) {
        setenv(key, value, 1);
        ++checks;
        bool accepted = false, enabled = false;
        try {
            enabled = da::attn_tree_option();
            accepted = true;
        } catch (const std::runtime_error& e) {
            if (!std::strstr(e.what(), key)) failed("attention tree diagnostic");
        }
        const bool want = !std::strcmp(value, "1");
        if (accepted != (want || !std::strcmp(value, "0")) || enabled != want) failed("attention tree option");
    }
    unsetenv(key);
    // All basis columns, then cancellation, exponent variation and signed zero.
    // Compare each live intermediate to the shared-memory reduction. The four
    // warps start with identical lane values and broadcast the same root.
    for (int row = 0; row < 512; ++row) {
        float input[128], baseline[128], warp[32];
        for (int i = 0; i < 128; ++i) {
            float x = std::ldexp(float((row * 19 + i * 17) % 37 - 18), (i * 7 + row * 11) % 61 - 30);
            if (row < 128) x = i == row ? 1.f : 0.f;
            else if (row == 128) x = -0.f;
            else if (row == 129) x = i == 0 ? 1e20f : i == 32 ? 1.f : i == 64 ? -1e20f : 0.f;
            input[i] = baseline[i] = x;
        }
        for (int lane = 0; lane < 32; ++lane) warp[lane] = da::attn_tree_lane(input, lane);
        for (int d = 64; d; d /= 2) {
            for (int i = 0; i < d; ++i) baseline[i] += baseline[i+d];
            if (d < 32)
                for (int i = 0; i < d; ++i) warp[i] += warp[i+d];
            if (d <= 32) {
                ++checks;
                if (std::memcmp(warp, baseline, d*sizeof(float))) failed("attention tree order");
            }
        }
    }
}

void test_score_grid() {
    namespace da = fnx::ds41_attn;
    const char* key = "FNX_DS41_SCORE_GRID";
    unsetenv(key);
    for (bool warp : {false, true}) {
        ++checks;
        if (da::score_grid_option(warp)) failed("grid default");
    }
    for (const char* value : {"0", "1", "", " 1", "-1", "2", "4294967297", "1x"}) {
        setenv(key, value, 1);
        for (bool warp : {false, true}) {
            ++checks;
            const bool enabled = !warp && !std::strcmp(value, "1");
            const bool ok = enabled || !std::strcmp(value, "0");
            try {
                if (da::score_grid_option(warp) != enabled || !ok) failed("score grid option");
            } catch (const std::runtime_error&) { if (ok) failed("score grid refusal"); }
        }
    }
    unsetenv(key);
    // Simulate the CTA visits and the separate mask stores. A mapped row
    // reverses the columns, so its earliest key is in the last position.
    for (int stride : {1, 17, 511, 512, 513, 601, 16384, 65537})
        for (int visible : {0, 1, 15, 255, 511, 512, 513, 16383, 65537})
            for (bool mapped : {false,true})
                for (int count : {-1,0,1,256,513,stride-1,stride,stride+1}) {
                    const int end = da::score_end(stride,visible,mapped,count);
                    const int blocks = std::min(stride,da::score_blocks);
                    std::vector<int> written(stride);
                    auto key_id = [&](int col) { return mapped ? stride - col - 1 : col; };
                    for (int b=0; b<blocks; ++b) {
                        for (int j=b; j<end; j+=blocks)
                            written.at(j) += key_id(j) < visible && j < count ? 2 : 1;
                        for (int tid=0; tid<128; ++tid)
                            for (int j=end+b*128+tid; j<stride; j+=blocks*128) ++written.at(j);
                    }
                    ++checks;
                    if (end < 0 || end > stride || blocks > 512) failed("bounded score geometry");
                    for (int j=0; j<stride; ++j)
                        if (written[j] != (j < count && key_id(j) < visible ? 2 : 1)) {
                            failed("missing, duplicate or out-of-bounds score");
                            break;
                        }
                }
    // The candidate count is the extent, even with holes, a newest partial
    // block or an empty list. Every local maximum is an index plus one.
    for (int last : {-1, 0, 1, 6, 7, 8, 32, 63, 127, 128, 8193, 16383}) {
        std::array<int,128> ends{};
        for (int j=0; j<16384; ++j)
            if (j == last || (j < last && j % 9 == 0)) ends[j%128] = j+1;
        for (int d=16; d; d/=2)
            for (int i=0; i<128; ++i)
                if (i%32+d < 32) ends[i] = std::max(ends[i],ends[i+d]);
        ++checks;
        if (std::max({ends[0],ends[32],ends[64],ends[96]}) != last+1) failed("grid candidate extent");
    }
}

void test_index_prefix() {
    using fnx::ds41_attn::TopExtent;
    const char* key = "FNX_DS41_INDEX_PREFIX";
    unsetenv(key);
    ++checks;
    if (fnx::ds41_attn::index_prefix_option()) failed("prefix default");
    for (const char* v : {"", "0", "1", "2", "-1", " 1", "1x", "4294967297"}) {
        setenv(key, v, 1);
        ++checks;
        const bool enabled = !std::strcmp(v, "1");
        const bool ok = enabled || !std::strcmp(v, "0");
        try {
            if (fnx::ds41_attn::index_prefix_option() != enabled || !ok) failed("prefix acceptance");
        } catch (const std::runtime_error& e) {
            if (ok || !std::strstr(e.what(), key)) failed("prefix refusal");
        }
    }
    unsetenv(key);

    // Exercise the per-thread prefix proof and model its block reductions.
    // A dense identity prefix is the only shape that can bypass the ordinary sort.
    using Item = std::pair<int, int>; // score, global id
    auto verify = [&](const std::vector<Item>& input, int k) {
        TopExtent parts[256], span;
        std::vector<Item> valid;
        int expected_end = 0;
        bool dense = true;
        for (int j = 0; j < (int) input.size(); ++j) {
            const auto [score, id] = input[j];
            const bool live = score >= 0 && id >= 0;
            parts[j % 256].visit(j, id, live);
            if (live) {
                expected_end = j + 1;
                dense = dense && j == (int) valid.size() && id == j;
                valid.push_back(input[j]);
            }
        }
        for (const auto& part : parts) {
            span.end = std::max(span.end, part.end);
            span.identity = span.identity && part.identity;
        }
        const bool direct = span.direct((int) valid.size(), k);
        ++checks;
        if (span.end != expected_end || direct != (dense && (int) valid.size() <= k)) failed("invalid top extent");
        auto select = [k](std::vector<Item> v) {
            std::sort(v.begin(), v.end(), [](Item a, Item b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            std::vector<int> ids;
            for (auto [score, id] : v)
                if (score >= 0 && id >= 0 && (int) ids.size() < k) ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            ids.resize(k, -1);
            return ids;
        };
        std::vector<int> actual(k, -1);
        if (direct) {
            for (int j = 0; j < span.end; ++j) actual[j] = j;
        } else {
            actual = select(std::vector<Item>(input.begin(), input.begin() + span.end));
        }
        ++checks;
        if (actual != select(valid)) failed("prefix changed selected IDs");
    };
    for (int mask = 0; mask < 256; ++mask) {
        std::vector<Item> v;
        for (int j = 0; j < 8; ++j) v.emplace_back((mask >> j) & 1 ? j % 3 : -1, j);
        for (int k : {1, 3, 8}) verify(v, k);
    }
    for (int size : {0, 1, 7, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 8191, 8192, 8193, 16383, 16384}) {
        for (int k : {512, 2048}) {
            std::vector<Item> v(16384, {-1, -1});
            for (int j = 0; j < size; ++j) v[j] = {j % 11, j};
            verify(v, k);
            if (size > 1) {
                std::swap(v[0], v[size - 1]);
                verify(v, k);
                v[size / 2].second = -1;
                verify(v, k);
            }
        }
    }
}

void test_index_warp() {
    const char* key = "FNX_DS41_INDEX_WARP";
    for (const char* value : {"", "0", "1", "2", "1x", "4294967297", "-1", " 1"}) {
        if (*value) setenv(key, value, 1);
        else unsetenv(key);
        ++checks;
        const bool on = !std::strcmp(value, "1");
        const bool valid = !*value || on || !std::strcmp(value, "0");
        try {
            if (fnx::ds41_attn::index_warp_option() != on || !valid) failed("warp admission");
        } catch (const std::runtime_error& e) {
            if (valid || !std::strstr(e.what(), key)) failed("warp refusal");
        }
    }
    unsetenv(key);
    // Reverse signs and mix scales so a different addition order can lose a small term.
    for (int h = 0; h < 32; ++h) {
        float q[128], k[128], baseline[128], lane[32];
        for (int i = 0; i < 128; ++i) {
            q[i] = std::ldexp(float((i * 17 + h) % 13 - 6), (i * 11 + h * 5) % 31 - 15);
            k[i] = std::ldexp(float((i * 3 + h * 7) % 11 - 5), (i * 13 + h) % 27 - 13);
            baseline[i] = q[i] * k[i];
        }
        for (int i = 0; i < 32; ++i)
            lane[i] = fnx::ds41_attn::score_lane(q + i, k[i], k[i + 32], k[i + 64], k[i + 96]);
        for (int d = 64; d; d /= 2) {
            for (int i = 0; i < d; ++i) baseline[i] += baseline[i + d];
            if (d < 32)
                for (int i = 0; i < d; ++i) lane[i] += lane[i + d];
            if (d <= 32) {
                ++checks;
                if (std::memcmp(lane, baseline, d * sizeof(float))) failed("index warp reduction order");
            }
        }
    }
}

void test_routed_tiles() {
    const char* key = "FNX_DS41_ROUTED_TILE";
    const std::string path = "/never-opened.gguf";
    for (const char* setting : {"", "0", "2", "4", "1", "4x", "4294967300", "-2", " 2"}) {
        if (*setting) setenv(key, setting, 1);
        else unsetenv(key);
        for (bool full : {false, true}) {
            const std::string value(setting);
            const bool allow = value.empty() || value == "0" || (full && (value == "2" || value == "4"));
            ++checks;
            try {
                if (&routed_model_path(path, full) != &path || !allow) failed("tile before mapping");
            } catch (const std::runtime_error& e) {
                if (allow || !std::strstr(e.what(), key)) failed("tile admission refusal");
            }
        }
    }
    unsetenv(key);
    for (int n = 1; n <= fnx::MAXT; ++n) {
        check_passes<2, true>(n);
        check_passes<4, true>(n);
        check_passes<16, false>(n);
        if (n <= 8) check_passes<8, false>(n);
        if (n <= 4) check_passes<4, false>(n);
        if (n <= 2) check_passes<2, false>(n);
        if (n == 1) check_passes<1, false>(n);
    }
    for (int val : {-1, 0, 1, 2, 3, 4, 5, 16}) for (bool pool : {false, true}) {
        ++checks;
        const bool allowed = val == 0 || (pool && (val == 2 || val == 4));
        try {
            if (routed_tile_setting(val, pool) != val || !allowed) failed("routed tile setting");
        } catch (const std::runtime_error&) {
            if (allowed) failed("routed tile refused");
        }
    }
}

// On Linux the per-VMA "rr" flag identifies MADV_RANDOM. Check the actual
// mapped pages, including a second independent mapping of the very same file.
bool random_mapping(const uint8_t* at) {
    std::ifstream maps("/proc/self/smaps");
    std::string line;
    bool found = false;
    while (std::getline(maps, line)) {
        unsigned long lo, hi;
        if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2)
            found = uintptr_t(at) >= lo && uintptr_t(at) < hi;
        if (found && line.rfind("VmFlags:", 0) == 0)
            return (line + " ").find(" rr ") != std::string::npos;
    }
    throw std::runtime_error("cannot determine Engram fixture mapping flags");
}

void test_engram_readers(Plan p) {
    const auto expect = [](bool ok, const char* msg) { ++checks; if (!ok) failed(msg); };
    const auto rejects = [](const auto& run, const char* message) {
        ++checks;
        try { run(); } catch (const std::runtime_error& e) { if (std::strstr(e.what(), message)) return; }
        failed(message);
    };
    const int limit = std::numeric_limits<int>::max();
    rejects([&] { fnx::checked_row_count({1, limit, limit, 3}, 2, "verify_rows"); }, "at most MAXT");
    rejects([] { fnx::checked_row_count({}, 0, "verify_rows"); }, "at most MAXT");
    rejects([] { fnx::checked_row_count({1, 0}, 1, "verify_rows"); }, "no rows");
    rejects([] { fnx::checked_row_count({2, 1}, 2, "verify_rows"); }, "at most MAXT");
    expect(fnx::checked_row_count({1, fnx::MAXT - 1}, fnx::MAXT, "verify_rows") == fnx::MAXT, "full window");
    fnx::PipeSched sched(2, 2);
    rejects([&] { sched.next_slot({3, 3}); }, "lane twice");
    expect(sched.in_flight() == 0 && sched.next_slot({3, 1}) == 0, "duplicate lane changed scheduler");
    rejects([] { EngramReaders bad(1, {}); }, "invalid Engram reader setup");
    // Fail a thread creation after an actual helper was started. The constructor must join it.
    int started = 0, finished = 0;
    rejects([&] {
        EngramReaders broken(3, std::vector<int64_t>(VOCAB), [&](auto run) {
            if (started++) throw std::runtime_error("injected spawn failure");
            return std::thread([run, &finished] { run(); ++finished; });
        });
    }, "injected spawn failure");
    expect(started == 2 && finished == 1, "reader constructor rollback");

    const char* count = "FNX_DS41_ENGRAM_READERS";
    const char* trace = "FNX_DS41_ENGRAM_TRACE";
    const char* random = "FNX_DS41_ENGRAM_RANDOM";
    unsetenv(random);
    unsetenv(trace);
    for (auto bad : {"-1", "17"}) {
        setenv(count, bad, 1);
        rejects([] { engram_options(); }, "0..16");
    }
    unsetenv(count);
    setenv(trace, "2", 1);
    rejects([] { engram_options(); }, "0 or 1");
    setenv(trace, "1", 1);
    expect(engram_options().readers == 0 && engram_options().trace, "trace without readers");
    unsetenv(trace);
    const auto defaults = engram_options();
    expect(defaults.readers == 0 && !defaults.trace && !defaults.random, "default reader options");
    for (const char* value : {"-1", "2", "1x"}) {
        setenv(random, value, 1);
        rejects([] { engram_options(); }, "FNX_DS41_ENGRAM_RANDOM");
    }
    setenv(random, "1", 1);
    const auto advise = engram_options();
    expect(advise.random && !advise.trace && !advise.readers, "random advice independent");
    setenv(random, "0", 1);
    expect(!engram_options().random, "disabled random advice");
    {
        setenv("FNX_DS41_ENGRAM_AHEAD", "1", 1);
        rejects([] { engram_options(); }, "FNX_DS41_ENGRAM_AHEAD");   // nobody to ask
        setenv(count, "4", 1);
        expect(engram_options().ahead, "read-ahead option");
        setenv("FNX_DS41_ENGRAM_AHEAD", "2", 1);
        rejects([] { engram_options(); }, "FNX_DS41_ENGRAM_AHEAD");
        unsetenv("FNX_DS41_ENGRAM_AHEAD");
        unsetenv(count);
    }
    unsetenv(random);
    const auto token = [](int pos) { return pos % 3 == 1 ? VOCAB - 1 : (pos * 971) % VOCAB; };
    constexpr int stride = EG_LAYERS * EG_COLS * EG_DIM;
    for (uint32_t type : {T_Q6_K, T_Q8_0}) {
        SharedFixture file;
        write_engram(file.path, p, type);
        const fnx::Gguf g(file.path);
        const EngramView view(p, g, &g);
        expect(advise_engram(defaults, p, view, g) == 0, "default Engram advice");
        if (type == T_Q6_K) {
            const auto* table = view.tables[0];
            const size_t page = size_t(sysconf(_SC_PAGESIZE));
            auto bad = view;
            bad.tables[1] = table;
            rejects([&] { advise_engram(advise, p, bad, g); }, "duplicate");
            bad.tables[1] = nullptr;
            rejects([&] { advise_engram(advise, p, bad, g); }, "missing");
            const fnx::Gguf second(file.path);
            rejects([&] { advise_engram(advise, p, view, second); }, "identity");
            rejects([&] { engram_range(g, *table, 0); }, "identity");
            size_t total = 0;
            for (auto* t : view.tables) {
                const auto span = engram_range(g, *t, page);
                expect(!random_mapping(span.data), "random advice before opt-in");
                const auto end = span.data + span.bytes;
                expect(span.data >= t->data && end <= t->data + t->nbytes &&
                       size_t(span.data-t->data) < page && size_t(t->data+t->nbytes-end) < page &&
                       uintptr_t(span.data) % page == 0 && span.bytes && span.bytes % page == 0,
                       "advice includes partial page or excludes full page");
                total += span.bytes;
            }
            expect(advise_engram(advise, p, view, g) == total, "actual donor MADV_RANDOM");
            expect(advise_engram(advise, p, view, g) == total, "advice repeat");
            for (auto* t : view.tables) {
                const auto span = engram_range(g, *t, page);
                expect(random_mapping(span.data) && random_mapping(span.data + span.bytes - 1),
                       "missing random flag on interior pages");
                if (span.data != t->data) expect(!random_mapping(t->data), "leading page advised");
                if (span.data + span.bytes != t->data + t->nbytes)
                    expect(!random_mapping(t->data + t->nbytes - 1), "trailing page advised");
                expect(!random_mapping(second.shard_base(t->shard) + (span.data - g.shard_base(t->shard))),
                       "advice escaped donor mapping");
            }
        } else {
            rejects([&] { advise_engram(advise, p, view, g); }, "per-layer donor");
        }
        auto baseline = make_engram_readers(defaults, view);
        expect(!baseline, "default path created readers");
        rejects([&] { view.row(-1, 0, 0); }, "layer/head");
        rejects([&] { view.row(0, EG_COLS, 0); }, "layer/head");
        rejects([&] { view.row(0, 0, -1); }, "row out of range");
        rejects([&] { view.row(1, EG_COLS - 1, 29); }, "row out of range");
        Plan past = p;
        ++past.eg_off.back();
        rejects([&] { EngramView bad(past, g, &g); }, "offset exceeds");
        for (int n : {0, 1, 4, 16}) {
            setenv(count, std::to_string(n).c_str(), 1);
            const auto options = engram_options();
            unsetenv(count);
            auto pool = make_engram_readers(options, view);
            expect(!options.trace && (pool ? pool->readers() : 0) == n, "reader routing");
            // A nonzero start with an n-gram crossing the 16-row seam.
            std::vector<float> tiled(32 * stride + 2, -7.f), single = tiled;
            prompt_tiles(32, [&](int r, int rows) {
                gather_engram_rows(pool.get(), p, view, 247+r, rows, token, tiled.data()+1+r*stride);
            });
            for (int r = 0; r < 32; ++r)
                gather_engram_rows(nullptr, p, view, 247+r, 1, token, single.data()+1+r*stride);
            expect(tiled == single && tiled.front() == -7 && tiled.back() == -7, "tiled prompt Engram history");
            // The saved sequence has only cache identities for the picture.
            // The next window starts immediately after those rows.
            const std::vector<int> saved = {47, 59, IMAGE_CACHE_BIT | 331, IMAGE_CACHE_BIT | 498};
            const std::vector<int> continuation = {63, 71, 82, 93};
            const auto with_picture = [&](int at) {
                return at < int(saved.size()) ? saved[at] : continuation[at - saved.size()];
            };
            const auto pad_prefix = [&](int at) {
                return at < int(saved.size()) ? p.eg_pad_token : continuation[at - saved.size()];
            };
            std::vector<float> masked(6 * stride, -1.f), reference(4 * stride, -1.f);
            gather_engram_rows(pool.get(), p, view, 2, 2, with_picture, masked.data());
            gather_engram_rows(pool.get(), p, view, 4, 4, with_picture, masked.data() + 2 * stride);
            gather_engram_rows(nullptr, p, view, 4, 4, pad_prefix, reference.data());
            expect(std::all_of(masked.begin(), masked.begin() + 2 * stride, [](float f) { return f == 0.f; }),
                   "both Engram tables suppress every picture row");
            expect(std::equal(reference.begin(), reference.end(), masked.begin() + 2 * stride),
                   "Engram lookback after restored image history stops at the nearest image row");
            if (pool) {
                std::vector<float> by_table(6 * stride, -2.f);
                for (int e : {1, 0}) pool->gather(p, view, e, 2, 6, with_picture, by_table.data());
                expect(by_table == masked, "table-at-a-time image boundary and zero rows");
            }
            std::vector<float> scratch(fnx::MAXT * stride);
            const auto invalid = [&](int pos, int width) {
                rejects([&] { gather_engram_rows(pool.get(), p, view, pos, width, token, scratch.data()); }, "invalid Engram window");
            };
            invalid(-1, 1);
            invalid(limit - 1, 2);
            invalid(0, 0);
            invalid(0, fnx::MAXT + 1);
            rejects([&] { gather_engram_rows(pool.get(), p, view, 0, 1, token, nullptr); }, "invalid Engram window");
            rejects([&] { gather_engram_rows(pool.get(), p, view, 0, 1, [](int) { return VOCAB; }, scratch.data()); }, "token out of range");
            if (pool) {   // a prompt read in bulk: each table's rows in one call, any number of tokens
                std::vector<float> bulk(32 * stride + 2, -7.f);
                for (int e : {1, 0}) pool->gather(p, view, e, 247, 32, token, bulk.data() + 1);
                expect(bulk == single, "each Engram table for itself");
                rejects([&] { pool->gather(p, view, EG_LAYERS, 247, 1, token, scratch.data()); }, "invalid Engram rows");
                rejects([&] { pool->gather(p, view, 0, 247, 0, token, scratch.data()); }, "invalid Engram rows");
            }
            // A supported row size with an unsupported host decoder fails inside read(), after dispatch.
            auto wrong = view;
            auto tensor = *view.tables[0];
            tensor.type = fnx::T_Q4_0;
            wrong.tables[0] = &tensor;
            rejects([&] { gather_engram_rows(pool.get(), p, wrong, 0, 1, token, scratch.data()); }, "not dequantized");
            // Keep the pool and mappings alive across independent output and history lifetimes; the same rows when they are
            // asked for first, and again when they are not.
            for (bool ahead : {false, true, false})
            for (int width : {1, 6, fnx::MAXT, 3}) {
                if (pool) pool->ahead = ahead;
                const int pos = width == 6 ? 98 : 0;
                std::vector<float> got(width * stride + 2, -1.f), ref = got;
                gather_engram_rows(baseline.get(), p, view, pos, width, token, ref.data()+1);
                gather_engram_rows(pool.get(), p, view, pos, width, token, got.data()+1);
                expect(ref.front() == -1.f && ref.back() == -1.f &&
                           std::memcmp(got.data(), ref.data(), ref.size()*sizeof(float)) == 0, "Engram serial parity or guard");
            }
        }
    }
}

void test_device_staging(Plan p, const Layout& main) {
    const auto expect = [](bool ok, const char* msg) { ++checks; if (!ok) failed(msg); };
    const auto refuses = [&](const auto& f, const char* msg) {
        bool rejected = false;
        try { f(); } catch (const std::runtime_error& e) { rejected = std::strstr(e.what(), msg) != nullptr; }
        expect(rejected, msg);
    };
    expect(device_staging_plan(nullptr, true, nullptr) == DeviceStaging::keep &&
               device_staging_plan("0", false, "fast") == DeviceStaging::keep, "flag-off device staging");
    const auto mode = device_staging_plan("1", true, nullptr);
    expect(mode == DeviceStaging::omit_for_ordinary_pool && device_staging_plan("1", true, "simple") == mode,
           "ordinary full pool can omit staging");
    for (const char* bad : {"", "01", "2", "true"})
        refuses([&] { device_staging_plan(bad, true, nullptr); }, "0 or 1");
    refuses([&] { device_staging_plan("1", false, nullptr); }, "requires the full DS41 CPU pool");
    for (const char* bad : {"", "fast", "unknown"})
        refuses([&] { device_staging_plan("1", true, bad); }, "ordinary prefill");

    constexpr size_t staging = size_t(512) << 20;
    for (auto& c : p.cards) c.usable -= size_t(1) << 30;
    const auto before = load_plan(p, main, 4096, 6);
    const auto after = load_plan(p, main, 4096, 6, {}, -1, 0, mode);
    for (size_t k = 0; k < p.cards.size(); ++k) {
        const auto& a = before.memory[k];
        const auto& b = after.memory[k];
        const auto& c = before.model.cards[k];
        const auto& st0 = before.model.stages[c.stage];
        const auto& st1 = after.model.stages[c.stage];
        expect(a.staging == staging && b.staging == 0, "the plan omits exactly the staging region");
        expect(a.weights == b.weights && a.pages == b.pages && a.rings == b.rings && a.scratch == b.scratch &&
                   a.padding == b.padding && c.usable == after.model.cards[k].usable, "other arena regions and headroom");
        expect(st1.resident > st0.resident && b.experts - a.experts == size_t(st1.resident - st0.resident) * c.expert &&
                   b.total() <= c.usable, "released bytes buy stage-wide resident slots within each card's budget");
        for (const auto* m : {&a, &b})
            std::printf("ds41 plan card %zu staging %zu: weights=%zu experts=%zu pages=%zu rings=%zu scratch=%zu padding=%zu"
                        " total=%zu usable=%zu residents=%lld\n",
                        k, m->staging, m->weights, m->experts, m->pages, m->rings, m->scratch, m->padding,
                        m->total(), c.usable, (long long)(m == &a ? st0.resident : st1.resident));
    }
    // The same stage cannot buy a slot until its tightest card can fit all three matrices of one expert.
    constexpr int limiting_card = 0;
    const auto& m = after.memory[limiting_card];
    const size_t fixed = m.total() - m.experts;
    p.cards[limiting_card].usable = fixed + p.cards[limiting_card].expert - 1;
    refuses([&] { load_plan(p, main, 4096, 6); }, "fixed buffers exceed usable VRAM on logical CUDA 0");
    expect(load_plan(p, main, 4096, 6, {}, -1, 0, mode).model.stages[0].resident == 0, "one byte short of a slot");
    ++p.cards[limiting_card].usable;
    const auto boundary = load_plan(p, main, 4096, 6, {{0, 7}}, -1, 0, mode);
    expect(boundary.model.stages[0].resident == 1 && boundary.resident[0][7] &&
               boundary.memory[limiting_card].total() == p.cards[limiting_card].usable, "one complete ranked slot fits exactly");
}

// The CUDA adapter supplies exactly these observations. No CUDA call, model
// weights, or assumption about the host's physical device ordinals here.
struct SyntheticV100s {
    std::array<V100Info, 8> props;
    std::array<size_t, 8> available{};
    std::string visible;
    int count_seen = 8, missing_src = -1, missing_dst = -1, edges = 0;
    int count() const { return count_seen; }
    V100Info info(int k) const { return props.at(k); }
    bool peer(int a, int b) {
        if (a == b || a / 4 != b / 4) throw std::logic_error("queried a non-stage edge");
        ++edges;
        return a != missing_src || b != missing_dst;
    }
    std::pair<size_t, size_t> memory(int k) const { return {available.at(k), props.at(k).bytes}; }

    explicit SyntheticV100s(bool mixed) {
        for (int k = 0; k < 8; ++k) {
            char id[16] = {};
            id[0] = char(0x80 + k);
            id[15] = char(15 - k);
            const bool large = mixed ? k % 4 < 2 : k < 4;
            const size_t total = size_t(large ? 32 : 16) << 30;
            props[k] = {gpu_uuid(id), large ? "Tesla V100-PCIE-32GB" : "Tesla V100-PCIE-16GB", 7, 0, k / 4, total};
            visible += (k ? "," : "") + props[k].uuid;
            available[k] = total - (size_t(480 + 32 * k) << 20);
        }
    }
};

void test_eight(const Layout& main, const Layout& eg, const Layout& draft) {
    auto expect = [](bool ok, const char* what) { ++checks; if (!ok) failed(what); };
    auto reject = [&](auto action, const char* why) {
        try { action(); } catch (const std::runtime_error& e) {
            expect(std::strstr(e.what(), why) != nullptr, e.what());
            return;
        }
        failed(std::string("4+4 expected refusal: ") + why);
    };
    const auto stages = stages_for(8, 27);
    // The domain-zero alias exists and would give a plausible node. Invalid
    // addresses must fail before the first read, even when that read would pass.
    std::vector<std::string> reads;
    auto lookup = [&](const std::string& path) {
        reads.push_back(path);
        if (path == "/sys/bus/pci/devices/0000:04:00.0/numa_node") return 0;
        if (path == "/sys/bus/pci/devices/ffff:af:1f.7/numa_node") return 1;
        return -1;
    };
    expect(eight_pci_node("0000:04:00.0", lookup) == 0 && reads.size() == 1, "domain-zero path");
    expect(eight_pci_node("0000FFFF:AF:1F.7", lookup) == 1 && reads.size() == 2, "extended domain and maximum slot/function");
    expect(eight_pci_node("ffff:af:1f.7", lookup) == 1 && reads.size() == 3, "canonical nonzero domain");
    expect(eight_pci_node("0001:04:00.0", lookup) == -1 && reads.size() == 4 &&
           reads.back() == "/sys/bus/pci/devices/0001:04:00.0/numa_node", "unknown node without fallback");
    reads.clear();
    for (const char* bad : {"10000:04:00.0", "00010000:04:00.0", "ffffffff:04:00.0", "0000:100:00.0",
                            "0000:04:20.0", "0000:04:00.8", "0000:04:00.00", "0000:04:00.0x", "0000:04:00:0",
                            "-000:04:00.0", "0000:0g:00.0", "0000:04: 0.0", "0000:04:00.", ""})
        expect(eight_pci_node(bad, lookup) == -1 && reads.empty(), "malformed PCI ID reached sysfs");
    const SyntheticV100s initial(false);
    expect(initial.props[0].uuid == "GPU-80000000-0000-0000-0000-00000000000f", "CUDA UUID bytes");
    auto reject_inventory = [&](auto change, const char* why) {
        auto d = initial;
        change(d);
        reject([&] { checked_islands(d.visible.c_str(), d); }, why);
    };
    reject_inventory([](auto& d) { d.visible = "0,1,2,3,4,5,6,7"; }, "full GPU UUIDs");
    reject_inventory([](auto& d) { d.visible[5] = 'z'; }, "hexadecimal");
    reject_inventory([](auto& d) { d.visible.replace(41, 40, d.props[0].uuid); }, "duplicate");
    reject_inventory([](auto& d) { d.count_seen = 10; }, "exactly eight");
    reject_inventory([](auto& d) { std::swap(d.props[2], d.props[3]); }, "identity");
    reject_inventory([](auto& d) { d.props[5].name = "Tesla P100"; }, "identity");
    reject_inventory([](auto& d) { d.props[7].name = "Tesla P40"; }, "identity");
    reject_inventory([](auto& d) { d.props[0].name = "Quadro GV100"; }, "identity");
    reject_inventory([](auto& d) { d.props[0].name += " unknown"; }, "identity");
    reject_inventory([](auto& d) { d.props[0].name = d.props[4].name; }, "identity");
    reject_inventory([](auto& d) { d.props[4].name = d.props[0].name; }, "identity");
    reject_inventory([](auto& d) { d.props[6].major = 6; }, "identity");
    reject_inventory([](auto& d) { d.props[4].node = -1; }, "NUMA");
    reject_inventory([](auto& d) { d.props[3].node = 1; }, "NUMA");
    reject_inventory([](auto& d) { d.props[5].bytes = size_t(24) << 30; }, "memory size");
    for (int k : {0, 4}) {
        reject_inventory([=](auto& d) { d.missing_src = k+3; d.missing_dst = k; }, "peer edge");
        reject_inventory([=](auto& d) { d.missing_src = k; d.missing_dst = k+2; }, "peer edge");
    }
    reject([&] { plan(main, &eg, &draft, stages); }, "explicit inventory");
    auto box = example_eight_cards();
    reject([&] { plan(main, &eg, &draft, {{8,0}}, box); }, "stage 1");
    reject([&] { plan(main, &eg, &draft, {{4,0},{std::numeric_limits<int>::max(),27}}, box); }, "card count");
    const auto spec = [](int cut) { return "0-3:0-" + std::to_string(cut) + ",4-7:" + std::to_string(cut) + "-40"; };
    for (int cut : {1,14,19}) {   // layers after the cut would read rows of a source before it that nothing hands over
        reject([&] { plan(main, &eg, &draft, stages_for(8, cut), box); }, "20 to 39");
        reject([&] { prompt_stage_cut(fnx::parse_stages(spec(cut), 8, NL)); }, "20..39");
    }
    for (int cut : {20,21,22,23,24,27,39}) expect(prompt_stage_cut(fnx::parse_stages(spec(cut), 8, NL)) == cut, "4+4 split");
    reject([] { prompt_stage_cut(fnx::parse_stages("0-2:0-27,3-7:27-40",8,NL)); }, "4+4");
    reject([] { prompt_stage_cut(fnx::one_stage(8,NL)); }, "4+4");
    reject([&] { plan(main, &eg, &draft, stages_for(6,27), box); }, "inventory");
    std::swap(box[0].vram, box[5].vram);
    reject([&] { plan(main, &eg, &draft, stages, box); }, "draft owner");
    box[5].vram = box[0].vram;
    box[0].vram = box[1].vram;
    box[6].vram = box[1].vram;
    reject([&] { plan(main, &eg, &draft, stages, box); }, "four 32");
    expect(dspark_owner(nullptr,true,8,4) == 0 && dspark_owner("0",true,8,4) == 0 && dspark_owner("4",true,8,4) == 4, "4+4 DSpark owners");
    for (const char* bad : {"1", "5", "40", ""}) reject([=] { dspark_owner(bad,true,8,4); }, "logical CUDA 0");
    expect(dspark_owner(nullptr,false,8,4) == -1, "4+4 without DSpark");
    reject([] { dspark_owner("4",false,8,4); }, "requires FNX_DSPARK");
    reject([] { dspark_owner("0",true,8,0); }, "head lead");
    setenv("FNX_TIER_ADMIT", "1", 1);
    reject([] { staged_prompt_pool(true,0); }, "frozen");
    setenv("FNX_TIER_ADMIT", "0", 1);
    reject([] { staged_prompt_pool(true,1); }, "frozen");
    reject([] { staged_prompt_pool(false,0); }, "frozen");
    expect(staged_prompt_pool(true,0), "eligible 4+4 pool");
    unsetenv("FNX_TIER_ADMIT");
    for (int k = 0; k < 8; ++k) {
        expect(fnx::stage_next(k) == 4 * (k / 4) + (k+1) % 4 && fnx::stage_cards(k) == 4, "ring crosses socket");
        expect(fnx::card_head(k) == (k >= 4) && fnx::card_embeds(k) == (k < 4), "embed/head roles");
        expect(fnx::card_has(k,20) == (k < 4) && fnx::card_has(k,26) == (k < 4) &&
               fnx::card_has(k,27) == (k >= 4), "source 20 / boundary");
        for (int l = DS_TARGET0; l < NL; ++l) expect(fnx::card_has(k,l) == (k >= 4), "DSpark tap outside head stage");
    }

    constexpr size_t gib = size_t(1) << 30;
    constexpr size_t scratch = 71159552;  // six-lane reference scratch, no CUDA measurement here
    struct Eight { bool mixed; int cut, owner; };
    for (auto [mixed, cut, owner] : {Eight{false, 27, 0}, {true, 27, 0}, {true, 21, 0}, {false, 21, 0}, {true, 20, 0}, {true, 20, 4}, {true, 21, 4}, {true, 22, 0}, {true, 22, 4}, {true, 23, 4}}) {
        SyntheticV100s d(mixed);
        const auto stages = stages_for(8, cut);
        auto cards = checked_islands(d.visible.c_str(), d);
        expect(d.edges == 24, "two complete directed peer sets");
        auto p = plan(main, &eg, &draft, stages, cards);
        sound("4+4", p, 2);
        // The last indexer before the split hands its picks on: layer 24's at 27, layer 20's at 21. At 20 the head stage has the source.
        const bool handed = cut > 20;
        expect(p.stages[1].rows_from == (handed ? std::vector<int>{20} : std::vector<int>{}) &&
               p.stages[1].picks_from == (handed ? std::vector<int>{cut == 27 ? 24 : 20} : std::vector<int>{}) &&
               p.stages[1].candidates == handed && !p.stages[0].head && p.stages[1].head, "source-20 handoff contract");
        expect(p.stages[1].card0 == 4 && p.stages[1].lo == cut && p.stages[1].hi == 40, "4+4 head stage");
        if (!mixed) test_device_staging(p, main);
        reserve_eight(p, d);
        const auto load = load_plan(p, main, 4096, 6, {{cut-1,383},{cut,383}}, owner, scratch);
        const auto& q = load.model;
        expect(load.draft.tap_card == 4 && load.draft.owner == owner && load.draft.reserve() == 9926905256ull &&
               q.cards[owner].fb1 < p.cards[owner].fb1 && (owner ? q.cards[0].fb1 == p.cards[0].fb1 : q.cards[4].fb1 == p.cards[4].fb1),
               "DSpark weights, buffers and margin precede FF split");
        expect(load.resident[cut-1][383] && load.resident[cut][383], "both stage-local ranking prefixes");
        if (!owner) expect((q.cards[4].expert > q.cards[7].expert) == mixed, "late-stage FF split must follow usable class");
        for (const auto& st : q.stages) {
            int64_t least = st.experts, hot = 0;
            for (int l = st.lo; l < st.hi; ++l)
                hot += std::count(load.resident[l].begin(),load.resident[l].end(),char(1));
            int block = 0;
            for (int k = st.card0; k < st.card0 + 4; ++k) {
                const auto& c = q.cards[k];
                const auto& m = load.memory[k];
                const auto allowance = gib + (k == owner ? load.draft.reserve() : 0);
                expect(c.usable + allowance == std::min(usable_vram(cards[k]), d.available[k]) &&
                       m.total() <= c.usable && m.weights == c.dense(), "card budget or reserve charged twice");
                const auto room = (c.usable - (m.total() - m.experts)) / c.expert;
                least = std::min(least, int64_t(room));
                expect(c.fb0 == block && c.fb1 > block && c.expert * FFB == size_t(c.fb1-c.fb0)*EXPERT_BYTES,
                       "expert shard extent");
                block = c.fb1;
                expect(c.g0 == 2*(k%4) && c.g1 == c.g0 + 2 && c.v0 == (st.head ? (k%4)*VOCAB/4 : 0) &&
                       c.v1 == (st.head ? c.v0+VOCAB/4 : 0), "attention groups or head vocabulary");
                size_t pages = 0;   // 4,096 rows of six lanes: a page of 256 for each source the stage keeps, by its ratio
                std::set<int> sources(st.rows_from.begin(), st.rows_from.end());
                for (int l = st.lo; l < st.hi; ++l)
                    if (q.blocks[l].kv_own) sources.insert(l);
                for (int l : sources) pages += 6ull * (4096 / (256 * q.blocks[l].ratio)) * (256 * (288 + 68) + 2 * sizeof(void*));
                if (cut == 27) expect(pages == 6ull * (st.head ? 16 : 40) * (256 * (288 + 68) + 2 * sizeof(void*)), "pages at the first split");
                expect(m.pages == pages && m.rings >= 6ull*(st.hi-st.lo)*256*544 + 32ull*28*N &&
                       m.scratch >= 4096ull*(2*D+c.v1-c.v0)*4, "replicated KV, four-peer ring or scratch");
                bool slices_ok = true;
                int heads = 0;
                size_t expert_bytes = 0;
                for (const auto& s : load.slices[k]) {
                    if (s.layer >= 0 && (s.layer < st.lo || s.layer >= st.hi)) slices_ok = false;
                    if (s.name == "output.weight") {
                        ++heads;
                        if (s.r0 != c.v0 || s.rows != c.v1-c.v0) slices_ok = false;
                    }
                    if (s.expert >= 0) {
                        expert_bytes += s.bytes;
                        if (!load.resident.at(s.layer).at(s.expert)) slices_ok = false;
                    }
                }
                expect(slices_ok && heads == int(st.head) && expert_bytes == m.experts &&
                       expert_bytes == c.expert * hot, "loader slice closure");
                std::printf("synthetic mixed=%d card=%d ff=%d free=%zu usable=%zu arena=%zu room=%zu\n",
                            mixed,k,c.fb1-c.fb0,d.available[k],c.usable,m.total(),room);
            }
            expect(block == FFB && hot == least && hot == st.resident, "stage capacity is the tightest scaled room");
        }
        std::printf("synthetic mixed=%d split=%d drafter on %d stage capacities %lld of %lld + %lld of %lld\n",mixed,cut,owner,
                    (long long)q.stages[0].resident,(long long)q.stages[0].experts,(long long)q.stages[1].resident,(long long)q.stages[1].experts);
        auto roomy = plan(main,&eg,&draft,stages,cards);
        reserve_eight(roomy,d,gib/2);
        for (int k = 0; k < 8; ++k) expect(roomy.cards[k].usable == p.cards[k].usable + gib/2, "the headroom asked for");
        constexpr size_t vision = 5 * gib / 2;
        const auto vision_plan = [&](const SyntheticV100s& source) {
            auto devices = source;
            auto reserved = plan(main, &eg, &draft, stages, cards);
            reserve_eight(reserved, devices, gib, vision);
            return reserved;
        };
        auto warm = d;
        warm.available[2] = warm.props[2].bytes - vision / 2;
        const auto cold_vision = vision_plan(d);
        const auto warm_vision = vision_plan(warm);
        for (int k = 0; k < 8; ++k) {
            const size_t expected = k == 2
                ? std::min(p.cards[k].usable, d.props[k].bytes - vision - gib) : p.cards[k].usable;
            expect(cold_vision.cards[k].usable == expected, "vision reserve belongs to logical card 2");
            expect(warm_vision.cards[k].usable == expected, "warm worker counts towards its reserve");
        }
        const auto more = load_plan(roomy,main,4096,6,{},owner,scratch);
        expect(more.model.stages[0].resident > q.stages[0].resident && more.model.stages[1].resident > q.stages[1].resident,
               "less headroom, more experts");
        auto tight = d;
        tight.available[7] = 10 * gib;
        auto limited = plan(main,&eg,&draft,stages,cards);
        reserve_eight(limited,tight);
        auto lower = load_plan(limited,main,4096,6,{},owner,scratch);
        expect(lower.model.stages[0].resident == q.stages[0].resident &&
               lower.model.stages[1].resident < q.stages[1].resident, "last card limits only its own stage");
        tight.available[7] = gib;
        reject([&] { reserve_eight(limited,tight); }, "VRAM");
        tight.available[7] = tight.props[7].bytes+1;
        reject([&] { reserve_eight(limited,tight); }, "VRAM");
        {   // FNX_DS41_DRAFT_CARDS=1: the last stage's other cards keep room for their part of the drafter's head and chain, and nothing else changes
            const auto with = [&] { return load_plan(p,main,4096,6,{},owner,scratch); };
            setenv("FNX_DS41_DRAFT_CARDS", "1", 1);
            reject(with, "FNX_DS41_DRAFT_AHEAD=1");
            setenv("FNX_DS41_DRAFT_AHEAD", "1", 1), setenv("FNX_DS41_DRAFT_FAST", "2", 1);
            if (owner != 4) reject(with, "the drafter on the last stage's first card");
            else {
                const auto shared = with();
                expect(load.draft.part == 0 && shared.draft.part == draft_card_weights(VOCAB / 4) + draft_card_buffers(VOCAB / 4) + DRAFT_CARD_MARGIN && shared.draft.part < (size_t(56) << 20) &&
                       shared.draft.reserve() == load.draft.reserve(), "what a card's part of the draft takes");
                for (int k = 0; k < 8; ++k) {
                    expect(shared.model.cards[k].usable == q.cards[k].usable - (k > 4 ? shared.draft.part : 0), "room kept on the last stage's other cards alone");
                    expect(shared.memory[k].total() <= shared.model.cards[k].usable, "the shared draft's plan fits");
                }
                const auto lost = q.stages[1].resident - shared.model.stages[1].resident;
                expect(shared.model.stages[0].resident == q.stages[0].resident && lost >= 0 && lost <= 24, "a few experts of the last stage at most");
                std::printf("synthetic mixed=%d split=%d the draft's head and chain over four cards: %zu MiB each, %lld experts fewer\n", mixed, cut, shared.draft.part >> 20, (long long) lost);
            }
            setenv("FNX_DS41_DRAFT_CARDS", "2", 1);
            reject(with, "0 or 1");
            for (const char* v : {"FNX_DS41_DRAFT_CARDS", "FNX_DS41_DRAFT_AHEAD", "FNX_DS41_DRAFT_FAST"}) unsetenv(v);
        }
        p.cards[owner].usable = load.draft.reserve();
        reject([&] { load_plan(p,main,4096,6,{},owner,scratch); }, "reserve exceeds");
    }
}

void test_draft_placement(Plan p, const Layout& main, const Plan& no_draft) {
    const auto expect = [](bool ok, const char* msg) { ++checks; if (!ok) failed(msg); };
    const auto refuses = [&](const auto& f, const char* msg) {
        bool rejected = false;
        try { f(); } catch (const std::runtime_error& e) { rejected = std::strstr(e.what(), msg) != nullptr; }
        expect(rejected, msg);
    };
    expect(dspark_owner(nullptr, false, 6, 4) == -1 && dspark_owner(nullptr, true, 6, 4) == 4 &&
               dspark_owner(nullptr, true, 4, 0) == 0, "default DSpark placement");
    for (const char* bad : {"", "6", "-0", "-1", "+1", " 0", "0a", "3 ", "999999999999999999999"})
        refuses([&] { dspark_owner(bad, true, 6, 4); }, "logical device in the target card set");
    refuses([&] { dspark_owner("4", true, 4, 0); }, "logical device in the target card set");
    refuses([&] { dspark_owner("0", false, 6, 4); }, "requires FNX_DSPARK");
    // Only the small work buffers depend on lane count. Use a synthetic scratch size in this CPU planner test;
    // the CUDA build obtains the scratch size from the same walk that carves its scratch.
    constexpr size_t scratch = 72 << 20;
    for (auto& c : p.cards) c.usable -= size_t(1) << 30;
    auto unconfigured = no_draft;
    for (auto& c : unconfigured.cards) c.usable -= size_t(1) << 30;
    const auto off = load_plan(unconfigured, main, 4096, 6);
    const auto without_owner = load_plan(p, main, 4096, 6);
    expect(!off.draft.enabled() && off.resident == without_owner.resident, "draft-off residency");
    expect(p.dspark_device_weights == 9378217216ull, "DSpark allocation bytes after Q8 conversion and minimum allocations");
    for (int k = 0; k < 6; ++k)
        expect(off.memory[k].total() == without_owner.memory[k].total() &&
                   off.model.cards[k].fb1 == without_owner.model.cards[k].fb1, "draft-off arena sizing");
    // The conversation IDs and the width of a draft graph are independent.
    expect(draft_graph_lanes(6) == 6 && draft_graph_lanes(7) == 6 && draft_graph_lanes(10) == 6,
           "DSpark graph warmup ends at the last pass size");
    DraftLaneSet seen;
    for (int i : {0, 6, 8, 9})
        expect(take_draft_lane(seen, i, 10), "DSpark accepts distinct IDs above the sixth lane");
    expect(!take_draft_lane(seen, 9, 10) && !take_draft_lane(seen, 10, 10) && !take_draft_lane(seen, 8, 8),
           "DSpark rejects duplicate and missing lanes");
    for (int lanes : {7, 8, 10}) {
        fnx::set_split_context(4096, lanes, false);
        const auto more = load_plan(p, main, 4096, lanes);
        expect(more.lanes == lanes && more.pool == lanes * 4096, "the loader sizes all the conversations");
        expect(dspark_buffer_bytes(lanes, scratch) - dspark_buffer_bytes(6, scratch) ==
                   size_t(lanes - 6) * DS_BLOCKS * (DS_RING * DS_WINDOW_BYTES + sizeof(void*)),
               "only DSpark rings grow with conversation count");
    }
    fnx::set_split_context(32768, 6, false);
    refuses([] { fnx::set_split_context(4096, 11, false); }, "invalid split context");
    refuses([&] { load_plan(p, main, 4096, 11); }, "lanes outside");
    {   // FNX_DS41_POOL_POSITIONS: one store for all the lanes instead of a whole context each
        expect(pool_positions(4096, 6) == 24576 && pool_positions(4000, 2) == 8192, "each lane's whole context");
        const auto whole = load_plan(p, main, 131072, 6);
        setenv("FNX_DS41_POOL_POSITIONS", "131072", 1);
        expect(pool_positions(131072, 6) == 131072 && pool_positions(16384, 1) == 16384, "one context's worth for six lanes, never more than they can use");
        const auto one = load_plan(p, main, 131072, 6);
        for (int k = 0; k < 6; ++k) {
            const size_t rows = k < 4 ? 131072 / 2 * 3 + 131072 : 131072;   // three sources at two positions a row, and layer 20
            const size_t tables = 6 * rows / 256 * 2 * sizeof(void*);
            expect(one.memory[k].pages == rows * (288 + 68) + tables && whole.memory[k].pages == 6 * rows * (288 + 68) + tables, "the pool's rows and each lane's tables");
        }
        expect(one.model.stages[0].resident > whole.model.stages[0].resident, "what the lanes do not reserve goes to experts");
        refuses([] { pool_positions(262144, 6); }, "FNX_DS41_POOL_POSITIONS");
        for (const char* bad : {"131000", "-512"}) {
            setenv("FNX_DS41_POOL_POSITIONS", bad, 1);
            refuses([] { pool_positions(4096, 6); }, "FNX_DS41_POOL_POSITIONS");
        }
        unsetenv("FNX_DS41_POOL_POSITIONS");
    }
    for (const char* setting : {"0", "1", "2", "3", "4", "5"}) {
        const int owner = dspark_owner(setting, true, 6, 4);
        const auto load = load_plan(p, main, 4096, 6, {}, owner, scratch);
        const auto& d = load.draft;
        expect(d.owner == owner && d.tap_card == 4 && d.weights == p.dspark_device_weights, "owner and tap identities in allocation plan");
        expect(load.model.stages[0].hi == 27 && load.model.stages[1].lo == 27, "draft placement preserves stage cut");
        for (int k = 0; k < 6; ++k) {
            const auto& c = load.model.cards[k];
            expect(load.memory[k].total() + (k == owner ? d.reserve() : 0) <= p.cards[k].usable, "combined draft/target VRAM bound");
            expect(c.usable == p.cards[k].usable - (k == owner ? d.reserve() : 0), "reserve taken only on allocation owner");
        }
        if (owner == 4) {
            expect(load.model.cards[4].fb1 == off.model.cards[4].fb1 && load.model.stages[1].resident < off.model.stages[1].resident,
                   "head lead control keeps its original FF split");
        } else if (owner < 4) {
            const auto& c = load.model.cards[owner];
            const auto& original = off.model.cards[owner];
            expect(c.fb1 - c.fb0 < original.fb1 - original.fb0 && load.model.cards[3].fb1 == FFB && load.model.cards[4].fb1 == 36 &&
                       load.model.stages[1].resident == off.model.stages[1].resident, "rebalance only the owner's stage");
        } else {
            const auto& c = load.model.cards[owner];
            expect(c.fb1 - c.fb0 < 36 && load.model.cards[4].fb1 == c.fb0 && c.fb1 == FFB &&
                       load.model.stages[0].resident == off.model.stages[0].resident, "rebalance a non-lead head card's stage");
        }
        const auto short_load = load_plan(p, main, 1024, 1, {}, owner, scratch);
        expect(d.buffers - short_load.draft.buffers == 5 * DS_BLOCKS * (DS_RING * DS_WINDOW_BYTES + sizeof(void*)) &&
                   load.memory[owner].pages > short_load.memory[owner].pages, "draft rings scale by lane and target pages by context");
        if (owner == 0) {
            const auto ordinary = load_plan(p, main, 4096, 6, {}, owner, scratch, DeviceStaging::omit_for_ordinary_pool);
            expect(ordinary.draft.reserve() == d.reserve() && ordinary.draft.tap_card == d.tap_card, "same remote draft reserve");
            for (int k = 0; k < 6; ++k) {
                const auto& original = load.model.cards[k];
                const auto& card = ordinary.model.cards[k];
                expect(card.fb0 == original.fb0 && card.fb1 == original.fb1 && card.keep + load.memory[k].staging == original.keep,
                       "ordinary staging credit preserves remote DSpark FF partition");
            }
        }
    }
    auto tight = p;
    const auto d = dspark_placement(tight, 4, 6, scratch);
    tight.cards[4].usable = d.reserve();
    refuses([&] { load_plan(tight, main, 4096, 6, {}, 4, scratch); }, "reserve exceeds usable VRAM");
    const size_t fixed = off.memory[4].total() - off.memory[4].experts;
    tight.cards[4].usable = d.reserve() + fixed;
    refuses([&] { load_plan(tight, main, 4096, 6, {}, 4, scratch); }, "fixed buffers exceed usable VRAM on logical CUDA 4");
    ++tight.cards[4].usable;
    const auto boundary = load_plan(tight, main, 4096, 6, {}, 4, scratch);
    expect(boundary.memory[4].total() == fixed && boundary.model.stages[1].resident == 0, "one byte past fixed budget fits without experts");
    refuses([&] { dspark_placement(p, 6, 6, scratch); }, "invalid DSpark placement");
    refuses([&] { dspark_placement(p, 0, 6, std::numeric_limits<size_t>::max()); }, "buffer size overflow");
    refuses([&] { dspark_placement(unconfigured, 0, 6, scratch); }, "invalid DSpark placement");
    p.stages.back().lo = 38;
    refuses([&] { dspark_placement(p, 0, 6, scratch); }, "layers 37..39 on the head stage");
}

}  // namespace

void test_frozen_routes() {
    auto expect = [](bool ok, const char* what) {
        if (!ok) failed(what);
        ++checks;
    };
    auto reject = [&](auto f, const char* what) {
        try { f(); }
        catch (const std::runtime_error&) { ++checks; return; }
        failed(what);
    };
    constexpr const char* opt = "FNX_DS41_SOLO_ROUTES";
    unsetenv(opt);
    expect(!solo_routes_option(false), "route observation default");
    setenv(opt, "0", 1);
    expect(!solo_routes_option(false), "route observation disabled");
    for (auto v : {"", "-1", "2", "1x"}) {
        setenv(opt, v, 1);
        reject([] { solo_routes_option(true); }, "bad report flag");
    }
    setenv(opt, "1", 1);
    setenv("FNX_TIER_ADMIT", "1", 1);
    reject([] { solo_routes_option(true); }, "moving profile");
    setenv("FNX_TIER_ADMIT", "0", 1);
    reject([] { solo_routes_option(false); }, "missing pool");
    expect(solo_routes_option(true), "route observation enabled");
    // Mirror the slot state at Server::solo's first readback. Even with
    // a free lane, a progress callback could otherwise add foreign rows.
    struct RouteSlot { bool decoding = false, paused = false; };
    std::array<RouteSlot, 6> slots{};
    const bool enabled = solo_routes_option(true);
    expect(idle_text_prompt(enabled, false, slots), "exclusive GEN should record routes");
    expect(!idle_text_prompt(enabled, true, slots), "GENI should bypass routes");
    expect(!idle_text_prompt(false, false, slots), "disabled route observation");
    for (size_t other = 0; other < slots.size(); ++other) {
        slots[other].decoding = true;
        expect(!idle_text_prompt(enabled, false, slots), "free GEN slot with foreign decoder");
        slots[other] = {false, true};
        expect(!idle_text_prompt(enabled, false, slots), "free GEN slot with paused decoder");
        slots[other] = {};
    }
    expect(idle_text_prompt(enabled, false, slots), "route observation after drain");
    unsetenv(opt);
    unsetenv("FNX_TIER_ADMIT");

    LoadPlan p;
    p.resident.assign(NL, std::vector<char>(NEXP));
    p.model.stages.resize(2);
    p.model.stages[0].hi = p.model.stages[1].lo = 27;
    p.model.stages[1].hi = NL;
    auto sample = [&](unsigned rows) {
        return read_route_snapshot(p.model, 2, [&](size_t i, int lo, int n, unsigned* dst, RouteSnapshot::Layer* ls) {
            expect((i == 0 && lo == 0 && n == 27) || (i == 1 && lo == 27 && n == 13), "stage slices");
            for (int j=0; j<n; ++j) {
                ls[j] = {1000u+rows, 200u+rows*2, 300u+rows*5};
                for (int k=0; k<TOPK; ++k) {
                    const int e = (NEXP-1-lo-j+k)%NEXP;
                    p.resident[lo+j][e] = k >= 2;
                    dst[j*NEXP + e] = UINT32_MAX-7u+rows;
                }
            }
        });
    };
    auto a=sample(0), b=sample(32), c=sample(43);
    for (int l=0; l<NL; ++l)
        expect(c.counts[l*NEXP+NEXP-1-l]==35, "last expert wrap or offset");
    auto render = [&]() { return solo_routes_report(p, 37, 2, 32, a, b, c); };
    const auto text = render();
    expect(std::count(text.begin(), text.end(), '\n') == 2*NL, "route report line count");
    expect(text.find("seq=37 slot=2 phase=prompt layer=27 rows=32 cold=64 poll_ns=160 ") != std::string::npos,
           "second stage prompt");
    expect(text.find("phase=verify layer=0 rows=11 cold=22 poll_ns=55 plan=01111") != std::string::npos,
           "first stage verification");
    expect(text.find(" counts=11,11,11,11,11,0,") != std::string::npos, "counter order");
    expect(solo_routes_report(p, 38, 0, 0, c, c, c).find(" rows=0 cold=0 ") != std::string::npos,
           "fully cached body and stopped decode");
    auto corrupt = [&](auto& value, auto bad, const char* what) {
        auto good = value;
        value = bad;
        reject(render, what);
        value = good;
    };
    corrupt(c.layer[39].rows, 1042, "different layer rows");
    corrupt(c.layer[0].rows, uint64_t(UINT32_MAX)+2000, "ambiguous wrap");
    corrupt(b.layer[0].rows, 0, "counter regression");
    corrupt(c.layer[39].poll_ns, 1, "poll regression");
    corrupt(c.layer[27].cold, 285, "bad cold total");
    corrupt(c.counts[0], 34, "incomplete heat");
    corrupt(c.counts[0], 36, "duplicate pick");
    corrupt(p.resident[0][0], 2, "malformed bitmap");
    corrupt(p.resident[0][0], 1, "cold count disagrees with plan");
    reject([&]{ solo_routes_report(p, 38, 0, 33, a, b, c); }, "seed included in prompt");
    p.resident[0].pop_back();
    reject(render, "short bitmap");
    c.counts.pop_back();
    reject(render, "short heat");
    p.model.stages[1].lo = 26;
    reject([&]{ sample(1); }, "overlapping stages");
    p.model.stages[1].lo = 28;
    reject([&]{ sample(1); }, "stage gap");
    p.model.stages[1].lo = 27;
    p.model.stages[1].hi = NL+1;
    reject([&]{ sample(1); }, "out of range stage");
    p.model.stages[1].hi = NL-1;
    reject([&]{ sample(1); }, "missing layer");
}

// Unsloth's UD-Q2_K_XL: the MXFP4 file's keys and shapes with experts of seven sizes, and dense matrices in three types
void test_q2(const Layout& us, const Layout& me, const Layout& ds, int cut, const std::vector<Card>& box) {
    using fnx::iq::Kind;
    const Layout q2 = read_layout(DIR + "unsloth-UD-Q2_K_XL.txt");
    const auto stages = stages_for(fnx::NCARD, cut);
    const Plan p = plan(q2, &me, &ds, stages, box), mx = plan(us, &me, &ds, stages, box);
    const auto expect = [&](bool ok, const std::string& what) {
        ++checks;
        if (!ok) failed("UD-Q2_K_XL: " + what);
    };
    const auto& q2_main = p.roles.at(0);
    const auto& mx_main = mx.roles.at(0);
    expect(!p.vtq_source && !experts_vtq(p) && q2_main.files.size() == 6 && q2_main.files[0].held == 0 &&
           q2_main.absent == std::vector<int>{7} && q2_main.missing == 1, "served split with a metadata-only first shard");
    expect(!mx.vtq_source && !experts_vtq(mx) && mx_main.files.size() == 8 && mx_main.files[0].held == 0 &&
           mx_main.absent == std::vector<int>{8} && mx_main.missing == 1, "MXFP4 split with a metadata-only first shard");
    for (const Plan* model : {&p, &mx}) {
        const auto& donor = model->roles.at(1);
        const auto& draft = model->roles.at(2);
        expect(donor.role == Role::ENGRAM && donor.files.size() == 2 && donor.files[0].no == 3 && donor.files[1].no == 4 &&
               model->engram.type == T_Q6_K, "partial Q6_K Engram donor");
        expect(model->dspark && draft.role == Role::DSPARK && draft.absent.empty() && draft.missing == 0,
               "complete BF16 DSpark");
    }
    expect(!experts_mxfp4(p) && experts_mxfp4(mx) && expert_bytes(mx, 7) == size_t(EXPERT_BYTES), "whose experts are MXFP4");
    struct Group { int lo, hi; Kind gu, dn; };
    size_t all = 0, file = 0;
    for (const auto& x : {Group{0, 2, Kind::IQ2_XS, Kind::MXFP4}, {2, 5, Kind::IQ2_XXS, Kind::IQ2_XXS}, {5, 15, Kind::IQ2_XXS, Kind::IQ3_XXS}, {15, 20, Kind::IQ2_S, Kind::MXFP4},
                          {20, 25, Kind::IQ2_S, Kind::IQ3_S}, {25, 30, Kind::IQ3_XXS, Kind::IQ3_S}, {30, 40, Kind::IQ3_XXS, Kind::IQ3_XXS}})
        for (int l = x.lo; l < x.hi; ++l) {
            expect(p.kinds_of(l).gu == x.gu && p.kinds_of(l).dn == x.dn, "layer " + std::to_string(l) + "'s types");
            size_t in_file = 0;
            for (const char* m : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const auto& t = q2.tensors.at("blk." + std::to_string(l) + "." + m);
                in_file += size_t(t.ne[0] * t.ne[1] / fnx::type_info(t.type).block * fnx::type_info(t.type).bytes);
            }
            const size_t ours = expert_bytes(p, l);
            expect(ours >= in_file && double(ours) < 1.02 * double(in_file), "layer " + std::to_string(l) + ": an expert has " + std::to_string(ours) + " bytes, " + std::to_string(in_file) + " in the file");
            all += ours * NEXP, file += in_file * NEXP;
        }
    expect(file == 191138365440ull && double(all) < 1.005 * double(file), "all experts: " + std::to_string(all) + " bytes, " + std::to_string(file) + " in the file");
    // What the CPU pool asks for a cold expert in a prompt's chunk: MXFP4's own prices stay, an i-quant's follow its bytes and its kinds, all of this file's as measured
    for (int l = 0; l < NL; ++l) {
        expect(std::any_of(std::begin(POOL_PRICES), std::end(POOL_PRICES), [&](const PoolPrice& m) { return m.gu == p.kinds_of(l).gu && m.dn == p.kinds_of(l).dn; }), "layer " + std::to_string(l) + "'s pair was not measured");
        const auto was = bulk_prices(BulkOption{}, 4096), same = iq_prices(was, mx.kinds_of(l), expert_bytes(mx, l)), c = iq_prices(was, p.kinds_of(l), expert_bytes(p, l));
        expect(same.least_us == was.least_us && same.each_us == was.each_us && same.row_us == was.row_us, "MXFP4's prices");
        expect(c.least_us == double(expert_bytes(p, l)) / 133e3 && c.each_us > 60 && c.each_us < 170 && c.row_us > 15 && c.row_us < 30 && c.copy_us == was.copy_us && c.cpu_share == was.cpu_share,
               "layer " + std::to_string(l) + "'s prices: " + std::to_string(c.least_us) + ", " + std::to_string(c.each_us) + ", " + std::to_string(c.row_us));
        expect(c.cpu_us(1) < 1.2 * 141 && c.cpu_us(50) > 6 * c.cpu_us(1), "one row, and fifty");
    }
    // The dense matrices are on the cards what the MXFP4 file's are
    for (size_t k = 0; k < p.cards.size(); ++k)
        expect(p.cards[k].copied == mx.cards[k].copied && p.cards[k].head == mx.cards[k].head && p.cards[k].g0 == mx.cards[k].g0, "card " + std::to_string(k) + "'s dense matrices");
    expect(p.dspark_device_weights == mx.dspark_device_weights, "the draft's weights");
    std::vector<ExpertId> rank;
    for (int e = NEXP; e-- > 0;)
        for (int l = 0; l < NL; ++l) rank.push_back({l, e});
    const auto load = load_plan(p, q2, 4096, 6, rank), was = load_plan(mx, us, 4096, 6, rank);
    if (p.cards.size() == 8) {
        auto reserved = p;
        reserved.cards[2].usable -= size_t(2560) << 20;
        const auto legacy = load_plan(reserved, q2, 4096, 6, rank);
        reserved.vision_card = 2;
        const auto pictured = load_plan(reserved, q2, 4096, 6, rank);
        expect(legacy.model.cards[2].fb0 == load.model.cards[2].fb0 &&
               legacy.model.cards[2].fb1 == load.model.cards[2].fb1, "a reserve alone keeps the old widths");
        expect(pictured.model.stages[0].resident > legacy.model.stages[0].resident,
               "re-apportioning after the reserve recovers stage-zero residents");
        expect(pictured.model.cards[2].fb1 - pictured.model.cards[2].fb0 < legacy.model.cards[2].fb1 - legacy.model.cards[2].fb0,
               "the reserved card holds fewer blocks of each expert");
        expect(pictured.model.cards[3].fb1 == FFB, "the re-apportioned slices still cover every block");
        for (int k = 0; k < 8; ++k) {
            const auto& c = pictured.model.cards[k];
            expect(pictured.memory[k].total() <= c.usable, "new widths fit card " + std::to_string(k));
            if (k >= 4)
                expect(c.fb0 == legacy.model.cards[k].fb0 && c.fb1 == legacy.model.cards[k].fb1 &&
                       pictured.memory[k].total() == legacy.memory[k].total(), "other stage is unchanged");
        }
        for (int l = legacy.model.stages[1].lo; l < NL; ++l)
            expect(legacy.resident[l] == pictured.resident[l], "other stage's expert ids are unchanged");
    }
    for (size_t si = 0; si < load.model.stages.size(); ++si) {
        const auto& st = load.model.stages[si];
        int64_t hot = 0;
        size_t largest = 0;
        std::vector<size_t> held(size_t(st.ncard), 0);
        for (int l = st.lo; l < st.hi; ++l) {
            const auto n = std::count(load.resident[size_t(l)].begin(), load.resident[size_t(l)].end(), char(1));
            hot += n, largest = std::max(largest, expert_bytes(p, l));
            for (int k = 0; k < st.ncard; ++k) held[size_t(k)] += size_t(n) * expert_bytes(load.model, l, load.model.cards[size_t(st.card0 + k)]);
        }
        expect(hot == st.resident && hot > was.model.stages[si].resident, "stage " + std::to_string(si) + " holds " + std::to_string(hot) + " experts, " + std::to_string(was.model.stages[si].resident) + " in MXFP4");
        bool tight = hot == st.experts;
        for (int k = 0; k < st.ncard; ++k) {
            const auto& c = load.model.cards[size_t(st.card0 + k)];
            const auto& m = load.memory[size_t(st.card0 + k)];
            size_t bytes = 0;
            bool types = true;
            for (const auto& s : load.slices[size_t(st.card0 + k)]) {
                if (s.expert >= 0) bytes += s.bytes, types = types && s.type == q2.tensors.at(s.name).type;
                else types = types && (s.type == T_Q8_0 || (s.type == fnx::T_F32 && q2.tensors.at(s.name).type == fnx::T_F32));
            }
            expect(m.experts == held[size_t(k)] && m.experts == bytes && m.total() <= c.usable && types, "card " + std::to_string(st.card0 + k) + "'s experts");
            tight = tight || c.usable - m.total() < largest * size_t(c.fb1 - c.fb0) / FFB + fnx::iq::d_block(Kind::IQ3_S, N);
        }
        expect(tight, "stage " + std::to_string(si) + " has room for more");
        std::printf("UD-Q2_K_XL on %d cards cut at %d, stage %zu: %lld of %lld experts on the cards (MXFP4: %lld)\n", fnx::NCARD, cut, si, (long long) hot, (long long) st.experts, (long long) was.model.stages[si].resident);
    }
    // Whichever card of a stage has the least room decides how many experts the stage holds: each card in turn, by what it is to keep free
    for (size_t k = 0; k < p.cards.size(); ++k) {
        std::string keep;
        for (size_t i = 0; i < p.cards.size(); ++i) keep += (i ? "," : "") + std::string(i == k ? "1500" : "0");
        setenv("FNX_EXPERT_RAM_EXTRA", keep.c_str(), 1);
        const auto l = load_plan(p, q2, 4096, 6, rank);
        unsetenv("FNX_EXPERT_RAM_EXTRA");
        const auto& c = l.model.cards[k];
        const auto now = l.model.stages[size_t(c.stage)].resident, before = load.model.stages[size_t(c.stage)].resident;
        expect(l.memory[k].total() + 1500 * c.expert <= c.usable && now < before && now > 0,
               "room for 1,500 experts kept on card " + std::to_string(k) + ": " + std::to_string(now) + " residents, " + std::to_string(before) + " without");
    }
    const auto refuse = [&](const char* what, const std::function<void(Layout&, Layout&)>& f, const std::string& msg) {
        Layout m = q2, d = ds;
        f(m, d);
        refused(what, m, &me, &d, stages_for(6, L0_DEFAULT), msg);
    };
    refuse("gate and up in two types", [](Layout& m, Layout&) { m.tensors["blk.7.ffn_up_exps.weight"].type = fnx::T_IQ2_S; }, "main: block 7's experts have gate in IQ2_XXS and up in IQ2_S");
    refuse("a draft with experts in an i-quant", [](Layout&, Layout& d) { d.tensors["blk.0.ffn_down_exps.weight"].type = fnx::T_IQ3_S; }, "DSpark: blk.0.ffn_down_exps.weight is IQ3_S, want MXFP4");
    refuse("an embedding in Q5_K", [](Layout& m, Layout&) { m.tensors["token_embd.weight"].type = fnx::T_Q5_K; }, "main: token_embd.weight is Q5_K, want Q8_0, Q6_K, F16, BF16 or F32");
}

// FNX_DS41_WINDOW_FAST and the eight switches beside it: what is on, which sets an engine refuses, and names that are nearly theirs.
void test_window_option() {
    const auto clear = [] {
        unsetenv(WINDOW_FAST);
        for (const auto& w : WINDOW_SWITCHES) unsetenv(w.name);
    };
    using Env = std::vector<std::pair<std::string, std::string>>;
    // the settings that are on and the ring, or why not
    const auto got = [&](const Env& env) {
        clear();
        for (const auto& [name, value] : env) setenv(name.c_str(), value.c_str(), 1);
        std::string said;
        try {
            const auto o = window_option();
            said = std::to_string(o.on) + " ring " + std::to_string(o.ring) + (o.lab ? " lab" : "");
        } catch (const std::runtime_error& e) { said = e.what(); }
        for (const auto& [name, value] : env) unsetenv(name.c_str());
        return said;
    };
    const auto expect = [&](const std::string& got, const std::string& want) { ++checks; if (got != want) failed("window option: '" + got + "', want '" + want + "'"); };
    const auto untried = [&](const std::string& got) { ++checks; if (got.find("never run together") == std::string::npos) failed("window option: '" + got + "' for a set that never ran"); };
    const std::string all = WINDOW_FAST, ring = "FNX_DS41_RING", router = "FNX_DS41_ROUTER16", merge = "FNX_DS41_MERGE", share = "FNX_DS41_SHARE", scores = "FNX_DS41_SCORE_SHARE";
    const auto name = [](unsigned bit) { for (const auto& w : WINDOW_SWITCHES) if (w.bit == bit) return std::string(w.name); return std::string(); };
    // the settings of a set, each by its own switch, over the ring that is served today
    const auto each = [&](unsigned on, const char* fast) {
        Env env{{all, fast}, {ring, on & WIN_RING ? "3" : "1"}};
        for (const auto& w : WINDOW_SWITCHES) if (w.bit != WIN_RING) env.emplace_back(w.name, on & w.bit ? "1" : "0");
        return got(env);
    };
    const auto says = [](unsigned on) { return std::to_string(on) + " ring " + (on & WIN_RING ? "3" : "1"); };
    unsigned every = 0;
    for (const auto& w : WINDOW_SWITCHES) every |= w.bit;
    ++checks;
    if (every != (WIN_WHOLE | WIN_LAB) || __builtin_popcount(WIN_ALL) + __builtin_popcount(WIN_MORE) + __builtin_popcount(WIN_ASK) + __builtin_popcount(WIN_H_INSIDE) + __builtin_popcount(WIN_LAB) != __builtin_popcount(every) ||
        int(std::size(WINDOW_SWITCHES)) != __builtin_popcount(every))
        failed("window option: the switches, WIN_ALL, WIN_MORE, WIN_ASK, WIN_H_INSIDE and WIN_LAB");
    for (const auto& w : WINDOW_SWITCHES)
        if (w.bit & WIN_LAB) {   // (none of them has run in a server, not even over all the others)
            ++checks;
            if (w.needs && each(w.bit, "2").find(w.name + std::string(" needs ")) != 0) failed("window option: " + std::string(w.name) + " without what it needs");
            const unsigned on = WIN_ALL | WIN_MORE | w.bit;
            untried(each(on, "0")), untried(each(on, "1")), expect(each(on, "2"), says(on) + " lab");
        }
    for (const unsigned on : WINDOW_TRIED) if (++checks; on & WIN_LAB) failed("window option: a server may have " + window_names(on & WIN_LAB));
    expect(got({{"FNX_DS41_H_INSIDE", "1"}}), "FNX_DS41_H_INSIDE needs FNX_DS41_SUM_HALVES");
    expect(got({}), "0 ring 0");
    for (const char* mode : {"0", "1", "2"}) expect(got({{ring, mode}}), std::string("0 ring ") + mode);
    expect(got({{all, "0"}, {ring, "3"}}), "1 ring 3");
    // every set there is, by single switches: what ran is let in, what lacks something another stands on is refused, the rest is for a lab alone
    int in = 0, broken = 0, lab = 0;
    std::vector<unsigned> sets;
    for (unsigned on = 0; on <= (WIN_ALL | WIN_MORE); ++on) if (!(on & ~unsigned(WIN_ALL | WIN_MORE))) sets.push_back(on);
    for (const unsigned on : sets) {
        std::string lacks;
        for (const auto& w : WINDOW_SWITCHES) if ((on & w.bit) && (on & w.needs) != w.needs && lacks.empty()) lacks = w.name;
        const bool ran = std::find(std::begin(WINDOW_TRIED), std::end(WINDOW_TRIED), on) != std::end(WINDOW_TRIED);
        if (!lacks.empty()) {
            ++broken, ++checks;
            for (const char* fast : {"0", "1", "2"}) if (each(on, fast).find(lacks + " needs ") != 0) failed("window option: a set where " + lacks + " lacks something");
            continue;
        }
        if (ran) expect(each(on, "0"), says(on)), expect(each(on, "1"), says(on)), ++in;
        else untried(each(on, "0")), untried(each(on, "1"));
        expect(each(on, "2"), says(on) + " lab"), ++lab;
    }
    // the two about the way to the CPU: they have run together over all fourteen, and only so
    for (const unsigned under : {0u, unsigned(WIN_ALL), unsigned(WIN_ALL | WIN_MORE)})
        for (const unsigned two : {unsigned(WIN_ASK_NARROW), unsigned(WIN_ONE_FENCE), unsigned(WIN_ASK)}) {
            const unsigned on = under | two;
            if (under == (WIN_ALL | WIN_MORE) && two == WIN_ASK) expect(each(on, "0"), says(on)), expect(each(on, "1"), says(on)), ++in;
            else untried(each(on, "0")), untried(each(on, "1"));
            expect(each(on, "2"), says(on) + " lab");
        }
    // h inside gate's and up's launch: it has run in a server over all the others, and only so
    for (const unsigned under : {unsigned(WIN_SUM_HALVES), unsigned(WIN_ALL), unsigned(WIN_ALL | WIN_MORE), unsigned(WIN_ALL | WIN_MORE | WIN_ASK_NARROW), unsigned(WIN_ALL | WIN_MORE | WIN_ONE_FENCE), unsigned(WIN_ALL | WIN_MORE | WIN_ASK)}) {
        const unsigned on = under | WIN_H_INSIDE;
        if (on == WIN_WHOLE) expect(each(on, "0"), says(on)), expect(each(on, "1"), says(on)), ++in;
        else untried(each(on, "0")), untried(each(on, "1"));
        expect(each(on, "2"), says(on) + " lab");
    }
    ++checks;
    if (in != int(std::size(WINDOW_TRIED)) || broken + lab != int(sets.size())) failed("window option: " + std::to_string(in) + " sets let in, " + std::to_string(broken) + " that cannot work, " + std::to_string(lab) + " for a lab");
    // all of them have run together: the one switch turns them on, and takes what is left out. What has not is refused by its names
    expect(got({{all, "1"}}), says(WIN_ALL)), expect(got({{all, "1"}, {name(WIN_SUM_HALVES), "0"}}), says(WIN_ALL ^ WIN_SUM_HALVES));
    Env six{{all, "1"}};   // and the six behind them by their own switches
    for (const auto& w : WINDOW_SWITCHES) if (w.bit & WIN_MORE) six.emplace_back(w.name, "1");
    expect(got(six), says(WIN_ALL | WIN_MORE));
    Env eight{six};   // the closing run's own set, as a server would name it
    eight.emplace_back(name(WIN_ASK_NARROW), "1");
    untried(got(eight));
    eight.emplace_back(name(WIN_ONE_FENCE), "1");
    expect(got(eight), says(WIN_ALL | WIN_MORE | WIN_ASK));
    untried(got({{all, "1"}, {name(WIN_WITNESS_APART), "1"}}));   // (one of them alone has not run)
    expect(got({{ring, "3"}, {name(WIN_SMALL_CODE), "1"}}), "FNX_DS41_RING=3 with FNX_DS41_SMALL_CODE: never run together (FNX_DS41_WINDOW_FAST=2 takes it, for a lab)");
    expect(got({{all, "1"}, {ring, "1"}}), "FNX_DS41_SHARE needs FNX_DS41_RING, FNX_DS41_ROUTER16, FNX_DS41_MERGE (the ring's 3)");   // (a profile that names an older ring)
    expect(got({{all, "1"}, {merge, "0"}}), "FNX_DS41_SHARE needs FNX_DS41_RING, FNX_DS41_ROUTER16, FNX_DS41_MERGE (the ring's 3)");
    expect(got({{all, "1"}, {share, "0"}, {merge, "0"}}), "FNX_DS41_SCORE_SHARE needs FNX_DS41_MERGE");
    untried(got({{ring, "2"}, {merge, "1"}})), untried(got({{merge, "1"}}));   // (an older ring than the one they ran beside)
    expect(got({{all, "2"}}), "0 ring 0 lab");
    for (const char* v : {"3", "-1", "", "1x", "4294967297"}) { ++checks; if (got({{all, v}}).find("FNX_DS41_WINDOW_FAST: ") != 0) failed(std::string("FNX_DS41_WINDOW_FAST=") + v); }
    for (const char* v : {"2", "-1", "x"}) { ++checks; if (got({{merge, v}}).find("FNX_DS41_MERGE: ") != 0) failed(std::string("FNX_DS41_MERGE=") + v); }
    for (const char* v : {"4", "-1"}) { ++checks; if (got({{ring, v}}).find("FNX_DS41_RING: 0 to 3") != 0) failed(std::string("FNX_DS41_RING=") + v); }
    // a slip of the pen is refused, whatever its value, and says what was meant
    for (const auto& [slip, meant] : Env{{"FNX_DS41_WINDOW_FSAT", all}, {"FNX_DS41_WINDOWFAST", all}, {"FNX_DS41_RINGS", ring}, {"FNX_DS41_RNG", ring}, {"FNX_DS41_ROUTER_16", router}, {"FNX_DS41_MEREG", merge}, {"FNX_DS41_SMAL_CODE", name(WIN_SMALL_CODE)},
                                         {"FNX_DS41_SCORES_SHARE", scores}, {"FNX_DS41_ENGRAM_SHAER", name(WIN_ENGRAM_SHARE)}, {"FNX_DS41_SUM_HALFS", name(WIN_SUM_HALVES)}, {"FNX_DS41_SHAR", share}})
        for (const char* v : {"1", ""}) expect(got({{slip, v}}), slip + ": no setting of this name; " + meant + "?");
    // and no other setting that the sources read is taken for one
    std::set<std::string> known;
    for (const char* dir : {"src", "tools", "serve", "serve/ds41"})
        for (const auto& f : std::filesystem::directory_iterator(std::string(FNX_DIR) + "/" + dir)) {
            if (!f.is_regular_file() || f.path().filename() == "ds41_contract_test.cpp") continue;
            std::ifstream in(f.path());
            const std::string text((std::istreambuf_iterator<char>(in)), {});
            const std::regex one("FNX_DS41_[A-Z0-9_]*[A-Z0-9]");
            for (std::sregex_iterator i(text.begin(), text.end(), one), end; i != end; ++i) known.insert(i->str());
        }
    checks += int(known.size());
    if (known.size() < 60) failed("window option: only " + std::to_string(known.size()) + " settings found in the sources");
    for (const auto& k : known) if (const char* meant = window_slip(k)) failed("window option: " + k + " is taken for " + meant);
    for (const int cards : {1, 2, 3, 4, 5}) {
        ++checks;
        std::string said;
        WindowOption o;
        try { window_stage(o, cards); } catch (const std::runtime_error&) { failed("window option: none of them on is refused for a stage of " + std::to_string(cards)); }
        o.on = WIN_MERGE;
        try { window_stage(o, cards); } catch (const std::runtime_error& e) { said = e.what(); }
        if (said != (cards == 3 || cards == 5 ? "FNX_DS41_MERGE: for stages of two or four cards, not " + std::to_string(cards) : "")) failed("window option: a stage of " + std::to_string(cards) + " cards: '" + said + "'");
    }
    {   // a graph's key: the ones recorded before the first request are found by every window after it, with nothing on and with anything; another set or ring never finds them
        std::map<std::vector<int>, std::string> whose;
        for (const unsigned on : sets)
            for (int r = 0; r < 4; ++r) {
                if (((on & WIN_RING) != 0) != (r == 3)) continue;
                WindowOption o;
                o.on = on, o.ring = r;
                for (int slot = 0; slot < 2; ++slot)
                    for (const auto& [key, what] : {std::pair{rows_graph_key(slot, o), "rows " + std::to_string(slot)}, std::pair{window_graph_key({slot, 3}, o), "lanes " + std::to_string(slot)}}) {
                        ++checks;
                        if (!whose.emplace(key, what + " of " + std::to_string(on) + "/" + std::to_string(r)).second) failed("window option: two graphs with one key, " + what);
                    }
            }
        std::ifstream in(std::string(FNX_DIR) + "/src/engine_stages.cu");   // and whoever records or looks for a row count's graph asks the one that makes the key
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        const auto count = [&](const std::string& s) { int n = 0; for (size_t at = 0; (at = text.find(s, at)) != std::string::npos; ++at) ++n; return n; };
        ++checks;
        if (count("rows_key(slot)") != 2 || count("key{-1") || count("key = {-1")) failed("engine_stages.cu: a row count's graph is recorded or looked for under a key of its own");
    }
    {   // the card that is late on purpose, for a lab
        const auto late = [&](const char* v, bool lab, int card, int stages = 2, const char* graphs = nullptr, bool par = true) {
            setenv("FNX_DS41_LATE_CARD", v, 1);
            if (graphs) setenv("FNX_DS41_GRAPH_LIMIT", graphs, 1);
            WindowOption o;
            o.lab = lab;
            std::string said;
            try { said = std::to_string(late_window(o, card, 8, stages, par)); } catch (const std::runtime_error& e) { said = e.what(); }
            unsetenv("FNX_DS41_LATE_CARD"), unsetenv("FNX_DS41_GRAPH_LIMIT");
            return said;
        };
        expect(late("1,40", true, 1), "40"), expect(late("1,40", true, 0), "0"), expect(late("", false, 1), "0"), expect(late("1,40", false, 0), "FNX_DS41_LATE_CARD needs FNX_DS41_WINDOW_FAST=2: it makes a window fail");
        for (const char* v : {"1", "1,", ",4", "1,0", "-1,4", "1,2,3", "a,b"}) expect(late(v, true, 1), "FNX_DS41_LATE_CARD: CARD,WINDOW");
        // where nobody would be late, for whichever card: a lab that asked for one would pass without it
        for (const int card : {0, 1}) {
            expect(late("1,40", true, card, 1), "FNX_DS41_LATE_CARD needs an engine in stages (FNX_STAGES)");
            for (const char* graphs : {"0", "3"}) expect(late("1,40", true, card, 2, graphs), "FNX_DS41_LATE_CARD: not with FNX_DS41_GRAPH_LIMIT, a window without a graph has no late card");
            expect(late("1,40", true, card, 2, nullptr, false), "FNX_DS41_LATE_CARD needs FNX_PAR_LAUNCH=1: one thread for all cards would hold back several");
            expect(late("8,40", true, card), "FNX_DS41_LATE_CARD: card 8 of 8, from 0");
        }
        expect(late("7,40", true, 7), "40"), expect(late("", true, 1, 1, "0", false), "0");
    }
    clear();
}
// FNX_DS41_ASK_NARROW: which card asks, what the setting needs, and the pick counts that go with the role
// tools/ds41_request_diff.hpp, by which ds41_share_test compares on the cards: a request to the pool and a card's list of experts, spoilt one way at a time. Each fault gets its own name, and what nobody reads is
// counted apart from it.
struct ListedJob { int w, n, y[16], out[16]; };   // (src/kernels.hpp's Job, which needs CUDA's headers)
void test_request_diff() {
    namespace cpu = fnx::cpu;
    cpu::MbLayout L;
    L.k_in = 64, L.n_out = 64, L.parts = 2, L.max_ent = 8, L.slots = 4;
    std::vector<uint64_t> was(L.bytes() / 8), is;
    for (size_t i = 0; i < was.size(); ++i) was[i] = (i + 1) * 0x9e3779b97f4a7c15ull;   // (what earlier windows left)
    {
        auto* r = L.req(was.data(), 2);
        r->seq = 450, r->layer = 2, r->nrows = 5, r->nent = 3, r->flags = 0;
        for (int e = 0; e < 3; ++e) {
            auto& m = L.ent(r)[e];
            m.expert = 10 + e, m.n = e + 1;
            for (int k = 0; k <= e; ++k) m.row[k] = uint8_t(2 * k), m.w[k] = .25f * float(k + 1);
        }
    }
    using Spoil = std::function<void(cpu::MbReqHead*, cpu::MbEnt*, uint8_t*)>;
    const auto named = [&](const std::string& want, size_t read, size_t left, const Spoil& spoil) {
        is = was;
        auto* r = L.req(is.data(), 2);
        spoil(r, L.ent(r), L.q8(r));
        const auto d = fnx::requests_unlike(L, was.data(), is.data());
        const std::string all = want + " (" + std::to_string(read) + " bytes that somebody reads, " + std::to_string(left) + " behind them)";
        if (++checks; !d || d.text() != all) failed("requests: '" + d.text() + "', not '" + all + "'");
    };
    const size_t row = L.q8_row();
    is = was;
    if (++checks; fnx::requests_unlike(L, was.data(), is.data())) failed("requests: a copy differs");
    named("slot 2: sequence number 386, not 450", 1, 0, [](auto* r, auto*, auto*) { r->seq -= 64; });
    named("slot 2: layer 3, not 2", 1, 0, [](auto* r, auto*, auto*) { ++r->layer; });
    named("slot 2: rows of the window 4, not 5", 1, 0, [](auto* r, auto*, auto*) { --r->nrows; });
    named("slot 2: entries 2, not 3", 1, 0, [](auto* r, auto*, auto*) { --r->nent; });
    named("slot 2: flags 1, not 0", 1, 0, [](auto* r, auto*, auto*) { ++r->flags; });
    named("slot 2: entry 1: expert 12, not 11", 1, 0, [](auto*, auto* e, auto*) { ++e[1].expert; });
    named("slot 2: entry 1: its number of rows 3, not 2", 1, 0, [](auto*, auto* e, auto*) { ++e[1].n; });
    named("slot 2: entry 2: its row 1 is the window's 3, not 2", 1, 0, [](auto*, auto* e, auto*) { ++e[2].row[1]; });
    named("slot 2: entry 2: its row 2 has another weight", 1, 0, [](auto*, auto* e, auto*) { e[2].w[2] = std::nextafter(e[2].w[2], 2.f); });
    named("slot 2: row 4 of the input", 1, 0, [&](auto*, auto*, auto* q) { q[4 * row] ^= 1; });
    named("slot 2: the CPU's answer", 1, 0, [&](auto* r, auto*, auto*) { reinterpret_cast<char*>(r)[L.req_bytes()] ^= 1; });
    named("slot 2: entry 0: expert 11, not 10", 4, 0, [](auto*, auto* e, auto*) { const auto old = e[1]; e[0].expert = old.expert, e[0].n = 1, e[0].row[0] = 4, e[0].w[0] = .5f; });   // (an entry of another window within the count)
    named("slot 2: the head's unused words", 0, 1, [](auto* r, auto*, auto*) { r->pad[3] ^= 1; });
    named("slot 2: behind the last entry, 5: behind its last row, 7 has another weight", 0, 1, [](auto*, auto* e, auto*) { reinterpret_cast<char*>(&e[5].w[7])[0] ^= 1; });
    named("slot 2: entry 0: behind its last row, 1 has another weight", 0, 1, [](auto*, auto* e, auto*) { reinterpret_cast<char*>(&e[0].w[1])[0] ^= 1; });
    named("slot 2: behind the window's last row, row 5 of the input", 0, 1, [&](auto*, auto*, auto* q) { q[5 * row] ^= 1; });
    named("slot 2: entry 2: expert 13, not 12", 1, 1, [](auto* r, auto* e, auto*) { r->pad[0] ^= 1, ++e[2].expert; });   // (what is read comes first)

    std::vector<ListedJob> list(3), now;
    for (int i = 0; i < 3; ++i) {
        list[size_t(i)].w = 20 + i, list[size_t(i)].n = i + 1;
        for (int r = 0; r < 16; ++r) list[size_t(i)].y[r] = r, list[size_t(i)].out[r] = 16 * i + r;
    }
    const auto job = [&](const std::string& want, size_t read, size_t left, const std::function<void()>& spoil) {
        now = list, spoil();
        const auto d = fnx::jobs_unlike(list.data(), now.data(), list.size());
        const std::string all = want + " (" + std::to_string(read) + " bytes that somebody reads, " + std::to_string(left) + " behind them)";
        if (++checks; !d || d.text() != all) failed("jobs: '" + d.text() + "', not '" + all + "'");
    };
    if (++checks; fnx::jobs_unlike(list.data(), list.data(), list.size())) failed("jobs: a list differs from itself");
    job("job 1 of 3: expert 22, not 21", 1, 0, [&] { ++now[1].w; });
    job("job 1 of 3: its number of rows 3, not 2", 1, 0, [&] { ++now[1].n; });
    job("job 2 of 3: its row 2 is the window's 3, not 2", 1, 0, [&] { ++now[2].y[2]; });
    job("job 2 of 3: its row 0 goes to 33, not 32", 1, 0, [&] { ++now[2].out[0]; });
    job("job 0 of 3: behind its last row, 1 is the window's 2, not 1", 0, 1, [&] { ++now[0].y[1]; });
}
void test_asking_card() {
    const std::pair<std::vector<int>, int> stages[] = {   // the slices of a stage's cards, in blocks; who asks
        {{26, 26, 10, 10}, 3}, {{19, 29, 12, 12}, 3}, {{27, 27, 9, 9}, 3}, {{29, 12, 19, 12}, 3}, {{29, 12, 19, 13}, 1}, {{20, 16}, 1},   // the last of the narrowest
        {{36, 36}, 0}, {{18, 18, 18, 18}, 0}, {{12, 12, 29, 19}, 0}, {{16, 20}, 0}, {{12, 29, 12, 19}, 0}, {{72}, 0},                    // nobody is narrower than the first
    };
    for (const auto& [wide, who] : stages) {
        checks += 2;
        std::string cut;
        for (const int w : wide) cut += (cut.empty() ? "" : "/") + std::to_string(w);
        if (asking_card(wide, true) != who) failed("asking card: " + cut + ": card " + std::to_string(asking_card(wide, true)) + ", not " + std::to_string(who));
        if (asking_card(wide, false)) failed("asking card: " + cut + ": another than the first without the setting");
    }
    const auto fits = [](unsigned on, bool pool, bool first, bool fast) {
        WindowOption o;
        o.on = on;
        try { window_fits(o, pool, first, fast); } catch (const std::runtime_error& e) { return std::string(e.what()); }
        return std::string();
    };
    const auto expect = [&](const std::string& got, const std::string& want) { if (++checks; got != want) failed("window settings: '" + got + "', not '" + want + "'"); };
    // without SUM_FIRST the asking card alone adds the CPU's part, before the stage's sum: then it matters which card that is, down to the bits
    expect(fits(WIN_ASK_NARROW, true, false, true), "FNX_DS41_ASK_NARROW=1 needs FNX_DS41_SUM_FIRST=1"), expect(fits(WIN_ASK_NARROW, true, true, true), ""), expect(fits(WIN_ASK_NARROW, false, false, true), "");
    {
        const float cards[2] = {0, -1}, cpu[2] = {1, std::ldexp(1.f, -24)};
        const auto sum = [&](int asker) { float s[2]; for (int k = 0; k < 2; ++k) s[k] = k == asker ? (cards[k] + cpu[0]) + cpu[1] : cards[k]; volatile float all = s[0] + s[1]; return float(all); };
        if (++checks; sum(0) == sum(1)) failed("asking card: the example whose bits depend on the card that adds does not");
    }
    expect(fits(WIN_SHARE, true, false, true), "FNX_DS41_SHARE=1 needs FNX_DS41_SUM_FIRST=1 and the CPU pool"), expect(fits(WIN_SHARE, false, true, true), "FNX_DS41_SHARE=1 needs FNX_DS41_SUM_FIRST=1 and the CPU pool");
    expect(fits(WIN_SHARE, true, true, true), ""), expect(fits(WIN_MERGE, true, true, false), "FNX_DS41_MERGE=1 needs FNX_DS41_DENSE_FAST, _ATTN_FAST and _ATTN_MMA=1"), expect(fits(WIN_MERGE, false, false, true), "");
    expect(fits(WIN_ALL | WIN_MORE | WIN_ASK_NARROW | WIN_ONE_FENCE, true, true, true), ""), expect(fits(0, false, false, false), "");
    // The counts on their way from card to card, with every call failing once: they are always there, in one buffer, and nothing else is left behind
    struct Cards {
        std::map<unsigned*, std::pair<int, std::vector<unsigned>>> alive;
        int calls = 0, fails_at = -1;
        std::string wrong;
        void step() { if (calls++ == fails_at) throw std::runtime_error("no"); }
        std::vector<unsigned>& at(int card, const unsigned* p) {
            const auto it = alive.find(const_cast<unsigned*>(p));
            static std::vector<unsigned> none;
            if (it == alive.end() || it->second.first != card) { wrong = "a buffer that is not on that card"; return none; }
            return it->second.second;
        }
        unsigned* make(int card) { step(); auto* p = new unsigned; alive[p] = {card, {99, 99, 99}}; return p; }   // (as it was found)
        void zero(int card, unsigned* p) { step(), at(card, p) = {0, 0, 0}; }
        std::vector<unsigned> read(int card, const unsigned* p) { step(); return at(card, p); }
        void write(int card, unsigned* p, const std::vector<unsigned>& v) { step(), at(card, p) = v; }
        void drop(int card, unsigned* p) { at(card, p), alive.erase(p); delete p; }
    };
    for (int fails_at = -1; fails_at < 5; ++fails_at)
        for (const bool moves : {false, true}) {
            Cards cards;
            unsigned* at = nullptr;
            int on = -1;
            const auto go = [&](int card) { try { counts_to(cards, at, on, card); return true; } catch (const std::runtime_error&) { return false; } };
            if (moves) go(0), cards.at(0, at) = {7, 8, 9};
            cards.calls = 0, cards.fails_at = fails_at;
            const std::vector<unsigned> want = moves ? std::vector<unsigned>{7, 8, 9} : std::vector<unsigned>{0, 0, 0};
            const bool went = go(3), last = fails_at < 0 || fails_at >= (moves ? 3 : 2);
            const std::string what = std::string(moves ? "counts that move" : "new counts") + ", call " + std::to_string(fails_at) + " failing: ";
            checks += 4;
            if (went != last) failed(what + "went " + std::to_string(went));
            if (cards.alive.size() != (went || moves ? 1u : 0u)) failed(what + std::to_string(cards.alive.size()) + " buffers alive");
            if (moves || went) { if (!at || on != (went ? 3 : 0) || cards.at(on, at) != want) failed(what + "the counts are gone"); }
            else if (at) failed(what + "a buffer that is none");
            cards.fails_at = -1;   // and the next Engine gets them
            if (!go(3) || on != 3 || cards.at(3, at) != want || cards.alive.size() != 1 || !cards.wrong.empty()) failed(what + "not there for the next one " + cards.wrong);
            cards.drop(on, at);
        }
}
// Once a card has flagged an error the Engine starts no new decode window (Engine::fault_), however many stages it has: every function that launches a window's graph asks fault_check before it moves an expert,
// writes to a card or launches. Read in the sources, comments left out, since an Engine needs cards. What this cannot see: whether the call is reached, launches through anything but cudaGraphLaunch or
// stage_launch, kernels launched one by one, and what else goes to a card, like page tables or a long read's chunks (engine.hpp says why those may).
void test_faulted_engine() {
    const std::set<std::string> others = {"stage_pieces", "draft_rows"};   // (for the one stage_launch has asked; the other this model refuses)
    std::set<std::string> seen;
    for (const char* file : {"engine_common.cu", "engine_stages.cu"}) {
        std::ifstream in(std::string(FNX_DIR) + "/src/" + file);
        std::string line, name, body;
        while (std::getline(in, line)) {
            line.erase(std::min(line.find("//"), line.size()));
            std::smatch m;
            if (static const std::regex head(R"(^[A-Za-z].*\bEngine::(\w+)\(.*)"); name.empty() && std::regex_match(line, m, head) && line.find(';') == std::string::npos) name = m[1], body.clear();
            if (name.empty()) continue;
            body += line + "\n";
            const auto braces = [&](char c) { return std::count(line.begin(), line.end(), c); };
            if (line != "}" && !(body.find('\n') + 1 == body.size() && braces('{') && braces('{') == braces('}'))) continue;   // (the function goes on; some are one line)
            for (size_t from; (from = body.find("/*")) != std::string::npos;) body.erase(from, body.find("*/", from) - from + 2);
            const size_t launch = body.find("cudaGraphLaunch(");
            if (launch != std::string::npos || name == "stage_launch") {
                ++checks, seen.insert(name);
                size_t first = std::min(launch, body.size());
                for (const char* goes : {"arena_churn()", "cudaMemcpyAsync(", "capture(", "sched_->"}) first = std::min(first, body.find(goes));
                const size_t asks = body.find("fault_check()");
                if (!others.count(name) && (asks == std::string::npos || asks > first)) failed(std::string(file) + ": Engine::" + name + " sends to the cards without asking fault_check first");
            }
            name.clear();
        }
    }
    const std::set<std::string> want = {"verify", "step", "verify_rows", "stage_launch", "stage_pieces", "draft_rows"};
    ++checks;
    if (seen != want) { std::string s; for (const auto& n : seen) s += " " + n; failed("the functions that launch are others than this test knows:" + s); }
    // and no read leaves its tokens in a lane then, be it a long one or a prompt in line
    std::ifstream in(std::string(FNX_DIR) + "/src/ds41_bulk_lane.hpp");
    const std::string lanes{std::istreambuf_iterator<char>(in), {}};
    int ends = 0;
    for (size_t keeps = 0; (keeps = lanes.find("history_.insert(", keeps + 1)) != std::string::npos; ++ends, ++checks)
        if (const size_t asks = lanes.rfind("fault_check();", keeps); asks == std::string::npos || asks < lanes.rfind(" Engine::", keeps)) failed("a read keeps its tokens without asking fault_check first");
    ++checks;
    if (ends != 2) failed("reads come to their end in " + std::to_string(ends) + " places, not in two");
}
// What the card scripts set, asked of the engine's own rule: a mix that it refuses shows here, and not behind a load on the cards. A script sets what fast_engine and fast_load do (lib.sh), and its own on top
void script_settings() {
    const auto read = [](const std::string& name) {
        std::ifstream in(std::string(FNX_DIR) + "/serve/ds41/" + name);
        return std::string((std::istreambuf_iterator<char>(in)), {});
    };
    const auto lib = read("lib.sh");
    const auto body = [&](const std::string& f) { const auto a = lib.find("\n" + f + "() {"); return a == std::string::npos ? std::string() : lib.substr(a, std::min(lib.find("\n}", a), lib.find("; }\n", a)) - a); };
    for (const char* script : {"draft_cards.sh"}) {
        ++checks;
        std::set<std::string> set;
        std::string said;
        const auto take = [&](const std::string& text) {
            std::istringstream lines(text);
            for (std::string l; std::getline(lines, l);) {
                if (l.find("export ") == std::string::npos) continue;
                static const std::regex one("(FNX_[A-Z0-9_]+)=([A-Za-z0-9,.]+)");
                for (std::sregex_iterator m(l.begin(), l.end(), one), end; m != end; ++m) setenv((*m)[1].str().c_str(), (*m)[2].str().c_str(), 1), set.insert((*m)[1].str());
            }
        };
        const auto text = read(script);
        if (text.find("fast_engine; fast_load") == std::string::npos || body("fast_engine").empty()) said = "does not begin with fast_engine; fast_load";
        take(body("fast_engine")), take(body("fast_load")), take(text);
        try {
            if (said.empty() && window_option().on != (WIN_ALL | WIN_MORE)) said = "not all fourteen settings of a window";
        } catch (const std::runtime_error& e) { said = e.what(); }
        for (const auto& n : set) unsetenv(n.c_str());
        if (!said.empty()) failed(std::string("serve/ds41/") + script + ": " + said);
    }
}
// what a run that scores a text is asked for: whole numbers or nothing ("wide" as atoi reads it, 0, is every width by turns)
void test_score_args() {
    const auto rows = [](const char* s) { try { return score_rows(s, 16); } catch (const std::runtime_error&) { return -1; } };
    const auto last = [](const char* s) { try { return score_last(s); } catch (const std::runtime_error&) { return -1; } };
    for (const auto& [s, want] : {std::pair{"0", 0}, {"1", 1}, {"11", 11}, {"16", 16}, {"17", -1}, {"-1", -1}, {"", -1}, {"wide", -1}, {"0x4", -1}, {"5 ", -1}, {" 5", -1}, {"1-16", -1}, {"4294967297", -1}}) {
        ++checks;
        if (rows(s) != want) failed(std::string("score_rows '") + s + "': " + std::to_string(rows(s)));
    }
    for (const auto& [s, want] : {std::pair{"last:680", 680}, {"last:1", 1}, {"ref/text.lgr", 0}, {"last", 0}, {"last:", -1}, {"last:0", -1}, {"last:-3", -1}, {"last:680oops", -1}, {"last:oops", -1}, {"last: 680", -1}}) {
        ++checks;
        if (last(s) != want) failed(std::string("score_last '") + s + "': " + std::to_string(last(s)));
    }
}
// FNX_DS41_TILE_BY_KEY: off, or in chunks from so many rows on, 512 at least: shorter ones took longer; the other settings of ds41_tries.hpp are on or off
void test_tries() {
    const char* name = "FNX_DS41_TILE_BY_KEY";
    const auto check = [](bool ok, const std::string& what) {
        ++checks;
        if (!ok) failed("ds41_tries: " + what);
    };
    for (const auto& [value, on, from] : {std::tuple{"0", false, 1}, {"512", true, 512}, {"2048", true, 2048}, {"8192", true, 8192}}) {
        setenv(name, value, 1);
        const unsigned bits = tries_option();
        const int rows = tile_rows_option();
        check(bits == (on ? unsigned(TRY_TILE_BY_KEY) : 0u) && rows == from, std::string(name) + "=" + value);
        set_tries(bits, rows);
        for (int n : {1, 48, 511, 512, 2047, 2048, 4096, 8191, 8192}) check(tile_by_key(n) == (on && n >= from), std::string(name) + "=" + value + " in a chunk of " + std::to_string(n));
    }
    for (const char* value : {"1", "2", "64", "511", "8193", "-1", "x"}) {
        setenv(name, value, 1);
        bool refused = false;
        try { tries_option(); } catch (const std::exception&) { refused = true; }
        check(refused, std::string(name) + "=" + value + " is let in");
    }
    unsetenv(name);
    setenv("FNX_DS41_GRID_CARRY", "2048", 1);
    bool refused = false;
    try { tries_option(); } catch (const std::exception&) { refused = true; }
    check(refused, "FNX_DS41_GRID_CARRY=2048 is let in");
    unsetenv("FNX_DS41_GRID_CARRY"), set_tries(0);
}

// FNX_DS41_SHORT_JOBS beside i-quants. Its kernels read MXFP4 alone, and git once joined the two without a word: a long read's short jobs in an i-quant layer would have gone through them, wrong numbers and no
// error (2026-12-24). So: no such layer has short jobs, whichever of its matrices is the i-quant, and the kernels' launch refuses what it does not read, whoever calls it
void test_short_jobs_read_mxfp4() {
    const auto check = [](bool ok, const std::string& what) {
        ++checks;
        if (!ok) failed("ds41 short jobs: " + what);
    };
    using K = fnx::iq::Kind;
    const K kinds[] = {K::MXFP4, K::IQ2_XXS, K::IQ2_XS, K::IQ2_S, K::IQ3_XXS, K::IQ3_S};
    BulkLaunch came;   // jobs of 1 to 64 rows, a dozen of them for each of the two kernels
    for (int i = 0; i < 64; ++i) {
        fnx::BigJob j{};
        j.w = i, j.n = i % 2 ? 1 + i * 5 % 16 : 1 + i * 37 % 64;
        came.gu.push_back(j), came.dn.push_back(j);
    }
    for (const K gu : kinds)
        for (const K dn : kinds) {
            const std::string layer = std::string(fnx::iq::name(gu)) + " / " + fnx::iq::name(dn);
            BulkLaunch l = came;
            const BulkSizes s = bulk_by_size(l, {gu, dn});
            check(s.longs + s.middle + s.shorts == int(came.gu.size()), layer + ": every job once");
            if (gu == K::MXFP4 && dn == K::MXFP4) {
                check(s.middle >= SHORT_JOBS_FROM && s.shorts >= SHORT_JOBS_FROM, layer + ": has both (or this test holds nothing)");
                continue;
            }
            check(!s.middle && !s.shorts, layer + ": " + std::to_string(s.middle + s.shorts) + " jobs for kernels that read MXFP4 alone");
            for (size_t i = 0; i < came.gu.size(); ++i) check(l.gu[i].w == came.gu[i].w && l.dn[i].w == came.dn[i].w, layer + ": jobs in the order they came");
        }
    using F = bulk::ExpertForm;
    for (const F form : {F::PLANES, F::BLOCKS, F::PACKED_ROWS, F::PACKED_COLS, F::IQ_ROWS, F::IQ_COLS})
        for (const K kind : kinds) {
            bool refused = false;
            try { bulk::short_form(form, kind); } catch (const std::logic_error&) { refused = true; }
            const bool reads = kind == K::MXFP4 && (form == F::PLANES || form == F::PACKED_ROWS || form == F::PACKED_COLS);
            check(refused != reads, "form " + std::to_string(int(form)) + " of " + fnx::iq::name(kind) + (refused ? " refused" : " let through"));
        }
}
// What the settings stand on is asked of the Engine as it was loaded: by the option readers that the loader and the Engine use, in a process of its own, with the served profile and changes to it.
// The answer: 0 taken, 1 refused with `why` in the reason, 2 refused for something else
int taken_or(const std::vector<std::pair<std::string, std::string>>& change, const std::string& why, int lanes = 6, int context = 262144) {
    auto env = served_env();
    for (const auto& c : change) {
        env.erase(std::remove_if(env.begin(), env.end(), [&](const auto& e) { return e.first == c.first; }), env.end());
        if (!c.second.empty()) env.push_back(c);
    }
    return apart(env, [&] {
        try {
            const auto o = load_options(0);
            settings_fit(tries_option(), tile_rows_option(), as_it_would_stand(o, lanes, context));
        } catch (const std::exception& e) {
            if (!why.empty() && std::strstr(e.what(), why.c_str())) return 1;
            std::printf("a set of settings is refused: %s\n", e.what());
            return 2;
        }
        return 0;
    });
}
void test_settings_fit() {
    const auto expect = [](bool ok, const std::string& what) {
        ++checks;
        if (!ok) failed("settings that stand on others: " + what);
    };
    using Env = std::vector<std::pair<std::string, std::string>>;
    const auto both = [](Env a, const Env& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
    if (fnx::NCARD >= 6) {   // (four cards have no pool to serve from)
        // What is asked about here is this test's own, none of it is left over from the profile: one that is on there may need others that are not on here, and one alone would not be alone
        Env bare;    // the profile without the set that a server gets whole or not at all, and with its window
        for (const auto& t : TRIES) bare.emplace_back(t.name, "");
        for (const char* name : {"FNX_DS41_H_INSIDE", "FNX_DS41_BULK_UNPACK", "FNX_DS41_DRAFT_CARDS", "FNX_DS41_BULK_CPU_US", "FNX_DS41_READ_LINE"}) bare.emplace_back(name, "");
        Env none = bare, served{{"FNX_DS41_WINDOW_FAST", "2"}};   // none: and without its window. served: the profile's window for a lab, whose 2 turns none of the first eight on, so they are named
        for (const auto& w : WINDOW_SWITCHES) {
            none.emplace_back(w.name, "");
            if (w.bit & WIN_ALL) served.emplace_back(w.name, w.bit == WIN_RING ? "3" : "1");
        }
        const Env lab = both(none, {{"FNX_DS41_WINDOW_FAST", "2"}, {"FNX_DS41_RING", "3"}, {"FNX_DS41_ROUTER16", "1"}, {"FNX_DS41_MERGE", "1"}, {"FNX_DS41_SUM_HALVES", "1"}});
        const Env off{{"FNX_DS41_MX_SPLIT", "0"}, {"FNX_DS41_ADAPT", "0"}};   // (experts that move need the planes themselves)
        const Env all{{"FNX_DS41_H_INSIDE", "1"}, {"FNX_DS41_GRID_CARRY", "1"}, {"FNX_DS41_QUERY_ONCE", "1"}, {"FNX_DS41_SHORT_JOBS", "1"}, {"FNX_DS41_TILE_BY_KEY", "2048"}};
        expect(taken_or({}, "") == 0, "the served profile is refused");
        expect(taken_or(both(lab, all), "") == 0, "a lab does not get all of them");
        expect(taken_or(both(served, all), "") == 0, "a lab does not get all of them in the window as it is served");
        expect(taken_or(both(lab, off), "") == 0, "a lab without the planes and without these settings is refused");
        for (const auto& [set, needs, why] : std::vector<std::tuple<Env, Env, std::string>>{
                 {{{"FNX_DS41_H_INSIDE", "1"}}, off, "FNX_DS41_H_INSIDE=1 needs FNX_DS41_MX_SPLIT=1"},
                 {{{"FNX_DS41_SHORT_JOBS", "1"}}, off, "FNX_DS41_SHORT_JOBS=1 needs FNX_DS41_MX_SPLIT=1"},
                 {{{"FNX_DS41_SHORT_JOBS", "1"}}, {{"FNX_DS41_BULK_ROWS", "0"}}, "FNX_DS41_SHORT_JOBS=1 needs FNX_DS41_BULK_ROWS"},
                 {{{"FNX_DS41_TILE_BY_KEY", "512"}}, {{"FNX_DS41_BULK_ROWS", "0"}}, "FNX_DS41_TILE_BY_KEY needs FNX_DS41_BULK_ROWS"},
                 {{{"FNX_DS41_TILE_BY_KEY", "512"}}, {{"FNX_DS41_BULK_ATTN", "0"}}, "not with FNX_DS41_BULK_ATTN=0"},
                 {{{"FNX_DS41_TILE_BY_KEY", "4096"}}, {{"FNX_DS41_BULK_ROWS", "2048"}}, "from more rows on than a chunk has"},
                 {{{"FNX_DS41_QUERY_ONCE", "1"}}, {{"FNX_DS41_MERGE", "0"}}, "FNX_DS41_QUERY_ONCE=1 needs FNX_DS41_MERGE=1"},
                 {{{"FNX_DS41_BULK_UNPACK", "1"}}, {{"FNX_DS41_BULK_ROWS", "0"}}, "FNX_DS41_BULK_UNPACK=1 needs FNX_DS41_BULK_ROWS"},
                 {{{"FNX_DS41_GRID_CARRY", "1"}}, {{"FNX_DS41_ATTN_FAST", "0"}}, "FNX_DS41_GRID_CARRY=1 needs FNX_DS41_ATTN_FAST=1"}}) {
            expect(taken_or(both(lab, set), "") == 0, set[0].first + " is refused with all that it needs");
            expect(taken_or(both(both(lab, set), needs), why) == 1, set[0].first + " beside " + needs[0].first + "=" + needs[0].second + " is not refused for that");
        }
        // a server gets what has been served, whole, and nothing beside it: not a part of it, no other number of rows, no other chunks
        Env whole = both(all, {{"FNX_DS41_BULK_UNPACK", "1"}, {"FNX_DS41_WINDOW_FAST", "1"}, {"FNX_DS41_RING", "3"}, {"FNX_DS41_ASK_NARROW", "1"}, {"FNX_DS41_ONE_FENCE", "1"}, {"FNX_DS41_MX_SPLIT", "1"},
                               {"FNX_DS41_BULK_ROWS", "4096"}, {"FNX_DS41_BULK_SHARED", "2048"}, {"FNX_DS41_BULK_LEAST", "32"}, {"FNX_DS41_DRAFT_CARDS", "1"}, {"FNX_DS41_BULK_CPU_US", "0,80,10,8192"},
                               {"FNX_DS41_READ_LINE", "2"}, {"FNX_DS41_POOL_POSITIONS", "1179648"}, {"FNX_DS41_BULK_BESIDE", "8"}, {"FNX_DS41_BULK_BESIDE_FROM", "256"}, {"FNX_DS41_BULK_QUICK", "7"}});
        for (const auto& w : WINDOW_SWITCHES) if (w.bit & WIN_MORE) whole.emplace_back(w.name, "1");
        if (fnx::NCARD == 6) expect(taken_or(whole, "not on four cards") == 1, "six cards get the set, whose last stage has two");
        else expect(taken_or(whole, "") == 0, "a server is refused the set that has been served");
        const std::string chunks = "_LEAST, _SHARED or _SHARED_PCT is another one", deal = "FNX_DS41_BULK_COPY, _SKIP, _AT_ONCE, _AGAINST or _QUICK is another one", beside = "FNX_DS41_BULK_BESIDE or _BESIDE_FROM is another one",
                          prices = "FNX_DS41_BULK_CPU_US is neither", line = "FNX_DS41_READ_LINE is neither", pool = "FNX_DS41_POOL_POSITIONS is not between", off_one = "or of the window's settings, is off";
        if (fnx::NCARD == 8)   // what may differ: the served runs' prices, no prompts in line, a smaller pool down to the first profile's
            for (const auto& change : {Env{{"FNX_DS41_BULK_CPU_US", "141,65,22.5,1024"}}, Env{{"FNX_DS41_BULK_CPU_US", "0.0,80,1e1,8192"}}, Env{{"FNX_DS41_READ_LINE", "0"}}, Env{{"FNX_DS41_READ_LINE", ""}},
                                       Env{{"FNX_DS41_POOL_POSITIONS", "983040"}}, Env{{"FNX_DS41_POOL_POSITIONS", "1048576"}}})
                expect(taken_or(both(whole, change), "") == 0, "a server is refused the set with " + change[0].first + "=" + change[0].second);
        if (fnx::NCARD == 8) {
            for (const auto& [lanes, positions] : {std::pair{8, "1572864"}, std::pair{10, "1966080"}, std::pair{10, "2621440"}})
                expect(taken_or(both(whole, {{"FNX_DS41_POOL_POSITIONS", positions}}), "", lanes) == 0,
                       "the served pool holds " + std::to_string(lanes) + " conversations with " + positions + " positions");
            expect(taken_or(both(whole, {{"FNX_DS41_POOL_POSITIONS", "2621952"}}), pool, 10, 262656) == 1,
                   "the served pool still has an upper bound");
        }
        if (fnx::NCARD == 8) for (const auto& [change, why] : std::vector<std::pair<Env, std::string>>{
                 {{{"FNX_DS41_H_INSIDE", "0"}}, off_one}, {{{"FNX_DS41_GRID_CARRY", "0"}}, off_one}, {{{"FNX_DS41_QUERY_ONCE", "0"}}, off_one}, {{{"FNX_DS41_SHORT_JOBS", "0"}}, off_one}, {{{"FNX_DS41_BULK_UNPACK", "0"}}, off_one},
                 {{{"FNX_DS41_TILE_BY_KEY", "0"}}, off_one}, {{{"FNX_DS41_TILE_BY_KEY", "512"}}, "FNX_DS41_TILE_BY_KEY is not"}, {{{"FNX_DS41_TILE_BY_KEY", "4096"}}, "FNX_DS41_TILE_BY_KEY is not"},
                 {{{"FNX_DS41_BULK_ROWS", "8192"}}, chunks}, {{{"FNX_DS41_BULK_ROWS", "2048"}}, chunks}, {{{"FNX_DS41_BULK_SHARED", "1024"}}, chunks}, {{{"FNX_DS41_BULK_SHARED", ""}}, chunks}, {{{"FNX_DS41_BULK_SHARED_PCT", "50"}}, chunks},
                 {{{"FNX_DS41_BULK_LEAST", "1048576"}}, chunks}, {{{"FNX_DS41_BULK_LEAST", "64"}}, chunks}, {{{"FNX_DS41_BULK_LEAST", ""}}, chunks},
                 {{{"FNX_DS41_BULK_COPY", "0"}}, deal}, {{{"FNX_DS41_BULK_COPY", "2"}}, deal}, {{{"FNX_DS41_BULK_SKIP", "0"}}, deal}, {{{"FNX_DS41_BULK_AT_ONCE", "2"}}, deal}, {{{"FNX_DS41_BULK_AGAINST", "1"}}, deal}, {{{"FNX_DS41_BULK_QUICK", "3"}}, deal},
                 {{{"FNX_DS41_BULK_BESIDE", "4"}}, beside}, {{{"FNX_DS41_BULK_BESIDE_FROM", "0"}}, beside},
                 {{{"FNX_DS41_BULK_CPU_US", "141,65,22.5"}}, prices}, {{{"FNX_DS41_BULK_CPU_US", "0,80,10"}}, prices}, {{{"FNX_DS41_BULK_CPU_US", "0,80,10,4096"}}, prices}, {{{"FNX_DS41_BULK_CPU_US", ""}}, prices},
                 {{{"FNX_DS41_READ_LINE", "1"}}, line}, {{{"FNX_DS41_READ_LINE_ROWS", "4096"}}, line}, {{{"FNX_DS41_READ_LINE_STAND_MS", "250"}}, line},
                 {{{"FNX_DS41_DRAFT_CARDS", "0"}}, "not on four cards"}, {{{"FNX_DS41_POOL_POSITIONS", "982528"}}, pool}, {{{"FNX_DS41_POOL_POSITIONS", "1180160"}}, pool}, {{{"FNX_DS41_POOL_POSITIONS", ""}}, pool},
                 {{{"FNX_DS41_ONE_FENCE", "0"}}, "never run together"}, {{{"FNX_DS41_LEAN_ATTENTION", "0"}}, "never run together"}, {{{"FNX_DS41_BULK_ATTN", "0"}}, "not with FNX_DS41_BULK_ATTN=0"},
                 {off, "FNX_DS41_H_INSIDE=1 needs FNX_DS41_MX_SPLIT=1"}})
            expect(taken_or(both(whole, change), why) == 1, "a server gets the set with " + change[0].first + "=" + change[0].second + ", or for another reason");
        // one of them alone, over the first eight window settings and nothing else, and over the window as eight cards serve it, where FNX_DS41_H_INSIDE makes one that has run: then it is the others that are missing
        const Env first = both(none, {{"FNX_DS41_WINDOW_FAST", "1"}, {"FNX_DS41_RING", "3"}});
        for (const auto& one : both(all, {{"FNX_DS41_BULK_UNPACK", "1"}})) {
            expect(taken_or(both(first, {one}), one.first == "FNX_DS41_H_INSIDE" ? "never run together" : "or not at all") == 1, "a server gets " + one.first + " alone, over the first eight");
            if (fnx::NCARD == 8) expect(taken_or(both(bare, {one}), "or not at all") == 1, "a server gets " + one.first + " alone, over the served window");   // (the six cards' profile has no such window: there some of them lack what they stand on)
        }
        if (fnx::NCARD == 8)   // and the eight-card profile has it, line by line: without any one of these it starts nothing
            for (const auto& [name, value] : both(all, {{"FNX_DS41_BULK_UNPACK", "1"}, {"FNX_DS41_DRAFT_CARDS", "1"}, {"FNX_DS41_BULK_CPU_US", "0,80,10,8192"}})) {
                const auto env = served_env();
                const auto at = std::find_if(env.begin(), env.end(), [&, n = name](const auto& e) { return e.first == n; });
                expect(at != env.end() && at->second == value, "the served profile has not " + name + "=" + value);
                expect(taken_or({{name, ""}}, "or not at all") == 1, "the served profile starts without " + name);
            }
    }
    Stands s;
    s.planes = true, s.bulk_rows = 4096, s.fast = true, s.win.on = WIN_ALL | WIN_H_INSIDE;
    expect(settings_told(TRY_TILE_BY_KEY | TRY_SHORT_JOBS, 2048, s) ==
               "ds41 kernels in another shape: FNX_DS41_H_INSIDE, FNX_DS41_TILE_BY_KEY in chunks from 2048 rows on, FNX_DS41_SHORT_JOBS; experts in planes 1, bulk chunks of up to 4096 rows", "the line that says what is on");
    s.unpack = true, expect(settings_told(0, 1, s).find("FNX_DS41_H_INSIDE, FNX_DS41_BULK_UNPACK;") != std::string::npos, "the line that says that matrices are unpacked ahead"), s.unpack = false;
    s.win.on = 0;
    expect(settings_told(0, 1, s).find("in another shape: none;") != std::string::npos, "the line that says that nothing is on");
    {   // the process's, not an Engine's: a second one beside the first has the same ones, and after it any
        const ProcessWide jobs{TRY_SHORT_JOBS, 1, true, true, true};
        auto first = hold_tries(jobs), second = hold_tries(jobs);
        const auto other = [] { try { hold_tries({0, 1, true, true, true}); } catch (const std::exception&) { return false; } return true; };
        expect(tried(TRY_SHORT_JOBS) && !other() && tried(TRY_SHORT_JOBS), "a second Engine changes the first one's kernels");
        for (ProcessWide w : {ProcessWide{TRY_SHORT_JOBS, 1, false, true, true}, ProcessWide{TRY_SHORT_JOBS, 1, true, false, true}, ProcessWide{TRY_SHORT_JOBS, 1, true, true, false}, ProcessWide{TRY_SHORT_JOBS, 512, true, true, true}}) {
            bool in = true;
            try { hold_tries(w); } catch (const std::exception&) { in = false; }
            expect(!in, "a second Engine with another attention than the first");
        }
        first.reset(), expect(!other(), "the second Engine is still there");
        second.reset(), expect(other() && !tried(TRY_SHORT_JOBS), "an Engine that is gone holds its settings");
    }
    {   // and the Engine asks before it writes: as it is made, and where a lab's arm changes a loaded one. Read in the source, since an Engine needs cards
        std::ifstream in(std::string(FNX_DIR) + "/src/ds41_prefill.cu");
        const std::string text((std::istreambuf_iterator<char>(in)), {});
        const auto part = [&](const char* from) { const auto a = text.find(from); return a == std::string::npos ? std::string() : text.substr(a, text.find("\n}\n", a) - a); };
        const auto behind = [&](const std::string& s, const char* first, std::initializer_list<const char*> then) {
            const auto a = s.find(first);
            bool ok = a != std::string::npos;
            for (const char* t : then) ok = ok && s.find(t) != std::string::npos && s.find(t) > a;
            return ok;
        };
        const auto made = part("Engine::Engine(Model& m"), arm = part("void Engine::bulk_settings()");
        expect(behind(made, "ds41::settings_fit(", {"ds41::hold_tries("}) && behind(made, "ds41::hold_tries(", {"set_fast(", "set_mma(", "set_pick(", "ds41_rt->dense_fast=", "ds41_rt->sum_first=", "ds41_rt->bulk_now="}),
               "an Engine writes what another one uses before it has been let in");
        expect(behind(arm, "ds41::settings_fit(", {"rt.bulk_now = o", "bulk_->settings(o)"}), "a lab's arm changes a loaded Engine without asking what its settings stand on");
        Stands arm_of;
        arm_of.planes = arm_of.fast = arm_of.win.lab = true, arm_of.win.on = WIN_ALL;
        const auto fits = [&](int rows, bool tiles) {
            arm_of.bulk_rows = rows, arm_of.bulk_tiles = tiles;
            try { settings_fit(TRY_TILE_BY_KEY, 2048, arm_of); } catch (const std::exception&) { return false; }
            return true;
        };
        expect(fits(4096, true) && fits(2048, true) && !fits(1024, true) && !fits(4096, false), "an arm of a lab beside FNX_DS41_TILE_BY_KEY=2048");
    }
}

void expect_vision(bool ok, const std::string& message) {
    ++checks;
    if (!ok) failed(message);
}

void test_vision_windows() {
    const std::vector<int> prompt{1, 2, 3, 4, 5, IMAGE_CACHE_BIT, IMAGE_CACHE_BIT + 1,
                                  IMAGE_CACHE_BIT + 2, IMAGE_CACHE_BIT + 3, 6};
    for (int width : {fnx::MAXT, WIDE_PROMPT}) {
        const std::vector<size_t> starts{0, 5, 9};
        const std::vector<size_t> ends{5, 9, 10};
        for (size_t i = 0; i < starts.size(); ++i) {
            expect_vision(image_window_end(prompt, starts[i], width) == ends[i], "staged window crossed a picture boundary");
            expect_vision(std::string(router_bias(image_cell(prompt[starts[i]]))) ==
                       (i == 1 ? "exp_probs_b_vl.bias" : "exp_probs_b.bias"), "window chose the wrong router bias");
        }
    }
    expect_vision(vision_span_end(prompt, 0, prompt.size()) == 5 &&
           vision_span_end(prompt, 5, prompt.size()) == 9 &&
           vision_span_end(prompt, 9, prompt.size()) == 10 &&
           vision_span_end(prompt, 5, 7) == 7, "vision span crosses a picture or checkpoint boundary");
    const auto spans = [&](size_t stop_after) {
        std::vector<std::tuple<size_t, size_t, bool>> seen;
        read_vision_spans(prompt, [&](size_t start, size_t end, bool picture) {
            seen.emplace_back(start, end, picture);
            return seen.size() < stop_after;
        });
        return seen;
    };
    using Span = std::tuple<size_t, size_t, bool>;
    expect_vision(spans(4) == std::vector<Span>{{0, 5, false}, {5, 9, true}, {9, 10, false}} &&
                  spans(1) == std::vector<Span>{{0, 5, false}}, "prefill spans crossed pictures or a short read");
    int reads = 0, done = -1;
    const auto read = [&] { ++reads; return 3; };
    const auto progress = [&](int pos) { done = pos; };
    expect_vision(read_bulk_span(true, false, true, true, 10, progress, read) == 0 &&
                  read_bulk_span(false, false, false, false, 10, progress, read) == 0 &&
                  reads == 0 && done == -1, "bulk read took a picture or bypassed a normal window callback");
    expect_vision(read_bulk_span(false, false, false, true, 10, progress, read) == 3 && reads == 1 && done == 13,
                  "resumed bulk read did not report its committed rows with the span offset");
    expect_vision(read_bulk_span(true, true, true, false, 0, progress, read) == 3 && reads == 2 && done == 13,
                  "picture bulk did not select the opted-in path");
    BulkOption bulk;
    bulk.rows = 512, bulk.least = 32, bulk.skip = 1;
    const auto pictured = bulk_chunks(968, bulk, true);
    const auto text = bulk_chunks(968, bulk);
    expect_vision(pictured.size() == 2 && pictured[0].picture && pictured[1].picture &&
                  pictured[0].kept(NL - 1) == pictured[0].rows && pictured[1].kept(NL - 1) == pictured[1].rows &&
                  !text[0].picture && !text[0].kept(NL - 1), "picture bulk changed text shedding or shed picture rows");
    const float a[] = {1, 2, 3, 4}, b[] = {5, 6}, other[] = {7, 8};
    struct Picture { int cell, n; const float* rows; };
    std::vector<Picture> images{{4, 2, a}, {6, 1, b}};
    const auto fixed = snapshot_picture_rows({IMAGE_CACHE_BIT, IMAGE_CACHE_BIT + 1}, 5, 2, images);
    images = {{5, 1, other}, {6, 1, other}};
    expect_vision(fixed == std::vector<const float*>{a + 2, b} &&
                  fixed[0][0] == 3 && fixed[1][0] == 5, "picture bulk changed rows when another lane became current");
    struct Window { bool picture = false; } w;
    expect_vision(mark_picture_window(w, {IMAGE_CACHE_BIT, IMAGE_CACHE_BIT + 1}) == 2 && w.picture &&
                  mark_picture_window(w, {1, 2}) == 0 && !w.picture, "stage window lost its picture routing flag");
    // The host fixtures above run without cards. Check their wiring through
    // the actual stage launch and layer dispatch, including the second stage.
    const auto source = [](const char* name) {
        std::ifstream file(std::string(FNX_DIR) + "/src/" + name);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    const auto prefill = source("ds41_prefill.cu");
    const auto bulk_source = source("ds41_bulk.cu");
    const auto stages = source("engine_stages.cu");
    const auto engine = source("ds41_engine.cu");
    expect_vision(prefill.find("ds41::image_window_end(tokens, i, width)") != std::string::npos,
           "prefill bypasses the homogeneous window split");
    expect_vision(prefill.find("ds41::read_vision_spans(all,") != std::string::npos &&
           prefill.find("ds41::read_bulk_span(picture, picture && ds41::vision_bulk(), plain, bulk_resume,") != std::string::npos &&
           prefill.find("ds41::chained_windows(rt.prompt_pipeline && !picture,") != std::string::npos,
           "prefill must select bulk reads and chained windows by row type");
    expect_vision(prefill.find("snapshot_picture_rows(tokens, r.pos0, N, lanes_[size_t(cur_)].images)") != std::string::npos &&
                  bulk_source.find("router_bias(chunk.picture)") != std::string::npos &&
                  bulk_source.find("bl.engram >= 0 && !chunk.picture") != std::string::npos &&
                  bulk_source.find("pending && !use_engram") != std::string::npos &&
                  bulk_source.find("(!picture || draft_picture) && S.s.taps") != std::string::npos,
                  "picture bulk must keep its rows, bias, residual and DSpark policy");
    expect_vision(stages.find("throw Refused(\"ds41: pictures require a homogeneous prompt window\")") != std::string::npos,
           "a mixed window must refuse its request");
    expect_vision(stages.find("ds41::mark_picture_window(w, tokens)") != std::string::npos &&
           stages.find("ds41_layers(cards, T, w.kind != SW_VERIFY || w.by_rows, w.gi, {}, &links_, w.slot, w.picture)") != std::string::npos &&
           engine.find("ds41_layers(group,T,batched,table,dump,links,slot,picture)") != std::string::npos &&
           engine.find("ds41::Publish{},share,picture)") != std::string::npos &&
           engine.find("fweight(b,base+ds41::router_bias(picture))") != std::string::npos,
           "picture routing must reach the bias tensor through both stages");

    unsetenv("FNX_DS41_VISION_DRAFTS");
    expect_vision(seed_draft_window(false) && !seed_draft_window(true),
                  "picture seeding must be off by default");
    setenv("FNX_DS41_VISION_DRAFTS", "1", 1);
    expect_vision(seed_draft_window(false) && seed_draft_window(true),
                  "the draft switch must enable picture seeding without affecting text");
    unsetenv("FNX_DS41_VISION_DRAFTS");

    expect_vision(engine.find("const bool seed = ds41::seed_draft_window(picture);") != std::string::npos &&
                  engine.find("layer_attention(b,l,T,batched?b.lane_rows[table]:nullptr,pending,seed,share,picture)") != std::string::npos &&
                  engine.find("if(seed&&b.draft_seed){\n        seed_descriptors") != std::string::npos &&
                  engine.find("b.draft_seed->seed_from_trunk(T, b.draft_taps, b.draft_rows);") != std::string::npos &&
                  engine.find("if(seed&&b.draft_seed)b.draft_seed->join_seed();") != std::string::npos,
                  "the picture draft switch must reach the target taps, seed positions and stream join");
}

void test_vision_wire() {
    SharedFixture fixture;
    constexpr int width = 5;
    struct Image { int cell, n, nx, ny; const float* rows; };
    struct Request {
        std::vector<int> ids;
        std::vector<float> img_rows;
        struct { std::vector<Image> images; } hints;
    };
    const auto record = [](std::ofstream& out, int n, int nx, int ny, size_t cells, float value = 0) {
        const int32_t header[] = {0x31455653, n, nx, ny, width};
        out.write(reinterpret_cast<const char*>(header), sizeof header);
        const std::vector<float> rows(cells, value);
        out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
    };
    const auto attach = [&](Request& r, const std::vector<uint64_t>& keys = {}) {
        sfnx_wire::attach_images(r, fixture.path, keys, IMAGE_ID, width, IMAGE_CACHE_BIT, true);
    };
    const auto rejects = [&](int n, int nx, int ny, size_t cells, const char* message) {
        {
            std::ofstream out(fixture.path, std::ios::binary);
            record(out, n, nx, ny, cells);
        }
        Request r{std::vector<int>(n, IMAGE_ID), {}, {}};
        r.ids.push_back(10);
        try {
            attach(r);
            expect_vision(false, "invalid picture record passed: " + std::string(message));
        } catch (const std::exception& e) {
            expect_vision(std::string(e.what()).find(message) != std::string::npos, "wrong refusal for invalid picture record");
        }
    };
    rejects(3, 3, 1, 3 * width, "linear DeepSeek");
    rejects(1025, 1025, 1, 1025 * width, "linear DeepSeek");
    rejects(6, 3, 2, 6 * width, "linear DeepSeek");
    rejects(4, 4, 1, 4 * width - 1, "short embeddings file");
    {
        std::ofstream out(fixture.path, std::ios::binary);
        record(out, 4, 4, 1, 4 * width, 1.f);
        record(out, 7, 7, 1, 7 * width, 2.f);
    }
    const auto adjacent = [&] {
        Request r{std::vector<int>(11, IMAGE_ID), {}, {}};
        r.ids.insert(r.ids.begin(), 2);
        r.ids.push_back(10);
        return r;
    };
    auto r = adjacent(), changed = adjacent();
    attach(r, {9, 10});
    attach(changed, {9, 11});
    const auto& ims = r.hints.images;
    expect_vision(ims.size() == 2 && ims[0].cell == 1 && ims[0].n == 4 && ims[0].rows == r.img_rows.data() &&
           ims[1].cell == 5 && ims[1].n == 7 && ims[1].rows == r.img_rows.data() + 4 * width &&
           ims[0].rows[0] == 1.f && ims[1].rows[0] == 2.f, "adjacent picture records lost their boundaries or data");
    expect_vision(r.ids.front() == 2 && r.ids.back() == 10 &&
           std::all_of(r.ids.begin() + 1, r.ids.end() - 1, image_cell) &&
           std::equal(r.ids.begin(), r.ids.begin() + 5, changed.ids.begin()) && r.ids[5] != changed.ids[5],
           "picture cache IDs changed the wrong part of the prefix");
}

void test_vision_model() {
    SharedFixture fixture;
    const auto write = [&](int missing, bool marker) {
        std::ofstream out(fixture.path, std::ios::binary);
        const auto put = [&](auto val) { out.write(reinterpret_cast<const char*>(&val), sizeof val); };
        const auto str = [&](const std::string& val) { put(uint64_t(val.size())); out << val; };
        put(uint32_t{0x46554747});
        put(uint32_t{3});
        put(uint64_t(NL - (missing >= 0)));
        put(uint64_t{1});
        str("tokenizer.ggml.tokens");
        put(uint32_t{9});
        put(uint32_t{8});
        put(uint64_t{VOCAB});
        for (int id = 0; id < VOCAB; ++id) str(marker && id == IMAGE_ID ? "<｜deepseek_image｜>" : "");
        size_t offset = 0;
        for (int l = 0; l < NL; ++l) {
            if (l == missing) continue;
            str("blk." + std::to_string(l) + ".exp_probs_b_vl.bias");
            put(uint32_t{1});
            put(uint64_t{NEXP});
            put(uint32_t{fnx::T_F32});
            put(uint64_t(offset));
            offset += NEXP * sizeof(float);
        }
        while (out && size_t(out.tellp()) % 32) out.put(0);
        const std::vector<char> data(offset);
        out.write(data.data(), data.size());
    };
    write(-1, true);
    check_vision_model(fnx::Gguf(fixture.path));
    for (const auto& [missing, marker, message] :
         std::vector<std::tuple<int, bool, std::string>>{{NL - 1, true, "blk.39.exp_probs_b_vl.bias"},
                                                        {-1, false, "tokenizer ID 129264"}}) {
        write(missing, marker);
        try {
            check_vision_model(fnx::Gguf(fixture.path));
            expect_vision(false, "vision accepted a GGUF missing " + message);
        } catch (const std::exception& e) {
            expect_vision(std::string(e.what()).find(message) != std::string::npos, "vision refused GGUF for the wrong reason");
        }
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--engram") {
            const auto core = read_layout(DIR + "unsloth-UD-Q4_K_XL.txt");
            const auto donor = read_layout(DIR + "maya-engram-Q6_K.txt");
            ds41_engram_test::all_codes();
            ds41_engram_test::rows(core);
            ds41_engram_test::vtq_source(DIR, random_mapping);
            test_engram_readers(plan(core, &donor, nullptr, stages_for(6, L0_DEFAULT)));
            if (!fails) std::printf("ds41_contract_test: Engram ok (65536 FP8 code pairs and %d donor checks)\n", checks);
            return fails != 0;
        }
        check_vtq_units();
        check_vtq_layout(DIR);
        checks += 2;
        test_vision_windows();
        test_vision_wire();
        test_vision_model();
        test_score_args();
        test_tries();
        test_short_jobs_read_mxfp4();
        test_settings_fit();
        test_frozen_routes();
        const Layout us = read_layout(DIR + "unsloth-UD-Q4_K_XL.txt");
        const Layout me = read_layout(DIR + "maya-engram-Q6_K.txt");
        const Layout ds = read_layout(DIR + "dspark-BF16.txt");
        shard8 = read_layout(DIR + "unsloth-UD-Q4_K_XL-shard8.txt");
        const auto one = stages_for(4, 0), two = stages_for(6, L0_DEFAULT);
        // what the main set lacks: shard 8 of 9 holds the one tensor shards 1-7 and 9 do not, the Engram table
        ++checks;
        if (shard8.tensors.size() != 1 || !shard8.tensors.count(TABLE_ALL) || shard8.tensors.at(TABLE_ALL).type != T_Q8_0 ||
            shard8.files.size() != 1 || shard8.files[0].no != 7 || shard8.files[0].count != 9 || shard8.files[0].tensors != 1043 ||
            us.tensors.size() + 1 != 1043 || us.tensors.count(TABLE_ALL))
            failed("shard 8's layout: the Engram table alone, the one tensor the main set lacks");

        // the three files, on four cards and on four plus two; DSpark is optional
        const Plan p4 = passes("the three files on 4 cards", us, &me, &ds, one);
        const Plan p6 = passes("the three files on 4+2 cards", us, &me, &ds, two);
        ds41_engram_test::all_codes();
        ds41_engram_test::rows(us);
        ds41_engram_test::vtq_source(DIR, random_mapping);
        test_engram_readers(p6);
        test_routed_tiles();
        test_index_warp();
        test_index_prefix();
        test_score_grid();
        test_prompt_width();
        test_prompt_pipeline();
        test_attn_tree();
        test_paired_server();
        test_admission_progress();
        test_admit_overlap();
        test_window_option();
        test_asking_card();
        test_request_diff();
        test_faulted_engine();
        script_settings();
        if (fnx::NCARD == 8) test_eight(us, me, ds);
        else test_device_staging(fnx::NCARD == 4 ? p4 : p6, us);
        test_draft_placement(p6, us, plan(us, &me, nullptr, two));
        test_shared_load(p4, p6);
        test_other_types();
        test_q2(us, me, ds, L0_DEFAULT, fnx::NCARD == 8 ? example_eight_cards() : std::vector<Card>{});
        if (fnx::NCARD == 8) {   // as eight cards are served: two of 32 GB and two of 16 on either node
            std::vector<Card> box;
            for (int k = 0; k < 8; ++k) box.push_back({k, k / 4, size_t(k % 4 < 2 ? 32 : 16) << 30});
            test_q2(us, me, ds, 20, box);
        }
        passes("without DSpark on 4 cards", us, &me, nullptr, one);
        passes("without DSpark on 4+2 cards", us, &me, nullptr, two);
        for (int l0 = 1; l0 < NL; ++l0) passes("4+2 cards from layer " + std::to_string(l0), us, &me, &ds, stages_for(6, l0));
        // Unsloth's whole set (shard 8's table in it) alone, and shard 8 given as the Engram file
        Layout full = us;
        add_shard8(full);
        passes("Unsloth's whole set", full, nullptr, &ds, two);
        passes("shard 8 as the Engram file", us, &shard8, &ds, two);

        // the plan as the map has it: Maya's per-layer Q6_K tables; S0's FF blocks 26/26/10/10 by room (its 32 GB cards
        // hold more of each expert), S1's 36/36; the head's rows on S1's two cards, half each; what S1 takes from S0
        if (p6.engram.from != Role::ENGRAM || !p6.engram.per_layer || p6.engram.type != T_Q6_K || p6.engram.rows[0] != 384006168 ||
            p6.engram.rows[1] != 384016682)
            failed("the Engram table: Maya's per-layer Q6_K tables");
        const int want_fb[6] = {26, 26, 10, 10, 36, 36};
        for (size_t k = 0; k < p6.cards.size() && k < 6; ++k)
            if (p6.cards[k].fb1 - p6.cards[k].fb0 != want_fb[k] || p6.cards[k].g1 - p6.cards[k].g0 != (k < 4 ? 2 : 4))
                failed("4+2 cards: card " + std::to_string(k) + " has " + std::to_string(p6.cards[k].fb1 - p6.cards[k].fb0) + " FF blocks");
        if (p6.stages.size() == 2 && (p6.stages[1].rows_from != std::vector<int>{20} || p6.stages[1].picks_from != std::vector<int>{24} ||
                                      !p6.stages[1].candidates || p6.cards[4].v1 != VOCAB / 2))
            failed("4+2 cards from layer 27: what crosses the stages");
        const Plan p28 = plan(us, &me, &ds, stages_for(6, 28));
        if (!p28.stages[1].picks_from.empty() || p28.stages[1].rows_from != std::vector<int>{20}) failed("from layer 28: no picks cross");
        // the weights a card holds, against the dumps' sums (map §6.6): S0's 32 GB cards 1.84 GB of dense weights and the
        // Engram projections, S1's 1.35 GB and the head's half (0.35); an expert's slice 18.8 MB x blocks / 72
        if (p6.cards.size() == 6) {
            auto near = [](size_t b, double gb) { return std::abs((double) b / 1e9 - gb) < 0.05 * gb; };
            if (!near(p6.cards[0].dense(), 1.84 + 0.33) || !near(p6.cards[4].dense(), 1.35 + 0.35) || p6.cards[4].expert != 9400320 ||
                p6.cards[0].expert != 6789120)
                failed("4+2 cards: card bytes " + std::to_string(p6.cards[0].dense()) + ", " + std::to_string(p6.cards[4].dense()) + ", " +
                       std::to_string(p6.cards[0].expert) + ", " + std::to_string(p6.cards[4].expert));
        }
        if (p4.cards.size() == 4 && (p4.cards[0].fb1 - p4.cards[0].fb0 <= p4.cards[2].fb1 - p4.cards[2].fb0 || p4.cards[3].v1 != VOCAB))
            failed("4 cards: the 32 GB cards' FF share, or the head over all four");
        if (p6.clamp_exp.size() != (size_t) NL || p6.clamp_exp[0] != 10.0f || p6.eg_vocab.size() != 48 || p6.eg_off.size() != 48 ||
            p6.eg_off[24] != 384006168 || p6.eps != 1e-20f || p6.crope_base != 160000 || p6.dspark_experts == 0)
            failed("the plan's constants");

        // broken one way at a time
        auto broken = [&](const std::string& name, const std::function<void(Layout&, Layout&, Layout&)>& f, const std::string& msg,
                          std::vector<StageSpec> st = {}) {
            Layout m = us, e = me, d = ds;
            f(m, e, d);
            refused(name, m, &e, &d, st.empty() ? stages_for(6, L0_DEFAULT) : st, msg);
        };
        broken("a Q4_K expert tensor", [](Layout& m, Layout&, Layout&) { m.tensors["blk.4.ffn_up_exps.weight"].type = T_Q4_K; },
               "main: blk.4.ffn_up_exps.weight is Q4_K, want MXFP4");
        broken("no compressor gate at layer 8", [](Layout& m, Layout&, Layout&) { m.tensors.erase("blk.8.attn_compressor_gate.weight"); },
               "main: no tensor blk.8.attn_compressor_gate.weight");
        broken("a compressor where none runs", [](Layout& m, Layout&, Layout&) { m.tensors["blk.3.attn_compressor_kv.weight"] = {T_Q8_0, {5120, 512, 1, 1}}; },
               "main: tensor blk.3.attn_compressor_kv.weight (Q8_0 [5120, 512]) is not one the engine knows");
        broken("a key the engine does not read", [](Layout& m, Layout&, Layout&) {
                   m.keys.insert("deepseek41.attention.logit_softcapping");
                   m.floats["deepseek41.attention.logit_softcapping"] = 30;
               }, "deepseek41.attention.logit_softcapping: a key the engine does not read");
        broken("K/V sources moved", [](Layout& m, Layout&, Layout&) { m.arrays["deepseek41.attention.kv_source_layers"][2] = 15; },
               "deepseek41.attention.kv_source_layers = [2, 8, 15, 20], want [2, 8, 14, 20]");
        broken("eight experts a token", [](Layout& m, Layout&, Layout&) { m.ints["deepseek41.expert_used_count"] = 8; },
               "deepseek41.expert_used_count = 8, want 6");
        broken("compress_ratios of 40 values", [](Layout& m, Layout&, Layout&) { m.arrays["deepseek41.attention.compress_ratios"].resize(40); },
               "deepseek41.attention.compress_ratios: 40 values, want 43");
        broken("a token_map id past the compressed ids", [](Layout& m, Layout&, Layout&) { m.sums["deepseek41.engram.token_map"].max = 99092; },
               "deepseek41.engram.token_map: ids 0 to 99092, want them in 0 to 99091");
        broken("a token_map that skips ids", [](Layout& m, Layout&, Layout&) { m.sums["deepseek41.engram.token_map"].distinct = 99000; },
               "deepseek41.engram.token_map: 99000 distinct ids, want every one of the 99092");
        broken("a DSpark of other target layers", [](Layout&, Layout&, Layout& d) { d.arrays["dflash.target_layers"] = {36, 37, 38}; },
               "DSpark: dflash.target_layers = [36, 37, 38], the main GGUF's dspark.target_layers [37, 38, 39]");
        broken("a DSpark of another tokenizer", [](Layout&, Layout&, Layout& d) { d.sums["tokenizer.ggml.tokens"].hash ^= 1; },
               "DSpark: tokenizer.ggml.tokens are not the main GGUF's");
        broken("a DSpark of another filler token", [](Layout&, Layout&, Layout& d) { d.ints["tokenizer.ggml.mask_token_id"] = 128798; },
               "DSpark: tokenizer.ggml.mask_token_id = 128798, the main GGUF's deepseek41.dspark.noise_token_id 128799");
        broken("a DSpark of other blocks", [](Layout&, Layout&, Layout& d) { d.ints["dflash.block_size"] = 4; },
               "DSpark: dflash.block_size = 4, the main GGUF's deepseek41.dspark.block_size 5");
        broken("a DSpark without its confidence head", [](Layout&, Layout&, Layout& d) { d.tensors.erase("conf_proj.weight"); },
               "DSpark: no tensor conf_proj.weight");
        broken("a DSpark of another architecture", [](Layout&, Layout&, Layout& d) { d.strs["general.architecture"] = "deepseek41"; },
               "DSpark: general.architecture is 'deepseek41', want 'dflash'");
        // ds41 WP11: every dflash.* key pinned to the draft forward's value (even where the main GGUF says the same), its
        // tensors' types and shapes, the trunk's tokenizer
        {
            using LF = std::function<void(Layout&, Layout&, Layout&)>;
            auto dk = [](const char* k, int64_t v) -> LF { return [k, v](Layout&, Layout&, Layout& d) { d.ints[std::string("dflash.") + k] = v; }; };
            auto dkm = [](const char* k, int64_t v) -> LF {   // the main GGUF's dspark.* constant changed alike: only the pin names it
                return [k, v](Layout& m, Layout&, Layout& d) {
                    d.ints[std::string("dflash.") + k] = v;
                    m.ints[std::string("deepseek41.dspark.") + k] = v;
                };
            };
            broken("a DSpark key the engine does not read", [](Layout&, Layout&, Layout& d) {
                       d.keys.insert("dflash.attention.logit_softcapping");
                       d.floats["dflash.attention.logit_softcapping"] = 30;
                   }, "DSpark: dflash.attention.logit_softcapping: a key the engine does not read");
            broken("a DSpark of four blocks", dk("block_count", 4), "DSpark: dflash.block_count = 4, want 3");
            broken("a DSpark of 64 experts", dk("expert_count", 64), "DSpark: dflash.expert_count = 64, want 128");
            broken("a DSpark of top-4 experts", dk("expert_used_count", 4), "DSpark: dflash.expert_used_count = 4, want 3");
            broken("a DSpark of 64 experts, the main GGUF's too", dkm("expert_count", 64), "DSpark: dflash.expert_count = 64, want 128");
            broken("a DSpark of blocks of 6, the main GGUF's too", dkm("block_size", 6), "DSpark: dflash.block_size = 6, want 5");
            broken("a DSpark of two shared experts", dk("expert_shared_count", 2), "DSpark: dflash.expert_shared_count = 2, want 1");
            broken("a DSpark of another window", dk("attention.sliding_window", 256), "DSpark: dflash.attention.sliding_window = 256, want 128");
            broken("a DSpark of another q LoRA", dk("attention.q_lora_rank", 1024), "DSpark: dflash.attention.q_lora_rank = 1024, want 1280");
            broken("a DSpark of two streams", dk("hyper_connection.count", 2), "DSpark: dflash.hyper_connection.count = 2, want 4");
            broken("a DSpark of two passes", dk("hyper_connection.single_pass", 0), "DSpark: dflash.hyper_connection.single_pass = 0, want 1");
            broken("a DSpark not sampled from its anchor", dk("sample_from_anchor", 0), "DSpark: dflash.sample_from_anchor = 0, want 1");
            broken("a DSpark without its confidence key", dk("has_confidence_head", 0), "DSpark: dflash.has_confidence_head = 0, want 1");
            broken("a DSpark of sigmoid scores", dk("expert_gating_func", 2), "DSpark: dflash.expert_gating_func = 2, want 4");
            broken("a DSpark of compressed blocks", [](Layout&, Layout&, Layout& d) { d.arrays["dflash.attention.compress_ratios"] = {0, 0, 2}; },
                   "DSpark: dflash.attention.compress_ratios = [0, 0, 2], want [0, 0, 0]");
            broken("a DSpark of YaRN's theta", [](Layout&, Layout&, Layout& d) { d.floats["dflash.rope.freq_base"] = 160000; },
                   "DSpark: dflash.rope.freq_base = 160000, want 10000");
            broken("a DSpark of another expert scale", [](Layout&, Layout&, Layout& d) { d.floats["dflash.expert_weights_scale"] = 2.5; },
                   "DSpark: dflash.expert_weights_scale = 2.5, want 1.5");
            broken("a DSpark of other target layers, the main GGUF's too", [](Layout& m, Layout&, Layout& d) {
                       d.arrays["dflash.target_layers"] = {36, 37, 38};
                       m.arrays["deepseek41.dspark.target_layers"] = {36, 37, 38};
                   }, "DSpark: dflash.target_layers = [36, 37, 38], want [37, 38, 39]");
            broken("a DSpark without its noise token", [](Layout&, Layout&, Layout& d) { d.ints.erase("tokenizer.ggml.mask_token_id"); },
                   "DSpark: tokenizer.ggml.mask_token_id: missing (want the integer 128799");
            broken("a DSpark clamp short", [](Layout&, Layout&, Layout& d) { d.float_arrays["dflash.swiglu_clamp_exp"].pop_back(); },
                   "DSpark: dflash.swiglu_clamp_exp: 2 values, want one a block (3");
            broken("a DSpark of another end token", [](Layout&, Layout&, Layout& d) { d.ints["tokenizer.ggml.eos_token_id"] = 2; },
                   "DSpark: tokenizer.ggml.eos_token_id = 2, the main GGUF's tokenizer.ggml.eos_token_id 1");
            broken("a DSpark of another pre-tokenizer", [](Layout&, Layout&, Layout& d) { d.strs["tokenizer.ggml.pre"] = "deepseek-v3"; },
                   "DSpark: tokenizer.ggml.pre is 'deepseek-v3', the main GGUF's 'joyai-llm'");
            broken("a DSpark of a shorter vocabulary", [](Layout&, Layout&, Layout& d) { d.sums["tokenizer.ggml.tokens"].n = 129024; },
                   "DSpark: tokenizer.ggml.tokens: 129024 tokens, want the vocabulary's 129280");
            broken("a DSpark Markov head of rank 128", [](Layout&, Layout&, Layout& d) { d.tensors["markov_w1.weight"].ne[0] = 128; },
                   "DSpark: markov_w1.weight is [128, 129280], want [256, 129280]");
            broken("a DSpark Markov head in Q8_0", [](Layout&, Layout&, Layout& d) { d.tensors["markov_w2.weight"].type = T_Q8_0; },
                   "DSpark: markov_w2.weight is Q8_0, want BF16");
            broken("a DSpark of Q8_0 experts", [](Layout&, Layout&, Layout& d) { d.tensors["blk.1.ffn_gate_exps.weight"].type = T_Q8_0; },
                   "DSpark: blk.1.ffn_gate_exps.weight is Q8_0, want MXFP4");
            broken("a DSpark router of 64 experts", [](Layout&, Layout&, Layout& d) { d.tensors["blk.2.ffn_gate_inp.weight"].ne[1] = 64; },
                   "DSpark: blk.2.ffn_gate_inp.weight is [5120, 64], want [5120, 128]");
            broken("a DSpark of 384 experts' tensors", [](Layout&, Layout&, Layout& d) { d.tensors["blk.0.ffn_down_exps.weight"].ne[2] = 384; },
                   "DSpark: blk.0.ffn_down_exps.weight is [2304, 5120, 384], want [2304, 5120, 128]");
            broken("a DSpark fed four layers", [](Layout&, Layout&, Layout& d) { d.tensors["fc.weight"].ne[0] = 20480; },
                   "DSpark: fc.weight is [20480, 5120], want [15360, 5120]");
            broken("a DSpark confidence head without the Markov part", [](Layout&, Layout&, Layout& d) { d.tensors["conf_proj.weight"].ne[0] = 5120; },
                   "DSpark: conf_proj.weight is [5120], want [5376]");
            broken("a DSpark confidence head in BF16", [](Layout&, Layout&, Layout& d) { d.tensors["conf_proj.weight"].type = fnx::T_BF16; },
                   "DSpark: conf_proj.weight is BF16, want F32");
            broken("a DSpark block with a compressor", [](Layout&, Layout&, Layout& d) { d.tensors["blk.0.attn_compressor_kv.weight"] = {fnx::T_BF16, {5120, 512, 1, 1}}; },
                   "DSpark: tensor blk.0.attn_compressor_kv.weight (BF16 [5120, 512]) is not one the engine knows");
            broken("a DSpark of a fourth block's tensor", [](Layout&, Layout&, Layout& d) { d.tensors["blk.3.attn_norm.weight"] = {fnx::T_F32, {5120, 1, 1, 1}}; },
                   "DSpark: tensor blk.3.attn_norm.weight (F32 [5120]) is not one the engine knows");
            broken("a DSpark without fc", [](Layout&, Layout&, Layout& d) { d.tensors.erase("fc.weight"); }, "DSpark: no tensor fc.weight");
            broken("a DSpark without its draft norm", [](Layout&, Layout&, Layout& d) { d.tensors.erase("output_norm.weight"); },
                   "DSpark: no tensor output_norm.weight");
        }
        if (p6.ds_clamp_exp != std::vector<float>{10, 10, 10} || p6.ds_clamp_shexp != std::vector<float>{10, 10, 10})
            failed("DSpark's SwiGLU clamps in the plan");
        broken("shard 8 and the Engram file both", [](Layout& m, Layout&, Layout&) { add_shard8(m); },
               "the Engram table comes from both the main set (per_layer_token_embd.weight) and the Engram file");
        broken("5 cards", [](Layout&, Layout&, Layout&) {}, "FNX_NCARD=5", {{5, 0}});
        broken("4+3 cards", [](Layout&, Layout&, Layout&) {}, "FNX_NCARD=7", {{4, 0}, {3, 27}});
        broken("a second stage from layer 40", [](Layout&, Layout&, Layout&) {}, "stage 2 has 2 cards from layer 40", {{4, 0}, {2, 40}});
        broken("node1's two cards first", [](Layout&, Layout&, Layout&) {}, "stage 1 has 2 cards from layer 0", {{2, 0}, {4, 27}});
        broken("Engram rows of another model", [](Layout&, Layout& e, Layout&) { e.tensors["blk.14.engram_embd.weight"].ne[1] = 384016681; },
               "Engram file: blk.14.engram_embd.weight has 384016681 rows, the main GGUF's heads of layer 14 span 384016682");
        broken("an Engram table the host cannot dequantize", [](Layout&, Layout& e, Layout&) { e.tensors["blk.1.engram_embd.weight"].type = T_IQ4_NL; },
               "Engram file: blk.1.engram_embd.weight is IQ4_NL, want Q6_K or Q8_0");
        broken("Engram tables of two formats", [](Layout&, Layout& e, Layout&) { e.tensors["blk.14.engram_embd.weight"].type = T_Q8_0; },
               "Engram file: blk.1.engram_embd.weight is Q6_K, blk.14.engram_embd.weight Q8_0: the host reads both tables' rows in one format");
        broken("an Engram file with other weights", [](Layout&, Layout& e, Layout&) { e.tensors["blk.3.ffn_up_exps.weight"] = {T_MXFP4, {5120, 2304, 384, 1}}; },
               "Engram file: tensor blk.3.ffn_up_exps.weight (MXFP4 [5120, 2304, 384]) is not an Engram table");
        broken("a table in the main set and the Engram file", [](Layout& m, Layout& e, Layout&) { m.tensors["blk.1.engram_embd.weight"] = e.tensors["blk.1.engram_embd.weight"]; },
               "tensor blk.1.engram_embd.weight is in both the main set and the Engram file");
        broken("Engram head sizes not the official primes", [](Layout& m, Layout&, Layout&) { m.arrays["deepseek41.ple.head_vocab_sizes"][5] += 1; },
               "deepseek41.ple.head_vocab_sizes = [16000057, 16000079, 16000081, 16000097, 16000121, 16000130,");
        broken("Engram heads offset per layer", [](Layout& m, Layout&, Layout&) {
                   auto& o = m.arrays["deepseek41.ple.head_offsets"];
                   for (size_t i = 24; i < o.size(); ++i) o[i] -= 384006168;
               }, "deepseek41.ple.head_offsets[24] = 0, want 384006168");
        broken("other hash multipliers", [](Layout& m, Layout&, Layout&) { m.arrays["deepseek41.ple.layer_multipliers"][7] += 2; },
               "deepseek41.ple.layer_multipliers = [");
        broken("the tokenizer's pad as Engram's", [](Layout& m, Layout&, Layout&) { m.ints["deepseek41.engram.pad_token_id"] = 1; },
               "deepseek41.engram.pad_token_id = 1, want 2");
        broken("hash-routed layers", [](Layout& m, Layout&, Layout&) { m.ints["deepseek41.hash_layer_count"] = 3; },
               "deepseek41.hash_layer_count = 3, want 0");
        broken("sigmoid scores", [](Layout& m, Layout&, Layout&) { m.ints["deepseek41.expert_gating_func"] = 2; },
               "deepseek41.expert_gating_func = 2, want 4");
        broken("another YaRN", [](Layout& m, Layout&, Layout&) { m.floats["deepseek41.rope.scaling.factor"] = 8; },
               "deepseek41.rope.scaling.factor = 8, want 16");
        broken("a clamp short", [](Layout& m, Layout&, Layout&) { m.float_arrays["deepseek41.swiglu_clamp_exp"].pop_back(); },
               "deepseek41.swiglu_clamp_exp: 39 values, want one a block (40");
        broken("a clamp of 0", [](Layout& m, Layout&, Layout&) { m.float_arrays["deepseek41.swiglu_clamp_shexp"][9] = 0; },
               "deepseek41.swiglu_clamp_shexp[9] = 0, want a positive clamp");
        broken("a compressor of another ratio", [](Layout& m, Layout&, Layout&) { m.arrays["deepseek41.attention.compress_ratios"][20] = 4; },
               "deepseek41.attention.compress_ratios = [0, 0, 2,");
        broken("another architecture", [](Layout& m, Layout&, Layout&) { m.strs["general.architecture"] = "deepseek4"; },
               "general.architecture is 'deepseek4', want 'deepseek41'");
        broken("a router in Q8_0", [](Layout& m, Layout&, Layout&) { m.tensors["blk.30.ffn_gate_inp.weight"].type = T_Q8_0; },
               "main: blk.30.ffn_gate_inp.weight is Q8_0, want F32");
        broken("an output head of another vocabulary", [](Layout& m, Layout&, Layout&) { m.tensors["output.weight"].ne[1] = 129024; },
               "main: output.weight is [5120, 129024], want [5120, 129280]");
        broken("shard 2 absent too", [](Layout& m, Layout&, Layout&) {
                   for (int l = 0; l < 7; ++l)
                       for (const char* t : {"ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"}) m.tensors.erase("blk." + std::to_string(l) + "." + t + ".weight");
                   m.tensors["blk.6.ffn_up_exps.weight"] = {T_MXFP4, {5120, 2304, 384, 1}};   // shard 3's
                   m.files.erase(m.files.begin() + 1);
               }, "main: shard 2 and 8 of 9 absent (21 tensors): only the Engram table");
        broken("the metadata shard not first", [](Layout& m, Layout&, Layout&) { std::swap(m.files[0], m.files[1]); },
               "main: the first file is shard 2 of 9: shard 1, which holds the metadata, comes first");
        broken("a shard given twice", [](Layout& m, Layout&, Layout&) { m.files[2] = m.files[1]; },
               "main: shard 2 of 9 given twice");
        broken("a layout without its files", [](Layout& m, Layout&, Layout&) { m.files.clear(); },
               "main: the layout lists no files");
        broken("no tokenizer hash", [](Layout& m, Layout&, Layout&) { m.sums.erase("tokenizer.ggml.tokens"); },
               "tokenizer.ggml.tokens: no length and hash");
        refused("the main set alone", us, nullptr, &ds, stages_for(6, L0_DEFAULT),
                "main: shard 8 of 9 absent (1 tensor) and no Engram file: only the Engram table may come from another file");
        refused("the main set alone, no table", us, nullptr, nullptr, stages_for(4, 0), "no Engram table: the main set lacks per_layer_token_embd.weight");
        {
            Layout bad = full;
            bad.tensors.erase("blk.5.ffn_up_exps.weight");
            refused("the whole set short a tensor", bad, nullptr, nullptr, stages_for(4, 0), "main: no tensor blk.5.ffn_up_exps.weight");
        }

        // the layout reader: a value cut short, past its range or followed by text, and a key or tensor twice, are refused
        for (const char* text : {"kv a floats 1.0 x", "kv a floats 1e999", "kv a ihash 3 0 2 3 zz", "kv a ihash 3 0 2 3 0123456789abcdef9",
                                 "kv a shash 3", "f 0 9 1043", "f 0 9 1043 1 2", "t x Q8_0 1 2\nt x Q8_0 1 2", "kv a int 1\nkv a int 2"}) {
            const std::string f = std::string(FNX_DIR) + "/bin/ds41_layout_bad.txt";
            std::FILE* o = std::fopen(f.c_str(), "w");
            if (!o) throw std::runtime_error("cannot write " + f);
            std::fprintf(o, "%s\n", text);
            std::fclose(o);
            try {
                read_layout(f);
                failed(std::string("layout text read: ") + text);
            } catch (const std::runtime_error&) {
            }
            ++checks;
        }
    } catch (const std::exception& e) {
        failed(std::string("threw: ") + e.what());
    }
    if (fails) {
        std::printf("ds41_contract_test: %d failed\n", fails);
        return 1;
    }
    std::printf("ds41_contract_test: ok (%d checks)\n", checks);
    return 0;
}
