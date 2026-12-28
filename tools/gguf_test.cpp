// Host-only test of the GGUF reader's header checks: writes tiny GGUF files, one valid and several malformed, and
// expects the valid one to load and each malformed one to be refused with a message naming the tensor; and the rotary
// scaling a model's keys come to (model_rope), each llama.cpp reading of them followed or refused; and ds41's file
// sets: float arrays kept, files given one by one with each one's split keys, a tensor in two files refused, the
// shards of a set on the disk found; and which hyper-connection matrices FNX_HC_SHARE cannot take (hc_not_q8).
// make bin/gguf_test && bin/gguf_test [DIR [MODEL.gguf ...]]   (DIR for the files, default /tmp; each MODEL, a real
// model's first shard, must load too, with a rotary sFNX follows: only its headers are read)
#include "../src/gguf.hpp"
#include "../src/hc_gguf.hpp"
#include "../src/ple_io.hpp"
#include "../src/rope_gguf.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// metadata entries as GGUF lays them out: a string, a uint32 and a float32 key (types 8, 4 and 6)
struct Kv {
    std::vector<uint8_t> b;
    uint64_t n = 0;
    void put(const void* p, size_t len) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + len); }
    void key(const std::string& k, uint32_t type) {
        const uint64_t len = k.size();
        put(&len, 8);
        put(k.data(), k.size());
        put(&type, 4);
        ++n;
    }
    void str(const std::string& k, const std::string& v) {
        key(k, 8);
        const uint64_t len = v.size();
        put(&len, 8);
        put(v.data(), v.size());
    }
    void u32(const std::string& k, uint32_t v) { key(k, 4); put(&v, 4); }
    void f32(const std::string& k, float v) { key(k, 6); put(&v, 4); }
    void u16(const std::string& k, uint16_t v) { key(k, 2); put(&v, 2); }
    // an array of n elements of element type et, each es bytes from p
    void arr(const std::string& k, uint32_t et, const void* p, uint64_t n, size_t es) {
        key(k, 9);
        put(&et, 4);
        put(&n, 8);
        put(p, n * es);
    }
};

std::vector<uint8_t> make_header(uint64_t tensors, const Kv& kv) {
    Kv header;
    const uint32_t magic = 0x46554747u, version = 3;
    header.put(&magic, sizeof magic);
    header.put(&version, sizeof version);
    header.put(&tensors, sizeof tensors);
    header.put(&kv.n, sizeof kv.n);
    if (!kv.b.empty()) header.put(kv.b.data(), kv.b.size());
    return header.b;
}

// One F32 tensor ("w" unless named, F32 unless of another type) with the given dimensions and data section.
std::vector<uint8_t> make(uint32_t n_dims, const std::vector<uint64_t>& ne, uint64_t data_bytes, uint64_t offset = 0, const Kv& kv = {},
                          const std::string& name = "w", uint32_t type = 0) {
    auto b = make_header(1, kv);
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto u32 = [&](uint32_t v) { put(&v, 4); };
    auto u64 = [&](uint64_t v) { put(&v, 8); };
    u64(name.size());
    put(name.data(), name.size());
    u32(n_dims);
    for (uint64_t v : ne) u64(v);
    u32(type);          // 0: F32
    u64(offset);
    while (b.size() % 32) b.push_back(0);
    b.resize(b.size() + data_bytes, 0);
    return b;
}

std::string write(const std::string& dir, const std::string& tag, const std::vector<uint8_t>& b) {
    const std::string path = dir + "/fnx_gguf_test_" + tag + ".gguf";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(b.data(), 1, b.size(), f) != b.size() || std::fclose(f) != 0)
        throw std::runtime_error("cannot write " + path);
    return path;
}

int failures = 0;

void expect_refused(const std::string& dir, const std::string& tag, const std::vector<uint8_t>& b, const char* want) {
    const std::string path = write(dir, tag, b);
    try {
        fnx::Gguf g(path);
        std::printf("FAIL %s: loaded\n", tag.c_str());
        ++failures;
    } catch (const std::runtime_error& e) {
        const bool ok = std::strstr(e.what(), "tensor w") && std::strstr(e.what(), want);
        std::printf("%s %s: %s\n", ok ? "ok  " : "FAIL", tag.c_str(), e.what());
        failures += !ok;
    }
    std::remove(path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/tmp";

    {
        // Legacy GGUF allows this unaligned tensor offset inside the aligned data section.
        const std::string path = write(dir, "valid", make(2, {8, 3}, 3 + 8 * 3 * 4, 3));
        try {
            fnx::Gguf g(path);
            const fnx::Tensor& t = g.t("w");
            const bool ok = t.n_dims == 2 && t.ne[0] == 8 && t.ne[1] == 3 && t.ne[2] == 1 && t.ne[3] == 1 &&
                            t.nbytes == 96 && t.row_bytes() == 32 && t.offset % 32 == 3;
            std::printf("%s valid: n_dims %d, ne %lld x %lld, %zu bytes\n", ok ? "ok  " : "FAIL", t.n_dims,
                        (long long) t.ne[0], (long long) t.ne[1], t.nbytes);
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL valid: %s\n", e.what());
            ++failures;
        }
        std::remove(path.c_str());
    }

    {
        constexpr auto type = fnx::T_VTQ_T2P5;
        const auto path = write(dir, "vtq", make(3, {256, 3, 2}, 64 + 504, 64, {}, "w", type));
        {
            const fnx::Gguf g(path);
            const auto& t = g.t("w");
            const bool ok = t.type == type && t.nbytes == 504 && t.row_bytes() == 84 &&
                            t.ne[2] == 2 && t.nbytes / t.ne[2] == 252;
            std::printf("%s VTQ_T2P5 bytes and contiguous expert stride\n", ok ? "ok  " : "FAIL");
            failures += !ok;
        }
        std::remove(path.c_str());
        expect_refused(dir, "vtq_row_width", make(3, {64, 3, 2}, 252, 0, {}, "w", type), "whole 128-value rows");
        expect_refused(dir, "vtq_truncated", make(3, {256, 3, 2}, 503, 0, {}, "w", type), "runs past the end");
        expect_refused(dir, "vtq_alignment", make(3, {256, 3, 2}, 507, 3, {}, "w", type), "unaligned offset");
        expect_refused(dir, "vtq_offset", make(3, {256, 3, 2}, 504, UINT64_MAX - 31, {}, "w", type), "runs past the end");
        for (uint32_t id : {64, 66, 67, 68, 69}) {
            const auto other = write(dir, "vtq_unsupported", make(2, {128, 1}, 82, 0, {}, "w", id));
            try {
                const fnx::Gguf bad(other);
                ++failures;
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find(fnx::type_name(id)) == std::string::npos) ++failures;
            }
            std::remove(other.c_str());
        }
    }

    {   // FNX_HC_SHARE: a hyper-connection matrix of a layer or the head that is not Q8_0 is named; Q8_0 ones, the draft layer's, and what both reads take are not
        struct Case {
            const char* name;
            uint32_t type;
            bool named;
        };
        const Case cases[] = {
            {"blk.0.hc_attn_down.weight", fnx::T_Q8_0, false}, {"blk.0.hc_attn_down.weight", fnx::T_F16, true},     {"blk.47.hc_ffn_up.weight", fnx::T_BF16, true},
            {"blk.3.hc_ffn_down_inject.weight", fnx::T_BF16, true}, {"blk.48.hc_ffn_up.weight", fnx::T_BF16, false}, {"blk.0.hc_attn_inject.weight", fnx::T_BF16, false},
            {"blk.0.hc_attn_norm.weight", fnx::T_F32, false},  {"output_hc_up.weight", fnx::T_F16, true},           {"output_hc_down.weight", fnx::T_Q8_0, false},
            {"output_hc_norm.weight", fnx::T_F32, false},      {"blk.0.attn_gate.weight", fnx::T_F16, false}};
        for (const Case& c : cases) {
            const uint64_t row = c.type == fnx::T_Q8_0 ? 34 : c.type == fnx::T_F32 ? 128 : 64;   // bytes of 32 values
            const std::string path = write(dir, "hc", make(2, {32, 2}, 2 * row, 0, {}, c.name, c.type));
            try {
                fnx::Gguf g(path);
                const std::string got = fnx::hc_not_q8(g, 48), want = c.named ? std::string(c.name) + " is " + fnx::type_name(c.type) : "";
                std::printf("%s hc %s as %s: %s\n", got == want ? "ok  " : "FAIL", c.name, fnx::type_name(c.type).c_str(), got.empty() ? "taken" : got.c_str());
                failures += got != want;
            } catch (const std::runtime_error& e) {
                std::printf("FAIL hc %s: %s\n", c.name, e.what());
                ++failures;
            }
            std::remove(path.c_str());
        }
    }

    {   // in-place RAM rows, and three requested disk rows sharing one aligned read
        const std::string path = write(dir, "ple_rows", make(2, {16, 4}, 16 * 4 * 4));
        try {
            fnx::Gguf g(path);
            const fnx::Tensor& t = g.t("w");
            fnx::PleRows ram(g, t, fnx::PleRows::Mode::RAM);
            ::setenv("FNX_NGRAM_CACHE_MIB", "1", 1);
            ::setenv("FNX_NGRAM_THREADS", "2", 1);
            fnx::PleRows disk(g, t, fnx::PleRows::Mode::DISK);
            const uint64_t requested[] = {0, 1, 0};
            std::vector<uint8_t> gathered(3 * disk.row_bytes());
            const bool in_place = ram.ram_data(3) == t.data;
            disk.gather(requested, 3, gathered.data());
            const auto mapped = ram.stats(), cold = disk.stats();
            disk.gather(requested, 3, gathered.data());
            const auto warm = disk.stats();
            const bool ok = in_place && mapped.rows == 3 && mapped.read_ops == 0 &&
                            cold.rows == 3 && cold.cache_hits == 0 && cold.read_ops == 1 &&
                            warm.rows == 6 && warm.cache_hits == 3 && warm.read_ops == 1;
            std::printf("%s PLE stats: RAM %llu rows and %llu disk requests, disk %llu rows and %llu requests, %llu cache hits\n",
                        ok ? "ok  " : "FAIL", (unsigned long long) mapped.rows, (unsigned long long) mapped.read_ops,
                        (unsigned long long) warm.rows, (unsigned long long) warm.read_ops, (unsigned long long) warm.cache_hits);
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL PLE stats: %s\n", e.what());
            ++failures;
        }
        std::remove(path.c_str());
    }

    {   // a model's YaRN keys as the loader reads them (Model, choose_rope): a string type, numbers in either width
        Kv kv;
        kv.str("a.rope.scaling.type", "yarn");
        kv.f32("a.rope.scaling.factor", 4.0f);
        kv.u32("a.rope.scaling.original_context_length", 32768);
        const std::string path = write(dir, "keys", make(2, {8, 3}, 8 * 3 * 4, 0, kv));
        try {
            fnx::Gguf g(path);
            const bool ok = g.has_key("a.rope.scaling.type") && g.s("a.rope.scaling.type") == "yarn" && g.num("a.rope.scaling.factor") == 4.0 &&
                            g.num("a.rope.scaling.original_context_length") == 32768.0 && g.i("a.rope.scaling.original_context_length") == 32768 &&
                            !g.has_key("a.rope.scaling.alpha");
            std::printf("%s keys: string, float and integer metadata read back\n", ok ? "ok  " : "FAIL");
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL keys: %s\n", e.what());
            ++failures;
        }
        std::remove(path.c_str());
    }

    {   // model_rope: what llama.cpp makes of the keys, followed (factor, orig) or refused (the message holds `refused`)
        struct Case {
            const char* tag;
            void (*keys)(Kv&);
            double factor;
            int orig;
            const char* refused;
        };
        const Case cases[] = {
            {"rope_none_at_all", [](Kv&) {}, 0, 0, nullptr},
            {"rope_yarn", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 4); k.u32("a.rope.scaling.original_context_length", 32768); }, 4, 32768, nullptr},
            {"rope_yarn_no_orig", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 2); }, 2, 0, nullptr},
            {"rope_yarn_factor_1", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 1); }, 0, 0, nullptr},
            {"rope_none_with_factor", [](Kv& k) { k.str("a.rope.scaling.type", "none"); k.f32("a.rope.scaling.factor", 4); }, 0, 0, nullptr},
            {"rope_linear_factor_1", [](Kv& k) { k.str("a.rope.scaling.type", "linear"); k.f32("a.rope.scaling.factor", 1); }, 0, 0, nullptr},
            {"rope_yarn_default_betas", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 2); k.f32("a.rope.scaling.yarn_beta_fast", 32); }, 2, 0, nullptr},
            // no type is linear to llama.cpp, so a bare factor scales linearly there
            {"rope_bare_factor", [](Kv& k) { k.f32("a.rope.scaling.factor", 4); }, 0, 0, "llama.cpp takes that as linear"},
            {"rope_bare_scale_linear", [](Kv& k) { k.f32("a.rope.scale_linear", 2); }, 0, 0, "llama.cpp takes that as linear"},
            {"rope_linear_4", [](Kv& k) { k.str("a.rope.scaling.type", "linear"); k.f32("a.rope.scaling.factor", 4); }, 0, 0, "follows yarn only"},
            {"rope_longrope", [](Kv& k) { k.str("a.rope.scaling.type", "longrope"); }, 0, 0, "rope scaling is longrope"},
            {"rope_compress", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 0.5f); }, 0, 0, "compress"},
            {"rope_beta_fast_16", [](Kv& k) { k.str("a.rope.scaling.type", "yarn"); k.f32("a.rope.scaling.factor", 2); k.f32("a.rope.scaling.yarn_beta_fast", 16); }, 0, 0, "yarn_beta_fast"},
            {"rope_log_mul", [](Kv& k) { k.f32("a.rope.scaling.yarn_log_multiplier", 0.1f); }, 0, 0, "yarn_log_multiplier"},
            {"rope_attn_factor", [](Kv& k) { k.f32("a.rope.scaling.attn_factor", 0.5f); }, 0, 0, "attn_factor"},
            {"rope_section_order", [](Kv& k) { k.str("a.rope.section_order", "tzyx"); }, 0, 0, "section_order"},
        };
        for (const Case& c : cases) {
            Kv kv;
            c.keys(kv);
            const std::string path = write(dir, c.tag, make(2, {8, 3}, 8 * 3 * 4, 0, kv));
            std::string got;
            bool ok;
            try {
                fnx::Gguf g(path);
                const fnx::ModelRope r = fnx::model_rope(g, "a.");
                got = "x" + std::to_string(r.yarn_factor) + " from " + std::to_string(r.yarn_orig);
                ok = !c.refused && r.yarn_factor == c.factor && r.yarn_orig == c.orig;
            } catch (const std::runtime_error& e) {
                got = e.what();
                ok = c.refused && std::strstr(e.what(), c.refused);
            }
            std::printf("%s %s: %s\n", ok ? "ok  " : "FAIL", c.tag, got.c_str());
            failures += !ok;
            std::remove(path.c_str());
        }
    }

    {   // ds41: float arrays kept (f32 and f64 elements), integer arrays as before
        Kv kv;
        const float clamp[3] = {10.0f, 10.0f, 7.5f};
        const double wide[2] = {1e-20, 3.0};
        const int32_t ids[4] = {0, 5, 2, 99091};
        kv.arr("a.swiglu_clamp_exp", 6, clamp, 3, 4);
        kv.arr("a.wide", 12, wide, 2, 8);
        kv.arr("a.token_map", 5, ids, 4, 4);
        const std::string path = write(dir, "float_arrays", make(2, {8, 3}, 8 * 3 * 4, 0, kv));
        try {
            fnx::Gguf g(path);
            const auto& fa = g.float_array_keys();
            const bool ok = fa.count("a.swiglu_clamp_exp") && fa.at("a.swiglu_clamp_exp") == std::vector<double>{10.0, 10.0, 7.5} && fa.count("a.wide") &&
                            fa.at("a.wide") == std::vector<double>{1e-20, 3.0} && g.ia("a.token_map") == std::vector<int64_t>{0, 5, 2, 99091} &&
                            !g.int_array_keys().count("a.swiglu_clamp_exp") && g.has_key("a.wide");
            std::printf("%s float_arrays: f32 and f64 arrays kept as doubles, integer arrays apart\n", ok ? "ok  " : "FAIL");
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL float_arrays: %s\n", e.what());
            ++failures;
        }
        std::remove(path.c_str());
    }

    {   // ds41: an explicit file set (shards 1 and 3 of a set of 3, as our Q4 set lacks one), each file's split keys, the
        // first file's metadata; a tensor in two of the files refused, naming both; the set's shards on the disk found
        auto shard = [&](const std::string& tag, uint16_t no, const std::string& tensor, bool meta) {
            Kv kv;
            if (meta) kv.str("general.architecture", "x");
            kv.u16("split.no", no);
            kv.u16("split.count", 3);
            kv.u32("split.tensors.count", 3);
            return write(dir, tag, make(1, {8}, 32, 0, kv, tensor));
        };
        const std::string a = shard("set-00001-of-00003", 0, "t0", true), c = shard("set-00003-of-00003", 2, "t2", false);
        const std::string dup = shard("dup-00002-of-00003", 1, "t0", false);
        const std::string loose = write(dir, "loose", make(1, {8}, 32, 0, {}, "t9"));
        try {
            fnx::Gguf g(std::vector<std::string>{a, c, loose});
            const auto& s0 = g.shard_split(0);
            const auto& s1 = g.shard_split(1);
            const auto& s2 = g.shard_split(2);
            const bool ok = g.shards() == 3 && g.s("general.architecture") == "x" && g.find("t0") && g.find("t2") && g.find("t9") &&
                            g.t("t2").shard == 1 && s0.no == 0 && s0.count == 3 && s0.tensors == 3 && s0.held == 1 && s1.no == 2 &&
                            s1.held == 1 && s2.no == 0 && s2.count == 1 && s2.tensors == 1 && s2.held == 1 && !g.has_key("split.foo");
            std::printf("%s file_set: shards 1 and 3 of 3 and a loose file, each one's split keys read back\n", ok ? "ok  " : "FAIL");
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL file_set: %s\n", e.what());
            ++failures;
        }
        try {
            fnx::Gguf g(std::vector<std::string>{a, dup});
            std::printf("FAIL file_set_dup: loaded\n");
            ++failures;
        } catch (const std::runtime_error& e) {
            const bool ok = std::strstr(e.what(), "tensor t0 is in both") && std::strstr(e.what(), a.c_str()) && std::strstr(e.what(), dup.c_str());
            std::printf("%s file_set_dup: %s\n", ok ? "ok  " : "FAIL", e.what());
            failures += !ok;
        }
        const std::vector<std::string> present = fnx::split_shards_present(a);
        const bool found = present == std::vector<std::string>{a, c} && fnx::split_shards_present(loose) == std::vector<std::string>{loose};
        std::printf("%s split_shards_present: %zu of 3 shards on the disk\n", found ? "ok  " : "FAIL", present.size());
        failures += !found;
        for (const std::string& f : {a, c, dup, loose}) std::remove(f.c_str());
    }

    {   // Like UD-Q2_K_XL, shard 1 ends at its metadata and shard 7 is absent.
        std::vector<std::string> paths;
        size_t header_bytes = 0;
        for (uint16_t no = 0; no < 6; ++no) {
            Kv kv;
            if (no == 0) kv.str("general.architecture", "deepseek41");
            kv.u16("split.no", no);
            kv.u16("split.count", 7);
            kv.u32("split.tensors.count", 6);
            const auto name = "t" + std::to_string(no);
            const auto bytes = no == 0 ? make_header(0, kv) : make(1, {8}, 32, 0, kv, name);
            if (no == 0) header_bytes = bytes.size();
            paths.push_back(write(dir, "metadata-0000" + std::to_string(no + 1) + "-of-00007", bytes));
        }
        try {
            const auto present = fnx::split_shards_present(paths.front());
            const fnx::Gguf g(present);
            const auto& first = g.shard_split(0);
            const bool ok = header_bytes % 32 != 0 && g.shard_size(0) == header_bytes && present == paths &&
                            first.no == 0 && first.held == 0 && first.count == 7 && first.tensors == 6 &&
                            g.s("general.architecture") == "deepseek41" && g.tensors().size() == 5 && g.t("t5").shard == 5;
            std::printf("%s unpadded metadata-only first shard, six of seven shards present\n", ok ? "ok  " : "FAIL");
            failures += !ok;
        } catch (const std::runtime_error& e) {
            std::printf("FAIL metadata-only shard: %s\n", e.what());
            ++failures;
        }
        for (const auto& path : paths) std::remove(path.c_str());
    }

    expect_refused(dir, "dims0", make(0, {}, 64), "0 dimensions");
    expect_refused(dir, "dims5", make(5, {1, 1, 1, 1, 1}, 64), "5 dimensions");
    expect_refused(dir, "dims_huge", make(0xffffffffu, {1}, 64), "4294967295 dimensions");
    expect_refused(dir, "ne_zero", make(2, {8, 0}, 64), "size 0 in dimension 1");
    expect_refused(dir, "ne_negative", make(1, {~0ull}, 64), "in dimension 0");
    // 2^32 x 2^32 elements: 2^64 wraps to 0, which would pass the end check without the overflow test
    expect_refused(dir, "count_overflow", make(2, {1ull << 32, 1ull << 32}, 64), "element count overflows");
    // 2^62 elements of 4 bytes: the count fits, the byte count does not
    expect_refused(dir, "bytes_overflow", make(1, {1ull << 62}, 64), "runs past the end");
    expect_refused(dir, "past_end", make(2, {8, 3}, 95), "runs past the end");
    expect_refused(dir, "offset_wraps", make(1, {8}, 64, ~0ull - 8), "runs past the end");

    for (int a = 2; a < argc; ++a) {
        try {
            fnx::Gguf g(argv[a]);
            const fnx::ModelRope r = fnx::model_rope(g, g.s("general.architecture") + ".");
            std::printf("ok   %s: loads, rotary %s\n", argv[a], r.yarn_factor ? ("its own YaRN x" + std::to_string(r.yarn_factor)).c_str() : "unscaled");
        } catch (const std::runtime_error& e) {
            std::printf("FAIL %s: %s\n", argv[a], e.what());
            ++failures;
        }
    }

    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
