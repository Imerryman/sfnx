#pragma once

#include "../src/ds41_engram_readers.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace ds41_engram_test {
using namespace fnx::ds41;

inline void require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("FP8 Engram test: " + what);
}

template<class Action>
void rejects(Action action, const std::string& what) {
    try {
        action();
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()).find(what) != std::string::npos, std::string("expected ") + what + ", got " + e.what());
        return;
    }
    require(false, "accepted " + what);
}

inline uint32_t bits(float v) {
    uint32_t out;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

inline float expected(int weight, int scale) {
    const int exponent = weight / 8 % 16;
    const double mantissa = double(weight % 8) / 8;
    const double magnitude = exponent ? std::ldexp(1.0 + mantissa, exponent - 7) : mantissa / 64;
    return float(std::ldexp(weight >= 128 ? -magnitude : magnitude, scale - 127));
}

inline void all_codes() {
    for (int w = 0; w < 256; ++w) for (int s = 0; s < 256; ++s) {
        if (w % 128 == 127 || s == 255) {
            try {
                engram_fp8_value(uint8_t(w), uint8_t(s));
            } catch (const std::runtime_error& e) {
                const std::string message = e.what();
                require((w % 128 == 127 && message.find("NaN weight code") != message.npos) ||
                        (s == 255 && message.find("reserved scale code") != message.npos), message);
                continue;
            }
            require(false, "accepted NaN/reserved FP8 code");
        }
        if (bits(engram_fp8_value(uint8_t(w), uint8_t(s))) != bits(expected(w, s)))
            require(false, "float32 bits at weight " + std::to_string(w) + " and scale " + std::to_string(s));
    }
}

struct Files {
    Files() {
        char name[] = "/tmp/fnx-ds41-engram-fp8-XXXXXX";
        if (!mkdtemp(name)) throw std::runtime_error("mkdtemp for FP8 Engram fixture");
        dir = name;
        index = dir + "/model.safetensors.index.json";
        shard = {dir + "/a.safetensors", dir + "/b.safetensors"};
    }
    ~Files() {
        for (const auto& path : shard) unlink(path.c_str());
        unlink(index.c_str());
        rmdir(dir.c_str());
    }
    std::string dir, index;
    std::array<std::string, EG_LAYERS> shard;
};

inline std::string index_json(const char* scale_shard = "a.safetensors") {
    return R"({"metadata":{"total_size":999},"weight_map":{)"
           R"("layers.14.engram.embed.scale":"b.safetensors","layers.14.engram.embed.weight":"b.safetensors",)"
           R"("unrelated":"absent.safetensors","layers.1.engram.embed.weight":"a.safetensors","layers.1.engram.embed.scale":")"
           + std::string(scale_shard) + R"("}})";
}

inline uint8_t weight_byte(int layer, int64_t row, int col) {
    return uint8_t((row * 23 + col * 3 + layer * 17) % 126 + ((row + col + layer) % 2) * 128);
}
inline uint8_t scale_byte(int layer, int64_t row, int block) {
    return uint8_t(119 + (row + block + layer) % 12);
}

inline void index_file(const Files& files, const std::string& json) {
    std::ofstream out(files.index, std::ios::binary);
    out << json;
    require(bool(out), "write index");
}

inline void shard_file(const Files& files, int layer, int64_t rows, const std::string& broken = {}) {
    const char* layer_id = layer ? "14" : "1";
    const int64_t scales = rows * EG_SCALE_COLS, weights = rows * EG_DIM;
    const int64_t start = broken == "overlap" ? scales - 1 : scales;
    std::ostringstream json;
    // Scales precede the weights in the payload. Header entries are in the opposite order.
    json << "{\"layers." << layer_id << ".engram.embed.weight\":{\"shape\":[" << (broken == "shape" ? rows - 1 : rows)
         << ',' << EG_DIM << "],\"data_offsets\":[" << start << ',' << (broken == "shape" ? start + weights - EG_DIM : start + weights)
         << "],\"dtype\":\"" << (broken == "dtype" ? "I8" : "F8_E4M3") << "\"},"
         << "\"__metadata__\":{\"format\":\"pt\"},"
         << "\"layers." << layer_id << ".engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":["
         << rows << ',' << EG_SCALE_COLS << "],\"data_offsets\":[0," << scales << "]}";
    if (broken == "duplicate") json << ",\"__metadata__\":{}";
    if (broken != "json") json << '}';
    const auto header = json.str();
    std::ofstream out(files.shard[layer], std::ios::binary);
    const uint64_t n = broken == "length" ? std::numeric_limits<uint64_t>::max() : header.size();
    for (int b = 0; b < 8; ++b) out.put(char(n >> (8 * b)));
    out << header;
    for (int64_t r = 0; r < rows; ++r) for (int i = 0; i < EG_SCALE_COLS; ++i)
        out.put(char(broken == "reserved" && r == 0 && i == 0 ? 255 : scale_byte(layer, r, i)));
    for (int64_t r = 0; r < rows; ++r) for (int i = 0; i < EG_DIM; ++i) {
        const auto at = scales + r * EG_DIM + i;
        if (at < (broken == "overlap" ? start + weights : scales + weights) - (broken == "truncate" ? 1 : 0))
            out.put(char(weight_byte(layer, r, i)));
    }
    require(bool(out), "write shard");
}

inline void rows(const fnx::Layout& core) {
    const auto stage = stages_for(4, 0);
    const auto planned = plan(core, nullptr, nullptr, stage, {}, true);
    require(planned.engram.fp8 && planned.engram.rows[1] == EG_FP8_ROWS[1] &&
            planned.engram.bytes == size_t(EG_FP8_ROWS[0] + EG_FP8_ROWS[1]) * (EG_DIM + EG_SCALE_COLS), "FP8 plan");
    auto wrong = core;
    ++wrong.sums.at("deepseek41.engram.token_map").hash;
    rejects([&] { plan(wrong, nullptr, nullptr, stage, {}, true); }, "publisher's FP8 Engram token map");
    rejects([&] { plan(core, &wrong, nullptr, stage, {}, true); }, "cannot be used with a GGUF Engram table");

    Files files;
    const std::array<int64_t, EG_LAYERS> counts = {3 * EG_COLS, 2 * EG_COLS};
    index_file(files, index_json());
    for (const auto& [damage, message] : {
            std::pair{"length", "header length"}, {"json", "expected '}'"}, {"duplicate", "duplicate key"},
            {"truncate", "invalid data offsets"}, {"overlap", "overlapping tensor"},
            {"shape", "unindexed safetensors payload"}, {"dtype", "layers.1.engram.embed.weight"}}) {
        shard_file(files, 0, counts[0], damage);
        rejects([&] { Fp8Engram bad(files.index, counts); }, message);
    }
    shard_file(files, 0, counts[0]);
    shard_file(files, 1, counts[1]);
    index_file(files, index_json("../a.safetensors"));
    rejects([&] { Fp8Engram bad(files.index, counts); }, "invalid shard name for layers.1.engram.embed.scale");
    index_file(files, index_json("b.safetensors"));
    rejects([&] { Fp8Engram bad(files.index, counts); }, "weight and scale are in different shards");
    index_file(files, R"({"weight_map":{}})");
    rejects([&] { Fp8Engram bad(files.index, counts); }, "missing layers.1.engram.embed.weight");
    index_file(files, index_json());
    rejects([&] { Fp8Engram bad(files.index, {counts[0] - 1, counts[1]}); }, "expected shape");

    Plan p;
    p.engram.fp8 = true;
    p.eg_mult = {1, 3, 5, 7, 1, 11, 13, 17};
    int64_t offset = 0;
    for (const auto count : counts) for (int h = 0; h < EG_COLS; ++h) {
        const auto width = count / EG_COLS;
        p.eg_off.push_back(offset);
        p.eg_vocab.push_back(width);
        offset += width;
    }
    std::vector<int64_t> map(VOCAB);
    for (int i = 0; i < 6; ++i) map[i] = i;
    {
        const auto source = std::make_shared<Fp8Engram>(files.index, counts);
        const EngramView view(p, map, source);
        for (int l = 0; l < EG_LAYERS; ++l) {
            for (const auto row : {int64_t(0), counts[l] - 1}) {
                const auto raw = source->row(l, row);
                for (int c = 0; c < EG_DIM; ++c) require(raw.weight[c] == weight_byte(l, row, c), "weight stride");
                for (int b = 0; b < EG_SCALE_COLS; ++b) require(raw.scale[b] == scale_byte(l, row, b), "scale stride");
            }
            rejects([&] { source->row(l, counts[l]); }, "row out of range");
        }
        constexpr int T = 3, stride = EG_LAYERS * EG_COLS * EG_DIM;
        const std::function<int(int)> tok = [](int t) { return t == 1 ? 5 : 0; };
        std::vector<float> serial(T * stride), parallel(T * stride), bulk(T * stride);
        gather_engram_rows(nullptr, p, view, 0, T, tok, serial.data());
        EngramReaders readers(4, map);
        readers.ahead = true;
        gather_engram_rows(&readers, p, view, 0, T, tok, parallel.data());
        for (int l = 0; l < EG_LAYERS; ++l) readers.gather(p, view, l, 0, T, tok, bulk.data());
        const size_t bytes = serial.size() * sizeof(float);
        require(std::memcmp(serial.data(), parallel.data(), bytes) == 0, "serial/parallel row bits");
        require(std::memcmp(serial.data(), bulk.data(), bytes) == 0, "serial/bulk row bits");
        for (int l = 0; l < EG_LAYERS; ++l) for (int t = 0; t < T; ++t) for (int h = 0; h < EG_COLS; ++h) {
            const auto rolling = t == 0 ? 0 : t == 1 ? 5 : 5 * (l == 0 ? 3 : 11);
            const auto width = counts[l] / EG_COLS;
            const auto row = h * width + rolling % width;
            for (int c = 0; c < EG_DIM; ++c)
                require(bits(serial[(t * EG_LAYERS * EG_COLS + l * EG_COLS + h) * EG_DIM + c]) ==
                        bits(expected(weight_byte(l, row, c), scale_byte(l, row, c / EG_SCALE_BLOCK))), "hashed row");
        }
    }
    shard_file(files, 0, counts[0], "reserved");
    const EngramView damaged(p, map, std::make_shared<Fp8Engram>(files.index, counts));
    const std::function<int(int)> tok = [](int) { return 0; };
    std::vector<float> out(EG_LAYERS * EG_COLS * EG_DIM);
    EngramReaders readers(4, map);
    rejects([&] { gather_engram_rows(nullptr, p, damaged, 0, 1, tok, out.data()); }, "reserved scale");
    rejects([&] { gather_engram_rows(&readers, p, damaged, 0, 1, tok, out.data()); }, "reserved scale");
}

}  // namespace ds41_engram_test
