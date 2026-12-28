#pragma once

#include "../src/ds41_engram_readers.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <tuple>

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
        const bool invalid_code = w % 128 == 127 || s == 255;
        const bool overflow = !invalid_code && !std::isfinite(expected(w, s));
        if (invalid_code || overflow) {
            try {
                engram_fp8_value(uint8_t(w), uint8_t(s));
            } catch (const std::runtime_error& e) {
                const std::string message = e.what();
                require((w % 128 == 127 && message.find("NaN weight code") != message.npos) ||
                        (s == 255 && message.find("reserved scale code") != message.npos) ||
                        (overflow && message.find("overflows float32") != message.npos), message);
                continue;
            }
            require(false, "accepted NaN, reserved or overflowing FP8 product");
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
        meta = dir + "/deepseek_v41_engram_meta.bin";
        shard = {dir + "/a.safetensors", dir + "/b.safetensors"};
    }
    ~Files() {
        for (const auto& path : shard) unlink(path.c_str());
        unlink(index.c_str());
        unlink(meta.c_str());
        rmdir(dir.c_str());
    }
    std::string dir, index, meta;
    std::array<std::string, EG_LAYERS> shard;
};

inline std::string index_json(const char* scale_shard = "a.safetensors") {
    return R"({"metadata":{"total_size":999,"attributes":{"extra":[null,true,-1.2e+7,"example",{}]}},"weight_map":{)"
           R"("layers.14.engram.embed.scale":"b.safetensors","layers.14.engram.embed.weight":"b.safetensors",)"
           R"("unrelated":"absent.safetensors","layers.1.engram.embed.weight":"a.safetensors","layers.1.engram.embed.scale":")"
           + std::string(scale_shard) + R"("}})";
}

inline uint8_t weight_byte(int layer, int64_t row, int col) {
    if (col < 4) return uint8_t(1 + ((row >> (6 * col)) & 63));
    return uint8_t((row * 23 + col * 3 + layer * 17) % 126 + ((row + col + layer) % 2) * 128);
}
inline uint8_t scale_byte(int layer, int64_t row, int block) {
    if (block == 0) return uint8_t(125 + layer);
    return uint8_t(119 + (row + block + layer) % 12);
}

inline void index_file(const Files& files, const std::string& json) {
    std::ofstream out(files.index, std::ios::binary);
    out << json;
    require(bool(out), "write index");
}

inline int64_t shard_file(const Files& files, int layer, int64_t rows, const std::string& broken = {},
                       int64_t first_bad = 0, int64_t bad_count = 1) {
    const char* layer_id = layer ? "14" : "1";
    const int64_t scales = rows * EG_SCALE_COLS, weights = rows * EG_DIM;
    const int64_t start = broken == "overlap" ? scales - 1 : broken == "gap" ? scales + 1 : scales;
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
    if (broken == "sparse") {
        out.seekp(int64_t(8 + header.size()) + scales + weights - 1);
        out.put(0);
        require(bool(out), "write sparse shard extent");
        return 8 + header.size();
    }
    const auto bad_row = [&](int64_t row) { return row >= first_bad && row - first_bad < bad_count; };
    for (int64_t r = 0; r < rows; ++r) for (int i = 0; i < EG_SCALE_COLS; ++i)
        out.put(char(broken == "reserved" && bad_row(r) && i == 1 ? 255 : scale_byte(layer, r, i)));
    if (broken == "gap") out.put(0);
    for (int64_t r = 0; r < rows; ++r) for (int i = 0; i < EG_DIM; ++i) {
        const auto at = scales + r * EG_DIM + i;
        if (at < (broken == "overlap" ? start + weights : scales + weights) - (broken == "truncate" ? 1 : 0))
            out.put(char(broken == "nan" && bad_row(r) && i == 13 ? 0xff : weight_byte(layer, r, i)));
    }
    require(bool(out), "write shard");
    return 8 + header.size();
}

inline void scan() {
    Files files;
    index_file(files, index_json());
    constexpr std::array<int64_t, EG_LAYERS> small = {26, 2};
    std::vector<Fp8ScanError> errors;
    using Chunk = std::tuple<int, int64_t, int64_t>;
    std::vector<Chunk> chunks;
    const auto run = [&](const std::array<int64_t, EG_LAYERS>& counts) {
        errors.clear();
        chunks.clear();
        return Fp8Engram(files.index, counts).scan(
            [&](int layer, int64_t done, int64_t total) { chunks.emplace_back(layer, done, total); },
            [&](const Fp8ScanError& error) { errors.push_back(error); });
    };
    const auto place = [](const Fp8ScanError& error, int layer, int64_t row, int column, std::string_view reason) {
        return error.layer == layer && error.row == row && error.column == column && error.reason == reason;
    };

    shard_file(files, 0, small[0]);
    shard_file(files, 1, small[1]);
    require(run(small) == 0 && errors.empty(), "scan good rows");
    require(chunks == std::vector<Chunk>{{1, 26, 26}, {14, 2, 2}}, "scan visits both good tables");

    shard_file(files, 0, small[0], "nan");
    require(run(small) == 1 && errors.size() == 1 && place(errors[0], 1, 0, 13, "NaN F8_E4M3 weight code"),
            "scan reports NaN location");
    shard_file(files, 0, small[0], "reserved");
    require(run(small) == 1 && errors.size() == 1 && place(errors[0], 1, 0, 32, "reserved F8_E8M0 scale code 255"),
            "scan reports reserved scale location");

    constexpr int64_t late_row = 16385;
    constexpr std::array<int64_t, EG_LAYERS> large = {small[0], late_row + 1};
    shard_file(files, 0, large[0]);
    shard_file(files, 1, large[1], "nan", late_row);
    require(run(large) == 1 && errors.size() == 1 && place(errors[0], 14, late_row, 13, "NaN F8_E4M3 weight code"),
            "scan reports a bad row after the first chunk in layer 14");
    require(chunks == std::vector<Chunk>{{1, 26, 26}, {14, 16384, late_row + 1}, {14, late_row + 1, late_row + 1}},
            "scan reaches the end of layer 14 despite a bad row in its last chunk");

    shard_file(files, 0, small[0], "nan", 0, small[0]);
    shard_file(files, 1, small[1], "reserved", 1);
    require(run(small) == 27 && errors.size() == 20, "scan counts bad rows past the reporting cap and across layers");
    for (int i = 0; i < 20; ++i)
        require(place(errors[i], 1, i, 13, "NaN F8_E4M3 weight code"), "scan reports the first 20 in row order");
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
    constexpr int widths[] = {11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
                              59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107,
                              109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
                              179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239};
    const std::array<int64_t, EG_LAYERS> counts = {
        std::accumulate(widths, widths + EG_COLS, int64_t(0)),
        std::accumulate(widths + EG_COLS, widths + 2 * EG_COLS, int64_t(0))};
    index_file(files, index_json());
    for (const auto& [damage, message] : {
            std::pair{"length", "header length"}, {"json", "expected '}'"}, {"duplicate", "duplicate key"},
            {"truncate", "invalid data offsets"}, {"overlap", "overlapping tensor"}, {"gap", "gap before tensor"},
            {"shape", "unindexed safetensors payload"}, {"dtype", "layers.1.engram.embed.weight"}}) {
        shard_file(files, 0, counts[0], damage);
        rejects([&] { Fp8Engram bad(files.index, counts); }, message);
    }
    shard_file(files, 0, counts[0]);
    shard_file(files, 1, counts[1]);
    index_file(files, R"({"weight_map":{},"weight_map":{}})");
    rejects([&] { Fp8Engram bad(files.index, counts); }, "duplicate key weight_map");
    index_file(files, R"({"weight_map":{"layers.1.engram.embed.weight":"b.safetensors","layers.1.engram.embed.scale":"b.safetensors",
                 "layers.14.engram.embed.weight":"a.safetensors","layers.14.engram.embed.scale":"a.safetensors"}})");
    rejects([&] { Fp8Engram bad(files.index, counts); }, "missing tensor layers.1.engram.embed.weight");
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
    constexpr uint64_t multipliers[EG_LAYERS][EG_NGRAM] = {{3, 5, 11, 41}, {7, 13, 29, 53}};
    int64_t offset = 0;
    for (const auto& layer : multipliers) p.eg_mult.insert(p.eg_mult.end(), std::begin(layer), std::end(layer));
    for (const auto width : widths) {
        p.eg_off.push_back(offset);
        p.eg_vocab.push_back(width);
        offset += width;
    }
    std::vector<int64_t> map(VOCAB);
    constexpr int64_t ids[] = {17, 43, 11, 97, 59, 127};
    constexpr int T = std::size(ids), stride = EG_LAYERS * EG_COLS * EG_DIM;
    for (int i = 0; i < T; ++i) map[i + 1] = ids[i];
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
        const std::function<int(int)> tok = [](int t) { return t + 1; };
        std::vector<float> serial(T * stride), parallel(T * stride), bulk(T * stride);
        gather_engram_rows(nullptr, p, view, 0, T, tok, serial.data());
        EngramReaders readers(4, map);
        readers.ahead = true;
        gather_engram_rows(&readers, p, view, 0, T, tok, parallel.data());
        for (int l = 0; l < EG_LAYERS; ++l) readers.gather(p, view, l, 0, T, tok, bulk.data());
        const size_t bytes = serial.size() * sizeof(float);
        require(std::memcmp(serial.data(), parallel.data(), bytes) == 0, "serial/parallel row bits");
        require(std::memcmp(serial.data(), bulk.data(), bytes) == 0, "serial/bulk row bits");
        for (int t = 0; t < T; ++t) for (int l = 0; l < EG_LAYERS; ++l) {
            const auto& m = multipliers[l];
            const uint64_t hash2 = ids[t] * m[0] ^ (t >= 1 ? ids[t - 1] * m[1] : 0);
            const uint64_t hash3 = hash2 ^ (t >= 2 ? ids[t - 2] * m[2] : 0);
            const uint64_t hash4 = hash3 ^ (t >= 3 ? ids[t - 3] * m[3] : 0);
            int64_t start = 0;
            for (int order = 0; order < EG_NGRAM - 1; ++order) {
                const uint64_t rolling = std::array{hash2, hash3, hash4}[order];
                for (int h = 0; h < EG_HEADS; ++h) {
                    const int flat = (l * (EG_NGRAM - 1) + order) * EG_HEADS + h;
                    const auto row = start + rolling % widths[flat];
                    for (int c = 0; c < EG_DIM; ++c)
                        require(bits(serial[t * stride + flat * EG_DIM + c]) ==
                                bits(expected(weight_byte(l, row, c), scale_byte(l, row, c / EG_SCALE_BLOCK))), "hashed row");
                    start += widths[flat];
                }
            }
        }
    }
    const std::function<int(int)> tok = [](int) { return 0; };
    std::vector<float> out(stride);
    EngramReaders readers(4, map);
    for (const auto& [damage, message] : {
            std::pair{"reserved", "layer 1 row 0 column 32: reserved F8_E8M0 scale"},
            {"nan", "layer 1 row 0 column 13: NaN F8_E4M3 weight"}}) {
        shard_file(files, 0, counts[0], damage);
        const EngramView damaged(p, map, std::make_shared<Fp8Engram>(files.index, counts));
        rejects([&] { gather_engram_rows(nullptr, p, damaged, 0, 1, tok, out.data()); }, message);
        rejects([&] { gather_engram_rows(&readers, p, damaged, 0, 1, tok, out.data()); }, message);
    }
}

inline std::vector<int64_t> publisher_map(const std::string& dir) {
    // New compressed IDs are numbered in order. The fixture stores only repeat positions and their existing IDs.
    std::ifstream in(dir + "../ds41-engram/token-map-repeats.bin", std::ios::binary);
    require(bool(in), "read publisher repeat-token fixture");
    std::vector<int64_t> map(VOCAB, -1);
    uint8_t bytes[6];
    const auto read24 = [](const uint8_t* p) { return int(p[0]) | int(p[1]) << 8 | int(p[2]) << 16; };
    while (in.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) {
        const int token = read24(bytes), id = read24(bytes + 3);
        require(token < VOCAB && id < EG_IDS && map[token] == -1, "invalid publisher repeat-token fixture");
        map[token] = id;
    }
    require(in.eof() && !in.gcount(), "truncated repeat-token fixture");
    int64_t next = 0;
    for (auto& id : map) {
        if (id == -1) id = next++;
        else require(id < next, "repeated token precedes its first occurrence");
    }
    require(next == EG_IDS, "publisher token map vocabulary");
    return map;
}

inline void write_meta(const Files& files, const Plan& plan, const std::vector<int64_t>& map) {
    std::ofstream out(files.meta, std::ios::binary);
    const auto put = [&](uint64_t value, int n) {
        for (int b = 0; b < n; ++b) out.put(char(value >> (8 * b)));
    };
    for (const auto id : map) put(id, 4);
    for (const auto prime : plan.eg_vocab) put(prime, 8);
    for (int l = 0; l < EG_LAYERS; ++l) for (int h = 0; h < EG_COLS; ++h)
        put(plan.eg_off[l * EG_COLS + h] - plan.eg_off[l * EG_COLS], 8);
    for (const auto m : plan.eg_mult) put(m, 8);
    require(bool(out), "write sidecar");
}

inline void real_layouts(const std::string& dir, const fnx::Layout& q4, bool (*random_mapping)(const uint8_t*)) {
    using fnx::read_layout;
    const auto q2 = read_layout(dir + "unsloth-UD-Q2_K_XL.txt");
    std::vector<Card> inventory;
    for (int k = 0; k < 8; ++k)
        inventory.push_back({k, k / 4, size_t(k % 4 < 2 ? 32 : 16) << 30});
    const auto stages = stages_for(8, 20);
    const auto map = publisher_map(dir);
    const auto map_hash = fnx::sum_of(map).hash;
    require(map_hash == EG_FP8_MAP_HASH, "publisher repeat-token map fingerprint");

    Files files;
    index_file(files, index_json());
    for (const auto* layout : {&q2, &q4}) {
        auto core = *layout;
        require(core.sums.at(EG_MAP_KEY).hash == map_hash, "core layout has the publisher's embedded map");
        core.arrays[EG_MAP_KEY] = map;
        const auto p = plan(core, nullptr, nullptr, stages, inventory, true);
        require(p.engram.fp8 && p.engram.per_layer && p.engram.rows[0] == EG_FP8_ROWS[0] &&
                p.engram.rows[1] == EG_FP8_ROWS[1], "real core plans both publisher tables");

        write_meta(files, p, map);
        check_engram_meta(files.meta, core);
        for (const auto& [at, value, message] : {
                std::tuple{0, 1, "token map fingerprint"}, {517120, 0, "head primes differ"},
                {517504, 1, "head offset differs"}, {517888, 0, "layer multipliers differ"}}) {
            std::fstream meta(files.meta, std::ios::binary | std::ios::in | std::ios::out);
            meta.seekp(at);
            meta.put(char(value));
            meta.close();
            require(bool(meta), "mutate sidecar");
            rejects([&] { check_engram_meta(files.meta, core); }, message);
            write_meta(files, p, map);
        }
        require(truncate(files.meta.c_str(), 517951) == 0, "truncate sidecar");
        rejects([&] { check_engram_meta(files.meta, core); }, "expected 517952 metadata bytes");
        require(unlink(files.meta.c_str()) == 0, "remove checker metadata before serving");

        constexpr int tokens[] = {42, 317, 7319, 21604, 117217, VOCAB - 1};
        constexpr int T = std::size(tokens), stride = EG_LAYERS * EG_COLS * EG_DIM;
        const auto& primes = core.arrays.at("deepseek41.ple.head_vocab_sizes");
        const auto& mults = core.arrays.at("deepseek41.ple.layer_multipliers");
        std::vector<float> want(T * stride);
        // Materialize only the rows these tokens address. The headers and sparse extents use the publisher sizes.
        for (int l = 0; l < EG_LAYERS; ++l) {
            const auto scale_start = shard_file(files, l, EG_FP8_ROWS[l], "sparse");
            const auto weight_start = scale_start + EG_FP8_ROWS[l] * EG_SCALE_COLS;
            std::fstream file(files.shard[l], std::ios::binary | std::ios::in | std::ios::out);
            for (int t = 0; t < T; ++t) {
                uint64_t hash = uint64_t(map[tokens[t]]) * mults[l * EG_NGRAM];
                int64_t head_start = 0;
                for (int order = 1; order < EG_NGRAM; ++order) {
                    const int previous = t >= order ? tokens[t - order] : 2;
                    hash ^= uint64_t(map[previous]) * mults[l * EG_NGRAM + order];
                    for (int h = 0; h < EG_HEADS; ++h) {
                        const int head = l * EG_COLS + (order - 1) * EG_HEADS + h;
                        const auto row = head_start + int64_t(hash % primes[head]);
                        file.seekp(scale_start + row * EG_SCALE_COLS);
                        for (int b = 0; b < EG_SCALE_COLS; ++b) file.put(char(scale_byte(l, row, b)));
                        file.seekp(weight_start + row * EG_DIM);
                        for (int c = 0; c < EG_DIM; ++c) {
                            const auto w = weight_byte(l, row, c);
                            file.put(char(w));
                            want[t * stride + head * EG_DIM + c] = expected(w, scale_byte(l, row, c / EG_SCALE_BLOCK));
                        }
                        head_start += primes[head];
                    }
                }
            }
            require(bool(file), "write hashed rows into sparse shard");
        }
        const auto source = std::make_shared<Fp8Engram>(files.index);
        const EngramView view(p, core.arrays.at(EG_MAP_KEY), source);
        const auto tok = [&](int t) { return tokens[t]; };
        std::vector<float> serial(T * stride), parallel(T * stride), bulk(T * stride);
        gather_engram_rows(nullptr, p, view, 0, T, tok, serial.data());
        EngramReaders readers(4, view.token_map);
        readers.ahead = true;
        gather_engram_rows(&readers, p, view, 0, T, tok, parallel.data());
        for (int l = 0; l < EG_LAYERS; ++l) readers.gather(p, view, l, 0, T, tok, bulk.data());
        for (const auto* got : {&serial, &parallel, &bulk})
            require(std::memcmp(got->data(), want.data(), want.size() * sizeof(float)) == 0, "hashed rows in the real core layout");

        for (int l = 0; l < EG_LAYERS; ++l) {
            const auto last = source->row(l, EG_FP8_ROWS[l] - 1);
            const auto via_view = view.fp8_row(l, EG_COLS - 1, primes[(l + 1) * EG_COLS - 1] - 1);
            require(last.weight == via_view.weight && last.scale == via_view.scale, "view addresses the final row of each shard");
        }
    }
    const auto source = std::make_shared<Fp8Engram>(files.index);
    const Fp8Engram other(files.index);
    const long page = sysconf(_SC_PAGESIZE);
    require(page > 0, "page size for advice");
    size_t interior_bytes = 0;
    for (int l = 0; l < EG_LAYERS; ++l) {
        const auto first = source->row(l, 0);
        const auto last = source->row(l, source->rows()[l] - 1);
        for (const auto& [begin, end] : {std::pair{first.weight, last.weight + EG_DIM},
                                         {first.scale, last.scale + EG_SCALE_COLS}}) {
            const auto a = (uintptr_t(begin) + page - 1) / page * page;
            const auto b = uintptr_t(end) / page * page;
            require(b > a && !random_mapping(reinterpret_cast<const uint8_t*>(a)), "FP8 mapping before advice");
            interior_bytes += b - a;
        }
    }
    require(source->advise_random() == interior_bytes && source->advise_random() == interior_bytes, "FP8 advice interior byte count");
    for (int l = 0; l < EG_LAYERS; ++l) {
        const auto first = source->row(l, 0);
        const auto last = source->row(l, source->rows()[l] - 1);
        const auto peer = other.row(l, 0);
        for (const auto& [begin, end, other_begin] : {std::tuple{first.weight, last.weight + EG_DIM, peer.weight},
                                                      {first.scale, last.scale + EG_SCALE_COLS, peer.scale}}) {
            const auto a = (uintptr_t(begin) + page - 1) / page * page;
            const auto b = uintptr_t(end) / page * page;
            require(random_mapping(reinterpret_cast<const uint8_t*>(a)) &&
                    random_mapping(reinterpret_cast<const uint8_t*>(b - 1)), "FP8 advice on both ends of each interior span");
            if (uintptr_t(begin) != a) require(!random_mapping(begin), "FP8 advice skipped leading boundary page");
            if (uintptr_t(end) != b) require(!random_mapping(end - 1), "FP8 advice skipped trailing boundary page");
            require(!random_mapping(other_begin + (a - uintptr_t(begin))), "FP8 advice did not affect the other mapping");
        }
    }
}

}  // namespace ds41_engram_test
