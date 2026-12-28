#include "ds41_engram_fp8.hpp"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <limits>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fnx::ds41 {
namespace {

constexpr size_t INDEX_LIMIT = 32 << 20, HEADER_LIMIT = 16 << 20;
constexpr int LAYERS[EG_LAYERS] = {1, 14};

std::string tensor_name(int layer, bool scale) {
    return "layers." + std::to_string(LAYERS[layer]) + ".engram.embed." + (scale ? "scale" : "weight");
}

[[noreturn]] void bad(const std::string& what, const std::string& why) {
    throw std::runtime_error("ds41 FP8 Engram: " + what + ": " + why);
}

uint64_t little_endian(const uint8_t* p, int n) {
    uint64_t value = 0;
    for (int i = 0; i < n; ++i) value |= uint64_t(p[i]) << (8 * i);
    return value;
}

class File {
public:
    explicit File(const std::filesystem::path& path) : name(path.string()) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::system_error(errno, std::generic_category(), name);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) {
            close(fd);
            bad(name, "expected a regular file");
        }
        size = uint64_t(st.st_size);
    }
    ~File() { close(fd); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    void read(uint64_t at, void* dst, size_t n) const {
        if (at > size || n > size - at) bad(name, "truncated read");
        size_t done = 0;
        while (done < n) {
            const ssize_t got = pread(fd, static_cast<char*>(dst) + done, n - done, off_t(at + done));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0) throw std::system_error(errno, std::generic_category(), name);
            if (!got) bad(name, "truncated read");
            done += size_t(got);
        }
    }
    std::string read(uint64_t at, size_t n) const {
        std::string result(n, '\0');
        read(at, result.data(), n);
        return result;
    }

    const std::string name;
    int fd;
    uint64_t size;
};

// Only objects, strings and unsigned integers are needed by the index and shard schemas.
class Json {
public:
    Json(std::string_view text, const std::string& path) : text_(text), path_(path) {}

    template<class Entry>
    void object(Entry entry) {
        need('{');
        if (take('}')) return;
        std::set<std::string> seen;
        do {
            const auto key = string();
            if (!seen.insert(key).second) fail("duplicate key " + key);
            need(':');
            entry(key);
        } while (take(','));
        need('}');
    }
    template<class Entry>
    void array(Entry entry) {
        need('[');
        if (take(']')) return;
        do { entry(); } while (take(','));
        need(']');
    }
    std::string string() {
        need('"');
        std::string value;
        while (!text_.empty()) {
            const auto ch = static_cast<unsigned char>(text_.front());
            text_.remove_prefix(1);
            if (ch == '"') return value;
            if (ch < 32) fail("control byte in string");
            if (ch != '\\') {
                value.push_back(char(ch));
                continue;
            }
            if (text_.empty()) break;
            const char escape = text_.front();
            text_.remove_prefix(1);
            constexpr std::string_view escapes = "\"\\/bfnrt";
            const auto i = escapes.find(escape);
            if (i != escapes.npos) value.push_back("\"\\/\b\f\n\r\t"[i]);
            else if (escape == 'u') append_unicode(value);
            else fail("invalid string escape");
        }
        fail("unterminated string");
    }
    uint64_t integer() {
        space();
        uint64_t value;
        const auto* start = text_.data();
        const auto [end, ec] = std::from_chars(start, start + text_.size(), value);
        if (ec != std::errc() || (*start == '0' && end - start != 1)) fail("expected unsigned integer");
        text_.remove_prefix(size_t(end - start));
        return value;
    }
    void skip(int depth = 0) {
        if (depth >= 32) fail("index metadata nesting exceeds limit");
        space();
        if (text_.empty()) fail("missing index metadata value");
        switch (text_.front()) {
            case '{': object([&](const std::string&) { skip(depth + 1); }); return;
            case '[': array([&] { skip(depth + 1); }); return;
            case '"': string(); return;
            case 't': literal("true"); return;
            case 'f': literal("false"); return;
            case 'n': literal("null"); return;
            default: number();
        }
    }
    void end() {
        space();
        if (!text_.empty()) fail("trailing JSON data");
    }
    [[noreturn]] void fail(const std::string& why) const { bad(path_, why); }

private:
    void literal(std::string_view value) {
        if (text_.substr(0, value.size()) != value) fail("invalid index metadata value");
        text_.remove_prefix(value.size());
    }
    bool consume(char ch) {
        if (text_.empty() || text_.front() != ch) return false;
        text_.remove_prefix(1);
        return true;
    }
    void digits() {
        const auto n = text_.find_first_not_of("0123456789");
        if (text_.empty() || n == 0) fail("invalid index metadata number");
        text_.remove_prefix(std::min(n, text_.size()));
    }
    void number() {
        consume('-');
        if (!consume('0')) digits();
        if (consume('.')) digits();
        if (consume('e') || consume('E')) {
            if (!consume('-')) consume('+');
            digits();
        }
    }
    void space() {
        while (!text_.empty() && std::string_view(" \t\r\n").find(text_.front()) != std::string_view::npos)
            text_.remove_prefix(1);
    }
    bool take(char ch) {
        space();
        return consume(ch);
    }
    void need(char ch) {
        if (!take(ch)) fail(std::string("expected '") + ch + "'");
    }
    unsigned hex4() {
        if (text_.size() < 4) fail("short Unicode escape");
        unsigned code;
        const auto* start = text_.data();
        const auto [end, ec] = std::from_chars(start, start + 4, code, 16);
        if (ec != std::errc() || end != start + 4) fail("invalid Unicode escape");
        text_.remove_prefix(4);
        return code;
    }
    void append_unicode(std::string& value) {
        unsigned code = hex4();
        if (code >= 0xd800 && code <= 0xdbff) {
            if (text_.substr(0, 2) != "\\u") fail("missing low surrogate");
            text_.remove_prefix(2);
            const unsigned low = hex4();
            if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        } else if (code >= 0xdc00 && code <= 0xdfff) fail("unexpected low surrogate");
        if (code < 0x80) {
            value.push_back(char(code));
            return;
        }
        const int extra = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
        constexpr unsigned prefix[] = {0, 0xc0, 0xe0, 0xf0};
        value.push_back(char(prefix[extra] | (code >> (6 * extra))));
        for (int i = extra - 1; i >= 0; --i) value.push_back(char(0x80 | ((code >> (6 * i)) & 0x3f)));
    }

    std::string_view text_;
    const std::string& path_;
};

struct Span {
    uint64_t begin = 0, end = 0;
};

struct Entry {
    std::string dtype;
    std::vector<uint64_t> shape;
    Span data;
};

unsigned element_bytes(const std::string& dtype) {
    if (dtype == "F8_E4M3" || dtype == "F8_E8M0" || dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    return 0;
}

std::map<std::string, Entry> header(const File& file, uint64_t& data_base) {
    const auto prefix = file.read(0, 8);
    const uint64_t n = little_endian(reinterpret_cast<const uint8_t*>(prefix.data()), 8);
    if (!n || n > HEADER_LIMIT || n > file.size - 8) bad(file.name, "invalid safetensors header length");
    data_base = 8 + n;
    const auto text = file.read(8, size_t(n));
    if (text.front() != '{') bad(file.name, "invalid safetensors header start");
    Json json(text, file.name);
    std::map<std::string, Entry> entries;
    json.object([&](const std::string& name) {
        if (name == "__metadata__") {
            json.object([&](const std::string&) { json.string(); });
            return;
        }
        const auto qualified = file.name + " tensor " + name;
        Entry t;
        std::vector<uint64_t> offsets;
        bool has_shape = false;
        json.object([&](const std::string& field) {
            if (field == "dtype") t.dtype = json.string();
            else if (field == "shape") {
                has_shape = true;
                json.array([&] {
                    if (t.shape.size() == 8) bad(qualified, "too many dimensions");
                    t.shape.push_back(json.integer());
                });
            } else if (field == "data_offsets") json.array([&] {
                if (offsets.size() == 2) bad(qualified, "expected two data offsets");
                offsets.push_back(json.integer());
            });
            else bad(qualified, "unknown field " + field);
        });
        const uint64_t limit = file.size - data_base;
        if (offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > limit)
            bad(qualified, "invalid data offsets");
        uint64_t bytes = element_bytes(t.dtype);
        if (!bytes) bad(qualified, "unsupported dtype " + t.dtype);
        if (!has_shape) bad(qualified, "missing shape");
        if (std::find(t.shape.begin(), t.shape.end(), 0) != t.shape.end()) bytes = 0;
        else for (const auto dim : t.shape) {
            if (bytes > limit / dim) bad(qualified, "shape exceeds file size");
            bytes *= dim;
        }
        if (bytes != offsets[1] - offsets[0]) bad(qualified, "shape and dtype disagree with data offsets");
        t.data = {data_base + offsets[0], data_base + offsets[1]};
        entries.emplace(name, std::move(t));
    });
    json.end();
    std::vector<std::pair<Span, std::string>> spans;
    for (const auto& [name, t] : entries)
        if (t.data.begin != t.data.end) spans.emplace_back(t.data, name);
    std::sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) { return a.first.begin < b.first.begin; });
    uint64_t last = data_base;
    for (const auto& [span, name] : spans) {
        if (span.begin < last) bad(file.name, "overlapping tensor " + name);
        if (span.begin > last) bad(file.name, "gap before tensor " + name);
        last = span.end;
    }
    if (last != file.size) bad(file.name, "unindexed safetensors payload");
    return entries;
}

std::array<std::string, EG_LAYERS * 2> index_shards(const std::string& path) {
    File file(path);
    if (file.size > INDEX_LIMIT) bad(path, "safetensors index exceeds size limit");
    const auto text = file.read(0, size_t(file.size));
    Json json(text, path);
    std::array<std::string, EG_LAYERS * 2> shards;
    json.object([&](const std::string& field) {
        if (field == "metadata") {
            json.object([&](const std::string& key) {
                if (key == "total_size") json.integer();
                else json.skip();
            });
        } else if (field == "weight_map") {
            json.object([&](const std::string& name) {
                const auto shard = json.string();
                for (int l = 0; l < EG_LAYERS; ++l)
                    for (int s = 0; s < 2; ++s)
                        if (name == tensor_name(l, s)) shards[l * 2 + s] = shard;
            });
        } else bad(path, "unknown index field " + field);
    });
    json.end();
    for (int l = 0; l < EG_LAYERS; ++l) for (int s = 0; s < 2; ++s) {
        const auto& shard = shards[l * 2 + s];
        const auto name = tensor_name(l, s);
        if (shard.empty()) bad(path, "missing " + name + " in weight_map");
        if (shard.find_first_of("/\\") != std::string::npos || shard.find('\0') != std::string::npos ||
            std::filesystem::path(shard).extension() != ".safetensors")
            bad(path, "invalid shard name for " + name);
    }
    return shards;
}

float fp8_weight(unsigned bits) {
    const int exponent = int((bits >> 3) & 15);
    const int fraction = int(bits & 7);
    const float magnitude = std::ldexp(float(exponent ? 8 + fraction : fraction), exponent ? exponent - 10 : -9);
    return bits & 0x80 ? -magnitude : magnitude;
}

const auto WEIGHTS = [] {
    std::array<float, 256> values{};
    for (unsigned i = 0; i < values.size(); ++i) values[i] = fp8_weight(i);
    return values;
}();
const auto SCALES = [] {
    std::array<float, 255> values{};
    for (unsigned i = 0; i < values.size(); ++i) values[i] = std::ldexp(1.f, int(i) - 127);
    return values;
}();

bool nan_weight(uint8_t code) { return (code & 0x7f) == 0x7f; }
// With scale at most 2^119 (code 246), even E4M3's max magnitude 448 stays finite.
constexpr uint8_t SAFE_SCALE = 246;

[[noreturn]] void bad_row(const Fp8EngramRow& row, int col, const char* why) {
    bad("layer " + std::to_string(row.layer) + " row " + std::to_string(row.index) +
        " column " + std::to_string(col), why);
}

template<bool Decode>
void read_row(const Fp8EngramRow& row, float* out) {
    for (int block = 0; block < EG_SCALE_COLS; ++block) {
        const int first = block * EG_SCALE_BLOCK;
        const auto code = row.scale[block];
        if (code == 255) bad_row(row, first, "reserved F8_E8M0 scale code 255");
        const bool check_overflow = code > SAFE_SCALE;
        const float factor = SCALES[code];
        for (int col = first; col < first + EG_SCALE_BLOCK; ++col) {
            const auto weight = row.weight[col];
            if (nan_weight(weight)) bad_row(row, col, "NaN F8_E4M3 weight code");
            if (Decode || check_overflow) {
                const float value = WEIGHTS[weight] * factor;
                if (check_overflow && !std::isfinite(value)) bad_row(row, col, "FP8 product overflows float32");
                if constexpr (Decode) out[col] = value;
            }
        }
    }
}

}  // namespace

struct Fp8Engram::Shard {
    Shard(const std::filesystem::path& path, int layer, int64_t rows) : file(path) {
        uint64_t data_base = 0;
        const auto entries = header(file, data_base);
        const auto table = [&](bool scale) {
            const auto name = tensor_name(layer, scale);
            const auto it = entries.find(name);
            if (it == entries.end()) bad(file.name, "missing tensor " + name);
            const auto& entry = it->second;
            const char* dtype = scale ? "F8_E8M0" : "F8_E4M3";
            const uint64_t width = scale ? EG_SCALE_COLS : EG_DIM;
            if (entry.dtype != dtype) bad(name, "expected " + std::string(dtype) + ", got " + entry.dtype);
            if (entry.shape != std::vector<uint64_t>{uint64_t(rows), width})
                bad(name, "expected shape [" + std::to_string(rows) + "," + std::to_string(width) + "]");
            return entry.data;
        };
        weight = table(false);
        scale = table(true);
        for (const auto& [name, entry] : entries)
            if (name.find(".engram.embed.") != std::string::npos && name != tensor_name(layer, false) && name != tensor_name(layer, true))
                bad(file.name, "unexpected Engram tensor " + name);
        if (file.size > std::numeric_limits<size_t>::max()) bad(file.name, "mapping exceeds address space");
        size = size_t(file.size);
        void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file.fd, 0);
        if (mapped == MAP_FAILED) throw std::system_error(errno, std::generic_category(), file.name);
        base = static_cast<const uint8_t*>(mapped);
    }
    ~Shard() { munmap(const_cast<uint8_t*>(base), size); }
    const File file;
    Span weight, scale;
    size_t size;
    const uint8_t* base;
};

bool engram_index_path(std::string_view path) {
    constexpr std::string_view suffix = ".safetensors.index.json";
    return path.size() >= suffix.size() && path.substr(path.size() - suffix.size()) == suffix;
}

float engram_fp8_value(uint8_t weight, uint8_t scale) {
    if (nan_weight(weight)) bad("F8_E4M3", "NaN weight code");
    if (scale == 255) bad("F8_E8M0", "reserved scale code 255");
    const float value = WEIGHTS[weight] * SCALES[scale];
    if (scale > SAFE_SCALE && !std::isfinite(value)) bad("FP8 product", "overflows float32");
    return value;
}

void Fp8EngramRow::decode(float* out) const { read_row<true>(*this, out); }

Fp8Engram::Fp8Engram(const std::string& index, std::array<int64_t, EG_LAYERS> rows) : rows_(rows) {
    const auto names = index_shards(index);
    const auto parent = std::filesystem::path(index).parent_path();
    if (names[0] == names[2]) bad(index, "expected separate shards for Engram layers 1 and 14");
    for (int l = 0; l < EG_LAYERS; ++l) {
        if (rows[l] <= 0) bad(index, "invalid row count for " + tensor_name(l, false));
        if (names[2 * l] != names[2 * l + 1]) bad(index, "weight and scale are in different shards for " + tensor_name(l, false));
        shards_[l] = std::make_shared<Shard>(parent / names[2 * l], l, rows[l]);
    }
}

Fp8EngramRow Fp8Engram::row(int layer, int64_t index) const {
    if (layer < 0 || layer >= EG_LAYERS || index < 0 || index >= rows_[layer]) bad("table", "row out of range");
    const auto& s = *shards_[layer];
    return {s.base + s.weight.begin + uint64_t(index) * EG_DIM,
            s.base + s.scale.begin + uint64_t(index) * EG_SCALE_COLS, LAYERS[layer], index};
}

size_t Fp8Engram::bytes() const {
    size_t total = 0;
    for (const auto& s : shards_) total += (s->weight.end - s->weight.begin) + (s->scale.end - s->scale.begin);
    return total;
}

size_t Fp8Engram::advise_random() const {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) bad("MADV_RANDOM", "invalid page size");
    size_t advised = 0;
    for (const auto& shard : shards_) for (const auto& span : {shard->weight, shard->scale}) {
        const uint64_t first = (span.begin + page - 1) / page * page;
        const uint64_t end = span.end / page * page;
        if (end <= first) continue;
        const size_t bytes = size_t(end - first);
        if (madvise(const_cast<uint8_t*>(shard->base + first), bytes, MADV_RANDOM))
            throw std::system_error(errno, std::generic_category(), "ds41 FP8 Engram MADV_RANDOM");
        advised += bytes;
    }
    return advised;
}

namespace {
std::pair<int, const char*> scan_row_error(const uint8_t* weights, const uint8_t* scales) {
    for (int block = 0; block < EG_SCALE_COLS; ++block) {
        const auto scale = scales[block];
        const int first = block * EG_SCALE_BLOCK;
        if (scale == 255) return {first, "reserved F8_E8M0 scale code 255"};
        const bool check_overflow = scale > SAFE_SCALE;
        const float factor = SCALES[scale];
        for (int col = first; col < first + EG_SCALE_BLOCK; ++col) {
            const auto weight = weights[col];
            if (nan_weight(weight)) return {col, "NaN F8_E4M3 weight code"};
            if (check_overflow && !std::isfinite(WEIGHTS[weight] * factor))
                return {col, "FP8 product overflows float32"};
        }
    }
    return {-1, nullptr};
}
}

uint64_t Fp8Engram::scan(const std::function<void(int, int64_t, int64_t)>& progress,
                        const std::function<void(const Fp8ScanError&)>& report) const {
    constexpr int64_t CHUNK = 16384;
    constexpr uint64_t REPORT_LIMIT = 20;
    std::vector<uint8_t> weights(CHUNK * EG_DIM), scales(CHUNK * EG_SCALE_COLS);
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) bad("full scan", "invalid page size");
    uint64_t bad_rows = 0;
    for (int l = 0; l < EG_LAYERS; ++l) {
        const auto& s = *shards_[l];
        uint64_t dropped_weight = (s.weight.begin + page - 1) / page * page;
        uint64_t dropped_scale = (s.scale.begin + page - 1) / page * page;
        const auto read = [&](const Span& span, uint64_t& dropped, int64_t row, int64_t count, size_t stride, uint8_t* into) {
            const uint64_t begin = span.begin + uint64_t(row) * stride;
            const size_t bytes = size_t(count) * stride;
            s.file.read(begin, into, bytes);
            // The buffers hold these bytes now. Keep the unfinished page for the next chunk.
            const uint64_t end = (begin + bytes) / page * page;
            if (end > dropped) {
                const int rc = posix_fadvise(s.file.fd, off_t(dropped), off_t(end - dropped), POSIX_FADV_DONTNEED);
                if (rc != 0) throw std::system_error(rc, std::generic_category(), s.file.name + " scan cache advice");
                dropped = end;
            }
        };
        for (int64_t row = 0; row < rows_[l];) {
            const auto count = std::min(CHUNK, rows_[l] - row);
            read(s.weight, dropped_weight, row, count, EG_DIM, weights.data());
            read(s.scale, dropped_scale, row, count, EG_SCALE_COLS, scales.data());
            for (int64_t i = 0; i < count; ++i) {
                const auto [column, reason] = scan_row_error(weights.data() + i * EG_DIM, scales.data() + i * EG_SCALE_COLS);
                if (!reason) continue;
                ++bad_rows;
                if (bad_rows <= REPORT_LIMIT) report({LAYERS[l], row + i, column, reason});
            }
            row += count;
            progress(LAYERS[l], row, rows_[l]);
        }
    }
    return bad_rows;
}

EngramView::EngramView(const Plan& p, std::vector<int64_t> map, std::shared_ptr<const Fp8Engram> source)
    : fp8(std::move(source)), token_map(std::move(map)) {
    if (!p.engram.fp8 || !p.engram.per_layer || !fp8 || token_map.size() != VOCAB)
        bad("row source", "invalid FP8 Engram plan or token map");
    for (int l = 0; l < EG_LAYERS; ++l) set_rows(p, l, fp8->rows()[l]);
}

Fp8EngramRow EngramView::fp8_row(int layer, int head, int64_t index) const {
    if (!fp8) bad("row source", "FP8 Engram source missing");
    return fp8->row(layer, row_index(layer, head, index));
}

namespace {
std::vector<int64_t> read_engram_meta(const std::string& path, const Plan& plan) {
    constexpr size_t heads = EG_LAYERS * EG_COLS, multipliers = EG_LAYERS * EG_NGRAM;
    constexpr size_t bytes = VOCAB * 4 + (2 * heads + multipliers) * 8;
    const File file(path);
    if (file.size != bytes) bad(path, "expected 517952 metadata bytes");
    const auto blob = file.read(0, bytes);
    const auto* next = reinterpret_cast<const uint8_t*>(blob.data());
    const auto read = [&](size_t count, int width) {
        std::vector<int64_t> values;
        values.reserve(count);
        for (size_t i = 0; i < count; ++i, next += width) {
            const uint64_t v = little_endian(next, width);
            if (v > uint64_t(std::numeric_limits<int64_t>::max())) bad(path, "negative metadata value");
            values.push_back(int64_t(v));
        }
        return values;
    };
    auto map = read(VOCAB, 4);
    const auto primes = read(heads, 8);
    const auto offsets = read(heads, 8);
    const auto mults = read(multipliers, 8);
    const auto sum = sum_of(map);
    if (sum.hash != EG_FP8_MAP_HASH || sum.min != 0 || sum.max != EG_IDS - 1 || sum.distinct != EG_IDS)
        bad(path, "token map fingerprint or range differs from the publisher's FP8 Engram token map");
    if (plan.eg_pad_token != 2 || map[plan.eg_pad_token] != 2)
        bad(path, "pad token mapping differs");
    if (primes != plan.eg_vocab) bad(path, "head primes differ from the DS41 plan");
    if (mults != plan.eg_mult) bad(path, "layer multipliers differ from the DS41 plan");
    const auto& global = plan.eg_off;
    if (global.size() != heads) bad(path, "wrong number of core head offsets");
    int64_t base = 0;
    for (int l = 0; l < EG_LAYERS; ++l) {
        int64_t local = 0;
        for (int h = 0; h < EG_COLS; ++h) {
            const size_t i = l * EG_COLS + h;
            if (offsets[i] != local || global[i] != base + local)
                bad(path, "head offset differs for " + tensor_name(l, false) + " head " + std::to_string(h));
            if (primes[i] <= 0 || primes[i] > EG_FP8_ROWS[l] - local) bad(path, "invalid head prime");
            local += primes[i];
        }
        if (local != EG_FP8_ROWS[l]) bad(path, "row count differs for " + tensor_name(l, false));
        base += local;
    }
    return map;
}
}  // namespace

std::vector<int64_t> fp8_engram_map(const std::string& index, const Plan& plan, const Layout& core) {
    if (auto map = core.arrays.find(EG_MAP_KEY); map != core.arrays.end()) return map->second;
    if (core.keys.count(EG_MAP_KEY) || core.sums.count(EG_MAP_KEY))
        bad(EG_MAP_KEY, "expected the full GGUF token map");
    const auto path = std::filesystem::path(index).parent_path() / "deepseek_v41_engram_meta.bin";
    return read_engram_meta(path.string(), plan);
}

void check_engram_meta(const std::string& path, const Layout& core) {
    const auto map = read_engram_meta(path, engram_metadata_plan(core));
    if (const auto want = core.sums.find(EG_MAP_KEY); want != core.sums.end() && want->second.hash != EG_FP8_MAP_HASH)
        bad(path, std::string("token map fingerprint differs from ") + EG_MAP_KEY);
    if (const auto full = core.arrays.find(EG_MAP_KEY); full != core.arrays.end() && map != full->second)
        bad(path, std::string("token map entries differ from ") + EG_MAP_KEY);
}

}  // namespace fnx::ds41
