// A GGUF's layout, as a model's loader contract reads it: its metadata and its tensors' types and shapes (never their
// data), from the GGUF itself (layout_of) or from tools/gguf_layout.py's text (read_layout; data/<family>-layout/*.txt,
// made from the files' headers), so a real file's layout is checked without the file. Nano's contract
// (src/nano_model.hpp) and ds41's (src/ds41_model.hpp) hold files to it.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.hpp"

namespace fnx {

struct TensorDesc {
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
};

// an array kept as its length, range and hash, too long to write out: an integer array of more than SUM_PAST values
// (ds41's token_map) or the tokenizer's tokens. min, max and distinct are an integer array's (0 for strings). hash is
// FNV-1a 64 over each value as a little-endian int64, or over each string as its length (a little-endian u64) and then
// its bytes: tools/gguf_layout.py computes the same
struct ArraySum {
    int64_t n = 0, min = 0, max = 0, distinct = 0;
    uint64_t hash = 0;
};
constexpr size_t SUM_PAST = 1024;

// a file the tensors came from, in the order given: its place in its split set (Gguf::Split)
struct FileDesc {
    int64_t no = 0, count = 1, tensors = 0;   // split.no (0-based), split.count, split.tensors.count
    int held = 0;                            // the tensors this file holds
};

struct Layout {
    std::set<std::string> keys;   // every metadata key, those whose values are not kept here too
    std::map<std::string, int64_t> ints;
    std::map<std::string, double> floats;
    std::map<std::string, std::string> strs;
    std::map<std::string, std::vector<int64_t>> arrays;        // from a GGUF every integer array, from text the short ones
    std::map<std::string, std::vector<double>> float_arrays;
    std::map<std::string, ArraySum> sums;                     // the long arrays, from either
    std::map<std::string, TensorDesc> tensors;
    std::vector<FileDesc> files;   // empty in a layout text written before files were (data/nano-layout)
};

inline uint64_t fnv1a(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
constexpr uint64_t FNV_BASIS = 0xcbf29ce484222325ull;

inline void le64(uint64_t v, unsigned char* out) {
    for (int k = 0; k < 8; ++k) out[k] = (unsigned char) (v >> (8 * k));
}

inline ArraySum sum_of(const std::vector<int64_t>& v) {
    ArraySum s;
    s.n = (int64_t) v.size();
    s.hash = FNV_BASIS;
    for (int64_t x : v) {
        unsigned char b[8];
        le64((uint64_t) x, b);
        s.hash = fnv1a(s.hash, b, 8);
    }
    std::vector<int64_t> sorted(v);
    std::sort(sorted.begin(), sorted.end());
    if (!sorted.empty()) s.min = sorted.front(), s.max = sorted.back();
    s.distinct = (int64_t) (std::unique(sorted.begin(), sorted.end()) - sorted.begin());
    return s;
}

inline ArraySum sum_of(const std::vector<std::string>& v) {
    ArraySum s;
    s.n = (int64_t) v.size();
    s.hash = FNV_BASIS;
    for (const std::string& w : v) {
        unsigned char b[8];
        le64((uint64_t) w.size(), b);
        s.hash = fnv1a(s.hash, b, 8);
        s.hash = fnv1a(s.hash, w.data(), w.size());
    }
    return s;
}

inline Layout layout_of(const Gguf& g) {
    Layout L;
    L.keys = g.all_keys();
    L.ints = g.int_keys();
    L.floats = g.float_keys();
    L.strs = g.str_keys();
    L.arrays = g.int_array_keys();
    L.float_arrays = g.float_array_keys();
    for (const auto& [k, v] : L.arrays)
        if (v.size() > SUM_PAST) L.sums[k] = sum_of(v);
#if FNX_27B || FNX_NANO || FNX_DS41
    if (g.has_key("tokenizer.ggml.tokens")) L.sums["tokenizer.ggml.tokens"] = sum_of(g.tokens());
#endif
    for (const auto& [name, t] : g.tensors()) {
        TensorDesc d;
        d.type = t.type;
        for (int k = 0; k < 4; ++k) d.ne[k] = t.ne[k];
        L.tensors[name] = d;
    }
    for (int s = 0; s < g.shards(); ++s) {
        const Gguf::Split& sp = g.shard_split(s);
        L.files.push_back(FileDesc{sp.no, sp.count, sp.tensors, sp.held});
    }
    return L;
}

inline uint32_t type_named(const std::string& name) {
    for (uint32_t t = 0; t < 64; ++t)
        if (type_name(t) == name) return t;
    if (name == type_name(T_VTQ_T2P5)) return T_VTQ_T2P5;
    throw std::runtime_error("layout: no ggml type named " + name);
}

// a word that is all of one int64, neither past its range nor followed by more text
inline int64_t whole_int(const std::string& w, const std::string& at) {
    int64_t v = 0;
    const auto r = std::from_chars(w.data(), w.data() + w.size(), v);
    if (r.ec != std::errc() || r.ptr != w.data() + w.size())
        throw std::runtime_error(at + "'" + w + "' is not an int64");
    return v;
}

// a word that is all of one double (inf and nan as Python writes them), not past its range
inline double whole_float(const std::string& w, const std::string& at) {
    double v = 0;
    const auto r = std::from_chars(w.data(), w.data() + w.size(), v);
    if (r.ec != std::errc() || r.ptr != w.data() + w.size())
        throw std::runtime_error(at + "'" + w + "' is not a double");
    return v;
}

// 16 hex digits, all of one u64
inline uint64_t whole_hash(const std::string& w, const std::string& at) {
    uint64_t v = 0;
    const auto r = std::from_chars(w.data(), w.data() + w.size(), v, 16);
    if (w.size() != 16 || r.ec != std::errc() || r.ptr != w.data() + w.size())
        throw std::runtime_error(at + "'" + w + "' is not a 16-digit hash");
    return v;
}

// tools/gguf_layout.py's text:
//   kv KEY int|float|str|ints|floats VALUE...
//   kv KEY ihash N MIN MAX DISTINCT HASH  /  kv KEY shash N HASH   (a long integer / string array: ArraySum)
//   kv KEY other                          (a key whose value is left out)
//   f NO COUNT TENSORS HELD               (a file the tensors came from, in the order given)
//   t NAME TYPE NE0 [NE1 [NE2 [NE3]]]
// a key or a tensor twice is refused
inline Layout read_layout(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("layout: cannot open " + path);
    Layout L;
    std::string line;
    int no = 0;
    while (std::getline(f, line)) {
        ++no;
        if (line.empty()) continue;
        std::istringstream in(line);
        std::string what, name, kind;
        in >> what >> name >> kind;
        const std::string at = path + ":" + std::to_string(no) + ": ";
        if (what == "kv") {
            if (!L.keys.insert(name).second) throw std::runtime_error(at + "key " + name + " twice");
            if (kind == "other") {
            } else if (kind == "int") {
                std::string w;
                if (!(in >> w)) throw std::runtime_error(at + "no integer");
                L.ints[name] = whole_int(w, at);
            } else if (kind == "float") {
                double v;
                if (!(in >> v)) throw std::runtime_error(at + "no float");
                L.floats[name] = v;
            } else if (kind == "str") {
                std::string v;
                std::getline(in >> std::ws, v);
                L.strs[name] = v;
            } else if (kind == "ints") {
                std::vector<int64_t> v;
                for (std::string w; in >> w;) v.push_back(whole_int(w, at));
                if (v.empty()) throw std::runtime_error(at + "an empty array");
                L.arrays[name] = v;
            } else if (kind == "floats") {
                std::vector<double> v;
                for (std::string w; in >> w;) v.push_back(whole_float(w, at));
                if (v.empty()) throw std::runtime_error(at + "an empty array");
                L.float_arrays[name] = v;
            } else if (kind == "ihash" || kind == "shash") {
                ArraySum s;
                std::string w[5];
                const int n = kind == "ihash" ? 5 : 2;
                for (int i = 0; i < n; ++i)
                    if (!(in >> w[i])) throw std::runtime_error(at + "an " + kind + " is " + (n == 5 ? "N MIN MAX DISTINCT HASH" : "N HASH"));
                s.n = whole_int(w[0], at);
                if (n == 5) s.min = whole_int(w[1], at), s.max = whole_int(w[2], at), s.distinct = whole_int(w[3], at);
                s.hash = whole_hash(w[n - 1], at);
                L.sums[name] = s;
            } else {
                throw std::runtime_error(at + "kind '" + kind + "'");
            }
        } else if (what == "f") {
            // name and kind hold the first two numbers
            FileDesc d;
            std::string w3, w4;
            if (!(in >> w3 >> w4)) throw std::runtime_error(at + "a file line is f NO COUNT TENSORS HELD");
            d.no = whole_int(name, at), d.count = whole_int(kind, at), d.tensors = whole_int(w3, at);
            const int64_t held = whole_int(w4, at);
            if (held < 0 || held > (int64_t) 1 << 30) throw std::runtime_error(at + "held " + w4);
            d.held = (int) held;
            L.files.push_back(d);
        } else if (what == "t") {
            TensorDesc d;
            d.type = type_named(kind);
            int n = 0;
            for (std::string w; in >> w;) {
                if (n == 4) throw std::runtime_error(at + "more than 4 dimensions");
                d.ne[n++] = whole_int(w, at);
            }
            if (n == 0) throw std::runtime_error(at + "no dimensions");
            if (!L.tensors.emplace(name, d).second) throw std::runtime_error(at + "tensor " + name + " twice");
        } else {
            throw std::runtime_error(at + "a line that is neither kv, f nor t");
        }
        // a value read whole: a number list stops at the first word that is not one, which must be the line's end
        if (kind != "str" && !(in >> std::ws).eof()) throw std::runtime_error(at + "text after the value");
    }
    return L;
}

}  // namespace fnx
