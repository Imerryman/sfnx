#pragma once
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sfnx_wire {
inline uint64_t mix64(uint64_t x) {   // splitmix64's finalizer
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint64_t fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// the images of a GENI prompt: the file's records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
// order, each on its run of n image-pad tokens. Each picture's cells get ids of their own from its key (the server's
// hash of the picture, else its rows') and grid, so the conversation cache matches a picture by what it is
template <class Request>
void attach_images(Request& r, const std::string& path, const std::vector<uint64_t>& keys, int pad,
                   int width, int cache_bit, bool linear) {
    struct Rec {
        int n, nx, ny;
        size_t off;
    };
    std::vector<Rec> recs;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), std::fclose);
    std::FILE* f = file.get();
    if (!f) throw std::runtime_error("GENI: cannot open " + path);
    for (;;) {
        int32_t h[5];
        const size_t got = std::fread(h, 1, sizeof h, f);
        if (!got && std::feof(f)) break;
        if (got != sizeof h || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != width) {
            throw std::runtime_error("GENI: bad embeddings file (expected sfnx-vision records of width " + std::to_string(width) + ")");
        }
        if (linear && (h[1] < 4 || h[1] > 1024 || h[2] != h[1] || h[3] != 1))
            throw std::runtime_error("GENI: expected a linear DeepSeek image block of 4..1024 rows");
        const size_t off = r.img_rows.size(), cnt = (size_t) h[1] * width;
        r.img_rows.resize(off + cnt);
        if (std::fread(r.img_rows.data() + off, 4, cnt, f) != cnt) {
            throw std::runtime_error("GENI: short embeddings file");
        }
        recs.push_back({h[1], h[2], h[3], off});
    }
    if (!keys.empty() && keys.size() != recs.size()) throw std::runtime_error("GENI: img_keys and the file's images differ in number");
    size_t k = 0;
    for (size_t i = 0; i < r.ids.size();) {
        if (r.ids[i] != pad) {
            ++i;
            continue;
        }
        if (k >= recs.size()) throw std::runtime_error("GENI: the prompt has more images than the embeddings file");
        const Rec& im = recs[k];
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t key = fnv1a(grid, sizeof grid);
        key = keys.empty() ? fnv1a(r.img_rows.data() + im.off, (size_t) im.n * width * 4, key) : fnv1a(&keys[k], 8, key);
        for (int j = 0; j < im.n; ++j) {
            if (i + j >= r.ids.size() || r.ids[i + j] != pad)
                throw std::runtime_error("GENI: image " + std::to_string(k + 1) + " has " + std::to_string(im.n) + " rows but fewer image-pad tokens");
            r.ids[i + j] = cache_bit | (int) (mix64(key + (uint64_t) j) & (cache_bit - 1));
        }
        r.hints.images.push_back({(int) i, im.n, im.nx, im.ny, nullptr});
        i += im.n;
        ++k;
    }
    if (k != recs.size()) throw std::runtime_error("GENI: the embeddings file has more images than the prompt");
    if (!r.ids.empty() && r.ids.back() >= cache_bit) throw std::runtime_error("GENI: the prompt cannot end in an image");
    for (size_t j = 0; j < recs.size(); ++j) r.hints.images[j].rows = r.img_rows.data() + recs[j].off;
}

} // namespace sfnx_wire
