// Check the reference metadata and compare small row ranges without loading an engine.
#include "../src/ds41_engram_fp8.hpp"
#include "../src/quant_host.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string_view>

namespace {
using namespace fnx;
using namespace fnx::ds41;
constexpr int LAYERS[] = {1, 14};
using Samples = std::set<std::pair<int, int64_t>>;

Layout core_layout(const std::string& path) {
    if (std::filesystem::path(path).extension() == ".gguf") return layout_of(Gguf(std::vector<std::string>{path}));
    return read_layout(path);
}

std::string hex(const uint8_t* bytes, size_t n) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(2 * n);
    for (size_t i = 0; i < n; ++i) {
        const auto byte = bytes[i];
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 15]);
    }
    return out;
}

Samples check_raw(const Fp8Engram& fp8, const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    int layer_id;
    int64_t index;
    std::string weight, scale;
    Samples seen;
    while (in >> layer_id) {
        const int layer = layer_id == LAYERS[0] ? 0 : layer_id == LAYERS[1] ? 1 : -1;
        if (!(in >> index >> weight >> scale) || layer < 0 || !seen.emplace(layer, index).second)
            throw std::runtime_error("invalid or duplicate reference row in " + path);
        const auto raw = fp8.row(layer, index);
        if (hex(raw.weight, EG_DIM) != weight || hex(raw.scale, EG_SCALE_COLS) != scale)
            throw std::runtime_error("FP8 row bytes differ at layer " + std::to_string(layer_id) + " row " + std::to_string(index));
    }
    if (!in.eof()) throw std::runtime_error("invalid reference rows in " + path);
    for (int l = 0; l < EG_LAYERS; ++l) for (const int64_t r : {int64_t(0), int64_t(1), int64_t(12345), fp8.rows()[l] - 1})
        if (!seen.count({l, r})) throw std::runtime_error("missing reference boundary or interior row in " + path);
    std::printf("FP8 weight and scale bytes match %zu reference rows\n", seen.size());
    return seen;
}

double check_donor(const Fp8Engram& fp8, const Samples& samples, const Gguf& donor) {
    const auto* both = donor.find("per_layer_token_embd.weight");
    double worst = 0;
    for (int l = 0; l < EG_LAYERS; ++l) {
        const auto name = "blk." + std::to_string(LAYERS[l]) + ".engram_embd.weight";
        if (both && donor.find(name)) throw std::runtime_error("combined and per-layer GGUF Engram tensors: " + name);
        const auto& table = both ? *both : donor.t(name);
        const int64_t rows = both ? fp8.rows()[0] + fp8.rows()[1] : fp8.rows()[l];
        if ((table.type != T_Q6_K && table.type != T_Q8_0) || table.ne[0] != EG_DIM ||
            table.ne[1] != rows || table.ne[2] != 1 || table.ne[3] != 1)
            throw std::runtime_error("wrong GGUF Engram dtype or shape on " + table.name);
        const int64_t layer_base = both && l == 1 ? fp8.rows()[0] : 0;
        const auto row_bytes = table.row_bytes();
        for (const auto& [layer, local] : samples) {
            if (layer != l) continue;
            Tensor row;
            row.type = table.type;
            row.ne[0] = EG_DIM;
            row.data = table.data + (layer_base + local) * row_bytes;
            row.nbytes = row_bytes;
            const auto q = dequant(row);
            float f[EG_DIM];
            fp8.row(l, local).decode(f);
            double error = 0, energy = 0;
            for (int col = 0; col < EG_DIM; ++col) {
                const double delta = double(f[col]) - q[col];
                error += delta * delta;
                energy += double(f[col]) * f[col];
            }
            const double relative = error == 0 ? 0 : std::sqrt(error / energy);
            // A permutation changes the vector itself. Allow for the donor's lossy quantization.
            if (!(relative <= 0.30))
                throw std::runtime_error("GGUF row differs at layer " + std::to_string(LAYERS[l]) + " row " +
                                         std::to_string(local) + " (relative RMS error " + std::to_string(relative) + ")");
            worst = std::max(worst, relative);
        }
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    const bool meta_only = argc == 4 && std::string_view(argv[1]) == "--meta";
    const bool scan = argc == 3 && std::string_view(argv[1]) == "--scan";
    if (!meta_only && !scan && argc < 5) {
        std::fprintf(stderr, "usage: %s INDEX META CORE.gguf|LAYOUT.txt REFERENCE_ROWS.txt [DONOR.gguf ...]\n"
                             "       %s --meta META CORE.gguf|LAYOUT.txt\n"
                             "       %s --scan INDEX\n", argv[0], argv[0], argv[0]);
        return 2;
    }
    try {
        if (scan) {
            int last_layer = -1, last_percent = 0;
            const auto result = Fp8Engram(argv[2]).scan([&](int layer, int64_t done, int64_t total) {
                const int percent = int(100 * done / total);
                if (last_layer != layer || percent >= last_percent + 1) {
                    std::fprintf(stderr, "FP8 Engram layer %d scanned %lld of %lld rows (%d%%)\n",
                                 layer, (long long) done, (long long) total, percent);
                    last_layer = layer;
                    last_percent = percent;
                }
            }, [](const Fp8ScanError& error) {
                if (error.column < 0)
                    std::fprintf(stderr, "FP8 Engram layer %d row %lld: %s\n",
                                 error.layer, (long long) error.row, error.reason);
                else
                    std::fprintf(stderr, "FP8 Engram layer %d row %lld column %d: %s\n",
                                 error.layer, (long long) error.row, error.column, error.reason);
            });
            if (result.invalid_rows || result.zero_rows) {
                std::fprintf(stderr, "FP8 Engram scan failed: %llu invalid rows, %llu all-zero rows\n",
                             (unsigned long long) result.invalid_rows, (unsigned long long) result.zero_rows);
                if (result.zero_rows)
                    std::fputs("For each shard with all-zero rows, compare the shard's SHA-256 with the publisher's.\n", stderr);
                return 1;
            }
            std::puts("FP8 Engram scan passed");
            return 0;
        }
        const auto core = core_layout(argv[3]);
        check_engram_meta(argv[2], core);
        std::puts("Engram token map, head primes, per-layer offsets and multipliers match the model plan");
        if (!meta_only) {
            Fp8Engram fp8(argv[1]);
            const auto samples = check_raw(fp8, argv[4]);
            if (argc > 5) {
                const double worst = check_donor(fp8, samples, Gguf(std::vector<std::string>(argv + 5, argv + argc)));
                std::printf("%zu GGUF rows match within quantization tolerance (worst relative RMS %.6f)\n", samples.size(), worst);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
