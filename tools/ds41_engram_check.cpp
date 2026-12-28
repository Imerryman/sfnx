// Check the reference metadata and compare small row ranges without loading an engine.
#include "../src/ds41_engram_fp8.hpp"
#include "../src/quant_host.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>

namespace {
using namespace fnx;
using namespace fnx::ds41;
constexpr int LAYERS[] = {1, 14};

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

void check_raw(const Fp8Engram& fp8, const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    int layer_id;
    int64_t index;
    std::string weight, scale;
    std::set<std::pair<int, int64_t>> seen;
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
}

double check_donor(const Fp8Engram& fp8, const Layout& core, const Gguf& donor) {
    const auto* both = donor.find("per_layer_token_embd.weight");
    const auto& offsets = core.arrays.at("deepseek41.ple.head_offsets");
    const auto& primes = core.arrays.at("deepseek41.ple.head_vocab_sizes");
    double worst = 0;
    for (int l = 0; l < EG_LAYERS; ++l) {
        const auto name = "blk." + std::to_string(LAYERS[l]) + ".engram_embd.weight";
        if (both && donor.find(name)) throw std::runtime_error("combined and per-layer GGUF Engram tensors: " + name);
        const auto& table = both ? *both : donor.t(name);
        const int64_t rows = both ? fp8.rows()[0] + fp8.rows()[1] : fp8.rows()[l];
        if ((table.type != T_Q6_K && table.type != T_Q8_0) || table.ne[0] != EG_DIM ||
            table.ne[1] != rows || table.ne[2] != 1 || table.ne[3] != 1)
            throw std::runtime_error("wrong GGUF Engram dtype or shape on " + table.name);
        const int64_t layer_base = offsets.at(l * EG_COLS);
        const auto row_bytes = table.row_bytes();
        for (int h = 0; h < EG_COLS; ++h) {
            const int i = l * EG_COLS + h;
            const auto start = offsets.at(i) - layer_base;
            for (const auto local : {start, start + primes.at(i) / 2, start + primes.at(i) - 1}) {
                const auto address = local + (both ? layer_base : 0);
                Tensor row;
                row.type = table.type;
                row.ne[0] = EG_DIM;
                row.data = table.data + address * row_bytes;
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
                    throw std::runtime_error("GGUF row differs at layer " + std::to_string(LAYERS[l]) + " head " +
                                             std::to_string(h) + " row " + std::to_string(local) +
                                             " (relative RMS error " + std::to_string(relative) + ")");
                worst = std::max(worst, relative);
            }
        }
    }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    const bool meta_only = argc == 4 && std::string_view(argv[1]) == "--meta";
    if (!meta_only && argc < 5) {
        std::fprintf(stderr, "usage: %s INDEX META CORE.gguf|LAYOUT.txt REFERENCE_ROWS.txt [DONOR.gguf ...]\n"
                             "       %s --meta META CORE.gguf|LAYOUT.txt\n", argv[0], argv[0]);
        return 2;
    }
    try {
        const auto core = core_layout(argv[3]);
        check_engram_meta(argv[2], core);
        std::puts("Engram token map, head primes, per-layer offsets and multipliers match the core metadata");
        if (!meta_only) {
            Fp8Engram fp8(argv[1]);
            check_raw(fp8, argv[4]);
            if (argc > 5) {
                const double worst = check_donor(fp8, core, Gguf(std::vector<std::string>(argv + 5, argv + argc)));
                std::printf("144 GGUF head boundary and interior rows match within quantization tolerance (worst relative RMS %.6f)\n", worst);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
