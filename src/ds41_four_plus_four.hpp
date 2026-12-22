// Host preflight for the eight-card DS41 engine. The same checks run on the
// production CUDA adapter and on a device-less inventory in ds41_contract_test.
#pragma once
#include "ds41_model.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
struct V100Info {
    std::string uuid, name;
    int major, minor, node;
    size_t bytes;
};

inline std::string gpu_uuid(const char* bytes) {
    constexpr char hex[] = "0123456789abcdef";
    std::string s = "GPU-";
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s += '-';
        const auto v = static_cast<unsigned char>(bytes[i]);
        s += hex[v >> 4];
        s += hex[v & 15];
    }
    return s;
}

inline std::array<std::string, 8> eight_uuids(const char* visible) {
    const std::string text = visible ? visible : "";
    std::array<std::string, 8> ids;
    // CUDA also accepts numeric ordinals and UUID prefixes. Neither pins
    // a physical board for this engine when non-target GPUs are present.
    if (text.size() != 8 * 41 - 1)
        throw std::runtime_error("ds41: 4+4 requires eight full GPU UUIDs in CUDA_VISIBLE_DEVICES");
    for (int i = 0; i < 8; ++i) {
        auto& id = ids[i];
        id = text.substr(i * 41, 40);
        if ((i && text[i * 41 - 1] != ',') || id.compare(0, 4, "GPU-"))
            throw std::runtime_error("ds41: invalid GPU UUID list");
        for (int j = 4; j < 40; ++j) {
            const char c = id[j];
            const bool dash = j == 12 || j == 17 || j == 22 || j == 27;
            if (dash ? c != '-' : !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                throw std::runtime_error("ds41: require canonical lowercase hexadecimal GPU UUID");
        }
        if (std::find(ids.begin(), ids.begin() + i, id) != ids.begin() + i)
            throw std::runtime_error("ds41: duplicate GPU UUID");
    }
    return ids;
}

inline size_t v100_class(size_t total) {
    constexpr size_t gib = size_t(1) << 30;
    for (size_t nominal : {16 * gib, 32 * gib})
        if (total >= nominal - gib && total <= nominal) return nominal;
    throw std::runtime_error("ds41: unexpected V100 memory size");
}

template<class Devices>
std::vector<Card> checked_islands(const char* visible, Devices& devices) {
    const auto ids = eight_uuids(visible);
    if (devices.count() != 8) throw std::runtime_error("ds41: expected exactly eight visible V100s");
    std::vector<Card> cards;
    for (int k = 0; k < 8; ++k) {
        const auto d = devices.info(k);
        if (d.uuid != ids[k] || d.major != 7 || d.minor != 0 || d.name.find("V100") == std::string::npos)
            throw std::runtime_error("ds41: V100 identity mismatch on logical CUDA " + std::to_string(k));
        if (d.node != k / 4)
            throw std::runtime_error("ds41: wrong or unknown NUMA node on logical CUDA " + std::to_string(k));
        cards.push_back({k, d.node, v100_class(d.bytes)});
    }
    // The engine enables every directed intra-stage edge before probing actual peer stores.
    for (int a = 0; a < 8; ++a)
        for (int b = 4 * (a / 4); b < 4 * (a / 4 + 1); ++b)
            if (a != b && !devices.peer(a, b))
                throw std::runtime_error("ds41: missing stage peer edge " + std::to_string(a) + " -> " + std::to_string(b));
    return cards;
}

// Clamp each card independently. The subsequent load_plan subtracts the
// draft reserve once and re-apportions the owner's FF split before ranking.
template<class Devices>
void reserve_eight(Plan& p, Devices& devices) {
    if (p.cards.size() != 8) throw std::runtime_error("ds41: incomplete 4+4 memory inventory");
    constexpr size_t allowance = size_t(1) << 30;
    for (auto& c : p.cards) {
        const auto [available, total] = devices.memory(c.dev);
        if (v100_class(total) != c.vram || available > total || std::min(available, c.usable) <= allowance)
            throw std::runtime_error("ds41: inconsistent or insufficient VRAM on logical CUDA " + std::to_string(c.dev));
        c.usable = std::min(available, c.usable) - allowance;
    }
}
}  // namespace fnx::ds41
