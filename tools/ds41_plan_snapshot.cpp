// CPU comparison driver. Compile this same file with the base and candidate ds41_model.cpp and gguf.cpp.
// The header-only sparse fixture supplies Tensor records to the ordinary Gguf load_plan API in both versions.
#include "ds41_model.hpp"
#include "model.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
namespace D = fnx::ds41;

void write_headers(const fnx::Layout& layout, const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
    put(uint32_t{0x46554747});  // GGUF v3, tensor index only
    put(uint32_t{3});
    put(uint64_t{layout.tensors.size()});
    put(uint64_t{0});
    size_t extent = 0;
    for (const auto& [name, tensor] : layout.tensors) {
        put(uint64_t{name.size()});
        out.write(name.data(), name.size());
        put(uint32_t{4});
        size_t elements = 1;
        for (auto dim : tensor.ne) {
            put(uint64_t(dim));
            elements *= size_t(dim);
        }
        put(tensor.type);
        put(uint64_t{0});  // every descriptor points into the same untouched sparse extent
        const auto type = fnx::type_info(tensor.type);
        extent = std::max(extent, elements / type.block * type.bytes);
    }
    if (!out) throw std::runtime_error("cannot write tensor index");
    const size_t header = (size_t(out.tellp()) + 31) / 32 * 32;
    out.close();
    if (!out) throw std::runtime_error("cannot close tensor index");
    std::filesystem::resize_file(path, header + extent);
}

void print(const D::LoadPlan& load) {
    auto& out = std::cout;
    out << "profile " << fnx::NCARD << ' ' << load.context << ' ' << load.lanes << '\n';
    for (const auto& st : load.model.stages)
        out << "stage " << st.lo << ' ' << st.hi << ' ' << st.card0 << ' ' << st.ncard << ' ' << st.resident << '\n';
    for (size_t layer = 0; layer < load.resident.size(); ++layer) {
        out << "resident " << layer << ' ';
        for (char hot : load.resident[layer]) out << int(hot);
        out << '\n';
    }
    for (size_t card = 0; card < load.memory.size(); ++card) {
        const auto& c = load.model.cards[card];
        const auto& m = load.memory[card];
        out << "card " << c.dev << ' ' << c.stage << ' ' << c.fb0 << ' ' << c.fb1 << ' ' << c.usable << ' ' << c.keep << ' '
            << c.expert << ' ' << c.room << '\n';
        out << "memory " << m.weights << ' ' << m.experts << ' ' << m.pages << ' ' << m.rings << ' ' << m.staging << ' '
            << m.scratch << ' ' << m.padding << ' ' << m.total() << '\n';
        for (const auto& s : load.slices[card])
            out << "slice " << s.name << ' ' << s.layer << ' ' << s.expert << ' ' << s.r0 << ' ' << s.rows << ' '
                << s.c0 << ' ' << s.cols << ' ' << s.bytes << ' ' << s.stack_shared_up << '\n';
    }
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: ds41_plan_snapshot LAYOUT_DIR SPARSE_FIXTURE.gguf");
        const std::string dir = argv[1];
        const auto main = fnx::read_layout(dir + "/unsloth-UD-Q4_K_XL.txt");
        const auto engram = fnx::read_layout(dir + "/maya-engram-Q6_K.txt");
        write_headers(main, argv[2]);
        const fnx::Gguf gguf(argv[2]);
        std::vector<D::Card> box;   // eight cards as they are served: two of 32 GB and two of 16 on either node, cut at layer 20
        for (int k = 0; fnx::NCARD == 8 && k < 8; ++k) box.push_back({k, k / 4, size_t(k % 4 < 2 ? 32 : 16) << 30});
        auto target = D::plan(main, &engram, nullptr, D::stages_for(fnx::NCARD, box.empty() ? D::L0_DEFAULT : 20), box);
        for (auto& card : target.cards) card.usable -= size_t(1) << 30;  // full engine's target allowance
        print(D::load_plan(target, gguf, 4096, 6));
        print(D::load_plan(target, gguf, 32768, 1));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ds41_plan_snapshot: " << e.what() << '\n';
        return 1;
    }
}
