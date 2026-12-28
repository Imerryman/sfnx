// Stage-local loader validation. --plan never opens a CUDA context.
#include "../src/ds41_four_plus_four.hpp"
#include "../src/ds41_engram_source.hpp"
#include "../src/ds41_model.hpp"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <set>
using namespace fnx;
using namespace fnx::ds41;
namespace {
int number(const std::string& s) {
    size_t n = 0;
    int v = std::stoi(s, &n);
    if (n != s.size() || v < 0) throw std::runtime_error("invalid number: " + s);
    return v;
}
void print(const LoadPlan& p, int l0) {
    for (size_t k = 0; k < p.memory.size(); ++k) {
        const auto& c = p.model.cards[k];
        const auto& m = p.memory[k];
        std::printf(
            "memory L0=%d stage=%d card=%zu blocks=%d context=%d lanes=%d weights=%zu experts=%zu pages=%zu rings=%zu staging=%zu "
            "scratch=%zu padding=%zu total=%zu resident=%lld\n",
            l0, c.stage, k, c.fb1 - c.fb0, p.context, p.lanes, m.weights, m.experts, m.pages, m.rings, m.staging, m.scratch, m.padding,
            m.total(), (long long)p.model.stages[c.stage].resident);
    }
}
// Eight cards as the engine takes them: node 0's four and then node 1's, in CUDA_VISIBLE_DEVICES' order, each of the size it reports (which makes no
// context). A plan alone, on a box without them, is for two of 32 GB and two of 16 on either node.
std::vector<Card> eight_cards(bool plan_only) {
    std::vector<Card> cards;
    if (FNX_NCARD != 8) return cards;
    int n = 0;
    const bool here = cudaGetDeviceCount(&n) == cudaSuccess && n == 8;
    if (!here && !plan_only) throw std::runtime_error("a stage of eight cards is loaded where all eight are visible");
    for (int k = 0; k < 8; ++k) {
        cudaDeviceProp d{};
        d.totalGlobalMem = size_t(k % 4 < 2 ? 32 : 16) << 30;
        if (here && cudaGetDeviceProperties(&d, k) != cudaSuccess) throw std::runtime_error("no properties of card " + std::to_string(k));
        cards.push_back({k, k / 4, v100_class(d.totalGlobalMem)});
    }
    return cards;
}
}  // namespace
int main(int argc, char** argv) {
    try {
        int stage = FNX_NCARD == 4 ? 0 : 1, l0 = FNX_NCARD == 8 ? 20 : 27, context = 32768, lanes = 6;
        bool plan_only = false, fill = false;
        std::string rankfile, coldfile;
        std::vector<std::string> mf, ef;
        std::vector<std::string>* at = nullptr;
        std::vector<int> devices;
        for (int a = 1; a < argc; ++a) {
            std::string w = argv[a];
            if (w == "--main")
                at = &mf;
            else if (w == "--engram")
                at = &ef;
            else if (w == "--plan") {
                plan_only = true;
                at = nullptr;
            } else if (w == "--fill-cold") {
                fill = true;
                at = nullptr;
            } else if (w == "--stage" || w == "--l0" || w == "--context" || w == "--lanes" || w == "--rank" || w == "--cold-ranges" ||
                       w == "--devices") {
                if (++a == argc) throw std::runtime_error("missing argument: " + w);
                std::string v = argv[a];
                at = nullptr;
                if (w == "--stage")
                    stage = number(v);
                else if (w == "--l0")
                    l0 = number(v);
                else if (w == "--context")
                    context = number(v);
                else if (w == "--lanes")
                    lanes = number(v);
                else if (w == "--rank")
                    rankfile = v;
                else if (w == "--cold-ranges")
                    coldfile = v;
                else {
                    std::stringstream ss(v);
                    std::string x;
                    while (std::getline(ss, x, ',')) devices.push_back(number(x));
                }
            } else if (w.compare(0, 2, "--") == 0 || !at)
                throw std::runtime_error("unknown argument: " + w);
            else
                at->push_back(w);
        }
        if (mf.empty())
            throw std::runtime_error(
                "usage: ds41_load_test --main SHARD... --engram FILE... [--stage 0|1 --l0 LAYER --devices 0,1 --context 32768 --lanes 6 "
                "--plan --rank FILE --cold-ranges FILE --fill-cold]");
        if (std::any_of(ef.begin(), ef.end(), engram_index_path))
            throw std::runtime_error("--engram requires GGUF donors. Use bin/ds41_engram_check --scan INDEX for FP8 tables.");
        if (mf.size() == 1) mf = split_shards_present(mf[0]);
        Gguf main(mf);
        std::unique_ptr<Gguf> engram;
        if (!ef.empty()) engram = std::make_unique<Gguf>(ef);
        const auto ml = layout_of(main);
        Layout el;
        if (engram) el = layout_of(*engram);
        std::vector<ExpertId> rank;
        if (!rankfile.empty()) {
            std::ifstream f(rankfile);
            if (!f) throw std::runtime_error("cannot open rank file");
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream row(line);
                ExpertId id;
                std::string extra;
                if (!(row >> id.layer >> id.expert) || row >> extra) throw std::runtime_error("rank: expected layer expert per line");
                rank.push_back(id);
                if (rank.size() > NL * NEXP) throw std::runtime_error("rank: too many entries");
            }
        }
        const auto cards = eight_cards(plan_only);
        auto make = [&](int split) {
            return load_plan(plan(ml, engram ? &el : nullptr, nullptr, stages_for(FNX_NCARD, split), cards), main, context, lanes, rank);
        };
        if (const int n = empty_experts(plan(ml, engram ? &el : nullptr, nullptr, stages_for(FNX_NCARD, l0), cards), main)) std::printf("empty experts: %d, nothing but zeros in the file\n", n);
        if (plan_only) {
            for (int split : {l0 - 1, l0, l0 + 1})
                if (FNX_NCARD != 8 || split >= 20) print(make(split), split);   // (the second stage begins at 20 or later there)
            return 0;
        }
        auto p = make(l0);
        print(p, l0);
        EngramView ev(p.model, main, engram.get());
        for (int l = 0; l < EG_LAYERS; ++l)
            for (int h = 0; h < EG_COLS; ++h) {
                (void)ev.row(l, h, 0);
                (void)ev.row(l, h, ev.sizes[l * EG_COLS + h] - 1);
            }
        std::puts("Engram: 48 head offset ranges PASS (mmap, no table read)");
        const auto& st = p.model.stages.at(stage);
        if (devices.empty())
            for (int i = 0; i < st.ncard; ++i) devices.push_back(FNX_NCARD == 8 ? st.card0 + i : i);
        for (int i = 0; FNX_NCARD == 8 && i < st.ncard; ++i)
            if (size_t(st.ncard) != devices.size() || devices[size_t(i)] != st.card0 + i) throw std::runtime_error("of eight cards a stage has its own");
        const auto cold = cold_ranges(p, main, stage);
        std::printf("cold: %zu experts, %zu file ranges; ranking %s; arena %s\n", cold.size() / 3, cold.size(),
                    rankfile.empty() ? "expert-major then layer (deterministic)" : rankfile.c_str(), fill ? "fill" : "deferred");
        if (!coldfile.empty()) {
            std::ofstream f(coldfile);
            if (!f) throw std::runtime_error("cannot write cold ranges");
            for (const auto& r : cold)
                f << r.layer << ' ' << r.expert << ' ' << r.matrix << ' ' << main.shard_path(r.shard) << ' ' << r.offset << ' ' << r.bytes
                  << '\n';
            f.close();
            if (!f) throw std::runtime_error("cold ranges write failed");
        }
        std::unique_ptr<cpu::NumaArena> arena;
        if (fill) {
            arena = fill_cold(p, main, stage, cpu::topology().nodes);
            std::printf("%s\n", arena->describe().c_str());
        }
        const auto begin = std::chrono::steady_clock::now();
        CardLoader loader(p, main, stage, devices);
        std::printf("load seconds %.3f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
        for (const auto& c : loader.cards)
            std::printf("allocated card=%d device=%d planned=%zu free_before=%zu free_after=%zu delta=%zu\n", c.logical, c.device,
                        c.memory.total(), c.free_before, c.free_after, c.free_before - c.free_after);
        loader.verify(main);
        std::puts("ds41_load_test: PASS");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_load_test: %s\n", e.what());
        return 1;
    }
}
