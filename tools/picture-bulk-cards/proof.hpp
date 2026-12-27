#pragma once
// Compiled only into the isolated card proof executable.
#include "../src/ds41_runtime.hpp"
#include <fstream>
#include <sstream>

namespace picture_bulk_proof {
inline std::string move(fnx::Model& model, fnx::Engine& engine, const std::string& csv) {
    std::vector<int> tokens;
    if (const auto error = sfnx::read_ids(csv, model.vocab, tokens); !error.empty())
        throw std::runtime_error(error);
    if (tokens.size() < 96 || tokens.size() > 160)
        throw std::runtime_error("invalid picture proof move prompt length");
    engine.reset();
    const auto& placement = model.ds41_rt->plan.resident;
    const auto original = placement;
    const auto before = engine.experts_moved();
    engine.hold_experts(false);
    // The text read gate heats the pool with sixteen five-row windows,
    // then holds it and finishes any outstanding swaps with single rows.
    for (int p = 0; p < 80; p += 5)
        engine.window(std::vector<int>(tokens.begin() + p, tokens.begin() + p + 5));
    engine.hold_experts(true);
    for (size_t p = 80; p < tokens.size(); ++p) engine.window({tokens[p]});
    const auto after = engine.experts_moved();
    int changed = 0;
    for (size_t layer = 0; layer < original.size(); ++layer)
        for (size_t expert = 0; expert < original[layer].size(); ++expert)
            changed += !original[layer][expert] && placement[layer][expert];
    engine.reset();
    return "VPMOVE " + std::to_string(changed) + " " + std::to_string(after[0] - before[0]) +
           " " + std::to_string(after[1] - before[1]);
}

inline std::string path(const std::string& name) {
    if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string::npos)
        throw std::runtime_error("invalid picture proof file name");
    const char* dir = std::getenv("SFNX_PROOF_DIR");
    if (!dir) throw std::runtime_error("SFNX_PROOF_DIR is required");
    return std::string(dir) + "/" + name;
}

inline std::string score(fnx::Model& model, fnx::Engine& engine, const std::string& name, const std::string& ids, int greedy) {
    std::vector<int> tokens;
    if (const auto error = sfnx::read_ids(ids, model.vocab, tokens); !error.empty()) throw std::runtime_error(error);
    if (tokens.empty() || tokens.size() > 3001 || greedy < 0 || greedy > 32)
        throw std::runtime_error("invalid picture proof continuation");
    std::ofstream out(path(name) + ".f32", std::ios::binary);
    const auto logits = [&](int count) {
        const auto rows = engine.last_logits(count);
        if (rows.size() != size_t(count) * model.vocab) throw std::runtime_error("short pictured logit row");
        out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(float));
    };
    for (size_t start = 0; start + 1 < tokens.size();) {
        const size_t end = std::min(start + fnx::MAXT, tokens.size() - 1);
        engine.window(std::vector<int>(tokens.begin() + start, tokens.begin() + end));
        logits(int(end - start));
        start = end;
    }
    int token = tokens.back();
    std::string answer = "";
    for (int i = 0; i < greedy; ++i) {
        token = engine.window({token}).at(0);
        logits(1);
        answer += " " + std::to_string(token);
    }
    out.close();
    if (!out) throw std::runtime_error("cannot write picture proof logits");
    return "VPSCORE " + name + " " + std::to_string(tokens.size() - 1) + answer;
}
} // namespace picture_bulk_proof
