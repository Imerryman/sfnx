#pragma once
// Compiled only into the isolated card proof executable.
#include <fstream>
#include <sstream>

namespace picture_bulk_proof {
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
