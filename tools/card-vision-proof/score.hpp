// Test-only commands for scoring on the same model load as the mixed API run.
#pragma once

#include <sstream>

namespace card_vision_proof {
inline std::string score(const std::string& line, fnx::Model& model, fnx::Engine& engine) {
    std::istringstream input(line);
    std::string command, name, csv, extra;
    int force = 0, greedy = 0;
    if (!(input >> command >> name >> force >> greedy >> csv) || input >> extra ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != std::string::npos ||
        force < 0 || greedy < 1 || greedy > 32)
        throw std::runtime_error("invalid proof score request");
    std::vector<int> tokens;
    if (auto error = sfnx::read_ids(csv, model.vocab, tokens); !error.empty())
        throw std::runtime_error(error);
    if (size_t(force) >= tokens.size())
        throw std::runtime_error("proof score needs a prompt before the forced tokens");
    const char* dir = std::getenv("SFNX_PROOF_DIR");
    if (!dir) throw std::runtime_error("proof score needs SFNX_PROOF_DIR");
    const std::string path = std::string(dir) + "/" + name + ".f32";
    std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wb"), &std::fclose);
    if (!file) throw std::runtime_error("cannot write " + path);

    engine.use_lane(0);
    engine.reset();
    const size_t body = tokens.size() - size_t(force);
    if (body > 1) engine.prefill(std::vector<int>(tokens.begin(), tokens.begin() + body - 1));
    engine.window({tokens[body - 1]});
    std::string answer;
    for (int row = 0; row < force + greedy; ++row) {
        const auto logits = engine.last_logits(1);
        if (logits.size() != size_t(model.vocab) ||
            std::fwrite(logits.data(), sizeof(float), logits.size(), file.get()) != logits.size())
            throw std::runtime_error("proof could not write one complete logit row");
        const int id = row < force ? tokens[body + size_t(row)] :
                       int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (row >= force) answer += (answer.empty() ? "" : ",") + std::to_string(id);
        if (row + 1 < force + greedy) engine.window({id});
    }
    if (std::fclose(file.release()) != 0) throw std::runtime_error("cannot close " + path);
    engine.reset();
    return "SCORED " + name + " " + std::to_string(force + greedy) + " " + answer;
}

inline void plan(const fnx::Model& model) {
    const char* dir = std::getenv("SFNX_PROOF_DIR");
    if (!dir) throw std::runtime_error("proof plan needs SFNX_PROOF_DIR");
    const std::string path = std::string(dir) + "/placement.txt";
    std::ofstream out(path);
    for (const auto& c : model.cards) out << c.dev << ' ' << c.ff0 << ' ' << c.ff1 << '\n';
    for (const auto& r : model.resident) {
        for (char id : r) out << (id ? '1' : '0');
        out << '\n';
    }
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
}
}  // namespace card_vision_proof
