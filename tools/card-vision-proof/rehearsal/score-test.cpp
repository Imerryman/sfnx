#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {
constexpr int MAXT = 16, V = 256;
struct Model {
    struct Card { int dev, ff0, ff1; };
    int vocab = V;
    std::vector<Card> cards;
    std::vector<std::vector<char>> resident;
};
struct Engine {
    std::vector<int> prefetched, widths, previous;
    int resets = 0;
    void use_lane(int lane) { assert(lane == 0); }
    void reset() { ++resets; }
    void prefill(const std::vector<int>& ids) { prefetched = ids; }
    void window(const std::vector<int>& ids) {
        assert(!ids.empty() && ids.size() <= MAXT);
        widths.push_back(int(ids.size()));
        previous = ids;
    }
    std::vector<float> last_logits(int rows) {
        assert(rows == int(previous.size()));
        std::vector<float> logits(rows * V);
        for (int i = 0; i < rows; ++i) logits[i * V + (previous[i] + 1) % V] = 1;
        return logits;
    }
};
}
namespace sfnx {
std::string read_ids(const std::string& csv, int vocab, std::vector<int>& ids) {
    size_t begin = 0;
    while (begin < csv.size()) {
        const size_t end = csv.find(',', begin);
        const int id = std::stoi(csv.substr(begin, end - begin));
        if (id < 0 || id >= vocab) return "out-of-range token";
        ids.push_back(id);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return {};
}
}
#include "score.hpp"
int main() {
    constexpr int prompt = 19, greedy = 3;
    for (int forced : {0, 1, 15, 16, 17, 33}) {
        fnx::Model model;
        fnx::Engine engine;
        std::string csv;
        for (int i = 0; i < prompt + forced; ++i) {
            if (!csv.empty()) csv += ",";
            csv += std::to_string(i);
        }
        const auto response = card_vision_proof::score(
            "SCORE trial " + std::to_string(forced) + " 3 " + csv, model, engine);
        std::string expected = "SCORED trial " + std::to_string(forced + greedy) + " ";
        for (int i = 0; i < greedy; ++i) {
            if (i) expected += ",";
            expected += std::to_string(prompt + forced + i);
        }
        assert(response == expected);
        assert(engine.prefetched.size() == prompt - 1 && engine.prefetched.back() == prompt - 2);
        assert(engine.resets == 2);
        std::vector<int> widths;
        for (int i = 0; i < forced; i += fnx::MAXT) widths.push_back(std::min(fnx::MAXT, forced - i));
        widths.insert(widths.end(), greedy, 1);
        assert(engine.widths == widths);
        const auto path = std::string(std::getenv("SFNX_PROOF_DIR")) + "/trial.f32";
        std::ifstream bits(path, std::ios::binary);
        for (int row = 0; row < forced + greedy; ++row) {
            for (int id = 0; id < fnx::V; ++id) {
                float score = -1;
                assert(bits.read(reinterpret_cast<char*>(&score), sizeof(score)));
                assert(score == float(id == prompt + row));
            }
        }
        assert(bits.peek() == EOF);
    }
    std::cout << "PASS proof logits, greedy IDs and forced windows across all six boundaries\n";
}
