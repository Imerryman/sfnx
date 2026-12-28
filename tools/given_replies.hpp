// The length-limited subset of given_lab.py's reply files. Only fnx_run's arms lab reads them.
#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fnx {
class ArmsReplies {
public:
    static uint64_t key(const std::vector<int>& tokens, int end) {
        uint64_t hash = 0xcbf29ce484222325ull;
        for (int i = 0; i < end; ++i)
            for (int byte = 0; byte < 4; ++byte)
                hash = (hash ^ ((uint32_t(tokens[size_t(i)]) >> (8 * byte)) & 255)) * 0x100000001b3ull;
        return hash;
    }

    ArmsReplies() {
        const char* path = std::getenv("FNX_REPLIES_IN");
        const char* confirm = std::getenv("FNX_REPLIES_CONFIRM");
        if (!path || !*path || !confirm || std::string(confirm) != "1")
            throw std::runtime_error("arms: set FNX_REPLIES_IN and FNX_REPLIES_CONFIRM=1 for recorded replies");
        std::ifstream file(path);
        if (!file) throw std::runtime_error(std::string("arms: cannot open FNX_REPLIES_IN ") + path);
        int number = 0;
        for (std::string line; std::getline(file, line);) {
            const std::string where = "FNX_REPLIES_IN line " + std::to_string(++number);
            std::istringstream fields(line);
            std::string hash, end, csv, extra;
            int count = 0;
            if (!(fields >> hash >> count >> end >> csv) || fields >> extra || hash.size() != 16 ||
                count < 1 || end != "length" || csv.back() == ',')
                throw std::runtime_error(where + ": expected KEY COUNT length IDS");
            uint64_t prompt;
            const auto [next, error] = std::from_chars(hash.data(), hash.data() + hash.size(), prompt, 16);
            if (error != std::errc{} || next != hash.data() + hash.size())
                throw std::runtime_error(where + ": invalid prompt key");
            std::vector<int> words;
            std::istringstream ids(csv);
            for (std::string value; std::getline(ids, value, ',');) {
                int token;
                const auto [rest, err] = std::from_chars(value.data(), value.data() + value.size(), token);
                if (err != std::errc{} || rest != value.data() + value.size() || token < 0 || token >= 129280 || token == 1)
                    throw std::runtime_error(where + ": invalid continuation token");
                words.push_back(token);
            }
            if (words.size() != size_t(count) || !replies_.emplace(prompt, std::move(words)).second)
                throw std::runtime_error(where + ": wrong count or repeated prompt");
        }
        if (!file.eof() || replies_.empty()) throw std::runtime_error("arms: unable to read recorded replies");
    }

    const std::vector<int>& at(const std::vector<int>& text, int anchor, int words) const {
        auto it = replies_.find(key(text, anchor));
        if (it == replies_.end() || it->second.size() < size_t(words) ||
            size_t(anchor) + it->second.size() > text.size() ||
            !std::equal(it->second.begin(), it->second.end(), text.begin() + anchor))
            throw std::runtime_error("arms: missing, short or mismatched recorded reply at " + std::to_string(anchor));
        return it->second;
    }
private:
    std::unordered_map<uint64_t, std::vector<int>> replies_;
};
}
