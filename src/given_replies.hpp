// Replies that are given beforehand, for a lab: two loads do the same work then, word for word, and only their time differs. The engine reads, drafts, checks, samples and moves its experts as
// ever. Only the word that stands at a place is the recorded one, and a draft stands where it is that word.
//
//   FNX_REPLIES_OUT=FILE   a line for each reply that has ended: its prompt's key, how many words it has, how it ended (stop, length, cancel) and their ids, the ending one too
//   FNX_REPLIES_IN=FILE    such a file, read at the start: every request has to be in it, and has the words that stand there
//   FNX_REPLIES_CONFIRM=1  beside either, or the engine does not start: one variable that leaks into a service's environment must not put words into anybody's mouth
//
// A prompt has one reply. While they are written down, one that comes again has the reply it had the first time, for drawn words are others each time. Two that are asked at once may still differ. Then
// one has to be the beginning of the other, cut there by its client: else the file is of no use, for nobody can say which is whose.
#pragma once
#ifndef SFNX_SERVER_TEST   // (its stand-in has Finish and finish_name)
#include "session.hpp"
#endif

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fnx {

// FNV-1a over each number's four bytes, the lowest first
template <class It> uint64_t fnv(It first, It last, uint64_t h = 0xcbf29ce484222325ull) {
    for (; first != last; ++first)
        for (int b = 0; b < 4; ++b) h = (h ^ (((uint32_t) *first >> (8 * b)) & 0xff)) * 0x100000001b3ull;
    return h;
}

// the first 16 characters of a text's SHA-256
inline std::string sha256_16(const std::string& text) {
    static constexpr uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto turn = [](uint32_t x, int n) { return x >> n | x << (32 - n); };
    std::string m = text + '\x80';
    while (m.size() % 64 != 56) m += '\0';
    for (int i = 56; i >= 0; i -= 8) m += (char) ((uint64_t) text.size() * 8 >> i);
    for (size_t at = 0; at < m.size(); at += 64) {
        uint32_t w[64], v[8];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = 0;
            for (size_t b = 0; b < 4; ++b) w[i] = w[i] << 8 | (unsigned char) m[at + 4 * i + b];
        }
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + w[i - 7] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) + (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const uint32_t a = v[7] + (turn(v[4], 6) ^ turn(v[4], 11) ^ turn(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
            const uint32_t b = (turn(v[0], 2) ^ turn(v[0], 13) ^ turn(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += a, v[0] = a + b;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    char out[17];
    std::snprintf(out, sizeof out, "%08x%08x", h[0], h[1]);
    return out;
}

struct GivenReply {
    std::vector<int> words;
    Finish end = Finish::stop;
    bool asked = false;
};

// A window's words for a lane whose reply is given and has `at` of them already. rows: the lane's rows, its own and then its drafts. oi: each row's pick, made as ever, which the given words replace.
// -> how many the window gives. 0: it has them all already. That is a cancelled reply whose client leaves a little later this time: the picks stand, and nobody reads them.
inline int give_words(const std::vector<int>& words, size_t at, const int* rows, int n, std::vector<int>& oi) {
    int a = 0;
    while (a < n && at + (size_t) a < words.size() && (a == 0 || rows[a] == oi[(size_t) a - 1])) oi[(size_t) a] = words[at + (size_t) a], ++a;
    return a;
}

class LabReplies {
public:
    // null: neither is set. ends: whether a word ends a reply
    static std::unique_ptr<LabReplies> from_env(int vocab, const std::function<bool(int)>& ends) {
        const char *in = std::getenv("FNX_REPLIES_IN"), *out = std::getenv("FNX_REPLIES_OUT"), *sure = std::getenv("FNX_REPLIES_CONFIRM");
        if (!in && !out) return nullptr;
        if (!sure || std::string(sure) != "1")
            throw std::runtime_error("FNX_REPLIES_IN and FNX_REPLIES_OUT are a lab's (replies given beforehand): set FNX_REPLIES_CONFIRM=1 beside them, or unset them");
        std::unique_ptr<LabReplies> r(new LabReplies);
        if (in) r->load(in, vocab, ends);
        if (out && !(r->out_ = std::fopen(out, "wx"))) throw std::runtime_error(std::string("FNX_REPLIES_OUT: cannot make ") + out + " (it must not be there yet)");
        return r;
    }
    ~LabReplies() { if (out_) std::fclose(out_); }
    LabReplies(const LabReplies&) = delete;
    LabReplies& operator=(const LabReplies&) = delete;

    // Some of its lines in the log are read by the bench's scoring, word for word: loaded(), what ended() says of a reply that was given or written down, and the first one at the end
    bool gives() const { return gives_; }
    const std::string& loaded() const { return loaded_; }   // what the file has, for the log

    // The reply to a request with this prompt; null: its own. Throws what is wrong with the request, before anything of it is read.
    const GivenReply* reply_to(uint64_t key, int max_new) {
        if (!gives_) {
            const auto it = written_.find(key);
            return it != written_.end() && fits(it->second, max_new) ? &it->second : nullptr;
        }
        const auto it = given_.find(key);
        if (it == given_.end()) {
            ++missing_;
            throw std::runtime_error("the prompt " + hex(key) + " is not in FNX_REPLIES_IN: this load is void");
        }
        GivenReply& r = it->second;
        if (!fits(r, max_new)) {
            ++missing_;
            throw std::runtime_error("the reply to prompt " + hex(key) + " in FNX_REPLIES_IN has " + std::to_string(r.words.size()) + " words (" + finish_name(r.end) + "), the request's limit is " +
                                     std::to_string(max_new) + ": this load is void");
        }
        r.asked = true;
        return &r;
    }

    // A request is over: `words` is its reply. prompt: how many tokens that has. given: what reply_to said. -> lines for the log, each behind "sfnx: slot N "
    std::vector<std::string> ended(uint64_t key, size_t prompt, std::vector<int> words, Finish end, const GivenReply* given) {
        const std::string which = std::to_string(words.size()) + " tokens, prompt " + std::to_string(prompt) + " tokens, key " + hex(key);   // (one like it must not pass for another)
        std::vector<std::string> said;
        if (given && gives_) {
            const size_t own = words.size() > given->words.size() ? words.size() - given->words.size() : 0;
            ++requests_, words_ += (long) words.size(), own_ += (long) own;
            said.push_back("reply from the file: " + which);
            if (words.size() < given->words.size()) said.push_back("fixed reply cut short, its client left: it has " + std::to_string(given->words.size()) + " tokens");
            if (own) said.push_back("fixed reply was a cancelled one, and its client left later this time: the last " + std::to_string(own) + " tokens are the engine's own");
        } else if (given) said.push_back("fixed replies: this prompt came before and has the reply it had then, " + std::to_string(given->words.size()) + " tokens");
        if (out_) {
            said.push_back("reply written: " + which);
            const GivenReply r{std::move(words), end};
            const Put is = put(written_, key, r);
            if (is != Put::same) {   // (two that differ stand there both: then the file is refused as well)
                std::fprintf(out_, "%s %zu %s ", hex(key).c_str(), r.words.size(), finish_name(end));
                for (size_t i = 0; i < r.words.size(); ++i) std::fprintf(out_, i ? ",%d" : "%d", r.words[i]);
                std::fprintf(out_, r.words.empty() ? "-\n" : "\n");
                std::fflush(out_);
            }
            if (is == Put::clash) {
                ++clashes_;
                said.push_back("fixed replies: prompt " + hex(key) + " has a second reply that is another one: THIS FILE IS OF NO USE");
            }
        }
        return said;
    }

    // for the log, when all is over
    std::vector<std::string> summary() const {
        std::vector<std::string> s;
        if (gives_) {
            long idle = 0;
            for (const auto& [key, r] : given_) idle += !r.asked;
            s.push_back("replies from the file: " + std::to_string(requests_) + " of " + std::to_string(requests_ + missing_) + " requests, " + std::to_string(words_) + " tokens; not in it: " +
                        std::to_string(missing_));
            s.push_back("fixed replies never asked for: " + std::to_string(idle) + "; tokens of the engine's own behind cancelled ones: " + std::to_string(own_));
        }
        if (out_) {
            long words = 0, cancelled = 0;
            for (const auto& [key, r] : written_) words += (long) r.words.size(), cancelled += r.end == Finish::cancel;
            s.push_back("fixed replies written: " + std::to_string(written_.size()) + " replies, " + std::to_string(words) + " tokens; cancelled: " + std::to_string(cancelled));
            if (clashes_) s.push_back("fixed replies: " + std::to_string(clashes_) + " came twice and differ: THIS FILE IS OF NO USE");
        }
        return s;
    }

    static std::string hex(uint64_t key) {
        char b[17];
        std::snprintf(b, sizeof b, "%016" PRIx64, key);
        return b;
    }

private:
    using Map = std::unordered_map<uint64_t, GivenReply>;
    LabReplies() = default;
    Map given_, written_;
    std::FILE* out_ = nullptr;
    bool gives_ = false;
    std::string loaded_;
    long requests_ = 0, words_ = 0, own_ = 0, missing_ = 0, clashes_ = 0;

    // whether the reply can end as it did with the request's limit
    static bool fits(const GivenReply& r, int max_new) {
        return (int) r.words.size() <= max_new && (r.end != Finish::length || (int) r.words.size() == max_new);
    }
    // more: the first one to this prompt, or more of it than there was. clash: another one than there is
    enum class Put { more, same, clash };
    static Put put(Map& m, uint64_t key, GivenReply r) {
        const auto [it, fresh] = m.try_emplace(key, r);
        if (fresh) return Put::more;
        GivenReply& have = it->second;
        const bool longer = r.words.size() > have.words.size() || (r.words.size() == have.words.size() && have.end == Finish::cancel && r.end != Finish::cancel);
        const GivenReply &a = longer ? have : r, &b = longer ? r : have;   // a: the shorter one
        if (!std::equal(a.words.begin(), a.words.end(), b.words.begin()) || (a.end != Finish::cancel && (a.end != b.end || a.words.size() != b.words.size()))) return Put::clash;
        if (!longer) return Put::same;
        have = std::move(r);
        return Put::more;
    }

    void load(const std::string& path, int vocab, const std::function<bool(int)>& ends) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("FNX_REPLIES_IN: cannot open " + path);
        const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        long n = 0, words = 0;
        std::istringstream lines(all);
        for (std::string line; std::getline(lines, line);) {
            const std::string at = "FNX_REPLIES_IN: " + path + ", line " + std::to_string(++n) + ": ";
            std::istringstream is(line);
            std::string key, end, ids, more;
            size_t count = 0;
            if (!(is >> key >> count >> end >> ids) || (is >> more) || key.size() != 16 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::runtime_error(at + "not a key, a count, an end and that many ids");
            GivenReply r;
            r.end = end == "stop" ? Finish::stop : end == "length" ? Finish::length : Finish::cancel;
            if (end != finish_name(r.end)) throw std::runtime_error(at + "ends by \"" + end + "\"");
            if (ids != "-") {
                std::istringstream v(ids);
                for (std::string x; std::getline(v, x, ',');) {
                    char* rest = nullptr;
                    const long t = std::strtol(x.c_str(), &rest, 10);
                    if (x.empty() || *rest || t < 0 || t >= vocab) throw std::runtime_error(at + "\"" + x + "\" is not a token");
                    if (!r.words.empty() && ends(r.words.back())) throw std::runtime_error(at + "goes on behind a word that ends a reply");
                    r.words.push_back((int) t);
                }
            }
            if (r.words.size() != count || (r.end != Finish::cancel && !count)) throw std::runtime_error(at + std::to_string(r.words.size()) + " words and not " + std::to_string(count));
            if (r.end != Finish::cancel && ends(r.words.back()) != (r.end == Finish::stop)) throw std::runtime_error(at + "its last word and its end do not go together");
            if (put(given_, std::strtoull(key.c_str(), nullptr, 16), std::move(r)) == Put::clash) throw std::runtime_error(at + "prompt " + key + " has another reply already: nobody can say which is whose");
        }
        for (const auto& [key, r] : given_) words += (long) r.words.size();
        if (given_.empty()) throw std::runtime_error("FNX_REPLIES_IN: " + path + " has no replies");
        gives_ = true;
        loaded_ = "fixed replies: " + std::to_string(given_.size()) + " replies, " + std::to_string(words) + " tokens, checksum " + sha256_16(all);
    }
};

}  // namespace fnx
