// The divergence base's reader and measures (tools/kld_base.hpp) on a small file made here, written the way llama.cpp's
// log_softmax writes its rows: the rows come back at their places, the same logits are at no distance, others at the distance
// a direct sum over the vocabulary gives, what lies more than 16 below is left out, and a file that is not whole is refused.
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>

#include "kld_base.hpp"

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void refused(const std::function<void()>& f, const std::string& part) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return check(std::string(e.what()).find(part) != std::string::npos, std::string("refused, but with: ") + e.what());
    }
    check(false, "not refused: " + part);
}
std::vector<uint16_t> packed(const std::vector<float>& logits) {   // perplexity.cpp, log_softmax with a log_prob
    const float mx = *std::max_element(logits.begin(), logits.end()), mn = std::max(*std::min_element(logits.begin(), logits.end()), mx - 16);
    double sum = 0;
    for (float v : logits) sum += std::exp(v - mx);
    const float head[2] = {(mx - mn) / 65535.f, mn - mx - (float) std::log(sum)};
    std::vector<uint16_t> r(2 * ((logits.size() + 1) / 2) + 4);
    std::memcpy(r.data(), head, 8);
    for (size_t i = 0; i < logits.size(); ++i) r[4 + i] = logits[i] > mn ? (uint16_t) std::lround((logits[i] - mn) / head[0]) : 0;
    return r;
}
std::vector<double> softmax(const std::vector<float>& l) {
    std::vector<double> p;
    double sum = 0;
    for (float v : l) p.push_back(std::exp((double) v)), sum += p.back();
    for (double& v : p) v /= sum;
    return p;
}
}  // namespace

int main() {
    try {
        std::mt19937 rng(4);
        std::normal_distribution<float> gauss(0.f, 2.f);
        char path[] = "/tmp/kld_base_test.XXXXXX";
        const int fd = mkstemp(path);
        check(fd >= 0, "a file to write");
        long rows = 0;
        for (const int vocab : {50, 51}) {   // an odd vocabulary's rows are filled up
            const int32_t head[3] = {17, vocab, 3};
            std::vector<int32_t> tokens;
            for (int i = 0; i < 17 * 3; ++i) tokens.push_back((int) (rng() % (unsigned) vocab));
            std::vector<std::vector<float>> logits;
            std::FILE* f = std::fopen(path, "wb");
            std::fwrite("_logits_", 1, 8, f), std::fwrite(head, 4, 3, f), std::fwrite(tokens.data(), 4, tokens.size(), f);
            for (int i = 0; i < 3 * 8; ++i) {
                std::vector<float> l;
                for (int v = 0; v < vocab; ++v) l.push_back(gauss(rng) - (i % 5 == 0 && v % 7 == 0 ? 25.f : 0.f));   // some far below the rest
                const auto r = packed(l);
                std::fwrite(r.data(), 2, r.size(), f);
                logits.push_back(l);
            }
            std::fclose(f);
            const kld::Base b(path);
            check(b.n_ctx == 17 && b.n_vocab == vocab && b.n_chunk == 3 && b.first() == 8 && b.rows() == 8, "the header");
            std::vector<std::vector<kld::Score>> pieces;
            for (int c = 0; c < 3; ++c) {
                const std::vector<int> text = b.piece(c);
                check(text == std::vector<int>(tokens.begin() + 17 * c, tokens.begin() + 17 * (c + 1)), "a piece's tokens");
                pieces.emplace_back();
                for (int r = 0; r < b.rows(); ++r, ++rows) {
                    const std::vector<float>& l = logits[(size_t) (c * 8 + r)];
                    const auto row = b.row(c, r);
                    const int next = text[(size_t) (b.first() + r + 1)];
                    const kld::Score same = kld::score(row, l.data(), vocab, next);
                    check(std::abs(same.kld) < 2e-4 && same.same_top && std::abs(same.nll - same.nll_base) < (l[(size_t) next] < -12.f ? 30 : 1e-3), "the same logits: " + std::to_string(same.kld));
                    std::vector<float> other(l);
                    for (float& v : other) v += 0.3f * gauss(rng);
                    const kld::Score s = kld::score(row, other.data(), vocab, next);
                    const auto p = softmax(l), q = softmax(other);
                    double want = 0;
                    for (int v = 0; v < vocab; ++v)
                        if (std::log(p[(size_t) v]) > -16) want += p[(size_t) v] * std::log(p[(size_t) v] / q[(size_t) v]);
                    check(std::abs(s.kld - want) < 3e-4 && std::abs(s.nll + std::log(q[(size_t) next])) < 1e-5, "other logits: " + std::to_string(s.kld) + ", by hand " + std::to_string(want));
                    check(s.same_top == (std::max_element(p.begin(), p.end()) - p.begin() == std::max_element(q.begin(), q.end()) - q.begin()), "the likeliest token");
                    pieces.back().push_back(s);
                }
            }
            const kld::Summary all = kld::summary(pieces);
            double mean = 0;
            for (const auto& p : pieces)
                for (const auto& s : p) mean += s.kld / 24;
            check(all.rows == 24 && std::abs(all.kld - mean) < 1e-12 && all.kld_err > 0 && all.median <= all.p99 && all.ppl > 1, "the summary");
            std::vector<float> bad(logits[0]);
            bad[3] = std::nanf("");
            refused([&] { kld::score(b.row(0, 0), bad.data(), vocab, 0); }, "NaN");
            auto spoilt = b.row(0, 0);
            const float none = std::nanf("");
            std::memcpy(spoilt.data(), &none, 4);
            refused([&] { kld::score(spoilt, logits[0].data(), vocab, 0); }, "a row of the base");
            refused([&] { b.row(3, 0); }, "no row");
            refused([&] { b.row(0, 8); }, "no row");
            const auto put = [&](int32_t v, long at) { check(::pwrite(fd, &v, 4, at) == 4, "spoil the file"); };
            put(vocab, 20 + 4 * 5), refused([&] { kld::Base x(path); }, "token " + std::to_string(vocab));
            put(-1, 20 + 4 * 5), refused([&] { kld::Base x(path); }, "token -1");
            put(tokens[5], 20 + 4 * 5), kld::Base(path).row(2, 7);
            for (const auto& [at, was] : {std::pair<long, int32_t>{8, 17}, {12, vocab}, {16, 3}}) {   // sizes no such file has, and one more than this one's
                put(INT32_MAX, at), refused([&] { kld::Base x(path); }, "pieces");
                put(-was, at), refused([&] { kld::Base x(path); }, "pieces");
                put(was + 2, at), refused([&] { kld::Base x(path); }, "by its own header");
                put(was, at);
            }
            check(::truncate(path, (long) (20 + tokens.size() * 4 + 100)) == 0, "cut the file short");
            refused([&] { kld::Base x(path); }, "by its own header");
        }
        // most of a real vocabulary is far below the likeliest tokens, and the file says -16 for all of it: counted, that would be a distance of 0.09 here
        std::vector<float> wide(200000, -20.f);
        for (int i = 0; i < 10; ++i) wide[(size_t) i * 1000] = -0.3f * (float) i;
        const kld::Score far = kld::score(packed(wide), wide.data(), (int) wide.size(), 0);
        check(std::abs(far.kld) < 1e-3 && far.same_top, "the same logits, most of them far down: " + std::to_string(far.kld));
        // what the logits say by themselves, and how a text goes in for fnx_run whole
        const kld::Said w = kld::said(wide.data(), (int) wide.size(), 2000);
        check(w.top == 0 && std::abs(w.nll - (0.6 + w.lse)) < 1e-6 && std::abs(w.lse - far.nll) < 1e-9, "a token's cost and the likeliest one");
        check(kld::numbers("200,1400,7") == std::vector<int>({200, 1400, 7}) && kld::numbers("5") == std::vector<int>({5}), "a list");
        for (const char* no : {"", ",", "5,", ",5", "5,,6", "0", "-1", "1.5", "12345678", "a"}) refused([&] { kld::numbers(no); }, "numbers of 1 or more");
        check(kld::whole_reads(1000, 5000, 100, {10, 300}, 20) == std::vector<int>({100, 10, 300, 10, 300, 10}), "until the text ends");   // 120, 150, 470, 500, 820, 850; 300 more would need 1,171
        check(kld::whole_reads(1000, 501, 100, {10, 300}, 20) == std::vector<int>({100, 10, 300, 10}) && kld::whole_reads(1000, 500, 100, {10, 300}, 20) == std::vector<int>({100, 10, 300}),
              "until the context is full, a token left over");
        check(kld::whole_reads(120, 5000, 100, {10}, 20).empty(), "a text too short for one read");
        // The final prompt row predicts the first reply token, even when the read is only one token long.
        for (int read : {1, 4}) {
            const size_t start = 8;
            const std::vector<int> text = {0, 0, 0, 0, 0, 0, 0, 0, 7, 6, 5, 4, 3, 2, 1, 0};
            size_t engine_pos = start;
            std::vector<int> windows, scored;
            kld::whole_turn(start, read, 3, 2,
                [&](size_t begin, size_t end) {
                    check(begin == engine_pos && end == start + (size_t) read - 1 && begin < end, "prefill stops before the final prompt row");
                    engine_pos = end;
                },
                [&](size_t begin, int n) {
                    check(begin == engine_pos, "windows advance from the prompt through the forced tokens");
                    engine_pos += n;
                    windows.push_back(n);
                    for (int j = 0; j < n; ++j) scored.push_back(text.at(begin + j + 1));
                });
            const auto first = text.begin() + start + read;
            check(windows == std::vector<int>({1, 2, 1}) && scored == std::vector<int>(first, first + 4),
                  "score the first reply token and each forced token's successor, in order");
        }
        check(::pwrite(fd, "no", 2, 0) == 2, "spoil the file");
        refused([&] { kld::Base x(path); }, "not a divergence base");
        ::close(fd), std::remove(path);
        refused([&] { kld::Base x(path); }, "No such file");
        std::printf("kld_base_test: %ld rows: ok\n", rows);
    } catch (const std::exception& e) {
        std::printf("kld_base_test: FAILED: %s\n", e.what());
        return 1;
    }
    return 0;
}
