// How far an engine is from the unquantized model: a file of that model's own probabilities over a text, as llama.cpp's
// llama-perplexity writes it with --kl-divergence-base, and the measures it takes against one. For any model.
//
// The file (tools/perplexity/perplexity.cpp): "_logits_", n_ctx, n_vocab, n_chunk (32 bits each), n_chunk pieces of n_ctx
// tokens; then for every piece a row for each position from n_ctx / 2 to n_ctx - 2, the distribution after that token: two
// floats (scale, least) and n_vocab 16-bit steps, filled up to an even count. A token's log-probability is scale * step +
// least; what is more than 16 below the likeliest token was cut to there. Such files come from elsewhere: nothing in one is
// used before it is checked, its sizes against its length before any memory is taken for them.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace kld {

class Base {
public:
    explicit Base(const std::string& path) : path_(path), fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0) throw std::runtime_error(path + ": " + std::strerror(errno));
        try {
            char magic[8];
            int32_t head[3];
            read(magic, 8, 0), read(head, 12, 8);
            if (std::memcmp(magic, "_logits_", 8)) throw std::runtime_error(path + ": not a divergence base");
            constexpr int CTX = 1 << 20, VOCAB = 1 << 22, PIECES = 1 << 20;   // far past any: their products stay within 64 bits
            if (head[0] < 4 || head[0] > CTX || head[1] < 2 || head[1] > VOCAB || head[2] < 1 || head[2] > PIECES)
                throw std::runtime_error(path + ": pieces of " + std::to_string(head[0]) + " tokens, a vocabulary of " + std::to_string(head[1]) + ", " + std::to_string(head[2]) + " pieces");
            n_ctx = head[0], n_vocab = head[1], n_chunk = head[2];
            data_ = 20 + (size_t) n_chunk * n_ctx * 4, row_bytes_ = (2 * (((size_t) n_vocab + 1) / 2) + 4) * 2;
            struct stat st;
            const size_t want = data_ + (size_t) n_chunk * rows() * row_bytes_;
            if (::fstat(fd_, &st) != 0 || (size_t) st.st_size != want)
                throw std::runtime_error(path + ": " + std::to_string((long long) st.st_size) + " bytes, " + std::to_string(want) + " by its own header");
            tokens_.resize((size_t) n_chunk * n_ctx);
            read(tokens_.data(), tokens_.size() * 4, 20);
            for (int32_t t : tokens_)
                if (t < 0 || t >= n_vocab) throw std::runtime_error(path + ": token " + std::to_string(t) + " in a vocabulary of " + std::to_string(n_vocab));
        } catch (...) {
            ::close(fd_);
            throw;
        }
    }
    ~Base() { ::close(fd_); }
    Base(const Base&) = delete;
    Base& operator=(const Base&) = delete;

    int n_ctx = 0, n_vocab = 0, n_chunk = 0;
    int first() const { return n_ctx / 2; }                // the position whose distribution is a piece's row 0
    int rows() const { return n_ctx - 1 - first(); }       // of a piece
    std::vector<int> piece(int c) const { return std::vector<int>(tokens_.begin() + (long) c * n_ctx, tokens_.begin() + (long) (c + 1) * n_ctx); }
    // row r of piece c, as score() takes it
    std::vector<uint16_t> row(int c, int r) const {
        if (c < 0 || c >= n_chunk || r < 0 || r >= rows()) throw std::runtime_error(path_ + ": no row " + std::to_string(r) + " of piece " + std::to_string(c));
        std::vector<uint16_t> v(row_bytes_ / 2);
        read(v.data(), row_bytes_, data_ + ((size_t) c * rows() + r) * row_bytes_);
        return v;
    }

private:
    void read(void* to, size_t n, size_t at) const {
        for (size_t got = 0; got < n;) {
            const ssize_t k = ::pread(fd_, (char*) to + got, n - got, (off_t) (at + got));
            if (k <= 0) throw std::runtime_error(path_ + ": " + (k < 0 ? std::strerror(errno) : "it ends early"));
            got += (size_t) k;
        }
    }
    std::string path_;
    int fd_;
    size_t data_ = 0, row_bytes_ = 0;
    std::vector<int32_t> tokens_;
};

// FNV-1a over the tokens and the packed base rows used by a run. Row hashes can be made beside scoring.
struct Fingerprint {
    uint64_t value = 14695981039346656037ull;

    template <class T>
    void add(const T* data, size_t n) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n * sizeof(T); ++i) value = (value ^ bytes[i]) * 1099511628211ull;
    }
};

struct Score {
    double kld = 0, nll = 0, nll_base = 0;   // KL(base || engine) over the whole vocabulary; -log p of the text's next token, by each
    bool same_top = false;                   // both have the same likeliest token
};

// what the engine's logits after a position say of the text's next token: -log p, and the likeliest token
struct Said {
    double nll = 0, lse = 0;   // lse: the log of the sum of all exp(logit)
    int top = 0;
};
inline Said said(const float* logits, int n_vocab, int next) {
    Said s;
    s.top = (int) (std::max_element(logits, logits + n_vocab) - logits);
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) logits[i] - logits[s.top]);
    s.lse = logits[s.top] + std::log(sum);
    if (!std::isfinite(s.lse)) throw std::runtime_error("the engine's logits hold a NaN or an infinity");
    s.nll = s.lse - logits[next];
    return s;
}
// the numbers of a list with commas, each of them 1 or more
inline std::vector<int> numbers(const std::string& list) {
    std::vector<int> v;
    for (size_t at = 0; at <= list.size();) {
        const size_t end = std::min(list.find(',', at), list.size());
        const std::string one = list.substr(at, end - at);
        if (one.empty() || one.size() > 7 || one.find_first_not_of("0123456789") != std::string::npos || std::stoi(one) < 1) throw std::runtime_error("numbers of 1 or more with commas, not '" + list + "'");
        v.push_back(std::stoi(one)), at = end + 1;
    }
    return v;
}
// fnx_run whole: how a text of `size` tokens goes in as an agent's conversation does, `first` tokens and then one of `reads` in turn, `tell` tokens in windows behind each, a token left over to
// be the last one's next and never past `most`: each read's length
inline std::vector<int> whole_reads(size_t size, size_t most, int first, const std::vector<int>& reads, int tell) {
    std::vector<int> v;
    for (size_t at = 0;;) {
        const int n = v.empty() ? first : reads[(v.size() - 1) % reads.size()];
        if (at + (size_t) n + (size_t) tell + 1 > std::min(size, most)) return v;
        v.push_back(n), at += (size_t) n + (size_t) tell;
    }
}

// Prefill has no head logits. Run the read's last token in its own window so the first reply token is scored, then
// run the TELL forced tokens in their usual windows. Each window scores the successor of every row, including the
// token after TELL. The caller works in absolute positions in the text.
template <class Read, class Window>
void whole_turn(size_t at, int read, int tell, int T, Read prefill, Window window) {
    const size_t last = at + (size_t) read - 1;
    if (read > 1) prefill(at, last);
    window(last, 1);
    for (int k = 0; k < tell; k += T) window(last + 1 + (size_t) k, std::min(T, tell - k));
}

// the engine's logits after a position against the base's row for it. Base probabilities of e^-16 or less are left out, as
// llama.cpp leaves them, so that figures compare
inline Score score(const std::vector<uint16_t>& row, const float* logits, int n_vocab, int next) {
    float scale, least;
    std::memcpy(&scale, row.data(), 4), std::memcpy(&least, row.data() + 2, 4);
    if (!(scale >= 0.f && scale <= 1.f) || !(least >= -64.f && least <= 0.f))   // 16 at most over 65,535 steps, from 16 below the top's
        throw std::runtime_error("a row of the base from " + std::to_string(least) + " in steps of " + std::to_string(scale));
    const uint16_t* step = row.data() + 4;
    const Said e = said(logits, n_vocab, next);
    Score s;
    int top_base = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (step[i] > step[top_base]) top_base = i;
        const double lp = (double) scale * step[i] + least;
        if (lp > -16.0) s.kld += std::exp(lp) * (lp - (logits[i] - e.lse));
    }
    s.nll = e.nll, s.nll_base = -((double) scale * step[next] + least), s.same_top = e.top == top_base;
    return s;
}

struct Summary {
    size_t rows = 0;
    double kld = 0, kld_err = 0, median = 0, p99 = 0;   // kld_err: of the mean, from piece to piece (a piece's rows hang together)
    double ppl = 0, ppl_base = 0, same_top = 0;         // perplexities; same_top in percent
};
inline Summary summary(const std::vector<std::vector<Score>>& pieces) {
    Summary r;
    std::vector<double> all, means;
    double nll = 0, nll_base = 0, same = 0;
    for (const auto& p : pieces) {
        double sum = 0;
        for (const Score& s : p) sum += s.kld, nll += s.nll, nll_base += s.nll_base, same += s.same_top, all.push_back(s.kld);
        if (!p.empty()) means.push_back(sum / (double) p.size());
    }
    if (all.empty()) throw std::runtime_error("no rows to sum up");
    const double n = (double) all.size(), m = (double) means.size();
    std::sort(all.begin(), all.end());
    for (double v : all) r.kld += v / n;
    double mean = 0, var = 0;
    for (double v : means) mean += v / m;
    for (double v : means) var += (v - mean) * (v - mean);
    r.kld_err = m > 1 ? std::sqrt(var / (m - 1) / m) : 0;
    r.rows = all.size(), r.median = all[all.size() / 2], r.p99 = all[std::min(all.size() - 1, (size_t) (0.99 * n))];
    r.ppl = std::exp(nll / n), r.ppl_base = std::exp(nll_base / n), r.same_top = 100 * same / n;
    return r;
}

}  // namespace kld
