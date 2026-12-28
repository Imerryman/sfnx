// The 48 hashed rows of one token can fault independently. Prepare addresses on the caller and
// touch only those rows, into the same disjoint output segments as the serial gather.
#pragma once

#include "ds41_load_threads.hpp"
#include "ds41_engram_fp8.hpp"
#include "env.hpp"
#include "model.hpp"
#include "quant_host.hpp"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace fnx::ds41 {

inline int engram_reader_count(long long n) {
    if (n < 0 || n > 16) throw std::runtime_error("FNX_DS41_ENGRAM_READERS: 0..16");
    return int(n);
}

inline void check_engram_window(int pos, int width, const float* out) {
    if (!out || width < 1 || width > MAXT || pos < 0 || pos > std::numeric_limits<int>::max() - width)
        throw std::runtime_error("ds41: invalid Engram window");
}

// A picture has a cache identity but no Engram input. Masked history is a
// boundary even when the text after it starts in another window or checkpoint.
template<class Token>
bool engram_input(const Plan& p, const std::vector<int64_t>& map, int pos, const Token& tok,
                  uint64_t (&ids)[EG_NGRAM]) {
    bool blocked = false;
    for (int j = 0; j < EG_NGRAM; ++j) {
        int id = !blocked && pos >= j ? tok(pos - j) : p.eg_pad_token;
        if (image_cell(id)) {
            if (j == 0) return false;
            blocked = true;
            id = p.eg_pad_token;
        }
        if (id < 0 || id >= VOCAB) throw std::runtime_error("ds41 Engram token out of range");
        ids[j] = map[id];
    }
    return true;
}

class EngramReaders {
    struct Row {
        union {
            const uint8_t* data;
            int64_t index;
        };
        union {
            uint32_t type;
            int layer;
        };
        float* dst;
    };

    static constexpr int ASK = 12;   // rows a reader asks for at a time
    static constexpr int TAKE = 16;  // and reads at a time, at most: a lock for each of them cost more than the row (3 us, eight readers)
    static size_t row_bytes(uint32_t type) {
        Tensor v;
        v.type = type;
        v.ne[0] = EG_DIM;
        return v.row_bytes();
    }

    static void ask(const Row& row, const Fp8Engram* fp8) {
        if (fp8) {
            const auto raw = fp8->row(row.layer, row.index);
            read_ahead(raw.weight, EG_DIM);
            read_ahead(raw.scale, EG_SCALE_COLS);
        } else read_ahead(row.data, row_bytes(row.type));
    }

    static void read(const Row& row, const Fp8Engram* fp8) {
        if (fp8) return fp8->row(row.layer, row.index).decode(row.dst);
        Tensor v;
        v.name = "Engram row";
        v.type = row.type;
        v.ne[0] = EG_DIM;
        v.data = row.data;
        v.nbytes = v.row_bytes();
        const auto x = dequant(v);
        std::copy(x.begin(), x.end(), row.dst);
    }

    const std::vector<int64_t> map_;
    std::vector<std::thread> workers_;
    std::mutex submit_, mutex_;
    std::condition_variable ready_, done_;
    const Row* jobs_ = nullptr;
    int next_ = 0, count_ = 0, left_ = 0, take_ = 1;
    int asked_ = 0, asks_ = 0;   // of `ahead`: shares of the rows handed out, and how many there are
    std::exception_ptr failure_;
    const Fp8Engram* fp8_ = nullptr;
    bool stop_ = false;

    // Caller and helpers claim a few jobs at a time. The last completion proves there are no
    // outstanding references to the caller's descriptors, including on the exception path.
    void drain(std::unique_lock<std::mutex>& lock) {
        while (asked_ < asks_) {
            const int from = asked_++ * ASK;
            const int to = std::min(from + ASK, count_);
            lock.unlock();
            for (int i = from; i < to; ++i) ask(jobs_[i], fp8_);
            lock.lock();
            if (--left_ == 0) done_.notify_one();
        }
        while (next_ < count_) {
            const Row* const first = jobs_ + next_;
            const int n = std::min(take_, count_ - next_);
            next_ += n;
            lock.unlock();
            std::exception_ptr error;
            for (int i = 0; i < n; ++i) {
                try { read(first[i], fp8_); } catch (...) { if (!error) error = std::current_exception(); }
            }
            lock.lock();
            if (error && !failure_) failure_ = error;
            left_ -= n;
            if (left_ == 0) done_.notify_one();
        }
    }

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

public:
    // Ask the kernel for every row before reading any. A window of new text needs about 290 scattered pages of a 161 GB
    // table: faulted one at a time by eight readers, each with the pages around it, they cost 8 ms of a 90 ms window.
    bool ahead = false;

    EngramReaders(int n, std::vector<int64_t> map)
        : EngramReaders(n, std::move(map), [](auto run) { return std::thread(run); }) {}

    template<class Spawn>
    EngramReaders(int n, std::vector<int64_t> map, Spawn spawn) : map_(std::move(map)) {
        if (!engram_reader_count(n) || map_.size() != VOCAB) throw std::runtime_error("ds41: invalid Engram reader setup");
        workers_.reserve(n - 1);
        try {
            for (int i = 1; i < n; ++i) workers_.push_back(spawn([this] {
                std::unique_lock<std::mutex> lock(mutex_);
                for (;;) {
                    ready_.wait(lock, [&] { return stop_ || next_ < count_ || asked_ < asks_; });
                    if (stop_) return;
                    drain(lock);
                }
            }));
        } catch (...) { stop(); throw; }
    }
    ~EngramReaders() { stop(); }
    int readers() const { return int(workers_.size()) + 1; }

    template<class Token>
    void gather(const Plan& p, const EngramView& view, int p0, int T, const Token& tok, float* out) {
        check_engram_window(p0, T, out);
        std::array<Row, MAXT * EG_LAYERS * EG_COLS> jobs;
        read_all(jobs.data(), rows_of(p, view, p0, T, tok, out, 0, EG_LAYERS, jobs.data()), view.fp8.get());
    }
    // One table's rows for any number of tokens, each at its place among both tables' (a prompt read in bulk).
    template<class Token>
    void gather(const Plan& p, const EngramView& view, int table, int p0, int T, const Token& tok, float* out) {
        if (!out || T < 1 || T > std::numeric_limits<int>::max() / EG_COLS ||
            p0 < 0 || p0 > std::numeric_limits<int>::max() - T || table < 0 || table >= EG_LAYERS)
            throw std::runtime_error("ds41: invalid Engram rows");
        std::vector<Row> jobs(size_t(T) * EG_COLS);
        read_all(jobs.data(), rows_of(p, view, p0, T, tok, out, table, table + 1, jobs.data()), view.fp8.get());
    }

private:
    template<class Token>
    int rows_of(const Plan& p, const EngramView& view, int p0, int T, const Token& tok, float* out, int from, int to, Row* jobs) const {
        int n = 0;
        for (int t = 0; t < T; ++t) {
            uint64_t ids[EG_NGRAM];
            if (!engram_input(p, map_, p0 + t, tok, ids)) {
                std::fill_n(out + (size_t(t) * EG_LAYERS + from) * EG_COLS * EG_DIM,
                            (to - from) * EG_COLS * EG_DIM, 0.f);
                continue;
            }
            for (int e = from; e < to; ++e) {
                for (int h = 0; h < EG_COLS; ++h) {
                    uint64_t hash = 0;
                    for (int j = 0; j < h / EG_HEADS + 2; ++j) hash ^= ids[j] * uint64_t(p.eg_mult[e * EG_NGRAM + j]);
                    const int a = e * EG_COLS + h;
                    const auto index = int64_t(hash % uint64_t(p.eg_vocab[a]));
                    float* dst = out + (size_t(t) * EG_LAYERS * EG_COLS + size_t(a)) * EG_DIM;
                    Row& job = jobs[n++];
                    if (view.fp8) {
                        job.index = view.row_index(e, h, index);
                        job.layer = e;
                    } else {
                        job.data = view.row(e, h, index);
                        job.type = view.tables[e]->type;
                    }
                    job.dst = dst;
                }
            }
        }
        return n;
    }
    void read_all(const Row* jobs, int n, const Fp8Engram* fp8) {
        if (workers_.empty()) {
            if (ahead) for (int i = 0; i < n; ++i) ask(jobs[i], fp8);
            for (int i = 0; i < n; ++i) read(jobs[i], fp8);
            return;
        }
        std::lock_guard<std::mutex> submit(submit_);
        std::unique_lock<std::mutex> lock(mutex_);
        jobs_ = jobs;
        fp8_ = fp8;
        next_ = asked_ = 0;
        asks_ = ahead ? (n + ASK - 1) / ASK : 0;
        count_ = n;
        take_ = std::clamp(n / (4 * readers()), 1, TAKE);
        left_ = n + asks_;   // a share still being asked for holds the descriptors as a read does
        failure_ = nullptr;
        ready_.notify_all();
        drain(lock);
        done_.wait(lock, [&] { return !left_; });
        jobs_ = nullptr;
        fp8_ = nullptr;
        if (failure_) std::rethrow_exception(failure_);
    }
};

struct EngramOptions {
    int readers;
    bool trace;
    bool random = false;
    bool ahead = false;
};

inline EngramOptions engram_options() {
    const int readers = engram_reader_count(env_int("FNX_DS41_ENGRAM_READERS", 0));
    const auto trace = env_int("FNX_DS41_ENGRAM_TRACE", 0);
    if (trace != 0 && trace != 1) throw std::runtime_error("FNX_DS41_ENGRAM_TRACE: 0 or 1");
    const auto random = env_int("FNX_DS41_ENGRAM_RANDOM", 0);
    if (random != 0 && random != 1) throw std::runtime_error("FNX_DS41_ENGRAM_RANDOM: 0 or 1");
    const auto ahead = env_int("FNX_DS41_ENGRAM_AHEAD", 0);
    if ((ahead != 0 && ahead != 1) || (ahead && !readers)) throw std::runtime_error("FNX_DS41_ENGRAM_AHEAD: 0 or 1, with FNX_DS41_ENGRAM_READERS");
    return {readers, trace != 0, random != 0, ahead != 0};
}

// Change only this Runtime's donor VMAs. Boundary pages may contain unrelated
// weights. Validate both bounds and the mapping identity before any advice.
struct EngramRange {
    const uint8_t* data;
    size_t bytes;
};

inline EngramRange engram_range(const Gguf& donor, const Tensor& t, size_t page) {
    if (!page || t.shard < 0 || t.shard >= donor.shards() || donor.find(t.name) != &t)
        throw std::runtime_error("ds41: Engram mapping identity differs");
    const size_t size = donor.shard_size(t.shard);
    const auto* base = donor.shard_base(t.shard);
    if (t.offset > size || t.nbytes > size - t.offset || t.data != base + t.offset ||
        reinterpret_cast<uintptr_t>(base) % page)
        throw std::runtime_error("ds41: invalid Engram mapping bounds");
    const size_t skip = (page - t.offset % page) % page;
    if (skip >= t.nbytes || t.nbytes - skip < page)
        throw std::runtime_error("ds41: Engram table has no interior page");
    const size_t first = t.offset + skip;
    const size_t len = (t.nbytes - skip) / page * page;
    for (const auto& item : donor.tensors()) {
        const auto& other = item.second;
        if (&other != &t && other.shard == t.shard && other.offset < first + len && other.offset + other.nbytes > first)
            throw std::runtime_error("ds41: overlapping Engram mapping");
    }
    return {t.data + skip, len};
}

inline size_t advise_engram(const EngramOptions& options, const Plan& p, const EngramView& view, const Gguf& donor) {
    if (!options.random) return 0;
    if (p.engram.from != Role::ENGRAM || !p.engram.per_layer)
        throw std::runtime_error("FNX_DS41_ENGRAM_RANDOM: requires per-layer donor tables");
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("ds41: invalid page size");
    std::array<EngramRange, EG_LAYERS> spans{};
    size_t bytes = 0;
    for (int i = 0; i < EG_LAYERS; ++i) {
        if (!view.tables[i]) throw std::runtime_error("ds41: missing Engram table");
        for (int j = 0; j < i; ++j)
            if (view.tables[i] == view.tables[j]) throw std::runtime_error("ds41: duplicate Engram table");
        spans[i] = engram_range(donor, *view.tables[i], size_t(page));
        if (spans[i].bytes > std::numeric_limits<size_t>::max() - bytes)
            throw std::runtime_error("ds41: Engram advice size overflow");
        bytes += spans[i].bytes;
    }
    for (const auto& span : spans) {
        if (madvise(const_cast<uint8_t*>(span.data), span.bytes, MADV_RANDOM) != 0)
            throw std::system_error(errno, std::generic_category(), "ds41: MADV_RANDOM on Engram donor");
    }
    return bytes;
}

inline std::unique_ptr<EngramReaders> make_engram_readers(EngramOptions options, const EngramView& view) {
    if (!options.readers) return nullptr;
    auto readers = std::make_unique<EngramReaders>(options.readers, view.token_map);
    readers->ahead = options.ahead;
    return readers;
}

inline void gather_engram_rows(EngramReaders* readers, const Plan& p, const EngramView& view,
                               int p0, int T, const std::function<int(int)>& tok, float* out) {
    if (readers) return readers->gather(p, view, p0, T, tok, out);
    check_engram_window(p0, T, out);
    const auto& map = view.token_map;
    for (int t = 0; t < T; ++t) for (int e = 0; e < EG_LAYERS; ++e) {
        uint64_t ids[EG_NGRAM];
        if (!engram_input(p, map, p0 + t, tok, ids)) {
            std::fill_n(out + (size_t(t) * EG_LAYERS + e) * EG_COLS * EG_DIM, EG_COLS * EG_DIM, 0.f);
            continue;
        }
        for (int h = 0; h < EG_COLS; ++h) {
            const int order = h/EG_HEADS+2;
            uint64_t hash = 0;
            for (int j = 0; j < order; ++j) hash ^= ids[j]*uint64_t(p.eg_mult[e*4+j]);
            const int a = e*EG_COLS+h;
            const auto index = int64_t(hash % uint64_t(p.eg_vocab[a]));
            float* dst = out + (size_t(t) * EG_LAYERS * EG_COLS + size_t(a)) * EG_DIM;
            if (view.fp8) {
                view.fp8_row(e, h, index).decode(dst);
                continue;
            }
            Tensor v;
            v.name = "Engram row";
            v.type = view.tables[e]->type;
            v.ne[0] = EG_DIM;
            v.data = view.row(e, h, index);
            v.nbytes = v.row_bytes();
            auto x = dequant(v);
            std::copy(x.begin(), x.end(), dst);
        }
    }
}

}  // namespace fnx::ds41
