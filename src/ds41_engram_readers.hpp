// The 48 hashed rows of one token can fault independently. Prepare addresses on the caller and
// touch only those rows, into the same disjoint output segments as the serial gather.
#pragma once

#include "ds41_model.hpp"
#include "env.hpp"
#include "model.hpp"
#include "quant_host.hpp"
#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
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

class EngramReaders {
    struct Row {
        const uint8_t* data;
        uint32_t type;
        float* dst;
    };

    static void read(const Row& row) {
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
    int next_ = 0, count_ = 0, left_ = 0;
    std::exception_ptr failure_;
    bool stop_ = false;

    // Caller and helpers claim one job at a time. The last completion proves there are no
    // outstanding references to the caller's descriptors, including on the exception path.
    void drain(std::unique_lock<std::mutex>& lock) {
        while (next_ < count_) {
            const Row row = jobs_[next_++];
            lock.unlock();
            std::exception_ptr error;
            try { read(row); } catch (...) { error = std::current_exception(); }
            lock.lock();
            if (error && !failure_) failure_ = error;
            if (--left_ == 0) done_.notify_one();
        }
    }

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

public:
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
                    ready_.wait(lock, [&] { return stop_ || next_ < count_; });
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
        int n = 0;
        for (int t = 0; t < T; ++t) {
            uint64_t ids[EG_NGRAM];
            for (int j = 0; j < EG_NGRAM; ++j) {
                const int token = p0 + t >= j ? tok(p0 + t - j) : p.eg_pad_token;
                if (token < 0 || token >= VOCAB) throw std::runtime_error("ds41 Engram token out of range");
                ids[j] = map_[token];
            }
            for (int e = 0; e < EG_LAYERS; ++e) {
                for (int h = 0; h < EG_COLS; ++h) {
                    uint64_t hash = 0;
                    for (int j = 0; j < h / EG_HEADS + 2; ++j) hash ^= ids[j] * uint64_t(p.eg_mult[e * EG_NGRAM + j]);
                    const int a = e * EG_COLS + h;
                    const auto* src = view.row(e, h, int64_t(hash % uint64_t(p.eg_vocab[a])));
                    jobs[n] = {src, view.tables[e]->type, out + n * EG_DIM};
                    ++n;
                }
            }
        }
        if (workers_.empty()) {
            for (int i = 0; i < n; ++i) read(jobs[i]);
            return;
        }
        std::lock_guard<std::mutex> submit(submit_);
        std::unique_lock<std::mutex> lock(mutex_);
        jobs_ = jobs.data();
        next_ = 0;
        count_ = left_ = n;
        failure_ = nullptr;
        ready_.notify_all();
        drain(lock);
        done_.wait(lock, [&] { return !left_; });
        jobs_ = nullptr;
        if (failure_) std::rethrow_exception(failure_);
    }
};

struct EngramOptions {
    int readers;
    bool trace;
};

inline EngramOptions engram_options() {
    const int readers = engram_reader_count(env_int("FNX_DS41_ENGRAM_READERS", 0));
    const auto trace = env_int("FNX_DS41_ENGRAM_TRACE", 0);
    if (trace != 0 && trace != 1) throw std::runtime_error("FNX_DS41_ENGRAM_TRACE: 0 or 1");
    return {readers, trace != 0};
}

inline std::unique_ptr<EngramReaders> make_engram_readers(EngramOptions options, const Gguf& g) {
    if (!options.readers) return nullptr;
    return std::make_unique<EngramReaders>(options.readers, g.ia("deepseek41.engram.token_map"));
}

inline void gather_engram_rows(EngramReaders* readers, const Plan& p, const EngramView& view, const Gguf& g,
                               int p0, int T, const std::function<int(int)>& tok, float* out) {
    if (readers) return readers->gather(p, view, p0, T, tok, out);
    check_engram_window(p0, T, out);
    // Keep the default path independent of the cached token map and descriptor construction.
    const auto map = g.ia("deepseek41.engram.token_map");
    for (int t = 0; t < T; ++t) for (int e = 0; e < EG_LAYERS; ++e) {
        uint64_t ids[4];
        for (int j = 0; j < 4; ++j) {
            int id = p0+t >= j ? tok(p0+t-j) : p.eg_pad_token;
            if (id < 0 || id >= VOCAB) throw std::runtime_error("ds41 Engram token out of range");
            ids[j] = map[id];
        }
        for (int h = 0; h < EG_COLS; ++h) {
            const int order = h/EG_HEADS+2;
            uint64_t hash = 0;
            for (int j = 0; j < order; ++j) hash ^= ids[j]*uint64_t(p.eg_mult[e*4+j]);
            const int a = e*EG_COLS+h;
            Tensor v;
            v.name = "Engram row";
            v.type = view.tables[e]->type;
            v.ne[0] = EG_DIM;
            v.data = view.row(e, h, int64_t(hash%uint64_t(p.eg_vocab[a])));
            v.nbytes = v.row_bytes();
            auto x = dequant(v);
            std::copy(x.begin(), x.end(), out+(size_t(t)*EG_LAYERS+e)*6144+h*256);
        }
    }
}

}  // namespace fnx::ds41
