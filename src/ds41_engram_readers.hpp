// The 48 hashed rows of one token can fault independently. Prepare addresses on the caller and
// touch only those rows, into the same disjoint output segments as the serial gather.
#pragma once

#include "ds41_model.hpp"
#include "model.hpp"
#include "quant_host.hpp"
#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

namespace fnx::ds41 {

inline int engram_reader_count(long long n) {
    if (n < 0 || n > 16) throw std::runtime_error("FNX_DS41_ENGRAM_READERS: 0..16");
    return int(n);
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
    EngramReaders(int n, std::vector<int64_t> map) : map_(std::move(map)) {
        if (!engram_reader_count(n) || map_.size() != VOCAB) throw std::runtime_error("ds41: invalid Engram reader setup");
        workers_.reserve(n - 1);
        try {
            for (int i = 1; i < n; ++i) workers_.emplace_back([this] {
                std::unique_lock<std::mutex> lock(mutex_);
                for (;;) {
                    ready_.wait(lock, [&] { return stop_ || next_ < count_; });
                    if (stop_) return;
                    drain(lock);
                }
            });
        } catch (...) { stop(); throw; }
    }
    ~EngramReaders() { stop(); }
    int readers() const { return int(workers_.size()) + 1; }

    template<class View, class Token>
    void gather(const Plan& p, const View& view, int p0, int T, const Token& tok, float* out) {
        if (T < 1 || T > MAXT || !out) throw std::runtime_error("ds41: invalid Engram window");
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

}  // namespace fnx::ds41
