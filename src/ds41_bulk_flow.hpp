// Who waits for whom in a bulk read, the host's side of it (Bulk::read, ds41_bulk.cu). One thread looks the chunks' rows up in the host's tables; one for each
// chunk the first stage has at once takes them through it; one takes them through the second; and the caller's gives them out, says how far the read is, and
// does what else there is meanwhile. The cards' work is in functions of the caller's: tools/ds41_contract_test.cpp has others, without cards.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fnx::ds41 {

struct BulkWork {
    std::function<void(int c)> free;               // chunk c's hand, once the second stage has launched the reads of the chunk that had it: the cards are through with it
    std::function<void(int c)> embed;              // chunk c's embeddings into its hand
    std::function<void(int c, int table)> engram;  // and one Engram table's rows
    std::function<void(int way, int c)> first;     // chunk c through the first stage, on its way-th thread; it asks for table() and before() on its way and tells rows_in()
    std::function<void(int c)> second;             // and through the second
    std::function<bool()> go_on;                   // whether another chunk is wanted, asked before each after the first, and once more to look its rows up ahead (null: yes)
    std::function<bool()> beside;                  // something else for the cards while there is nothing to do here; false: nothing just now (null: never)
    std::function<void(int rows)> through;         // the second stage has launched the last of the read's rows up to here: at every chunk's end, in order, but the
                                                   // last's (null: nobody asks). How far the read is, for whoever looks on; what is on the cards still, their events say
};

class BulkFlow {
    // A read that fails, on a card or here, may leave copies under way into the rooms its chunks had, and nobody can say until when. So whoever has those rooms gives a flag with them:
    // once a read has failed it is set for good, and no other begins. (One that go_on stops between two chunks has not failed.)
    std::atomic<bool>& broken_;
    const int were_ = std::uncaught_exceptions();
    const std::vector<int> ends_;   // [chunk]: the read's rows up to its end
    const int n_, ways_, hands_, tables_;
    const bool late_;
    std::mutex mu_;
    std::condition_variable cv_;
    // Rows in place, sent, launched: what the host has given the cards to do. That it is done, their events say.
    int chunks_, wanted_ = 0, started_ = 0, launched_ = 0;   // chunks to be read; those to look up; those the first stage was given; those the second has launched, all of them
    int told_ = 0;                                           // and those `through` knows of
    std::vector<int> there_, in_place_;                   // [chunk]: 1 the host has its embeddings, 2 and the first table's rows, ..; the first stage's layers whose rings have its rows
    std::vector<char> sent_;                              // [chunk]: it is through the first stage
    std::exception_ptr failed_;

    template <class Ready> void until(Ready ready) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return failed_ || ready(); });
        if (failed_) throw std::runtime_error("ds41 bulk: another thread failed");
    }
    template <class F> void tell(F f) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            f();
        }
        cv_.notify_all();
    }
    template <class F> void guarded(F f) {
        try {
            f();
        } catch (...) {
            broken_ = true;   // (before anything that takes a lock or memory)
            tell([&] { if (!failed_) failed_ = std::current_exception(); });
        }
    }

    void look_up(const BulkWork& w) {
        for (int c = 0; c < n_; ++c) {
            bool asked = false;
            until([&] { return (asked = wanted_ > c) || c >= chunks_; });
            if (!asked) return;
            if (c >= hands_) {
                until([&] { return launched_ > c - hands_; });
                w.free(c);
            }
            w.embed(c);
            tell([&] { there_[size_t(c)] = 1; });
            for (int e = 0; e < tables_; ++e) {
                w.engram(c, e);
                tell([&] { there_[size_t(c)] = 2 + e; });
            }
        }
    }
    // The first stage's chunks at once take turns: a thread has every ways-th
    void first(const BulkWork& w, int way) {
        for (int c = way; c < n_; c += ways_) {
            bool given = false;
            until([&] { return (given = started_ > c) || c >= chunks_; });
            if (!given) return;
            w.first(way, c);
            tell([&] { sent_[size_t(c)] = 1; });
        }
    }
    void second(const BulkWork& w) {
        for (int c = 0; c < n_; ++c) {
            bool here = false;
            until([&] { return (here = sent_[size_t(c)]) || c >= chunks_; });
            if (!here) return;
            w.second(c);
            tell([&] { launched_ = c + 1; });
        }
    }
    // The caller's thread until ready() holds: it says how far the read is, and has others at the cards meanwhile where they may. If what runs beside the read
    // fails, the read is finished first.
    template <class Ready> void idle(const BulkWork& w, bool others, Ready ready) {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            if (failed_) throw std::runtime_error("ds41 bulk: another thread failed");
            if (launched_ > told_) {
                const int rows = ++told_ < chunks_ ? ends_[size_t(told_) - 1] : 0;   // (one at a time: two may have ended since)
                lock.unlock();
                if (rows && w.through) w.through(rows);
                lock.lock();
                continue;
            }
            if (ready()) return;
            const auto news = [&] { return failed_ || ready() || launched_ > told_; };
            if (!others || !w.beside || beside_failed) {
                cv_.wait(lock, news);
                continue;
            }
            lock.unlock();
            bool worked = false;
            try {
                worked = w.beside();
            } catch (...) {
                beside_failed = std::current_exception();
            }
            lock.lock();
            if (!worked) cv_.wait_for(lock, std::chrono::microseconds(500), news);
        }
    }
    void give_out(const BulkWork& w) {
        for (int c = 0; c < n_; ++c) {
            if (c >= ways_) idle(w, true, [&] { return sent_[size_t(c - ways_)] != 0; });
            if (c && w.go_on && !w.go_on()) {
                tell([&] { chunks_ = c; });
                break;
            }
            tell([&] { wanted_ = std::max(wanted_, c + 1); });
            idle(w, false, [&] { return there_[size_t(c)] >= (late_ ? 1 : 1 + tables_); });   // (a moment, where a window would take longer)
            tell([&] { started_ = c + 1; });
            // (where the read is to stop after this one, as it stands, nothing is looked up in vain)
            if (c + 1 < n_ && (!w.go_on || w.go_on())) tell([&] { wanted_ = c + 2; });
        }
        idle(w, true, [&] { return launched_ >= chunks_; });
    }

public:
    // rows: of each chunk. ways: how many the first stage has at once; hands: how many of them have a place in the host's memory, one more at least. late: a chunk
    // starts as soon as its embeddings are there (FNX_DS41_BULK_QUICK's first bit), else with all its tables' rows.
    BulkFlow(std::atomic<bool>& broken, const std::vector<int>& rows, int ways, int hands, int tables, bool late)
        : broken_(broken), ends_([&] { std::vector<int> e; for (int r : rows) e.push_back((e.empty() ? 0 : e.back()) + r); return e; }()), n_(int(rows.size())), ways_(ways), hands_(hands), tables_(tables),
          late_(late), chunks_(n_), there_(rows.size(), 0), in_place_(rows.size(), 0), sent_(rows.size(), 0) {
        if (broken) throw std::runtime_error("ds41 bulk: a read has failed before, and its buffers may still be written to: no other is made with them");
        if (ways < 1 || hands <= ways || tables < 0) throw std::logic_error("ds41 bulk: a hand more than chunks at once");
    }
    ~BulkFlow() { if (std::uncaught_exceptions() > were_) broken_ = true; }   // what fails behind run(), where the cards are waited for
    BulkFlow(const BulkFlow&) = delete;
    BulkFlow& operator=(const BulkFlow&) = delete;

    std::exception_ptr beside_failed;   // what BulkWork::beside threw; the read was finished all the same
    std::function<std::thread(std::function<void()>)> thread = [](std::function<void()> f) { return std::thread(std::move(f)); };   // (a test's may fail)

    // All of it. How many chunks were read; none of the threads is left. What failed first is in failed(): the caller throws that at once.
    int run(const BulkWork& w) {
        std::vector<std::thread> threads;
        guarded([&] {   // (a thread that cannot start is a failure like any other: those there are hear of it, and are waited for)
            threads.reserve(size_t(ways_) + 2);
            threads.push_back(thread([&] { guarded([&] { look_up(w); }); }));
            for (int way = 0; way < ways_; ++way) threads.push_back(thread([&, way] { guarded([&] { first(w, way); }); }));
            threads.push_back(thread([&] { guarded([&] { second(w); }); }));
            give_out(w);
        });
        for (auto& t : threads) t.join();
        return chunks_;
    }
    std::exception_ptr failed() const { return failed_; }   // (after run)

    // Within BulkWork::first. The chunk's rows of an Engram table, once the host has them. `rows` is where they are: there is no other way to it.
    const float* table(int c, int e, const float* rows) {
        until([&] { return there_[size_t(c)] >= 2 + e; });
        return rows;
    }
    // A chunk's rows go into a layer's rings and pages behind those of the chunk before it, and so it never overtakes it: while one waits for experts the other has the cards.
    void before(int c, int l) {
        if (c) until([&] { return in_place_[size_t(c) - 1] > l; });
    }
    void rows_in(int c, int l) { tell([&] { in_place_[size_t(c)] = l + 1; }); }
};

}  // namespace fnx::ds41
