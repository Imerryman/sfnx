// sfnx's stdin (tools/sfnx.cpp): the control lines that act at once and the queue of the rest, with the request numbers
// that tie each flag to the request it is for. Plain C++ (tools/sfnx_input_test.cpp tests it without a GPU)
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../src/env.hpp"

namespace sfnx {

constexpr int MAX_SLOTS = 8;

// a line's words, as >> takes them from a stream. A request's last one, its ids, is 800 KB for a conversation of 134K tokens, and comes again
// every turn: character by character through a stream and into a string an id, that was most of what the engine did before it read a prompt
struct Words {
    const std::string& line;
    size_t at = 0;
    bool next(std::string& word) {
        const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
        while (at < line.size() && blank(line[at])) ++at;
        const size_t from = at;
        while (at < line.size() && !blank(line[at])) ++at;
        word.assign(line, from, at - from);
        return at > from;
    }
};

// comma-separated token ids of a vocabulary of `vocab`; what is wrong with the first that is none, "" when all are
inline std::string read_ids(const std::string& s, int vocab, std::vector<int>& out) {
    out.clear();
    out.reserve(s.size() / 4 + 1);
    for (size_t i = 0; i <= s.size();) {
        size_t end = i;
        long long v = 0;
        while (end < s.size() && end < i + 9 && s[end] >= '0' && s[end] <= '9') v = v * 10 + (s[end++] - '0');
        if (end == i || (end < s.size() && s[end] != ',')) {   // no plain number: what the slow way says of it
            end = std::min(s.find(',', i), s.size());
            const std::string t = s.substr(i, end - i);
            if (!fnx::parse_whole(t.c_str(), v)) return "token id '" + t + "' is not a whole number";
        }
        if (v < 0 || v >= vocab) return "token id " + s.substr(i, end - i) + " outside the vocabulary";
        out.push_back(int(v));
        i = end + 1;
    }
    return "";
}

// stdin: STOP, BSTOP <slot>, BYIELD <slot> and BGONE <slot> <number> act the moment they arrive; every other line is queued with its number
// (request lines are counted in arrival order). A flag holds the number of the latest request it is for, so nothing ever
// clears it and one sent before a request's line never acts on that request, while one sent after does however long
// the request waits in the queue: STOP is for the latest request line in and no other (the front end sends a request's
// line and its STOP under one control lock, so the latest line is the request it means; an older one still queued is
// another client's), BSTOP <slot> and BYIELD <slot> for that slot's latest BGEN / BGENI, and BYIELD also for the latest
// GEN / GENI (a solo read gives way, its part read waiting in the slot named). BGONE <slot> <number>: the request that gave way there under this
// number (YIELDED names it) is not coming back for its part. That claim ends and no other, however late the line comes, and nobody is stopped by it
struct Input {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::pair<std::string, long>> lines;
    bool eof = false;
    long seq = 0;       // request lines queued (under mu)
    long running = 0;   // the request the engine is on (begin / end; under mu), 0: none
    // the reader's own: the numbers of the latest GEN / GENI and of each slot's latest BGEN / BGENI
    long solo_seq = 0, slot_seq[MAX_SLOTS] = {};
    std::atomic<long> stop_upto{0}, solo_yield_upto{0}, bstop_upto[MAX_SLOTS], yield_upto[MAX_SLOTS];
    std::atomic<long> owed[MAX_SLOTS];   // the number of the request that gave way and comes back for its part in the slot's lane, 0: nobody does
    std::atomic<int> solo_yield_slot{-1};
    // told of every line once it is dealt with, on the reader's thread: for a server's thread that waits for other things as well (under mu; null: nobody)
    std::function<void()> heard;
    struct Told {
        Input& in;
        ~Told() {
            std::lock_guard<std::mutex> lk(in.mu);
            if (in.heard) in.heard();
        }
    };
    // STOP for the running request, as Session::generate takes it: set by begin() and by a STOP while it runs
    std::atomic<bool> stop_now{false};
    Input() {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            bstop_upto[i] = 0;
            yield_upto[i] = 0;
            owed[i] = 0;
        }
    }
    void run(std::istream& is = std::cin) {
        std::string line;
        while (std::getline(is, line)) {
            const Told told{*this};
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                std::lock_guard<std::mutex> lk(mu);
                stop_upto = seq;
                if (running > 0 && running == seq) stop_now = true;
                continue;
            }
            int slot = -1;
            if (std::sscanf(line.c_str(), "BSTOP %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    std::lock_guard<std::mutex> lk(mu);   // (as a STOP: unless_stopped)
                    bstop_upto[slot] = slot_seq[slot];
                } else {
                    std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing stopped\n", line.c_str(), slot, MAX_SLOTS - 1);
                }
                continue;
            }
            if (line.compare(0, 6, "BGONE ") == 0) {
                long who = 0;
                int end = 0;
                if (std::sscanf(line.c_str(), "BGONE %d %ld%n", &slot, &who, &end) == 2 && end == (int) line.size() && slot >= 0 && slot < MAX_SLOTS && who > 0)
                    owed[slot].compare_exchange_strong(who, 0);
                else std::fprintf(stderr, "sfnx: '%s': want a slot (0..%d) and a request's number: nobody has gone\n", line.c_str(), MAX_SLOTS - 1);
                continue;
            }
            if (std::sscanf(line.c_str(), "BYIELD %d", &slot) == 1) {
                if (slot >= 0 && slot < MAX_SLOTS) {
                    yield_upto[slot] = slot_seq[slot];
                    solo_yield_slot = slot;   // before the number: whoever sees the number sees this slot or a later one
                    solo_yield_upto = solo_seq;
                } else {
                    std::fprintf(stderr, "sfnx: '%s': no slot %d (0..%d): nothing yields\n", line.c_str(), slot, MAX_SLOTS - 1);
                }
                continue;
            }
            const std::string cmd = line.substr(0, line.find(' '));
            const bool request = cmd == "GEN" || cmd == "GENI" || cmd == "BGEN" || cmd == "BGENI";
            std::lock_guard<std::mutex> lk(mu);
            long n = 0;
            if (request) {
                n = ++seq;
                if (cmd == "GEN" || cmd == "GENI") solo_seq = n;
                else if (std::sscanf(line.c_str() + cmd.size(), " %d", &slot) == 1 && slot >= 0 && slot < MAX_SLOTS)
                    slot_seq[slot] = n;
            }
            lines.emplace_back(line, n);
            cv.notify_one();
        }
        const Told told{*this};
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    void hear(std::function<void()> f) {
        std::lock_guard<std::mutex> lk(mu);
        heard = std::move(f);
    }
    // the next queued line and its request number (0: not a request): waiting for one (at most `most`) when wait, else
    // only if one is there
    bool next(std::string& line, long& n, bool wait, std::chrono::milliseconds most = std::chrono::milliseconds::max()) {
        std::unique_lock<std::mutex> lk(mu);
        if (wait && most == std::chrono::milliseconds::max()) cv.wait(lk, [&] { return !lines.empty() || eof; });
        else if (wait) cv.wait_for(lk, most, [&] { return !lines.empty() || eof; });
        if (lines.empty()) return false;
        line = std::move(lines.front().first);
        n = lines.front().second;
        lines.pop_front();
        return true;
    }
    // whether the next one is that command
    bool waiting() {   // a request that nobody has looked at yet
        std::lock_guard<std::mutex> lk(mu);
        return std::any_of(lines.begin(), lines.end(), [](const auto& l) { return l.second != 0; });
    }
    bool next_is(const std::string& command) {
        std::lock_guard<std::mutex> lk(mu);
        return !lines.empty() && lines.front().first.compare(0, command.size() + 1, command + " ") == 0;
    }
    bool closed() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && lines.empty();
    }
    // the engine starts on request n / is done with it (stop_now follows STOP for it in between)
    void begin(long n) {
        std::lock_guard<std::mutex> lk(mu);
        running = n;
        stop_now = stop_upto == n;
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        running = 0;
        stop_now = false;
    }
    // f(), unless request n in this slot has been stopped. Looked at and done under the lock that a STOP and a BSTOP are noted under: each comes before it, and is heard, or behind it. false: stopped, no f()
    template <class F> bool unless_stopped(int slot, long n, F f) {
        std::lock_guard<std::mutex> lk(mu);
        if (stopped(slot, n)) return false;
        f();
        return true;
    }
    bool stopped(int slot, long n) const { return bstopped(slot, n) || stop_upto == n; }   // by either of them. From any thread, and without waiting for one
    bool bstopped(int slot, long n) const { return bstop_upto[slot] >= n; }
    bool yielded(int slot, long n) const { return yield_upto[slot] >= n; }
    // the slot a BYIELD named for solo request n, -1: none came for it
    int solo_yield(long n) const { return solo_yield_upto >= n ? solo_yield_slot.load() : -1; }
};

// begin() for a request, end() however its handling returns
struct Running {
    Input& in;
    Running(Input& i, long n) : in(i) { in.begin(n); }
    ~Running() { in.end(); }
};

}  // namespace sfnx
