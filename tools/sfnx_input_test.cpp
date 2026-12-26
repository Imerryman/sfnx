// sfnx_input_test: sfnx's stdin handling (sfnx_input.hpp) on scripted input, no GPU: which request each STOP, BSTOP
// and BYIELD acts on, whatever order the lines come in and however long a request waits in the queue.
//
//   bin/sfnx_input_test
#include "sfnx_input.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    std::printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// the queued lines of `script` (all of it read first: the engine had not reached any of them), with their numbers
struct Fed {
    sfnx::Input in;
    std::vector<std::pair<std::string, long>> q;
    explicit Fed(const std::string& script) {
        std::istringstream is(script);
        in.run(is);
        std::string line;
        long n = 0;
        while (in.next(line, n, false)) q.emplace_back(line, n);
    }
};

}  // namespace

int main() {
    {
        Fed f("GEN 5 1,2\nBGEN 1 5 3\nQUIT\n");
        expect(f.q.size() == 3 && f.q[0].second == 1 && f.q[1].second == 2 && f.q[2].second == 0,
               "requests numbered in arrival order, other lines 0");
        expect(f.in.closed(), "closed at the end of input with the queue drained");
    }
    {
        Fed f("STOP\nGEN 5 1,2\n");
        f.in.begin(f.q[0].second);
        expect(!f.in.stop_now, "a STOP before a GEN's line does not stop it");
        f.in.end();
    }
    {
        Fed f("GEN 5 1,2\nSTOP\n");
        f.in.begin(f.q[0].second);
        expect(f.in.stop_now, "a STOP after a GEN's line stops it, though the engine reaches it later");
        f.in.end();
        expect(!f.in.stop_now, "stop_now is down between requests");
    }
    {
        // the case that clearing on arrival got wrong: A runs, STOP is meant for it, and B's line comes in before the
        // engine looks at the flag
        Fed f("GEN 5 1\n");
        f.in.begin(f.q[0].second);
        std::istringstream more("STOP\nGEN 5 2\n");
        f.in.run(more);
        expect(f.in.stop_now, "a STOP for the running request survives the next request's line");
        f.in.end();
        std::string line;
        long n = 0;
        f.in.next(line, n, false);
        f.in.begin(n);
        expect(!f.in.stop_now, "... and the request whose line came after it is not stopped");
        f.in.end();
    }
    {
        // a STOP after two queued lines: for the latest only (the front end sends a request's line and its STOP under one
        // control lock; the older line is another client's request)
        Fed f("GEN 5 1\nGEN 5 2\nSTOP\n");
        f.in.begin(f.q[0].second);
        const bool first = f.in.stop_now;
        f.in.end();
        f.in.begin(f.q[1].second);
        expect(!first && f.in.stop_now, "a STOP after two queued requests' lines stops the latest and not the older one");
        f.in.end();
    }
    {
        // a STOP while an older request runs and a newer line is queued: for the newer one, not the running one
        Fed f("GEN 5 1\nGEN 5 2\n");
        f.in.begin(f.q[0].second);
        std::istringstream more("STOP\n");
        f.in.run(more);
        expect(!f.in.stop_now, "a STOP for the latest line does not stop an older running request");
        f.in.end();
        f.in.begin(f.q[1].second);
        expect(f.in.stop_now, "... and stops the latest when it begins");
        f.in.end();
    }
    for (const std::string stop : {"STOP", "BSTOP 1"}) {   // unless_stopped: what is to be done for a request, unless it has been stopped
        bool did = false;
        const auto doing = [&] { did = true; };
        Fed before("BGEN 1 5 1\n" + stop + "\n"), late("BGEN 1 5 1\n" + stop + "\nBGEN 1 5 2\n"), none("BGEN 1 5 1\n");
        const bool stopped = !before.in.unless_stopped(1, before.q[0].second, doing) && !did;
        expect(stopped, (stop + ": what was to be done is not").c_str());
        expect(late.in.unless_stopped(1, late.q[1].second, doing) && did, (stop + " for the one before: it is").c_str());
        // one that comes while it is being done is noted behind it, and not in the middle
        std::atomic<bool> noted{false};
        bool meanwhile = false;
        std::thread front;
        const long n = none.q[0].second;
        const bool done = none.in.unless_stopped(1, n, [&] {
            front = std::thread([&] {
                std::istringstream more(stop + "\n");
                none.in.run(more);
                noted = true;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            meanwhile = noted || none.in.bstopped(1, n) || none.in.stop_upto == n;
        });
        front.join();
        expect(done && !meanwhile && !none.in.unless_stopped(1, n, doing), (stop + " while it is being done: noted behind it").c_str());
    }
    {
        Fed f("BSTOP 2\nBYIELD 2\nBGEN 2 5 1\n");
        const long n = f.q[0].second;
        expect(!f.in.bstopped(2, n) && !f.in.yielded(2, n), "BSTOP / BYIELD before a slot's BGEN line do not act on it");
    }
    {
        Fed f("BGEN 2 5 1\nBGEN 3 5 1\nBSTOP 2\nBYIELD 3\n");
        const long a = f.q[0].second, b = f.q[1].second;
        expect(f.in.bstopped(2, a) && !f.in.bstopped(3, b), "BSTOP acts on its own slot's request only");
        expect(f.in.yielded(3, b) && !f.in.yielded(2, a), "BYIELD acts on its own slot's request only");
    }
    {
        Fed f("BGEN 2 5 1\nBSTOP 2\nBGEN 2 5 9\n");
        expect(f.in.bstopped(2, f.q[0].second) && !f.in.bstopped(2, f.q[1].second),
               "a slot's next BGEN is not stopped by the BSTOP for the one before");
    }
    {
        Fed f("GEN 5 1,2\nBYIELD 4\n");
        expect(f.in.solo_yield(f.q[0].second) == 4, "BYIELD after a GEN's line gives its read way into the slot named");
    }
    {
        Fed f("BYIELD 4\nGEN 5 1,2\n");
        expect(f.in.solo_yield(f.q[0].second) == -1, "a BYIELD before a GEN's line does not act on it");
    }
    {
        Fed f("GEN 5 1\nBYIELD 4\nGEN 5 2\n");
        expect(f.in.solo_yield(f.q[1].second) == -1, "a BYIELD for one GEN does not act on the next");
    }
    {
        Fed f("GEN 5 1\nBGEN 3 5 1\nBYIELD 3\n");
        // a BYIELD names a slot: for BGEN 3 it is that read's; the solo request before it is not on the control lines
        // then (the front end sends one request's control lines at a time), so its number is behind
        expect(f.in.yielded(3, f.q[1].second), "BYIELD for a BGEN's slot acts on that BGEN");
    }
    {   // the request that gave way in slot 2 is not coming back for its part there: that is said under its number
        Fed f("BGEN 2 5 1\nBYIELD 2\n");
        const long first = f.q[0].second;
        const auto hears = [&](const std::string& line) { std::istringstream is(line + "\n"); f.in.run(is); };
        f.in.owed[2] = f.in.owed[4] = first;   // (as the server notes it: 4 for the number alone)
        hears("BGONE 2 " + std::to_string(first + 1)), hears("BGONE 2"), hears("BGONE 9 " + std::to_string(first)), hears("BGONE 2 " + std::to_string(first) + "x");
        expect(f.in.owed[2] == first, "BGONE under another number, without one, for no slot or with more behind it ends no claim");
        hears("BGONE 2 " + std::to_string(first));
        expect(f.in.owed[2] == 0 && f.in.owed[4] == first, "BGONE ends the claim on its slot's lane");
        // the next one in the slot gives way as well, and the first one's line comes late, or twice
        hears("BGEN 2 5 9");
        const long next = f.in.seq;
        f.in.owed[2] = next;
        hears("BGONE 2 " + std::to_string(first));
        expect(next != first && f.in.owed[2] == next, "a late BGONE leaves the next one's claim alone");
        expect(!f.in.bstopped(2, first) && !f.in.bstopped(2, next), "and stops nobody");
    }
    {
        Fed f("BGEN 6 5 1\nBGEN 8 5 1\nBGEN 9 5 1\nBSTOP 9\nBYIELD 8\n");
        const auto a = f.q.at(0).second, b = f.q.at(1).second, c = f.q.at(2).second;
        expect(!f.in.bstopped(6, a) && !f.in.bstopped(8, b) && f.in.bstopped(9, c), "tenth slot stops independently");
        expect(!f.in.yielded(6, a) && f.in.yielded(8, b) && !f.in.yielded(9, c), "ninth slot yields independently");
    }
    {
        Fed f("BSTOP 10\nBYIELD -1\nGEN 5 1\n");
        expect(f.q.size() == 1 && f.q[0].first == "GEN 5 1", "BSTOP / BYIELD outside the slots are dropped, not queued");
        expect(f.q[0].second == 1, "and take no request number");
    }
    {
        // "BSTOP x" has no slot number: it is no control line, so it is queued (the engine answers ERR for it)
        Fed f("BSTOP x\n");
        expect(f.q.size() == 1 && f.q[0].second == 0, "a malformed BSTOP is queued as a line, not a request");
    }
    {
        Fed f("GEN 5 1\r\nSTOP\r\n");
        f.in.begin(f.q[0].second);
        expect(f.q[0].first == "GEN 5 1" && f.in.stop_now, "CRLF line ends");
        f.in.end();
    }
    {
        std::mt19937 rng(5);
        const auto pick = [&](const std::string& from) { return from[rng() % from.size()]; };
        bool same = true;
        for (int n = 0; n < 20000; ++n) {
            std::string line;
            for (int k = int(rng() % 40); k > 0; --k) line += pick("ab=,1   \t\r");
            std::istringstream is(line);
            sfnx::Words words{line};
            std::string a, b;
            bool more = true;
            while (more) {
                const bool x = bool(is >> a), y = words.next(b);
                same = same && x == y && (!x || a == b);
                more = x && y;
            }
        }
        expect(same, "a line's words are those a stream gives");
        // item by item into a string each, and parse_whole
        const auto slow = [](const std::string& s, int vocab, std::vector<int>& out) -> std::string {
            std::vector<std::string> items(1);
            for (char c : s)
                if (c == ',') items.emplace_back();
                else items.back() += c;
            out.clear();
            for (const std::string& t : items) {
                long long v = 0;
                if (!fnx::parse_whole(t.c_str(), v)) return "token id '" + t + "' is not a whole number";
                if (v < 0 || v >= vocab) return "token id " + t + " outside the vocabulary";
                out.push_back(int(v));
            }
            return "";
        };
        same = true;
        for (int n = 0; n < 200000; ++n) {
            std::string s;
            const std::string of = n % 3 ? "0123456789,,," : "0123456789,,+- x.";
            for (int k = int(rng() % 24); k > 0; --k) s += pick(of);
            std::vector<int> a, b;
            const std::string x = slow(s, 129280, a), y = sfnx::read_ids(s, 129280, b);
            same = same && x == y && (!x.empty() || a == b);
        }
        expect(same, "ids and what is wrong with them are the slow way's");
        std::string s;
        for (int k = 0; k < 134000; ++k) s += (k ? "," : "") + std::to_string(rng() % 129280);
        std::vector<int> a, b;
        const auto ms = [](auto f) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const double was = ms([&] { slow(s, 129280, a); }), is = ms([&] { sfnx::read_ids(s, 129280, b); });
        expect(a == b && a.size() == 134000, "134,000 ids");
        std::printf("134,000 ids: %.1f ms item by item, %.2f ms in place\n", was, is);
    }
    std::printf(failures ? "sfnx_input_test: %d FAILED\n" : "sfnx_input_test: all ok\n", failures);
    return failures ? 1 : 0;
}
