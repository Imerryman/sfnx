// What tools/cpu_pool_test.cpp cannot see of the pool's dispatch; its own functions do the work here.
//   --tsan     test_back_to_back and test_warm at a size ThreadSanitizer can bear (build this and src/cpu_pool.cpp with
//              -fsanitize=thread)
//   --stalls   workers and caller stopped by a signal at any instruction, for up to 3 ms, batch after batch and guess after guess
//   --asleep   a pool asleep uses no processor time, and wakes
//   --guess    guesses: named twice, more than WARM_MAX, dropped by a run
//   --refused  a thread that cannot be made: the constructor throws and leaves none running
//   --wide     a guess at an expert of more than 8,388,608 pieces (4 GB of memory)
//   no argument: all but --tsan and --wide
#include "cpu_pool_extra_case.hpp"

#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace {

std::vector<int> tids() {
    std::vector<int> v;
    DIR* d = opendir("/proc/self/task");
    while (const dirent* e = readdir(d))
        if (e->d_name[0] != '.') v.push_back(std::atoi(e->d_name));
    closedir(d);
    return v;
}

double cpu_ms() {
    timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

std::atomic<unsigned> stall_seed{1};
std::atomic<long> stalled{0};
void stall(int) {
    const int e = errno;
    unsigned x = stall_seed.fetch_add(0x9E3779B9u);
    x ^= x >> 15, x *= 0x2c1b3c6du, x ^= x >> 12;
    const timespec t{0, x % 4 ? (long) (x >> 8) % 100000 : (long) (x >> 8) % 3000000};
    nanosleep(&t, nullptr);
    stalled.fetch_add(1);
    errno = e;
}

void test_stalls(int node) {
    const Case c(node);
    struct sigaction sa {};
    sa.sa_handler = stall;
    sigaction(SIGUSR1, &sa, nullptr);
    for (int spin : {0, 50, 20000}) {
        const std::vector<int> before = tids();
        PoolOpts po;
        po.threads = 5, po.spin_us = spin;
        CpuPool pool(*c.A, po);
        std::vector<int> mine{(int) syscall(SYS_gettid)};
        for (int t : tids())
            if (std::find(before.begin(), before.end(), t) == before.end()) mine.push_back(t);
        std::atomic<bool> stop{false};
        std::thread by([&] {
            Rng r(3);
            while (!stop) {
                syscall(SYS_tgkill, getpid(), mine[(size_t) r.below((int) mine.size())], SIGUSR1);
                std::this_thread::sleep_for(std::chrono::microseconds(r.below(120)));
            }
        });
        Rng r(4);
        int bad = 0, runs = 0;
        const long s0 = stalled;
        for (const uint64_t t0 = now_ns(); now_ns() - t0 < 8000000000ull; ++runs) {
            for (int g = r.below(3); g-- > 0;) {
                int slot[3];
                for (int& s : slot) s = r.below(10) - 1;
                pool.warm(r.below(2), slot, 3);
            }
            std::string why;
            if (!c.run(pool, (size_t) r.below((int) c.bs.size()), why) && bad++ < 3) fail("stalls, spin " + std::to_string(spin) + ", batch " + std::to_string(runs) + ": " + why);
        }
        stop = true;
        by.join();
        if (!bad) ok("stalls: " + std::to_string(runs) + " batches bit for bit, threads stopped " + std::to_string(stalled - s0) + " times, spin " + std::to_string(spin) + " us");
    }
    signal(SIGUSR1, SIG_IGN);
}

void test_asleep(int node) {
    const Case c(node);
    for (int spin : {0, 1000}) {
        PoolOpts po;
        po.threads = 6, po.spin_us = spin;
        CpuPool pool(*c.A, po);
        std::string why;
        double worst = 0;
        for (int k = 0; k < 5; ++k) {
            if (!c.run(pool, 1, why)) fail("asleep: " + why);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));   // asleep by now, also on a crowded box
            const int s = 1;
            pool.warm(0, &s, 1);   // wakes nobody
            const uint64_t read = pool.warmed();
            const double t0 = cpu_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            worst = std::max(worst, cpu_ms() - t0);
            if (pool.warmed() != read) fail("asleep: somebody read a guess");
        }
        // (this thread's own wake-up, and nothing else)
        if (worst > 0.5) fail("asleep, spin " + std::to_string(spin) + ": " + std::to_string(worst) + " ms of processor time in 300 ms");
        else ok("asleep, spin " + std::to_string(spin) + ": at most " + std::to_string(worst) + " ms of processor time in 300 ms, 11 workers");
    }
}

void test_guess_rules(int node) {
    const Case c(node);
    PoolOpts po;
    po.threads = 3, po.spin_us = 10000000;
    CpuPool pool(*c.A, po);
    const auto grows = [&](const std::vector<int>& slots, size_t experts, const char* what) {
        const uint64_t before = pool.warmed();
        pool.warm(1, slots.data(), (int) slots.size());
        for (int w = 0; w < 3000 && pool.warmed() - before < experts * c.expert(); ++w) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (pool.warmed() - before != experts * c.expert())
            fail(std::string("guess, ") + what + ": " + std::to_string(pool.warmed() - before) + " bytes read, want " + std::to_string(experts * c.expert()));
    };
    const int fails0 = fails;
    grows({3, 3, 1, 3}, 2, "an expert named again");
    grows({0, 1, 2, 3, 4, 5, 6, 7, 7, 0}, 8, "all eight");
    grows({9, -5, 8}, 0, "none the layer has");
    pool.warm(-1, nullptr, 0), pool.warm(2, nullptr, 0);
    // each of many guesses dropped by a run at once: far fewer bytes than were guessed, no wrong bit, and nothing read after it
    const uint64_t before = pool.warmed();
    const int all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    for (int k = 0; k < 300; ++k) {
        pool.warm(k % 2, all, 8);
        std::string why;
        if (!c.run(pool, 0, why)) fail("guess dropped by a run: " + why);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const uint64_t after = pool.warmed();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (pool.warmed() != after) fail("a dropped guess is still read");
    // by number, of both layers: begun in the middle of the first expert and stopped in the middle of the last. What two such guesses read of an expert is all of it, wherever they are cut
    std::vector<uint64_t> none((size_t) pool.parts(), 0), at(none), all_of(none);
    for (int p = 0; p < pool.parts(); ++p) all_of[(size_t) p] = pool.pieces(p);
    const auto part = [&](const std::vector<uint64_t>& numbers, const std::vector<uint64_t>& begin, const std::vector<uint64_t>& upto) {
        const uint64_t was = pool.warmed();
        pool.warm(numbers.data(), (int) numbers.size(), begin.data(), upto.data());
        for (int p = 0; p < pool.parts(); ++p)
            for (int w = 0; w < 3000 && pool.warm_at(p) < upto[(size_t) p]; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (int p = 0; p < pool.parts(); ++p) if (pool.warm_at(p) != upto[(size_t) p]) fail("a guess by number stops at " + std::to_string(pool.warm_at(p)) + ", not " + std::to_string(upto[(size_t) p]));
        return pool.warmed() - was;
    };
    for (const double cut : {0.0, 0.01, 0.35, 0.8, 1.0}) {
        for (size_t p = 0; p < at.size(); ++p) at[p] = (uint64_t) (cut * (double) all_of[p]);
        auto two = all_of, one_and = at;
        for (size_t p = 0; p < at.size(); ++p) two[p] *= 2, one_and[p] += all_of[p];
        const uint64_t head = part({pool.number(1, 3)}, none, at), whole = head + part({pool.number(1, 3)}, at, all_of);
        const uint64_t more = part({pool.number(1, 2), pool.number(0, 4)}, at, one_and) + part({pool.number(0, 4), pool.number(1, 2)}, at, two);   // the first one without its head, then both, the other one in two goes
        if (whole != c.expert()) fail("an expert read in two goes, cut at " + std::to_string(cut) + ": " + std::to_string(whole) + " bytes, not " + std::to_string(c.expert()));
        if (more != 3 * c.expert() - head) fail("three experts by number, cut at " + std::to_string(cut) + ": " + std::to_string(more) + " bytes, not " + std::to_string(3 * c.expert() - head));
    }
    for (int k = 0; k < 300; ++k) {   // and dropped by runs: where it was is between its beginning and its end, and no bit is wrong
        const uint64_t numbers[] = {pool.number(k % 2, k % 8), pool.number(1 - k % 2, 5)};
        for (size_t p = 0; p < at.size(); ++p) at[p] = all_of[p] * (uint64_t) (k % 7) / 7, all_of[p] *= 2;
        pool.warm(numbers, 2, at.data(), all_of.data());
        std::string why;
        if (!c.run(pool, 0, why)) fail("guess by number dropped by a run: " + why);
        for (size_t p = 0; p < at.size(); ++p) {
            if (const uint64_t got = pool.warm_at((int) p); got < at[p] || got > all_of[p]) fail("a guess that a run took back was at " + std::to_string(got) + ", outside " + std::to_string(at[p]) + " to " + std::to_string(all_of[p]));
            all_of[p] /= 2;
        }
    }
    if (fails == fails0) ok("guesses: named twice, eight, none; by number, cut anywhere; 300 dropped by runs, " + std::to_string((double) (after - before) / (300.0 * 8 * (double) c.expert()) * 100) + "% of them read");
}

void test_refused(int node) {
    const Case c(node);
    const size_t before = tids().size();
    rlimit old{}, tight{};
    getrlimit(RLIMIT_AS, &old);
    long pages = 0;
    if (FILE* f = std::fopen("/proc/self/statm", "r")) {
        if (std::fscanf(f, "%ld", &pages) != 1) pages = 0;
        std::fclose(f);
    }
    tight = old;
    tight.rlim_cur = (rlim_t) pages * (rlim_t) sysconf(_SC_PAGESIZE) + (400u << 20);   // some 8 MB stacks, not 400 of them
    setrlimit(RLIMIT_AS, &tight);
    std::string said;
    try {
        PoolOpts po;
        po.threads = 200;
        CpuPool pool(*c.A, po);
    } catch (const std::exception& e) {
        said = e.what();
    }
    setrlimit(RLIMIT_AS, &old);
    for (int w = 0; w < 200 && tids().size() > before; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (said.empty()) not_checked("a thread that cannot be made: all 399 were");
    else if (tids().size() != before) fail("a thread that cannot be made: " + std::to_string(tids().size() - before) + " left running");
    else ok("a thread that cannot be made (" + said + "): none left running");
}

// An expert of 32 -> 89,478,496 -> 8 has 8,388,609 pieces, the last one's number the first with bit 23 set
void test_wide(int node) {
    ExpertShape s;
    s.k_in = 32, s.ff = 89478496, s.n_out = 8, s.nexp = 1, s.gated = true, s.act = Act::SWIGLU;
    const NumaArena A(s, {node}, {1});
    PoolOpts po;
    po.threads = 4, po.spin_us = 60000000, po.max_rows = 1, po.max_ent = 1;
    CpuPool pool(A, po);
    const size_t whole = (2 * A.unit_bytes(NumaArena::UP) + A.unit_bytes(NumaArena::DOWN)) * (size_t) s.nb();
    const int slot = 0;
    pool.warm(0, &slot, 1);
    for (int w = 0; w < 60000 && pool.warmed() < whole; ++w) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (pool.warmed() != whole) fail("a guess of 8,388,609 pieces: " + std::to_string(pool.warmed()) + " bytes read of " + std::to_string(whole));
    else ok("a guess of 8,388,609 pieces: read whole, " + std::to_string(whole) + " bytes");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(600));
        std::printf("FAIL: cpu_pool_extra_test still running after 600 s (a hang?)\n");
        std::fflush(stdout);
        std::_Exit(2);
    }).detach();
    try {
        const int node = topology().nodes[0];
        if (only == "--tsan") {
            const Case c(node);
            test_back_to_back(c.M, *c.A, c.bs, c.want, 150);
            test_warm(c.M, *c.A, c.bs, c.want, 100);
        }
        if (only == "--wide") test_wide(node);
        if (only.empty() || only == "--stalls") test_stalls(node);
        if (only.empty() || only == "--asleep") test_asleep(node);
        if (only.empty() || only == "--guess") test_guess_rules(node);
        if (only.empty() || only == "--refused") test_refused(node);
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    std::printf("cpu_pool_extra_test %s: %s\n", only.c_str(), fails ? (std::to_string(fails) + " FAILED").c_str() : "all passed");
    return fails ? 1 : 0;
}
