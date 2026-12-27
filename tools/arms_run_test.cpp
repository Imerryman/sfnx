#include "arms_run.hpp"
#include "../src/given_words.hpp"
#include <cassert>
#include <cstdio>
#include <iomanip>
#include <unistd.h>

int main() {
    using namespace fnx;
    assert(arms_order(4, 0) == std::vector<size_t>({0, 1, 2, 3, 3, 2, 1, 0}));
    assert(arms_order(4, 1) == std::vector<size_t>({1, 2, 3, 0, 0, 3, 2, 1}));
    const std::vector<int> words{4, 5, 6};
    const int rows[] = {3, 4, 9};
    std::vector<int> picks(3, -1);
    assert(give_words(words, 0, rows, 3, picks) == 2);
    assert(picks == std::vector<int>({4, 5, -1}));
    char path[] = "/tmp/sfnx-arms-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    const std::vector<int> text{2, 3, 4, 5, 6};
    {
        std::ofstream out(path);
        out << std::hex << std::setw(16) << std::setfill('0') << ArmsReplies::key(text, 2) << " 3 length 4,5,6\n";
    }
    setenv("FNX_REPLIES_IN", path, 1);
    auto rejects = [](auto f) {
        try { f(); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    unsetenv("FNX_REPLIES_CONFIRM");
    assert(rejects([] { ArmsReplies in; }));
    setenv("FNX_REPLIES_CONFIRM", "1", 1);
    const ArmsReplies in;
    assert(in.at(text, 2, 3) == words);
    assert(rejects([&] { in.at(text, 2, 4); }));
    assert(rejects([&] { in.at({2, 3, 4, 9, 6}, 2, 3); }));
    assert(rejects([&] { in.at({9, 3, 4, 5, 6}, 2, 3); }));
    unlink(path);
    std::puts("arms_run_test: PASS");
}
