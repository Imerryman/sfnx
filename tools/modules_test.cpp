// modules_test: a prompt is refused while one of the engine's cards has not loaded its kernels ahead, whichever one it is
// (src/modules.hpp), on the CPU alone. That loading puts them there: first_launch_test. The engine's own start and its reads:
// fnx_run modules.
#include <cstdio>
#include <string>
#include <vector>

#include "../src/modules.hpp"

int main() {
    int bad = 0;
    // the cards that have them, those of the engine, and the card that is to be named (-1: not refused)
    const auto want = [&](unsigned long long on, const std::vector<int>& cards, int named) {
        fnx::modules_on = on;
        std::string said;
        try {
            fnx::require_modules(cards);
        } catch (const std::logic_error& x) {
            said = x.what();
        }
        if (named < 0 ? said.empty() : said.rfind("card " + std::to_string(named) + " ", 0) == 0) return;
        ++bad;
        std::printf("FAIL: cards %#llx loaded, %zu asked for from %d on: \"%s\", card %d expected\n", on, cards.size(), cards[0], said.c_str(), named);
    };
    want(0xf, {0, 1, 2, 3}, -1);
    for (int c = 0; c < 4; ++c) want(0xfull & ~(1ull << c), {0, 1, 2, 3}, c);
    want(0x1, {0, 1, 2, 3}, 1);         // the first alone
    want(0x30, {4, 5}, -1);             // another process's cards
    want(0x0f, {4, 5}, 4);
    want(0x10, {4, 5}, 5);
    want(1ull << 40, {40}, -1);
    want(1ull << 40, {8}, 8);
    want(0, {0}, 0);
    std::printf("modules_test: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
