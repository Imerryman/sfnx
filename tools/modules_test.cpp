// modules_test: a prompt is refused while one of the engine's cards has not loaded its kernels ahead, whichever one it is
// (src/modules.hpp), on the CPU alone. That loading puts them there: first_launch_test. The engine's own start and its reads:
// fnx_run modules.
#include <array>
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
    // a module whose source file does not say so is named by its first kernel, wherever the others have theirs. What counts is the kernel that a file has registered, not what one is called
    const int a = 0, b = 0, c = 0, d = 0;   // four modules, and their kernels
    const char k[8] = {};
    using fnx::ProgramKernel;
    const auto says = [&](const std::vector<ProgramKernel>& all, const std::vector<const void*>& known, const std::vector<std::string>& names) {
        const std::vector<std::string> got = fnx::left_out(all, known);
        if (got == names) return;
        ++bad;
        std::printf("FAIL: of %zu kernels %zu modules left out, %zu expected\n", all.size(), got.size(), names.size());
    };
    says({}, {}, {});
    says({{&a, k, "one"}, {&a, k + 1, "k_here"}, {&b, k + 2, "k_here"}, {&b, k + 3, "two"}}, {k + 2, k + 1}, {});
    says({{&a, k, "one"}, {&a, k + 1, "two"}, {&b, k + 2, "k_here"}}, {k + 2}, {"one"});
    says({{&c, k, "six"}, {&a, k + 1, "one"}, {&b, k + 2, "k_here"}, {&a, k + 3, "k_here"}, {&d, k + 4, "ten"}, {&c, k + 5, "two"}}, {k + 2, k + 3}, {"six", "ten"});
    says({{&a, k, "k_here_extra"}, {&a, k + 1, "k_here"}, {&b, k + 2, "k_here"}}, {k + 2}, {"k_here_extra"});   // (one that is called so and that nobody has registered)
    // what the kernels took of a card is what they took the first time, for every engine after it
    fnx::ModulesTook took;
    took.first(3, 38), took.first(3, 0), took.first(0, 0), took.first(0, 38);
    if (took.of(3) != 38 || took.of(0) != 0 || took.of(1) != 0) ++bad, std::printf("FAIL: taken of cards 3, 0 and 1: %zu, %zu, %zu; 38, 0 and 0 expected\n", took.of(3), took.of(0), took.of(1));
    // the reserve without what the kernels have taken of the card, and never less than nothing
    for (const auto& [reserve, took, left] : std::vector<std::array<size_t, 3>>{{512, 38, 474}, {512, 0, 512}, {38, 38, 0}, {30, 38, 0}, {0, 38, 0}})
        if (fnx::reserve_after(reserve, took) != left) ++bad, std::printf("FAIL: %zu in reserve and %zu taken leave %zu\n", reserve, took, fnx::reserve_after(reserve, took));
    std::printf("modules_test: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
