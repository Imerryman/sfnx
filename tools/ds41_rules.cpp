// What an Engine and a lab's runs ask of their settings and lists, by the very rules, without a card or a model: of the environment as it stands, then of fnx_run's runs behind it, if there are any ("@NAME=VALUE" holds for
// the ones after it). fnx_run itself looks at its runs before the load, but lets one of turns=, line= or bulk= fail by itself, five minutes later on the cards. A rehearsal puts every line of a work script to this
// (serve/ds41/rehearse.sh, RULES=), and what a server is started with or told between two phases. Exit code 0: all of it would be taken; 2: something would not, and it says what.
#include "../src/ds41_draft_cards.hpp"
#include "../src/ds41_load_options.hpp"
#include "../src/ds41_sets.hpp"
#include "../src/ds41_tries.hpp"
#include "../src/ds41_visits.hpp"
#include "../src/ds41_window_option.hpp"
#include "turns.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace fnx::ds41;
using fnx::env_int;

namespace {
void set(const std::string& name, const std::optional<std::string>& value) { value && !value->empty() ? setenv(name.c_str(), value->c_str(), 1) : unsetenv(name.c_str()); }
std::vector<std::string> parts(const std::string& s, char at) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string x; std::getline(in, x, at);) out.push_back(x);
    return out;
}

// Engine::Engine and Engine::bulk_settings, as far as their settings go. load: what the Model was loaded with
void engine(const LoadOptions& load) {
    const auto bulk = bulk_option(true, load.compact);
    if (bulk.rows > load.bulk.rows) throw std::runtime_error("FNX_DS41_BULK_ROWS: more than the Model was loaded with");
    settings_fit(tries_option(), tile_rows_option(), stands(load.split, bulk.rows));
    const auto on = [](const char* name) { return env_int(name, 0) == 1; };
    window_fits(window_option(), load.cpu_pool, on("FNX_DS41_SUM_FIRST"), on("FNX_DS41_DENSE_FAST") && on("FNX_DS41_ATTN_FAST") && on("FNX_DS41_ATTN_MMA"));
    (void) read_line_option(bulk.rows && bulk.beside);
}

// turns=IDS.bin,CUTS,REPS,ARM[,ARM...] (fnx_run's turns_run): the list, and an Engine with each arm's settings
void turns(const LoadOptions& load, const std::string& run) {
    const auto a = parts(run.substr(6), ',');
    if (a.size() < 4 || std::atoi(a[2].c_str()) < 1) throw std::runtime_error("turns=IDS.bin,CUTS,REPS,ARM[,ARM...]");
    const std::vector<std::string> arms(a.begin() + 3, a.end());
    std::ifstream list(a[1]);
    if (!list) throw std::runtime_error("no list " + a[1]);
    const auto tokens = env_int("FNX_RULES_TOKENS", (long long) (std::filesystem::file_size(a[0]) / 4));   // (a rehearsal's texts are cut short: how long the real one is)
    const bool moves = std::any_of(arms.begin(), arms.end(), [](const std::string& arm) { return !arm.rfind("moved", 0); });
    const auto plan = turns_cuts(list, size_t(tokens), int(env_int("FNX_TURNS_FORCED", 1)), std::getenv("FNX_TURNS_TABLE") != nullptr, moves);
    engine(load);
    for (const auto& arm : arms) {
        std::vector<std::pair<std::string, std::optional<std::string>>> was;
        for (const auto& x : parts(arm, '+')) {
            const size_t eq = x.find('=');
            if (eq == std::string::npos) continue;   // ("-", "moved", "direct")
            const std::string name = x.substr(0, eq);
            if (name.rfind("FNX_DS41_BULK_", 0)) throw std::runtime_error("turns: FNX_DS41_BULK_NAME=VALUE, not '" + x + "'");
            std::string value = x.substr(eq + 1);
            std::replace(value.begin(), value.end(), ':', ',');
            const char* old = std::getenv(name.c_str());
            was.push_back({name, old ? std::optional<std::string>(old) : std::nullopt});
            setenv(name.c_str(), value.c_str(), 1);
        }
        engine(load);
        for (const auto& [name, value] : was) set(name, value);
    }
    std::printf("ds41_rules: %s: %zu reads, %zu arms\n", run.c_str(), plan.reads.size() - 1, arms.size());
}
}  // namespace

int main(int argc, char** argv) {
    std::string at = "what the load reads";
    try {
        const auto load = load_options(0);
        (void) draft_cards_option();
        if (argc < 2) at = "an Engine", engine(load);
        for (int i = 1; i < argc; ++i) {
            at = argv[i];
            if (at[0] == '@') {
                const size_t eq = at.find('=');
                if (eq == std::string::npos) throw std::runtime_error("@FNX_NAME=VALUE");
                set(at.substr(1, eq - 1), at.substr(eq + 1));
            } else if (!at.rfind("turns=", 0)) turns(load, at);
            else engine(load);
        }
    } catch (const std::exception& e) {
        std::printf("ds41_rules: REFUSED: %s: %s\n", at.c_str(), e.what());
        return 2;
    }
    std::printf("ds41_rules: all of it is taken\n");
}
