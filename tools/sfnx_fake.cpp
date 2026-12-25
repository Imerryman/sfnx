// bin/sfnx_fake: the server that is served (tools/sfnx.cpp, word for word: its arguments, its reader of lines, who comes when, what it says) with sfnx_server_test's simulated engine behind it, as a program of its own.
// For the rehearsal of a lab that starts the engine and talks to it itself (serve/ds41/rehearse.sh, SERVER=). The simulated session finds a prompt's checkpoints as the real one does and counts pages, so "went on from
// where" is the real answer; times mean nothing: a window takes 2 ms, a prompt 1 ms for 50 tokens. What an Engine asks of its settings is bin/ds41_rules' to say.
#define SFNX_SERVER_TEST
#include "sfnx.cpp"

namespace {
using Clock = std::chrono::steady_clock;
struct Cards {   // prompts in line get on one after another, whenever the server lets time pass
    fnx::Engine& e;
    long on = 0;
    Clock::time_point since{};
    void pass(int ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        e.waits.clear(), e.actions.clear(), e.commits.clear(), e.groups.clear(), e.queried_pending.clear(), e.rounds = 0;   // (a test counts these, and stops a server that goes on for ever)
        for (auto& [id, r] : e.in_line) {
            if (r.through || !e.claim(r)) continue;
            if (on != id) on = id, since = Clock::now(), ++e.moved;
            if (Clock::now() - since >= std::chrono::milliseconds(r.tokens / 50)) r.through = true, ++e.moved;
            return;
        }
    }
};
}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    Args a;
    fnx::Model m;
    fnx::Engine e;
    try {
        std::vector<char*> all(argv, argv + argc);
        char mtp[] = "--mtp", none[] = "none";
        all.push_back(mtp), all.push_back(none);   // (built without DeepSeek's part it wants a draft layer's folder, which nobody opens here)
        a = parse_args(int(all.size()), all.data());
        check_route_env();
        check_test_prompt();
        auto& line = fnx::Engine::line_option;
        line.how = int(fnx::env_int("FNX_DS41_READ_LINE", 0));
        line.stand_ms = int(fnx::env_int("FNX_DS41_READ_LINE_STAND_MS", 150)), line.beside_to = int(fnx::env_int("FNX_DS41_READ_LINE_BESIDE_TO", 0));
        e.available = int(fnx::env_int("FNX_DS41_POOL_POSITIONS", 393216) / fnx::KVP_POS);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "sfnx: %s\n", ex.what());
        return 2;
    }
    Cards cards{e};
    e.paged = e.real = true;
    e.meanwhile = [&](int) { cards.pass(1); };
    e.after_settle = [&] { cards.pass(2); };
    Input in;
    try {
        Server srv(a, m, e, in);
        say("INFO engine=sfnx version=0.2 numbers=1 waits=1 spec=" + std::to_string(a.K) + " conversation_cache_mib=" + std::to_string(a.cache_mib) + " turn=" + std::to_string(TURN) +
            (a.batch > 1 ? " batch_slots=" + std::to_string(a.batch) + " slot_cache=1 solo=0" + srv.announces() : ""));
        say("READY " + std::to_string(a.max_ctx) + " stop");
        std::thread([&] { in.run(); }).detach();
        srv.run();
    } catch (const std::exception& ex) {
        fail(ex);
    }
    std::fflush(stdout);
    std::_Exit(0);
}
