// When the drafter's rings are seeded behind a window's results (FNX_DS41_SEED_BEHIND): who waits for whom. No CUDA in here, so that it is tested without a card (tools/ds41_contract_test.cpp).
// Streams is what the engine has two streams and an event for:
//   follow(results)  the seed's stream waits for a window's results
//   done()           the seed's stream marks that a seed is through
//   wait()           the target's stream waits for that mark
#pragma once
#include <mutex>
namespace fnx::ds41 {
template <class Streams>
class SeedTurn {
public:
    explicit SeedTurn(Streams s) : s_(s) {}
    // Behind `results`, on a stream of its own: the sampler, which comes right behind a window on the target's stream, does not stand in line behind the seed.
    template <class Event, class Launch>
    void behind(Event results, Launch&& launch) {
        std::lock_guard<std::mutex> l(mu_);
        s_.follow(results);
        open_ = true;   // (from here on something may run that nobody has waited for, also if one of its launches fails)
        launch();
        s_.done();
    }
    // Whatever goes on to the target's stream from here on comes after the last seed. For all that reads or writes the rings, the taps, the seed's rows or its scratch: the next window (whose
    // last layers write taps and rows), a draft, a bulk read's own seed, a lane's reset, and its state on the way out or in. Once is enough, since they are all on that one stream.
    void settle() {
        std::lock_guard<std::mutex> l(mu_);
        if (!open_) return;
        s_.wait();
        open_ = false;
    }

private:
    Streams s_;
    std::mutex mu_;   // (a bulk read launches from a thread of its own)
    bool open_ = false;
};
}  // namespace fnx::ds41
