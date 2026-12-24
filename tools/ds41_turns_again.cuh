// The windows' tags begin again after 16.7 million (Engine::tags_room), and a turn (src/ds41_words.cuh) that still lies there from the round before says the same as the one a card waits for. For the tests of
// the launches that take turns
#pragma once
#include "../src/ds41_words.cuh"
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace turns_test {
struct Peer {
    fnx::ds41::Turns turns;
    unsigned* err;
    cudaStream_t st;
};
__global__ void k_put(fnx::ds41::Turns t, int card, int count, int use) { fnx::ds41::put_turns(t, card, count, use); }
__global__ void k_take(fnx::ds41::Turns t, int card, int count, int use, unsigned* err) {
    fnx::ds41::Patience patience(err);
    fnx::ds41::take_turns(t, card, count, use, patience);
}
// Cards 0, 1 ... are through with a launch that took its turns with this use, and nothing runs. The first card, looking for the same turns again, finds the old ones and goes on, which a launch must not:
// if it does not, this shows nothing. Once they are cleared it waits until the others have released theirs. All of them are clear on return, so the same launch can come again with the same tag and use
inline void again(const std::vector<Peer>& c, int use, const std::string& what) {
    const auto ck = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); };
    const int cards = int(c.size());
    const auto clear = [&] {
        for (int k = 0; k < cards; ++k) ck(cudaSetDevice(k)), ck(cudaDeviceSynchronize());
        for (int k = 0; k < cards; ++k) ck(cudaSetDevice(k)), fnx::ds41::turns_clear(c[size_t(k)].turns);
    };
    const auto waits = [&] {
        ck(cudaSetDevice(0)), k_take<<<1, 256, 0, c[0].st>>>(c[0].turns, 0, cards, use, c[0].err), ck(cudaGetLastError());
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return cudaStreamQuery(c[0].st) == cudaErrorNotReady;
    };
    if (waits()) throw std::runtime_error(what + ": the turns of the launch before are not there any more, so this shows nothing");
    clear();
    if (!waits()) throw std::runtime_error(what + ": a turn from before the tags began again passed for the one that is waited for");
    for (int k = 1; k < cards; ++k) ck(cudaSetDevice(k)), k_put<<<1, 256, 0, c[size_t(k)].st>>>(c[size_t(k)].turns, k, cards, use), ck(cudaGetLastError());
    clear();   // (the first card's launch ends once they are there)
    for (const auto& p : c) {
        unsigned e = 0;
        ck(cudaMemcpy(&e, p.err, 4, cudaMemcpyDeviceToHost));
        if (e) throw std::runtime_error(what + ": error bits " + std::to_string(e) + " as the turns came");
    }
}
}  // namespace turns_test
