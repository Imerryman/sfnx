// Exhaust the fragment and scratch identities on a CPU. This cannot exercise HMMA.
#include "../src/ds41_mx884_layout.hpp"
#include "ds41_mx884_owner.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace m = fnx::ds41::mx884;
static int checks;
static void require(bool ok) {
    ++checks;
    if (!ok) throw std::runtime_error("mx884 fragment, range or reduction mismatch");
}

// Probe owner grant on a real pipe. No CUDA context in this test.
static void check_owner() {
    using namespace mx884_owner;
    unsigned char id[16] = {0xab,0x01,0x7f,0x80,0xff};
    const auto nonce = hex16(id);
    if (nonce != "ab017f80ff0000000000000000000000") throw std::runtime_error("bad UUID conversion");
    const std::string ok = "GO " + nonce + "\n";
    auto trial = [&](const std::string& msg, bool close_writer, int milliseconds, bool expected) {
        int fds[2];
        if (pipe(fds) != 0) throw std::runtime_error("pipe");
        if (!msg.empty() && write(fds[1], msg.data(), msg.size()) != ssize_t(msg.size())) throw std::runtime_error("write");
        if (close_writer) close(fds[1]);
        const bool actual = grant(fds[0], nonce, Clock::now() + std::chrono::milliseconds(milliseconds));
        close(fds[0]);
        if (!close_writer) close(fds[1]);
        if (actual != expected) throw std::runtime_error("probe ownership frame");
    };
    trial(ok, true, 1000, true);
    trial(ok, false, 1000, true);
    trial("", true, 1000, false);
    trial(ok.substr(0,12), true, 1000, false);
    trial(ok.substr(0,12), false, 10, false);
    trial(ok, true, -1, false);
    trial("GO " + std::string(32,'0') + "\n", true, 1000, false);
    trial("NO " + nonce + "\n", true, 1000, false);
    trial(ok + "x", true, 1000, false);
    trial("GO " + nonce + std::string(1,'\0'), true, 1000, false);
    std::puts("PASS probe UUID and 10 pipe cases including wrong nonce, EOF, partial and expired grant");
}

int main() {
    check_owner();
    // The PTX tables give these coordinates within one quad pair, by lane.
    constexpr int rows[] = {0,1,0,1,4,5,4,5}, cols[] = {0,0,2,2,0,0,2,2};
    constexpr int dr[] = {0,0,2,2,0,0,2,2}, dc[] = {0,1,0,1,4,5,4,5};
    std::array<int, 64 * 33> written{};
    for (int tid = 0; tid < 256; ++tid) {
        const int l = tid % 32, p = l % 4 + (l >= 16 ? 4 : 0);
        require(m::operand(l) == p && m::group(l) == (l % 16) / 4);
        const int k = m::k_lane(tid);
        require(k == tid / 32 * 4 + (l % 16) / 4);
        for (int i = 0; i < 8; ++i) {
            int r = m::row(l,i), c = m::col(l,i);
            require(r == rows[p] + dr[i] && c == cols[p] + dc[i]);
            for (int v : {r,c}) {
                int s = m::owner(l,v);
                require(s >= 0 && s < 32 && m::group(s) == m::group(l) && m::operand(s) == v);
            }
            int index = m::partial(r,c,k);
            require(index >= 0 && index < int(written.size()) && ++written[index] == 1);
        }
    }
    for (int n=1; n<=16; ++n) {
        std::array<int, 16*8> seen{};
        for (int t=0; t<n; t+=8) for (int r=0; r<8; ++r) for (int c=0; c<8; ++c) {
            for (int k=0; k<32; ++k) require(written.at(m::partial(r,c,k)) == 1);
            if (t+c<n) ++seen.at((t+c)*8+r);
        }
        for (int i=0; i<16*8; ++i) require(seen[i] == int(i<n*8));
    }
    // Every scalar code, every sign, the two limiting repeated blocks and mixed blocks.
    const int code[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    for (int w : code) for (int q=-128; q<=127; ++q) {
        float fragment = 0;
        for (int i=0; i<32; ++i) {
            fragment += float(w)*float(q);
            require(fragment == float(w*q*(i+1)));
        }
    }
    for (int case_id=0; case_id<4096; ++case_id) {
        uint32_t rng = case_id;
        float lane[32] = {}, check[32] = {};
        for (int b=0; b<160; ++b) {
            int sum = 0;
            float mma = 0;
            for (int i=0; i<32; ++i) {
                rng = 1664525u*rng + 1013904223u;
                int q = int(rng >> 24) - 128, w = code[(rng >> 12) & 15];
                sum += q*w;
                mma += float(q)*float(w);
            }
            require(float(sum)==mma);
            float scale = (float((rng >> 8) & 1023) + 1) / 32768.0f;
            lane[b%32] += mma * scale;
            check[b%32] += float(sum) * scale;
        }
        for (int span=16; span; span/=2) {
            for (int x=0; x<span; ++x) lane[x] += lane[x+span];
            for (int x=0; x<32; ++x) if (!(x & span)) check[x] += check[x^span];
        }
        require(lane[0] == check[0]);
    }
    std::printf("PASS %d CPU fragment, scratch, tail, integer code and synthetic reduction checks\n",checks);
}
