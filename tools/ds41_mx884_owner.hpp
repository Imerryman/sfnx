// The CUDA context must already exist so the host can bind the process and GPU.
// This is the standalone probe's protocol, independent of the engine and models.
#pragma once
#include <chrono>
#include <cstdio>
#include <poll.h>
#include <string>
#include <sys/random.h>
#include <unistd.h>

namespace mx884_owner {
using Clock = std::chrono::steady_clock;
inline std::string hex16(const void* raw) {
    const auto* p = static_cast<const unsigned char*>(raw);
    constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (int i=0; i<16; ++i) {
        s.push_back(digits[p[i] >> 4]);
        s.push_back(digits[p[i] & 15]);
    }
    return s;
}

// One fresh challenge on an attached, non-TTY stdin. A partial frame cannot
// extend the deadline. EOF, malformed data and interrupted reads all refuse.
inline bool grant(int fd, const std::string& nonce, Clock::time_point deadline) {
    const std::string expected = "GO " + nonce + "\n";
    size_t seen = 0;
    while (seen < expected.size()) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0 || left > 20000) return false;
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, int(left)) != 1 || !(p.revents & POLLIN)) return false;
        char b[64];
        const auto n = read(fd, b, sizeof b);
        if (n <= 0 || size_t(n) > expected.size()-seen || expected.compare(seen, size_t(n), b, size_t(n))) return false;
        seen += size_t(n);
    }
    return Clock::now() < deadline;
}

inline bool await_host(const void* uuid) {
    unsigned char fresh[16];
    if (getrandom(fresh, sizeof fresh, GRND_NONBLOCK) != sizeof fresh) return false;
    const auto nonce = hex16(fresh);
    const auto until = Clock::now() + std::chrono::seconds(20);
    return std::printf("mx884_owner_v1 uuid=%s nonce=%s\n", hex16(uuid).c_str(), nonce.c_str()) > 0 &&
           std::fflush(stdout) == 0 && grant(STDIN_FILENO, nonce, until);
}
} // namespace mx884_owner
