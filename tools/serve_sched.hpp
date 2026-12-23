// Two persistent lane groups. A step settles the oldest window and launches that group's
// successor behind the other group. A barrier commits both before a prompt or state change.
#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <deque>
#include <utility>
#include <vector>

namespace sfnx {
// The lanes of two windows that begin together: the first half and the rest, in their order.
inline std::vector<std::vector<int>> two_groups(const std::vector<int>& rows) {
    const size_t h = (rows.size() + 1) / 2;
    std::vector<std::vector<int>> out;
    for (size_t b = 0; b < rows.size(); b += h) out.emplace_back(rows.begin() + long(b), rows.begin() + long(std::min(rows.size(), b + h)));
    return out;
}
template<class Pending> class ServeSched {
    struct Fly { std::vector<int> rows; Pending pending; };
    std::deque<Fly> fly_;
public:
    bool empty() const { return fly_.empty(); }
    template<class Launch> void start(const std::vector<int>& rows, Launch launch) {
        if (!empty()) throw std::runtime_error("serve scheduler: start with pending windows");
        for (auto& group : two_groups(rows)) {
            auto p = launch(group);
            fly_.push_back({std::move(group), std::move(p)});
        }
    }
    template<class Settle, class Ready, class Launch> void step(Settle settle, Ready ready, Launch launch) {
        if (empty()) return;
        Fly f = std::move(fly_.front());
        fly_.pop_front();
        settle(f.pending, f.rows);
        if (ready(f.rows)) {
            f.pending = launch(f.rows);
            fly_.push_back(std::move(f));
        }
    }
    template<class Settle> void drain(Settle settle) {
        while (!empty()) {
            Fly f = std::move(fly_.front());
            fly_.pop_front();
            settle(f.pending, f.rows);
        }
    }
};
} // namespace sfnx
