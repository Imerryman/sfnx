#pragma once

#include "ref_tokens.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds41_compare {

struct Args {
    std::string text, mode, base;
    int first, count;
};

inline Args score_args(const std::string& run) {
    std::vector<std::string> fields;
    for (size_t from = 6, end; from <= run.size(); from = end + 1) {
        end = run.find(',', from);
        if (end == std::string::npos) end = run.size();
        fields.push_back(run.substr(from, end - from));
    }
    if (fields.size() != 5 || (fields[3] != "window" && fields[3] != "bulk" && fields[3] != "base"))
        throw std::runtime_error("score=TEXT.bin,FIRST,COUNT,base|window|bulk,BASE.f32");
    size_t used = 0;
    const int first = std::stoi(fields[1], &used);
    if (used != fields[1].size() || first < 1) throw std::runtime_error("score: invalid first target position");
    const int count = std::stoi(fields[2], &used);
    if (used != fields[2].size() || count < 1) throw std::runtime_error("score: invalid target count");
    return {fields[0], fields[3], fields[4], first, count};
}

struct Distribution {
    int best;
    double lse;
};

inline Distribution distribution(const float* logits, int vocab) {
    const int best = int(std::max_element(logits, logits + vocab) - logits);
    const double peak = logits[best];
    double sum = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("score: nonfinite logits");
        sum += std::exp(double(logits[i]) - peak);
    }
    return {best, peak + std::log(sum)};
}

// Bulk prefill does not compute a head. Score each target after an independent
// bulk read of its prefix, followed by the matching last-token window.
inline void score(fnx::Engine& e, int vocab, const Args& a) {
    const auto text = ref_tokens(a.text.c_str());
    if (size_t(a.first) + size_t(a.count) > text.size() || text.size() > size_t(e.max_ctx()))
        throw std::runtime_error("score: target positions outside the text or context");
    const bool save = a.mode == "base";
    const bool bulk = a.mode == "bulk";
    std::fstream base(a.base, std::ios::binary | (save ? std::ios::out | std::ios::trunc : std::ios::in));
    if (!base) throw std::runtime_error("score: cannot open " + a.base);
    base.exceptions(std::ios::badbit | std::ios::failbit);
    // Identify the exact scored input, range and vocabulary before comparing rows.
    const int header[] = {vocab, a.first, a.count, int(text.size())};
    if (save) {
        base.write(reinterpret_cast<const char*>(header), sizeof header);
        base.write(reinterpret_cast<const char*>(text.data()), text.size() * sizeof(int));
    } else {
        int old[4];
        std::vector<int> ids(text.size());
        base.read(reinterpret_cast<char*>(old), sizeof old);
        if (!std::equal(std::begin(header), std::end(header), old))
            throw std::runtime_error("score: baseline range or vocabulary differs");
        base.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(int));
        if (ids != text) throw std::runtime_error("score: baseline text differs");
    }

    std::vector<float> ref(vocab);
    std::vector<double> kls;
    int same = 0;
    double nll = 0;
    const auto record = [&](const float* row, int next) {
        const auto q = distribution(row, vocab);
        nll += q.lse - row[next];
        if (save) {
            base.write(reinterpret_cast<const char*>(row), size_t(vocab) * sizeof(float));
            return;
        }
        base.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float));
        const auto p = distribution(ref.data(), vocab);
        same += p.best == q.best;
        double kl = 0;
        for (int i = 0; i < vocab; ++i) {
            const double lp = ref[i] - p.lse, lq = row[i] - q.lse;
            kl += std::exp(lp) * (lp - lq);
        }
        kls.push_back(std::max(0.0, kl));
    };

    const int end = a.first + a.count;
    if (bulk) {
        for (int at = a.first; at < end; ++at) {
            e.reset();
            e.prefill(std::vector<int>(text.begin(), text.begin() + at - 1));
            e.window({text[at - 1]});
            const auto row = e.last_logits(1);
            record(row.data(), text[at]);
        }
    } else {
        for (int at = 0, next; at < end - 1; at = next) {
            next = std::min(end - 1, at + fnx::MAXT);
            e.window(std::vector<int>(text.begin() + at, text.begin() + next));
            if (next < a.first) continue;
            const auto rows = e.last_logits(next - at);
            for (int i = std::max(at, a.first - 1); i < next; ++i)
                record(rows.data() + size_t(i - at) * vocab, text[i + 1]);
        }
    }
    base.close();
    std::printf("compare_score rows=%d nll=%.10g", a.count, nll / a.count);
    if (!save) {
        std::sort(kls.begin(), kls.end());
        const size_t p99 = (99 * kls.size() - 1) / 100;
        std::printf(" kl_mean=%.10g kl_p99=%.10g kl_max=%.10g top1=%d",
                    std::accumulate(kls.begin(), kls.end(), 0.0) / a.count, kls[p99], kls.back(), same);
    }
    std::putchar('\n');
}

}  // namespace ds41_compare
