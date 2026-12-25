// A lab's recording of real drafts with all that the drafter's blocks read (FNX_DS41_DRAFT_RECORD=FILE; every FNX_DS41_DRAFT_RECORD_EVERY-th, FNX_DS41_DRAFT_RECORD_MOST of them, 1200): each lane's position and anchor, its last 128 rows of the three rings, and the
// five words and confidences that came of them. bin/ds41_dspark_test --replay drafts the same again, in every way that there is. It makes a draft some ms longer: not for a run whose times count.
#pragma once
#include "ds41_attn.hpp"
#include "ds41_model.hpp"
#include "env.hpp"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx::ds41 {
struct DraftRecord {
    std::vector<int> pos, anchor, words;        // [lanes], [lanes], [lanes][5]
    std::vector<float> confidence;              // [lanes][5]
    std::vector<ds41_attn::Window> rows;        // a lane, a block, the positions first(pos) .. pos
    static int first(int pos) { return std::max(0, pos - 127); }
    size_t row_count() const {
        size_t n = 0;
        for (int p : pos) n += size_t(DS_BLOCKS) * size_t(p - first(p) + 1);
        return n;
    }
};
constexpr int DRAFT_RECORD_MAGIC = 0x31525344;   // "DSR1"
class DraftRecorder {
public:
    DraftRecorder(const std::string& path, long most, long every) : out_(path, std::ios::binary | std::ios::app), left_(most), every_(every) {
        if (!out_) throw std::runtime_error("FNX_DS41_DRAFT_RECORD: cannot write " + path);
    }
    bool turn() { return seen_++ % every_ == 0; }   // asked once for each draft: this one?
    bool put(const DraftRecord& r) {   // false: that was the last one
        const int head[] = {DRAFT_RECORD_MAGIC, int(r.pos.size())};
        const auto all = [&](const auto& v) { out_.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(v[0]))); };
        out_.write(reinterpret_cast<const char*>(head), sizeof head);
        all(r.pos), all(r.anchor), all(r.words), all(r.confidence), all(r.rows);
        out_.flush();
        if (!out_) throw std::runtime_error("FNX_DS41_DRAFT_RECORD: a draft could not be written");
        return --left_ > 0;
    }

private:
    std::ofstream out_;
    long left_, every_, seen_ = 0;
};
inline std::unique_ptr<DraftRecorder> draft_recorder() {
    const char* path = std::getenv("FNX_DS41_DRAFT_RECORD");
    const auto most = env_int("FNX_DS41_DRAFT_RECORD_MOST", 1200);
    const auto every = env_int("FNX_DS41_DRAFT_RECORD_EVERY", 1);
    if (most < 1 || every < 1) throw std::runtime_error("FNX_DS41_DRAFT_RECORD_MOST and _EVERY: one draft at least");
    return path && *path ? std::make_unique<DraftRecorder>(path, long(most), long(every)) : nullptr;
}
inline std::vector<DraftRecord> read_draft_records(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<DraftRecord> out;
    for (int head[2]; in.read(reinterpret_cast<char*>(head), sizeof head);) {
        if (head[0] != DRAFT_RECORD_MAGIC || head[1] < 1 || head[1] > DS_LANES) throw std::runtime_error(path + ": not a recording of drafts");
        DraftRecord r;
        const auto all = [&](auto& v, size_t n) { v.resize(n), in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(v[0]))); };
        const size_t lanes = size_t(head[1]);
        all(r.pos, lanes), all(r.anchor, lanes);
        for (int p : r.pos) if (p < 0) throw std::runtime_error(path + ": not a recording of drafts");
        all(r.words, lanes * DS_BLOCK), all(r.confidence, lanes * DS_BLOCK), all(r.rows, r.row_count());
        if (!in) throw std::runtime_error(path + ": ends inside a draft");
        out.push_back(std::move(r));
    }
    return out;
}
}  // namespace fnx::ds41
