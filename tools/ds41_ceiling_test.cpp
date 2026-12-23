// src/ds41_ceiling.hpp without cards or a model: the CPU's answers kept and given back are the pool's own bits, whatever part of a request counts as on
// the cards; which experts do, by an order of theirs and the bytes a stage holds; and the jobs behind the router's, walked thread by thread and
// barrier by barrier as the card's kernel does, against a plain count.
#include "../src/ds41_ceiling.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>

using namespace fnx;
using namespace fnx::ds41;

namespace {
int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++fails <= 20) std::printf("  FAIL %s\n", what.c_str());
}
std::vector<StagePlan> stages() {
    std::vector<StagePlan> s(2);
    s[0].lo = 0, s[0].hi = 27, s[1].lo = 27, s[1].hi = NL;
    return s;
}
std::vector<ExpertId> plain_rank() {   // expert e is e-th in every layer
    std::vector<ExpertId> r;
    for (int e = 0; e < NEXP; ++e)
        for (int l = 0; l < NL; ++l) r.push_back({l, e});
    return r;
}
std::string order_file(const std::vector<ExpertId>& rank, double first, double rest) {   // the size of stage 0's experts, of stage 1's
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/ds41_ceiling_order.txt";
    std::ofstream o(path);
    for (const auto& id : rank) o << id.layer << ' ' << id.expert << ' ' << (id.layer < 27 ? first : rest) << '\n';
    return path;
}

void answers(std::mt19937& g) {
    cpu::ExpertShape shape;
    shape.k_in = 256, shape.ff = 128, shape.n_out = 64, shape.nexp = NEXP;
    constexpr int SLOTS = 24, L = 2;
    cpu::AllocOpts ao;
    ao.hugetlb = false, ao.pack8 = true;
    cpu::NumaArena arena(shape, std::vector<int>(2, cpu::topology().nodes.at(0)), std::vector<int>(L, SLOTS), ao);
    std::vector<uint8_t> m[3];
    const auto blocks = [&](std::vector<uint8_t>& v, size_t n) {
        v.resize(n * 17);
        for (size_t b = 0; b < n; ++b) {
            v[b * 17] = uint8_t(118 + g() % 6);
            for (int i = 1; i < 17; ++i) v[b * 17 + size_t(i)] = uint8_t(g());
        }
    };
    std::vector<std::vector<char>> resident(size_t{NL}, std::vector<char>(NEXP, 1));
    for (int l = 0; l < L; ++l)
        for (int s = 0; s < SLOTS; ++s) {
            blocks(m[0], 128 * 8), blocks(m[1], 128 * 8), blocks(m[2], 64 * 4);
            arena.fill(l, s, m[0].data(), m[1].data(), m[2].data());
            arena.set_slot(l, 10 * s + l, s), resident[size_t(l)][size_t(10 * s + l)] = 0;
        }
    cpu::PoolOpts po;
    po.threads = 2;
    cpu::CpuPool pool(arena, po);
    struct Request {
        int layer, rows;
        std::vector<uint8_t> xq;
        std::vector<cpu::MbEnt> ent;
        std::vector<int> slot;
        std::vector<float> out;
        uint32_t mask = 0;
    };
    const size_t row = 256 / 32 * 36, stride = 64;
    const auto random = [&](int layer, int rows) {
        Request r;
        r.layer = layer, r.rows = rows, r.xq.resize(size_t(rows) * row);
        for (int t = 0; t < rows; ++t)
            for (int b = 0; b < 8; ++b) {
                uint8_t* p = &r.xq[size_t(t) * row + size_t(b) * 36];
                const uint16_t d = uint16_t(0x2000 + g() % 0x1000), s = 0;
                std::memcpy(p, &d, 2), std::memcpy(p + 2, &s, 2);
                for (int j = 0; j < 32; ++j) p[4 + j] = uint8_t(int8_t(int(g() % 255) - 127));
            }
        std::map<int, std::vector<int>> by;   // slot -> rows
        for (int t = 0; t < rows; ++t)
            for (int k = 0; k < 3; ++k)
                if (auto& v = by[int(g() % SLOTS)]; g() % 4 && (v.empty() || v.back() != t)) v.push_back(t);
        for (const auto& [s, ts] : by) {
            if (ts.empty()) continue;
            cpu::MbEnt e{};
            e.expert = 10 * s + layer, e.n = int(ts.size());
            for (size_t i = 0; i < ts.size(); ++i) e.row[i] = uint8_t(ts[i]), e.w[i] = float(1 + g() % 1000) / 1000;
            r.ent.push_back(e), r.slot.push_back(s);
        }
        return r;
    };
    const auto ask = [&](Ceiling& c, Request& r) {
        r.out.assign(2 * cpu::MB_ROWS * stride, -7.f);
        cpu::Batch b;
        b.layer = r.layer, b.nrows = r.rows, b.xq = r.xq.data(), b.xq_row = row, b.ent = r.ent.data(), b.slot = r.slot.data(), b.nent = int(r.ent.size()), b.lim = 10;
        b.out[0] = r.out.data(), b.out[1] = r.out.data() + cpu::MB_ROWS * stride, b.out_stride = stride;
        r.mask = c.run(pool, b, nullptr);
    };
    std::vector<Request> requests;
    for (int i = 0; i < 40; ++i) {
        auto r = random(i % L, 1 + int(g() % 9));
        if (!r.ent.empty()) requests.push_back(std::move(r));
    }
    Ceiling c;
    const auto rank = plain_rank();
    c.begin("off", stages(), resident, rank);
    for (auto& r : requests) ask(c, r);
    const auto want = requests;
    const auto same = [&](const std::string& what) {
        for (size_t i = 0; i < requests.size(); ++i) check(requests[i].mask == want[i].mask && !std::memcmp(requests[i].out.data(), want[i].out.data(), want[i].out.size() * 4), what + ", request " + std::to_string(i));
    };
    c.begin("record", stages(), resident, rank);
    for (auto& r : requests) ask(c, r);
    same("record");
    // an order that ends in the middle of the cold ones: experts under 150 count as on the cards, those of 150 and more do not
    std::vector<ExpertId> order;
    for (int pass = 0; pass < 2; ++pass)
        for (const auto& id : rank) if ((id.expert < 150) == !pass) order.push_back(id);
    size_t here = 0;
    for (int l = 0; l < 27; ++l) here += size_t(std::count(resident[size_t(l)].begin(), resident[size_t(l)].end(), 1));
    const auto file = order_file(order, double(here) * double(EXPERT_BYTES) / (27 * 150), double(EXPERT_BYTES));
    for (const std::string& how : {std::string("none"), file, std::string("all"), std::string("none")}) {
        c.begin(how, stages(), resident, rank);
        size_t stand_ins = 0;
        for (int l = 0; l < NL; ++l)
            for (int e = 0; e < NEXP; ++e) {
                const int r = c.resident_for(l, e);
                const bool cold = !resident[size_t(l)][size_t(e)], wanted = cold && how != "none" && (how == "all" || e < 150);
                if ((r >= 0) != wanted || (r >= 0 && !resident[size_t(l)][size_t(r)])) check(false, how + ": expert " + std::to_string(e) + " of layer " + std::to_string(l));
                stand_ins += r >= 0;
            }
        check(stand_ins == (how == "all" ? size_t(L * SLOTS) : how == "none" ? 0u : size_t(L * 15)), how + ": " + std::to_string(stand_ins) + " stand-ins");
        for (auto& r : requests) ask(c, r);
        same(how);
        const auto said = c.report();
        check(said.find("requests_missed=0 ") != std::string::npos, how + ": " + said);
        check((said.find(" computed=0 ") != std::string::npos) == (how == "all"), how + ": what the CPU computed: " + said);
    }
    auto odd = random(0, 4);   // never kept: computed
    c.begin("off", stages(), resident, rank), ask(c, odd);
    const auto was = odd;
    c.begin("all", stages(), resident, rank), ask(c, odd);
    check(!std::memcmp(odd.out.data(), was.out.data(), was.out.size() * 4) && odd.mask == was.mask && c.report().find("requests_missed=1 ") != std::string::npos, "a request that was never kept");
    for (const char* bad : {"/nowhere/order.txt", "recorded"}) {
        bool threw = false;
        try { c.begin(bad, stages(), resident, rank); } catch (const std::exception&) { threw = true; }
        check(threw && c.mode() == Ceiling::Mode::off, std::string("refused: ") + bad);
    }
    std::ofstream(file, std::ios::app) << "0 0 1\n";
    bool threw = false;
    try { c.begin(file, stages(), resident, rank); } catch (const std::exception&) { threw = true; }
    check(threw, "refused: an expert twice in the order");
}

void jobs(std::mt19937& g) {
    struct Job { int w, n, y[16], out[16]; };
    for (int run = 0; run < 400; ++run) {
        const int T = 1 + int(g() % cpu::MB_ROWS), P = T * TOPK, kinds = 6 + int(g() % 60), rows = 16;
        std::vector<int> topi(P + 0u), slot(NEXP);
        std::vector<const char*> ep(NEXP);
        const char some = 0;
        for (int e = 0; e < NEXP; ++e) slot[size_t(e)] = g() % 2 ? e : -1, ep[size_t(e)] = slot[size_t(e)] >= 0 || g() % 2 ? &some : nullptr;
        for (int t = 0; t < T; ++t) {
            std::set<int> row;
            while (int(row.size()) < TOPK) row.insert(int(g() % unsigned(kinds)));
            int k = 0;
            for (int e : row) topi[size_t(t * TOPK + k++)] = e;
        }
        const int before = int(g() % 5);
        std::vector<Job> out(size_t(P + 8), Job{-1, 0, {}, {}});
        StandIns s;
        std::memset(&s, 0x55, sizeof s);
        s.before = before;
        for (int p = StandIns::MOST; p-- > 0;) s.find(p, P, topi.data(), slot.data(), ep.data());
        for (int p = StandIns::MOST; p-- > 0;) s.count(p, P);
        for (int p = StandIns::MOST; p-- > 0;) s.number(p, P, rows);
        for (int p = StandIns::MOST; p-- > 0;) s.write(p, P, rows, out.data());
        std::map<int, std::vector<int>> want;   // expert -> its picks
        for (int p = 0; p < P; ++p)
            if (slot[size_t(topi[size_t(p)])] < 0 && ep[size_t(topi[size_t(p)])]) want[topi[size_t(p)]].push_back(p);
        int n = 0;
        for (const auto& [e, ps] : want) n += int((ps.size() + size_t(rows) - 1) / size_t(rows));
        bool ok = s.jobs(P, rows) == before + n;
        std::map<int, std::vector<int>> got;
        for (int j = before; j < before + n; ++j) {
            const auto& x = out[size_t(j)];
            ok = ok && x.n >= 1 && x.n <= rows;
            for (int i = 0; ok && i < x.n; ++i) got[x.w].push_back(x.out[i]), ok = x.y[i] == x.out[i] / TOPK;
        }
        for (auto& [e, ps] : got) std::sort(ps.begin(), ps.end());
        for (int j = 0; j < before; ++j) ok = ok && out[size_t(j)].w == -1;
        check(ok && got == want, "jobs of " + std::to_string(T) + " rows, run " + std::to_string(run));
    }
}
}  // namespace

int main() {
    try {
        std::mt19937 g(1223);
        answers(g);
        jobs(g);
        std::printf("ds41_ceiling_test: %d checks, %d failed\n", checks, fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_ceiling_test: %s\n", e.what());
        return 2;
    }
}
