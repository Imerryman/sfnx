// Run the same window kernels with the CI fiber emulator and check the
// bulk weight tile before WMMA. The emulator does not implement WMMA.
#include "emu.hpp"
#include "ds41_vtq_test.hpp"

namespace {
using namespace vtq_test;
constexpr int N = 5120, FF = 2304, MAXT = 16;
struct Job {
    int w, n, y[MAXT], out[MAXT];
};
struct MxExperts {
    const void* p = nullptr;
    size_t stride = 0;
    const char* const* ep = nullptr;
};
uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
int __popc(unsigned x) { return __builtin_popcount(x); }
__half __float2half_rn(float x) { return __float2half(x); }

#include "../src/ds41_vtq.cuh"
#include "ds41_vtq_baseline.cuh"

VtqAct acts[VTQ_PASS * VTQ_KU];

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void check(int first, int width, const std::vector<uint8_t>& g, const std::vector<uint8_t>& u,
           const std::vector<uint8_t>& d, const std::vector<int8_t>& x, const std::vector<float>& xd) {
    const auto bytes = packed(N, FF, first, width, g.data(), u.data(), d.data());
    const int f0 = first / 32, nb = width / 32, t = 3, start = width - 32;
    const auto slot = vtq::slot(f0, f0 + nb, N, N);
    const char* p = reinterpret_cast<const char*>(bytes.data());
    const char* gu_ep[] = {nullptr, p}, *dn_ep[] = {nullptr, p + slot.down};
    const Weights gate(g.data() + size_t(first + start) * vtq::row_bytes(N), 32, N, 0, N);
    const Weights up(u.data() + size_t(first + start) * vtq::row_bytes(N), 32, N, 0, N);
    const Weights down(d.data() + size_t(N - 64) * vtq::row_bytes(FF), 64, FF, first, width);
    float pw[t] = {.3f, .4f, .125f};
    std::vector<float> gu(t * 2 * width, -789.f), hd(t * nb), out(t * N, -789.f);
    std::vector<int8_t> h(t * width);
    int njobs = 2;
    Job job[] = {{0, 1, {0}, {1}}, {1, 2, {1, 0}, {2, 0}}};
    const VtqArgs a{{nullptr, 0, gu_ep}, f0, width, job, &njobs, x.data(), xd.data(), pw, LIM,
                    gu.data(), h.data(), hd.data(), out.data(), N};
    const auto window = [&] {
        for (unsigned j = 0; j < 3; ++j) {
            blockIdx = {unsigned(start / 32), j, 0};
            require(emu::run(VTQ_THREADS, [&] { k_vtq_window<false>(a); }), "gate/up block stalled");
            VtqArgs b = a;
            b.w.ep = dn_ep;
            blockIdx.x = N / 64 - 1;
            require(emu::run(VTQ_THREADS, [&] { k_vtq_window<true>(b); }), "down block stalled");
        }
    };
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            job[0] = {1, 1, {0}, {0}};
            njobs = 1;
        }
        window();
        for (int e : {0, 2}) {
            const auto* q = x.data() + (e != 0) * N;
            const auto* qd = xd.data() + (e != 0) * N / 32;
            float v[32], maxv = 0.f;
            for (int c = 0; c < 32; ++c) {
                const size_t i = size_t(e) * 2 * width + start + c;
                const float eg = gate.dot(c, q, qd), eu = up.dot(c, q, qd);
                require(gu[i] == eg && gu[i + width] == eu, "gate/up mismatch");
                v[c] = swiglu(eg, eu, pw[e]);
                maxv = std::max(maxv, std::abs(v[c]));
            }
            const float scale = maxv / 127.f;
            for (int c = 0; c < 32; ++c)
                require(h[e * width + start + c] == (maxv == 0.f ? 0 : int(roundf(v[c] / scale))), "h mismatch");
            require(hd[e * nb + nb - 1] == __half2float(__float2half(scale)), "h scale mismatch");
            for (int r = 0; r < 64; ++r)
                require(out[e * N + N - 64 + r] == down.dot(r, h.data() + e * width, hd.data() + e * nb), "down mismatch");
        }
        require(gu[2 * width + start] == -789.f && out[2 * N - 64] == -789.f, "cold expert wrote");
    }

    const int skip = first % vtq::BLOCK;
    const uint8_t* tile = bytes.data() + slot.down + vtq::dn_tile(0, N / 8 - 1, N);
    __half weights[8][vtq::BLOCK];
    const auto books = vtq_books();
    blockIdx = {};
    require(emu::run(32, [&] {
        const int lane = threadIdx.x, stream = lane / 8, row = lane % 8;
        const VtqWeights w = vtq_unpack(vtq_load(tile, stream, row), books.bank);
        vtq_put_half<0>(w, weights[row], stream, -skip, width);
        vtq_put_half<1>(w, weights[row], stream, -skip, width);
    }), "bulk weight tile stalled");
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < vtq::BLOCK; ++c) {
            const unsigned col = unsigned(c - skip);
            const size_t i = size_t(56 + r) * width + col;
            const float expected = col < unsigned(width) ? float(down.coeff[i]) * down.scale[i / 32] : 0.f;
            require(weights[r][c].b == __float2half(expected).b, "bulk weight tile mismatch");
        }
    require(emu::faults == 0, "warp collectives did not converge");
    std::printf("PASS emu window and bulk tile first=%d width=%d\n", first, width);
}

}  // namespace

int main() {
    try {
        const auto s = samples();
        Rng rng;
        const auto g = matrix(FF, N, s, 0, rng), u = matrix(FF, N, s, 1, rng), d = matrix(N, FF, s, 2, rng);
        std::vector<int8_t> x(2 * N);
        std::vector<float> xd(2 * N / 32);
        for (auto& v : x) v = int8_t(rng.next() % 256 - 128);
        for (auto& v : xd) v = float(1 + rng.next() % 31) * 0x1p-12f;
        check(32, 32, g, u, d, x, xd);
        check(832, 832, g, u, d, x, xd);
        check(1664, 320, g, u, d, x, xd);
        check(1984, 320, g, u, d, x, xd);
        check(608, 928, g, u, d, x, xd);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL emu VTQ: %s\n", e.what());
        return 1;
    }
}
