// The routed experts in i-quants on the host: random experts of a slice in the file's blocks, packed as the engine keeps them (iq_units.hpp),
// and what experts_iq makes of a row, term by term in ds41_iq.cuh's order. For ds41_iq_test and for the emulator that runs those kernels on a
// CPU; both have N, KU (N / 32), FF, Kind, Pair, PAIRS, tabs(), Rng and iq (= fnx::iq) before it. Included inside a namespace.
constexpr int EXPERTS = 9, COLD = 4;   // one of them is cold
struct Expert {
    iq::Slot s;
    std::vector<uint8_t> bytes;
};
void random_blocks(Kind k, std::vector<uint8_t>& m, Rng& g) {   // the file's blocks: any fields, a scale of sensible size
    for (size_t i = 0; i + 4 <= m.size(); i += 4) { const unsigned r = g.bits(); std::memcpy(&m[i], &r, 4); }
    for (size_t b = 0; b < m.size(); b += iq::block_bytes(k)) {
        const uint16_t d = uint16_t((g.below(2) ? 0x8000 : 0) | (g.below(40) ? (6 + g.below(4)) << 10 : 0) | g.below(1024));   // (now and then a subnormal or 0)
        std::memcpy(&m[b], &d, 2);
    }
}
Expert expert(const Pair& p, int fb0, int nb, Rng& g) {
    const int ffs = nb * 32;
    Expert e;
    e.s = iq::slot(p.gu, p.dn, fb0, fb0 + nb, N, N);
    e.bytes.resize(e.s.bytes);
    std::vector<uint8_t> rows(size_t(ffs) * N / 256 * iq::block_bytes(p.gu));
    for (int half = 0; half < 2; ++half) {
        random_blocks(p.gu, rows, g);
        for (int b = 0; b < nb; ++b)
            iq::pack_gu(p.gu, rows.data() + size_t(b) * 32 * (N / 256) * iq::block_bytes(p.gu), N, e.bytes.data() + (half ? e.s.up : 0) + size_t(b) * iq::gu_unit(p.gu, N));
    }
    uint8_t* dn = e.bytes.data() + e.s.down;
    if (p.dn == Kind::MXFP4) {   // two planes: codes, then scales
        const size_t blocks = size_t(N) * nb;
        for (size_t i = 0; i < blocks * 16; ++i) dn[i] = uint8_t(g.next() >> 11);
        for (size_t i = 0; i < blocks; ++i) dn[blocks * 16 + i] = uint8_t(118 + g.below(6));
        return e;
    }
    std::vector<uint8_t> down(size_t(N) * (FF / 256) * iq::block_bytes(p.dn));
    random_blocks(p.dn, down, g);
    for (int b = 0; b < nb; ++b) iq::pack_dn(p.dn, down.data(), N, FF, fb0 + b, dn + size_t(b) * iq::dn_unit(p.dn, N));
    for (int b = fb0 / 8; b <= (fb0 + nb - 1) / 8; ++b) iq::pack_d(p.dn, down.data(), N, FF, b, e.bytes.data() + e.s.d + size_t(b - fb0 / 8) * iq::d_block(p.dn, N));
    return e;
}
struct Unit {
    int8_t v[32];
    int w0, w1;
    float D;
};
Unit unit_of(Kind k, const uint8_t* a, const uint8_t* rest, const uint8_t* d, int r) {
    Unit u;
    const iq::Fields f = iq::fields(k, a, rest, r, tabs());
    iq::values(k, f, tabs(), u.v);
    u.w0 = iq::weight(f, 0), u.w1 = iq::weight(f, 16);
    uint16_t h;
    std::memcpy(&h, d, 2);
    u.D = iq::unit_scale(k, h);
    return u;
}
float term(const Unit& u, const int8_t* q, float e, float acc) {
    int s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) s0 += int(u.v[j]) * q[j], s1 += int(u.v[16 + j]) * q[16 + j];
    const float De = u.D * e;
    return ::fmaf(float(u.w0 * s0 + u.w1 * s1), De, acc);
}
// one expert's rows for one row of x, and for one row of h, as ds41_iq.cuh adds them
struct Host {
    const Pair& p;
    int fb0, nb;
    std::vector<Unit> gu, dn;   // [row][unit]
    Host(const Pair& p_, const Expert& e, int fb0_, int nb_) : p(p_), fb0(fb0_), nb(nb_) {
        const int rows = 2 * nb * 32;
        gu.resize(size_t(rows) * KU);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* band = e.bytes.data() + size_t(r / 32) * iq::gu_unit(p.gu, N) + size_t(r % 32 / 8) * iq::band_bytes(p.gu, N);
            const uint8_t *rest = band + size_t(KU) * iq::A_BYTES, *d = rest + size_t(KU) * iq::rest_bytes(p.gu);
            for (int u = 0; u < KU; ++u) gu[size_t(r) * KU + u] = unit_of(p.gu, band + size_t(u) * iq::A_BYTES, rest + size_t(u) * iq::rest_bytes(p.gu), d + u / 8 * iq::D_BYTES + r % 8 * 2, r % 8);
        }
        if (p.dn == Kind::MXFP4) return;
        dn.resize(size_t(N) * nb);
        const uint8_t* m = e.bytes.data() + e.s.down;
        for (int n = 0; n < N; ++n)
            for (int b = 0; b < nb; ++b) {
                const uint8_t* a = m + size_t(b) * iq::dn_unit(p.dn, N);
                const uint8_t* d = m + size_t(nb) * iq::dn_unit(p.dn, N) + size_t((fb0 + b) / 8 - fb0 / 8) * iq::d_block(p.dn, N) + size_t(n) * 2;
                dn[size_t(n) * nb + b] = unit_of(p.dn, a + size_t(n / 8) * iq::A_BYTES, a + size_t(N / 8) * iq::A_BYTES + size_t(n / 8) * iq::rest_bytes(p.dn), d, n % 8);
            }
    }
    void gate_up(const int8_t* x, const float* xd, float* out) const {
        for (int r = 0; r < 2 * nb * 32; ++r) {
            float part[4];
            for (int s = 0; s < 4; ++s) {
                float a[8];
                for (int c = 0; c < 8; ++c) {
                    a[c] = 0.f;
                    for (int k = 5 * s; k < 5 * (s + 1); ++k) a[c] = term(gu[size_t(r) * KU + 8 * k + c], x + (8 * k + c) * 32, xd[8 * k + c], a[c]);
                }
                part[s] = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
            }
            out[r] = (part[0] + part[1]) + (part[2] + part[3]);
        }
    }
    void down(const int8_t* h, const float* hd, float* out) const {
        for (int n = 0; n < N; ++n) {
            float part[4];
            for (int s = 0; s < 4; ++s) {
                part[s] = 0.f;
                for (int b = s * nb / 4; b < (s + 1) * nb / 4; ++b) part[s] = term(dn[size_t(n) * nb + b], h + b * 32, hd[b], part[s]);
            }
            out[n] = (part[0] + part[1]) + (part[2] + part[3]);
        }
    }
};
