// The payload bench's wire format, oracles and deterministic fixtures. Host code here runs
// in --payload-self-test before any CUDA call; kernels in ds41_payload_kernels.cuh use it too.
#pragma once
namespace {
using namespace fnx::ds41;

constexpr int PCARDS = RING_PEERS;            // the four cards of one stage
constexpr int PITCH = fnx::MAXT;               // production window pitch
constexpr int PB_SIZES[3] = {4, 8, 12};
constexpr int PB_WORDS = N / 2, PB_LEN = PB_WORDS / PCARDS;   // fp32 pairs: 2,560 words, 640 a card
constexpr int PQ_WORDS = N / 4, PQ_LEN = PQ_WORDS / PCARDS;   // fp16 quads: 1,280 words, 320 a card
constexpr int PB_STEPS = PCARDS - 1;
constexpr int OWNER_COLS = N / PCARDS;        // 1,280 columns a card
static_assert(N % (4 * PCARDS) == 0 && N % (2 * PCARDS) == 0, "a chunk is whole words");
static_assert(PB_LEN * 2 == OWNER_COLS && PQ_LEN * 4 == OWNER_COLS, "1,280 columns per owner");

// Start gate: one host write releases card 0; cards release each other in a chain, then card 0 fans out one release
// behind card 3's common barrier. Each card has local flags only (PEER rules wait locally, write a peer's flag).
constexpr int PB_GATE_FLAGS = 4;
constexpr int PB_GATE_GO = 0, PB_GATE_REL = 1, PB_GATE_START = 2, PB_GATE_DONE = 3;
struct GateOp {
    int stream_card;
    bool write;
    int target_card;
    int flag;
};
inline const char* gate_wait_symbol() { return "cuStreamWaitValue32_v2"; }
inline const char* gate_write_symbol() { return "cuStreamWriteValue32_v2"; }
inline std::vector<GateOp> gate_stream_ops(int card) {
    switch (card) {
        case 0: return {{0, false, 0, PB_GATE_START}, {0, true, 1, PB_GATE_GO}, {0, false, 0, PB_GATE_DONE},
                        {0, true, 1, PB_GATE_REL}, {0, true, 2, PB_GATE_REL}, {0, true, 3, PB_GATE_REL}};
        case 1: return {{1, false, 1, PB_GATE_GO}, {1, true, 2, PB_GATE_GO}, {1, false, 1, PB_GATE_REL}};
        case 2: return {{2, false, 2, PB_GATE_GO}, {2, true, 3, PB_GATE_GO}, {2, false, 2, PB_GATE_REL}};
        case 3: return {{3, false, 3, PB_GATE_GO}, {3, true, 0, PB_GATE_DONE}, {3, false, 3, PB_GATE_REL}};
        default: throw std::logic_error("payload gate: card out of range");
    }
}
inline std::vector<GateOp> gate_host_ops() { return {{0, true, 0, PB_GATE_START}}; }
inline void gate_release_words(unsigned seq, unsigned out[PB_GATE_FLAGS]) {
    for (int i = 0; i < PB_GATE_FLAGS; ++i) out[i] = seq;
}

__host__ __device__ inline unsigned pbits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    unsigned u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}
__host__ __device__ inline float pfloat(unsigned u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

// IEEE binary16, round to nearest even, subnormals kept; false for inf/nan or a finite value that
// rounds past 65504 (the overflow threshold 65520 rounds to even infinity).
__host__ __device__ inline bool f32_to_half_bits(float x, unsigned short& h) {
    const unsigned u = pbits(x);
    const unsigned sign = (u >> 16) & 0x8000u;
    const unsigned abs = u & 0x7fffffffu;
    if (abs >= 0x7f800000u) return false;
    if (abs == 0u) { h = static_cast<unsigned short>(sign); return true; }
    const int exp = int(abs >> 23);
    const unsigned mant = abs & 0x7fffffu;
    if (exp == 0) { h = static_cast<unsigned short>(sign); return true; }   // a float subnormal is far below half's
    if (exp >= 113) {
        int eh = exp - 112;
        unsigned q = mant >> 13;
        const unsigned rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
        if (q == 1024u) { q = 0; ++eh; }
        if (eh >= 31) return false;
        h = static_cast<unsigned short>(sign | (unsigned(eh) << 10) | q);
        return true;
    }
    const int shift = 126 - exp;   // 14 .. 125
    const unsigned m = (1u << 23) | mant;
    unsigned q = 0;
    if (shift < 25) {
        q = m >> shift;
        const unsigned rem = m & ((1u << shift) - 1u);
        const unsigned half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
    }
    if (q >= 1024u) h = static_cast<unsigned short>(sign | (1u << 10) | (q - 1024u));
    else h = static_cast<unsigned short>(sign | q);
    return true;
}
__host__ __device__ inline float half_bits_to_float(unsigned short h) {
    const unsigned sign = (h & 0x8000u) ? 0x80000000u : 0u;
    const unsigned exp = (h >> 10) & 0x1fu, frac = h & 0x3ffu;
    if (exp == 0) {
        if (frac == 0) return pfloat(sign);
        const float v = float(frac) * 0x1p-24f;
        return sign ? -v : v;
    }
    if (exp == 31) return pfloat(sign | 0x7f800000u | (frac << 13));
    return pfloat(sign | ((exp + 112u) << 23) | (frac << 13u));
}

// Separate host oracle rounding: double scaling and nearbyint, nothing from the device converter.
inline bool oracle_round_half(float x, unsigned short& h) {
    if (!std::isfinite(x)) return false;
    const bool neg = std::signbit(x);
    const unsigned sign = neg ? 0x8000u : 0u;
    const double ax = std::fabs(double(x));
    if (ax == 0.0) { h = static_cast<unsigned short>(sign); return true; }
    if (ax >= 65520.0) return false;
    if (ax < 0x1p-14) {
        const unsigned q = unsigned(std::nearbyint(ax * 0x1p24));
        if (q >= 1024u) { h = static_cast<unsigned short>(sign | 0x0400u); return true; }
        h = static_cast<unsigned short>(sign | q);
        return true;
    }
    int e2 = 0;
    const double m = std::frexp(ax, &e2);   // ax = m * 2^e2, m in [0.5, 1)
    int eh = e2 + 14;
    unsigned q = unsigned(std::nearbyint(m * 2048.0));
    if (q == 2048u) { q = 1024u; ++eh; }
    if (eh >= 31 || q < 1024u || q > 2047u) return false;
    h = static_cast<unsigned short>(sign | (unsigned(eh) << 10) | (q - 1024u));
    return true;
}

// Four halves in one naturally aligned 64-bit word, bits inverted so neither 32-bit half can be zero:
// a finite half pair is never 0xFFFFFFFF (that would need a NaN half), and cleared memory holds 0.
__host__ __device__ inline unsigned long long pack_half_quad(unsigned short a, unsigned short b, unsigned short c, unsigned short d) {
    const unsigned lo = unsigned(a) | (unsigned(b) << 16);
    const unsigned hi = unsigned(c) | (unsigned(d) << 16);
    return ~((static_cast<unsigned long long>(hi) << 32) | lo);
}
__host__ __device__ inline void unpack_half_quad(unsigned long long bits, unsigned short h[4]) {
    const unsigned lo = ~unsigned(bits), hi = ~unsigned(bits >> 32);
    h[0] = static_cast<unsigned short>(lo); h[1] = static_cast<unsigned short>(lo >> 16);
    h[2] = static_cast<unsigned short>(hi); h[3] = static_cast<unsigned short>(hi >> 16);
}
inline bool whole_word_host(unsigned long long bits) { return unsigned(bits) != 0u && unsigned(bits >> 32) != 0u; }

// Host mirror of the device packing: a failed conversion flags bit 2 and publishes the zero placeholder.
inline unsigned long long host_pack_quad(const float v[4], unsigned& err) {
    unsigned short h[4];
    const bool k0 = f32_to_half_bits(v[0], h[0]), k1 = f32_to_half_bits(v[1], h[1]);
    const bool k2 = f32_to_half_bits(v[2], h[2]), k3 = f32_to_half_bits(v[3], h[3]);
    if (!(k0 && k1 && k2 && k3)) { err |= 2u; h[0] = h[1] = h[2] = h[3] = 0; }
    return pack_half_quad(h[0], h[1], h[2], h[3]);
}
inline void host_round_quad(const float s[4], unsigned long long& word, unsigned& err, float out[4]) {
    unsigned short h[4];
    const bool k0 = f32_to_half_bits(s[0], h[0]), k1 = f32_to_half_bits(s[1], h[1]);
    const bool k2 = f32_to_half_bits(s[2], h[2]), k3 = f32_to_half_bits(s[3], h[3]);
    if (!(k0 && k1 && k2 && k3)) { err |= 2u; h[0] = h[1] = h[2] = h[3] = 0; }
    word = pack_half_quad(h[0], h[1], h[2], h[3]);
    for (int i = 0; i < 4; ++i) out[i] = half_bits_to_float(h[i]);
}
inline void host_take_quad(unsigned long long word, float out[4]) {
    if (!word) { for (int i = 0; i < 4; ++i) out[i] = 0.f; return; }
    unsigned short h[4];
    unpack_half_quad(word, h);
    for (int i = 0; i < 4; ++i) out[i] = half_bits_to_float(h[i]);
}

// The production pairs order: the column's owner adds its own value, then the next three cards.
inline float oracle_fp32_col(const float x[PCARDS], int col) {
    const int owner = col / OWNER_COLS;
    float acc = x[owner];
    for (int k = 1; k < PCARDS; ++k) acc += x[(owner + k) % PCARDS];
    return acc;
}
inline bool oracle_fp16_col(const float x[PCARDS], int col, float& out) {
    const int owner = col / OWNER_COLS;
    float acc = x[owner];
    for (int k = 1; k < PCARDS; ++k) {
        unsigned short h;
        if (!oracle_round_half(x[(owner + k) % PCARDS], h)) return false;
        acc += half_bits_to_float(h);
    }
    unsigned short ho;
    if (!oracle_round_half(acc, ho)) return false;
    out = half_bits_to_float(ho);
    return true;
}
inline double oracle_fp64_col(const float x[PCARDS]) {
    double s = 0.0;
    for (int c = 0; c < PCARDS; ++c) s += double(x[c]);
    return s;
}

enum PbFixture : int { PB_ORDINARY = 0, PB_MIXED = 1, PB_CANCELLATION = 2 };
inline unsigned pb_hash(unsigned v) {
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; return v ^= v >> 16;
}
inline float fixture_value(int kind, int card, int call, int t, int col) {
    if (kind == PB_CANCELLATION) {
        const float b = 1024.0f + float((unsigned(col) * 13u + unsigned(t) * 7u + unsigned(call) * 5u) % 257u) * 0.25f;
        const float r = float(int((unsigned(col) * 29u + unsigned(call) * 3u + unsigned(t)) % 33u) - 16) * 0.015625f;
        return card == 0 ? b : card == 1 ? -b : card == 2 ? r : -r * 0.5f;
    }
    const unsigned base = unsigned(col) * 0x9e3779b9u ^ unsigned(t) * 0x85ebca6bu ^ unsigned(card) * 0xc2b2ae35u ^ unsigned(call) * 0x27d4eb2fu;
    const unsigned h = pb_hash(base);
    const float unit = float(int(h & 4095u) - 2048) / 256.0f;   // [-8, 8), at least 1/256 and half-normal
    if (kind == PB_MIXED) {
        static const float scale[PCARDS] = {0.0625f, 1.f, 16.f, 1024.f};
        return unit * scale[card];
    }
    return unit;
}

struct PayloadMetrics {
    double l2_num = 0.0, l2_den = 0.0, abs_num = 0.0, abs_den = 0.0;
    void add(float got, double exact, double contrib_abs) {
        const double d = double(got) - exact;
        l2_num += d * d; l2_den += exact * exact;
        abs_num += std::fabs(d); abs_den += contrib_abs;
    }
    double rel_l2() const { return l2_den > 0.0 ? std::sqrt(l2_num / l2_den) : 0.0; }
    double abs_norm() const { return abs_den > 0.0 ? abs_num / abs_den : 0.0; }
};

inline double pb_percentile(std::vector<double> v, double p) {
    if (v.empty()) throw std::runtime_error("payload percentile: no samples");
    std::sort(v.begin(), v.end());
    const size_t at = size_t(std::ceil(p * double(v.size())));
    return v[at ? std::min(at, v.size()) - 1 : 0];
}
struct PairedStats {
    double med32 = 0.0, p9532 = 0.0, med16 = 0.0, p9516 = 0.0, save_med = 0.0, save_pair = 0.0;
    bool p95_ok = false, speed_ok = false;
};
inline PairedStats paired_stats(const std::vector<double>& s32, const std::vector<double>& s16) {
    if (s32.empty() || s32.size() != s16.size()) throw std::runtime_error("paired stats: samples must be paired and nonempty");
    PairedStats ps;
    ps.med32 = pb_percentile(s32, 0.5); ps.p9532 = pb_percentile(s32, 0.95);
    ps.med16 = pb_percentile(s16, 0.5); ps.p9516 = pb_percentile(s16, 0.95);
    ps.save_med = (ps.med32 - ps.med16) / ps.med32;
    std::vector<double> within;
    within.reserve(s32.size());
    for (size_t i = 0; i < s32.size(); ++i) {
        if (!(s32[i] > 0.0)) throw std::runtime_error("paired stats: nonpositive time");
        within.push_back((s32[i] - s16[i]) / s32[i]);
    }
    ps.save_pair = pb_percentile(within, 0.5);
    ps.p95_ok = ps.p9516 <= ps.p9532;
    ps.speed_ok = ps.save_pair >= 0.25 && ps.p95_ok;   // the paired statistic is the gate, not the arm medians
    return ps;
}

// Rejection bookkeeping: the expected card carries exactly the expected bits, and every other card is clean.
inline bool error_bits_only_on(const unsigned e[PCARDS], int expected_card, unsigned wanted) {
    if (expected_card < 0 || expected_card >= PCARDS || wanted == 0u) return false;
    for (int c = 0; c < PCARDS; ++c) {
        const unsigned want = c == expected_card ? wanted : 0u;
        if (e[c] != want) return false;
    }
    return true;
}
struct FaultBook {
    std::string first;
    std::vector<std::string> all;
    size_t count = 0;
    // true for the first fault; every call keeps its detail in all (up to the report cap)
    bool record(std::string msg) {
        const bool first_one = count == 0;
        if (first_one) first = msg;
        ++count;
        if (all.size() < 40) all.push_back(std::move(msg));
        return first_one;
    }
    bool empty() const { return count == 0; }
};

enum PbWaitState : int { PB_WAIT_IDLE = 0, PB_WAIT_POLL = 1, PB_WAIT_RUNNING = 2, PB_WAIT_FAULTED = 3 };
inline PbWaitState pb_wait_state(cudaError_t e, bool expired) {
    if (e == cudaSuccess) return PB_WAIT_IDLE;
    if (e == cudaErrorNotReady) return expired ? PB_WAIT_RUNNING : PB_WAIT_POLL;
    return PB_WAIT_FAULTED;
}
inline bool every_card_confirmed_idle(const PbWaitState state[PCARDS]) {
    for (int c = 0; c < PCARDS; ++c) if (state[c] != PB_WAIT_IDLE) return false;
    return true;
}
}   // anonymous namespace
