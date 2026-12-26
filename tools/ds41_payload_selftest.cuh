// --payload-self-test: GPU-free checks of packing, markers, parity, byte counts, fixtures and oracles.
#pragma once
namespace {
using namespace fnx::ds41;

inline void host_take_pair(unsigned long long word, float& a, float& b) {
    if (!word) { a = b = 0.f; return; }
    const unsigned long long bits = ~word;
    a = pfloat(unsigned(bits));
    b = pfloat(unsigned(bits >> 32));
}

int payload_self_test() {
    std::fesetround(FE_TONEAREST);
    int checks = 0;
    auto need = [&](bool ok, const char* what) {
        ++checks;
        if (!ok) throw std::runtime_error(std::string("payload self-test: ") + what);
    };
    const float largest_sub = float(std::ldexp(1023.0, -24));
    const float below_over = std::nextafter(65520.f, 0.f);
    struct HCase { float x; bool ok; unsigned short bits; };
    const HCase cases[] = {
        {0.f, true, 0x0000}, {-0.f, true, 0x8000},
        {0x1p-24f, true, 0x0001}, {0x1p-25f, true, 0x0000}, {0x1.8p-24f, true, 0x0002},
        {0x1p-14f, true, 0x0400}, {largest_sub, true, 0x03FF},
        {65504.f, true, 0x7BFF}, {-65504.f, true, 0xFBFF}, {65520.f, false, 0}, {below_over, true, 0x7BFF},
        {1.f + 0x1p-11f, true, 0x3C00}, {1.f + 3 * 0x1p-11f, true, 0x3C02}, {1.f + 0x1p-10f, true, 0x3C01},
        {2.f + 0x1p-10f, true, 0x4000}, {70000.f, false, 0}, {-70000.f, false, 0},
        {std::numeric_limits<float>::infinity(), false, 0}, {-std::numeric_limits<float>::infinity(), false, 0},
        {std::nanf(""), false, 0}, {std::numeric_limits<float>::max(), false, 0},
    };
    for (const HCase& c : cases) {
        unsigned short g = 0, o = 0;
        const bool kg = f32_to_half_bits(c.x, g), ko = oracle_round_half(c.x, o);
        need(kg == c.ok && ko == c.ok && (!c.ok || (g == c.bits && o == c.bits)), "half conversion and rounding ties");
    }
    for (unsigned h = 0; h < 65536u; ++h) {   // every half: finite round-trip, nonfinite rejected, marker safe
        const bool finite = ((h >> 10) & 31u) != 31u;
        const float f = half_bits_to_float(static_cast<unsigned short>(h));
        unsigned short g = 0, o = 0;
        const bool kg = f32_to_half_bits(f, g), ko = oracle_round_half(f, o);
        if (finite) {
            need(kg && ko && g == h && o == h, "finite half round-trip");
            const unsigned long long w = pack_half_quad(h, h, h, h);
            need(whole_word_host(w), "empty-marker safety: a finite word has both 32-bit halves nonzero");
            unsigned short hh[4];
            unpack_half_quad(w, hh);
            need(hh[0] == h && hh[1] == h && hh[2] == h && hh[3] == h, "quad pack/unpack every finite half");
        } else {
            need(!kg && !ko, "nonfinite half rejected");
        }
    }
    unsigned rng = 0x12345678u;
    for (int i = 0; i < 20000; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const unsigned u = (rng & 0x807fffffu) | (((rng >> 8) % 255u) << 23);
        const float f = pfloat(u);
        unsigned short g = 0, o = 0;
        const bool kg = f32_to_half_bits(f, g), ko = oracle_round_half(f, o);
        need(kg == ko && (!kg || g == o), "device and oracle half converters agree");
    }
    {
        unsigned err = 0;
        const float z[4] = {-0.f, 0.f, -0.f, 0.f};
        const unsigned long long w = host_pack_quad(z, err);
        unsigned short h[4];
        unpack_half_quad(w, h);
        need(err == 0 && whole_word_host(w) && h[0] == 0x8000 && h[1] == 0 && h[2] == 0x8000 && h[3] == 0, "signed zero in a quad");
        const float over[4] = {1.f, 70000.f, -2.f, 3.f};
        err = 0;
        unsigned long long po = host_pack_quad(over, err);
        float out[4];
        host_take_quad(po, out);
        need(err == 2u && whole_word_host(po) && out[0] == 0.f && out[1] == 0.f && out[2] == 0.f && out[3] == 0.f,
             "failed conversion flags bit 2 and publishes a valid zero placeholder");
        const float bad[4] = {1.f, std::numeric_limits<float>::infinity(), 0.f, -0.f};
        err = 0;
        const unsigned long long pb = host_pack_quad(bad, err);
        need(err == 2u && whole_word_host(pb), "nonfinite input flags and publishes a placeholder");
        const float big[4] = {70000.f, -10.f, 0.f, 1.f};
        err = 0;
        unsigned long long pw = 0;
        float dec[4];
        host_round_quad(big, pw, err, dec);
        need(err == 2u && whole_word_host(pw) && dec[0] == 0.f && dec[1] == 0.f && dec[2] == 0.f && dec[3] == 0.f,
             "nonfinite sum flags bit 2 and keeps the zero placeholder");
        need(!whole_word_host(0ull) && pack_half_quad(0, 0, 0, 0) != 0ull, "cleared memory is empty, zero halves are a valid word");
    }
    for (const int T : PB_SIZES) {
        const size_t fp32_scatter = size_t(PB_STEPS) * T * PB_LEN * 8, fp32_gather = size_t(PB_STEPS) * T * PB_LEN * 8;
        const size_t fp16_scatter = size_t(PB_STEPS) * T * PQ_LEN * 8, fp16_gather = size_t(PB_STEPS) * T * PQ_LEN * 8;
        need(fp32_scatter == size_t(PB_STEPS) * T * OWNER_COLS * 4 && fp32_scatter == fp32_gather, "fp32 phase payload is 3 x rows x 1,280 x 4 bytes");
        need(fp16_scatter * 2 == fp32_scatter && fp16_gather * 2 == fp32_gather, "both phase payloads halve in fp16");
        const size_t fp32_in_set = size_t(PB_STEPS) * PITCH * PB_LEN, fp32_ag_set = size_t(PITCH) * PB_WORDS;
        const size_t fp16_in_set = size_t(PB_STEPS) * PITCH * PQ_LEN, fp16_ag_set = size_t(PITCH) * PQ_WORDS;
        need(fp32_in_set * 2 <= ring_in_words(PCARDS, PITCH) && fp32_ag_set * 2 <= ring_ag_words(PITCH), "fp32 pairs fit the production mailbox buffer");
        need(fp16_in_set * 2 == quad_in_words(PITCH) && fp16_ag_set * 2 == quad_ag_words(PITCH), "fp16 mailbox parity geometry");
        need(fp16_in_set * 2 == fp32_in_set && fp16_ag_set * 2 == fp32_ag_set, "packed mailboxes halve in words");
        need(fp32_in_set > 0 && fp32_ag_set > 0, "mailbox parity sets are nonempty");
        bool turns_ok = TURN_PEERS >= PCARDS;
        for (int call = 0; call < 6; ++call) {
            const size_t off = size_t(call & 1) * TURN_PEERS;
            turns_ok = turns_ok && off + TURN_PEERS <= size_t(2) * TURN_PEERS && (call & 1 ? off == size_t(TURN_PEERS) : off == 0);
        }
        need(turns_ok, "witness turn parity sets are disjoint");
        need(size_t(PB_STEPS) * PITCH * PB_LEN == fp32_in_set && size_t(2) * PB_STEPS * PITCH * PQ_LEN == quad_in_words(PITCH), "call parity offset is one set");
    }
    for (const int T : PB_SIZES) {
        for (const int kind : {PB_ORDINARY, PB_MIXED, PB_CANCELLATION}) {
            std::vector<std::vector<unsigned long long>> in32(PCARDS), ag32(PCARDS), in16(PCARDS), ag16(PCARDS);
            for (int c = 0; c < PCARDS; ++c) {
                in32[c].assign(ring_in_words(PCARDS, PITCH), 0ull);
                ag32[c].assign(ring_ag_words(PITCH), 0ull);
                in16[c].assign(quad_in_words(PITCH), 0ull);
                ag16[c].assign(quad_ag_words(PITCH), 0ull);
            }
            PayloadMetrics met32, met16;
            for (int call = 0; call < 6; ++call) {
                std::vector<std::vector<float>> xin(PCARDS, std::vector<float>(size_t(T) * N));
                for (int c = 0; c < PCARDS; ++c)
                    for (int t = 0; t < T; ++t)
                        for (int col = 0; col < N; ++col) xin[c][size_t(t) * N + col] = fixture_value(kind, c, call, t, col);
                const int set = call & 1;
                const size_t i32 = size_t(set) * PB_STEPS * PITCH * PB_LEN, a32 = size_t(set) * PITCH * PB_WORDS;
                const size_t i16 = size_t(set) * PB_STEPS * PITCH * PQ_LEN, a16 = size_t(set) * PITCH * PQ_WORDS;
                std::vector<std::vector<float>> o32(PCARDS, std::vector<float>(size_t(T) * N)), o16 = o32;
                for (int card = 0; card < PCARDS; ++card)
                    for (int s = 0; s < PB_STEPS; ++s)
                        for (int t = 0; t < T; ++t)
                            for (int j = 0; j < PB_LEN; ++j) {
                                const int c = (card + PB_STEPS - s) % PCARDS;
                                const size_t col = size_t(c) * OWNER_COLS + size_t(j) * 2, idx = i32 + (size_t(s) * PITCH + t) * PB_LEN + j;
                                const unsigned long long w = ~((static_cast<unsigned long long>(pbits(xin[card][size_t(t) * N + col + 1])) << 32) |
                                                               pbits(xin[card][size_t(t) * N + col]));
                                need(whole_word_host(w) && in32[c][idx] == 0ull, "fp32 scatter word whole and slot clear");
                                in32[c][idx] = w;
                            }
                for (int card = 0; card < PCARDS; ++card) {
                    const int lo = card * PB_LEN, lo_col = card * OWNER_COLS;
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < PB_LEN; ++j) {
                            const size_t col = size_t(t) * N + lo_col + size_t(j) * 2;
                            float sx = xin[card][col], sy = xin[card][col + 1];
                            for (int s = 0; s < PB_STEPS; ++s) {
                                const size_t idx = i32 + (size_t(s) * PITCH + t) * PB_LEN + j;
                                const unsigned long long w = in32[card][idx];
                                in32[card][idx] = 0ull;
                                float a = 0.f, b = 0.f;
                                host_take_pair(w, a, b);
                                need(whole_word_host(w), "fp32 owner takes a whole word");
                                sx += a; sy += b;
                            }
                            o32[card][col] = sx; o32[card][col + 1] = sy;
                            const unsigned long long w = ~((static_cast<unsigned long long>(pbits(sy)) << 32) | pbits(sx));
                            need(whole_word_host(w), "fp32 broadcast word whole");
                            const size_t at = a32 + size_t(t) * PB_WORDS + lo + j;
                            for (int k = 1; k < PCARDS; ++k) {
                                const int peer = (card + k) % PCARDS;
                                need(ag32[peer][at] == 0ull, "fp32 gather slot clear");
                                ag32[peer][at] = w;
                            }
                        }
                }
                for (int card = 0; card < PCARDS; ++card) {
                    const int lo = card * PB_LEN;
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < PB_WORDS; ++j) {
                            if (j >= lo && j < lo + PB_LEN) continue;
                            const size_t idx = a32 + size_t(t) * PB_WORDS + j;
                            const unsigned long long w = ag32[card][idx];
                            ag32[card][idx] = 0ull;
                            float a = 0.f, b = 0.f;
                            host_take_pair(w, a, b);
                            need(whole_word_host(w), "fp32 gather takes a whole word");
                            const size_t col = size_t(t) * N + size_t(j) * 2;
                            o32[card][col] = a; o32[card][col + 1] = b;
                        }
                }
                for (int card = 0; card < PCARDS; ++card)
                    for (int s = 0; s < PB_STEPS; ++s)
                        for (int t = 0; t < T; ++t)
                            for (int j = 0; j < PQ_LEN; ++j) {
                                const int c = (card + PB_STEPS - s) % PCARDS;
                                const size_t base = size_t(t) * N + size_t(c) * OWNER_COLS + size_t(j) * 4;
                                float v[4];
                                for (int l = 0; l < 4; ++l) v[l] = xin[card][base + l];
                                unsigned err = 0;
                                const unsigned long long w = host_pack_quad(v, err);
                                const size_t idx = i16 + (size_t(s) * PITCH + t) * PQ_LEN + j;
                                need(err == 0 && whole_word_host(w) && in16[c][idx] == 0ull, "fp16 scatter word whole and slot clear");
                                in16[c][idx] = w;
                            }
                for (int card = 0; card < PCARDS; ++card) {
                    const int lo = card * PQ_LEN, lo_col = card * OWNER_COLS;
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < PQ_LEN; ++j) {
                            const size_t base = size_t(t) * N + lo_col + size_t(j) * 4;
                            float sum[4];
                            for (int l = 0; l < 4; ++l) sum[l] = xin[card][base + l];
                            for (int s = 0; s < PB_STEPS; ++s) {
                                const size_t idx = i16 + (size_t(s) * PITCH + t) * PQ_LEN + j;
                                const unsigned long long w = in16[card][idx];
                                in16[card][idx] = 0ull;
                                need(whole_word_host(w), "fp16 owner takes a whole word");
                                float other[4];
                                host_take_quad(w, other);
                                for (int l = 0; l < 4; ++l) sum[l] += other[l];
                            }
                            unsigned err = 0;
                            unsigned long long packed = 0;
                            float kept[4];
                            host_round_quad(sum, packed, err, kept);
                            need(err == 0 && whole_word_host(packed), "fp16 owner broadcast word whole");
                            for (int l = 0; l < 4; ++l) o16[card][base + l] = kept[l];
                            const size_t at = a16 + size_t(t) * PQ_WORDS + lo + j;
                            for (int k = 1; k < PCARDS; ++k) {
                                const int peer = (card + k) % PCARDS;
                                need(ag16[peer][at] == 0ull, "fp16 gather slot clear");
                                ag16[peer][at] = packed;
                            }
                        }
                }
                for (int card = 0; card < PCARDS; ++card) {
                    const int lo = card * PQ_LEN;
                    for (int t = 0; t < T; ++t)
                        for (int j = 0; j < PQ_WORDS; ++j) {
                            if (j >= lo && j < lo + PQ_LEN) continue;
                            const size_t idx = a16 + size_t(t) * PQ_WORDS + j;
                            const unsigned long long w = ag16[card][idx];
                            ag16[card][idx] = 0ull;
                            need(whole_word_host(w), "fp16 gather takes a whole word");
                            float dec[4];
                            host_take_quad(w, dec);
                            for (int l = 0; l < 4; ++l) o16[card][size_t(t) * N + size_t(j) * 4 + l] = dec[l];
                        }
                }
                for (int c = 0; c < PCARDS; ++c) {
                    bool zero = true;
                    for (unsigned long long w : in32[c]) zero = zero && w == 0ull;
                    for (unsigned long long w : ag32[c]) zero = zero && w == 0ull;
                    for (unsigned long long w : in16[c]) zero = zero && w == 0ull;
                    for (unsigned long long w : ag16[c]) zero = zero && w == 0ull;
                    need(zero, "taken words are cleared for the next use of the slot");
                }
                for (int t = 0; t < T; ++t)
                    for (int col = 0; col < N; ++col) {
                        float vals[PCARDS];
                        for (int c = 0; c < PCARDS; ++c) vals[c] = xin[c][size_t(t) * N + col];
                        const float w32 = oracle_fp32_col(vals, col);
                        float w16 = 0.f;
                        const bool ok16 = oracle_fp16_col(vals, col, w16);
                        need(ok16, "self-test fp16 oracle finite");
                        for (int c = 0; c < PCARDS; ++c) {
                            need(pbits(o32[c][size_t(t) * N + col]) == pbits(w32), "host fp32 simulation matches ordered oracle");
                            need(pbits(o16[c][size_t(t) * N + col]) == pbits(w16), "host fp16 simulation matches wire oracle");
                        }
                        const double exact = oracle_fp64_col(vals);
                        double contrib = 0.0;
                        for (int c = 0; c < PCARDS; ++c) contrib += std::fabs(double(vals[c]));
                        met32.add(o32[0][size_t(t) * N + col], exact, contrib);
                        met16.add(o16[0][size_t(t) * N + col], exact, contrib);
                    }
            }
            if (kind == PB_CANCELLATION) {
                need(met32.abs_norm() <= 0.001 && met16.abs_norm() <= 0.001, "cancellation error bound (0.001 of sum of abs)");
            } else {
                need(met32.rel_l2() <= 0.001 && met16.rel_l2() <= 0.001, "ordinary/mixed relative L2 bound (0.001 vs FP64)");
            }
        }
    }
    {   // reviewer's 32 paired timings: arm medians save 30%, p95 improves, but the within-pair median saves 15%
        std::vector<double> a, b;
        for (int i = 0; i < 11; ++i) { a.push_back(32.0); b.push_back(14.0); }
        for (int i = 0; i < 11; ++i) { a.push_back(10.0); b.push_back(9.0); }
        for (int i = 0; i < 10; ++i) { a.push_back(20.0); b.push_back(17.0); }
        const PairedStats ps = paired_stats(a, b);
        need(std::fabs(ps.med32 - 20.0) < 1e-12 && std::fabs(ps.med16 - 14.0) < 1e-12 &&
             std::fabs(ps.save_med - 0.30) < 1e-12, "paired statistic keeps the arm medians");
        need(ps.p95_ok && ps.p9532 == 32.0 && ps.p9516 == 17.0 && std::fabs(ps.save_pair - 0.15) < 1e-12,
             "paired statistic reports the within-pair median (15%)");
        need(!ps.speed_ok, "speed gate uses the paired saving (15% is not GO), not the arm medians' 30%");
        std::vector<double> c, d(32, 14.0);
        c.assign(32, 32.0);
        need(paired_stats(c, d).speed_ok, "speed gate passes a paired saving above 25% when p95 is not worse");
    }
    {   // error bookkeeping: the first fault is kept and printed once; every detail remains; release needs every card idle
        FaultBook fb;
        need(fb.empty() && fb.record("first fault") && !fb.record("second fault"), "fault book marks only the first fault");
        need(fb.first == "first fault" && fb.count == 2 && fb.all.size() == 2 && fb.all[1] == "second fault",
             "fault book keeps the first fault's message and later details");
        const unsigned scatter[PCARDS] = {0, 2, 0, 0};
        const unsigned both[PCARDS] = {0, 2, 2, 0};
        const unsigned timeout[PCARDS] = {0, 3, 0, 0};
        need(error_bits_only_on(scatter, 1, 2), "rejection bookkeeping accepts bit 2 on the expected card alone");
        need(!error_bits_only_on(scatter, 0, 2), "rejection bookkeeping rejects a bit 2 on the wrong card");
        need(!error_bits_only_on(both, 1, 2), "rejection bookkeeping rejects a second card's bit 2 (old any-bit test would pass)");
        need(!error_bits_only_on(timeout, 1, 2), "rejection bookkeeping rejects a timeout bit beside conversion's bit 2");
        const PbWaitState all_idle[PCARDS] = {PB_WAIT_IDLE, PB_WAIT_IDLE, PB_WAIT_IDLE, PB_WAIT_IDLE};
        const PbWaitState running[PCARDS] = {PB_WAIT_IDLE, PB_WAIT_IDLE, PB_WAIT_RUNNING, PB_WAIT_IDLE};
        const PbWaitState faulted[PCARDS] = {PB_WAIT_IDLE, PB_WAIT_IDLE, PB_WAIT_IDLE, PB_WAIT_FAULTED};
        need(every_card_confirmed_idle(all_idle), "release gate accepts every launched stream idle");
        need(!every_card_confirmed_idle(running) && !every_card_confirmed_idle(faulted),
             "release gate refuses a stream still running or faulted");
        need(pb_wait_state(cudaSuccess, false) == PB_WAIT_IDLE &&
             pb_wait_state(cudaErrorNotReady, false) == PB_WAIT_POLL &&
             pb_wait_state(cudaErrorNotReady, true) == PB_WAIT_RUNNING &&
             pb_wait_state(cudaErrorIllegalAddress, true) == PB_WAIT_FAULTED,
             "bounded wait bookkeeping: idle, keep polling, timed out, faulted");
    }
    {   // start gate: one host write starts a card chain, card 3's barrier precedes every ev0, and a mid-launch failure
        // releases every flag before draining
        need(PB_GATE_FLAGS == 4 && PB_GATE_GO != PB_GATE_REL && PB_GATE_REL != PB_GATE_START &&
             PB_GATE_START != PB_GATE_DONE && PB_GATE_DONE != PB_GATE_GO, "gate flag slots are distinct");
        need(std::strcmp(gate_wait_symbol(), "cuStreamWaitValue32_v2") == 0 &&
             std::strcmp(gate_write_symbol(), "cuStreamWriteValue32_v2") == 0,
             "stream memory calls name the driver's V2 entry points");
        std::vector<std::vector<GateOp>> ops(PCARDS);
        for (int c = 0; c < PCARDS; ++c) {
            ops[c] = gate_stream_ops(c);
            need(!ops[c].empty(), "gate stream has operations");
            for (const GateOp& op : ops[c])
                need(op.stream_card == c && op.target_card >= 0 && op.target_card < PCARDS &&
                     op.flag >= 0 && op.flag < PB_GATE_FLAGS, "gate op names a card and flag in range");
        }
        const auto host_ops = gate_host_ops();
        need(host_ops.size() == 1 && host_ops[0].stream_card == 0 && host_ops[0].write &&
             host_ops[0].target_card == 0 && host_ops[0].flag == PB_GATE_START,
             "start gate host side is one write to card 0's start flag");
        auto simulate = [&](unsigned seq, int (&flags)[PCARDS][PB_GATE_FLAGS], const int armed[PCARDS],
                            std::vector<bool>* ev0_out, bool* barrier_ok) {
            int next[PCARDS] = {};
            bool ev0[PCARDS] = {};
            bool barrier = false;
            for (;;) {
                bool progress = false;
                for (int c = 0; c < PCARDS; ++c) {
                    while (next[c] < armed[c]) {
                        const GateOp& op = ops[c][next[c]];
                        if (op.write) {
                            flags[op.target_card][op.flag] = int(seq);
                            if (op.target_card == 0 && op.flag == PB_GATE_DONE) barrier = true;
                            ++next[c];
                            progress = true;
                        } else if (flags[op.target_card][op.flag] >= int(seq)) {
                            ++next[c];
                            progress = true;
                        } else break;
                    }
                    if (next[c] == armed[c] && armed[c] == int(ops[c].size()) && !ev0[c]) {
                        ev0[c] = true;
                        if (barrier_ok && !barrier) *barrier_ok = false;
                        progress = true;
                    }
                }
                if (!progress) break;
            }
            bool complete = true;
            for (int c = 0; c < PCARDS; ++c) complete = complete && next[c] == armed[c];
            if (ev0_out) {
                ev0_out->clear();
                for (int c = 0; c < PCARDS; ++c) ev0_out->push_back(ev0[c]);
            }
            return complete;
        };
        auto host_release = [&](unsigned seq, int (&flags)[PCARDS][PB_GATE_FLAGS]) {
            int releases = 0;
            for (const GateOp& op : gate_host_ops()) {
                need(op.write, "gate host op is a write");
                flags[op.target_card][op.flag] = int(seq);
                ++releases;
            }
            return releases;
        };
        int flags[PCARDS][PB_GATE_FLAGS] = {};
        int all_armed[PCARDS];
        for (int c = 0; c < PCARDS; ++c) all_armed[c] = int(ops[c].size());
        for (unsigned seq = 1; seq <= 3; ++seq) {
            std::vector<bool> ev;
            bool barrier_ok = true;
            need(!simulate(seq, flags, all_armed, &ev, &barrier_ok), "gate waits block before the host release");
            bool any_ev0 = false;
            for (bool x : ev) any_ev0 = any_ev0 || x;
            need(!any_ev0, "no stream records ev0 before the host release");
            need(host_release(seq, flags) == 1, "one host release starts each gate");
            barrier_ok = true;
            need(simulate(seq, flags, all_armed, &ev, &barrier_ok), "the release chain completes all four streams");
            need(barrier_ok, "every ev0 is behind card 3's common barrier");
            bool all_ev0 = true;
            for (bool x : ev) all_ev0 = all_ev0 && x;
            need(all_ev0, "every card reaches ev0 after the release chain");
        }
        unsigned rel[PB_GATE_FLAGS] = {};
        gate_release_words(7u, rel);
        bool rel_all = true;
        for (unsigned v : rel) rel_all = rel_all && v == 7u;
        need(rel_all, "failure releases every gate flag slot");
        auto check_failure = [&](const char* name, int a0, int a1, int a2, int a3, bool released) {
            int ff[PCARDS][PB_GATE_FLAGS] = {};
            int armed[PCARDS] = {a0, a1, a2, a3};
            const unsigned seq = 1;
            if (released) host_release(seq, ff);
            simulate(seq, ff, armed, nullptr, nullptr);
            for (int c = 0; c < PCARDS; ++c) {
                unsigned words[PB_GATE_FLAGS];
                gate_release_words(seq, words);
                for (int f = 0; f < PB_GATE_FLAGS; ++f) ff[c][f] = int(words[f]);
            }
            need(simulate(seq, ff, armed, nullptr, nullptr), name);
        };
        check_failure("a failed launch releases card 0's waits", int(ops[0].size()), 0, 0, 0, false);
        check_failure("a failed launch releases card 1's waits", int(ops[0].size()), 1, 0, 0, false);
        check_failure("a failed launch releases card 2's waits", int(ops[0].size()), int(ops[1].size()), 2, 0, false);
        check_failure("a failed launch releases card 3's waits", int(ops[0].size()), int(ops[1].size()), int(ops[2].size()), 1, false);
        check_failure("a failed host release releases all armed waits", int(ops[0].size()), int(ops[1].size()),
                      int(ops[2].size()), int(ops[3].size()), false);
        check_failure("a failure after the release still drains through every flag", int(ops[0].size()), int(ops[1].size()),
                      int(ops[2].size()), int(ops[3].size()), true);
    }
    std::printf("ds41_ring_test --payload-self-test: PASS (%d checks)\n", checks);
    return 0;
}
}   // anonymous namespace
