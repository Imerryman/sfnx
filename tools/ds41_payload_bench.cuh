// --payload-bench: four cards, two arms, correctness oracles, paired event timing and the separate
// device-clock diagnostic pass.
#pragma once
namespace {
using namespace fnx::ds41;

constexpr int PB_CALLS = 40;      // sums per graph, as the existing ring test
constexpr int PB_CORR = 6;        // correctness graph: odd/even calls and reused parity slots
constexpr int PB_PAIRS = 32;      // paired replays per size (>= 30)

struct DiagStat { double p1_med = 0, p1_max = 0, p2_med = 0, p2_max = 0; };
struct SizeReport {
    int T = 0;
    double med32 = 0, p9532 = 0, med16 = 0, p9516 = 0, save_med = 0, save_pair = 0;
    bool p95_ok = false, speed_ok = false, diag_ok = false;
    PayloadMetrics met32[3], met16[3];
    DiagStat diag32[PCARDS], diag16[PCARDS];
};
struct ArmDev {
    StageRing ring;
    unsigned* tag = nullptr;
    float* xbase = nullptr;
    unsigned long long* diag = nullptr;
};
inline double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const size_t at = size_t(std::ceil(p * double(v.size())));
    return v[at ? std::min(at, v.size()) - 1 : 0];
}

int payload_bench() {
    std::fesetround(FE_TONEAREST);
    int devices = 0;
    ck(cudaGetDeviceCount(&devices));
    if (devices != PCARDS) throw std::runtime_error("ds41_ring_test --payload-bench requires exactly four visible devices");
    std::vector<int> devs;
    for (int c = 0; c < PCARDS; ++c) devs.push_back(c);
    std::vector<cudaStream_t> st(PCARDS);
    for (int c = 0; c < PCARDS; ++c) {
        ck(cudaSetDevice(c));
        for (int p = 0; p < PCARDS; ++p) if (p != c) {
            int can = 0;
            ck(cudaDeviceCanAccessPeer(&can, c, p));
            if (!can) throw std::runtime_error("ds41_ring_test --payload-bench: card " + std::to_string(c) + " cannot use peer card " + std::to_string(p));
            const auto e = cudaDeviceEnablePeerAccess(p, 0);
            if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else ck(e);
        }
        ck(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking));
    }
    for (const auto& line : fnx::peer_report(fnx::probe_peer_stores(devs), PCARDS)) std::puts(line.c_str());
    std::vector<int> clock_khz(PCARDS, 0);
    std::vector<ArmDev> arms[2];
    for (int a = 0; a < 2; ++a) arms[a].resize(PCARDS);
    for (int c = 0; c < PCARDS; ++c) {
        ck(cudaSetDevice(c));
        ck(cudaDeviceGetAttribute(&clock_khz[c], cudaDevAttrClockRate, c));
        for (int a = 0; a < 2; ++a) {
            ArmDev& ad = arms[a][c];
            ad.ring.card = c; ad.ring.count = PCARDS; ad.ring.pitch = PITCH; ad.ring.mode = RING_PAIRS; ad.ring.apart = true;
            if (a == 0) {
                ad.ring.in = alloc<unsigned long long>(ring_in_words(PCARDS, PITCH));
                ad.ring.ag = alloc<unsigned long long>(ring_ag_words(PITCH));
            } else {
                ad.ring.in = alloc<unsigned long long>(quad_in_words(PITCH));
                ad.ring.ag = alloc<unsigned long long>(quad_ag_words(PITCH));
            }
            ad.ring.err = alloc<unsigned>(1);
            ad.ring.turns.in = alloc<unsigned long long>(2 * TURN_PEERS);
            ad.tag = alloc<unsigned>(1);
            ad.diag = alloc<unsigned long long>(size_t(41) * 3);
        }
    }
    for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
        StageRing& r = arms[a][c].ring;
        r.next_in = arms[a][(c + 1) % PCARDS].ring.in;
        r.next_ag = arms[a][(c + 1) % PCARDS].ring.ag;
        for (int p = 0; p < PCARDS; ++p) {
            r.peer_in[p] = arms[a][p].ring.in;
            r.peer_ag[p] = arms[a][p].ring.ag;
            r.turns.peer[p] = arms[a][p].ring.turns.in;
        }
    }
    std::vector<cudaEvent_t> ev0(PCARDS), ev1(PCARDS);
    for (int c = 0; c < PCARDS; ++c) {
        ck(cudaSetDevice(c));
        ck(cudaEventCreate(&ev0[c]));
        ck(cudaEventCreate(&ev1[c]));
    }
    std::vector<std::string> failures;
    auto fail = [&](std::string s) {
        if (failures.size() < 40) failures.push_back(std::move(s));
    };
    auto idle_all = [&]() {
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaStreamSynchronize(st[c]));
        }
    };
    auto clear_all = [&]() {
        idle_all();
        for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            if (a == 0) ring_clear(arms[0][c].ring);
            else quad_clear(arms[1][c].ring);
            ck(cudaMemset(arms[a][c].ring.err, 0, 4));
        }
    };
    auto make_inputs = [&](int kind, int T, int calls) {
        std::vector<std::vector<float>> in(PCARDS);
        for (int c = 0; c < PCARDS; ++c) {
            in[c].resize(size_t(calls) * T * N);
            for (int call = 0; call < calls; ++call)
                for (int t = 0; t < T; ++t)
                    for (int col = 0; col < N; ++col)
                        in[c][(size_t(call) * T + t) * N + col] = fixture_value(kind, c, call, t, col);
        }
        return in;
    };
    auto upload_inputs = [&](int a, const std::vector<std::vector<float>>& in, int T, int calls) {
        const size_t bytes = size_t(calls) * T * N * sizeof(float);
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaMemcpy(arms[a][c].xbase, in[c].data(), bytes, cudaMemcpyHostToDevice));
        }
    };
    unsigned seq = 1000u;
    auto next_seq = [&]() {
        seq = seq >= 0xfffff0u ? 1u : seq + 1u;
        return seq;
    };
    auto set_tag = [&](int a, unsigned value) {
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaMemcpy(arms[a][c].tag, &value, 4, cudaMemcpyHostToDevice));
        }
    };
    auto read_errs = [&](int a) {
        std::array<unsigned, PCARDS> e{};
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaMemcpy(&e[c], arms[a][c].ring.err, 4, cudaMemcpyDeviceToHost));
        }
        return e;
    };
    auto any_err = [&](const std::array<unsigned, PCARDS>& e) {
        unsigned all = 0;
        for (unsigned v : e) all |= v;
        return all;
    };
    auto build_graph = [&](int a, int T, int calls, bool diag, std::vector<cudaGraphExec_t>& execs) {
        execs.assign(PCARDS, nullptr);
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeThreadLocal));
            for (int call = 0; call < calls; ++call) {
                float* x = arms[a][c].xbase + size_t(call) * T * N;
                if (a == 0) {
                    if (diag) launch_pairs_diag(arms[0][c].ring, x, T, arms[0][c].tag, call, st[c], arms[0][c].diag);
                    else stage_sum(arms[0][c].ring, x, T, arms[0][c].tag, call, st[c]);
                } else {
                    if (diag) launch_quad_diag(arms[1][c].ring, x, T, arms[1][c].tag, call, st[c], arms[1][c].diag);
                    else launch_quad(arms[1][c].ring, x, T, arms[1][c].tag, call, st[c]);
                }
            }
            cudaGraph_t g = nullptr;
            ck(cudaStreamEndCapture(st[c], &g));
            ck(cudaGraphInstantiate(&execs[c], g, 0));
            ck(cudaGraphDestroy(g));
        }
    };
    auto destroy_graph = [&](std::vector<cudaGraphExec_t>& execs) {
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            if (execs[c]) ck(cudaGraphExecDestroy(execs[c]));
            execs[c] = nullptr;
        }
        execs.clear();
    };
    auto launch_all = [&](const std::vector<cudaGraphExec_t>& execs, bool delay_last) {
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            if (delay_last && c == PCARDS - 1) std::this_thread::sleep_for(std::chrono::milliseconds(3));
            ck(cudaGraphLaunch(execs[c], st[c]));
        }
    };
    auto verify_outputs = [&](int a, int T, int kind, const std::vector<std::vector<float>>& in, int round,
                              SizeReport& rep, const char* when) {
        std::vector<std::vector<float>> got(PCARDS, std::vector<float>(size_t(PB_CORR) * T * N));
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaMemcpy(got[c].data(), arms[a][c].xbase, got[c].size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        long long bad_oracle = 0, bad_cards = 0, oracle_reject = 0;
        for (int call = 0; call < PB_CORR; ++call)
            for (int t = 0; t < T; ++t)
                for (int col = 0; col < N; ++col) {
                    const size_t at = (size_t(call) * T + t) * N + col;
                    float vals[PCARDS];
                    for (int c = 0; c < PCARDS; ++c) vals[c] = in[c][at];
                    float want = 0.f;
                    if (a == 0) want = oracle_fp32_col(vals, col);
                    else if (!oracle_fp16_col(vals, col, want)) { ++oracle_reject; continue; }
                    for (int c = 0; c < PCARDS; ++c) {
                        if (pbits(got[c][at]) != pbits(want)) ++bad_oracle;
                        if (c && pbits(got[c][at]) != pbits(got[0][at])) ++bad_cards;
                    }
                    if (round == 0) {
                        const double exact = oracle_fp64_col(vals);
                        double contrib = 0.0;
                        for (int c = 0; c < PCARDS; ++c) contrib += std::fabs(double(vals[c]));
                        if (a == 0) rep.met32[kind].add(got[0][at], exact, contrib);
                        else rep.met16[kind].add(got[0][at], exact, contrib);
                    }
                }
        const char* armname = a == 0 ? "FP32" : "FP16";
        if (oracle_reject) fail(std::string("T=") + std::to_string(T) + " " + armname + " fixture " + std::to_string(kind) + " " + when + ": fp16 oracle rejected valid data");
        if (bad_oracle) fail(std::string("T=") + std::to_string(T) + " " + armname + " fixture " + std::to_string(kind) + " " + when + ": " + std::to_string(bad_oracle) + " outputs off oracle");
        if (bad_cards) fail(std::string("T=") + std::to_string(T) + " " + armname + " fixture " + std::to_string(kind) + " " + when + ": cards differ in " + std::to_string(bad_cards) + " outputs");
        if (round == 0) {
            const double err = kind == PB_CANCELLATION ? (a == 0 ? rep.met32[kind].abs_norm() : rep.met16[kind].abs_norm())
                                                        : (a == 0 ? rep.met32[kind].rel_l2() : rep.met16[kind].rel_l2());
            if (!(err <= 0.001))
                fail(std::string("T=") + std::to_string(T) + " " + armname + " fixture " + std::to_string(kind) + ": error " + std::to_string(err) + " over 0.001");
        }
    };
    auto errs_text = [&](int a, const std::array<unsigned, PCARDS>& e) {
        std::string s = (a == 0 ? "FP32" : "FP16");
        for (int c = 0; c < PCARDS; ++c) s += " c" + std::to_string(c) + "=" + std::to_string(e[c]);
        return s;
    };
    std::vector<SizeReport> reports;
    for (const int T : PB_SIZES) {
        SizeReport rep;
        rep.T = T;
        for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            arms[a][c].xbase = alloc<float>(size_t(PB_CALLS) * T * N);
        }
        const auto in_ord = make_inputs(PB_ORDINARY, T, PB_CALLS);
        const auto in_mix = make_inputs(PB_MIXED, T, PB_CORR);
        const auto in_can = make_inputs(PB_CANCELLATION, T, PB_CORR);
        std::vector<cudaGraphExec_t> corr[2];
        build_graph(0, T, PB_CORR, false, corr[0]);
        build_graph(1, T, PB_CORR, false, corr[1]);
        for (int kind = 0; kind < 3; ++kind) {
            const std::vector<std::vector<float>>& in = kind == 0 ? in_ord : kind == 1 ? in_mix : in_can;
            for (int a = 0; a < 2; ++a) for (int round = 0; round < 2; ++round) {
                clear_all();
                upload_inputs(a, in, T, PB_CORR);
                set_tag(a, next_seq());
                launch_all(corr[a], round == 0);
                idle_all();
                const auto e = read_errs(a);
                if (any_err(e))
                    fail("T=" + std::to_string(T) + " " + errs_text(a, e) + " fixture " + std::to_string(kind) + " round " +
                         std::to_string(round) + ": error bits in a valid run");
                verify_outputs(a, T, kind, in, round, rep, round == 0 ? "round0 delayed-peer" : "round1");
            }
        }
        destroy_graph(corr[0]);
        destroy_graph(corr[1]);
        std::vector<cudaGraphExec_t> timing_g[2];
        build_graph(0, T, PB_CALLS, false, timing_g[0]);
        build_graph(1, T, PB_CALLS, false, timing_g[1]);
        for (int a = 0; a < 2; ++a) {   // warm both graphs
            clear_all();
            upload_inputs(a, in_ord, T, PB_CALLS);
            set_tag(a, next_seq());
            launch_all(timing_g[a], false);
            idle_all();
            const auto e = read_errs(a);
            if (any_err(e)) fail("T=" + std::to_string(T) + " warm " + errs_text(a, e) + ": error bits");
        }
        std::vector<double> s32, s16;
        int attempts = 0, discarded = 0;
        while (int(s32.size()) < PB_PAIRS && attempts < PB_PAIRS + 8) {
            ++attempts;
            clear_all();
            const bool fp16_first = (s32.size() & 1u) != 0;
            bool bad = false;
            double t32 = 0, t16 = 0;
            for (int step = 0; step < 2 && !bad; ++step) {
                const int a = ((step == 0) == fp16_first) ? 1 : 0;
                upload_inputs(a, in_ord, T, PB_CALLS);
                set_tag(a, next_seq());
                for (int c = 0; c < PCARDS; ++c) {
                    ck(cudaSetDevice(c));
                    ck(cudaEventRecord(ev0[c], st[c]));
                    ck(cudaGraphLaunch(timing_g[a][c], st[c]));
                    ck(cudaEventRecord(ev1[c], st[c]));
                }
                float worst_ms = 0.f;
                for (int c = 0; c < PCARDS; ++c) {
                    ck(cudaSetDevice(c));
                    ck(cudaStreamSynchronize(st[c]));
                    float ms = 0.f;
                    ck(cudaEventElapsedTime(&ms, ev0[c], ev1[c]));
                    worst_ms = std::max(worst_ms, ms);
                }
                const auto e = read_errs(a);
                if (any_err(e)) {
                    bad = true;
                    ++discarded;
                    fail("T=" + std::to_string(T) + " timing " + errs_text(a, e) + ": run discarded after an error flag");
                    break;
                }
                const double us = double(worst_ms) * 1000.0 / double(PB_CALLS);
                if (a == 0) t32 = us; else t16 = us;
            }
            if (bad) continue;
            s32.push_back(t32);
            s16.push_back(t16);
        }
        if (discarded) fail("T=" + std::to_string(T) + " timing: " + std::to_string(discarded) + " paired runs discarded");
        if (int(s32.size()) < PB_PAIRS) throw std::runtime_error("payload bench: too few error-free paired replays at rows " + std::to_string(T));
        rep.med32 = percentile(s32, 0.5); rep.p9532 = percentile(s32, 0.95);
        rep.med16 = percentile(s16, 0.5); rep.p9516 = percentile(s16, 0.95);
        rep.save_med = (rep.med32 - rep.med16) / rep.med32;
        std::vector<double> pair_save;
        for (size_t i = 0; i < s32.size(); ++i) pair_save.push_back((s32[i] - s16[i]) / s32[i]);
        rep.save_pair = percentile(pair_save, 0.5);
        rep.p95_ok = rep.p9516 <= rep.p9532;
        rep.speed_ok = rep.save_med >= 0.25 && rep.p95_ok;
        destroy_graph(timing_g[0]);
        destroy_graph(timing_g[1]);
        bool diag_bad = false;
        for (int a = 0; a < 2; ++a) {   // separate diagnostic pass, instrumented clone and packed kernel
            std::vector<cudaGraphExec_t> dg;
            build_graph(a, T, 1, true, dg);
            for (int pass = 0; pass < 2; ++pass) {
                clear_all();
                upload_inputs(a, in_ord, T, 1);
                set_tag(a, next_seq());
                launch_all(dg, false);
                idle_all();
                const auto e = read_errs(a);
                if (any_err(e)) {
                    diag_bad = true;
                    fail("T=" + std::to_string(T) + " diag " + errs_text(a, e) + ": error bits");
                }
                if (pass == 1) {
                    const int data_blocks = std::min(40, T * (N / 2) / 256);
                    std::vector<unsigned long long> dev(size_t(data_blocks) * 3);
                    for (int c = 0; c < PCARDS; ++c) {
                        ck(cudaSetDevice(c));
                        ck(cudaMemcpy(dev.data(), arms[a][c].diag, dev.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                        std::vector<double> c1, c2;
                        for (int b = 0; b < data_blocks; ++b) {
                            const unsigned long long t0 = dev[size_t(b) * 3 + 0], t1 = dev[size_t(b) * 3 + 1], t2 = dev[size_t(b) * 3 + 2];
                            c1.push_back(double(t1 - t0) * 1000.0 / double(clock_khz[c]));
                            c2.push_back(double(t2 - t1) * 1000.0 / double(clock_khz[c]));
                        }
                        DiagStat ds;
                        ds.p1_med = percentile(c1, 0.5); ds.p1_max = *std::max_element(c1.begin(), c1.end());
                        ds.p2_med = percentile(c2, 0.5); ds.p2_max = *std::max_element(c2.begin(), c2.end());
                        if (a == 0) rep.diag32[c] = ds; else rep.diag16[c] = ds;
                    }
                }
            }
            destroy_graph(dg);
        }
        rep.diag_ok = !diag_bad;
        if (T == 4) {   // on-card rejection: an overflowing scatter and an overflowing owner sum finish through the placeholder
            auto badin = make_inputs(PB_ORDINARY, T, 1);
            for (int lane = 0; lane < 4; ++lane) {
                badin[1][lane] = 70000.f;
                for (int c = 0; c < PCARDS; ++c) badin[c][size_t(OWNER_COLS) + lane] = 20000.f;
            }
            clear_all();
            upload_inputs(1, badin, T, 1);
            set_tag(1, next_seq());
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                launch_quad(arms[1][c].ring, arms[1][c].xbase, T, arms[1][c].tag, 0, st[c]);
            }
            idle_all();
            const auto e = read_errs(1);
            bool flagged = false, timed_out = false;
            for (int c = 0; c < PCARDS; ++c) { flagged |= (e[c] & 2u) != 0; timed_out |= (e[c] & 1u) != 0; }
            bool finite = true;
            for (int c = 0; c < PCARDS; ++c) {
                std::vector<float> got(size_t(T) * N);
                ck(cudaSetDevice(c));
                ck(cudaMemcpy(got.data(), arms[1][c].xbase, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (float f : got) finite = finite && std::isfinite(f);
            }
            if (!flagged || timed_out || !finite)
                fail(std::string("T=4 FP16 rejection check: ") + (flagged ? "" : "no bit 2; ") + (timed_out ? "timeout bit set; " : "") +
                     (finite ? "" : "nonfinite output; ") + errs_text(1, e));
            else std::printf("T=4 FP16 on-card rejection: bit 2 flagged, placeholder finished, outputs finite (%s)\n", errs_text(1, e).c_str());
            clear_all();
        }
        for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaFree(arms[a][c].xbase));
            arms[a][c].xbase = nullptr;
        }
        reports.push_back(rep);
    }
    std::printf("\nseparate diagnostic pass (block-local device-clock intervals; median/max over data blocks per card; phases overlap across blocks, no global barrier; not the verdict):\n");
    for (const auto& rep : reports)
        for (int a = 0; a < 2; ++a)
            for (int c = 0; c < PCARDS; ++c) {
                const DiagStat& d = a == 0 ? rep.diag32[c] : rep.diag16[c];
                std::printf("  T=%d %s card %d: scatter/owner %.2f us med (%.2f max), gather %.2f us med (%.2f max)\n",
                            rep.T, a == 0 ? "FP32" : "FP16", c, d.p1_med, d.p1_max, d.p2_med, d.p2_max);
            }
    std::printf("\nrows | FP32 med/p95 | FP16 med/p95 | save med/pair | p95 | FP32 scatter+owner/gather | FP16 scatter+owner/gather | relL2 ord/mix FP32, FP16 | cancel FP32, FP16 | speed\n");
    std::printf("(us per sum, %d paired replays, %d sums a graph, slowest card per replay; phase columns are slowest-card block medians in us, overlapping)\n", PB_PAIRS, PB_CALLS);
    bool speed_all = true;
    for (const auto& rep : reports) {
        double p32_1 = 0, p32_2 = 0, p16_1 = 0, p16_2 = 0;
        for (int c = 0; c < PCARDS; ++c) {
            p32_1 = std::max(p32_1, rep.diag32[c].p1_med);
            p32_2 = std::max(p32_2, rep.diag32[c].p2_med);
            p16_1 = std::max(p16_1, rep.diag16[c].p1_med);
            p16_2 = std::max(p16_2, rep.diag16[c].p2_med);
        }
        speed_all = speed_all && rep.speed_ok;
        std::printf(" %2d | %6.2f/%6.2f | %6.2f/%6.2f | %5.1f%%/%5.1f%% | %s | %5.2f/%5.2f | %5.2f/%5.2f | %.5f/%.5f, %.5f/%.5f | %.5f, %.5f | %s\n",
                    rep.T, rep.med32, rep.p9532, rep.med16, rep.p9516, rep.save_med * 100.0, rep.save_pair * 100.0,
                    rep.p95_ok ? "ok" : "BAD", p32_1, p32_2, p16_1, p16_2,
                    rep.met32[PB_ORDINARY].rel_l2(), rep.met32[PB_MIXED].rel_l2(),
                    rep.met16[PB_ORDINARY].rel_l2(), rep.met16[PB_MIXED].rel_l2(),
                    rep.met32[PB_CANCELLATION].abs_norm(), rep.met16[PB_CANCELLATION].abs_norm(), rep.speed_ok ? "GO" : "NO-GO");
    }
    const bool correct_ok = failures.empty();
    std::printf("\ncorrectness (bitwise oracles, all four cards equal, clean error bits, arithmetic gates): %s\n", correct_ok ? "PASS" : "FAIL");
    for (const auto& s : failures) std::printf("  %s\n", s.c_str());
    if (failures.size() >= 40) std::printf("  (more failures omitted)\n");
    std::printf("speed decision (>=25%% lower paired median at every size, no p95 regression): %s\n", speed_all ? "GO" : "NO-GO");
    std::printf("ds41_ring_test --payload-bench: %s\n", correct_ok && speed_all ? "GO" : "NO-GO");
    return correct_ok ? 0 : 1;
}   // anonymous namespace
