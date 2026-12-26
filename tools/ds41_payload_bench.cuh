// --payload-bench: four cards, two arms, correctness oracles, paired event timing and the separate
// device-clock diagnostic pass.
#pragma once
#include <cuda.h>
#include <dlfcn.h>
namespace {
using namespace fnx::ds41;

constexpr int PB_CALLS = 40;      // sums per graph, as the existing ring test
constexpr int PB_CORR = 6;        // correctness graph: odd/even calls and reused parity slots
constexpr int PB_PAIRS = 32;      // paired replays per size (>= 30)

struct DiagStat {
    double send_med = 0, send_max = 0, recv_med = 0, recv_max = 0;
    int clock_mhz = 0;
};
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

// The gate uses the driver's stream memory operations, loaded only when the bench runs so the GPU-free
// --payload-self-test does not need libcuda.so.1 on the loader path.
struct DriverGate {
    using WaitFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    using WriteFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    using ErrFn = CUresult (*)(CUresult, const char**);
    void* lib = nullptr;
    WaitFn wait = nullptr;
    WriteFn write = nullptr;
    ErrFn errstr = nullptr;
    DriverGate() {
        lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char* d = dlerror();
            throw std::runtime_error(std::string("payload bench: libcuda.so.1: ") + (d ? d : "unavailable"));
        }
        wait = reinterpret_cast<WaitFn>(dlsym(lib, gate_wait_symbol()));
        write = reinterpret_cast<WriteFn>(dlsym(lib, gate_write_symbol()));
        errstr = reinterpret_cast<ErrFn>(dlsym(lib, "cuGetErrorString"));
        if (!wait || !write || !errstr) {
            std::string msg = "payload bench: libcuda.so.1 lacks";
            bool first = true;
            auto add = [&](bool missing, const char* name) {
                if (!missing) return;
                msg += first ? " " : ", ";
                msg += name;
                first = false;
            };
            add(!wait, gate_wait_symbol());
            add(!write, gate_write_symbol());
            add(!errstr, "cuGetErrorString");
            throw std::runtime_error(msg);
        }
    }
    void check(CUresult r, const char* what) const {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        errstr(r, &s);
        throw std::runtime_error(std::string("payload bench ") + what + ": " + (s ? s : "driver error"));
    }
};
// a card's payload stream within 2 s: cudaSuccess idle, cudaErrorNotReady still running, else the fault it hit
inline cudaError_t idle_within_2s(int card, cudaStream_t st) {
    const cudaError_t set = cudaSetDevice(card);
    if (set != cudaSuccess) return set;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        const cudaError_t e = cudaStreamQuery(st);
        const PbWaitState state = pb_wait_state(e, std::chrono::steady_clock::now() > end);
        if (state == PB_WAIT_POLL) continue;
        return e;
    }
}
inline std::string stream_problem(int card, cudaStream_t st, const char* what) {
    const cudaError_t e = idle_within_2s(card, st);
    if (e == cudaSuccess) return {};
    if (e == cudaErrorNotReady) return "card " + std::to_string(card) + ": " + what + " had not finished 2 s later";
    return "card " + std::to_string(card) + ": " + what + " faulted: " + cudaGetErrorString(e);
}

int payload_bench() {
    std::fesetround(FE_TONEAREST);
    std::vector<cudaStream_t> st(PCARDS, nullptr);
    cudaStream_t gate_st = nullptr;
    std::vector<unsigned*> gate(PCARDS, nullptr);
    std::vector<cudaEvent_t> ev0(PCARDS, nullptr), ev1(PCARDS, nullptr), settle_ev(PCARDS, nullptr);
    std::vector<ArmDev> arms[2];
    for (int a = 0; a < 2; ++a) arms[a].resize(PCARDS);
    unsigned gate_seq = 0;

    // On a fault: report the failing streams first, and free peer-visible buffers only after every launched stream is
    // confirmed idle. A stream still running 2 s later or faulted is past what this process can clean up after (as
    // src/peer_probe.cu does at its own give_up): freeing there waits on the stuck work, so the process exits.
    auto cleanup = [&]() {
        std::string bad;
        PbWaitState states[PCARDS] = {};
        auto check = [&](const PbWaitState state, int c, cudaError_t e, const char* what) {
            if (state == PB_WAIT_IDLE) return;
            if (state == PB_WAIT_RUNNING) bad += "; card " + std::to_string(c) + ": " + what + " had not finished 2 s later";
            else if (state == PB_WAIT_FAULTED) bad += "; card " + std::to_string(c) + ": " + what + " faulted: " + cudaGetErrorString(e);
            else bad += "; card " + std::to_string(c) + ": " + what + " could not be queried";
        };
        for (int c = 0; c < PCARDS; ++c) {
            const cudaError_t e = st[c] ? idle_within_2s(c, st[c]) : cudaSuccess;
            states[c] = pb_wait_state(e, true);
            check(states[c], c, e, "queued work");
        }
        bool gate_idle = true;
        if (gate_st) {
            const cudaError_t e = idle_within_2s(0, gate_st);
            const PbWaitState gs = pb_wait_state(e, true);
            gate_idle = gs == PB_WAIT_IDLE;
            check(gs, 0, e, "gate writes");
        }
        if (!every_card_confirmed_idle(states) || !gate_idle) {
            std::fprintf(stderr, "ds41_ring_test --payload-bench: nothing on those cards can be freed safely, so the process exits now%s; it may need a reset\n", bad.c_str());
            std::fflush(stdout);
            std::fflush(stderr);
            std::_Exit(1);
        }
        std::string free_err;
        auto freep = [&](int c, void* p, const char* what) {
            if (!p) return;
            const cudaError_t set = cudaSetDevice(c);
            const cudaError_t e = set == cudaSuccess ? cudaFree(p) : set;
            if (e != cudaSuccess && free_err.empty())
                free_err = std::string("cudaFree ") + what + " on card " + std::to_string(c) + ": " + cudaGetErrorString(e);
        };
        for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
            ArmDev& ad = arms[a][c];
            freep(c, ad.xbase, "xbase");
            freep(c, ad.diag, "diag");
            freep(c, ad.tag, "tag");
            freep(c, ad.ring.err, "err");
            freep(c, ad.ring.turns.in, "turns");
            freep(c, ad.ring.in, "ring in");
            freep(c, ad.ring.ag, "ring ag");
        }
        for (int c = 0; c < PCARDS; ++c) freep(c, gate[c], "gate");
        auto dev_destroy = [&](int c, cudaEvent_t e) {
            if (!e) return;
            if (cudaSetDevice(c) != cudaSuccess) return;
            const cudaError_t r = cudaEventDestroy(e);
            if (r != cudaSuccess && free_err.empty()) free_err = std::string("cudaEventDestroy: ") + cudaGetErrorString(r);
        };
        auto stream_destroy = [&](int c, cudaStream_t s) {
            if (!s) return;
            if (cudaSetDevice(c) != cudaSuccess) return;
            const cudaError_t r = cudaStreamDestroy(s);
            if (r != cudaSuccess && free_err.empty()) free_err = std::string("cudaStreamDestroy: ") + cudaGetErrorString(r);
        };
        for (int c = 0; c < PCARDS; ++c) {
            dev_destroy(c, ev0[c]);
            dev_destroy(c, ev1[c]);
            dev_destroy(c, settle_ev[c]);
            stream_destroy(c, st[c]);
        }
        stream_destroy(0, gate_st);
        if (!free_err.empty()) std::fprintf(stderr, "ds41_ring_test --payload-bench: cleanup: %s\n", free_err.c_str());
    };
    // A failure while streams are being armed must not leave any queued wait behind: write the launch sequence into
    // every gate flag from the host before draining, so every stream the chain had reached can run to idle.
    auto release_gate_flags = [&]() {
        if (gate_seq == 0) return;
        unsigned vals[PB_GATE_FLAGS];
        gate_release_words(gate_seq, vals);
        for (int c = 0; c < PCARDS; ++c) {
            if (!gate[c]) continue;
            if (cudaSetDevice(c) != cudaSuccess) continue;
            (void)cudaMemcpy(gate[c], vals, sizeof vals, cudaMemcpyHostToDevice);
        }
    };

    try {
        int devices = 0;
        ck(cudaGetDeviceCount(&devices));
        if (devices != PCARDS) throw std::runtime_error("ds41_ring_test --payload-bench requires exactly four visible devices");
        std::vector<int> devs;
        for (int c = 0; c < PCARDS; ++c) devs.push_back(c);
        DriverGate gate_driver;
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
        ck(cudaSetDevice(0));
        ck(cudaStreamCreateWithFlags(&gate_st, cudaStreamNonBlocking));
        for (const auto& line : fnx::peer_report(fnx::probe_peer_stores(devs), PCARDS)) std::puts(line.c_str());
        std::vector<int> clock_khz(PCARDS, 0);
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaDeviceGetAttribute(&clock_khz[c], cudaDevAttrClockRate, c));
            gate[c] = alloc<unsigned>(PB_GATE_FLAGS);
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
        for (int c = 0; c < PCARDS; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaEventCreate(&ev0[c]));
            ck(cudaEventCreate(&ev1[c]));
            ck(cudaEventCreateWithFlags(&settle_ev[c], cudaEventDisableTiming));
        }

        FaultBook failures;
        auto fail = [&](std::string s) {
            const bool first = failures.record(s);
            if (first || failures.count <= failures.all.size()) {
                std::fprintf(stderr, "ds41_ring_test --payload-bench: %s: %s\n", first ? "first fault" : "fault", s.c_str());
                std::fflush(stderr);
            }
        };
        auto idle_all = [&]() {
            for (int c = 0; c < PCARDS; ++c) {
                const std::string p = stream_problem(c, st[c], "queued payload bench work");
                if (!p.empty()) throw std::runtime_error(p);
            }
            if (gate_st) {
                const std::string p = stream_problem(0, gate_st, "gate writes");
                if (!p.empty()) throw std::runtime_error(p);
            }
        };
        auto settle_all = [&]() {   // staged is not arrived, and st[c] does not wait for the default stream's copies
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaEventRecord(settle_ev[c], (cudaStream_t) 0));
            }
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                for (;;) {
                    const cudaError_t e = cudaEventQuery(settle_ev[c]);
                    const PbWaitState state = pb_wait_state(e, std::chrono::steady_clock::now() > end);
                    if (state == PB_WAIT_POLL) continue;
                    if (state == PB_WAIT_IDLE) break;
                    if (state == PB_WAIT_RUNNING)
                        throw std::runtime_error("payload bench: card " + std::to_string(c) + ": staging had not finished 2 s later");
                    ck(e);
                }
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
            settle_all();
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
        auto errs_text = [&](int a, const std::array<unsigned, PCARDS>& e) {
            std::string s = (a == 0 ? "FP32" : "FP16");
            for (int c = 0; c < PCARDS; ++c) s += " c" + std::to_string(c) + "=" + std::to_string(e[c]);
            return s;
        };
        auto require_no_err = [&](int a, const std::string& what) {
            const auto e = read_errs(a);
            if (any_err(e)) throw std::runtime_error(what + ": error bits " + errs_text(a, e));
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
        auto check_gate_op = [&](const GateOp& op, int stream_card) {
            if (op.stream_card != stream_card || op.target_card < 0 || op.target_card >= PCARDS || op.flag < 0 || op.flag >= PB_GATE_FLAGS)
                throw std::logic_error("payload bench: invalid gate op");
        };
        auto launch_gated = [&](int a, const std::vector<cudaGraphExec_t>& execs) {
            ++gate_seq;
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                for (const GateOp& op : gate_stream_ops(c)) {
                    check_gate_op(op, c);
                    const CUdeviceptr addr = (CUdeviceptr) (gate[op.target_card] + op.flag);
                    if (op.write) gate_driver.check(gate_driver.write((CUstream)st[c], addr, gate_seq, 0), "gate write");
                    else gate_driver.check(gate_driver.wait((CUstream)st[c], addr, gate_seq, CU_STREAM_WAIT_VALUE_GEQ), "gate wait");
                }
                ck(cudaEventRecord(ev0[c], st[c]));
                ck(cudaGraphLaunch(execs[c], st[c]));
                ck(cudaEventRecord(ev1[c], st[c]));
            }
            const auto host_ops = gate_host_ops();
            if (host_ops.size() != 1 || host_ops[0].stream_card != 0 || !host_ops[0].write) {
                throw std::logic_error("payload bench: gate release plan must be one write on card 0");
            }
            const GateOp& h = host_ops[0];
            check_gate_op(h, 0);
            ck(cudaSetDevice(h.stream_card));
            gate_driver.check(gate_driver.write((CUstream)gate_st, (CUdeviceptr) (gate[h.target_card] + h.flag), gate_seq, 0), "gate release");
        };
        auto verify_outputs = [&](int a, int T, int kind, const std::vector<std::vector<float>>& in, int round,
                                  SizeReport& rep, const char* when, int calls, bool metrics) {
            std::vector<std::vector<float>> got(PCARDS, std::vector<float>(size_t(calls) * T * N));
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaMemcpy(got[c].data(), arms[a][c].xbase, got[c].size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            long long bad_oracle = 0, bad_cards = 0, oracle_reject = 0;
            for (int call = 0; call < calls; ++call)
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
                        if (metrics && round == 0) {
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
            if (metrics && round == 0) {
                const double err = kind == PB_CANCELLATION ? (a == 0 ? rep.met32[kind].abs_norm() : rep.met16[kind].abs_norm())
                                                            : (a == 0 ? rep.met32[kind].rel_l2() : rep.met16[kind].rel_l2());
                if (!(err <= 0.001))
                    fail(std::string("T=") + std::to_string(T) + " " + armname + " fixture " + std::to_string(kind) + ": error " + std::to_string(err) + " over 0.001");
            }
        };

        // The device converter is checked on-card for signed zero, half subnormals, ties and rejects, against the
        // independent host oracle used by the self-test.
        {
            const float largest_sub = float(std::ldexp(1023.0, -24));
            const float below_over = std::nextafter(65520.f, 0.f);
            const float cases[] = {
                0.f, -0.f, 0x1p-24f, -0x1p-24f, 0x1p-25f, 0x1.8p-24f, largest_sub,
                std::nextafter(0x1p-14f, 0.f), 0x1p-14f, 1.f + 0x1p-11f, 1.f + 3 * 0x1p-11f,
                65504.f, below_over, 65520.f, std::numeric_limits<float>::infinity(), std::nanf(""),
            };
            std::vector<float> vals;
            std::vector<unsigned> want;
            for (float x : cases) {
                vals.push_back(x);
                unsigned short h = 0;
                const bool ok = oracle_round_half(x, h);
                want.push_back(ok ? unsigned(h) : 0x10000u);
            }
            const int n = int(vals.size());
            for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                float* din = alloc<float>(vals.size());
                unsigned* dout = alloc<unsigned>(want.size());
                ck(cudaMemcpyAsync(din, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice, st[c]));
                conv_half_probe<<<1, 64, 0, st[c]>>>(din, dout, n);
                ck(cudaGetLastError());
                idle_all();
                ck(cudaSetDevice(c));
                std::vector<unsigned> got(want.size());
                ck(cudaMemcpy(got.data(), dout, got.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i)
                    if (got[i] != want[i])
                        throw std::runtime_error("device converter card " + std::to_string(c) + " case " + std::to_string(i) + ": got " +
                                                 std::to_string(got[i]) + ", oracle " + std::to_string(want[i]));
                ck(cudaFree(dout));
                ck(cudaFree(din));
            }
            std::printf("device converter: signed zero, half-subnormal and tie cases match the oracle on all four cards\n");
        }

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
                    settle_all();
                    launch_all(corr[a], round == 0);
                    idle_all();
                    require_no_err(a, "T=" + std::to_string(T) + " fixture " + std::to_string(kind) + " round " + std::to_string(round));
                    verify_outputs(a, T, kind, in, round, rep, round == 0 ? "round0 delayed-peer" : "round1", PB_CORR, true);
                }
            }
            destroy_graph(corr[0]);
            destroy_graph(corr[1]);
            std::vector<cudaGraphExec_t> timing_g[2];
            build_graph(0, T, PB_CALLS, false, timing_g[0]);
            build_graph(1, T, PB_CALLS, false, timing_g[1]);
            for (int a = 0; a < 2; ++a) {   // warm both 40-call graphs, and check all their outputs outside the timing
                clear_all();
                upload_inputs(a, in_ord, T, PB_CALLS);
                set_tag(a, next_seq());
                settle_all();
                launch_all(timing_g[a], false);
                idle_all();
                require_no_err(a, "T=" + std::to_string(T) + " warm 40-call graph");
                verify_outputs(a, T, PB_ORDINARY, in_ord, 0, rep, "warmed 40-call graph", PB_CALLS, false);
            }
            std::vector<double> s32, s16;
            for (int pair = 0; pair < PB_PAIRS; ++pair) {
                clear_all();
                upload_inputs(0, in_ord, T, PB_CALLS);
                upload_inputs(1, in_ord, T, PB_CALLS);
                set_tag(0, next_seq());
                set_tag(1, next_seq());
                settle_all();
                const bool fp16_first = (pair & 1) != 0;
                double t32 = 0, t16 = 0;
                for (int step = 0; step < 2; ++step) {
                    const int a = ((step == 0) == fp16_first) ? 1 : 0;
                    launch_gated(a, timing_g[a]);
                    idle_all();
                    require_no_err(a, "T=" + std::to_string(T) + " timing replay " + std::to_string(pair));
                    float worst_ms = 0.f;
                    for (int c = 0; c < PCARDS; ++c) {
                        ck(cudaSetDevice(c));
                        float ms = 0.f;
                        ck(cudaEventElapsedTime(&ms, ev0[c], ev1[c]));
                        worst_ms = std::max(worst_ms, ms);
                    }
                    const double us = double(worst_ms) * 1000.0 / double(PB_CALLS);
                    if (a == 0) t32 = us; else t16 = us;
                }
                s32.push_back(t32);
                s16.push_back(t16);
            }
            const PairedStats ps = paired_stats(s32, s16);
            rep.med32 = ps.med32; rep.p9532 = ps.p9532; rep.med16 = ps.med16; rep.p9516 = ps.p9516;
            rep.save_med = ps.save_med; rep.save_pair = ps.save_pair; rep.p95_ok = ps.p95_ok; rep.speed_ok = ps.speed_ok;
            destroy_graph(timing_g[0]);
            destroy_graph(timing_g[1]);
            for (int a = 0; a < 2; ++a) {   // separate diagnostic pass, instrumented clone and packed kernel
                std::vector<cudaGraphExec_t> dg;
                build_graph(a, T, 1, true, dg);
                for (int pass = 0; pass < 2; ++pass) {
                    clear_all();
                    upload_inputs(a, in_ord, T, 1);
                    set_tag(a, next_seq());
                    settle_all();
                    launch_all(dg, false);
                    idle_all();
                    require_no_err(a, "T=" + std::to_string(T) + " diag " + (a == 0 ? "FP32" : "FP16"));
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
                            ds.send_med = pb_percentile(c1, 0.5); ds.send_max = *std::max_element(c1.begin(), c1.end());
                            ds.recv_med = pb_percentile(c2, 0.5); ds.recv_max = *std::max_element(c2.begin(), c2.end());
                            ds.clock_mhz = clock_khz[c] / 1000;
                            if (a == 0) rep.diag32[c] = ds; else rep.diag16[c] = ds;
                        }
                    }
                }
                destroy_graph(dg);
            }
            rep.diag_ok = true;
            if (T == 4) {   // split on-card rejections: only the flag, the placeholder's effect and finite outputs are guaranteed
                const size_t before = failures.count;
                auto read_got = [&](std::vector<std::vector<float>>& got) {
                    got.assign(PCARDS, std::vector<float>(size_t(T) * N));
                    for (int c = 0; c < PCARDS; ++c) {
                        ck(cudaSetDevice(c));
                        ck(cudaMemcpy(got[c].data(), arms[1][c].xbase, got[c].size() * sizeof(float), cudaMemcpyDeviceToHost));
                    }
                };
                auto reject_run = [&](const char* name, const std::vector<std::vector<float>>& badin) {
                    clear_all();
                    upload_inputs(1, badin, T, 1);
                    set_tag(1, next_seq());
                    settle_all();
                    for (int c = 0; c < PCARDS; ++c) {
                        ck(cudaSetDevice(c));
                        launch_quad(arms[1][c].ring, arms[1][c].xbase, T, arms[1][c].tag, 0, st[c]);
                    }
                    idle_all();
                    const auto e = read_errs(1);
                    if (!error_bits_only_on(e.data(), 1, 2u)) {
                        fail(std::string("T=4 FP16 rejection ") + name + ": expected card 1 bit 2 only, got " + errs_text(1, e));
                        return;
                    }
                    std::vector<std::vector<float>> got;
                    read_got(got);
                    for (int c = 0; c < PCARDS; ++c)
                        for (float f : got[c]) if (!std::isfinite(f)) {
                            fail(std::string("T=4 FP16 rejection ") + name + ": card " + std::to_string(c) + " has a nonfinite output");
                            return;
                        }
                    if (std::strcmp(name, "scatter") == 0) {
                        // Card 1's rejected scatter word is the zero placeholder; card 0 owns these columns, so its
                        // result omits card 1. Card 1 may stop polling after bit 2, so its own copy is not asserted.
                        for (int lane = 0; lane < 4; ++lane) {
                            const int col = lane;
                            float vals[PCARDS];
                            for (int c = 0; c < PCARDS; ++c) vals[c] = badin[c][col];
                            vals[1] = 0.f;
                            float want = 0.f;
                            if (!oracle_fp16_col(vals, col, want)) {
                                fail("T=4 FP16 rejection scatter: oracle rejected an expected value");
                                return;
                            }
                            const size_t at = size_t(col);
                            if (pbits(got[0][at]) != pbits(want)) {
                                fail("T=4 FP16 rejection scatter: card 0 output off the zero placeholder at col " + std::to_string(col));
                                return;
                            }
                        }
                    } else {
                        // Card 1's rejected owner round publishes the decoded zero placeholder to every card.
                        for (int c = 0; c < PCARDS; ++c)
                            for (int lane = 0; lane < 4; ++lane) {
                                const size_t at = size_t(OWNER_COLS) + size_t(lane);
                                if (pbits(got[c][at]) != 0u) {
                                    fail("T=4 FP16 rejection owner sum: card " + std::to_string(c) + " output off the zero placeholder at col " +
                                         std::to_string(OWNER_COLS + lane));
                                    return;
                                }
                            }
                    }
                };
                auto bad_scatter = make_inputs(PB_ORDINARY, T, 1);
                for (int lane = 0; lane < 4; ++lane) bad_scatter[1][lane] = 70000.f;   // card 1's nonlocal scatter conversion rejects
                reject_run("scatter", bad_scatter);
                auto bad_owner = make_inputs(PB_ORDINARY, T, 1);
                for (int lane = 0; lane < 4; ++lane) for (int c = 0; c < PCARDS; ++c) bad_owner[c][size_t(OWNER_COLS) + lane] = 20000.f;
                reject_run("owner sum", bad_owner);
                if (failures.count == before)
                    std::printf("T=4 FP16 on-card rejections: scatter and owner sum each flag card 1 bit 2 only, show the placeholder and stay finite\n");
                clear_all();
            }
            for (int a = 0; a < 2; ++a) for (int c = 0; c < PCARDS; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaFree(arms[a][c].xbase));
                arms[a][c].xbase = nullptr;
            }
            reports.push_back(rep);
        }

        std::printf("\nseparate diagnostic pass (block-local device-clock intervals; median/max over data blocks per card; phases overlap across blocks, no global barrier; microseconds are estimates from cycles at each card's reported clock rate; not the verdict):\n");
        for (const auto& rep : reports)
            for (int a = 0; a < 2; ++a)
                for (int c = 0; c < PCARDS; ++c) {
                    const DiagStat& d = a == 0 ? rep.diag32[c] : rep.diag16[c];
                    std::printf("  T=%d %s card %d (clock %d MHz): scatter+owner+broadcast-send %.2f us est (%.2f max), gather-receive %.2f us est (%.2f max)\n",
                                rep.T, a == 0 ? "FP32" : "FP16", c, d.clock_mhz, d.send_med, d.send_max, d.recv_med, d.recv_max);
                }
        std::printf("\nrows | FP32 med/p95 | FP16 med/p95 | save med/pair | p95 | FP32 send/recv est | FP16 send/recv est | relL2 ord/mix FP32, FP16 | cancel FP32, FP16 | speed\n");
        std::printf("(us per sum, %d paired replays, %d sums a graph, slowest card per replay; phase columns are slowest-card block medians, us estimates, overlapping)\n", PB_PAIRS, PB_CALLS);
        bool speed_all = true;
        for (const auto& rep : reports) {
            double p32_1 = 0, p32_2 = 0, p16_1 = 0, p16_2 = 0;
            for (int c = 0; c < PCARDS; ++c) {
                p32_1 = std::max(p32_1, rep.diag32[c].send_med);
                p32_2 = std::max(p32_2, rep.diag32[c].recv_med);
                p16_1 = std::max(p16_1, rep.diag16[c].send_med);
                p16_2 = std::max(p16_2, rep.diag16[c].recv_med);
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
        std::printf("\ncorrectness (bitwise oracles, all four cards equal, clean error bits, arithmetic gates, warmed 40-call outputs, split rejections): %s\n", correct_ok ? "PASS" : "FAIL");
        for (const auto& s : failures.all) std::printf("  %s\n", s.c_str());
        if (failures.count > failures.all.size()) std::printf("  (%zu more failures omitted)\n", failures.count - failures.all.size());
        std::printf("speed decision (paired median saving >=25%% and p95 not worse at every size): %s\n", speed_all ? "GO" : "NO-GO");
        std::printf("ds41_ring_test --payload-bench: %s\n", correct_ok && speed_all ? "GO" : "NO-GO");
        cleanup();
        return correct_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_ring_test --payload-bench: %s\n", e.what());
        std::fflush(stderr);
        release_gate_flags();
        cleanup();
        return 1;
    }
}
}   // namespace
