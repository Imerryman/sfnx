// sfnx_stage: the last stage's process of a two-process Flash-Next pipeline (ds41 WP5b; src/pipe.hpp FNX_LAYERS). A
// build of its own card count (make FNX_MODEL=fnx FNX_NCARD=2 bin/sfnx_stage) loads its layers, the head and the draft
// layer on its cards, takes over the shared file the first stage's engine lays out (FNX_PIPE_SHM; that engine runs in
// sfnx or fnx_run, a build of the first stage's card count), and carries out the first's calls in their order: an
// engine of its own for each of the first's (PK_ENGINE, with the first's settings), every call that changes state, and
// back what only it has (a window's tokens, top_tokens, logits, a draft). It exits when the first's process says so
// (PK_STOP) or is gone; an error stops it after saying why in the shared file, which the first's engine then throws.
//
//   FNX_LAYERS=34,48 FNX_PIPE_SHM=/dev/shm/sfnx-pipe [FNX_PIPE_ID=n] FNX_FF_BLOCKS=10,10 FNX_ARENA=0 \
//   CUDA_VISIBLE_DEVICES=<its cards> sfnx_stage MODEL [DRAFT_DIR [DRAFT_VOCAB]]
//     DRAFT_DIR: the draft layer (Flash-Next: data/mtp-rt, the default; none: no draft layer, so the first's engine must
//     have none either); DRAFT_VOCAB: its vocabulary file (default data/draft_vocab_en.bin, as fnx_run's)
// FNX_PIPE_WAIT_S (default 1800): how long it waits for the first's file.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../src/engine.hpp"
#include "../src/env.hpp"
#include "../src/model.hpp"
#include "../src/pipe.hpp"
#include "../src/pipe_remote.hpp"
#include "../src/pipe_state.hpp"

#if FNX_27B || FNX_NANO || FNX_DS41
#error "sfnx_stage: Flash-Next's engine (fnx, 35b) only"
#endif

namespace {

fnx::Engine::Penalties::Row get_pen(fnx::PipeMsg& m) {
    fnx::Engine::Penalties::Row r;
    r.repeat = m.get_f(), r.freq = m.get_f(), r.present = m.get_f();
    const int n = m.get();
    if (n < 0 || n > fnx::Engine::PEN_CAP) throw std::runtime_error("sfnx_stage: a penalty row of " + std::to_string(n) + " tokens");
    for (int k = 0; k < n; ++k) {
        const int tok = m.get();
        r.counts.emplace_back(tok, m.get());
    }
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: FNX_LAYERS=lo,%d FNX_PIPE_SHM=PATH sfnx_stage MODEL [DRAFT_DIR|none [DRAFT_VOCAB]]\n", fnx::NL);
        return 2;
    }
    std::shared_ptr<fnx::PipeRemote> r;
    try {
        if (!fnx::remote_prev()) throw std::runtime_error("sfnx_stage: the last stage's process: FNX_LAYERS=lo," + std::to_string(fnx::NL) + " with lo > 0");
        const std::string draft = argc > 2 ? argv[2] : FNX_DIR "/data/mtp-rt";
        const std::string vocab = argc > 3 ? argv[3] : FNX_DIR "/data/draft_vocab_en.bin";
        const auto t0 = std::chrono::steady_clock::now();
        fnx::Model m(argv[1]);
        std::optional<fnx::Mtp> mtp;
        if (draft != "none") mtp.emplace(m, draft, vocab);
        std::fprintf(stderr, "sfnx_stage: layers %d..%d, the head%s loaded in %.1f s\n", fnx::local_stage().lo, fnx::NL - 1,
                     mtp ? " and the draft layer" : "", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        r = std::make_shared<fnx::PipeRemote>();
        const char* idv = std::getenv("FNX_PIPE_ID");
        r->chan.attach(std::getenv("FNX_PIPE_SHM"), idv ? std::strtoull(idv, nullptr, 10) : 0, (int) fnx::env_int("FNX_PIPE_WAIT_S", 1800));
        fnx::pipe_remote_handoff() = r;
        fnx::PipeHdr* h = r->chan.hdr();
        std::fprintf(stderr, "sfnx_stage: took over %s from process %d\n", std::getenv("FNX_PIPE_SHM"), h->pid[0]);
        std::unique_ptr<fnx::Engine> e;
        std::unordered_map<uint64_t, std::shared_ptr<fnx::Engine::SeqState>> states;   // the first's saved states, by id
        auto eng = [&]() -> fnx::Engine& {
            if (!e) throw std::runtime_error("sfnx_stage: a call before PK_ENGINE");
            return *e;
        };
        const auto command = [&]() -> bool {   // the first stage's next call, carried out. false: it was the last
            uint32_t kind = 0;
            uint64_t num = 0;
            fnx::PipeMsg c;
            r->chan.next_cmd(kind, num, c);
            switch (kind) {
                case fnx::PK_ENGINE: {
                    const int max_ctx = c.get(), lanes = c.get(), split = c.get(), pf_rows = c.get();
                    c.done();
                    if (split != fnx::local_stage().lo)
                        throw std::runtime_error("FNX_LAYERS: the first stage runs layers to " + std::to_string(split) + ", this one from " +
                                                 std::to_string(fnx::local_stage().lo));
                    (void) pf_rows;   // the engine checks the link's
                    e.reset();
                    e = std::make_unique<fnx::Engine>(m, max_ctx, lanes);
                    if (mtp) e->mtp_attach(*mtp);
                    fnx::PipeMsg o;
                    for (int v : e->pipe_ready()) o.put(v);
                    r->chan.reply(fnx::PK_READY, num, o);
                    std::fprintf(stderr, "sfnx_stage: engine for context %d, %d lane(s)\n", max_ctx, lanes);
                    break;
                }
                case fnx::PK_END:
                    c.done();
                    e.reset();
                    break;
                case fnx::PK_ADD_LANE:
                    c.done();
                    eng().add_lane();
                    break;
                case fnx::PK_USE_LANE: {
                    const int i = c.get();
                    c.done();
                    eng().use_lane(i);
                    break;
                }
                case fnx::PK_RESET:
                    c.done();
                    eng().reset();
                    break;
                case fnx::PK_WINDOW: {
                    const int wk = c.get();
                    const unsigned seq = (unsigned) c.get();
                    const std::vector<int> lanes = c.get_list(), counts = c.get_list(), tokens = c.get_list();
                    c.done();
                    fnx::Engine& E = eng();
                    E.pipe_expect(seq);
                    const std::vector<int> out = wk == 0 ? E.verify(tokens) : wk == 1 ? E.step(lanes, tokens) : E.verify_rows(lanes, counts, tokens);
                    fnx::PipeMsg o;
                    o.put_list(out);
                    r->chan.reply(fnx::PK_TOKENS, num, o);
                    break;
                }
                case fnx::PK_COMMIT: {
                    const int n = c.get(), pages = c.get();
                    c.done();
                    fnx::Engine& E = eng();
                    E.commit(n);
                    if (pages >= 0 && E.lane_pages(E.lane()) != pages)
                        throw std::runtime_error("sfnx_stage: lane " + std::to_string(E.lane()) + " holds " + std::to_string(E.lane_pages(E.lane())) +
                                                 " pages after a commit, " + std::to_string(pages) + " in the first stage's process");
                    break;
                }
                case fnx::PK_COMMIT_ROWS: {
                    const std::vector<int> keep = c.get_list();
                    c.done();
                    eng().commit_rows(keep);
                    break;
                }
                case fnx::PK_DRAFT: {
                    const int T = c.get(), from_main = c.get(), src_row = c.get();
                    const std::vector<int> tokens = c.get_list();
                    const int pos0 = c.get(), cands = c.get(), has_pen = c.get();
                    fnx::Engine::Penalties::Row pen;
                    if (has_pen) pen = get_pen(c);
                    c.done();
                    fnx::Engine& E = eng();
                    const int tok = E.draft(T, from_main != 0, src_row, tokens, pos0, has_pen ? &pen : nullptr, cands != 0);
                    fnx::PipeMsg o;
                    o.put(tok);
                    o.put_f((float) E.last_draft_gpu_ms);
                    o.put((int) E.last_draft_cands.size());
                    for (const auto& vt : E.last_draft_cands) o.put_f(vt.first), o.put(vt.second);
                    r->chan.reply(fnx::PK_DRAFTED, num, o);
                    break;
                }
                case fnx::PK_DRAFT_LANES: {
                    const int n = c.get(), from_main = c.get(), cands = c.get();
                    std::vector<fnx::Engine::DraftAsk> asks((size_t) n);
                    for (fnx::Engine::DraftAsk& a : asks) {
                        a.lane = c.get(), a.src = c.get(), a.pos0 = c.get(), a.tokens = c.get_list();
                        if ((a.pen = c.get() != 0)) a.row = get_pen(c);
                    }
                    c.done();
                    fnx::Engine& E = eng();
                    const auto got = E.draft_lanes(asks, from_main != 0, cands != 0);
                    fnx::PipeMsg o;
                    o.put_f((float) E.last_draft_gpu_ms);
                    for (const auto& d : got) {
                        o.put(d.tok);
                        o.put((int) d.cands.size());
                        for (const auto& vt : d.cands) o.put_f(vt.first), o.put(vt.second);
                    }
                    r->chan.reply(fnx::PK_DRAFTED_LANES, num, o);
                    break;
                }
                case fnx::PK_TOP: {
                    const int T = c.get(), rows = c.get();
                    fnx::Engine::Penalties pen;
                    for (int k = 0; k < rows; ++k) pen.rows.push_back(get_pen(c));
                    c.done();
                    const auto top = eng().top_tokens(T, pen);
                    fnx::PipeMsg o;
                    o.put((int) top.size());
                    for (const auto& row : top) {
                        o.put((int) row.size());
                        for (const auto& vt : row) o.put_f(vt.first), o.put(vt.second);
                    }
                    r->chan.reply(fnx::PK_TOPS, num, o);
                    break;
                }
                case fnx::PK_LOGITS: {
                    const int T = c.get();
                    c.done();
                    fnx::PipeMsg o;
                    o.put_floats(eng().last_logits(T));
                    r->chan.reply(fnx::PK_FLOATS, num, o);
                    break;
                }
                case fnx::PK_PREFILL: {
                    const int after = c.get();
                    const std::vector<int> tokens = c.get_list();
                    const int nw = c.get();
                    std::vector<std::vector<int>> passes;
                    for (int w = 0; w < nw;) {
                        const int n = c.get();
                        ++w;
                        std::vector<int> pc;
                        for (int k = 0; k < n; ++k, ++w) pc.push_back(c.get());
                        passes.push_back(pc);
                    }
                    c.done();
                    eng().prefill_in(tokens, after, passes);
                    break;
                }
                case fnx::PK_PAGES: {
                    const int pages = c.get();
                    c.done();
                    eng().pages_told(pages);
                    break;
                }
                case fnx::PK_SAVE: {
                    fnx::pipe_save_reply(*r, num, c, states, [&](bool kv) { return eng().save_state(kv); });
                    break;
                }
                case fnx::PK_LOAD: {
                    const uint64_t id = c.get_u64();
                    c.done();
                    const auto it = states.find(id);
                    if (it == states.end()) throw std::runtime_error("sfnx_stage: load_state of state " + std::to_string(id) + ", which it does not hold");
                    eng().load_state(*it->second);
                    break;
                }
                case fnx::PK_DROP: {
                    const uint64_t id = c.get_u64();
                    c.done();
                    states.erase(id);
                    break;
                }
                case fnx::PK_IMAGES: {
                    const int n = c.get();
                    std::vector<fnx::Engine::Image> ims;
                    for (int k = 0; k < n; ++k) {
                        const int cell = c.get(), cells = c.get(), nx = c.get(), ny = c.get();
                        ims.push_back(fnx::Engine::Image{cell, cells, nx, ny, nullptr});
                    }
                    c.done();
                    eng().set_images(ims);
                    break;
                }
                case fnx::PK_RECLAIM: {
                    const float hold_s = c.get_f();
                    c.done();
                    eng().arena_reclaim(hold_s);
                    break;
                }
                case fnx::PK_WARM:
                    c.done();
                    eng().warm_graphs();
                    break;
                case fnx::PK_STOP:
                    fnx::pipe_st(&h->done, num);
                    fnx::pipe_st32(&h->state[1], 2);
                    std::fprintf(stderr, "sfnx_stage: the first stage's process is done\n");
                    e.reset();
                    return false;
                default:
                    throw std::runtime_error("sfnx_stage: command " + std::to_string(num) + " of unknown kind " + std::to_string(kind));
            }
            fnx::pipe_st(&h->done, num);
            return true;
        };
        fnx::pipe_serve(*r, "sfnx_stage", [&] { while (command()) {} });
        return 0;
    } catch (const std::exception& ex) {   // (before it took over: there is no engine yet)
        std::fprintf(stderr, "sfnx_stage: %s\n", ex.what());
        if (r && r->chan.hdr()) r->chan.fail(ex.what());
        return 1;
    }
}
