// fnx_run MODEL.gguf check REF.bin OUT.bin [W]   the reference prompt in windows of W rows, per-layer dumps to OUT.bin
// fnx_run MODEL.gguf gen REF.bin N            greedy: the reference prompt, then N tokens one row per window
// fnx_run MODEL.gguf rows REF.bin T N         N windows of T rows (the reference tokens, cycled): time per window
// fnx_run MODEL.gguf bench REF.bin T N        N verify windows of T rows, each committing one: wall and GPU time
// fnx_run MODEL.gguf bench_step REF.bin L N C [step]  verify windows of 1..MAXT rows, then batched windows of 1..L lanes,
//                                             at a context of C tokens: medians of N windows each
// fnx_run MODEL.gguf mtp RT_DIR REF.bin N K [VOCAB [LK]]  greedy decoding with the draft layer (data/mtp-rt), K drafts
//                                             per round (VOCAB: the draft vocabulary, default RT_DIR's; LK lookup drafts)
// fnx_run MODEL.gguf spec REF.bin GEN.txt K [BAD%]  speculative windows of K perfect drafts from gen's output, BAD% of
//                                             windows with one draft corrupted: the output must be gen's
// fnx_run MODEL.gguf logits PROMPT.bin CONT.lgr T OUT.lgr  the prompt, then CONT.lgr's steps in windows of T: top-64s
//                                             (more of the four after them: each prompt on a lane of its own, FNX_LANES)
// fnx_run MODEL.gguf kld BASE.kld [PIECES [T [OUT.tsv [BOS]]]]  how far the engine is from the unquantized model (tools/kld_base.hpp):
//                                             the first half of each piece of the base's text read as a prompt (FNX_PREFILL=0: in
//                                             windows), the rest forced through windows of T rows (3); a line a row to OUT.tsv
//                                             (tools/kld_compare.py). BOS: the token each piece began with, where a model wants one
// fnx_run MODEL.gguf whole TEXT.bin FIRST READS TELL T OUT.tsv  a whole long context as an agent's conversation comes in: FIRST tokens of the text, then
//                                             one of READS (200,1400,...) through the prompt path, and TELL forced tokens in windows of T. OUT.tsv has
//                                             the score of the first reply token and the successor of each forced token. Runs with other settings of the
//                                             prompt path are held against each other by tools/whole_compare.py
// fnx_run MODEL.gguf lanes_greedy REF.bin L N  L lanes decoding together (a row a lane) give each lane's greedy tokens alone
// fnx_run MODEL.gguf lanes_decode DRAFT N RUN [RUN...]   each RUN (comma-separated prompts, a lane each) decoding its
//                                             lanes together through batched windows with drafts, as the lab's bdecode,
//                                             for any model (Nano's draft GGUF as DRAFT), an engine a run: the recording
//                                             step of the pipeline prototype (FNX_REC, tools/fnx_pipe.cpp)
// fnx_run MODEL.gguf ahead REF.bin C N [SEED]  windows started on guesses (FNX_AHEAD=1, two processes) against plain ones:
//                                             N rows after C of the reference's, the same logits byte for byte
// fnx_run MODEL.gguf arena REF.bin N [DRAFT VOCAB]  a second lane whose own block the arena lent the room for: N rows of each
//                                             lane, the same logits before and after resets and give-backs; and the first
//                                             window, and draft, on pages just lent
// fnx_run MODEL.gguf splits REF.bin ROUNDS LONG DRAFT VOCAB  windows of four rows for three lanes, split 3 + 1, 2 + 2 and 4 in turn, with rows
//                                             taken back, penalties, drafts and experts on the move: numbers over all of it, which are the
//                                             same with FNX_GRAPH_BY_ROWS=1 and 0 (FNX_LANES=4, FNX_ARENA=1 with few pages of
//                                             its own past the lanes' blocks, FNX_ARENA_CHURN=1)
// fnx_run MODEL.gguf stopped REF.bin C N      two processes: a prompt of C tokens whose read its progress ends after each pass in
//                                             turn, and one refused right behind it: the pages of what was read, then the rest of it and the logits of a read
//                                             in one go (FNX_PF_ROWS=1024 FNX_PF_PASS=1 for short passes); one of no tokens before
// fnx_run MODEL.gguf park REF.bin C N DRAFT VOCAB OTHER.bin  windows ahead (FNX_AHEAD=1): a conversation parked after a reply that
//                                             ended over a guess, brought back and gone on with: the plain windows' reply,
//                                             rounds and drafts
// fnx_run MODEL.gguf modules REF.bin C N      the engine as it started has every kernel on each of its cards (src/modules.hpp); and a
//                                             prompt of C tokens is refused while one card is said to have none, each in turn,
//                                             with nothing taken, told or launched: the read after that and N rows are as ever
// fnx_run MODEL.gguf cuts REF.bin C N TURNS FILE  the same prompts in this run's cut (FNX_PF_ROWS, FNX_PF_PASS, FNX_PF_SUM ...): the logits behind
//                                             each to FILE, or held against another run's there
// fnx_run MODEL.gguf reads REF.bin C R CUT DRAFT VOCAB N [N...]  a turn's read, N tokens behind C, R times from the same state: the
//                                             time to its first word, and a number over what follows for other settings to match
// fnx_run MODEL.gguf agent REF.bin C R DRAFT VOCAB N [N...]  an agent's turns behind C tokens, R of N new ones each: the time to the
//                                             read, checkpoint and forced first reply-token verify, with n-gram table counters
// fnx_run MODEL.gguf drop REF.bin C           two processes: a saved state that cannot be dropped, the last stage's process held
//                                             still with the command ring full, stops the pair: this process says so at once,
//                                             the other ends (exit code 1) without what was sent before (a short FNX_PIPE_REPLY_S)
// fnx_run MODEL.gguf lanes_decode_sequence lookup,block[,lookup...] N RUN   DS41 lab only: reuse a loaded target
//                                             for sequential fresh engines, with the same prompts and frozen residency
// fnx_run MODEL.gguf exact|read|decode|batch|compare ...   the lab's standard checks (lab_check below)
#include <cmath>
#include <numeric>
#include <optional>
#include <algorithm>
#include <thread>
#include <memory>
#include <atomic>
#include <array>
#include <future>
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include <cerrno>
#include <cinttypes>
#include <climits>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <iterator>
#include <stdexcept>

#include "../src/prompt_passes.hpp"
#include "turns.hpp"
#include "../src/engine.hpp"
#include "../src/modules.hpp"
#include "../src/pipe_chan.hpp"
#if FNX_DS41
#include "../src/ds41_runtime.hpp"
#include "../src/ds41_load_options.hpp"
#include "../src/ds41_sets.hpp"
#include "../src/ds41_phase_report.hpp"
#include "../src/ds41_window_option.hpp"
#include "../src/ds41_verify_timing.hpp"
#include <iomanip>
#include <sstream>
#include "../src/graph_capture.hpp"
namespace fnx::ds41 { bool pool_has(Runtime&, int layer, int expert); }   // ds41_tier.hpp's
#endif
#include "batch_check.hpp"
#if FNX_DS41
#include "ds41_compare_score.hpp"
#endif
#include "lanes_decode_report.hpp"
#include "kld_base.hpp"
#include "ref_tokens.hpp"
#include "score_args.hpp"
#include "../src/env.hpp"

// the draft layer's runtime: Flash-Next's files, or the 27B's and the 35B's own layer in their GGUF (Mtp's "nextn")
#if FNX_27B || FNX_35B
#define MTP_RT "nextn"
#else
#define MTP_RT FNX_DIR "/data/mtp-rt"
#endif

// timings: the middle value, and the p-quantile at index p * (n - 1)
static double pct(std::vector<double> v, double p) {
    if (v.empty()) throw std::runtime_error("pct: no values");
    std::sort(v.begin(), v.end());
    return v[(size_t) (p * (v.size() - 1))];
}
static double median(std::vector<double> v) {
    if (v.empty()) throw std::runtime_error("median: no values");
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// the reference prompt (through the prompt path when prefill, else in windows of MAXT), then the continuation of
// REF.lgr in windows of T: the top 64 logits of each step to OUT.lgr (fnx_logref's format)
// T, ref_path: score_args.hpp's. sizes: how many windows of each size; [0]: the places scored
static int run_logits(fnx::Model& m, fnx::Engine& e, const char* prompt_path, const char* ref_path, int T, const char* out_path,
                      bool prefill, std::vector<int>* sizes = nullptr) {
    std::vector<int> prompt = ref_tokens(prompt_path);
    // the continuation's tokens (fnx_logref's records)
    std::vector<int> cont;
    if (const int n = score_last(ref_path)) {
        if ((size_t) n >= prompt.size()) { std::fprintf(stderr, "%s: of a prompt of %zu tokens\n", ref_path, prompt.size()); return 2; }
        cont.assign(prompt.end() - n, prompt.end()), prompt.resize(prompt.size() - (size_t) n);
    } else {
        std::FILE* f = std::fopen(ref_path, "rb");
        char magic[4];
        uint32_t k = 0;
        int32_t np = 0, ns = 0;
        if (!f || std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LGR1", 4) || std::fread(&k, 4, 1, f) != 1 ||
            std::fread(&np, 4, 1, f) != 1) { std::fprintf(stderr, "%s: not an .lgr file\n", ref_path); return 1; }
        std::vector<int32_t> pr((size_t) np);
        if (std::fread(pr.data(), 4, pr.size(), f) != pr.size() || std::fread(&ns, 4, 1, f) != 1) return 1;
        if (std::vector<int>(pr.begin(), pr.end()) != prompt) { std::fprintf(stderr, "the .lgr file has another prompt\n"); return 1; }
        for (int i = 0; i < ns; ++i) {
            int32_t tok;
            if (std::fread(&tok, 4, 1, f) != 1) return 1;
            cont.push_back(tok);
            std::fseek(f, 4 + (long) k * 8, SEEK_CUR);
        }
        std::fclose(f);
    }
    constexpr uint32_t K = 64;
    std::FILE* out = std::fopen(out_path, "wb");
    if (!out) { std::perror(out_path); return 1; }
    const int32_t np = (int32_t) prompt.size(), ns = (int32_t) cont.size();
    std::fwrite("LGR1", 1, 4, out);
    std::fwrite(&K, 4, 1, out);
    std::fwrite(&np, 4, 1, out);
    for (int t : prompt) {
        const int32_t v = t;
        std::fwrite(&v, 4, 1, out);
    }
    std::fwrite(&ns, 4, 1, out);
    int written = 0;
    auto put_rows = [&](const std::vector<float>& lg, int vocab, int r0, int r1) {
        for (int r = r0; r < r1 && written < ns; ++r, ++written) {
            const float* row = lg.data() + (size_t) r * vocab;
            float mx = -INFINITY;
            for (int i = 0; i < vocab; ++i) mx = std::max(mx, row[i]);
            double s = 0;
            for (int i = 0; i < vocab; ++i) s += std::exp((double) row[i] - mx);
            const float lse = (float) (mx + std::log(s));
            std::vector<int> idx((size_t) vocab);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            const int32_t taken = cont[(size_t) written];
            std::fwrite(&taken, 4, 1, out);
            std::fwrite(&lse, 4, 1, out);
            for (uint32_t k = 0; k < K; ++k) {
                const int32_t id = idx[k];
                std::fwrite(&id, 4, 1, out);
                std::fwrite(&row[id], 4, 1, out);
            }
        }
    };
    const int vocab = m.cards[fnx::NCARD - 1].v1;
    // FNX_IMAGES=FILE.sve (img_logref's): each run of image-pad tokens takes the file's next picture (its cells get
    // ids of their own, its rows and grid go to set_images)
    std::vector<int> feed = prompt;
    std::vector<float> img_rows;
    std::vector<fnx::Engine::Image> imgs;
    if (const char* sv = std::getenv("FNX_IMAGES")) {
        std::FILE* f = std::fopen(sv, "rb");
        if (!f) { std::perror(sv); return 1; }
        std::vector<std::array<int, 4>> recs;   // n, nx, ny, first row
        int32_t h[5];
        while (std::fread(h, 4, 5, f) == 5) {
            if (h[0] != 0x31455653 || h[4] != fnx::N) { std::fprintf(stderr, "%s: not strata-vision records of width %d\n", sv, fnx::N); return 1; }
            const size_t off = img_rows.size();
            img_rows.resize(off + (size_t) h[1] * fnx::N);
            if (std::fread(img_rows.data() + off, 4, (size_t) h[1] * fnx::N, f) != (size_t) h[1] * fnx::N) return 1;
            recs.push_back({h[1], h[2], h[3], (int) (off / fnx::N)});
        }
        std::fclose(f);
        size_t k = 0;
        for (size_t i = 0; i < feed.size();) {
            if (feed[i] != (int) m.ple_image) { ++i; continue; }
            if (k >= recs.size()) { std::fprintf(stderr, "more images in the prompt than in %s\n", sv); return 1; }
            const auto& r = recs[k];
            for (int j = 0; j < r[0]; ++j) feed[i + j] = fnx::Engine::IMAGE_TOK + (int) k * 65536 + j;
            imgs.push_back(fnx::Engine::Image{(int) i, r[0], r[1], r[2], img_rows.data() + (size_t) r[3] * fnx::N});
            i += r[0];
            ++k;
        }
        e.set_images(imgs);
        std::fprintf(stderr, "logits: %zu image(s)\n", imgs.size());
    }
    // the prompt: its last window's last row is step 0. FNX_PREFILL=1: all but its last token through the batched path
    if (prefill) {
        const auto t0 = std::chrono::steady_clock::now();
        e.prefill(std::vector<int>(feed.begin(), feed.end() - 1));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "prefill: %zu tokens in %.2f s (%.0f tok/s)\n", feed.size() - 1, s, (feed.size() - 1) / s);
        e.window({feed.back()});
        put_rows(e.last_logits(1), vocab, 0, 1);
    } else
        for (size_t i = 0; i < feed.size(); i += fnx::MAXT) {
            std::vector<int> w(feed.begin() + i, feed.begin() + std::min(feed.size(), i + fnx::MAXT));
            e.window(w);
            if (i + w.size() == feed.size()) put_rows(e.last_logits((int) w.size()), vocab, (int) w.size() - 1, (int) w.size());
        }
    // the continuation in windows of T: row r of a window starting at step j gives step j + r + 1
    for (int j = 0, k = 0, rows; j + 1 < ns; j += rows, ++k) {
        rows = T ? T : k % fnx::MAXT + 1;
        std::vector<int> w(cont.begin() + j, cont.begin() + std::min(ns - 1, j + rows));
        if (sizes) sizes->resize(fnx::MAXT + 1), ++(*sizes)[w.size()];
        e.window(w);
        put_rows(e.last_logits((int) w.size()), vocab, 0, (int) w.size());
    }
    if (std::ferror(out)) {
        std::fclose(out);
        std::fprintf(stderr, "logits: %s: a write failed\n", out_path);
        return 1;
    }
    if (written != ns) {   // (a file that ends early would still be like another that ends there)
        std::fclose(out);
        std::fprintf(stderr, "logits: %s: %d of %d places scored\n", out_path, written, ns);
        return 1;
    }
    if (sizes) sizes->resize(fnx::MAXT + 1), (*sizes)[0] = written;
    if (std::fclose(out) != 0) {
        std::fprintf(stderr, "logits: %s: close failed (a buffered write did not reach the disk)\n", out_path);
        return 1;
    }
    std::fprintf(stderr, "logits: %d prompt tokens, %d steps in windows of %d\n", np, written, T);
    return 0;
}

// Keep CPU scoring beside the windows, with backpressure from the oldest row. Each scorer owns one row of logits
// and releases it on return, even if a slower row still holds up output.
template <class Score>
class RowScores {
public:
    template <class Measure, class Consume>
    void add(std::vector<float> logits, int vocab, Measure measure, const Consume& consume) {
        const int n = (int) (logits.size() / (size_t) vocab);
        for (int j = 0; j < n; ++j) {
            if (rows_.size() == 16) take(consume);
            const auto begin = logits.begin() + (size_t) j * vocab;
            auto row = n == 1 ? std::move(logits) : std::vector<float>(begin, begin + vocab);
            rows_.push_back(std::async(std::launch::async, [logits = std::move(row), j, measure]() mutable {
                const auto owned = std::move(logits);
                return measure(j, owned.data());
            }));
        }
    }

    template <class Consume>
    void drain(const Consume& consume) {
        while (!rows_.empty()) take(consume);
    }

private:
    template <class Consume>
    void take(const Consume& consume) {
        consume(rows_.front().get());
        rows_.pop_front();
    }

    std::deque<std::future<Score>> rows_;
};

// mode kld: the base's text piece by piece, every scored position's logits against its row
static int run_kld(fnx::Model& m, fnx::Engine& e, int argc, char** argv) {
    const kld::Base base(argv[3]);
    const int vocab = m.cards[fnx::NCARD - 1].v1, pieces = argc > 4 ? std::min(std::atoi(argv[4]), base.n_chunk) : base.n_chunk;
    const int T = argc > 5 ? std::atoi(argv[5]) : 3, bos = argc > 7 ? std::atoi(argv[7]) : -1, half = base.first();
    if (pieces < 1 || T < 1 || T > fnx::MAXT) { std::fprintf(stderr, "kld: PIECES from 1, T: 1..%d\n", fnx::MAXT); return 2; }
    if (base.n_ctx > e.max_ctx() || bos >= vocab) { std::fprintf(stderr, "kld: pieces of %d tokens (FNX_MAX_CTX), BOS below %d\n", base.n_ctx, vocab); return 2; }
    if (vocab != base.n_vocab) { std::fprintf(stderr, "kld: a vocabulary of %d in the base, %d here\n", base.n_vocab, vocab); return 2; }
    std::FILE* out = argc > 6 && std::strcmp(argv[6], "-") ? std::fopen(argv[6], "wb") : nullptr;
    if (argc > 6 && std::strcmp(argv[6], "-") && !out) { std::perror(argv[6]); return 1; }
    if (out) std::fputs("# piece row kld nll nll_base same_top\n", out);
    const bool prefill = fnx::env_int("FNX_PREFILL", 1) != 0;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<kld::Score>> scores((size_t) pieces);
    kld::Fingerprint digest;
    for (int c = 0; c < pieces; ++c) {
        std::vector<int> text = base.piece(c);
        if (out) digest.add(text.data(), text.size());
        if (bos >= 0) text[0] = bos;
        if (out) digest.add(text.data(), 1);  // the first token actually read, after any BOS replacement
        e.reset();
        if (prefill) e.prefill(std::vector<int>(text.begin(), text.begin() + half), text[(size_t) half]);
        else
            for (int i = 0; i < half; i += fnx::MAXT) e.window(std::vector<int>(text.begin() + i, text.begin() + std::min(half, i + fnx::MAXT)));
        using Result = std::pair<kld::Score, uint64_t>;
        RowScores<Result> rows;
        auto& piece = scores[(size_t) c];
        const bool identify = out != nullptr;
        const auto consume = [&](const Result& scored) {
            const auto& [s, hash] = scored;
            if (out) {
                std::fprintf(out, "%d %zu %.8g %.8g %.8g %d\n", c, piece.size(), s.kld, s.nll, s.nll_base, (int) s.same_top);
                digest.add(&hash, 1);
            }
            piece.push_back(s);
        };
        for (int r = 0; r < base.rows(); r += T) {
            const std::vector<int> w(text.begin() + half + r, text.begin() + half + std::min(base.rows(), r + T));
            e.window(w);
            rows.add(e.last_logits((int) w.size()), vocab, [&, c, r, identify](int j, const float* row) {
                const auto ref = base.row(c, r + j);
                kld::Fingerprint hash;
                if (identify) hash.add(ref.data(), ref.size());
                return Result{kld::score(ref, row, vocab, text[(size_t) (half + r + j + 1)]), hash.value};
            }, consume);
        }
        rows.drain(consume);
        if (c % 10 == 9 || c + 1 == pieces) {
            const kld::Summary a = kld::summary(std::vector<std::vector<kld::Score>>(scores.begin(), scores.begin() + c + 1));
            std::printf("kld: %d pieces, %zu rows in windows of %d: KL %.5f +- %.5f from piece to piece (median %.5f, p99 %.4f), the same likeliest token %.2f%%, "
                        "perplexity %.4f against the base's %.4f; %.0f s\n",
                        c + 1, a.rows, T, a.kld, a.kld_err, a.median, a.p99, a.same_top, a.ppl, a.ppl_base,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        }
    }
    if (out) {
        std::fprintf(out, "# kld-v1 %d %d %d %d %016" PRIx64 "\n", base.n_ctx, vocab, pieces, base.rows(), digest.value);
        const bool failed = std::ferror(out);
        if (std::fclose(out) != 0 || failed) { std::fprintf(stderr, "kld: %s: a write failed\n", argv[6]); return 1; }
    }
    return 0;
}

// mode whole: the prompt path's part of a long context, and what the windows behind each read say of the text
static int run_whole(fnx::Model& m, fnx::Engine& e, const std::vector<int>& text, int argc, char** argv) {
    if (argc < 9) { std::fprintf(stderr, "whole needs TEXT.bin FIRST READS TELL T OUT.tsv\n"); return 2; }
    const int vocab = m.cards[fnx::NCARD - 1].v1, first = kld::numbers(argv[4]).at(0), tell = kld::numbers(argv[6]).at(0), T = kld::numbers(argv[7]).at(0);
    if (T > fnx::MAXT) { std::fprintf(stderr, "whole: T: 1..%d\n", fnx::MAXT); return 2; }
    if (std::any_of(text.begin(), text.end(), [&](int t) { return t < 0 || t >= vocab; })) { std::fprintf(stderr, "whole: a token of the text is not one of the %d here\n", vocab); return 2; }
    const std::vector<int> reads = kld::whole_reads(text.size(), (size_t) e.max_ctx() - fnx::MAXT, first, kld::numbers(argv[5]), tell);
    if (reads.size() < 2) { std::fprintf(stderr, "whole: %zu tokens of text and a context of %d do not hold two reads\n", text.size(), e.max_ctx()); return 2; }
    std::FILE* out = std::fopen(argv[8], "wb");
    if (!out) { std::perror(argv[8]); return 1; }
    std::fputs("# whole-v2: includes the first reply token; older runs omit it\n# read length position next cost top\n", out);
    const auto t0 = std::chrono::steady_clock::now();
    const auto since = [&t0] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    double cost = 0, reading = 0;
    size_t at = 0, rows = 0, same = 0;
    e.reset();
    for (size_t r = 0; r < reads.size(); ++r) {
        const double from = since();
        const size_t final_prompt_row = at + (size_t) reads[r] - 1;
        size_t pos = final_prompt_row;
        const auto consume = [&](const kld::Said& s) {
            const int next = text[pos + 1];
            std::fprintf(out, "%zu %d %zu %d %.8g %d\n", r, reads[r], pos, next, s.nll, s.top);
            cost += s.nll, ++rows, same += s.top == next, ++pos;
        };
        RowScores<kld::Said> told;
        kld::whole_turn(at, reads[r], tell, T,
            [&](size_t begin, size_t last) {
                e.prefill(std::vector<int>(text.begin() + begin, text.begin() + last), text[last]);
            },
            [&](size_t begin, int n) {
                e.window(std::vector<int>(text.begin() + begin, text.begin() + begin + n));
                if (begin == final_prompt_row) reading += since() - from;
                told.add(e.last_logits(n), vocab, [&, begin](int j, const float* row) {
                    return kld::said(row, vocab, text[begin + (size_t) j + 1]);
                }, consume);
            });
        told.drain(consume);
        at += (size_t) reads[r] + (size_t) tell;
    }
    std::printf("whole: %zu tokens in %zu reads, %zu scores including each first reply token (older runs omit it), "
                "forced windows of %d: %.4f nat a token, %.2f%% the likeliest; %.1f s to read through the final prompt rows, %.0f s in all\n",
                at, reads.size(), rows, T, cost / (double) rows, 100.0 * (double) same / (double) rows, reading, since());
    const bool failed = std::ferror(out);
    if (std::fclose(out) != 0 || failed) { std::fprintf(stderr, "whole: %s: a write failed\n", argv[8]); return 1; }
    return 0;
}

// ---------------------------------------------------------------- the lab's standard checks (fixed inputs, run from fnx/)
// exact [NAME]   ref/long64.bin (62,794 tokens), code1 and edit1 each through the prompt path, then their llama.cpp
//                continuation steps in windows of 5: the logits to LAB/MODEL-NAME[-PROMPT].lgr (default "try"),
//                compared with llama.cpp CUDA's on that model (see below) and, byte for byte and by KL, with
//                LAB/MODEL-base[-PROMPT].lgr; "exact base" writes the baselines themselves
// read N [N...]  the first N tokens of ref/long64.bin through the prompt path on a fresh engine (after warm_graphs, as
//                sfnx starts): the read's time and tok/s
// LAB is FNX_LAB_DIR or /tmp/fnx-lab-UID (tools/lab.sh's directory).
struct Lgr {
    uint32_t k = 0;
    std::vector<int32_t> prompt;
    struct Step {
        int32_t tok;
        float lse;
        std::vector<int32_t> id;
        std::vector<float> v;
    };
    std::vector<Step> steps;
};
static bool load_lgr(const std::string& path, Lgr& g) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    int32_t np = 0, ns = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && !std::memcmp(magic, "LGR1", 4) && std::fread(&g.k, 4, 1, f) == 1 &&
              std::fread(&np, 4, 1, f) == 1;
    if (ok) {
        g.prompt.resize((size_t) np);
        ok = std::fread(g.prompt.data(), 4, g.prompt.size(), f) == g.prompt.size() && std::fread(&ns, 4, 1, f) == 1;
    }
    for (int i = 0; ok && i < ns; ++i) {
        Lgr::Step s;
        s.id.resize(g.k);
        s.v.resize(g.k);
        ok = std::fread(&s.tok, 4, 1, f) == 1 && std::fread(&s.lse, 4, 1, f) == 1;
        for (uint32_t j = 0; ok && j < g.k; ++j) ok = std::fread(&s.id[j], 4, 1, f) == 1 && std::fread(&s.v[j], 4, 1, f) == 1;
        g.steps.push_back(std::move(s));
    }
    std::fclose(f);
    if (!ok) throw std::runtime_error(path + ": a short or malformed .lgr file");
    return true;
}
// ref/lgrcmp.py's measures: top-1 agreement, the agreeing run from the start, KL(ref || other) over the union of both
// top-Ks (a token outside a side's top-K gets its K-th logit), the top-10 overlap
struct LgrCmp {
    int agree = 0, run = 0;
    size_t n = 0;
    double kl_mean = 0, kl_median = 0, kl_p99 = 0, kl_max = 0, top10 = 0;
    double top1_pct() const { return 100.0 * agree / (double) n; }
    std::string str() const {
        char buf[256];
        std::snprintf(buf, sizeof buf, "top-1 %d/%zu (first %d in a row), KL mean %.2e median %.2e p99 %.2e max %.2e, top-10 overlap %.2f",
                      agree, n, run, kl_mean, kl_median, kl_p99, kl_max, top10);
        return buf;
    }
};
static LgrCmp lgr_compare(const Lgr& r, const Lgr& o) {
    if (r.prompt != o.prompt) throw std::runtime_error("lgr_compare: different prompts");
    const size_t n = std::min(r.steps.size(), o.steps.size());
    if (n == 0) throw std::runtime_error("lgr_compare: no steps");
    int agree = 0, run = 0;
    bool open = true;
    double ov = 0;
    std::vector<double> kls;
    for (size_t i = 0; i < n; ++i) {
        const Lgr::Step &a = r.steps[i], &b = o.steps[i];
        if (a.tok != b.tok) throw std::runtime_error("lgr_compare: step " + std::to_string(i) + " took different tokens");
        if (a.id[0] == b.id[0]) {
            ++agree;
            run += open;
        } else {
            open = false;
        }
        auto logit = [](const Lgr::Step& s, int t) {
            for (size_t j = 0; j < s.id.size(); ++j)
                if (s.id[j] == t) return s.v[j];
            return s.v.back();
        };
        std::vector<int32_t> u(a.id);
        u.insert(u.end(), b.id.begin(), b.id.end());
        std::sort(u.begin(), u.end());
        u.erase(std::unique(u.begin(), u.end()), u.end());
        double kl = 0;
        for (int t : u) {
            const double p = std::exp((double) logit(a, t) - a.lse), q = std::exp((double) logit(b, t) - b.lse);
            if (p > 0 && q > 0) kl += p * std::log(p / q);
        }
        kls.push_back(std::max(kl, 0.0));
        int o10 = 0;
        for (int x = 0; x < 10; ++x)
            for (int y = 0; y < 10; ++y) o10 += a.id[x] == b.id[y];
        ov += o10;
    }
    std::vector<double> sk(kls);
    std::sort(sk.begin(), sk.end());
    LgrCmp c;
    c.agree = agree, c.run = run, c.n = n;
    c.kl_mean = std::accumulate(kls.begin(), kls.end(), 0.0) / n, c.kl_median = sk[n / 2];
    c.kl_p99 = sk[std::min(n - 1, (size_t) (0.99 * n))], c.kl_max = sk.back(), c.top10 = ov / n;
    return c;
}
static bool same_bytes(const std::string& a, const std::string& b) {
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    const std::string sa(std::istreambuf_iterator<char>(fa), {}), sb(std::istreambuf_iterator<char>(fb), {});
    return !sa.empty() && sa == sb;
}
static std::string lab_dir() {
    if (const char* d = std::getenv("FNX_LAB_DIR")) return d;
    return "/tmp/fnx-lab-" + std::to_string(getuid());
}

// The exactness bar (README, "Exactness"): llama.cpp's CPU backend against its CUDA one, teacher-forced on the same
// tokens, for code1, edit1 and the picture; for long64, llama.cpp's own q8_0 K/V cache against its f16 one, since
// summation order alone moves long64's KL between 1.8e-3 and 4.3e-3. The Q8_0 model is held to the same bar (its
// references are llama.cpp's CPU backend on Q8_0). A run passes with KL mean <= KL_SLACK x the bar's and top-1 at most
// TOP1_SLACK points under the bar's: sFNX's fp16 ring sums put Q8_0's code1 at 1.10x, while the one precision loss
// caught so far (fast-math decays in the recurrent core) put code1 at 1.44x. The picture (ref/img/sphinx, 200 steps):
// llama.cpp's CPU backend 98.50% / 6.38e-3; sFNX 99.00% / 5.96e-3.
struct Bar {
    const char* prompt;
    double top1_pct, kl_mean, kl_slack;
};
constexpr double TOP1_SLACK = 1.5;
#if FNX_27B
// the 27B's (make FNX_MODEL=27b), on Qwen3.8-27B Q8_0 (docs/verification.md, "The 27B"): the widest of llama.cpp's own
// spreads, each teacher-forced on its CUDA run's tokens (the file the check compares against,
// ref/lgr/llama_cuda_<model>_<prompt>.lgr). Its CPU backend against CUDA (llama_cpu_*: code1 8.95e-5, edit1 1.48e-7,
// the picture 99.50% / 4.69e-4), and its CUDA with the int8 products of quantized activations off, cuBLAS for every
// product (ref/llama_cublas_only.patch, llama_cublas_*: code1 1.25e-4, edit1 1.23e-7, the picture 99.00% / 8.91e-4,
// long64 1.04e-4); long64 its q8_0 K/V against its f16 K/V (2.08e-4), as Flash-Next's. Top-1 the CPU backend's (the
// highest), KL the widest; the slack on top is Flash-Next's, for sFNX's own summation orders
constexpr Bar BARS[] = {
    {"code1", 100.00, 1.25e-4, 1.25},
    {"edit1", 100.00, 1.48e-7, 1.25},
    {"picture", 99.50, 8.91e-4, 1.25},
    {"long64", 99.50, 2.08e-4, 1.0},
};
#elif FNX_35B
// the 35B's (make FNX_MODEL=35b), one set a quant (docs/verification.md, "The 35B"), measured as the 27B's against
// llama.cpp a274a3948, each teacher-forced on its CUDA run's tokens: its CPU backend (llama_cpu_*), its cuBLAS-only
// CUDA (ref/llama_cublas_only_qwen4.patch, llama_cublas_*) and long64's q8_0 K/V. Each prompt's bar is the widest of
// them, top-1 and KL alike: this model's backends part far more than Flash-Next's (code1 16x its KL at UD-Q4_K_XL).
// UD-Q4_K_XL: CPU code1 96.00% / 9.23e-3, edit1 100% / 9.91e-6, the picture 88.50% / 5.57e-2; cuBLAS code1 98.33% /
// 7.85e-3, edit1 100% / 1.77e-5, the picture 88.50% / 5.05e-2, long64 98.00% / 7.96e-3; q8_0 K/V long64 98.50% / 6.06e-3
// Q8_0: CPU code1 96.67% / 9.93e-3, edit1 100% / 9.92e-6, the picture 94.00% / 5.61e-2; cuBLAS code1 96.00% / 1.33e-2, edit1
// 100% / 1.18e-5, the picture 94.50% / 7.72e-2, long64 97.00% / 6.90e-3; q8_0 K/V long64 97.00% / 6.96e-3
// UD-Q6_K_XL: CPU code1 96.67% /
// 9.96e-3, edit1 100% / 6.58e-6, the picture 97.50% / 1.00e-2; cuBLAS code1 96.67% / 1.30e-2, edit1 100% / 2.40e-5, the
// picture 98.50% / 1.41e-2, long64 98.00% / 7.66e-3; q8_0 K/V long64 97.50% / 8.18e-3
struct QuantBars {
    const char* quant;   // the GGUF's name ends "-<quant>" (before the shard suffix)
    Bar bars[4];
};
constexpr QuantBars QUANT_BARS[] = {
    {"UD-Q4_K_XL", {{"code1", 96.00, 9.23e-3, 1.25}, {"edit1", 100.00, 1.77e-5, 1.25}, {"picture", 88.50, 5.57e-2, 1.25},
                    {"long64", 98.00, 7.96e-3, 1.0}}},
    {"Q8_0", {{"code1", 96.00, 1.33e-2, 1.25}, {"edit1", 100.00, 1.18e-5, 1.25}, {"picture", 94.00, 7.72e-2, 1.25},
              {"long64", 97.00, 6.96e-3, 1.0}}},
    {"UD-Q6_K_XL", {{"code1", 96.67, 1.30e-2, 1.25}, {"edit1", 100.00, 2.40e-5, 1.25}, {"picture", 97.50, 1.41e-2, 1.25},
                    {"long64", 97.50, 8.18e-3, 1.0}}},
};
#else
constexpr Bar BARS[] = {
    {"code1", 98.33, 4.85e-4, 1.25},
    {"edit1", 100.00, 4.12e-6, 1.25},
    {"picture", 98.50, 6.38e-3, 1.25},
    {"long64", 97.50, 4.98e-3, 1.0},
};
#endif
// the bars a model's exact run is held to: none (n 0) for a model without documented ones
struct BarSet {
    const Bar* b = nullptr;
    size_t n = 0;
    const Bar* begin() const { return b; }
    const Bar* end() const { return b + n; }
};
static BarSet bars_for(const std::string& stem) {
#if FNX_35B
    for (const QuantBars& q : QUANT_BARS) {
        const std::string tail = std::string("-") + q.quant;
        if (stem.size() > tail.size() && stem.compare(stem.size() - tail.size(), tail.size(), tail) == 0) return {q.bars, 4};
    }
    return {};
#else
    (void) stem;
    return {BARS, sizeof BARS / sizeof BARS[0]};
#endif
}
// empty when c is within prompt's bar, else what is outside it
static std::string breach(const BarSet& bars, const std::string& prompt, const LgrCmp& c) {
    for (const Bar& b : bars) {
        if (prompt != b.prompt) continue;
        std::string why;
        char buf[160];
        if (c.kl_mean > b.kl_mean * b.kl_slack) {
            std::snprintf(buf, sizeof buf, "KL mean %.2e over %.2e (%.2fx the bar's %.2e)", c.kl_mean, b.kl_mean * b.kl_slack, b.kl_slack, b.kl_mean);
            why = buf;
        }
        if (c.top1_pct() < b.top1_pct - TOP1_SLACK) {
            std::snprintf(buf, sizeof buf, "top-1 %.2f%% under %.2f%% (the bar's %.2f%% less %.1f)", c.top1_pct(), b.top1_pct - TOP1_SLACK,
                          b.top1_pct, TOP1_SLACK);
            why += (why.empty() ? "" : "; ") + std::string(buf);
        }
        return why;
    }
    return "no bar for " + prompt;
}

// What made a run's logits, for the base's identity record (LAB/MODEL-base.id): the model file, the engine code that
// ran (the library or binary holding this function, as loaded: a library rebuilt but not reloaded is still the old
// one), the source tree's revision, and the FNX_ settings. A base is only compared against runs of the same model
// file; the rest is shown so a difference can be traced to its build.
static std::string file_line(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return path + " (cannot stat)";
    char buf[96];
    std::snprintf(buf, sizeof buf, " %lld bytes, modified %lld", (long long) st.st_size, (long long) st.st_mtime);
    return path + buf;
}
static std::string loaded_code() {
    Dl_info di;
    if (!dladdr((void*) &file_line, &di) || !di.dli_fname) return "unknown (dladdr failed)";
    char real[PATH_MAX];
    const std::string path = realpath(di.dli_fname, real) ? real : di.dli_fname;
    // the mapping's inode from /proc/self/maps: the file now at that path may be a newer build
    const auto addr = (uintptr_t) di.dli_fbase;
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);) {
        uintptr_t lo = 0, hi = 0;
        unsigned long long ino = 0;
        char perms[8], dev[16];
        long long off = 0;
        if (std::sscanf(line.c_str(), "%" SCNxPTR "-%" SCNxPTR " %7s %llx %15s %llu", &lo, &hi, perms, &off, dev, &ino) != 6) continue;
        if (addr < lo || addr >= hi) continue;
        struct stat st;
        const bool same = stat(path.c_str(), &st) == 0 && (unsigned long long) st.st_ino == ino;
        return same ? file_line(path) : path + " (inode " + std::to_string(ino) + ", replaced on disk since it was loaded)";
    }
    return file_line(path);
}
// what the logits depend on besides the model and the code's sums: the card count it was built for, decode's ring and
// rope scaling (named only when on, so an unscaled build's line is the one its bases recorded)
static std::string build_line(int ncard, bool f32, double rope_scale = 0.0) {
    std::string l = "build ncard " + std::to_string(ncard) + " ring " + (f32 ? "fp32" : "fp16-pairs");
    if (rope_scale) {
        char s[64];
        std::snprintf(s, sizeof s, " rope yarn x%.9g", rope_scale);
        l += s;
        if (const char* o = std::getenv("FNX_YARN_ORIG_CTX")) l += std::string(" orig ") + o;
    }
    return l;
}
static std::string run_identity(const char* model) {
    std::string id;
    char real[PATH_MAX];
    id += "model " + file_line(realpath(model, real) ? real : model) + "\n";
    id += "code " + loaded_code() + "\n";
    std::string rev;
    if (std::FILE* p = popen("git -C '" FNX_DIR "' describe --always --dirty --abbrev=12 2>&1", "r")) {
        char buf[256];
        while (std::fgets(buf, sizeof buf, p)) rev += buf;
        if (pclose(p) != 0) rev = "unknown (git: " + rev + ")";
    }
    while (!rev.empty() && (rev.back() == '\n' || rev.back() == ' ')) rev.pop_back();
    id += "tree " FNX_DIR " " + rev + "\n";
    id += build_line(fnx::NCARD, fnx::ring_f32(), fnx::rope_scale()) + "\n";
    std::vector<std::string> env;
    for (char** e = environ; *e; ++e)
        if (!std::strncmp(*e, "FNX_", 4)) env.emplace_back(*e);
    std::sort(env.begin(), env.end());
    id += "env";
    for (const std::string& e : env) id += " " + e;
    return id + "\n";
}
// the line of an identity record that starts with key + " "
static std::string id_line(const std::string& id, const std::string& key) {
    std::istringstream in(id);
    for (std::string l; std::getline(in, l);)
        if (l.compare(0, key.size() + 1, key + " ") == 0) return l;
    return "";
}
static void sync_cards() {
    for (int c = 0; c < fnx::NCARD; ++c) {
        if (cudaSetDevice(c) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error(std::string("sync_cards: ") + cudaGetErrorString(cudaGetLastError()));
    }
}
static int env_ctx(int need) {
    const char* c = std::getenv("FNX_MAX_CTX");
    return std::max(c ? std::atoi(c) : 0, need);
}
static int lab_check(fnx::Model& m, int argc, char** argv) {
    const std::string mode = argv[2];
    const char* long64 = "ref/long64.bin";
    const std::vector<int> toks = ref_tokens(long64);
    if (mode == "read") {
        if (argc < 4) { std::fprintf(stderr, "read needs N [N...]\n"); return 2; }
        for (int i = 3; i < argc; ++i) {
            const int n = std::atoi(argv[i]);
            if (n < 1 || n > (int) toks.size()) { std::fprintf(stderr, "read: N in 1..%zu\n", toks.size()); return 2; }
            const auto te = std::chrono::steady_clock::now();
            fnx::Engine e(m, env_ctx(n + 1024), 1);
            sync_cards();
            const auto tg = std::chrono::steady_clock::now();
            e.warm_graphs();
            sync_cards();
            const auto t0 = std::chrono::steady_clock::now();
            e.prefill(std::vector<int>(toks.begin(), toks.begin() + n));
            sync_cards();
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("read %d tokens: %.0f ms, %.0f tok/s (engine made in %.1f s, its graphs warmed in %.1f s)\n", n, s * 1000, n / s,
                        std::chrono::duration<double>(tg - te).count(), std::chrono::duration<double>(t0 - tg).count());
        }
        return 0;
    }
    if (mode == "decode") {
        // one request alone as prod decodes it (Session: MTP drafts up to K=6 (their count follows acceptance), lookup drafts up to 15, prod's draft layer files),
        // on an engine made like prod's (262,144 positions, 6 lanes): the code edit (ends at 636 tokens) and new code (N
        // tokens, default 1,024), greedy, each once to warm up, then timed; then prose reasoning in the style of thinking
        // (N tokens) sampled as prod samples (serve/sfnx.json), since thinking is decoded so: seeds 1-5 summed. SAMPLES:
        // which of edit1, code1, prose2 to run (comma separated, default all), or code1s: new code sampled as prose2 is
        const int n = argc > 3 ? std::atoi(argv[3]) : 1024, K = argc > 4 ? std::atoi(argv[4]) : 6, LK = argc > 5 ? std::atoi(argv[5]) : 15;
        if (n < 1) { std::fprintf(stderr, "decode [N]: N >= 1\n"); return 2; }
        const std::string samples = argc > 6 ? argv[6] : "edit1,code1,prose2";
        auto wanted = [&](const std::string& name) { return ("," + samples + ",").find("," + name + ",") != std::string::npos; };
        for (size_t a = 0, b; a <= samples.size(); a = b + 1) {
            b = samples.find(',', a);
            if (b == std::string::npos) b = samples.size();
            const std::string one = samples.substr(a, b - a);
            if (one != "edit1" && one != "code1" && one != "prose2" && one != "code1s") {
                std::fprintf(stderr, "decode SAMPLES: edit1, code1, prose2, code1s (comma separated), not '%s'\n", one.c_str());
                return 2;
            }
        }
        const fnx::Mtp mtp(m, MTP_RT, FNX_DIR "/data/draft_vocab_en.bin");
        fnx::Engine e(m, env_ctx(262144), 6);
        e.mtp_attach(mtp);
        const std::vector<int> eos{248044, 248046};
        fnx::Sampling greedy, served;
        served.temperature = 0.6f, served.top_p = 0.95f, served.pen_present = 1.0f;
        auto run_one = [&](const std::vector<int>& prompt, const fnx::Sampling& smp) {
            e.reset();
            fnx::Session s(e, K, LK, eos);
            fnx::GenStats st;
            s.read(prompt, st);
            s.generate(n, smp, [](int) {}, nullptr, st);
            return st;
        };
        auto report = [](const std::string& p, const fnx::GenStats& st) {
            std::printf("decode %s: %d tokens in %.0f ms, %.1f tok/s, %.2f tokens a round, %.2f ms a round (%d rounds, %d with lookup drafts; drafts %ld of %ld)\n",
                        p.c_str(), st.generated, st.decode_ms, st.generated * 1000.0 / st.decode_ms, (double) st.generated / st.rounds,
                        st.decode_ms / st.rounds, st.rounds, st.lookup_rounds, st.drafts_accepted, st.drafts_offered);
            std::printf("  a round: verify %.2f ms (GPU %.2f, launch %.2f), drafts %.2f ms in %.1f calls (GPU %.2f), commit %.2f, "
                        "the session's own %.2f\n",
                        st.verify_ms / st.rounds, st.verify_gpu_ms / st.rounds, st.launch_ms / st.rounds, st.draft_ms / st.rounds,
                        (double) st.draft_calls / st.rounds, st.draft_gpu_ms / st.rounds, st.commit_ms / st.rounds,
                        (st.decode_ms - st.verify_ms - st.draft_ms - st.commit_ms) / st.rounds);
        };
        bool warm = false;
        for (const char* p : {"edit1", "code1"}) {
            if (!wanted(p)) continue;
            const std::vector<int> prompt = ref_tokens((std::string("ref/") + p + ".bin").c_str());
            run_one(prompt, greedy);
            warm = true;
            report(p, run_one(prompt, greedy));
        }
        for (const char* p : {"prose2", "code1s"}) {
            if (!wanted(p)) continue;
            const std::string file = std::string(p) == "code1s" ? "code1" : p;
            const std::vector<int> prompt = ref_tokens(("ref/" + file + ".bin").c_str());
            if (!warm) {   // the graphs and the first request's costs, out of the timed runs
                fnx::Sampling w = served;
                w.seed = 0;
                fnx::Session s(e, K, LK, eos);
                fnx::GenStats st;
                e.reset();
                s.read(prompt, st);
                s.generate(64, w, [](int) {}, nullptr, st);
                warm = true;
            }
            fnx::GenStats sum;
            for (uint64_t seed = 1; seed <= 5; ++seed) {
                served.seed = seed;
                const fnx::GenStats st = run_one(prompt, served);
                sum.generated += st.generated, sum.decode_ms += st.decode_ms, sum.rounds += st.rounds, sum.lookup_rounds += st.lookup_rounds;
                sum.drafts_accepted += st.drafts_accepted, sum.drafts_offered += st.drafts_offered;
                sum.verify_ms += st.verify_ms, sum.verify_gpu_ms += st.verify_gpu_ms, sum.launch_ms += st.launch_ms;
                sum.draft_ms += st.draft_ms, sum.draft_gpu_ms += st.draft_gpu_ms, sum.commit_ms += st.commit_ms, sum.draft_calls += st.draft_calls;
            }
            report(std::string(p) + " (served sampling, seeds 1-5)", sum);
        }
        return 0;
    }
    if (mode == "cache2") {
        // the conversation cache where a prompt shares much with what a lane holds (prompts made from long64's tokens,
        // message boundaries where a chat template puts them):
        //   A. X and Y share a 9k system prompt (75% of each) and alternate on one lane: X's next turn reuses all of X
        //      (Y's read parks X, though it shares more than half)
        //   B. a 17k system prompt changed at token 16,000: the prompt reuses 12,288 (the first message's last checkpoint
        //      before the change) instead of nothing
        // each cached read against the same prompt read from scratch as cache_test compares them: the first token's top-64
        // (KL(fresh || cached), at most 1.5e-3, the worst measured, and the same top-1), then 16 greedy tokens a row at a
        // time (printed, not judged: they may part at a near-tie); exit 1 when a reuse is not what the cache promises or a
        // first token is off
        constexpr int TURN = 248045, SYS = 8678, USER = 872;
        std::vector<int> fill;
        for (int t : toks)
            if (t != TURN && t != 248044 && t != 248046) fill.push_back(t);
        auto span = [&](size_t a, size_t n) {
            if (a + n > fill.size()) throw std::runtime_error("cache2: long64 too short");
            return std::vector<int>(fill.begin() + (long) a, fill.begin() + (long) (a + n));
        };
        auto cat = [](std::vector<int> a, const std::vector<int>& b) {
            a.insert(a.end(), b.begin(), b.end());
            return a;
        };
        auto msg = [&](int role, const std::vector<int>& body) { return cat({TURN, role}, body); };
        const fnx::Mtp mtp(m, MTP_RT, FNX_DIR "/data/draft_vocab_en.bin");
        fnx::Engine e(m, env_ctx(65536), 1);
        e.mtp_attach(mtp);
        const std::vector<int> eos{248044, 248046};
        int fails = 0;
        struct Res {
            std::vector<std::pair<float, int>> top;
            std::vector<int> gen;
        };
        // the prompt read, then its last token's window (top-64) and greedy tokens one row a window
        auto first16 = [&](fnx::Session& s, const std::vector<int>& p, int& reused) {
            fnx::GenStats st;
            s.read(p, st);
            reused = st.reused;
            Res r;
            std::vector<int> o = e.verify({p.back()});
            r.top = e.top_tokens(1, {})[0];
            e.commit(1);
            r.gen.push_back(o[0]);
            while (r.gen.size() < 16) {
                o = e.verify({r.gen.back()});
                e.commit(1);
                r.gen.push_back(o[0]);
            }
            return r;
        };
        auto fresh16 = [&](const std::vector<int>& p) {
            e.reset();
            fnx::Session f(e, 6, 15, eos, TURN, 0, 0);
            int r = 0;
            return first16(f, p, r);
        };
        auto judge = [&](const char* name, int reused, int want, const Res& got, const Res& ref) {
            auto lse = [](const std::vector<std::pair<float, int>>& t) {
                double mx = t[0].first, s = 0;
                for (const auto& x : t) s += std::exp(x.first - mx);
                return mx + std::log(s);
            };
            const double la = lse(got.top), lb = lse(ref.top);
            double kl = 0;
            for (const auto& x : ref.top) {
                double qa = got.top.back().first;
                for (const auto& y : got.top)
                    if (y.second == x.second) qa = y.first;
                kl += std::exp(x.first - lb) * ((x.first - lb) - (qa - la));
            }
            int same = 0;
            while (same < 16 && got.gen[(size_t) same] == ref.gen[(size_t) same]) ++same;
            const bool top1 = got.top[0].second == ref.top[0].second, ok = reused == want && top1 && kl <= 1.5e-3;
            std::printf("cache2 %s: reused %d (want %d), first token KL %.2e, top-1 %s, %d of 16 greedy tokens as from scratch: %s\n", name,
                        reused, want, kl, top1 ? "the same" : "DIFFERENT", same, ok ? "ok" : "FAIL");
            if (!ok) ++fails;
        };
        {   // A
            e.reset();
            fnx::Session s(e, 6, 15, eos, TURN, (size_t) 32 << 30, 0);
            const std::vector<int> sys = msg(SYS, span(0, 9000));
            const std::vector<int> X = cat(sys, msg(USER, span(20000, 3000))), Y = cat(sys, msg(USER, span(30000, 3000)));
            int r = 0;
            first16(s, X, r);
            const std::vector<int> hx = e.lane_history(0);   // X as the lane holds it: its prompt and the reply kept
            first16(s, Y, r);
            const std::vector<int> X2 = cat(hx, msg(USER, span(40000, 500)));
            int reused = 0;
            const Res got = first16(s, X2, reused);
            judge("A (X's next turn after Y on its lane)", reused, (int) hx.size(), got, fresh16(X2));
        }
        {   // B
            e.reset();
            fnx::Session s(e, 6, 15, eos, TURN, (size_t) 32 << 30, 0);
            const std::vector<int> sys1 = msg(SYS, span(0, 17000));
            std::vector<int> sys2 = sys1;
            sys2[16000] = sys2[16000] == fill[1] ? fill[2] : fill[1];
            const std::vector<int> P1 = cat(sys1, msg(USER, span(20000, 2000))), P2 = cat(sys2, msg(USER, span(20000, 2000)));
            int r = 0;
            first16(s, P1, r);
            first16(s, msg(USER, span(30000, 3000)), r);   // another conversation: P1 parked
            int reused = 0;
            const Res got = first16(s, P2, reused);
            judge("B (the system prompt changed at 16,000)", reused, 12288, got, fresh16(P2));
        }
        return fails ? 1 : 0;
    }
    if (mode == "bdecode") {
        // LANES requests decoding together through batched windows with drafts (FNX_BATCH_DRAFTS lookup or 1; the drafts
        // a lane: the plan's, or FNX_BATCH_FIXED), prod's sampling, seeds fixed: lanes take PROMPTS in turn (comma
        // separated ref/ names, default prose2,code1), N tokens each (default 512); each lane's prompt read first, then
        // windows until every lane is done. One warm-up run
        const int nl = argc > 3 ? std::atoi(argv[3]) : 2, n = argc > 4 ? std::atoi(argv[4]) : 512;
        if (nl < 1 || nl > 6 || n < 1) { std::fprintf(stderr, "bdecode [LANES 1..6] [N >= 1] [PROMPTS]\n"); return 2; }
        const std::string names = argc > 5 ? argv[5] : "prose2,code1";
        if (fnx::batch_drafts() == fnx::BatchDrafts::off) { std::fprintf(stderr, "bdecode: set FNX_BATCH_DRAFTS (lookup or 1)\n"); return 2; }
        const fnx::Mtp mtp(m, MTP_RT, FNX_DIR "/data/draft_vocab_en.bin");
        fnx::Engine e(m, env_ctx(262144), 6);
        e.mtp_attach(mtp);
        const std::vector<int> eos{248044, 248046};
        std::vector<int> lanes{0};
        while ((int) lanes.size() < nl) lanes.push_back(e.add_lane());
        std::vector<std::vector<int>> prompts;
        for (size_t a = 0, b; a <= names.size(); a = b + 1) {
            b = names.find(',', a);
            if (b == std::string::npos) b = names.size();
            prompts.push_back(ref_tokens(("ref/" + names.substr(a, b - a) + ".bin").c_str()));
        }
        fnx::Sampling s;
        s.temperature = 0.6f, s.top_p = 0.95f, s.pen_present = 1.0f;
        fnx::BatchDecoder dec(e, 6, 15, eos, fnx::batch_drafts());
        const int seed0 = (int) fnx::env_int("FNX_BDECODE_SEED", 1000);   // lane r's sampling seed: seed0 + r
        for (int run = 0; run < 2; ++run) {
            std::vector<fnx::BatchLane> bl((size_t) nl);
            for (int r = 0; r < nl; ++r) {
                e.use_lane(lanes[(size_t) r]);
                e.reset();
                fnx::Session sess(e, 6, 15, eos, 248045, 0, lanes[(size_t) r]);
                fnx::GenStats st;
                const std::vector<int>& p = prompts[(size_t) r % prompts.size()];
                sess.read(p, st);
                bl[(size_t) r].start(lanes[(size_t) r], s, std::mt19937_64(seed0 + r), p);
            }
            std::vector<int> got((size_t) nl, 0);
            std::vector<bool> ended((size_t) nl, false);
            int windows = 0, rows = 0, full = 0, full_rows = 0;
            long lane_windows = 0, full_tokens = 0;   // the windows each lane was in, summed; the tokens of windows with every lane
            double ms = 0, verify_ms = 0, full_ms = 0, full_verify = 0, full_draft = 0, full_capture = 0;
            long full_calls = 0, full_captures = 0;
            for (;;) {
                std::vector<fnx::BatchLane*> ls;
                std::vector<int> idx, limit;
                for (int r = 0; r < nl; ++r)
                    if (!ended[(size_t) r] && got[(size_t) r] < n) {
                        ls.push_back(&bl[(size_t) r]);
                        idx.push_back(r);
                        limit.push_back(n - got[(size_t) r]);
                    }
                if (ls.empty()) break;
                fnx::BatchDecoder::fit(ls);
                long emitted = 0;
                const auto out = dec.window(ls, limit, [&](int i, int) { ++got[(size_t) idx[(size_t) i]], ++emitted; });
                ms += dec.last_ms;
                verify_ms += dec.last_verify_ms;
                ++windows;
                rows += dec.last_rows;
                lane_windows += (long) ls.size();
                if ((int) ls.size() == nl) {
                    ++full, full_rows += dec.last_rows, full_tokens += emitted, full_ms += dec.last_ms;
                    full_verify += dec.last_verify_ms, full_draft += dec.last_draft_ms, full_calls += dec.last_calls;
                    if (e.last_capture_ms > 0) ++full_captures, full_capture += e.last_capture_ms;
                }
                for (size_t i = 0; i < out.size(); ++i)
                    if (out[i].eos) ended[(size_t) idx[i]] = true;
            }
            if (run == 0) continue;
            long tokens = 0, offered = 0, accepted = 0;
            for (int r = 0; r < nl; ++r) tokens += got[(size_t) r], offered += bl[(size_t) r].offered, accepted += bl[(size_t) r].accepted;
            std::printf("bdecode %d lanes: every lane in: %.1f tok/s, %.2f rows and %.2f ms a window (%d windows); overall %ld tokens, "
                        "%.1f tok/s, %d windows, %.2f ms a window (verify %.2f), %.2f tokens a lane a window, drafts %ld of %ld\n",
                        nl, full ? full_tokens * 1000.0 / full_ms : 0.0, full ? (double) full_rows / full : 0.0, full ? full_ms / full : 0.0,
                        full, tokens, tokens * 1000.0 / ms, windows, ms / windows, verify_ms / windows, (double) tokens / lane_windows,
                        accepted, offered);
            if (full)
                std::printf("bdecode %d lanes: every lane in, a window: verify %.2f ms, drafting %.2f ms (%.2f draft-layer calls), the "
                            "rest %.2f ms; graph captures in %ld of %d windows, %.2f ms each\n",
                            nl, full_verify / full, full_draft / full, (double) full_calls / full, (full_ms - full_verify - full_draft) / full,
                            full_captures, full, full_captures ? full_capture / full_captures : 0.0);
        }
        return 0;
    }
    if (mode == "compare") {   // two .lgr files (ref/lgrcmp.py's measures), the first as the reference
        if (argc < 5) { std::fprintf(stderr, "compare REF.lgr OTHER.lgr\n"); return 2; }
        Lgr a, b;
        if (!load_lgr(argv[3], a) || !load_lgr(argv[4], b)) { std::fprintf(stderr, "compare: cannot open both files\n"); return 1; }
        std::printf("%s vs %s: %s\n", argv[3], argv[4], lgr_compare(a, b).str().c_str());
        return 0;
    }
    if (mode == "batch") {
        // tools/batch_check.sh's lanes: two long prompts (past 2,048 positions, so the QSA selection runs) and a short one
        const int gen = argc > 3 ? std::atoi(argv[3]) : 64;
        if (gen < 1) { std::fprintf(stderr, "batch [GEN]: GEN >= 1\n"); return 2; }
        const fnx::Mtp mtp(m, MTP_RT, "data/draft_vocab_en.bin");
        fnx::Engine e(m, env_ctx(100000));
        return batch_check(m, e, mtp, gen,
                           {ref_tokens("ref/long2.bin"), ref_tokens("ref/code1.bin"), ref_tokens("ref/long2.bin")});
    }
    // exact: the model's llama.cpp reference (FNX_EXACT_REF for long64, else by the model's name: Q4's from llama.cpp
    // CUDA, Q8_0's from its CPU backend (tools/q8_exact.sh; code1 and edit1 only), any other model's
    // ref/lgr/llama_cuda_<model>_<prompt>.lgr, which has no bar), held to the bar above, and its own base
    std::string stem = argv[1];
    stem = stem.substr(stem.rfind('/') + 1);
    if (const size_t s = stem.find("-00001-of-"); s != std::string::npos) stem = stem.substr(0, s);
    else if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) stem.resize(stem.size() - 5);
    // the prompts: long64 (62,794 tokens: long-context drift, where any summation reorder moves KL by ~2e-3), the
    // README's code1 and edit1 (61 and 686 tokens: little room for chaos, so a real error shows plainly) and its
    // picture (ref/img/sphinx: the logo, the encoder's rows from sphinx.sve; llama.cpp's reference made on Q4
    // only). code1 and edit1 also run in windows of 1, 2, 3, 11 and 16 rows, which must give the 5-row windows' logits
    // byte for byte: decode verifies windows of 1..MAXT rows, so a kernel whose sums depend on the row count (or one
    // that takes another path for small windows, as FNX_HC1) would move served output while every 5-row check passed.
#if FNX_27B || FNX_35B   // the 27B's and the 35B's references are their own, named by the model (Flash-Next's Q4 and Q8 files are not theirs)
    const bool q4 = false, q8 = false;
    const std::string pic_stem = "ref/img/sphinx_" + stem;
#else
    const bool q4 = stem.find("UD-Q4_K_XL") != std::string::npos, q8 = stem.find("Q8_0") != std::string::npos;
#endif
    const BarSet bars = bars_for(stem);
    const std::string name = argc > 3 ? argv[3] : "try", dir = lab_dir();
    const bool base_run = name == "base";
    // a base is written only from a run within the bar: its files go to MODEL-base-new*.lgr first and replace the
    // base (with its identity record) only when every prompt passed
    const std::string id_path = dir + "/" + stem + "-base.id", out_name = base_run ? "base-new" : name;
    const std::string me = run_identity(argv[1]);
    std::string base_id;
    {
        std::ifstream f(id_path);
        base_id.assign(std::istreambuf_iterator<char>(f), {});
    }
    // a base made by another build (card count, ring) is neither compared with nor written over: its logits differ in
    // their last bits by design, and a base written over would be lost to the build that owns it. A record from before
    // build lines is three cards', its ring as its env set it
    if (!base_id.empty()) {
        std::string theirs = id_line(base_id, "build");
        if (theirs.empty()) theirs = build_line(3, id_line(base_id, "env").find(" FNX_RING_F32=1") != std::string::npos);
        if (theirs != id_line(me, "build")) {
            const char* rs = std::getenv("FNX_ROPE_SCALE");
            std::printf("exact: the base in %s is another build's (%s; this one: %s): give this build a lab directory of its own, "
                        "FNX_LAB_DIR=/tmp/fnx-lab-%u-%dcard%s%s\n",
                        dir.c_str(), theirs.c_str(), id_line(me, "build").c_str(), (unsigned) getuid(), fnx::NCARD, rs ? "-yarn" : "",
                        rs ? rs : "");
            return 1;
        }
    }
    if (!base_run) {
        if (base_id.empty())
            std::printf("exact: no base identity %s (a base from before identity records, or none): make one with `exact base`\n",
                        id_path.c_str());
        else if (id_line(base_id, "model") != id_line(me, "model"))
            std::printf("exact: the base was made from another model file:\n  base: %s\n  now:  %s\n  make a new one with `exact base`\n",
                        id_line(base_id, "model").c_str(), id_line(me, "model").c_str());
        else {
            std::printf("exact: base from %s\n               %s\n", id_line(base_id, "tree").c_str(), id_line(base_id, "code").c_str());
            if (id_line(base_id, "env") != id_line(me, "env"))
                std::printf("  (other settings: base %s; now %s)\n", id_line(base_id, "env").c_str(), id_line(me, "env").c_str());
        }
    }
    const bool base_usable = !base_id.empty() && id_line(base_id, "model") == id_line(me, "model");
    int rc = 0;
    std::vector<std::pair<std::string, std::string>> made;   // a base run's files: candidate, base
    std::string verdicts;
    auto fail = [&](const std::string& what) {
        std::printf("  FAIL: %s\n", what.c_str());
        rc = 1;
    };
    for (const char* p : {"long64", "code1", "edit1", "picture"}) {
        const bool pic = std::string(p) == "picture", long64 = std::string(p) == "long64";
#if !FNX_27B && !FNX_35B   // the 27B and the 35B have their own picture reference
        if (pic && !q4) {
            std::printf("exact %s picture: not run (llama.cpp's picture reference is Q4's only)\n", name.c_str());
            continue;
        }
#endif
        if (long64 && q8 && !std::getenv("FNX_EXACT_REF")) {
            std::printf("exact %s long64: not run (no llama.cpp reference on Q8_0 at 62k; FNX_EXACT_REF=FILE.lgr gives one)\n",
                        name.c_str());
            continue;
        }
#if FNX_27B || FNX_35B
        const std::string prompt = pic ? pic_stem + ".bin" : std::string("ref/") + p + ".bin",
#else
        const std::string prompt = pic ? "ref/img/sphinx.bin" : std::string("ref/") + p + ".bin",
#endif
                          tag = long64 ? "" : std::string("-") + p;
        // a scaled build is held to llama.cpp run with the same scaling (ref/fnx_logref and ref/img_logref read the same
        // settings), else the comparison measures the rope change itself; the file names the scale, the trained length
        // it scales from when set, and the model unless it is Q4's
        const double scale = fnx::rope_scale();
        std::string scaled_env, yarn_tag;
        if (scale) {
            char s[64];
            std::snprintf(s, sizeof s, "%.9g", scale);
            scaled_env = std::string("FNX_ROPE_SCALE=") + s + " ";
            yarn_tag = std::string("llama_yarn_") + s;
            if (const char* oc = std::getenv("FNX_YARN_ORIG_CTX")) {
                scaled_env += std::string("FNX_YARN_ORIG_CTX=") + oc + " ";
                yarn_tag += std::string("_orig") + oc;
            }
            if (!q4) yarn_tag += "_" + stem;
        }
        std::string llama_s = long64 && std::getenv("FNX_EXACT_REF") ? std::getenv("FNX_EXACT_REF")
                              : scale                                ? "ref/lgr/" + yarn_tag + "_" + p + ".lgr"
#if FNX_27B || FNX_35B
                              : pic                                  ? pic_stem + ".lgr"
#else
                              : pic                                  ? "ref/img/sphinx.lgr"
#endif
                              : q4                                   ? "ref/lgr/llama_cuda_" + std::string(p) + ".lgr"
                              : q8                                   ? "ref/lgr/llama_cpu_q8w_" + std::string(p) + ".lgr"
                                                                     : "ref/lgr/llama_cuda_" + stem + "_" + p + ".lgr";
        if (std::FILE* f = std::fopen(llama_s.c_str(), "rb")) std::fclose(f);
        else {
            if (pic)
                std::fprintf(stderr, "exact: no llama.cpp reference %s for %s; make it with\n  %sref/img_logref %s MMPROJ.gguf "
                             "ref/img/sphinx.png 'What does this picture show? Answer in two sentences.' 200 %s\n",
                             llama_s.c_str(), stem.c_str(), scaled_env.c_str(), argv[1],
#if FNX_27B || FNX_35B
                             scale ? llama_s.substr(0, llama_s.size() - 4).c_str() : pic_stem.c_str());
#else
                             scale ? llama_s.substr(0, llama_s.size() - 4).c_str() : "ref/img/sphinx");
#endif
            else
                std::fprintf(stderr, "exact: no llama.cpp reference %s for %s; make it with\n  %sref/fnx_logref %s %s %d %s\n",
                             llama_s.c_str(), stem.c_str(), scaled_env.c_str(), argv[1], prompt.c_str(), long64 ? 200 : 300,
                             llama_s.c_str());
            std::printf("exact %s %s: FAIL: no llama.cpp reference %s\n", name.c_str(), p, llama_s.c_str());
            rc = 1;
            continue;
        }
        const int n_prompt = (int) ref_tokens(prompt.c_str()).size();
        // the logits of the prompt and the reference's steps in windows of T rows, on a fresh engine
        auto logits = [&](int T, const std::string& out) {
            fnx::Engine e(m, env_ctx(n_prompt + 1024), 1);
#if FNX_27B || FNX_35B
            if (pic) setenv("FNX_IMAGES", (pic_stem + ".sve").c_str(), 1);
#else
            if (pic) setenv("FNX_IMAGES", "ref/img/sphinx.sve", 1);
#endif
            const int r = run_logits(m, e, prompt.c_str(), llama_s.c_str(), T, out.c_str(), true);
            if (pic) unsetenv("FNX_IMAGES");
            return r;
        };
        const std::string out = dir + "/" + stem + "-" + out_name + tag + ".lgr", base = dir + "/" + stem + "-base" + tag + ".lgr";
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (const int r = logits(5, out)) return r;
            std::printf("exact %s %s: logits in %.0f s to %s\n", name.c_str(), p,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), out.c_str());
        }
        Lgr ref, mine;
        load_lgr(llama_s, ref);
        load_lgr(out, mine);
        const LgrCmp vs_llama = lgr_compare(ref, mine);
        std::printf("  vs llama.cpp %s: %s\n", q8 ? "CPU" : "CUDA", vs_llama.str().c_str());
        if (!std::isfinite(vs_llama.kl_mean)) fail("KL is not a number: one side's logits are broken");
#if FNX_35B   // its bars are per quant: one without its own is not judged by another's
        else if (!bars.n) fail("no documented bar for " + stem + " (the 35B's are per quant, QUANT_BARS): the numbers above are not judged");
#elif !FNX_27B
        else if (!q4 && !q8) fail("no documented bar for " + stem + ": the numbers above are not judged");
#endif
        else if (scale) {
            // YaRN moves the model's own outputs (docs/verification.md, "Rope scaling"), and llama.cpp's backends part
            // differently under it, so the bar is not held here: only a port that is plainly broken fails, at 10x the
            // bar's KL or 5 points of top-1 under it. The byte-for-byte base comparison below still judges
            std::printf("  scaled: measured against a scaled llama.cpp, not held to the bar\n");
            for (const Bar& b : bars)
                if (p == std::string(b.prompt) && (vs_llama.kl_mean > 10 * b.kl_mean || vs_llama.top1_pct() < b.top1_pct - 5))
                    fail("far outside the bar for a scaled build (10x its KL or 5 points of top-1): a broken port, not YaRN's shift");
        } else if (const std::string why = breach(bars, p, vs_llama); !why.empty()) fail("outside the exactness bar: " + why);
        verdicts += std::string("llama.cpp ") + p + " " + vs_llama.str() + "\n";
        if (std::string(p) == "code1" || std::string(p) == "edit1")
            for (int T : {1, 2, 3, 11, 16}) {
                const std::string rows_out = dir + "/" + stem + "-" + out_name + tag + "-rows" + std::to_string(T) + ".lgr";
                if (const int r = logits(T, rows_out)) return r;
                if (same_bytes(out, rows_out)) std::printf("  windows of %d: the 5-row windows' logits byte for byte\n", T);
                else {
                    Lgr rows;
                    load_lgr(rows_out, rows);
                    fail("windows of " + std::to_string(T) + " give other logits than windows of 5: " + lgr_compare(mine, rows).str());
                }
            }
        if (base_run) {
            made.emplace_back(out, base);
            continue;
        }
        Lgr b;
        if (!base_usable) fail("no base to compare with (see above)");
        else if (!load_lgr(base, b)) fail("no " + base + " (exact base writes it)");
        else if (same_bytes(base, out)) std::printf("  vs base: byte for byte identical\n");
        else fail("vs base: DIFFERENT: " + lgr_compare(b, mine).str());
    }
    if (base_run) {
        if (rc != 0 || made.empty()) {
            std::printf("exact base: NOT written (%s); the base stays as it was, this run's files are %s/%s-base-new*.lgr\n",
                        made.empty() ? "nothing ran" : "a check failed", dir.c_str(), stem.c_str());
            return 1;
        }
        // the old identity goes first: a base half replaced has no identity, and runs refuse to compare with it
        if (std::remove(id_path.c_str()) != 0 && errno != ENOENT) throw std::runtime_error("exact base: cannot remove " + id_path);
        for (const auto& [cand, base] : made)
            if (std::rename(cand.c_str(), base.c_str()) != 0) throw std::runtime_error("exact base: cannot move " + cand + " to " + base);
        const std::string tmp = id_path + ".new";
        std::FILE* f = std::fopen(tmp.c_str(), "w");
        if (!f) throw std::runtime_error("exact base: cannot write " + tmp);
        const std::string rec = me + verdicts;
        const bool ok = std::fwrite(rec.data(), 1, rec.size(), f) == rec.size();
        if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), id_path.c_str()) != 0)
            throw std::runtime_error("exact base: cannot write " + id_path);
        std::printf("exact base: written for %zu prompt(s), identity in %s:\n%s", made.size(), id_path.c_str(), me.c_str());
    }
    return rc;
}

// one command on a loaded model, its arguments as fnx_run takes them (argv[1] the model's path, argv[2] the mode);
// bin/fnx_lab calls it from libfnx_lab.so for each command, around a model it keeps loaded
static bool lab_mode(const std::string& mode) {
    return mode == "exact" || mode == "read" || mode == "batch" || mode == "compare" || mode == "decode" || mode == "bdecode" ||
           mode == "cache2";
}
#if FNX_DS41
static std::optional<fnx::BatchDrafts> ds41_lane_policy(std::string_view draft) {
    if (draft == "none") return fnx::BatchDrafts::off;  // legacy positional DRAFT, which still uses the environment
    if (draft == "lookup") return fnx::BatchDrafts::lookup;
    if (draft == "block") return fnx::BatchDrafts::block;
    return std::nullopt;
}

#ifndef FNX_LAB_LIB
static std::vector<fnx::BatchDrafts> ds41_lane_sequence(std::string_view list) {
    std::vector<fnx::BatchDrafts> policies;
    for (;;) {
        const auto end = list.find(',');
        const auto policy = ds41_lane_policy(list.substr(0, end));
        if (!policy || *policy == fnx::BatchDrafts::off)
            throw std::runtime_error("lanes_decode_sequence: each policy must be lookup or block");
        policies.push_back(*policy);
        if (end == std::string_view::npos) break;
        list.remove_prefix(end + 1);
    }
    if (policies.size() < 2) throw std::runtime_error("lanes_decode_sequence: at least two policies required");
    const auto mode = fnx::batch_drafts();
    if (mode != fnx::BatchDrafts::lookup && mode != fnx::BatchDrafts::block)
        throw std::runtime_error("lanes_decode_sequence: FNX_BATCH_DRAFTS must allow loaded drafts (lookup or block)");
    const char* checkpoint = std::getenv("FNX_DSPARK");
    if (!checkpoint || !*checkpoint) throw std::runtime_error("lanes_decode_sequence: set FNX_DSPARK=GGUF");
    if (fnx::ds41::tier_admit_option())
        throw std::runtime_error("lanes_decode_sequence: set FNX_TIER_ADMIT=0 to freeze expert residency");
    return policies;
}
#endif
#endif

// a known mode with at least its first argument (each mode checks the rest); else the usage on stderr
static bool args_ok(int argc, char** argv) {
    const std::string mode = argc >= 3 ? argv[2] : "";
    const bool plain = mode == "check" || mode == "gen" || mode == "rows" || mode == "bench" || mode == "bench_step" || mode == "mtp" ||
                       mode == "spec" || mode == "logits" || mode == "lanes_greedy" || mode == "prompt" || mode == "lanes_decode" || mode == "ahead" ||
                       mode == "arena" || mode == "stopped" || mode == "park" || mode == "drop" || mode == "modules" || mode == "reads" ||
                       mode == "kld" || mode == "agent" || mode == "whole" || mode == "splits" || mode == "cuts";
#if FNX_NANO || FNX_DS41
    // the lab modes read Flash-Next's prompts, draft vocabulary, stop tokens and references
    if (lab_mode(mode) && mode != "compare") {
        std::fprintf(stderr, "fnx_run: %s is Flash-Next's (its prompts, draft vocabulary, stop tokens and references); a Nano build "
                             "runs check, gen, rows, bench, bench_step, mtp, spec, logits, lanes_greedy, prompt, lanes_decode and compare\n",
                     mode.c_str());
        return false;
    }
#endif
#if FNX_DS41
    if (mode == "lanes_decode" && argc >= 6) {
        const auto draft = ds41_lane_policy(argv[3]);
        if (!draft)
            throw std::runtime_error("ds41 lanes_decode: DRAFT must be none, lookup or block");
        if (*draft == fnx::BatchDrafts::lookup && fnx::batch_drafts() != fnx::BatchDrafts::lookup)
            throw std::runtime_error("ds41 lanes_decode: DRAFT=lookup needs FNX_BATCH_DRAFTS=lookup");
        const char* checkpoint = std::getenv("FNX_DSPARK");
        if (*draft == fnx::BatchDrafts::block && (fnx::batch_drafts() != fnx::BatchDrafts::block || !checkpoint || !*checkpoint))
            throw std::runtime_error("ds41 lanes_decode: DRAFT=block needs FNX_BATCH_DRAFTS=block and FNX_DSPARK=GGUF");
    }
#endif
    if (lab_mode(mode) || (plain && argc >= 4)) return true;
    std::fputs("usage: fnx_run MODEL.gguf MODE ARGS...\n"
               "  check REF.bin OUT.bin [W] | gen REF.bin N | rows REF.bin T N | bench REF.bin T N | bench_step REF.bin L N C [step]\n"
               "  mtp RT_DIR REF.bin N K [VOCAB [LK]] | spec REF.bin GEN.txt K [BAD%] | logits PROMPT.bin CONT.lgr T OUT.lgr\n"
               "  lanes_greedy REF.bin L N | prompt REF.bin N [N...] | lanes_decode DRAFT N RUN [RUN...] | ahead REF.bin C N [SEED]\n"
               "  arena REF.bin N [DRAFT VOCAB] | splits REF.bin ROUNDS LONG DRAFT VOCAB | stopped REF.bin C N | park REF.bin C N DRAFT VOCAB OTHER.bin | drop REF.bin C\n"
               "  modules REF.bin C N | reads REF.bin C R CUT DRAFT VOCAB N [N...] | cuts REF.bin C N TURNS FILE\n"
               "  agent REF.bin C R DRAFT VOCAB N [N...]\n"
#if FNX_DS41 && !defined(FNX_LAB_LIB)
               "  lanes_decode_sequence lookup,block[,lookup...] N RUN (DS41, FNX_DSPARK=GGUF, FNX_TIER_ADMIT=0)\n"
#endif
               "  kld BASE.kld [PIECES [T [OUT.tsv [BOS]]]] | whole TEXT.bin FIRST READS TELL T OUT.tsv\n"
               "  exact [NAME] | read N [N...] | decode [N] [K] [LK] [SAMPLES] | bdecode [LANES] [N] [PROMPTS] | cache2 | batch [GEN] | compare REF.lgr OTHER.lgr\n",
               stderr);
    return false;
}

#if FNX_DS41
static bool lane_phase_timing() {
    const auto value = fnx::env_int("FNX_DS41_PHASE_TIMING", 0);
    if (value != 0 && value != 1) throw std::runtime_error("FNX_DS41_PHASE_TIMING: 0 or 1");
    if (value && !(fnx::ds41::pool_enabled() && fnx::ds41::trace_calls_option())) throw std::runtime_error("FNX_DS41_PHASE_TIMING=1 needs the DS41 CPU pool and FNX_DS41_CPU_TRACE_CALLS=1..4096");
    return value != 0;
}

struct LaneDecodeTelemetry {
    fnx::ds41::PoolPhaseSnapshot begin{}, prefill{};
    fnx::ds41::VerifyTiming verify;
    int groups = 1;

    void report(const fnx::Engine& e, const char* mode, size_t run) const {
        const auto end = e.pool_phase_snapshot();
        std::ostringstream o;
        o.exceptions(std::ios::badbit | std::ios::failbit);
        o.imbue(std::locale::classic());
        o << std::fixed << std::setprecision(3)
          << "ds41_phase_v1 mode=" << mode << " run=" << run << " groups=" << groups << '\n';
        fnx::ds41::write_pool_phase(o, "prefill", begin, prefill);
        fnx::ds41::write_pool_phase(o, "decode", prefill, end);
        using Path = fnx::ds41::VerifyTiming::Path;
        verify.write(o, groups == 1 ? Path::sync : Path::grouped, fnx::nstages());
        o << "ds41_phase_end_v1 mode=" << mode << " run=" << run << '\n';
        const auto report = o.str();
        if (std::fwrite(report.data(), 1, report.size(), stderr) != report.size() || std::fflush(stderr) != 0)
            throw std::runtime_error("ds41 phase timing: report write failed");
    }
};

static void report_pool(fnx::Engine& engine) noexcept {
    try {
        const auto line = engine.tier_line(false);
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ds41 pool stats failed: %s\n", ex.what());
    }
}

struct PoolReport {
    fnx::Engine& engine;
    ~PoolReport() noexcept { report_pool(engine); }
};

static void fence_lane_cards(const fnx::ds41::Plan& plan, const char* what) {
    cudaError_t first = cudaSuccess;
    for (const auto& card : plan.cards) {
        auto status = cudaSetDevice(card.dev);
        if (status == cudaSuccess) status = cudaDeviceSynchronize();
        if (first == cudaSuccess) first = status;
    }
    if (first != cudaSuccess) fnx::cuda_cleanup_fatal(what, first);
}

#endif

// lanes_decode: each run (comma-separated prompt files, ref/NAME.bin for a bare NAME: a lane each) on an engine of its
// own (FNX_REC writes an engine line before each run's calls), its lanes decoding together through batched windows
// with drafts as the lab's bdecode does (Flash-Next's lab command), for any model: the draft layer given (Nano's draft
// GGUF), N tokens a lane (fewer if a lane stops: FNX_BDECODE_EOS=0 decodes through the stop tokens), prod's sampling with
// fixed seeds (FNX_BDECODE_SEED + lane), FNX_BDECODE_K draft-layer drafts at most (default 3) and 15 lookup drafts.
// Each lane's prompt read first (the prompt path), then windows until every lane is done; no warm-up. The context:
// FNX_MAX_CTX, at least the longest prompt and N. Pipeline stages (FNX_STAGES; ds41 WP5): FNX_PIPE_GROUPS=G lane groups
// (default 2 with stages and two lanes or more, else 1; the run's lanes dealt in order), each group's windows launched and settled apart
// (BatchDecoder::launch / settle) in turn, so one group's window runs on a later stage while the next group's runs on the
// stage before. A run "@FNX_NAME=VALUE" sets that setting for the runs after it, "logits=PROMPT.bin,CONT.lgr|last:N,T,OUT.lgr"
// scores forced text (mode logits), "bulk=PROMPT.bin" holds a bulk read to windows (ds41), "turns=.." times an agent's short reads (turns_run);
// FNX_BDECODE_IDS=1 prints each lane's tokens. DS41's FNX_BDECODE_DRAFTS=0 disables proposals for an arm with the same model loaded.
// "A.bin>B.bin": B is read when A's lane has made FNX_BDECODE_LATE (40) tokens, A's windows going on beside the read if the engine lets
// them (FNX_DS41_BULK_BESIDE): A's tokens are those it makes alone. "A.bin,B.bin>C.bin" with FNX_PIPE_GROUPS=2: A's and B's windows are apart and go on so
// beside the read, both started and both settled at a time as the server does it.
using LanePrompts = std::vector<std::vector<int>>;

static LanePrompts lane_prompts(const std::string& run) {
    LanePrompts prompts;
    for (size_t a = 0, b; a <= run.size(); a = b + 1) {
        b = run.find_first_of(",>", a);
        if (b == std::string::npos) b = run.size();
        const std::string one = run.substr(a, b - a);
        if (one.empty()) continue;
        prompts.push_back(ref_tokens((one.find('/') == std::string::npos ? "ref/" + one + ".bin" : one).c_str()));
    }
    return prompts;
}

static int lane_context(const LanePrompts& prompts, int n) {
    size_t longest = 0;
    for (const auto& prompt : prompts) longest = std::max(longest, prompt.size());
    if (longest + size_t(n) + 256 > INT_MAX) throw std::runtime_error("lanes_decode: context too large");
    return env_ctx(int(longest) + n + 256);
}

#if FNX_DS41
// All of every card but `leave` MiB, taken: what runs on them now has as little to spare as a server that was started so. mib: what warm_then_measure() found.
static std::shared_ptr<void> fill_cards(const std::vector<long>& mib, long leave) {
    auto held = std::make_shared<std::vector<std::pair<int, void*>>>();
    std::shared_ptr<void> back(held.get(), [held](void*) {
        for (const auto& [card, p] : *held) cudaSetDevice(card), cudaFree(p);
    });
    std::string left;
    for (int c = 0; c < (int) mib.size(); ++c) {
        fnx::ck(cudaSetDevice(c), "fill: device");
        long take = mib[(size_t) c] - leave;
        for (long step = 1024; step >= 2;) {   // (the driver gives 2 MiB at a time)
            void* p = nullptr;
            if (take >= step && cudaMalloc(&p, (size_t) step << 20) == cudaSuccess) held->emplace_back(c, p), take -= step;
            else cudaGetLastError(), step /= 2;
        }
        size_t free = 0, total = 0;
        fnx::ck(cudaMemGetInfo(&free, &total), "fill: free");
        const long now = long(free >> 20);
        left += (c ? " / " : "") + std::to_string(now);
        if (now < leave || now > leave + 3)
            throw std::runtime_error("FNX_BDECODE_LEAVE_MIB: card " + std::to_string(c) + " had " + std::to_string(mib[(size_t) c]) + " MiB free after the warm-up and has " + std::to_string(now) + " now, not " +
                                     std::to_string(leave));
    }
    std::printf("lanes_decode: the cards are full, %s MiB free\n", left.c_str());
    return back;
}
#endif

struct LaneDecodePhase {
    size_t arm;
    double prefill_s = 0, decode_wall_s = 0, native_decode_s = 0;
    const char* native_clock = nullptr;
    long tokens = 0;
};

struct LaneDecodeTelemetry;

static int lanes_decode_run(fnx::Engine& e, const std::string& run, const LanePrompts& prompts, int n, int K, int LK,
                            fnx::BatchDrafts policy, bool require_block, LaneDecodePhase* phase = nullptr,
                            [[maybe_unused]] LaneDecodeTelemetry* telemetry = nullptr) {
    const int nl = (int) prompts.size();
#if FNX_NANO
    const int turn = 3;                   // [INST]
    std::vector<int> eos{2};              // </s>
#elif FNX_DS41
    const int turn = 128803;              // <｜User｜>
    std::vector<int> eos{1};              // <｜end▁of▁sentence｜>
#else
    const int turn = 248045;
    std::vector<int> eos{248044, 248046};
#endif
    if (fnx::env_int("FNX_BDECODE_EOS", 1) == 0) eos = {-1};
    std::vector<int> lanes{0};
    while ((int) lanes.size() < nl) lanes.push_back(e.add_lane());
#if FNX_DS41
    if (fnx::env_flag("FNX_BDECODE_WARM")) e.warm_graphs();
#endif
    fnx::Sampling s;
    s.temperature = float(fnx::env_num("FNX_BDECODE_TEMP",0.6)), s.top_p = 0.95f, s.pen_present = 1.0f;
    fnx::BatchDecoder dec(e, K, LK, eos, policy);
#if FNX_DS41
    // FNX_BDECODE_LEAVE_MIB=N: this run on cards with N MiB left, once all is there that a server takes before its first request. It takes nothing more, or it
    // has failed.
    std::shared_ptr<void> filled;
    fnx::Engine::VramLeft ready;
    if (const auto leave = fnx::env_int("FNX_BDECODE_LEAVE_MIB", 0); leave > 0) {
        ready = fnx::ds41::warm_then_measure(e);
        filled = fill_cards(ready.mib, (long) leave);
    }
#endif
    const auto verdict = [&]() -> int {   // 3: the runs after this one go on, and the lab ends with it
#if FNX_DS41
        if (filled) {
            const auto now = e.vram_left();
            const auto more = now.taken - ready.taken;
            std::string left;
            for (const long mib : now.mib) left += (left.empty() ? "" : " / ") + std::to_string(mib);
            const bool wrong = more || !ready.taken;   // (an Engine that has made nothing by now does not count)
            std::printf("lanes_decode %s: %llu buffers and graphs made on the full cards, %llu before, %s MiB free after it%s\n", run.c_str(), more, ready.taken, left.c_str(), wrong ? ": FAILED" : "");
            std::fflush(stdout);
            if (wrong) return 3;
        }
#endif
        return 0;
    };
    const int seed0 = (int) fnx::env_int("FNX_BDECODE_SEED", 1000);   // lane r's sampling seed: seed0 + r
    std::vector<fnx::BatchLane> bl((size_t) nl);
#if FNX_DS41
    if (telemetry) telemetry->begin = e.pool_phase_snapshot();
#endif
    const auto tr = std::chrono::steady_clock::now();
    const int first = run.find('>') == std::string::npos ? nl : 1 + (int) std::count(run.begin(), run.begin() + (long) run.find('>'), ',');   // lanes there from the start
    const auto read_lane = [&](int r) {
        e.use_lane(lanes[(size_t) r]);
        e.reset();
        fnx::Session sess(e, K, LK, eos, turn, 0, lanes[(size_t) r]);
        fnx::GenStats st;
        sess.read(prompts[(size_t) r], st);
#if FNX_DS41
        // FNX_BDECODE_BITS=1: what the read left, for serve/ds41/same_tokens.py to hold to other arms' (experts that stay, FNX_DS41_BULK_BESIDE alike)
        if (fnx::env_int("FNX_BDECODE_BITS", 0)) std::printf("lanes_decode bits lane=%d: %016llx\n", r, (unsigned long long) e.lane_bits());
#endif
        bl[(size_t) r].start(lanes[(size_t) r], s, std::mt19937_64(seed0 + r), prompts[(size_t) r]);
    };
    for (int r = 0; r < first; ++r) read_lane(r);
    const double read_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr).count();
#if FNX_DS41
    // DS41 prefill finishes each target window on every card and commits its entire width.
    if (telemetry) telemetry->prefill = e.pool_phase_snapshot();
#endif
    std::vector<int> got((size_t) nl, 0);
    std::vector<bool> ended((size_t) nl, false);
    fnx::DsparkLaneReport block_report(nl, K, dec.clips_output(s));
    auto record_offers = [&](const std::vector<int>& idx, const std::vector<int>& limits) {
        for (size_t i = 0; i < idx.size(); ++i) block_report.record_offer(idx[i], bl[(size_t) idx[i]], limits[i]);
    };
    auto report = [&](double decode_wall_s, double native_decode_s, long tokens, const char* native_clock) {
        if (require_block) block_report.report();
        if (!phase && fnx::env_flag("FNX_BDECODE_IDS"))
            for (int r = 0; r < nl; ++r) {
                std::printf("lanes_decode ids lane=%d:", r);
                for (auto i = bl[(size_t) r].ctx.begin() + prompts[(size_t) r].size(); i != bl[(size_t) r].ctx.end(); ++i) std::printf(" %d", *i);
                std::putchar('\n');
            }
        if (phase) {
            phase->prefill_s = read_s;
            phase->decode_wall_s = decode_wall_s;
            phase->native_decode_s = native_decode_s;
            phase->native_clock = native_clock;
            phase->tokens = tokens;
            for (int r = 0; r < nl; ++r) {
                const auto& lane = bl[(size_t) r];
                std::printf("lanes_decode_sequence arm=%zu lane=%d emitted=%d ids:", phase->arm, lane.lane, got[(size_t) r]);
                for (auto i = lane.ctx.begin() + prompts[(size_t) r].size(); i != lane.ctx.end(); ++i)
                    std::printf(" %d", *i);
                std::putchar('\n');
            }
        }
        std::fflush(stdout);
    };
    // Pipeline groups use wall time from the first launch, both through the first lane finishing and overall.
    // Two streams and more that write beside a prompt that is read keep their groups, as the server's do.
    const int G = first == 1 && nl > 1 ? 1 : (int) fnx::env_int("FNX_PIPE_GROUPS", fnx::staged() ? std::min(2, first) : 1);
    if (G < 1 || G > first || G > fnx::stage_slots()) {
        std::fprintf(stderr, "lanes_decode: FNX_PIPE_GROUPS 1..%d (at most the run's %d lanes that write from the start and FNX_STAGE_SLOTS, %d)\n",
                     std::min(first, fnx::stage_slots()), first, fnx::stage_slots());
        return 2;
    }
#if FNX_DS41
    if (telemetry) {
        telemetry->groups = G;
        e.trace_verify(&telemetry->verify);
    }
#endif
    if (phase)
        std::printf("lanes_decode_sequence arm=%zu context=%d lanes=%d groups=%d stage_slots=%d n=%d k=%d lookup_k=%d "
                    "temperature=%.9g seed=%d clip_output=%d\n",
                    phase->arm, e.max_ctx(), nl, G, fnx::stage_slots(), n, K, LK, s.temperature, seed0, dec.clips_output(s));
#if FNX_DS41
    e.busy_start();
    const auto refused0 = e.graphs_refused, dropped0 = e.graphs_dropped, plain0 = e.windows_plain, restarts0 = e.ring_restarts;
    const auto moved0 = e.experts_moved();
#endif
    const auto captured = [&, n0 = e.captures_batched, ms0 = e.captures_ms](double wall, long windows) {
        std::printf("lanes_decode %s (%d lanes, %d group%s): %llu graphs captured, %.0f ms of %.0f\n", run.c_str(), nl, G, G > 1 ? "s" : "", e.captures_batched - n0, e.captures_ms - ms0, wall);
#if FNX_DS41
        // (serve/ds41/same_tokens.py reads it: a run that is there to provoke one of these has to have done so)
        std::printf("lanes_decode %s: %llu graphs refused on a card behind the first, %llu dropped for room, %llu windows without one, ring tags begun again %llu times\n", run.c_str(),
                    e.graphs_refused - refused0, e.graphs_dropped - dropped0, e.windows_plain - plain0, e.ring_restarts - restarts0);
        if (const auto line = e.busy_report(); !line.empty()) std::printf("lanes_decode busy %s: %s\n", run.c_str(), line.c_str());
        if (const auto now = e.experts_moved(); now != moved0 && windows)
            std::printf("lanes_decode moves %s: %.1f experts a window on stage 0 and %.1f on stage 1, %llu waited for\n", run.c_str(), double(now[0] - moved0[0]) / double(windows),
                        double(now[1] - moved0[1]) / double(windows), (unsigned long long) (now[2] - moved0[2]));
#else
        (void) windows;
#endif
    };
    const int late = (int) fnx::env_int("FNX_BDECODE_LATE", 40);   // a prompt behind ">" is read once those before it have written so many tokens
    if (G > 1) {
        std::vector<std::vector<int>> grp((size_t) G);
        for (int r = 0; r < first; ++r) grp[(size_t) ((long) r * G / first)].push_back(r);
        struct Fly {
            int g = 0;
            std::vector<int> idx;   // its lanes' places in the run
            std::vector<int> limit; // their remaining output at launch
            fnx::BatchDecoder::Pending p;
        };
        std::deque<Fly> fly;
        const auto tp = std::chrono::steady_clock::now();
        auto since = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count(); };
        auto launch_g = [&](int g) {
            Fly f;
            f.g = g;
            std::vector<fnx::BatchLane*> ls;
            for (int r : grp[(size_t) g])
                if (!ended[(size_t) r] && got[(size_t) r] < n) {
                    ls.push_back(&bl[(size_t) r]);
                    f.idx.push_back(r);
                    f.limit.push_back(n - got[(size_t) r]);
                }
            if (ls.empty()) return;
            dec.fit(ls, f.limit);
            if (require_block) record_offers(f.idx, f.limit);
            f.p = dec.launch(ls, f.limit);
            fly.push_back(std::move(f));
        };
        const auto start = [&] { for (int g = 0; g < G; ++g) launch_g(g); };
        start();
        bool all_in = first == nl;
        long tok_all = 0, windows = 0, rows = 0;
        double t_all = 0, wait_ms = 0, draft_ms = 0, last = 0, longest = 0;   // when the last window came, the longest time between two
        std::string times;   // FNX_BDECODE_TIMES=1: as below, in the order the windows were settled
        const bool each = fnx::env_int("FNX_BDECODE_TIMES", 0) != 0;
        const auto settle = [&] {   // the oldest window; its group
            Fly f = std::move(fly.front());
            fly.pop_front();
            long emitted = 0;
            std::vector<fnx::BatchDecoder::Emitted> out;
            const auto ticket = f.p.t;
            try {
                out = dec.settle(f.p, f.limit, [&](int i, int) { ++got[(size_t) f.idx[(size_t) i]], ++emitted; });
            } catch (...) {   // (counted here, where a caller would have sent them on: a window that fails has to fail before its first)
                std::fprintf(stderr, "lanes_decode: ticket %u failed with %ld of its tokens given out\n", (unsigned) ticket, emitted);
                throw;
            }
            ++windows, rows += dec.last_rows, wait_ms += dec.last_verify_ms;
            longest = std::max(longest, since() - last), last = since();
            draft_ms += dec.last_draft_ms;
            if (each) times += " " + std::to_string(dec.last_rows) + ":" + std::to_string(dec.last_verify_ms).substr(0, 6) + (e.last_capture_ms > 0 ? "c" : "");
            for (size_t i = 0; i < out.size(); ++i) {
                if (require_block) block_report.record_prefix(f.idx[i], out[i].n);
                if (out[i].eos) ended[(size_t) f.idx[i]] = true;
            }
            if (all_in) {
                tok_all += emitted;
                bool every = true;
                for (int r = 0; r < nl; ++r) every = every && !ended[(size_t) r] && got[(size_t) r] < n;
                if (!every) all_in = false, t_all = since();
            }
            return f.g;
        };
        const auto drain = [&] { while (!fly.empty()) settle(); };
        for (int joined = first; !fly.empty() || joined < nl;) {
            if (joined == nl || (!fly.empty() && *std::min_element(got.begin(), got.begin() + joined) < std::min(late, n))) {
                launch_g(settle());
                continue;
            }
            drain();   // (a read finds no window in flight)
            const auto t0 = since();
            const long had = std::accumulate(got.begin(), got.end(), 0L), was = windows;
#if FNX_DS41
            // One step a call, and no window in flight between two, as in the server.
            if ((int) prompts[(size_t) joined].size() > e.bulk_beside_from()) e.bulk_beside = [&] {
                start();
                const bool any = !fly.empty();
                drain();
                return any;
            };
            e.bulk_most = (int) fnx::env_int("FNX_DS41_BULK_SHARED", 0);   // (and in its chunks)
#endif
            last = t0, longest = 0;
            read_lane(joined);
#if FNX_DS41
            e.bulk_beside = nullptr, e.bulk_most = 0;
#endif
            const double took = since() - t0;
            longest = std::max(longest, since() - last);
            const long made = std::accumulate(got.begin(), got.end(), 0L) - had;
            std::printf("lanes_decode %s: lane %d's %zu tokens read in %.0f ms; beside it %ld windows, %ld tokens, %.1f a second, %.0f ms at most without one\n", run.c_str(), joined,
                        prompts[(size_t) joined].size(), took, windows - was, made, made * 1e3 / took, longest);
            std::min_element(grp.begin(), grp.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); })->push_back(joined++);
            start();
        }
        const double wall = since();
        if (all_in) t_all = wall;
        long tokens = 0, offered = 0, accepted = 0;
        for (int r = 0; r < nl; ++r) tokens += got[(size_t) r], offered += bl[(size_t) r].offered, accepted += bl[(size_t) r].accepted;
        std::printf("lanes_decode %s (%d lanes, %d groups interleaved): prompts read in %.1f s; every lane in: %.1f tok/s (%ld tokens in %.0f ms); "
                    "overall %ld tokens in %.0f ms, %.1f tok/s, %ld windows, %.2f rows a window, %.2f ms a window waiting for results, "
                    "%.2f ms a window drafting/planning, %.3f cycle ms per token, drafts %ld of %ld\n",
                    run.c_str(), nl, G, read_s, t_all > 0 ? tok_all * 1000.0 / t_all : 0.0, tok_all, t_all, tokens, wall,
                    wall > 0 ? tokens * 1000.0 / wall : 0.0, windows, windows ? (double) rows / windows : 0.0, windows ? wait_ms / windows : 0.0,
                    windows ? draft_ms / windows : 0.0, tokens ? wall / tokens : 0.0, accepted, offered);
        if (each) std::printf("lanes_decode times %s:%s\n", run.c_str(), times.c_str());
        captured(wall, windows);
        report(wall / 1000.0, wall / 1000.0, tokens, "grouped_wall");
        return verdict();
    }
    // ---- end pipeline stages
    int windows = 0, rows = 0, full = 0, full_rows = 0;
    long lane_windows = 0, full_tokens = 0;   // the windows each lane was in, summed; the tokens of windows with every lane
    double ms = 0, verify_ms = 0, full_ms = 0, full_verify = 0, full_draft = 0, full_capture = 0;
    long full_calls = 0, full_captures = 0;
    std::string times;   // FNX_BDECODE_TIMES=1: every window's rows and ms, for comparing two arms window by window
    const bool each = fnx::env_int("FNX_BDECODE_TIMES", 0) != 0;
    const auto td = std::chrono::steady_clock::now();
    int joined = first;   // lanes 0 .. joined - 1 have their prompts
    auto last = td;   // when the last window came, and the longest time between two
    double longest = 0;
    const auto another = [&] {
        const auto now = std::chrono::steady_clock::now();
        longest = std::max(longest, std::chrono::duration<double, std::milli>(now - last).count()), last = now;
    };
    const auto window = [&] {   // one of all the lanes there are and still going; false: there is none
        std::vector<fnx::BatchLane*> ls;
        std::vector<int> idx, limit;
        for (int r = 0; r < joined; ++r)
            if (!ended[(size_t) r] && got[(size_t) r] < n) {
                ls.push_back(&bl[(size_t) r]);
                idx.push_back(r);
                limit.push_back(n - got[(size_t) r]);
            }
        if (ls.empty()) return false;
        dec.fit(ls, limit);
        if (require_block) record_offers(idx, limit);
        long emitted = 0;
        const auto out = dec.window(ls, limit, [&](int i, int) { ++got[(size_t) idx[(size_t) i]], ++emitted; });
        another();
        ms += dec.last_ms;
        verify_ms += dec.last_verify_ms;
        ++windows;
        rows += dec.last_rows;
        lane_windows += (long) ls.size();
        if (each) {
            char t[48];
            std::snprintf(t, sizeof t, " %d:%.2f%s", dec.last_rows, dec.last_ms, e.last_capture_ms > 0 ? "c" : "");
            times += t;
        }
        if ((int) ls.size() == nl) {
            ++full, full_rows += dec.last_rows, full_tokens += emitted, full_ms += dec.last_ms;
            full_verify += dec.last_verify_ms, full_draft += dec.last_draft_ms, full_calls += dec.last_calls;
            if (e.last_capture_ms > 0) ++full_captures, full_capture += e.last_capture_ms;
        }
        for (size_t i = 0; i < out.size(); ++i) {
            if (require_block) block_report.record_prefix(idx[i], out[i].n);
            if (out[i].eos) ended[(size_t) idx[i]] = true;
        }
        return true;
    };
    for (;;) {
        if (joined < nl && *std::min_element(got.begin(), got.begin() + joined) >= std::min(late, n)) {
            const auto t0 = std::chrono::steady_clock::now();
            const long had = std::accumulate(got.begin(), got.end(), 0L), was = windows;
#if FNX_DS41
            if ((int) prompts[(size_t) joined].size() > e.bulk_beside_from()) e.bulk_beside = window;
            e.bulk_most = (int) fnx::env_int("FNX_DS41_BULK_SHARED", 0);
#endif
            last = t0, longest = 0;
            read_lane(joined);
            another();
#if FNX_DS41
            e.bulk_beside = nullptr, e.bulk_most = 0;
#endif
            const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const long made = std::accumulate(got.begin(), got.end(), 0L) - had;
            std::printf("lanes_decode %s: lane %d's %zu tokens read in %.0f ms; beside it %ld windows, %ld tokens, %.1f a second, %.0f ms at most without one\n", run.c_str(), joined,
                        prompts[(size_t) joined].size(), took, windows - was, made, made * 1e3 / took, longest);
            ++joined;
        }
        if (!window()) break;
    }
    const double decode_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
    long tokens = 0, offered = 0, accepted = 0;
    for (int r = 0; r < nl; ++r) tokens += got[(size_t) r], offered += bl[(size_t) r].offered, accepted += bl[(size_t) r].accepted;
    std::printf("lanes_decode %s (%d lanes): prompts read in %.1f s; every lane in: %.1f tok/s, %.2f rows and %.2f ms a window (%d windows); "
                "overall %ld tokens, %.1f tok/s, %d windows, %.2f ms a window (verify %.2f), %.2f tokens a lane a window, drafts %ld of %ld\n",
                run.c_str(), nl, read_s, full ? full_tokens * 1000.0 / full_ms : 0.0, full ? (double) full_rows / full : 0.0,
                full ? full_ms / full : 0.0, full, tokens, tokens * 1000.0 / ms, windows, ms / windows, verify_ms / windows,
                (double) tokens / lane_windows, accepted, offered);
    if (full)
        std::printf("lanes_decode %s (%d lanes): every lane in, a window: verify %.2f ms, drafting %.2f ms (%.2f draft-layer calls), the "
                    "rest %.2f ms; graph captures in %ld of %d windows, %.2f ms each\n",
                    run.c_str(), nl, full_verify / full, full_draft / full, (double) full_calls / full,
                    (full_ms - full_verify - full_draft) / full, full_captures, full, full_captures ? full_capture / full_captures : 0.0);
    if (each) std::printf("lanes_decode times %s:%s\n", run.c_str(), times.c_str());
    captured(decode_wall_s * 1e3, windows);
    report(decode_wall_s, ms / 1000.0, tokens, "sum_window_wall");
    return verdict();
}

#if FNX_DS41
// FNX_DS41_LATE_CARD=CARD,WINDOW made a window fail: from then on all that gives out or keeps a window's result has to refuse, for that reason and no other, whatever a caller makes of
// the exception. The window behind it (its ticket is the next) is on the cards by then. serve/ds41/window_check.py reads the line.
static void ask_after_fault(fnx::Engine& e, const std::string& fault) {
    const char* v = std::getenv("FNX_DS41_LATE_CARD");
    const char* comma = v ? std::strchr(v, ',') : nullptr;
    if (!comma) return;
    const auto late = (fnx::Engine::Ticket) std::atoi(comma + 1);
    const std::pair<const char*, std::function<void()>> ways[] = {
        {"last_logits", [&] { e.last_logits(1); }}, {"top_tokens", [&] { e.top_tokens(1, {}); }}, {"draft_block", [&] { e.draft_block({0}, {1}); }}, {"commit", [&] { e.commit(1); }},
        {"commit_rows", [&] { e.commit_rows({1}); }}, {"its commit_rows", [&] { e.commit_rows(late, {1}); }}, {"the next one's finish", [&] { e.finish(late + 1); }},
        {"launch_rows", [&] { e.launch_rows({0}, {1}, {1}); }}, {"verify", [&] { e.verify({1}); }}, {"step", [&] { e.step({0}, {1}); }}, {"verify_rows", [&] { e.verify_rows({0}, {1}, {1}); }}};
    std::string said;
    for (const auto& [name, ask] : ways) {
        std::string why = "gives";
        try { ask(); } catch (const std::exception& ex) { why = fault == ex.what() ? "refuses" : std::string("fails otherwise (") + ex.what() + ")"; }
        said += (said.empty() ? "" : "; ") + std::string(name) + " " + why;
    }
    std::fprintf(stderr, "ds41 fault: asked after it: %s\n", said.c_str());
}
// "turns=IDS.bin,CUTS,REPS,ARM[,ARM...]": an agent's conversation (serve/ds41/turn_ids.py), for measuring the short reads at the start of its turns.
// The first line of CUTS says how much is read first; each line after it how many tokens the lane held when the turn came and how far it was then
// read. What the model wrote in between goes in five tokens a window. Each read is made REPS times in every arm, "-" or NAME=VALUE+NAME=VALUE.. of
// the FNX_DS41_BULK_ settings, one after another from the same state and with the same experts in VRAM; then once more as the lane goes on. The
// token behind it goes through a window, whose logits tell an arm's answer from the first one's: KL 0 is the same bits.
//
// FNX_TURNS_FORCED=N: not that token alone but N of the conversation's, eight a window; FNX_TURNS_TABLE=FILE gets a line for each of them and each arm.
// What a change of how prompts are read has to pass is made of these (serve/ds41/read_gate.sh). An arm that begins with "moved" ("moved" or
// "moved+NAME=VALUE..") comes after the others, once windows of other text have had some experts change places. The arm "direct" comes first, on the lane as
// it got there: for the others the state is put back. FNX_TURNS_FRESH=1: at the end, where the first two arms were farthest apart, all that is held there is
// read anew and the turn behind it, then all of it in one read; 2: then in windows, too. How far each arm was from these goes to the log.
static void log_probs(float* v, size_t n) {   // of logits, in place
    const double top = *std::max_element(v, v + n);
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(double(v[i]) - top);
    const double z = top + std::log(sum);
    for (size_t i = 0; i < n; ++i) v[i] = float(double(v[i]) - z);
}
static double kl_of(const float* p, const float* a, const float* b, size_t n) {   // KL(a | b), of log probabilities; p: a's probabilities
    double kl = 0;
    for (size_t i = 0; i < n; ++i) kl += double(p[i]) * (double(a[i]) - double(b[i]));
    return kl;
}
struct Behind {   // the tokens behind a read: their log probabilities, and those as probabilities
    size_t arm = 0;
    int rep = 0;
    std::vector<float> lp, p;
};
static int turns_run(fnx::Model& m, const std::string& run) {
    std::vector<std::string> a;
    std::istringstream in(run.substr(6));
    for (std::string x; std::getline(in, x, ',');) a.push_back(x);
    const int reps = a.size() > 3 ? std::atoi(a[2].c_str()) : 0;
    if (reps < 1) { std::fprintf(stderr, "lanes_decode: turns=IDS.bin,CUTS,REPS,ARM[,ARM...], not '%s'\n", run.c_str()); return 2; }
    const auto ids = ref_tokens(a[0].c_str());
    const std::vector<std::string> arms(a.begin() + 3, a.end());
    const auto behind = fnx::env_int("FNX_TURNS_FORCED", 1);
    if (behind < 1 || behind > 256) { std::fprintf(stderr, "turns: FNX_TURNS_FORCED: 1 to 256 tokens\n"); return 2; }
    const char* path = std::getenv("FNX_TURNS_TABLE");
    const std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(path && *path ? std::fopen(path, "ab") : nullptr, std::fclose);
    if (path && *path && !file) { std::perror(path); return 2; }
    const bool moves = std::any_of(arms.begin(), arms.end(), [](const std::string& arm) { return arm == "moved" || !arm.rfind("moved+", 0); });
    std::ifstream list(a[1]);
    if (!list) { std::perror(a[1].c_str()); return 2; }
    const auto plan = turns_cuts(list, ids.size(), int(behind), bool(file), moves);   // (throws what is wrong with it)
    const auto& cuts = plan.reads;
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    std::vector<std::vector<std::pair<std::string, std::string>>> sets(arms.size());
    std::vector<char> moved(arms.size(), 0), direct(arms.size(), 0);
    for (size_t i = 0; i < arms.size(); ++i) {
        std::string what = arms[i] == "-" ? "" : arms[i];
        if (what == "moved" || !what.rfind("moved+", 0)) moved[i] = 1, what.erase(0, 6);
        if (what == "direct") direct[i] = 1, what.clear();
        std::istringstream one(what);
        for (std::string x; std::getline(one, x, '+');) {
            const size_t eq = x.find('=');
            if (eq == std::string::npos || x.rfind("FNX_DS41_BULK_", 0)) { std::fprintf(stderr, "turns: FNX_DS41_BULK_NAME=VALUE, not '%s'\n", x.c_str()); return 2; }
            std::string value = x.substr(eq + 1);
            std::replace(value.begin(), value.end(), ':', ',');   // (a comma ends an arm: FNX_DS41_BULK_CPU_US=141:65:22.5)
            sets[i].push_back({x.substr(0, eq), value});
        }
    }
    fnx::Engine e(m, env_ctx(int(ids.size()) + 256), 1);
    const auto part = [&](int from, int to) { return std::vector<int>(ids.begin() + from, ids.begin() + to); };
    const auto forced = [&](int to) {
        while (e.pos() < to) e.window(part(e.pos(), std::min(to, e.pos() + 5)));
    };
    struct Loose {   // (a run that fails leaves the experts free to move, and the settings as they were, for the runs behind it)
        fnx::Engine& e;
        ~Loose() { e.hold_experts(false); }
    } loose{e};
    struct Was {
        std::vector<std::pair<std::string, std::optional<std::string>>> all;
        ~Was() { for (const auto& [name, value] : all) value ? setenv(name.c_str(), value->c_str(), 1) : unsetenv(name.c_str()); }
    };
    const auto in_arm = [&](size_t i, auto f) {
        {
            Was was;
            for (const auto& [name, value] : sets[i]) {
                const char* old = std::getenv(name.c_str());
                was.all.push_back({name, old ? std::optional<std::string>(old) : std::nullopt});
                setenv(name.c_str(), value.c_str(), 1);
            }
            e.bulk_settings();
            f();
        }
        e.bulk_settings();
    };
    auto t0 = Clock::now();
    e.prefill(part(0, cuts[0].second));
    std::printf("turns %s: %d tokens read in %.1f s\n", a[0].c_str(), cuts[0].second, since(t0) / 1e3);
    std::optional<TurnsTable> table;
    if (file) table.emplace(file.get(), a[0] + " " + a[1], arms, plan.behind, reps);
    std::vector<std::vector<double>> ms(arms.size());   // [arm]: a turn's best read, by turn
    std::vector<std::vector<double>> all(arms.size());
    std::vector<double> kl(arms.size(), 0), worst(arms.size(), 0);
    std::vector<int> other(arms.size(), 0);
    double window_ms = 0;
    int rows = 0;
    // The conversation's tokens from `read` on through windows
    const auto tokens_behind = [&](size_t arm, int rep, int read, int more) {
        Behind b;
        b.arm = arm, b.rep = rep;
        for (int at = read; at < read + more; at += 8) {
            const int T = std::min(8, read + more - at);
            t0 = Clock::now();
            e.window(part(at, at + T));
            if (at == read) window_ms += since(t0) / double(size_t(reps) * arms.size() * (cuts.size() - 1));
            const auto lg = e.last_logits(T);
            b.lp.insert(b.lp.end(), lg.begin(), lg.end());
        }
        const size_t vocab = b.lp.size() / size_t(more);
        for (int j = 0; j < more; ++j) log_probs(b.lp.data() + size_t(j) * vocab, vocab);
        b.p.resize(b.lp.size());
        for (size_t x = 0; x < b.p.size(); ++x) b.p[x] = std::exp(b.lp[x]);
        return b;
    };
    const auto behind_at = [&](size_t turn) { return std::max(1, plan.behind[turn - 1]); };
    double farthest = -1;
    size_t far_turn = 0;
    std::vector<Behind> far_arms;
    for (size_t t = 1; t < cuts.size(); ++t) {
        const auto [held, read] = cuts[t];
        if (e.read_to()) throw std::runtime_error("turns: a read that stopped on its way is no lane to go on from");
        forced(std::max(e.pos(), held - 15));
        e.hold_experts(true);   // the swaps under way end in the windows before the turn
        const bool quiet = held - e.pos() >= 15;
        forced(held);
        const auto state = e.save_state(false);
        if (!quiet)
            for (int i = 0; i < turns_settling(ids.size(), held); ++i) e.window(part(e.pos(), e.pos() + 1));
        const int more = behind_at(t);
        std::vector<Behind> logits;
        std::vector<std::vector<double>> got(arms.size());
        std::vector<std::pair<size_t, int>> order;
        for (size_t i = 0; i < arms.size(); ++i)
            if (direct[i]) order.push_back({i, 0});
        for (char last : {0, 1})
            for (int r = 0; r < reps; ++r)
                for (size_t k = 0; k < arms.size(); ++k)
                    if (const size_t i = (k + size_t(r) + t) % arms.size(); moved[i] == last && (!direct[i] || r)) order.push_back({i, r});
        bool elsewhere = false;
        for (const auto& [i, r] : order) {
            if (moved[i] && !std::exchange(elsewhere, true)) {
                const auto placed = [&] {
                    std::vector<char> v;
                    for (int l = 0; l < fnx::ds41::NL; ++l)
                        for (int x = 0; x < fnx::ds41::NEXP; ++x) v.push_back(char(fnx::ds41::pool_has(*m.ds41_rt, l, x)));
                    return v;
                };
                const auto was = placed();
                e.load_state(*state);
                e.hold_experts(false);
                const int from = turns_moved_from(t, held);
                for (int k = 0; k < 16; ++k) e.window(part(from + 5 * k, from + 5 * k + 5));
                e.hold_experts(true);
                for (int k = 80; k < TURNS_MOVED; ++k) e.window(part(from + k, from + k + 1));
                const auto now = placed();
                int in = 0;
                for (size_t x = 0; x < now.size(); ++x) in += now[x] && !was[x];
                std::printf("turns %zu: %d experts changed places\n", t, in);
            }
            if (!direct[i] || r || !quiet) e.load_state(*state);
            std::fprintf(stderr, "turns: turn %zu, %d rows, arm %zu %s\n", t, read - held, i, arms[i].c_str());
            in_arm(i, [&, i = i] {
                t0 = Clock::now();
                e.prefill(part(held, read));
                got[i].push_back(since(t0));
            });
            logits.push_back(tokens_behind(i, r, read, more));
        }
        const auto of = [&](size_t arm) -> const Behind& { return *std::find_if(logits.begin(), logits.end(), [&](const Behind& x) { return x.arm == arm; }); };
        const size_t vocab = logits[0].lp.size() / size_t(more);
        std::vector<double> here(arms.size(), 0);   // this turn's largest, by arm
        for (const auto& b : logits)
            for (int j = 0; j < more; ++j) {
                const size_t at = size_t(j) * vocab;
                const float* lp = b.lp.data() + at;
                std::vector<double> from;   // KL to it from every arm
                for (size_t k = 0; k < arms.size(); ++k) from.push_back(kl_of(of(k).p.data() + at, of(k).lp.data() + at, lp, vocab));
                const auto best = [&](const float* v) { return std::max_element(v, v + vocab) - v; };
                const auto top = best(lp);
                kl[b.arm] += from[0] / more, worst[b.arm] = std::max(worst[b.arm], from[0]), here[b.arm] = std::max(here[b.arm], from[0]);
                if (!j) other[b.arm] += best(of(0).lp.data()) != top;
                if (!table || read + j + 1 >= int(ids.size())) continue;
                float next = -1e9f;
                double entropy = 0;
                for (size_t x = 0; x < vocab; ++x) {
                    if (x != size_t(top)) next = std::max(next, lp[x]);
                    entropy -= double(b.p[at + x]) * double(lp[x]);
                }
                table->row({t, read - held, held, j, b.arm, b.rep, -double(lp[ids[size_t(read + j) + 1]]), entropy, long(top), double(lp[top] - next), from});
            }
        if (table) table->flush();
        if (arms.size() > 1 && here[1] > farthest) farthest = here[1], far_turn = t, far_arms = logits;
        std::printf("turns %zu: %d rows at %d, ms:", t, read - held, held);
        for (size_t i = 0; i < arms.size(); ++i) {
            std::printf("%s", i ? " |" : "");
            for (double x : got[i]) std::printf(" %.0f", x);
            ms[i].push_back(*std::min_element(got[i].begin(), got[i].end()));
            all[i].insert(all[i].end(), got[i].begin(), got[i].end());
        }
        if (arms.size() > 1) std::printf("; KL:");
        for (size_t i = 0; i < arms.size() && arms.size() > 1; ++i) std::printf(" %.0e", here[i]);
        std::printf("\n");
        std::fflush(stdout);
        rows += read - held;
        e.load_state(*state);
        e.hold_experts(false);
        e.prefill(part(held, read));
    }
    if (const auto fresh = far_turn ? fnx::env_int("FNX_TURNS_FRESH", 0) : 0; fresh > 0) {
        const auto [held, read] = cuts[far_turn];
        const int more = behind_at(far_turn);
        e.hold_experts(true);
        const char* const how[] = {"the context read anew, then the turn", "all in one read", "all in windows"};
        for (int k = 0; k < std::min(3, int(fresh) + 1); ++k) {
            const char* old = std::getenv("FNX_DS41_BULK_LEAST");
            const std::optional<std::string> least = old ? std::optional<std::string>(old) : std::nullopt;
            if (k == 2) setenv("FNX_DS41_BULK_LEAST", "1048576", 1), e.bulk_settings();
            e.reset();
            t0 = Clock::now();
            if (!k) e.prefill(part(0, held));
            e.prefill(part(k ? 0 : held, read));
            const double s = since(t0) / 1e3;
            if (k == 2) least ? setenv("FNX_DS41_BULK_LEAST", least->c_str(), 1) : unsetenv("FNX_DS41_BULK_LEAST"), e.bulk_settings();
            const auto b = tokens_behind(arms.size(), 0, read, more);
            const size_t vocab = b.lp.size() / size_t(more);
            const auto cost = [&](const Behind& x) {
                double c = 0;
                for (int j = 0; j < more && read + j + 1 < int(ids.size()); ++j) c -= double(x.lp[size_t(j) * vocab + size_t(ids[size_t(read + j) + 1])]) / more;
                return c;
            };
            std::printf("turns fresh: turn %zu, %d rows at %d, %s (%.1f s): its tokens cost %.4f nat each; KL to the arms, first token, mean of %d, worst, their cost:", far_turn, read - held, held,
                        how[k], s, cost(b), more);
            for (const auto& x : far_arms) {
                double first = 0, mean = 0, most = 0;
                for (int j = 0; j < more; ++j) {
                    const size_t at = size_t(j) * vocab;
                    const double d = kl_of(b.p.data() + at, b.lp.data() + at, x.lp.data() + at, vocab);
                    mean += d / more, most = std::max(most, d), first = j ? first : d;
                }
                std::printf(" | %s %.1e %.1e %.1e %.4f", arms[x.arm].c_str(), first, mean, most, cost(x));
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    const auto middle = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0. : (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2; };
    const size_t turns = cuts.size() - 1;
    for (size_t i = 0; i < arms.size() && turns; ++i) {
        double mean = 0, apart = 0, spread = 0;   // against the first arm, turn by turn
        for (double x : all[i]) mean += x / double(all[i].size());
        for (size_t t = 0; t < turns; ++t) apart += (ms[i][t] - ms[0][t]) / double(turns);
        for (size_t t = 0; t < turns; ++t) spread += (ms[i][t] - ms[0][t] - apart) * (ms[i][t] - ms[0][t] - apart);
        const double n = double(all[i].size());
        std::printf("turns arm %zu %s: %.1f rows a read, median %.1f ms, mean %.1f, best of each turn %.1f; against the first %+.1f +- %.1f; logits' KL to its first read mean %.1e worst %.1e, %d of %.0f another first token\n",
                    i, arms[i].c_str(), double(rows) / double(turns), middle(all[i]), mean, middle(ms[i]), apart, turns > 1 ? std::sqrt(spread / double(turns - 1) / double(turns)) : 0., kl[i] / n, worst[i], other[i], n);
    }
    if (table && !table->whole()) { std::fprintf(stderr, "turns: %s is not whole\n", path); return 1; }
    std::printf("turns: the window behind a read %.1f ms\n", window_ms);   // (its first, with FNX_TURNS_FORCED)
    std::fflush(stdout);
    return 0;
}
#endif

#if FNX_DS41
// Those of a line= run: all but the tail of each is read first, then the tail, and its last token makes the first word
static LanePrompts line_prompts(const std::string& run) {
    auto prompts = lane_prompts(run.substr(5));
    for (const auto& p : prompts)
        if (p.size() < 3) throw std::runtime_error("a prompt of " + std::to_string(p.size()) + " tokens: 3 at least");
    return prompts;
}
// "line=PROMPT.bin,PROMPT.bin[,PROMPT.bin...]", a lane each (FNX_DS41_READ_LINE has to be on): the last tokens of every prompt, 2,048, 1,000, 500, 200 and 20 in turn, read
// one after another as ever, then in line one behind the other, in line while one more lane goes on writing all the time, and in line while it writes every 100 ms and the
// reads hold back for its window (Engine::line_hold), as a server has it. (20 are too few for the line: they are read in windows, between the others' layers.) What each way leaves in the lanes, bit for bit on every card, and the first word behind it. The experts stay where they are.
static bool line_run(fnx::Model& m, const std::string& run) {
    using Clock = std::chrono::steady_clock;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto prompts = line_prompts(run);
    const int nl = (int) prompts.size(), room = 2048;
    fnx::Engine e(m, lane_context(prompts, room), nl + 1);
    if (!e.read_line().how) throw std::runtime_error("FNX_DS41_READ_LINE=1 or 2");
    while (e.lanes() < nl + 1) e.add_lane();
    std::vector<std::vector<int>> tail;
    std::vector<int> last;
    std::vector<std::shared_ptr<fnx::Engine::SeqState>> held;
    for (int r = 0; r < nl; ++r) {
        const auto& p = prompts[(size_t) r];
        const int sizes[] = {2048, 1000, 500, 200, 20}, n = std::min({sizes[r % 5], e.line_most(), (int) p.size() - 2});
        e.use_lane(r), e.reset();
        e.prefill(std::vector<int>(p.begin(), p.end() - n - 1));
        tail.emplace_back(p.end() - n - 1, p.end() - 1), last.push_back(p.back());
    }
    int said = prompts[0][1], windows = 0;
    const auto write = [&] {   // the lane that goes on, a word a window
        if (e.lane_pos(nl) + 1 < room) said = e.step({nl}, {said})[0], ++windows;
    };
    e.use_lane(nl), e.reset();
    e.prefill(std::vector<int>(prompts[0].begin(), prompts[0].begin() + std::min<long>(300, (long) prompts[0].size() - 1)));
    struct Loose {
        fnx::Engine& e;
        ~Loose() { e.hold_experts(false); }
    } loose{e};
    e.hold_experts(true);
    for (int i = 0; i < 16; ++i) write();   // (the swaps under way end in these)
    for (int r = 0; r < nl; ++r) e.use_lane(r), held.push_back(e.save_state(true));
    struct Left {
        uint64_t bits;
        int word;
        bool operator==(const Left& o) const { return bits == o.bits && word == o.word; }
    };
    std::vector<double> words;   // the windows of first words that had another read beside them
    const auto left = [&](int r, bool beside = false, bool hold = false) {
        const auto bits = e.lane_bits();
        const auto from = Clock::now();
        if (hold) e.line_hold(true);
        const int word = e.step({r}, {last[(size_t) r]})[0];
        if (hold) e.line_hold(false);
        if (beside) words.push_back(since(from));
        return Left{bits, word};
    };
    const auto anew = [&] { for (int r = 0; r < nl; ++r) e.use_lane(r), e.load_state(*held[(size_t) r]); };
    std::vector<Left> want;
    auto t0 = Clock::now();
    double ms = 0;
    for (int r = 0; r < nl; ++r) {
        e.use_lane(r), t0 = Clock::now();
        e.prefill(tail[(size_t) r]);
        ms += since(t0), want.push_back(left(r));
    }
    std::printf("lanes_decode %s: %d prompts one after another, %.0f ms\n", run.c_str(), nl, ms);
    bool same = true;
    for (const int how : {0, 1, 2}) {
        const bool writes = how;
        std::vector<double> took;   // the writer's windows
        anew();
        std::vector<Left> got((size_t) nl);
        std::deque<std::pair<int, long>> line;
        int next = 0, both = 0;
        double wrote = 0, longest = 0;
        windows = 0, words.clear(), t0 = Clock::now();
        while (next < nl || !line.empty()) {
            const auto at = e.line_look();
            if (!line.empty() && at.line.front().through) {
                const auto [r, id] = line.front();
                line.pop_front();
                e.line_book(id), got[(size_t) r] = left(r, !line.empty(), how == 2 && !line.empty());
            } else if (next < nl && line.size() < 2 && (line.empty() || at.line.back().begun)) {
                e.use_lane(next);
                if ((int) tail[(size_t) next].size() < e.line_least()) {
                    if (how == 2) e.line_hold(true);
                    e.prefill(tail[(size_t) next]);
                    if (how == 2) e.line_hold(false);
                    got[(size_t) next] = left(next, !line.empty(), how == 2), both += !line.empty();
                } else line.push_back({next, e.line_post(tail[(size_t) next])}), both += line.size() == 2;
                ++next;
            } else if (how == 2 && since(t0) - wrote < 100) e.line_wait(at.news, 100 - (since(t0) - wrote));
            else if (writes) {
                const double from = since(t0);
                if (how == 2) e.line_hold(true);
                write();
                if (how == 2) e.line_hold(false);
                longest = std::max(longest, since(t0) - wrote), wrote = since(t0), took.push_back(wrote - from);
            } else e.line_wait(at.news, 1000);
        }
        ms = since(t0);
        std::string other;
        for (int r = 0; r < nl; ++r)
            if (!(got[(size_t) r] == want[(size_t) r])) other += " lane " + std::to_string(r) + " (" + std::to_string(tail[(size_t) r].size()) + " tokens" + (got[(size_t) r].bits == want[(size_t) r].bits ? ", the word)" : ")");
        same = same && other.empty();
        std::sort(took.begin(), took.end()), std::sort(words.begin(), words.end());
        std::printf("lanes_decode %s: first words%s, those with another read beside them: %zu, %.0f to %.0f ms each\n", run.c_str(), how == 2 ? " for which it holds back" : "", words.size(),
                    words.empty() ? 0. : words.front(), words.empty() ? 0. : words.back());
        std::printf("lanes_decode %s: in line%s, %d of them behind another: %.0f ms with their first words, %d windows beside them, %.0f ms each and %.0f the longest, %.0f ms at most from one to the next; %s%s\n",
                    run.c_str(), how == 2 ? " while one writes and they hold back for it" : writes ? " while one writes" : "", both, ms, windows, took.empty() ? 0. : took[took.size() / 2],
                    took.empty() ? 0. : took.back(), longest, other.empty() ? "the same bits and first words" : "FAILED: not the same:", other.c_str());
        std::fflush(stdout);
    }
    return same;
}
#endif

// "@FNX_NAME=VALUE": the setting for the runs after it ("@FNX_NAME=": unset). False: the run is none of these.
static bool lab_set(const std::string& run) {
    if (run.empty() || run[0] != '@') return false;
    const size_t eq = run.find('=');
    if (eq == std::string::npos || eq < 5 || run.compare(1, 4, "FNX_")) throw std::runtime_error("lanes_decode: @FNX_NAME=VALUE, not '" + run + "'");
    const std::string name = run.substr(1, eq - 1), value = run.substr(eq + 1);
    if ((value.empty() ? unsetenv(name.c_str()) : setenv(name.c_str(), value.c_str(), 1)) != 0) throw std::runtime_error("lanes_decode: " + run + ": " + std::strerror(errno));
    return true;
}
#if FNX_DS41
// The files that a run names, and how much it asks of them
static void lab_files(const std::string& run) {
    const size_t eq = run.find('=');
    const std::string kind = eq == std::string::npos ? "" : run.substr(0, eq);
    if (kind == "score") {
        const auto a = ds41_compare::score_args(run);
        if (size_t(a.first) + size_t(a.count) > ref_tokens(a.text.c_str()).size())
            throw std::runtime_error("score: targets past the end of " + a.text);
        return;
    }
    if (kind == "read") { (void) ref_tokens(run.c_str() + eq + 1); return; }
    if (kind == "turns") return;   // (its table is the run's own to look at)
    if (kind == "bulk" || kind == "parked") { (void) ref_tokens(run.c_str() + eq + 1); return; }
    if (kind == "line" && !fnx::ds41::read_line_option(true).how) throw std::runtime_error("FNX_DS41_READ_LINE=1 or 2");
    if (kind != "logits") {
        const auto lanes = (kind == "line" ? line_prompts(run) : lane_prompts(run)).size();
        if (lanes < 1 || lanes > size_t(fnx::MAXT)) throw std::runtime_error("a run of 1.." + std::to_string(fnx::MAXT) + " prompts");
        return;
    }
    std::vector<std::string> a;
    std::istringstream in(run.substr(eq + 1));
    for (std::string x; std::getline(in, x, ',');) a.push_back(x);
    if (a.size() != 4) throw std::runtime_error("logits=PROMPT.bin,CONT.lgr|last:N,T,OUT.lgr");
    const size_t tokens = ref_tokens(a[0].c_str()).size(), last = size_t(score_last(a[1]));
    (void) score_rows(a[2], fnx::MAXT);
    if (last ? last >= tokens : access(a[1].c_str(), R_OK) != 0) throw std::runtime_error(last ? "the prompt has " + std::to_string(tokens) + " tokens" : a[1] + ": " + std::strerror(errno));
    const size_t slash = a[3].rfind('/');
    if (const std::string folder = slash == std::string::npos ? "." : a[3].substr(0, slash + 1); access(folder.c_str(), W_OK)) throw std::runtime_error(folder + ": " + std::strerror(errno));
}
// All runs of a lab, before the model is loaded: a line that could not work ends here after a second, and not behind minutes of loading. Each run's settings are as the "@FNX_NAME=VALUE"s before it leave them, read by
// the functions that its Engine and the lab read them with later. Not looked at: what the file, the cards or the load decide, and settings that are a plain 0 or 1. In a process of its own, since some are read once.
// Returns 0, or the exit code; what is wrong goes to stderr.
static int lab_starts(const std::vector<std::string>& runs) {
    std::fflush(stdout), std::fflush(stderr);
    const pid_t child = fork();
    if (child < 0) throw std::runtime_error(std::string("lanes_decode: fork: ") + std::strerror(errno));
    if (!child) {
        std::string at = "what the load reads";
        int answer = 0;
        try {
            const auto load = fnx::ds41::load_options(0);
            const char* nodes = std::getenv("FNX_CPU_POOL_NODES");
            const int parts = nodes ? 1 + int(std::count(nodes, nodes + std::strlen(nodes), ',')) : 2;   // (not named: as many as the box has, which nobody knows here)
            (void) fnx::ds41::trace_calls_option();
            for (const auto& run : runs) {
                at = run;
                if (lab_set(run)) continue;
                lab_files(run);
                const auto on = [](const char* name) { return fnx::env_int(name, 0) == 1; };
                try {
                    const auto bulk = fnx::ds41::bulk_option(true, load.compact);
                    const auto has = fnx::ds41::stands(load.split, bulk, std::nullopt, std::nullopt, int(fnx::env_int("FNX_LANES", 1)));
                    fnx::ds41::window_fits(has.win, load.cpu_pool, on("FNX_DS41_SUM_FIRST"), on("FNX_DS41_DENSE_FAST") && has.fast && on("FNX_DS41_ATTN_MMA"));
                    if (load.cpu_pool) (void) fnx::ds41::service_option(parts), (void) fnx::ds41::adapting_option(load.adapt.swaps > 0);
                    fnx::ds41::settings_fit(fnx::ds41::tries_option(), fnx::ds41::tile_rows_option(), has);
                    (void) fnx::ds41::adapt_reset_option();
                } catch (const std::exception&) {
                    if (run.rfind("bulk=", 0) && run.rfind("turns=", 0) && run.rfind("line=", 0)) throw;   // (those say that they failed, and the lab goes on)
                }
                (void) lane_phase_timing();
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "lanes_decode: before the model is loaded: %s: %s\n", at.c_str(), e.what());
            answer = 2;
        }
        std::fflush(stderr), _exit(answer);
    }
    int status = 0;
    while (waitpid(child, &status, 0) < 0) if (errno != EINTR) throw std::runtime_error(std::string("lanes_decode: waitpid: ") + std::strerror(errno));
    return WIFEXITED(status) ? WEXITSTATUS(status) : 2;
}
#endif

static int lanes_decode(fnx::Model& m, const fnx::Mtp* mtp, int n, const std::vector<std::string>& runs, bool require_block) {
    const int K = (int) fnx::env_int("FNX_BDECODE_K", require_block ? 5 : 3);
    const int LK = (int) fnx::env_int("FNX_BDECODE_LK", 15);
    if (n < 1 || K < 1 || K >= fnx::MAXT) { std::fprintf(stderr, "lanes_decode: N >= 1, FNX_BDECODE_K 1..%d\n", fnx::MAXT - 1); return 2; }
    const auto policy = fnx::batch_drafts();
    if (policy == fnx::BatchDrafts::off) { std::fprintf(stderr, "lanes_decode: FNX_BATCH_DRAFTS is 0\n"); return 2; }
    bool failed = false;   // a run that compares found a difference: the others go on, and the exit code says so
#if FNX_DS41
    const bool phase_timing = lane_phase_timing();
    size_t run_number = 0;
#endif
    for (const auto& run : runs) {
        // "@NAME=VALUE" sets a setting for the runs after it ("@NAME=" unsets it): what an Engine reads when it is made can
        // be compared on one loaded model. What the model's load read stays as it was.
        if (lab_set(run)) {
            std::printf("lanes_decode set %s\n", run.c_str() + 1);
            std::fflush(stdout);
            continue;
        }
        // "logits=PROMPT.bin,CONT.lgr,T,OUT.lgr": mode logits on an Engine of its own, so one load scores the same forced text
        // under several settings.
        if (run.rfind("logits=", 0) == 0) {
            std::vector<std::string> a;
            std::istringstream in(run.substr(7));
            for (std::string x; std::getline(in, x, ',');) a.push_back(x);
            if (a.size() != 4) { std::fprintf(stderr, "lanes_decode: logits=PROMPT.bin,CONT.lgr|last:N,T,OUT.lgr, not '%s'\n", run.c_str()); return 2; }
            const int rows = score_rows(a[2], fnx::MAXT);   // (before an Engine is made for it)
            (void) score_last(a[1]);
            fnx::Engine e(m, lane_context({ref_tokens(a[0].c_str())}, 512), 1);
            std::vector<int> sizes;
            if (const int rc = run_logits(m, e, a[0].c_str(), a[1].c_str(), rows, a[3].c_str(), true, &sizes)) return rc;
            std::printf("lanes_decode logits %s: %d places, windows", a[3].c_str(), sizes[0]);
            for (size_t t = 1; t < sizes.size(); ++t) if (sizes[t]) std::printf(" %zu:%d", t, sizes[t]);
            std::printf("\n");
            std::fflush(stdout);
            continue;
        }
#if FNX_DS41
        // "parked=PROMPT.bin": the prompt's lane parked and brought back, on every card, against what it was
        if (run.rfind("parked=", 0) == 0) {
            const auto prompt = ref_tokens(run.substr(7).c_str());
            fnx::Engine e(m, lane_context({prompt}, 256), 1);
            bool same = false;
            std::printf("lanes_decode %s", e.park_compare(prompt, &same).c_str());
            failed = failed || !same;
            std::fflush(stdout);
            continue;
        }
        if (run.rfind("score=", 0) == 0) {
            const auto a = ds41_compare::score_args(run);
            if (a.mode == "bulk" &&
                (fnx::env_int("FNX_DS41_BULK_ROWS", 0) == 0 || a.first - 1 < fnx::env_int("FNX_DS41_BULK_LEAST", 64)))
                throw std::runtime_error("score: each bulk prefix must clear FNX_DS41_BULK_LEAST");
            fnx::Engine e(m, env_ctx(8192), 1);
            ds41_compare::score(e, m.cards.back().v1, a);
            std::fflush(stdout);
            continue;
        }
        if (run.rfind("read=", 0) == 0) {
            const auto text = ref_tokens(run.c_str() + 5);
            fnx::Engine e(m, env_ctx(8192), 1);
            if (fnx::env_flag("FNX_BDECODE_WARM")) e.warm_graphs();
            const auto start = std::chrono::steady_clock::now();
            e.prefill(text);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::printf("compare_read tokens=%zu seconds=%.6f tok_s=%.3f\n", text.size(), seconds, text.size() / seconds);
            std::fflush(stdout);
            continue;
        }
        // "bulk=PROMPT.bin": the prompt read in windows and in bulk (FNX_DS41_BULK_ROWS, chunks of FNX_DS41_BULK_SHARED rows at most), and how far apart
        // they leave the lane
        if (run.rfind("bulk=", 0) == 0) {
            const auto prompt = ref_tokens(run.substr(5).c_str());
            try {   // (the Model is whole after a failed read: the runs after this one go on)
                fnx::Engine e(m, lane_context({prompt}, 256), 1);
                double worst = 0;
                e.bulk_most = (int) fnx::env_int("FNX_DS41_BULK_SHARED", 0);
                std::printf("%s", e.bulk_compare(prompt, &worst).c_str());
                const bool resumed = fnx::env_int("FNX_DS41_BULK_AGAINST", 0) == 3 && worst > 0;
                if (resumed) std::printf("lanes_decode %s FAILED: a read taken up again leaves other bits\n", run.c_str());
                if (worst > 1) std::printf("lanes_decode %s FAILED: rows %.2f of their size apart, as far as rows of two texts\n", run.c_str(), worst);
                failed = failed || resumed || worst > 1;
            } catch (const std::exception& ex) {
                std::printf("lanes_decode %s FAILED: %s\n", run.c_str(), ex.what());
                failed = true;
            }
            std::fflush(stdout);
            continue;
        }
#endif
#if FNX_DS41
        if (run.rfind("line=", 0) == 0) {
            try {   // (as above)
                if (!line_run(m, run)) failed = true;
            } catch (const std::exception& ex) {
                std::printf("lanes_decode %s FAILED: %s\n", run.c_str(), ex.what());
                std::fflush(stdout);
                failed = true;
            }
            continue;
        }
        if (run.rfind("turns=", 0) == 0) {
            try {   // (as above)
                if (const int rc = turns_run(m, run)) return rc;
            } catch (const std::exception& ex) {
                std::printf("lanes_decode %s FAILED: %s\n", run.c_str(), ex.what());
                std::fflush(stdout);
                failed = true;
            }
            continue;
        }
#endif
        const auto prompts = lane_prompts(run);
        const int nl = (int) prompts.size();
        if (nl < 1 || nl > fnx::MAXT) {
            std::fprintf(stderr, "lanes_decode: a run of 1..%d prompts, not '%s'\n", fnx::MAXT, run.c_str());
            return 2;
        }
#if FNX_DS41
        ++run_number;
        std::optional<LaneDecodeTelemetry> telemetry;
        if (phase_timing) telemetry.emplace();
#endif
        fnx::Engine e(m, lane_context(prompts, n), nl);
        if (mtp) e.mtp_attach(*mtp);
#if FNX_DS41
        try {
            const auto drafts = fnx::env_int("FNX_BDECODE_DRAFTS", 1);
            if (drafts != 0 && drafts != 1) throw std::runtime_error("FNX_BDECODE_DRAFTS: 0 or 1");
            const auto arm_policy = drafts ? policy : fnx::BatchDrafts::lookup;
            if (const int rc = lanes_decode_run(e, run, prompts, n, K, drafts ? LK : 0, arm_policy, drafts && require_block, nullptr,
                                                telemetry ? &*telemetry : nullptr); rc == 3) failed = true;
            else if (rc) return rc;
        } catch (const std::exception& ex) {
            ask_after_fault(e, ex.what());
            throw;
        }
        if (fnx::env_int("FNX_DS41_CPU_TRACE_CALLS", 0) > 0) {
            if (e.in_flight()) throw std::runtime_error("lanes_decode: uncommitted tickets at pool report");
            fence_lane_cards(m.ds41_rt->plan.model, "lanes_decode: pool report drain");
            report_pool(e);
            if (telemetry) telemetry->report(e, "ordinary", run_number);
        }
        if (const auto most = fnx::env_int("FNX_DS41_ADAPT_CHECK", 0); most > 0)
            if (const auto line = fnx::ds41::adapt_check(*m.ds41_rt, m.g, int(most)); !line.empty()) std::printf("%s\n", line.c_str());
#else
        if (const int rc = lanes_decode_run(e, run, prompts, n, K, LK, policy, require_block)) return rc;
#endif
    }
    return failed ? 3 : 0;
}

extern "C" int fnx_run_cmd(fnx::Model* model, int argc, char** argv) {
    if (!model || !args_ok(argc, argv)) return 2;
    const std::string mode = argv[2];
    if (lab_mode(mode)) return lab_check(*model, argc, argv);
    fnx::Model& m = *model;

    // FNX_MAX_CTX: the context the engine allocates for (default 4096); FNX_LANES: lanes the K/V pool has room for
    std::optional<fnx::Mtp> mtp_mode;   // mode mtp's draft layer, made before the engine
    if (mode == "mtp" && argc >= 7) mtp_mode.emplace(m, argv[3], argc > 7 ? argv[7] : "");
    if (mode == "arena" && argc >= 7) mtp_mode.emplace(m, argv[5], argv[6]);
    if (mode == "park" && argc >= 9) mtp_mode.emplace(m, argv[6], argv[7]);
    if (mode == "reads" && argc >= 10) mtp_mode.emplace(m, argv[7], argv[8]);
    if (mode == "agent" && argc >= 9) mtp_mode.emplace(m, argv[6], argv[7]);
    if (mode == "splits" && argc >= 8) mtp_mode.emplace(m, argv[6], argv[7]);
    if (mode == "lanes_decode") {
        if (argc < 6) { std::fprintf(stderr, "lanes_decode needs DRAFT N RUN [RUN...]\n"); return 2; }
        const fnx::Mtp* mtp = nullptr;
        bool require_block = false;
#if FNX_DS41
        require_block = std::string(argv[3]) == "block";
#else
        const char* dv = std::getenv("FNX_DRAFT_VOCAB");
        mtp_mode.emplace(m, argv[3], dv ? dv : (FNX_NANO ? "" : FNX_DIR "/data/draft_vocab_en.bin"));
        mtp = &*mtp_mode;
#endif
        return lanes_decode(m, mtp, std::atoi(argv[4]), std::vector<std::string>(argv + 5, argv + argc), require_block);
    }
    fnx::Engine e(m, (int) fnx::env_int("FNX_MAX_CTX", 4096),
                  (int) fnx::env_int("FNX_LANES", 1));
#if FNX_DS41 // ds41 WP6b: lab commands get the same request counters as the serving path
    PoolReport pool_report{e};
#endif
    if (mode == "logits") {
        if (argc < 7 || (argc - 3) % 4) { std::fprintf(stderr, "logits needs PROMPT.bin CONT.lgr T OUT.lgr, once or more\n"); return 2; }
        for (int a = 3; a < argc; a += 4) {
            if (a > 3) e.use_lane(e.add_lane());
            if (const int r = run_logits(m, e, argv[a], argv[a + 1], score_rows(argv[a + 2], fnx::MAXT), argv[a + 3], fnx::env_flag("FNX_PREFILL"))) return r;
        }
        return 0;
    }
    if (mode == "kld") return run_kld(m, e, argc, argv);
    if (mode == "mtp") {
        if (argc < 7) { std::fprintf(stderr, "mtp needs RT_DIR REF.bin N K\n"); return 2; }
        const fnx::Mtp& mtp = *mtp_mode;
        e.mtp_attach(mtp);
        const std::vector<int> prompt = ref_tokens(argv[4]);
        const int n_gen = std::atoi(argv[5]), K = std::atoi(argv[6]);
        if (K < 1 || K + 1 > fnx::MAXT) { std::fprintf(stderr, "K: 1..%d\n", fnx::MAXT - 1); return 2; }
        const int LK = argc > 8 ? std::atoi(argv[8]) : 0, LNG = 3;   // lookup drafts (0: off), n-gram length
        if (LK < 0 || LK + 1 > fnx::MAXT) { std::fprintf(stderr, "LOOKUP_K: 0..%d\n", fnx::MAXT - 1); return 2; }
        // the prompt: all but its last token through the prompt path (the draft layer reading each row with the token
        // after it), then the last token through a window, the draft layer reading its row with the first generated.
        // FNX_PREFILL=0: the whole prompt in windows, each followed by the draft layer over its rows
        std::vector<int> out;
        int p = 0, T = 0, d = -1;
        const bool batched = fnx::env_int("FNX_PREFILL", 1) != 0;
        const auto t_read = std::chrono::steady_clock::now();
        if (batched && prompt.size() > 1) {
            e.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1), prompt.back());
            p = e.pos();
            T = 1;
            out = e.window({prompt.back()});
            d = e.draft(1, true, 0, {out.back()}, p);
        } else
        for (size_t i = 0; i < prompt.size(); i += fnx::MAXT) {
            std::vector<int> w(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + fnx::MAXT));
            p = e.pos();
            T = (int) w.size();
            out = e.window(w);
            std::vector<int> next(w.begin() + 1, w.end());
            next.push_back(i + T < prompt.size() ? prompt[i + T] : out.back());
            d = e.draft(T, true, 0, next, p);
        }
        {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_read).count();
            std::fprintf(stderr, "prompt: %zu tokens in %.2f s (%.0f tok/s, %s)\n", prompt.size(), s, prompt.size() / s,
                         batched ? "prompt path" : "windows");
        }
        // the chain from the last row: K drafts in all
        double dwall = 0, dgpu = 0;
        long dcalls = 0;
        auto chain = [&](int d1, int src_row, int cell0) {
            std::vector<int> drafts{d1};
            for (int j = 1; j < K; ++j) {
                drafts.push_back(e.draft(1, false, j == 1 ? src_row : 0, {drafts.back()}, cell0 + j));
                dwall += e.last_draft_ms;
                dgpu += e.last_draft_gpu_ms;
                ++dcalls;
            }
            return drafts;
        };
        std::vector<int> got{out.back()};
        // the LK tokens after the latest earlier place of the last LNG tokens of prompt + got, if its first is d1
        auto lookup = [&](int d1) {
            std::vector<int> ctx(prompt);
            ctx.insert(ctx.end(), got.begin(), got.end());
            std::vector<int> r;
            if (LK == 0 || (int) ctx.size() <= LNG) return r;
            const size_t n0 = ctx.size() - LNG;
            for (size_t st = n0; st-- > 0;)
                if (std::equal(ctx.begin() + st, ctx.begin() + st + LNG, ctx.begin() + n0)) {
                    if (st + LNG < ctx.size() && ctx[st + LNG] == d1)
                        r.assign(ctx.begin() + st + LNG, ctx.begin() + std::min(ctx.size(), st + LNG + LK));
                    break;
                }
            return r;
        };
        int lookups = 0;
        std::vector<double> round_ms;
        std::vector<int> round_tok;
        std::vector<int> drafts = lookup(d);
        if (drafts.empty()) drafts = chain(d, T - 1, p + T - 1);
        int rounds = 0;
        long accepted = 0;
        std::vector<long> tried(K, 0), hit(K, 0);   // draft j: rounds that reached it, rounds that accepted it
        double verify_ms = 0, verify_gpu = 0, draft_ms = 0, head_ms = 0;
        std::vector<int> rows_hist(fnx::MAXT + 1, 0);   // verify windows by their rows
        const auto t0 = std::chrono::steady_clock::now();
        while ((int) got.size() <= n_gen) {
            std::vector<int> rows{got.back()};
            rows.insert(rows.end(), drafts.begin(), drafts.end());
            p = e.pos();
            const auto r0 = std::chrono::steady_clock::now();
            const std::vector<int> o = e.verify(rows);
            int n = 1;
            while (n < (int) rows.size() && rows[n] == o[n - 1]) ++n;
            e.commit(n);
            verify_ms += e.last_ms;
            verify_gpu += e.last_gpu_ms;
            ++rows_hist[rows.size()];
            ++rounds;
            accepted += n - 1;
            if ((int) rows.size() - 1 == K)
                for (int j = 0; j < K && j < n; ++j) {
                    ++tried[j];
                    if (j < n - 1) ++hit[j];
                }
            got.insert(got.end(), o.begin(), o.begin() + n);
            const auto d0 = std::chrono::steady_clock::now();
            const int d1 = e.draft(n, true, 0, std::vector<int>(o.begin(), o.begin() + n), p);
            head_ms += e.last_draft_ms;
            drafts = lookup(d1);
            if (!drafts.empty()) ++lookups;
            else drafts = chain(d1, n - 1, p + n - 1);
            const auto d2 = std::chrono::steady_clock::now();
            draft_ms += std::chrono::duration<double, std::milli>(d2 - d0).count();
            round_ms.push_back(std::chrono::duration<double, std::milli>(d2 - r0).count());
            round_tok.push_back(n);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("generated:");
        for (int t : got) std::printf(" %d", t);
        std::printf("\nmtp K=%d: %d rounds, %zu tokens, %.2f per round (drafts accepted %.1f%%), verify %.2f ms + drafts %.2f ms per round, "
                    "%.1f tok/s\n", K, rounds, got.size() - 1, (got.size() - 1.0) / rounds, 100.0 * accepted / ((double) rounds * K),
                    verify_ms / rounds, draft_ms / rounds, (got.size() - 1.0) * 1000.0 / ms);
        std::printf("draft step (one row): %.3f ms wall, %.3f ms GPU\n", dwall / (dcalls ? dcalls : 1), dgpu / (dcalls ? dcalls : 1));
        // a round: the verify window, then the draft layer over its accepted rows (the first draft), then the chain's
        // further drafts (or a lookup); the rest is the host between them
        std::printf("per round: verify %.2f ms wall (%.2f GPU), first draft %.2f ms, chain %.2f ms (%.2f steps), host %.2f ms; "
                    "verify windows by rows:", verify_ms / rounds, verify_gpu / rounds, head_ms / rounds, dwall / rounds,
                    (double) dcalls / rounds, (ms - verify_ms - draft_ms) / rounds);
        for (int t = 1; t <= fnx::MAXT; ++t)
            if (rows_hist[(size_t) t]) std::printf(" %d:%d", t, rows_hist[(size_t) t]);
        std::printf("\n");
        {   // the best stretch of at least 64 tokens: consecutive rounds, tokens over their wall time
            double best = 0;
            for (size_t a = 0; a < round_ms.size(); ++a) {
                double ms_ = 0;
                int tk = 0;
                for (size_t b = a; b < round_ms.size(); ++b) {
                    ms_ += round_ms[b];
                    tk += round_tok[b];
                    if (tk >= 64) {
                        best = std::max(best, tk * 1000.0 / ms_);
                        break;
                    }
                }
            }
            std::printf("lookup drafts in %d of %d rounds; best 64-token stretch %.1f tok/s\n", lookups, rounds, best);
        }
        std::printf("per step (given the steps before were accepted):");
        for (int j = 0; j < K; ++j) std::printf(" %.2f", tried[j] ? (double) hit[j] / tried[j] : 0.0);
        std::printf("\n");
        if (const std::vector<unsigned long long> pc = e.probe_counts(); !pc.empty() && pc[3] > 0) {
            std::printf("prefetch probe: %llu layer-windows, distinct experts a layer-window: picked %.2f, guessed %.2f, both %.2f "
                        "(%.1f%% of the picked guessed)\n",
                        pc[3], (double) pc[0] / pc[3], (double) pc[1] / pc[3], (double) pc[2] / pc[3], 100.0 * pc[2] / pc[0]);
            if (pc[4] > 0)
                std::printf("prefetch probe, experts in RAM: picked and not in a slot %.2f a layer-window, %.1f%% of them guessed; "
                            "guessed, not picked, not in a slot (wasted copies) %.2f\n",
                            (double) pc[4] / pc[3], 100.0 * pc[5] / pc[4], (double) pc[6] / pc[3]);
        }
        // FNX_ROUTE_COUNT=1 with FNX_ROUTE_FILE=path: the run's expert tallies (sfnx's format)
        if (const char* rf = std::getenv("FNX_ROUTE_FILE")) {
            const std::vector<unsigned> v = e.route_counts();
            std::FILE* f = std::fopen(rf, "wb");
            if (v.empty() || !f || std::fwrite(v.data(), 4, v.size(), f) != v.size() || std::fclose(f) != 0) {
                std::fprintf(stderr, "FNX_ROUTE_FILE %s: no tallies (FNX_ROUTE_COUNT=1?) or not written\n", rf);
                return 1;
            }
        }
        // FNX_ROUTE_TRACE=M with FNX_ROUTE_TRACE_FILE=path: decode's picks in order
        if (const char* tf = std::getenv("FNX_ROUTE_TRACE_FILE")) {
            const std::vector<unsigned> v = e.route_trace();
            std::FILE* f = std::fopen(tf, "wb");
            if (v.empty() || !f || std::fwrite(v.data(), 4, v.size(), f) != v.size() || std::fclose(f) != 0) {
                std::fprintf(stderr, "FNX_ROUTE_TRACE_FILE %s: no trace (FNX_ROUTE_TRACE=M?) or not written\n", tf);
                return 1;
            }
        }
        std::printf("rounds %d\n", rounds);
        return 0;
    }
    const std::vector<int> toks = ref_tokens(argv[3]);
    if (mode == "whole") return run_whole(m, e, toks, argc, argv);
    if (mode == "check") {
        if (argc < 5) { std::fprintf(stderr, "check needs REF.bin OUT.bin [W]\n"); return 2; }
        long long w_in = 5;
        if (argc > 5 && (!fnx::parse_whole(argv[5], w_in) || w_in < 1 || w_in > fnx::MAXT))
            throw std::runtime_error("check: window: want a whole number of rows 1.." + std::to_string(fnx::MAXT) + ", got '" + std::string(argv[5]) + "'");
        const int W = (int) w_in;
        std::FILE* out = std::fopen(argv[4], "wb");
        if (!out) { std::perror(argv[4]); return 1; }
        const std::string out_path = argv[4];
        e.dump = [&](const std::string& name, int layer, int T, int n, const std::vector<float>& v) {
            const std::string full = layer >= 0 ? name + "-" + std::to_string(layer) : name;
            const uint32_t nl = (uint32_t) full.size(), nd = 2;
            const int64_t ne[2] = {n, T};
            std::fwrite(&nl, 4, 1, out);
            std::fwrite(full.data(), 1, nl, out);
            std::fwrite(&nd, 4, 1, out);
            std::fwrite(ne, 8, 2, out);
            std::fwrite(v.data(), 4, v.size(), out);
            if (std::ferror(out)) throw std::runtime_error("check: " + out_path + " write failed");
        };
        std::vector<int> next;
        for (size_t i = 0; i < toks.size(); i += W) {
            std::vector<int> w(toks.begin() + i, toks.begin() + std::min(toks.size(), i + W));
            const std::vector<int> o = e.window(w);
            next.insert(next.end(), o.begin(), o.end());
            std::printf("window at %zu: %zu rows in %.1f ms\n", i, w.size(), e.last_ms);
        }
        if (std::fclose(out) != 0) throw std::runtime_error("check: " + out_path + ": close failed (a buffered write did not reach the disk)");
        std::printf("greedy next token per row:");
        for (int t : next) std::printf(" %d", t);
        std::printf("\n");
    } else if (mode == "spec") {
        if (argc < 6) { std::fprintf(stderr, "spec needs GEN.txt K\n"); return 2; }
        std::vector<int> ref;
        {
            std::ifstream f(argv[4]);
            std::string word;
            if (!(f >> word) || word != "generated:") { std::fprintf(stderr, "%s: not gen's output\n", argv[4]); return 2; }
            for (int t; f >> t;) ref.push_back(t);
        }
        const int K = std::atoi(argv[5]);
        const double bad = argc > 6 ? std::atof(argv[6]) / 100.0 : 0.0;
        if (K < 0 || K + 1 > fnx::MAXT) { std::fprintf(stderr, "K: 0..%d\n", fnx::MAXT - 1); return 2; }
        std::vector<int> o;
        for (size_t i = 0; i < toks.size(); i += fnx::MAXT) {
            std::vector<int> w(toks.begin() + i, toks.begin() + std::min(toks.size(), i + fnx::MAXT));
            o = e.window(w);
        }
        std::vector<int> got{o.back()};
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        int windows = 0;
        double ms = 0;
        while (got.size() + K + 1 <= ref.size()) {
            const size_t i = got.size() - 1;   // got[i] = ref[i]: this window's row 0
            std::vector<int> rows{got.back()};
            for (int j = 1; j <= K; ++j) rows.push_back(ref[i + j]);
            if (K > 0 && u(rng) < bad) rows[1 + (int) (u(rng) * K)] ^= 1;
            const std::vector<int> out = e.verify(rows);
            int n = 1;
            while (n < (int) rows.size() && rows[n] == out[n - 1]) ++n;
            e.commit(n);
            ms += e.last_ms;
            ++windows;
            for (int j = 0; j < n; ++j) got.push_back(out[j]);
        }
        size_t same = 0;
        while (same < got.size() && same < ref.size() && got[same] == ref[same]) ++same;
        std::printf("spec K=%d bad=%.0f%%: %d windows, %zu tokens (%.2f per window), %.2f ms per window, %.1f tok/s; "
                    "%zu of %zu tokens match the reference\n", K, bad * 100, windows, got.size() - 1,
                    (got.size() - 1.0) / windows, ms / windows, (got.size() - 1.0) * 1000.0 / ms, same, got.size());
        return same == got.size() ? 0 : 1;
    } else if (mode == "ahead") {
        // the reference's rows C .. C + N - 1 in plain windows, then on a fresh sequence in windows whose last rows are often
        // wrong (cut back at the commit), most with a guess started behind them: the rows that follow, those with wrong
        // ones after them, or wrong from the first (Engine::ahead). Wherever a row stood, its logits are the plain ones.
        // Near the end of a K/V page every window has a long guess that runs into the next. Let go, it keeps no page: the
        // lane holds those its rows fill and no other is missing from the pool (the last stage's process compares its own
        // with these at every commit), and the conversation saved there and brought back goes on with the plain logits
        if (argc < 6) { std::fprintf(stderr, "ahead needs C N\n"); return 2; }
        const int C = std::atoi(argv[4]), n = std::atoi(argv[5]);
        if (!e.can_ahead()) { std::fprintf(stderr, "ahead: FNX_AHEAD=1 on the first of two processes (FNX_LAYERS), two window slots\n"); return 2; }
        if (C < 1 || n < 1 || C + n + 2 * fnx::MAXT > e.max_ctx()) { std::fprintf(stderr, "ahead: C and N of 1 or more, within FNX_MAX_CTX\n"); return 2; }
        std::mt19937 rng(argc > 6 ? (unsigned) std::atoi(argv[6]) : 1u);
        auto pick = [&](int k) { return (int) (rng() % (unsigned) k); };
        auto tok = [&](int i) { return toks[(size_t) i % toks.size()]; };
        auto rows = [&](int i, int T, int good) {   // the rows from position i, those from `good` on wrong
            std::vector<int> w;
            for (int t = 0; t < T; ++t) w.push_back(t < good ? tok(i + t) : 1000 + pick(100000));
            return w;
        };
        std::vector<std::string> want((size_t) n);
        auto logits = [&](int T) {
            const std::vector<float> l = e.last_logits(T);
            const size_t b = l.size() / (size_t) T * sizeof(float);
            std::vector<std::string> out;
            for (int t = 0; t < T; ++t) out.emplace_back((const char*) l.data() + (size_t) t * b, b);
            return out;
        };
        std::vector<int> head;
        for (int i = 0; i < C; ++i) head.push_back(tok(i));
        e.prefill(head, tok(C));
        for (int i = 0; i < n;) {
            const int T = std::min(n - i, 1 + pick(fnx::MAXT));
            e.verify(rows(C + i, T, T));
            const std::vector<std::string> l = logits(T);
            for (int t = 0; t < T; ++t) want[(size_t) (i + t)] = l[(size_t) t];
            e.commit(T);
            i += T;
        }
        e.reset();
        e.prefill(head, tok(C));
        int windows = 0, kept = 0, dropped = 0, bad = 0, first = -1, past = 0, saved = 0, pages_off = 0;
        const int all_pages = e.free_pages() + e.lane_pages(e.lane());
        std::vector<int> w, g;
        int good = 0, ggood = 0;
        bool launched = false;
        auto make = [&](int i, std::vector<int>& r, int& stand, bool wrong) {   // a window from row i: how many of its rows stand
            const int T = 1 + pick(pick(2) ? fnx::MAXT : 4);
            stand = wrong ? 0 : std::min(n - i, pick(3) ? T : 1 + pick(T));
            r = rows(C + i, T, stand);
        };
        for (int i = 0; i < n;) {
            if (!launched) {
                make(i, w, good, false);
                e.verify_launch(w);
            }
            const int T = (int) w.size(), page_left = fnx::KVP_POS - e.pos() % fnx::KVP_POS;
            const bool whole = good == T && i + T < n, page_end = page_left <= 2 * fnx::MAXT;
            g.clear();
            if (page_end || pick(8)) {
                make(i + T, g, ggood, !whole || (page_end ? pick(4) : !pick(4)));
                if (page_end && (!whole || ggood == 0)) g = rows(C + i + T, fnx::MAXT, 0);
                if (!e.ahead(g)) { std::fprintf(stderr, "ahead: refused behind %d rows at %d\n", T, i); return 1; }
            }
            e.verify_finish();
            const std::vector<std::string> l = logits(T);
            for (int t = 0; t < good; ++t)
                if (l[(size_t) t] != want[(size_t) (i + t)] && ++bad == 1) first = i + t;
            launched = whole && !g.empty() && ggood > 0;
            const int ran_to = e.pos() + T + (int) g.size();
            e.commit(good, launched);
            kept += launched, dropped += !g.empty() && !launched, ++windows;
            if (!launched) {
                const int held = e.lane_pages(e.lane());
                pages_off += held != e.pos() / fnx::KVP_POS + 1 || held + e.free_pages() != all_pages;
                if (!g.empty() && ran_to / fnx::KVP_POS > e.pos() / fnx::KVP_POS && past++ % 2 == 0) {
                    const auto s = e.save_state(true);
                    e.reset();
                    e.load_state(*s);
                    ++saved;
                }
            }
            i += good;
            if (launched) w = g, good = ggood;
        }
        std::printf("ahead: %d rows in %d windows, %d guesses kept, %d dropped: %d rows with other logits than plain windows'", n, windows, kept, dropped, bad);
        if (bad) std::printf(" (the first: row %d)", first);
        std::printf("; %d dropped past the end of a page, %d of them saved and brought back: %d times other pages than the rows fill\n", past, saved, pages_off);
        return bad || pages_off || !kept || !dropped || !saved ? 1 : 0;
    } else if (mode == "arena") {
        // the second lane's block (recurrent states, raw keys) goes on lent pages when the pool has none for it (FNX_ARENA=1,
        // FNX_ARENA_BASE_PAGES 2, FNX_LANES 1): both lanes' rows, then again after a reset of both and all the arena can
        // give back, with more lent for a longer conversation, and after that one's end. The same logits every time: no
        // expert is copied over the lane's states, and no state is written over an expert.
        // Then the first use of pages just lent: a conversation in the pool's own two goes on past them in one window, whose
        // rows write there at once, and whose draft (DRAFT) reads the draft layer's cells there, which nobody has written; a
        // second window reads what the first wrote. Meanwhile, and as the lane is made, every card's default stream is kept
        // busy for longer than a window takes: zeros left to that one would come after the rows, and the draft would read
        // expert weights
        if (argc < 5) { std::fprintf(stderr, "arena needs N\n"); return 2; }
        const int n = std::atoi(argv[4]);
        if (n < 1 || n + 9000 > e.max_ctx()) { std::fprintf(stderr, "arena: N of 1 or more, within FNX_MAX_CTX past 9000\n"); return 2; }
        if (mtp_mode) e.mtp_attach(*mtp_mode);
        struct Busy {   // two host calls of 60 ms queued on each card's default stream at any time
            std::atomic<bool> stop{false};
            std::atomic<int> done[fnx::NCARD] = {};
            std::thread th;
            static void nap(void* p) {
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
                ++*static_cast<std::atomic<int>*>(p);
            }
            Busy() {
                th = std::thread([this] {
                    int sent[fnx::NCARD] = {};
                    while (!stop) {
                        for (int c = 0; c < fnx::NCARD; ++c)
                            for (; sent[c] - done[c] < 2; ++sent[c])
                                if (cudaSetDevice(c) != cudaSuccess || cudaLaunchHostFunc(nullptr, nap, &done[c]) != cudaSuccess) return;
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    for (int c = 0; c < fnx::NCARD; ++c)
                        if (cudaSetDevice(c) == cudaSuccess) (void) cudaDeviceSynchronize();
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            ~Busy() {
                stop = true;
                th.join();
            }
        };
        auto busy = std::make_unique<Busy>();
        const int two = e.add_lane();
        int lent = 0;
        for (const int s : e.arena_lent()) lent = std::max(lent, s);
        if (!lent) { std::fprintf(stderr, "arena: the second lane's block fits the pool's own pages: FNX_ARENA=1 with fewer (FNX_ARENA_BASE_PAGES)\n"); return 2; }
        auto said = [&](int lane, int C) {   // rows C .. C + N - 1 of the lane's own rotation of the prompt, read from the start: their logits
            auto tok = [&](int i) { return toks[(size_t) (i + 31 * lane) % toks.size()]; };
            e.use_lane(lane);
            e.reset();
            std::vector<int> head;
            for (int i = 0; i < C; ++i) head.push_back(tok(i));
            e.prefill(head, tok(C));
            busy.reset();
            std::string out;
            for (int i = 0; i < n;) {
                std::vector<int> w;
                while ((int) w.size() < fnx::MAXT && i < n) w.push_back(tok(C + i++));
                e.verify(w);
                const std::vector<float> l = e.last_logits((int) w.size());
                out.append((const char*) l.data(), l.size() * sizeof(float));
                e.commit((int) w.size());
            }
            return out;
        };
        const std::string b = said(two, 300), a = said(0, 700);
        int bad = 0;
        auto again = [&](const char* when) {
            const bool same_b = said(two, 300) == b, same_a = said(0, 700) == a, still_b = said(two, 300) == b;
            std::printf("arena: %s: the lane with the lent block %s, the other %s\n", when, same_b && still_b ? "the same" : "DIFFERS", same_a ? "the same" : "DIFFERS");
            bad += !same_a + !same_b + !still_b;
        };
        auto give_back = [&] {
            for (const int lane : {0, two}) e.use_lane(lane), e.reset();
            e.arena_reclaim(0.0);
        };
        again("as made");
        give_back();
        again("reset, all given back");
        (void) said(0, 9000);
        e.arena_reclaim(0.0);
        {
            const bool same = said(two, 300) == b;
            std::printf("arena: beside a conversation of 9,000 tokens: %s\n", same ? "the same" : "DIFFERS");
            bad += !same;
        }
        give_back();
        again("given back once more");
        auto first_use = [&](bool held) {
            give_back();
            e.use_lane(0);
            constexpr int C = 2 * fnx::KVP_POS - 4;
            auto tok = [&](int i) { return toks[(size_t) i % toks.size()]; };
            std::vector<int> head;
            for (int i = 0; i < C; ++i) head.push_back(tok(i));
            e.prefill(head, tok(C));
            auto window = [&](int from) {
                std::vector<int> w;
                for (int i = 0; i < fnx::MAXT; ++i) w.push_back(tok(from + i));
                e.verify(w);
            };
            const std::vector<int> before = e.arena_lent();
            if (held) busy = std::make_unique<Busy>();
            std::string out;
            window(C);
            if (e.arena_lent() == before) throw std::runtime_error("arena: no page was lent for the window (FNX_ARENA_BASE_PAGES=2)");
            e.commit(fnx::MAXT);
            if (mtp_mode) {
                (void) e.draft(1, true, fnx::MAXT - 1, {tok(C + fnx::MAXT)}, e.pos() - 1, nullptr, true);
                for (const auto& c : e.last_draft_cands) out.append((const char*) &c.first, sizeof(float)), out.append((const char*) &c.second, sizeof(int));
            }
            window(C + fnx::MAXT);
            busy.reset();
            const std::vector<float> l = e.last_logits(fnx::MAXT);
            out.append((const char*) l.data(), l.size() * sizeof(float));
            e.commit(fnx::MAXT);
            return out;
        };
        const std::string calm = first_use(false);
        int late = 0;
        for (int k = 0; k < 6; ++k) late += first_use(true) != calm;
        std::printf("arena: the first window%s on pages just lent, 6 times with the default streams busy: %d of them other than with those idle\n",
                    mtp_mode ? " and draft" : "", late);
        return bad || late ? 1 : 0;
    } else if (mode == "splits") {
        // One graph of four rows serves whatever lanes come and however the rows are split between them (FNX_GRAPH_BY_ROWS), by a table that is written anew for every window here: A 3 + B 1, C 2 + A 2, A 4, ROUNDS
        // times over. Some of a lane's rows are taken back, wrong ones as a refused draft is; every second row has penalties; each lane drafts from the rows it kept and once more from that draft, with
        // FNX_DRAFT_LANES=1 both lanes in one call in every other round. The lanes start just before a K/V page's end, and four positions are a block. For the middle third a conversation of LONG tokens takes room
        // from the experts, which are in RAM meanwhile. In the end the lanes' states, as this process's cards hold them, and sixteen rows more of each lane alone, which read the last stage's as well. Every line but
        // the last is the same for both settings
        if (argc < 8) { std::fprintf(stderr, "splits needs ROUNDS LONG DRAFT VOCAB\n"); return 2; }
        const int rounds = std::atoi(argv[4]), far = std::atoi(argv[5]);
        constexpr int P = fnx::KVP_POS;
        if (rounds < 3 || far < P || far + 1 > e.max_ctx() || 4 * P + 9 * rounds + fnx::MAXT > e.max_ctx()) {
            std::fprintf(stderr, "splits: ROUNDS of 3 or more, LONG of %d or more, within FNX_MAX_CTX\n", P);
            return 2;
        }
        e.mtp_attach(*mtp_mode);
        const int second = e.add_lane(), third = e.add_lane(), guest = e.add_lane();
        const int lane[3] = {0, second, third}, from[3] = {2 * P - 7, 3 * P - 3, P - 5};
        const auto tok = [&](int who, int at) { return toks[(size_t) (at + 97 * who) % toks.size()]; };
        const auto read = [&](int l, int who, int n) {
            std::vector<int> t;
            for (int i = 0; i < n; ++i) t.push_back(tok(who, i));
            e.use_lane(l);
            e.reset();
            e.prefill(t, tok(who, n));
        };
        struct Sum {   // FNV-1a
            uint64_t h = 14695981039346656037ull;
            void add(const void* p, size_t n) {
                for (size_t i = 0; i < n; ++i) h = (h ^ ((const unsigned char*) p)[i]) * 1099511628211ull;
            }
            void add(const std::vector<float>& l) { add(l.data(), l.size() * sizeof(float)); }
            void add(const std::vector<std::pair<float, int>>& c) {
                for (const auto& k : c) add(&k.first, sizeof k.first), add(&k.second, sizeof k.second);
            }
        };
        const auto lent = [&] {   // the slots that this process's cards have given up
            const std::vector<int> v = e.arena_lent();
            return std::accumulate(v.begin(), v.begin() + (long) std::min(v.size(), (size_t) fnx::NCARD), 0);
        };
        for (int i = 0; i < 3; ++i) read(lane[i], i, from[i]);
        const unsigned long long before = e.captures_batched;
        const std::vector<std::vector<std::pair<int, int>>> kinds = {{{0, 3}, {1, 1}}, {{2, 2}, {0, 2}}, {{0, 4}}};   // who, and how many rows
        const char* const names[] = {"A 3 + B 1", "C 2 + A 2", "A 4"};
        int away = 0, taken_back = 0, pages = 0;
        for (int r = 0; r < rounds; ++r) {
            if (r == rounds / 3) {
                const int had = lent();
                read(guest, 3, far);
                away = lent() - had;
            }
            if (r == 2 * rounds / 3) e.use_lane(guest), e.reset(), e.arena_reclaim(0.0);
            for (size_t k = 0; k < kinds.size(); ++k) {
                std::vector<int> lanes, counts, tokens, keep, at;
                fnx::Engine::Penalties pen;
                for (const auto& [who, n] : kinds[k]) {
                    const int pos = e.lane_pos(lane[who]), kept = n - (r + who + (int) k) % n;
                    lanes.push_back(lane[who]), counts.push_back(n), keep.push_back(kept), at.push_back(pos);
                    taken_back += n - kept, pages += pos / P != (pos + n - 1) / P;
                    for (int j = 0; j < n; ++j) {
                        tokens.push_back(j < kept ? tok(who, pos + j) : tok(who + 5, pos + j));
                        fnx::Engine::Penalties::Row row;
                        if ((j + r) % 2) {
                            row.repeat = 1.1f, row.freq = 0.2f, row.present = 0.3f;
                            for (int b = 0; b < 24; ++b) {
                                const int t = tok(who, pos + j - b);
                                const auto was = std::find_if(row.counts.begin(), row.counts.end(), [&](const auto& c) { return c.first == t; });
                                if (was != row.counts.end()) ++was->second;
                                else row.counts.emplace_back(t, 1);
                            }
                        }
                        pen.rows.push_back(row);
                    }
                }
                const int T = (int) tokens.size();
                (void) e.verify_rows(lanes, counts, tokens);
                Sum logits, picks, drafts;
                logits.add(e.last_logits(T));
                for (const auto& row : e.top_tokens(T, pen)) picks.add(row);
                e.commit_rows(keep);
                std::vector<fnx::Engine::DraftAsk> asks;   // as BatchDecoder has them
                for (size_t i = 0, row = 0; i < lanes.size(); row += (size_t) counts[i++]) {
                    fnx::Engine::DraftAsk a;
                    a.lane = lanes[i], a.src = (int) row, a.pos0 = at[i], a.pen = !pen.rows[row].counts.empty(), a.row = pen.rows[row];
                    for (int j = 1; j <= keep[i]; ++j) a.tokens.push_back(tok(kinds[k][i].first, at[i] + j));
                    asks.push_back(std::move(a));
                }
                const auto add = [&](int t, const std::vector<std::pair<float, int>>& c) { drafts.add(&t, sizeof t), drafts.add(c); };
                if (fnx::Engine::drafts_lanes() && r % 2 == 0) {
                    const std::vector<fnx::Engine::Drafted> got = e.draft_lanes(asks, true, true);
                    int last = -1;   // a lane's last row in that call: the next draft goes on from it
                    for (size_t i = 0; i < asks.size(); ++i) {
                        add(got[i].tok, got[i].cands);
                        last += keep[i];
                        asks[i].src = last, asks[i].pos0 += keep[i], asks[i].tokens = {got[i].tok};
                    }
                    for (const auto& d : e.draft_lanes(asks, false, true)) add(d.tok, d.cands);
                } else
                    for (const auto& a : asks) {
                        e.use_lane(a.lane);
                        const int n = (int) a.tokens.size(), first = e.draft(n, true, a.src, a.tokens, a.pos0, a.pen ? &a.row : nullptr, true);
                        add(first, e.last_draft_cands);
                        const int second_one = e.draft(1, false, n - 1, {first}, a.pos0 + n, a.pen ? &a.row : nullptr, true);
                        add(second_one, e.last_draft_cands);
                    }
                std::printf("splits: round %d, %s: logits %016" PRIx64 ", candidates %016" PRIx64 ", drafts %016" PRIx64 "\n", r, names[k], logits.h, picks.h, drafts.h);
            }
        }
        for (int i = 0; i < 3; ++i) {
            e.use_lane(lane[i]);
            const int pos = e.pos();
            Sum held, more;
            const auto s = e.save_state(true);
            for (size_t c = 0; c < s->host.size(); ++c)
                if (s->host[c]) held.add(s->host[c], s->bytes[c]);
            std::vector<int> t;
            for (int j = 0; j < fnx::MAXT; ++j) t.push_back(tok(i, pos + j));
            e.verify(t);
            more.add(e.last_logits(fnx::MAXT));
            e.commit(fnx::MAXT);
            std::printf("splits: lane %c at %d: its state here %016" PRIx64 ", the logits of 16 rows more %016" PRIx64 "\n", 'A' + i, pos, held.h, more.h);
        }
        std::printf("splits: %d rows taken back, %d lanes' rows over a page's end, %d experts' slots more away in the middle third, drafts %s\n", taken_back, pages, away,
                    fnx::Engine::drafts_lanes() ? "together and lane by lane" : "lane by lane");
        std::printf("splits: %llu graphs recorded for %d windows of three splits\n", e.captures_batched - before, 3 * rounds);
        return taken_back && pages && away > 0 ? 0 : 1;
    } else if (mode == "stopped") {
        // a read its progress ends (a client gone, the way given to a shorter request) leaves the lane with what was read and
        // the pages of that, in both processes (the last checks its count: PK_PAGES); the rest is there for another lane at once
        if (argc < 6) { std::fprintf(stderr, "stopped needs C N\n"); return 2; }
        if (!fnx::procs()) { std::fprintf(stderr, "stopped: two processes (one takes its pages pass by pass)\n"); return 2; }
        const int C = std::atoi(argv[4]), n = std::atoi(argv[5]);
        if (C < 1 || n < 1 || C + n + 1 > e.max_ctx()) { std::fprintf(stderr, "stopped: C and N of 1 or more, within FNX_MAX_CTX\n"); return 2; }
        auto tok = [&](int i) { return toks[(size_t) i % toks.size()]; };
        std::vector<int> prompt;
        for (int i = 0; i < C; ++i) prompt.push_back(tok(i));
        auto rows_from = [&](int at) {   // N of the text's from `at` on: their logits
            std::string out;
            for (int i = 0; i < n;) {
                std::vector<int> w;
                while ((int) w.size() < fnx::MAXT && i < n) w.push_back(tok(at + i++));
                e.verify(w);
                const std::vector<float> l = e.last_logits((int) w.size());
                out.append((const char*) l.data(), l.size() * sizeof(float));
                e.commit((int) w.size());
            }
            return out;
        };
        auto rows = [&] { return rows_from(C); };
        const int two = e.add_lane(), all = e.free_pages();
        int reports = 0, bad = 0;
        // a prompt of no tokens on a lane that has read nothing: the last process is told of no pass, so neither takes a page for
        // it, and the next windows go through both
        e.prefill({}, tok(0));
        const int none = e.lane_pages(0);
        const std::string after_none = rows_from(0);
        e.reset();
        const bool as_ever = after_none == rows_from(0);
        e.reset();
        std::printf("stopped: a prompt of no tokens: %d pages held%s; the windows after it %s\n", none, none ? " (WRONG)" : "", as_ever ? "the same" : "DIFFER");
        bad += none + !as_ever;
        e.on_prefill_chunk = [&](int) { ++reports; };
        e.prefill(prompt, tok(C));
        const std::string want = rows();
        const std::string other = [&] { e.use_lane(two), e.prefill({prompt.begin(), prompt.begin() + std::min(C, 400)}, tok(400)); return rows(); }();
        struct Stop {};
        const std::vector<int> too_long((size_t) e.max_ctx() + 1, tok(0));
        int inside = 0, ended = 0, there = 0, asked = 0, taken = 0, refused = 0, busy = 0;
        for (int at = 1; at < reports; ++at) {
            for (const int lane : {two, 0}) e.use_lane(lane), e.reset();
            int seen = 0;
            e.on_prefill_chunk = [&](int) { if (++seen == at) throw Stop{}; };
            try {
                e.prefill(prompt, tok(C));
                ++bad;
            } catch (const Stop&) {
            }
            e.on_prefill_chunk = nullptr;
            ++ended, there += !e.lane_through(0);   // the last pass is still on its way in the last stage
            // a read there is no room for right behind it: refused, and nothing else comes of it
            e.use_lane(two);
            try {
                e.prefill(too_long, tok(1));
                ++bad;
            } catch (const fnx::Refused&) {
                ++refused, busy += !e.lane_through(0);
            }
            e.use_lane(0);
            // Every other time the lane is taken as for somebody else, who has to wait for that pass (Engine::take_lane); else the read goes on at once
            if (at % 2) e.take_lane(0), taken += e.lane_through(0), ++asked;
            const int read = e.pos(), held = e.lane_pages(0), left = e.free_pages();
            const bool pages = held == read / fnx::KVP_POS + 1 && held + left >= all;   // more: lent by the arena since
            inside += read > 0 && read < C;
            e.use_lane(two);   // the request it made way for
            e.prefill({prompt.begin(), prompt.begin() + std::min(C, 400)}, tok(400));
            const bool beside = rows() == other;
            e.use_lane(0);
            e.prefill({prompt.begin() + read, prompt.end()}, tok(C));
            const bool same = rows() == want;
            std::printf("stopped: after %d of %d tokens: %d pages held, %d free%s; the lane beside it %s, the rest of the read %s\n", read, C, held, left,
                        pages ? "" : " (WRONG)", beside ? "the same" : "DIFFERS", same ? "the same" : "DIFFERS");
            bad += !pages + !beside + !same;
        }
        std::printf("stopped: %d reads ended inside the prompt; the last stage was still at %d of %d as they ended here%s, and at none of the %d lanes taken after that%s\n", inside, there, ended, there ? "" : " (WRONG: nobody would wait for it)",
                    asked, taken == asked ? "" : " (WRONG)");
        std::printf("stopped: %d reads refused right behind them, %d of these while the last stage was still at the one before%s\n", refused, busy, busy ? "" : " (WRONG: they show nothing)");
        return bad || !inside || !there || taken != asked || !busy ? 1 : 0;
    } else if (mode == "park") {
        // Session's own way with windows ahead: a greedy reply whose end finds a guess on the first stage, let go there as the
        // wrong ones before it were, with the K/V, raw keys and pooled keys those wrote past the rows that stand; then parked
        // as it is, another conversation on the lane, brought back and gone on with in plain windows. Against the same with
        // plain windows all along: the same tokens in as many rounds, with as many drafts offered and accepted. And from the
        // same parked state windows of a given text, every row's logits and the draft layer's candidates byte for byte: a
        // single stale key or cell read shows there, whatever the tokens. Replies of C to C + 5 tokens, so that they end at
        // every place in a block of four, and two that end about a page's end
        if (argc < 9) { std::fprintf(stderr, "park needs C N DRAFT VOCAB OTHER.bin\n"); return 2; }
        const int C = std::atoi(argv[4]), n = std::atoi(argv[5]);
        const std::vector<int> other = ref_tokens(argv[8]);
        const int P = (int) toks.size();
        if (C < 8 || n < 8 || P + C + fnx::KVP_POS + n + 32 > e.max_ctx() || (int) other.size() + 64 > e.max_ctx()) {
            std::fprintf(stderr, "park: C and N of 8 or more, both conversations within FNX_MAX_CTX\n");
            return 2;
        }
        e.mtp_attach(*mtp_mode);
        if (!e.can_ahead()) { std::fprintf(stderr, "park: FNX_AHEAD=1 with two processes\n"); return 2; }
        const std::vector<int> more{248046, 198, 248045, 846, 198};   // the turn's end and the next one's opening
        struct Turn { std::vector<int> out; fnx::GenStats st; bool over_guess = false; };   // over_guess: a guess ran behind its last window
        struct Chat { Turn one, two; int held = 0; long let_go = 0; std::string rows; };
        auto same = [](const Turn& a, const Turn& b) {
            return a.out == b.out && a.st.rounds == b.st.rounds && a.st.drafts_offered == b.st.drafts_offered && a.st.drafts_accepted == b.st.drafts_accepted &&
                   a.st.lookup_rounds == b.st.lookup_rounds && a.st.draft_calls == b.st.draft_calls;
        };
        auto chat = [&](int len, bool ahead) {
            e.use_lane(0);
            e.reset();
            fnx::Session s(e, 6, 15, {}, 248045, (size_t) 8 << 30);   // no token ends a reply: the lengths are these
            auto turn = [&](const std::vector<int>& prompt, int max_new, bool guesses) {
                Turn t;
                int round = 0, before = 0, now = 0;   // guesses run up to the window before this one, and with it
                s.ahead = guesses;
                s.read(prompt, t.st);
                s.generate(max_new, fnx::Sampling{}, [&](int x) {
                    t.out.push_back(x);
                    if (t.st.rounds != round) round = t.st.rounds, before = now;
                    now = t.st.ahead;
                }, nullptr, t.st);
                t.over_guess = now > before;   // the reply ended with that window: its guess was let go, whatever it was
                return t;
            };
            Chat c;
            c.one = turn(toks, len, ahead);
            c.let_go = c.one.st.ahead - c.one.st.ahead_kept;
            c.held = e.pos();
            const auto parked = e.save_state(true);   // what the session parks
            s.park();
            (void) turn(other, 40, ahead);   // on the lane meanwhile, on the pages the other gave back
            std::vector<int> prompt(toks);
            prompt.insert(prompt.end(), c.one.out.begin(), c.one.out.end());
            prompt.insert(prompt.end(), more.begin(), more.end());
            c.two = turn(prompt, n, false);
            if (c.two.st.reused != c.held)
                throw std::runtime_error("park: " + std::to_string(c.two.st.reused) + " tokens came back, " + std::to_string(c.held) + " were parked");
            e.load_state(*parked);
            std::vector<int> text(prompt.begin() + c.held, prompt.end());
            text.insert(text.end(), toks.begin(), toks.begin() + 40);
            auto drafted_next = [&](int T, bool from_main, int src, const std::vector<int>& t, int cell) {
                (void) e.draft(T, from_main, src, t, cell, nullptr, true);
                for (const auto& k : e.last_draft_cands) c.rows.append((const char*) &k.first, sizeof(float)), c.rows.append((const char*) &k.second, sizeof(int));
            };
            size_t i = 0;
            for (const int T : {1, 2, 3, 1, 5, 4, 7}) {
                const std::vector<int> w(text.begin() + (long) i, text.begin() + (long) i + T), next(text.begin() + (long) i + 1, text.begin() + (long) i + T + 1);
                e.verify(w);
                const std::vector<float> l = e.last_logits(T);
                c.rows.append((const char*) l.data(), l.size() * sizeof(float));
                e.commit(T);
                i += (size_t) T;
                drafted_next(T, true, 0, next, e.pos() - T);
                drafted_next(1, false, T - 1, {text[i + 1]}, e.pos());   // two more, at cells the next window's rows take
                drafted_next(1, false, 0, {text[i + 2]}, e.pos() + 1);
            }
            return c;
        };
        auto drafted = [](const fnx::GenStats& st) {
            return std::to_string(st.rounds) + " rounds, " + std::to_string(st.drafts_accepted) + " of " + std::to_string(st.drafts_offered) + " drafts, " +
                   std::to_string(st.draft_calls) + " draft calls";
        };
        int bad = 0, over = 0;
        for (int k = 0; k < 8; ++k) {
            const int page = ((P + C) / fnx::KVP_POS + 1) * fnx::KVP_POS - P;   // a reply that long ends one row before a page does
            const int len = k < 6 ? C + k : page - 6 + k;
            const Chat plain = chat(len, false), guessed = chat(len, true);
            const bool ok = same(plain.two, guessed.two) && plain.one.out == guessed.one.out && plain.held == guessed.held, bytes = plain.rows == guessed.rows;
            std::printf("park: a reply of %d, parked at %d (%d past a block's start, %d past a page's), %ld guesses let go in it%s: then %d tokens, %s; plain: %s: %s; "
                        "a given text's logits and drafts %s\n", len,
                        guessed.held, guessed.held % 4, guessed.held % fnx::KVP_POS, guessed.let_go, guessed.one.over_guess ? ", the last behind its last window" : "",
                        guessed.two.st.generated, drafted(guessed.two.st).c_str(), drafted(plain.two.st).c_str(), ok ? "the same" : "DIFFERS", bytes ? "the same" : "DIFFER");
            bad += !ok + !bytes + !guessed.let_go + (plain.let_go != 0);
            over += guessed.one.over_guess;
        }
        std::printf("park: %d of 8 replies ended over a guess\n", over);
        return bad || !over ? 1 : 0;
    } else if (mode == "modules") {
        // every card, not the first alone: at the start, and when a prompt is refused
        if (argc < 6) { std::fprintf(stderr, "modules needs C N\n"); return 2; }
        const int C = std::atoi(argv[4]), n = std::atoi(argv[5]);
        if (C < 1 || n < 1 || C + n + 1 > e.max_ctx()) { std::fprintf(stderr, "modules: C and N of 1 or more, within FNX_MAX_CTX\n"); return 2; }
        int bad = 0;
        for (const fnx::CardW& w : m.cards) {
            if (cudaSetDevice(w.dev) != cudaSuccess) { std::fprintf(stderr, "modules: no card %d\n", w.dev); return 1; }
            const fnx::KernelsHere k = fnx::kernels_here();
            std::printf("modules: card %d as the engine started: %d of %d kernels\n", w.dev, k.on, k.of);
            bad += k.on != k.of || k.of < 100;
        }
        auto tok = [&](int i) { return toks[(size_t) i % toks.size()]; };
        std::vector<int> prompt;
        for (int i = 0; i < C; ++i) prompt.push_back(tok(i));
        const auto read = [&] {   // the prompt and N rows after it: their logits
            e.reset();
            e.prefill(prompt, tok(C));
            std::string out;
            for (int i = 0; i < n;) {
                std::vector<int> w;
                while ((int) w.size() < fnx::MAXT && i < n) w.push_back(tok(C + i++));
                e.verify(w);
                const std::vector<float> l = e.last_logits((int) w.size());
                out.append((const char*) l.data(), l.size() * sizeof(float));
                e.commit((int) w.size());
            }
            return out;
        };
        const std::string want = read();
        for (const fnx::CardW& w : m.cards) {
            e.reset();
            const int pages = e.free_pages();
            const unsigned long long all = fnx::modules_on.load();
            fnx::modules_on = all & ~(1ull << w.dev);
            std::string said;
            try {
                e.prefill(prompt, tok(C));
            } catch (const std::logic_error& x) {
                said = x.what();
            }
            fnx::modules_on = all;
            const bool named = said.rfind("card " + std::to_string(w.dev) + " ", 0) == 0, as_it_was = e.pos() == 0 && e.free_pages() == pages, same = read() == want;
            std::printf("modules: said to have none on card %d: \"%s\"%s; the lane %s, the read after that %s\n", w.dev, said.c_str(), named ? "" : " (WRONG)",
                        as_it_was ? "as it was" : "CHANGED", same ? "the same" : "DIFFERS");
            bad += !named + !as_it_was + !same;
        }
        return bad ? 1 : 0;
    } else if (mode == "cuts") {
        // How far a cut moves the answers. Turns of N tokens behind C, as a session reads them: each with a checkpoint at its end, sixteen rows, back to the checkpoint, and the next turn from there. Then two prompts of N
        // tokens with an image, across row 1,024, where the first chunk of a pass of 1,024 + 256 ends, and from there on. Whichever cut a run has, its last bits are its own: the first run writes the sixteen rows' logits
        // to FILE, the next ones say how far they are from them (KL, nat) and how often another token is the likeliest
        if (argc < 8) { std::fprintf(stderr, "cuts needs C N TURNS FILE\n"); return 2; }
        const int C = std::atoi(argv[4]), n = std::atoi(argv[5]), turns = std::atoi(argv[6]), cells = 64, side = 8;
        if (C < 1 || n < 1024 + cells || turns < 1 || C + turns * n + fnx::MAXT + 1 > e.max_ctx()) {
            std::fprintf(stderr, "cuts: C and TURNS of 1 or more, N of %d or more, within FNX_MAX_CTX\n", 1024 + cells);
            return 2;
        }
        const bool held = ::access(argv[7], R_OK) == 0;
        std::FILE* f = std::fopen(argv[7], held ? "rb" : "wb");
        if (!f) { std::perror(argv[7]); return 1; }
        auto text = [&](int at, int k) {
            std::vector<int> t;
            for (int i = 0; i < k; ++i) t.push_back(toks[(size_t) (at + i) % toks.size()]);
            return t;
        };
        double all = 0, worst = 0;
        int rows = 0, others = 0;
        bool good = true;
        const auto look = [&](int at, const std::string& what) {
            e.verify(text(at, fnx::MAXT));
            const std::vector<float> now = e.last_logits(fnx::MAXT);
            e.commit(fnx::MAXT);
            const size_t V = now.size() / (size_t) fnx::MAXT;
            if (!held) { good = good && std::fwrite(now.data(), sizeof(float), now.size(), f) == now.size(); return; }
            std::vector<float> was(now.size());
            if (std::fread(was.data(), sizeof(float), was.size(), f) != was.size()) { good = false; return; }
            double sum = 0;
            int other = 0;
            for (int t = 0; t < fnx::MAXT; ++t) {
                const float *a = &was[(size_t) t * V], *b = &now[(size_t) t * V];
                const auto lse = [&](const float* x, size_t& top) {
                    top = (size_t) (std::max_element(x, x + V) - x);
                    double s = 0;
                    for (size_t i = 0; i < V; ++i) s += std::exp((double) x[i] - x[top]);
                    return x[top] + std::log(s);
                };
                size_t ta = 0, tb = 0;
                const double la = lse(a, ta), lb = lse(b, tb);
                double kl = 0;
                for (size_t i = 0; i < V; ++i) kl += std::exp(a[i] - la) * ((a[i] - la) - (b[i] - lb));
                sum += kl, worst = std::max(worst, kl), other += ta != tb;
            }
            all += sum, rows += fnx::MAXT, others += other;
            std::printf("cuts: %s: %.3g nat a row from the other run, another likeliest token in %d of %d\n", what.c_str(), sum / fnx::MAXT, other, fnx::MAXT);
        };
        e.reset();
        e.prefill(text(0, C), text(C, 1)[0]);
        for (int t = 0, at = C; t < turns; ++t) {
            e.prefill(text(at, n), text(at + n, 1)[0]);
            at += n;
            const auto mark = e.save_state(false);
            look(at, "a turn up to " + std::to_string(at));
            e.load_state(*mark);
        }
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> some(-0.03f, 0.03f);
        std::vector<float> picture((size_t) cells * fnx::N);
        for (float& x : picture) x = some(rng);
        for (const int cell : {1000, 1024}) {
            std::vector<int> p = text(0, n);
            for (int i = 0; i < cells; ++i) p[(size_t) (cell + i)] = fnx::Engine::IMAGE_TOK + 7;
            e.reset();
            e.set_images({fnx::Engine::Image{cell, cells, side, side, picture.data()}});
            e.prefill(p, text(n, 1)[0]);
            look(n, "an image from " + std::to_string(cell) + " on");
        }
        e.reset();
        good = !(std::ferror(f) | std::fclose(f)) && good;
        if (!good) { std::fprintf(stderr, "cuts: %s: a read or write failed, or it is of another run's prompts\n", argv[7]); return 1; }
        if (held) std::printf("cuts: %d rows: %.4g nat a row from the other run, %.3g at most, another likeliest token in %d\n", rows, all / rows, worst, others);
        else std::printf("cuts: the logits of %d rows written\n", (turns + 2) * fnx::MAXT);
        return 0;
    } else if (mode == "reads") {
        // an agent's next turn: N tokens behind C that are there, R times from the same state. The time from the read's call to its first word (the next window's, of one
        // row), and how much of it the call took; and a number over that word's logits, the draft layer's candidates and the logits of 16 rows more, for runs of other
        // settings to compare. CUT (0: no): the chunks that FNX_PF_SUM=CUT FNX_PF_BRIEF=N makes, in a call each
        if (argc < 10) { std::fprintf(stderr, "reads needs C R CUT DRAFT VOCAB N [N...]\n"); return 2; }
        const int C = std::atoi(argv[4]), R = std::atoi(argv[5]), cut = std::atoi(argv[6]);
        int longest = 0;
        for (int a = 9; a < argc; ++a) longest = std::max(longest, std::atoi(argv[a]));
        if (C < 1 || R < 1 || cut < 0 || (cut && cut < fnx::MAXT) || C + longest + 1 + fnx::MAXT > e.max_ctx()) {
            std::fprintf(stderr, "reads: C, R and N of 1 or more, CUT 0 or a window's rows at least, all within FNX_MAX_CTX\n");
            return 2;
        }
        e.mtp_attach(*mtp_mode);
        auto tok = [&](int i) { return toks[(size_t) i % toks.size()]; };
        auto text = [&](int at, int n) {
            std::vector<int> t;
            for (int i = 0; i < n; ++i) t.push_back(tok(at + i));
            return t;
        };
        e.prefill(text(0, C), tok(C));
        const auto state = e.save_state(true);
        int bad = 0;
        for (int a = 9; a < argc; ++a) {
            const int n = std::atoi(argv[a]);
            if (n < 1) { std::fprintf(stderr, "reads: N of 1 or more\n"); return 2; }
            std::vector<double> word, call;
            uint64_t want = 0;
            int other = 0;
            for (int r = 0; r < R; ++r) {
                e.load_state(*state);
                std::string out;
                const auto add = [&](int T) {
                    const std::vector<float> l = e.last_logits(T);
                    out.append((const char*) l.data(), l.size() * sizeof(float));
                };
                const auto t0 = std::chrono::steady_clock::now();
                if (cut) {
                    fnx::PassCut c;
                    c.chunk = c.small = (size_t) cut, c.group = fnx::MAXT, c.brief = (size_t) n;
                    int at = C;
                    for (const auto& pass : fnx::pass_plan((size_t) n, c))
                        for (const int rows : pass) e.prefill(text(at, rows), tok(at + rows)), at += rows;
                } else e.prefill(text(C, n), tok(C + n));
                const auto t1 = std::chrono::steady_clock::now();
                e.verify({tok(C + n)});
                add(1);
                const auto t2 = std::chrono::steady_clock::now();
                call.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count()), word.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
                e.commit(1);
                (void) e.draft(1, true, 0, {tok(C + n + 1)}, e.pos() - 1, nullptr, true);
                for (const auto& k : e.last_draft_cands) out.append((const char*) &k.first, sizeof(float)), out.append((const char*) &k.second, sizeof(int));
                e.verify(text(C + n + 1, fnx::MAXT));
                add(fnx::MAXT);
                e.commit(fnx::MAXT);
                uint64_t h = 14695981039346656037ull;   // FNV-1a
                for (const char x : out) h = (h ^ (unsigned char) x) * 1099511628211ull;
                if (!r) want = h;
                other += h != want;
            }
            std::printf("reads: %d tokens behind %d: first word %.1f ms (the first of %d %.1f, the quickest %.1f), the call %.1f; logits %016llx%s\n", n, C, median(word), R, word[0],
                        *std::min_element(word.begin(), word.end()), median(call), (unsigned long long) want, other ? ", OTHERS IN A REPEAT" : "");
            std::fflush(stdout);
            bad += other;
        }
        return bad ? 1 : 0;
    } else if (mode == "agent") {
        // Behind the first C tokens of REF, read N more, checkpoint, then verify one forced reply token. Each measured
        // turn takes new text from REF. Hash the verify logits separately to compare runs with different settings.
        if (argc < 9) { std::fprintf(stderr, "agent needs C R DRAFT VOCAB N [N...]\n"); return 2; }
        const int C = std::atoi(argv[4]), R = std::atoi(argv[5]);
        long all = C;
        bool ok = C > 0 && R > 0;
        for (int a = 8; a < argc; ++a) ok = ok && std::atoi(argv[a]) > 0, all += (long) R * (std::atoi(argv[a]) + 1);
        if (!ok || all + 1 > (long) toks.size() || all + fnx::MAXT > e.max_ctx()) {
            std::fprintf(stderr, "agent: C, R and N of 1 or more, and REF (%zu tokens) and FNX_MAX_CTX hold them all: %ld\n", toks.size(), all);
            return 2;
        }
        e.mtp_attach(*mtp_mode);
        const auto now = [] { return std::chrono::steady_clock::now(); };
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::deque<std::shared_ptr<fnx::Engine::SeqState>> kept;   // (as many as a conversation keeps)
        size_t at = 0;
        const auto next = [&](int n) {
            std::vector<int> t(toks.begin() + (long) at, toks.begin() + (long) at + n);
            at += (size_t) n;
            return t;
        };
        // Warm the one-row verify before the first size. The initial context read and checkpoint below warm their paths.
        e.window({toks.front()});
        e.reset();
        const auto c0 = now();
        { const std::vector<int> t = next(C); e.prefill(t, toks[at]); }
        kept.push_back(e.save_state(false));
        std::printf("agent: %d tokens read in %.1f s\n", C, ms(c0, now()) / 1e3);
        for (int a = 8; a < argc; ++a) {
            const int n = std::atoi(argv[a]);
            std::vector<double> turn, read, save;
            uint64_t h = 14695981039346656037ull;   // FNV-1a
            const auto was = m.ple_rows ? m.ple_rows->stats() : fnx::PleRows::Stats{};
            for (int r = 0; r < R; ++r) {
                const std::vector<int> t = next(n), first = {toks[at]};
                const auto t0 = now();
                e.prefill(t, first[0]);
                const auto t1 = now();
                kept.push_back(e.save_state(false));
                if (kept.size() > 6) kept.pop_front();
                const auto t2 = now();
                e.verify(first);
                const auto t3 = now();
                const std::vector<float> l = e.last_logits(1);
                e.commit(1);
                ++at;
                read.push_back(ms(t0, t1)), save.push_back(ms(t1, t2)), turn.push_back(ms(t0, t3));
                for (size_t i = 0; i < l.size() * sizeof(float); ++i) h = (h ^ ((const unsigned char*) l.data())[i]) * 1099511628211ull;
            }
            const auto is = m.ple_rows ? m.ple_rows->stats() : fnx::PleRows::Stats{};
            const double k = (double) R;
            std::printf("agent: %d new tokens per turn, ending at %d: read + checkpoint + forced reply-token verify %.1f ms (%.1f to %.1f), "
                        "of that read %.1f, checkpoint %.1f; per turn %.0f table rows, %.0f disk read requests in %.1f ms; logits %016llx\n",
                        n, e.pos(), median(turn), *std::min_element(turn.begin(), turn.end()), *std::max_element(turn.begin(), turn.end()), median(read), median(save),
                        (double) (is.rows - was.rows) / k, (double) (is.read_ops - was.read_ops) / k, (double) (is.read_ns - was.read_ns) / 1e6 / k, (unsigned long long) h);
            std::fflush(stdout);
        }
        return 0;
    } else if (mode == "drop") {
        // what a process does with a saved state whose drop finds no room: the last stage's process hangs, stopped here by a
        // signal, with the command ring full. The pair ends there. This process says why at its next call and where it only looks,
        // at once; the other, running again, stops for the same reason, with nothing carried out of what was sent before
        if (argc < 5) { std::fprintf(stderr, "drop needs C\n"); return 2; }
        if (!fnx::procs()) { std::fprintf(stderr, "drop: two processes\n"); return 2; }
        const int C = std::atoi(argv[4]);
        if (C < 1 || C + 1 > e.max_ctx()) { std::fprintf(stderr, "drop: C of 1 or more, within FNX_MAX_CTX\n"); return 2; }
        std::vector<int> prompt;
        for (int i = 0; i < C; ++i) prompt.push_back(toks[(size_t) i % toks.size()]);
        (void) e.add_lane();
        e.prefill(prompt, toks[(size_t) C % toks.size()]);
        std::shared_ptr<fnx::Engine::SeqState> state = e.save_state(true);
        const int fd = ::open(std::getenv("FNX_PIPE_SHM"), O_RDONLY);
        void* at = fd < 0 ? MAP_FAILED : ::mmap(nullptr, sizeof(fnx::PipeHdr), PROT_READ, MAP_SHARED, fd, 0);
        if (at == MAP_FAILED) { std::perror("drop: the pair's file"); return 1; }
        const fnx::PipeHdr* h = (const fnx::PipeHdr*) at;
        while (fnx::pipe_ld(&h->cmd_r) != fnx::pipe_ld(&h->cmd_w)) ::usleep(1000);
        ::usleep(100 * 1000);
        const pid_t other = h->pid[1];
        if (::kill(other, SIGSTOP) != 0) { std::perror("drop: the last stage's process"); return 1; }
        ::usleep(100 * 1000);
        auto says = [](const std::function<void()>& f) {
            try {
                f();
            } catch (const std::exception& x) {
                return std::string(x.what());
            }
            return std::string();
        };
        int sent = 0;
        while (says([&] { e.use_lane(e.lane() ^ 1); }).empty()) ++sent;
        state.reset();
        const auto t0 = std::chrono::steady_clock::now();
        const std::string look = says([&] { e.check_pair(); }), call = says([&] { e.use_lane(e.lane() ^ 1); });
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t taken = fnx::pipe_ld(&h->cmd_r), done = fnx::pipe_ld(&h->done);
        ::kill(other, SIGCONT);
        for (int i = 0; i < 30000 && !fnx::pipe_ended(other); ++i) ::usleep(1000);
        const bool ended = fnx::pipe_ended(other), nothing = fnx::pipe_ld(&h->cmd_r) == taken && fnx::pipe_ld(&h->done) == done;
        const bool told = look.find("could not be dropped") != std::string::npos && call.find("could not be dropped") != std::string::npos && s < 1.0;
        std::printf("drop: %d commands behind a process held still, then a state freed; this process at its next look and call, after %.1f ms: \"%s\", \"%s\"%s; the "
                    "other, running again: %s, %s of the %d carried out\n", sent, 1e3 * s, look.c_str(), call.c_str(), told ? "" : " (WRONG)",
                    ended ? "ended" : "RUNS ON", nothing ? "none" : "SOME", sent);
        return told && ended && nothing && sent > 0 ? 0 : 1;
    } else if (mode == "lanes_greedy") {
        // L lanes, each the prompt rotated by 97 r tokens: N greedy tokens each alone (one lane at a time, a row a window),
        // then the same N decoding together (step: a row a lane). A completed teacher trace exits 3 on disagreement.
        if (argc < 6) { std::fprintf(stderr, "lanes_greedy needs L N (FNX_LANES >= 2 L)\n"); return 2; }
        const int L = std::atoi(argv[4]), n = std::atoi(argv[5]);
        if (L < 1 || L > fnx::MAXT || n < 1) { std::fprintf(stderr, "lanes_greedy: L 1..%d, N >= 1\n", fnx::MAXT); return 2; }
        bool teacher = false;
        std::ofstream solo_logits, batch_logits;
#if FNX_DS41
        if (const char* prefix = std::getenv("FNX_DS41_LANE_LOGITS")) {
            if (!*prefix || L > 6 || n > 32 || fnx::ds41::tier_admit_option())
                throw std::runtime_error("FNX_DS41_LANE_LOGITS needs an output prefix, L <= 6, N <= 32 and FNX_TIER_ADMIT=0");
            teacher = true;
            for (auto* out : {&solo_logits, &batch_logits}) out->exceptions(std::ios::failbit | std::ios::badbit);
            solo_logits.open(std::string(prefix) + ".solo.f32", std::ios::binary);
            batch_logits.open(std::string(prefix) + ".batch.f32", std::ios::binary);
            std::printf("lanes_greedy teacher logits: %d lanes, %d steps, %d vocabulary; solo lane-major, batch step-major\n",
                        L, n, m.cards[fnx::NCARD - 1].v1);
        }
#endif
        auto write_logits = [&](std::ofstream& out, int rows) {
            const auto logits = e.last_logits(rows);
            out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        };
        auto rotated = [&](int r) {
            std::vector<int> p(toks.size());
            for (size_t i = 0; i < toks.size(); ++i) p[i] = toks[(i + 97 * (size_t) r) % toks.size()];
            return p;
        };
        std::vector<int> alone_lanes{0}, together;
        while ((int) alone_lanes.size() < L) alone_lanes.push_back(e.add_lane());
#if FNX_DS41
        together=alone_lanes;
#else
        while ((int) together.size() < L) together.push_back(e.add_lane());
#endif
        std::vector<std::vector<int>> alone((size_t) L);
        for (int r = 0; r < L; ++r) {
            e.use_lane(alone_lanes[(size_t) r]);
            const std::vector<int> p = rotated(r);
            e.prefill(std::vector<int>(p.begin(), p.end() - 1));
            int x = p.back();
            for (int i = 0; i < n; ++i) {
                alone[(size_t) r].push_back(x = e.window({x}).back());
                if (teacher) write_logits(solo_logits, 1);
            }
        }
        std::vector<int> x((size_t) L);
        for (int r = 0; r < L; ++r) {
            e.use_lane(together[(size_t) r]);
#if FNX_DS41
            e.reset();
#endif
            const std::vector<int> p = rotated(r);
            e.prefill(std::vector<int>(p.begin(), p.end() - 1));
            x[(size_t) r] = p.back();
        }
        std::vector<std::vector<int>> got((size_t) L);
        for (int i = 0; i < n; ++i) {
            x = e.step(together, x);
            for (int r = 0; r < L; ++r) got[(size_t) r].push_back(x[(size_t) r]);
            if (teacher) {
                write_logits(batch_logits, L);
                for (int r = 0; r < L; ++r) x[(size_t) r] = alone[(size_t) r][(size_t) i];
            }
        }
        if (teacher) {
            solo_logits.close();
            batch_logits.close();
        }
        int bad = 0;
        for (int r = 0; r < L; ++r) {
            size_t same = 0;
            while (same < (size_t) n && got[(size_t) r][same] == alone[(size_t) r][same]) ++same;
            std::printf("lane %d: %zu of %d tokens as alone\n", r, same, n);
            bad += same < (size_t) n;
        }
        // ds41 WP5: FNX_LANES_OUT=FILE: each lane's tokens alone, a line a lane, to hold two builds' (4 cards; 4+2 stages)
        // against each other
        if (const char* lo = std::getenv("FNX_LANES_OUT")) {
            std::FILE* f = std::fopen(lo, "w");
            if (!f) { std::perror(lo); return 1; }
            for (int r = 0; r < L; ++r) {
                std::fprintf(f, "lane %d:", r);
                for (int t : alone[(size_t) r]) std::fprintf(f, " %d", t);
                std::fprintf(f, "\n");
            }
            const bool wrote = !std::ferror(f);
            if (std::fclose(f) != 0 || !wrote) throw std::runtime_error(std::string("lanes_greedy: write failed: ") + lo);
        }
        if (teacher && (std::fflush(stdout) != 0 || std::ferror(stdout)))
            throw std::runtime_error("lanes_greedy: cannot finish the teacher report");
        return bad ? (teacher ? 3 : 1) : 0;
    } else if (mode == "bench_step") {
        // what a window costs by its rows, at a context of C tokens of the prompt (read through the prompt path) on every
        // lane: verify windows of 1..MAXT rows on one lane, then batched windows (step: one row per lane) on 1..L lanes
        // (FNX_LANES >= L); medians of N windows each
        if (argc < 7) { std::fprintf(stderr, "bench_step needs L N C [step]\n"); return 2; }
        const bool step_only = argc > 7 && std::string(argv[7]) == "step";   // only batched windows of all L lanes
        const int L = std::atoi(argv[4]), n = std::atoi(argv[5]), nc = std::atoi(argv[6]);
        std::vector<int> lanes{0};
        while ((int) lanes.size() < L) lanes.push_back(e.add_lane());
        e.warm_graphs();   // every lane's rotary table, as sfnx does after adding its lanes
        std::vector<int> x(L);
        for (int r = 0; r < L; ++r) {
            e.use_lane(lanes[r]);
            std::vector<int> ctx(nc);
            for (int i = 0; i < nc; ++i) ctx[i] = toks[(i + 97 * r) % toks.size()];
            e.prefill(ctx);
            x[r] = toks[(nc + 97 * r) % toks.size()];
        }
        if (n < 2) { std::fprintf(stderr, "bench_step: N 2 or more (the first window captures the graph and is not timed)\n"); return 2; }
        e.use_lane(0);
        for (int T = 1; T <= (step_only ? 0 : fnx::MAXT); ++T) {
            std::vector<double> wall, gpu;
            for (int i = 0; i < n; ++i) {
                std::vector<int> w;
                for (int t = 0; t < T; ++t) w.push_back(toks[(i + t) % toks.size()]);
                e.verify(w);
                if (i > 0) wall.push_back(e.last_ms), gpu.push_back(e.last_gpu_ms);   // the first captures the graph
                e.commit(1);
            }
            std::fprintf(stderr, "verify, 1 lane, %d rows: wall %.3f ms, gpu %.3f ms\n", T, median(wall), median(gpu));
        }
        for (int k = step_only ? L : 1; k <= L; ++k) {
            const std::vector<int> use(lanes.begin(), lanes.begin() + k);
            std::vector<int> xk(x.begin(), x.begin() + k);
            std::vector<double> wall, gpu;
            for (int i = 0; i < n; ++i) {
                xk = e.step(use, xk);
                if (i > 0) wall.push_back(e.last_ms), gpu.push_back(e.last_gpu_ms);
            }
            std::fprintf(stderr, "step, %d lanes, 1 row each: wall %.3f ms, gpu %.3f ms\n", k, median(wall), median(gpu));
        }
    } else if (mode == "bench") {
        if (argc < 6) { std::fprintf(stderr, "bench needs T N\n"); return 2; }
        const int T = std::atoi(argv[4]), n = std::atoi(argv[5]);
        // FNX_BENCH_CTX=N: the windows at a context of N tokens (the prompt repeated, read through the prompt path)
        if (std::getenv("FNX_BENCH_CTX")) {
            const int nc = (int) fnx::env_int("FNX_BENCH_CTX", 0);
            std::vector<int> ctx(nc);
            for (int i = 0; i < nc; ++i) ctx[i] = toks[i % toks.size()];
            e.prefill(ctx);
        }
        std::vector<double> wall, gpu;
        for (int i = 0; i < n; ++i) {
            std::vector<int> w;
            for (int t = 0; t < T; ++t) w.push_back(toks[(i + t) % toks.size()]);
            e.verify(w);
            if (i > 0) {   // the first window of a T captures its graph
                wall.push_back(e.last_ms);
                gpu.push_back(e.last_gpu_ms);
            }
            e.commit(1);
        }
        auto stats = [](std::vector<double> v, double& med, double& trim) {
            med = median(v);
            std::sort(v.begin(), v.end());
            const size_t a = v.size() / 10, b = v.size() - a;
            trim = 0;
            for (size_t i = a; i < b; ++i) trim += v[i];
            trim /= (double) (b - a);
        };
        double wm, wt, gm, gt;
        stats(wall, wm, wt);
        stats(gpu, gm, gt);
        std::printf("bench %d windows of %d rows: wall median %.3f trimmed %.3f ms, gpu median %.3f trimmed %.3f ms\n", n - 1, T, wm, wt,
                    gm, gt);
    } else if (mode == "prompt") {   // cold reads of N tokens (REF.bin's, cycled to length) on one engine, reset between
        if (argc < 5) { std::fprintf(stderr, "prompt needs N [N...]\n"); return 2; }
        for (int i = 4; i < argc; ++i) {
            const int n = std::atoi(argv[i]);
            if (n < 1 || n >= e.max_ctx()) {
                std::fprintf(stderr, "prompt: N in 1..%d (FNX_MAX_CTX sets the context)\n", e.max_ctx() - 1);
                return 2;
            }
            std::vector<int> p((size_t) n);
            for (int t = 0; t < n; ++t) p[(size_t) t] = toks[(size_t) t % toks.size()];
            e.reset();
            sync_cards();
            const auto t0 = std::chrono::steady_clock::now();
            e.prefill(p);
            sync_cards();
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("prompt of %d tokens: %.0f ms, %.0f tok/s\n", n, s * 1000, n / s);
        }
    } else if (mode == "rows") {
        if (argc < 6) { std::fprintf(stderr, "rows needs T N\n"); return 2; }
        const int T = std::atoi(argv[4]), n = std::atoi(argv[5]);
        if (n < 2) { std::fprintf(stderr, "rows: N 2 or more (the first window captures the graph and is not timed)\n"); return 2; }
        std::vector<double> wall, gpu, launch, card[fnx::NCARD];
        size_t k = 0;
        for (int i = 0; i < n; ++i) {
            std::vector<int> w;
            for (int t = 0; t < T; ++t) w.push_back(toks[k++ % toks.size()]);
            e.window(w);
            if (i > 0) {   // the first window of a T captures its graph
                wall.push_back(e.last_ms);
                gpu.push_back(e.last_gpu_ms);
                launch.push_back(e.last_launch_ms);
                for (int c = 0; c < fnx::NCARD; ++c) card[c].push_back(e.last_card_ms[c]);
            }
        }
        std::string cards;
        for (int c = 0; c < fnx::NCARD; ++c) {
            char b[32];
            std::snprintf(b, sizeof b, "%s%.2f", c ? " / " : "", median(card[c]));
            cards += b;
        }
        std::printf("%d windows of %d rows: median wall %.2f ms, gpu %.2f ms (p90 wall %.2f), graph launches %.3f ms; "
                    "each card's gpu %s ms\n",
                    n - 1, T, median(wall), median(gpu), pct(wall, 0.9), median(launch), cards.c_str());
#if FNX_NANO
        if (fnx::env_int("FNX_NANO_STAGES", 0) == 1) fnx::nano_stage_report();
#endif
    } else {   // gen
        const int n = std::atoi(argv[4]);
        if (n < 2) { std::fprintf(stderr, "gen: N 2 or more\n"); return 2; }
        std::vector<int> o;
        for (size_t i = 0; i < toks.size(); i += fnx::MAXT) {
            std::vector<int> w(toks.begin() + i, toks.begin() + std::min(toks.size(), i + fnx::MAXT));
            o = e.window(w);
        }
        int cur = o.back();
        std::vector<int> gen{cur};
        double ms = 0;
        std::vector<double> wall, emb, gpu;
        for (int i = 1; i < n; ++i) {
            cur = e.window({cur})[0];
            ms += e.last_ms;
            wall.push_back(e.last_ms);
            emb.push_back(e.last_embed_ms);
            gpu.push_back(e.last_gpu_ms);
            gen.push_back(cur);
        }
        std::printf("generated:");
        for (int t : gen) std::printf(" %d", t);
        // ds41 WP5: FNX_GEN_LGR=FILE: the prompt and these tokens as an .lgr of no logits (K 0), the teacher-forced
        // continuation `logits` reads, so two builds' logits compare on the same tokens without a llama.cpp reference
        if (const char* lg = std::getenv("FNX_GEN_LGR")) {
            std::FILE* f = std::fopen(lg, "wb");
            if (!f) { std::perror(lg); return 1; }
            const uint32_t k0 = 0;
            const int32_t np = (int32_t) toks.size(), ns = (int32_t) gen.size();
            const float lse = 0.f;
            bool ok = std::fwrite("LGR1", 1, 4, f) == 4 && std::fwrite(&k0, 4, 1, f) == 1 && std::fwrite(&np, 4, 1, f) == 1;
            for (int t : toks) {
                const int32_t v = t;
                ok = ok && std::fwrite(&v, 4, 1, f) == 1;
            }
            ok = ok && std::fwrite(&ns, 4, 1, f) == 1;
            for (int t : gen) {
                const int32_t v = t;
                ok = ok && std::fwrite(&v, 4, 1, f) == 1 && std::fwrite(&lse, 4, 1, f) == 1;
            }
            ok = std::fclose(f) == 0 && ok;
            if (!ok) { std::fprintf(stderr, "gen: cannot write %s\n", lg); return 1; }
        }
        std::printf("\n%d single-row windows: %.2f ms each, %.1f tok/s\n", n - 1, ms / (n - 1), (n - 1) * 1000.0 / ms);
        std::printf("  p10/p50/p90 ms: wall %.2f/%.2f/%.2f  embed %.2f/%.2f/%.2f  gpu %.2f/%.2f/%.2f\n", pct(wall, .1),
                    pct(wall, .5), pct(wall, .9), pct(emb, .1), pct(emb, .5), pct(emb, .9), pct(gpu, .1), pct(gpu, .5),
                    pct(gpu, .9));
    }
    return 0;
}

#ifndef FNX_LAB_LIB
#if FNX_DS41
static int lanes_decode_sequence(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error("lanes_decode_sequence needs POLICIES N RUN");
    const auto policies = ds41_lane_sequence(argv[3]);
    long long n = 0;
    if (!fnx::parse_whole(argv[4], n) || n < 1 || n > INT_MAX)
        throw std::runtime_error("lanes_decode_sequence: N must be a positive integer");
    const auto K = fnx::env_int("FNX_BDECODE_K", 5), LK = fnx::env_int("FNX_BDECODE_LK", 15);
    if (K < 1 || K >= fnx::MAXT || LK < 0 || LK >= fnx::MAXT)
        throw std::runtime_error("lanes_decode_sequence: FNX_BDECODE_K 1..MAXT-1, FNX_BDECODE_LK 0..MAXT-1");
    const std::string run = argv[5];
    const auto prompts = lane_prompts(run);
    const auto context = fnx::env_int("FNX_MAX_CTX", 4096), lanes = fnx::env_int("FNX_LANES", 1);
    if (context < 1 || context > INT_MAX || lanes < 1 || lanes > INT_MAX)
        throw std::runtime_error("lanes_decode_sequence: invalid FNX_MAX_CTX or FNX_LANES");
    const int nl = (int) prompts.size(), ctx = lane_context(prompts, (int) n);
    if (nl < 1 || nl > fnx::MAXT || nl > lanes || ctx > context)
        throw std::runtime_error("lanes_decode_sequence: RUN and N must fit FNX_LANES and FNX_MAX_CTX");
    fnx::set_split_context((int) context, (int) lanes, false);

    using Clock = std::chrono::steady_clock;
    auto elapsed = [](Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); };
    const long pid = (long) getpid();
    std::printf("lanes_decode_sequence pid=%ld model_instance=1 policies=%s\n%s", pid, argv[3], run_identity(argv[1]).c_str());
    std::fflush(stdout);
    const auto load = Clock::now();
    std::optional<fnx::Model> model(std::in_place, argv[1]);
    const double model_load_s = elapsed(load);
    const auto& plan = model->ds41_rt->plan;
    if (!plan.draft.enabled() || !model->ds41_rt->draft_model)
        throw std::runtime_error("lanes_decode_sequence: Model has no loaded DSpark checkpoint");
    std::printf("lanes_decode_sequence pid=%ld model_instance=1 model_load_s=%.6f draft_owner=%d draft_head=%d "
                "allocated_context=%d allocated_lanes=%d\n",
                pid, model_load_s, plan.draft.owner, plan.draft.tap_card, plan.context, plan.lanes);
    for (const auto& card : model->cards)
        std::printf("lanes_decode_sequence model_instance=1 card=%d ff0=%d ff1=%d\n", card.dev, card.ff0, card.ff1);
    const bool phase_timing = lane_phase_timing();
    for (size_t i = 0; i < policies.size(); ++i) {
        const auto policy = policies[i];
        const bool block = policy == fnx::BatchDrafts::block;
        const char* name = block ? "block" : "lookup";
        LaneDecodePhase phase{i + 1};
        std::printf("lanes_decode_sequence pid=%ld model_instance=1 arm=%zu policy=%s begin\n", pid, phase.arm, name);
        std::fflush(stdout);
        std::fprintf(stderr, "lanes_decode_sequence pid=%ld model_instance=1 arm=%zu policy=%s begin\n", pid, phase.arm, name);
        std::optional<LaneDecodeTelemetry> telemetry;
        if (phase_timing) telemetry.emplace();
        std::optional<fnx::Engine> engine;
        const auto setup = Clock::now();
        double setup_s;
        int rc;
        try {
            engine.emplace(*model, ctx, nl);
            setup_s = elapsed(setup);
            rc = lanes_decode_run(*engine, run, prompts, (int) n, (int) K, (int) LK, policy, block, &phase,
                                  telemetry ? &*telemetry : nullptr);
            if (engine->in_flight()) throw std::runtime_error("lanes_decode_sequence: uncommitted tickets at arm boundary");
        } catch (...) {
            // Also fence a partially constructed Engine before unwinding the shared Model. Never submit more tickets
            // from a failed arm. A constructed Engine's destructor then releases its graphs and allocations.
            fence_lane_cards(plan.model, "lanes_decode_sequence: failed arm drain");
            throw;
        }
        const auto teardown = Clock::now();
        fence_lane_cards(plan.model, "lanes_decode_sequence: arm drain");
        const double drain_s = elapsed(teardown);
        if (!rc && fnx::env_int("FNX_DS41_CPU_TRACE_CALLS", 0) > 0) {
            std::fprintf(stderr, "lanes_decode_sequence arm=%zu policy=%s cpu_pool_scope=service_epoch "
                         "gpu_pool_scope=engine admission_scope=model_cumulative\n", phase.arm, name);
            report_pool(*engine);
            if (telemetry) telemetry->report(*engine, "sequence", phase.arm);
        }
        const auto release = Clock::now();
        // pool_attach on the next Engine joins the old service before resetting mailbox tags. The service uses the
        // Model's mailboxes and expert arena, and does not dereference the old Engine's card pointers.
        engine.reset();
        const double teardown_s = drain_s + elapsed(release);
        if (rc) return rc;
        std::printf("lanes_decode_sequence pid=%ld model_instance=1 arm=%zu policy=%s engine_setup_s=%.6f "
                    "prefill_s=%.6f decode_wall_s=%.6f native_decode_s=%.6f native_clock=%s "
                    "emitted_tokens=%ld engine_teardown_s=%.6f\n",
                    pid, phase.arm, name, setup_s, phase.prefill_s, phase.decode_wall_s, phase.native_decode_s,
                    phase.native_clock, phase.tokens, teardown_s);
        if (std::fflush(stdout) != 0 || std::ferror(stdout)) throw std::runtime_error("lanes_decode_sequence: write failed");
    }
    const auto teardown = Clock::now();
    model.reset();
    std::printf("lanes_decode_sequence pid=%ld model_instance=1 model_teardown_s=%.6f completed_arms=%zu\n",
                pid, elapsed(teardown), policies.size());
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) throw std::runtime_error("lanes_decode_sequence: write failed");
    return 0;
}
#endif

int main(int argc, char** argv) {
    try {
#if FNX_DS41
        const std::string mode = argc >= 3 ? argv[2] : "";
        if (mode == "lanes_decode_sequence") return lanes_decode_sequence(argc, argv);
        if (mode == "compare" || mode == "compare-json") {
            if (argc != 5) throw std::runtime_error("ds41 " + mode + ": MODEL " + mode + " REF.lgr OTHER.lgr");
            Lgr a,b;
            if(!load_lgr(argv[3],a)||!load_lgr(argv[4],b))throw std::runtime_error("compare: cannot read both LGR files");
            if (mode == "compare-json" && (a.k < 10 || b.k < 10 || a.steps.size() != b.steps.size()))
                throw std::runtime_error("compare-json: need equal row counts and at least 10 candidates per row");
            const auto c = lgr_compare(a, b);
            if (mode == "compare-json") {
                for (double value : {c.kl_mean, c.kl_median, c.kl_p99, c.kl_max, c.top10})
                    if (!std::isfinite(value)) throw std::runtime_error("compare-json: nonfinite metric");
                std::printf("{\"rows\":%zu,\"top1\":%d,\"prefix\":%d,\"top10_overlap\":%.17g,"
                            "\"kl_mean\":%.17g,\"kl_median\":%.17g,\"kl_p99\":%.17g,\"kl_max\":%.17g}\n",
                            c.n, c.agree, c.run, c.top10, c.kl_mean, c.kl_median, c.kl_p99, c.kl_max);
                if (std::fflush(stdout) != 0 || std::ferror(stdout)) throw std::runtime_error("compare-json: write failed");
            } else {
                std::printf("%s vs %s: %s\n", argv[3], argv[4], c.str().c_str());
            }
            return 0;
        }
        if(argc>=3 && std::string(argv[2])=="range") {
            if(argc!=6)throw std::runtime_error("ds41 range: MODEL range PROMPT.bin DUMP_PREFIX HI");
            size_t n=0;int hi=std::stoi(argv[5],&n);if(argv[5][n])throw std::runtime_error("ds41 range: invalid HI");
            return fnx::ds41::prefix_run(argv[1],ref_tokens(argv[3]),argv[4],hi);
        }
#endif
        if (!args_ok(argc, argv)) return 2;   // before the model's minutes of loading
#if FNX_DS41
        if (mode == "lanes_decode" && argc >= 6) {
            if (const int rc = lab_starts({argv + 5, argv + argc})) return rc;
            if (fnx::env_int("FNX_BDECODE_CHECK", 0) == 1) return std::printf("lanes_decode: every run could start\n"), 0;   // (serve/ds41/rehearse.sh: no model and no card)
        }
#endif
        fnx::set_split_context((int) fnx::env_int("FNX_MAX_CTX", 4096), (int) fnx::env_int("FNX_LANES", 1), !FNX_DS41);
        fnx::Model m(argv[1]);
        return fnx_run_cmd(&m, argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fnx_run: %s\n", e.what());
        return 1;
    }
}
#endif
