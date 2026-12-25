// sFNX engine process for its front end (front/, Strata's line protocol): the engine half on stdin/stdout (token ids
// only; the server tokenizes, applies the chat template, matches stop strings and parses tools).
//
//   sfnx --serve --native MODEL.gguf --mtp RT_DIR --draft-vocab VOCAB.bin [--max-context N] [--spec K] [--lookup K]
//        [--conversation-cache-mib M] [--batch SLOTS]
//
// One request alone: GEN <max_new> [key=value ...] <ids>, answered with PP <done> <total> per prompt chunk, RESUME
// <reused>, T <id> per token (speculative: the draft layer's chain and n-gram lookups, verified a window at a time),
// DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>, or ERR
// (prompt_tokens: the prompt's tokens the lane holds, reused ones included; on a cancelled read as far as it got).
// STOP any time ends it. BYIELD <slot> during its prompt read ends the read at the next chunk, the part read left in
// that (free) slot for a BGEN there to go on from: YIELDED <slot> <read> <number>, then DONE ... cancel (the number is the
// request's own, counted from 1 over all of them, for BGONE). With --batch (INFO
// batch_slots): BGEN <slot> <max_new> ... reads a prompt into a slot (each slot a lane) between the decoding slots'
// windows, answers its first token as T + DONE, then BADM <slot> 1 if it goes on; decoding slots share windows (a row
// each and their drafts: src/batch.hpp; one row each with FNX_BATCH_DRAFTS=0) and stream BT <slot> <id> ... BDONE <slot>
// <produced> <finish> <ms> <drafts_accepted> <drafts_offered> <rounds> (the batched windows after its first token;
// drafts 0 with FNX_BATCH_DRAFTS=0). BWAIT <slot>, every ten seconds: the one in that slot has to wait, for the K/V pool is
// full or its prompt is in line (INFO waits=1; Server::may_be_silent). INFO line=1: prompts may be read in line (FNX_DS41_READ_LINE). A
// request may then have DONE 0 and BADM 1 as its read begins, and its first PP says from where that goes on. BSTOP <slot> ends a decoding slot, or its prompt read at the next chunk (DONE ...
// cancel, then BADM <slot> 0), and so does a STOP for the request decoding in a slot; BYIELD <slot> ends its prompt
// read at the next chunk (YIELDED <slot> <read> <number>). Its lane is then nobody else's until its next BGEN, or until
// BGONE <slot> <number> says that it does not come. STOP, BSTOP and BYIELD act on the requests whose lines came before
// them (sfnx_input.hpp). A request sent with number=N (INFO numbers=1) has " #N" at the end of every line about it, an ERR too. An ERR without one is the engine's
// own: it ends.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef SFNX_SERVER_TEST
#include "sfnx_server_fake.hpp"
#else
#include "../src/batch.hpp"
#include "../src/engine.hpp"
#include "../src/session.hpp"
#endif
#include "../src/env.hpp"
#include "../src/given_replies.hpp"
#include "sfnx_input.hpp"
#include "serve_clone.hpp"
#include "serve_pages.hpp"
#include "serve_reads.hpp"
#include "serve_sched.hpp"
#if FNX_DS41
#include "../src/ds41_bulk_plan.hpp"
#include "../src/ds41_server_pair.hpp"
#include "../src/ds41_prompt_pipeline.hpp"
#include "../src/ds41_route_report.hpp"
#include "../src/ds41_admit_overlap.hpp"
#include "../src/ds41_runtime.hpp"
#include "../src/ds41_window_option.hpp"
#include "../src/pipe.hpp"
#endif

// Whether this build's reads can go through the stages one behind the other (FNX_DS41_READ_LINE): DeepSeek's, and the server's test, whose engine has no model
#if FNX_DS41 || defined(SFNX_SERVER_TEST)
#define READS_IN_LINE 1
#else
#define READS_IN_LINE 0
#endif

namespace {

using sfnx::Input;
using sfnx::MAX_SLOTS;
using sfnx::Running;
// the reply's end and the token that opens each message (the turn checkpoints): front/engine_limits.py ENGINE_IDS
// ---- ds41 WP11b: block/lookup drafts have no MTP attachment.
#if FNX_DS41
const std::vector<int> EOS{1};
constexpr int TURN = 128803;
#elif FNX_NANO
const std::vector<int> EOS{2};   // </s>
constexpr int TURN = 3;          // [INST]
#else
const std::vector<int> EOS{248044, 248046};
constexpr int TURN = 248045;
#endif

std::mutex out_mu;
std::function<long(const std::string&)> number_of;   // a line's request, by the number the front end gave it (number=); 0: none. It stands at the line's end: " #<number>"
void say(const std::string& line) {
    const long number = number_of ? number_of(line) : 0;
    std::lock_guard<std::mutex> lk(out_mu);
    std::fwrite(line.data(), 1, line.size(), stdout);
    if (number) std::fprintf(stdout, " #%ld", number);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

struct Args {
    std::string gguf, mtp_dir, draft_vocab;
    int max_ctx = 262144, K = 6, lookup = 15, batch = 1;
    long cache_mib = 0;   // checkpoints and parked conversations in host memory (0: none)
    bool vision = false;  // GENI / BGENI: prompts with images (embeddings from sfnx-vision)
};

Args parse_args(int argc, char** argv) {
    Args a;
    bool serve = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(k + " needs a value");
            return argv[++i];
        };
        if (k == "--serve") serve = true;
        else if (k == "--native") a.gguf = val();
        else if (k == "--mtp") a.mtp_dir = val();
        else if (k == "--draft-vocab") a.draft_vocab = val();
        else if (k == "--max-context") a.max_ctx = std::stoi(val());
        else if (k == "--spec") a.K = std::stoi(val());
        else if (k == "--lookup") a.lookup = std::stoi(val());
        else if (k == "--conversation-cache-mib") a.cache_mib = std::stol(val());
        else if (k == "--batch") a.batch = std::stoi(val());
        else if (k == "--layer-split") val();   // Strata's layer split; sFNX splits every layer across the cards
        else if (k == "--rope-scale") {   // YaRN for a longer context: the engine reads it as FNX_ROPE_SCALE
            const std::string s = val();
            if (const char* e = std::getenv("FNX_ROPE_SCALE"); e && s != e)
                throw std::runtime_error("--rope-scale " + s + " and FNX_ROPE_SCALE=" + e + " disagree");
            ::setenv("FNX_ROPE_SCALE", s.c_str(), 1);
        }
        else if (k == "--vision") a.vision = true;
        else throw std::runtime_error("unknown argument " + k);
    }
    if (!serve) throw std::runtime_error("sfnx runs as --serve");
#if FNX_DS41
    if(a.gguf.empty())throw std::runtime_error("--native is required");
#else
    if (a.gguf.empty() || a.mtp_dir.empty()) throw std::runtime_error("--native and --mtp are required");
#endif
    if (a.batch < 1 || a.batch > MAX_SLOTS) throw std::runtime_error("--batch must be 1.." + std::to_string(MAX_SLOTS));
    fnx::rope_scale();   // a bad scale stops here, not after the minute of loading (the context's limit needs the model)
    return a;
}

// GEN <max_new> [key=value ...] <ids csv>, BGEN <slot> <max_new> ...; with images GENI / BGENI, the embeddings file
// (sfnx-vision records) before the ids
struct GenReq {
    long seq = 0;   // its number among the request lines (Input)
    long number = 0;   // the front end's own (number=), 0: none
    int slot = -1;
    int max_new = 0;
    fnx::Sampling s;
    fnx::ReadHints hints;
    std::vector<int> ids;
    std::vector<float> img_rows;   // every image's rows, in prompt order (hints.images point into it)
    GenReq() = default;
    GenReq(GenReq&&) = default;   // a vector's move keeps its buffer, so hints.images stay valid
    GenReq& operator=(GenReq&&) = default;
    GenReq(const GenReq&) = delete;   // a copy's hints.images would point into the original's img_rows
    GenReq& operator=(const GenReq&) = delete;
};

uint64_t mix64(uint64_t x) {   // splitmix64's finalizer
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// the images of a GENI prompt: the file's records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
// order, each on its run of n image-pad tokens. Each picture's cells get ids of their own from its key (the server's
// hash of the picture, else its rows') and grid, so the conversation cache matches a picture by what it is
void attach_images(GenReq& r, const std::string& path, const std::vector<uint64_t>& keys, int pad) {
    struct Rec {
        int n, nx, ny;
        size_t off;
    };
    std::vector<Rec> recs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("GENI: cannot open " + path);
    for (;;) {
        int32_t h[5];
        const size_t got = std::fread(h, 4, 5, f);
        if (got == 0) break;
        if (got != 5 || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] || h[4] != fnx::N) {
            std::fclose(f);
            throw std::runtime_error("GENI: bad embeddings file (expected sfnx-vision records of width " + std::to_string(fnx::N) + ")");
        }
        const size_t off = r.img_rows.size(), cnt = (size_t) h[1] * fnx::N;
        r.img_rows.resize(off + cnt);
        if (std::fread(r.img_rows.data() + off, 4, cnt, f) != cnt) {
            std::fclose(f);
            throw std::runtime_error("GENI: short embeddings file");
        }
        recs.push_back({h[1], h[2], h[3], off});
    }
    std::fclose(f);
    if (!keys.empty() && keys.size() != recs.size()) throw std::runtime_error("GENI: img_keys and the file's images differ in number");
    size_t k = 0;
    for (size_t i = 0; i < r.ids.size();) {
        if (r.ids[i] != pad) {
            ++i;
            continue;
        }
        if (k >= recs.size()) throw std::runtime_error("GENI: the prompt has more images than the embeddings file");
        const Rec& im = recs[k];
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t key = fnv1a(grid, sizeof grid);
        key = keys.empty() ? fnv1a(r.img_rows.data() + im.off, (size_t) im.n * fnx::N * 4, key) : fnv1a(&keys[k], 8, key);
        for (int j = 0; j < im.n; ++j) {
            if (i + j >= r.ids.size() || r.ids[i + j] != pad)
                throw std::runtime_error("GENI: image " + std::to_string(k + 1) + " has " + std::to_string(im.n) + " rows but fewer image-pad tokens");
            r.ids[i + j] = fnx::Engine::IMAGE_TOK | (int) (mix64(key + (uint64_t) j) & (fnx::Engine::IMAGE_TOK - 1));
        }
        r.hints.images.push_back(fnx::Engine::Image{(int) i, im.n, im.nx, im.ny, nullptr});
        i += im.n;
        ++k;
    }
    if (k != recs.size()) throw std::runtime_error("GENI: the embeddings file has more images than the prompt");
    if (r.ids.back() >= fnx::Engine::IMAGE_TOK) throw std::runtime_error("GENI: the prompt cannot end in an image");
    for (size_t j = 0; j < recs.size(); ++j) r.hints.images[j].rows = r.img_rows.data() + recs[j].off;
}

// a request line's fields, each parsed whole (the field named in the error): an int, a float, a 64-bit hex key
int field_int(const std::string& cmd, const std::string& key, const std::string& v) {
    long long x = 0;
    if (!fnx::parse_whole(v.c_str(), x) || x < INT32_MIN || x > INT32_MAX)
        throw std::runtime_error(cmd + ": " + key + "=" + v + " is not a whole number");
    return (int) x;
}

float field_float(const std::string& cmd, const std::string& key, const std::string& v) {
    double x = 0;
    if (!fnx::parse_number(v.c_str(), x) || !std::isfinite((float) x)) throw std::runtime_error(cmd + ": " + key + "=" + v + " is not a number");
    return (float) x;
}

uint64_t field_hex64(const std::string& cmd, const std::string& key, const std::string& v) {
    if (v.empty() || v.size() > 16 || v.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
        throw std::runtime_error(cmd + ": " + key + " holds '" + v + "', not 1 to 16 hex digits");
    return std::stoull(v, nullptr, 16);
}

// a comma-separated list's items, empty ones included ("1,,2" has three; "" has one, empty)
std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out(1);
    for (char ch : s) {
        if (ch == ',') out.emplace_back();
        else out.back() += ch;
    }
    return out;
}

GenReq parse_gen(const std::string& line, int vocab, int pad, bool batch, bool images) {
    sfnx::Words is{line};
    std::string cmd, word;
    GenReq r;
    is.next(cmd);
    if (batch) {
        if (!is.next(word)) throw std::runtime_error(cmd + ": no slot");
        r.slot = field_int(cmd, "slot", word);
    }
    if (!is.next(word)) throw std::runtime_error(cmd + ": no max_new");
    r.max_new = field_int(cmd, "max_new", word);
    if (r.max_new < 1) throw std::runtime_error(cmd + ": max_new must be a number >= 1");
    std::string ids, emb_path;
    std::vector<uint64_t> img_keys;
    while (is.next(word)) {
        const size_t eq = word.find('=');
        if (eq == std::string::npos) {
            if (images && emb_path.empty()) {
                emb_path = word;
                continue;
            }
            ids = word;
            break;
        }
        const std::string k = word.substr(0, eq), v = word.substr(eq + 1);
        if (k == "img_keys") {
            for (const std::string& h : split_commas(v)) img_keys.push_back(field_hex64(cmd, k, h));
            continue;
        }
        if (k == "temperature") r.s.temperature = field_float(cmd, k, v);
        else if (k == "top_p") r.s.top_p = field_float(cmd, k, v);
        else if (k == "top_k") r.s.top_k = field_int(cmd, k, v);
        else if (k == "min_p") r.s.min_p = field_float(cmd, k, v);
        else if (k == "penalty_repeat") r.s.pen_repeat = field_float(cmd, k, v);
        else if (k == "penalty_freq") r.s.pen_freq = field_float(cmd, k, v);
        else if (k == "penalty_present") r.s.pen_present = field_float(cmd, k, v);
        else if (k == "penalty_last_n") r.s.pen_last_n = field_int(cmd, k, v);
        else if (k == "seed") {   // 0 to 2^64-1; no seed= draws one from std::random_device
            if (v.empty() || v.size() > 20 || v.find_first_not_of("0123456789") != std::string::npos ||
                (v.size() == 20 && v > "18446744073709551615"))
                throw std::runtime_error(cmd + ": seed=" + v + " is not a whole number from 0 to 2^64-1");
            r.s.seed = std::stoull(v);
        }
        else if (k == "logit_bias") throw std::runtime_error(cmd + ": logit_bias is not supported");
        else if (k == "keep") r.hints.keep = field_int(cmd, k, v);
        else if (k == "number") r.number = field_int(cmd, k, v);
        else if (k == "ckpt") {
            if (v != "0" && v != "1") throw std::runtime_error(cmd + ": ckpt=" + v + " is not 0 or 1");
            r.hints.cache = v == "1";
        }
        else if (k == "pin") {   // a client's strata_prefix: sFNX's cache has no pinned checkpoints
            static bool said = false;
            if (!said) std::fprintf(stderr, "sfnx: pin= (a client's strata_prefix) is not supported: such requests go on without it\n");
            said = true;
        }
        // Strata's per-request engine tuning (strata_tune) and its control vector: nothing in sFNX to set
        else if (k == "pcie_frac" || k == "spec_min_p" || k == "pipe" || k == "aux_cpus" || k == "cvec") {
            static std::set<std::string> said;
            if (said.insert(k).second)
                std::fprintf(stderr, "sfnx: %s= (Strata's per-request engine tuning or control vector) has nothing to set in sfnx: "
                                     "such requests go on without it\n", k.c_str());
        }
        else throw std::runtime_error(cmd + ": unknown key " + k);
    }
    if (is.next(word)) throw std::runtime_error(cmd + ": text after the token ids");
    if (ids.empty()) throw std::runtime_error(cmd + ": no token ids");
    try {
        fnx::check_sampling(r.s);
    } catch (const std::runtime_error& ex) {
        throw std::runtime_error(cmd + ": " + ex.what());
    }
    if (const std::string wrong = sfnx::read_ids(ids, vocab, r.ids); !wrong.empty()) throw std::runtime_error(cmd + ": " + wrong);
    if (images) attach_images(r, emb_path, img_keys, pad);
    // SFNX_TEST_PROMPT=FILE.bin with SFNX_TEST_PROMPT_CONFIRM=1 (measurements only; check_test_prompt at start): a text
    // request's ids replaced by the file's, so a request through the front end reads exactly the tokens fnx_run reads
    if (const char* tp = std::getenv("SFNX_TEST_PROMPT"); tp && !images) {
        std::FILE* f = std::fopen(tp, "rb");
        if (!f) throw std::runtime_error(std::string("SFNX_TEST_PROMPT: cannot open ") + tp);
        uint32_t nl = 0, nd = 0;
        int64_t ne = 0;
        const bool head = std::fread(&nl, 4, 1, f) == 1 && std::fseek(f, nl, SEEK_CUR) == 0 && std::fread(&nd, 4, 1, f) == 1 &&
                          std::fread(&ne, 8, 1, f) == 1;
        if (!head || ne < 1 || ne > 0x7fffffffLL) {
            std::fclose(f);
            throw std::runtime_error(std::string("SFNX_TEST_PROMPT: ") + tp + " has no valid tokens header");
        }
        std::vector<float> v((size_t) ne);
        const bool full = std::fread(v.data(), 4, v.size(), f) == v.size();
        std::fclose(f);
        if (!full) throw std::runtime_error("SFNX_TEST_PROMPT: short file");
        r.ids.clear();
        for (float x : v) {
            if (!(x >= 0.f && x < (float) vocab) || x != (float) (int) x)
                throw std::runtime_error(std::string("SFNX_TEST_PROMPT: ") + tp + " holds a value that is not a token id");
            r.ids.push_back((int) x);
        }
        std::fprintf(stderr, "sfnx: SFNX_TEST_PROMPT: the request reads %s (%zu tokens) instead\n", tp, r.ids.size());
    }
    return r;
}

struct Interrupted {   // a prompt read ended at a chunk boundary (BYIELD, STOP)
    int read;
};

bool is_eos(int t) {
    for (int e : EOS)
        if (t == e) return true;
    return false;
}

std::vector<int> tail(const std::vector<int>& v, int n) {
    return std::vector<int>(v.size() > (size_t) n ? v.end() - n : v.begin(), v.end());
}

// the length of the shared prefix of two token sequences (best_slot's scan and admit()'s clone scan both need it)
static size_t common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
    size_t k = 0;
    while (k < a.size() && k < b.size() && a[k] == b[k]) ++k;
    return k;
}

// a slot: a lane with its conversation, and when decoding in the batch its request's state
struct Slot {
    int lane = -1;
    std::unique_ptr<fnx::Session> sess;
    bool decoding = false;
    long seq = 0;   // the request it reads or decodes for (Input's number: BSTOP and BYIELD for it)
    long number = 0;   // ... and the front end's
    int max_new = 0, produced = 0, x = -1;
    bool told = false;   // its BDONE has gone out, and it is still to be taken back (FNX_DONE_EARLY)
    int rounds = 0;   // batched windows it was in (after its first token's)
#if FNX_DS41
    int paired_rounds = 0;
#endif
    fnx::Sampling s;
    std::mt19937_64 rng;
    std::vector<int> recent;   // the tokens before the next pick (the penalty window's)
    std::chrono::steady_clock::time_point t0;
    long used = 0;   // last admission or finish, for choosing which idle lane to park
    std::chrono::steady_clock::time_point idle_since;   // its last reply's end (an arena's idle lanes park after IDLE_PARK)
    // a decoding slot whose conversation was taken off its lane because the pool ran out (every decoding lane needed
    // a page): its request state stays, and so does its lane (never dealt to another slot meanwhile); it resumes from
    // `held` (its conversation, x not among it; kept here, not in the conversation cache, so nothing evicts it) once
    // there is room for it again
    bool paused = false;
    std::shared_ptr<fnx::Engine::SeqState> held;
    int sat_out = 0;   // windows in a row it was left out of for want of a free page
    fnx::BatchLane bl;   // with FNX_BATCH_DRAFTS: its next row, drafts and sampler (x and recent are not used)
    double read_ms = 0;    // of a request that was answered as its read began: its DONE had no time yet, and its BDONE has it as one word more
    bool on_way = false;   // its prompt is in line for the stages or on one of them (FNX_DS41_READ_LINE): the lane is not idle, though nobody decodes on it yet
    // a lab's (given_replies.hpp): the request's prompt, its reply if that is given beforehand, and whether that is still to end
    uint64_t prompt_key = 0;
    const fnx::GivenReply* given = nullptr;
    bool reply_open = false;
    bool free() const { return !decoding && !paused && !on_way; }
};

constexpr int pages_for(int n_pos) { return n_pos / fnx::KVP_POS + 1; }
// pages of growth each decoding lane gets before a paused slot resumes (16: ~3k tokens)
constexpr int RESUME_ROOM = 16;
// an admission waits until the prompt and this much of its reply (or all of max_new, if less) fit the pool
constexpr int ADMIT_REPLY = 2048;
// a second request for a sequence already live on another lane: copy it only when nearly all of it is reusable. A short
// shared system prompt, or a long reply after the shared part, is cheaper to read normally than to copy in full.
// When it pays, and what it costs: serve_clone.hpp.
// FNX_ARENA: while experts are lent to the K/V pool, a lane idle this long has its conversation parked to host memory
// (an agent between tool calls comes back within seconds; an ended conversation never does), so the pages free and
// the slots go back to the experts; the upkeep runs at most this often
constexpr std::chrono::seconds IDLE_PARK{120}, UPKEEP{5};

struct About {   // while a request is looked at, its prompt is read or it runs alone: the number that its lines have at their end (number_of)
    long& now;
    const long was;
    About(long& at, long number) : now(at), was(at) { now = number; }
    ~About() { now = was; }
};
// a request line's number=N before anything of it has been read, for what is wrong with it. 0: it has none
long number_in(const std::string& line) {
    const size_t at = line.find(" number=");
    return at == std::string::npos ? 0 : std::atol(line.c_str() + at + 8);
}

struct Server {
    Args a;
    fnx::Model& m;
    fnx::Engine& e;
    Input& in;
    std::shared_ptr<fnx::ConvCache> cache;
    std::vector<Slot> slots;
    long about = 0;   // (About)
    long clock = 0;
    // FNX_READ_DECODE_SHARE=s (0 to 0.5; default 0, one window after each chunk): while a long prompt is read, the decoding
    // lanes get about s of the time: after each pass but the last, windows until they have run s / (1 - s) of the pass's
    const double read_share = [] {
        const double v = fnx::env_num("FNX_READ_DECODE_SHARE", 0.0);
        if (!(v >= 0.0 && v <= 0.5)) throw std::runtime_error("FNX_READ_DECODE_SHARE: 0 to 0.5");
        if (FNX_DS41 && v > 0.0) throw std::runtime_error("FNX_READ_DECODE_SHARE: DeepSeek's reads have FNX_DS41_BULK_SHARED_PCT");
        return v;
    }();
    int reading = -1;   // the slot whose prompt is being read (its lane is never parked for room)
    // A value for as long as this is there, however that ends
    template <class T> struct While {
        T& at;
        const T was;
        While(T& a, T v) : at(a), was(std::exchange(a, v)) {}
        ~While() { at = was; }
        While(const While&) = delete;
    };
#if READS_IN_LINE
    // FNX_DS41_READ_LINE: prompts of one piece, one behind the other on their way through the stages. Nothing stops a piece that has begun, and it ends where its
    // prompt does: its request can have no better answer later on, and has it then (DONE, BADM), so that the front end sends the next one. All that follows goes by the
    // slot: its tokens as BT, its end as BDONE.
    struct InLine {
        int slot;
        long id;        // its number in line
        GenReq r;
        fnx::GenStats st;
        int tokens;     // to be read
        bool answered;
    };
    std::deque<InLine> line;
    int line_most = 0;      // tokens of a prompt that goes this way, at most; 0: none does
    sfnx::ReadsRule line_rule;
    int line_beside_to = 0;   // from so many tokens on a read in line shares the cards with nobody (ReadLine::shares)
    bool reads_on_way() const { return !line.empty(); }
    const char* announces() const { return line_most ? " line=1" : ""; }   // (INFO)
#else
    static constexpr bool reads_on_way() { return false; }
    static constexpr const char* announces() { return ""; }
    static constexpr bool line_now() { return false; }
#endif
    std::chrono::steady_clock::time_point wrote = std::chrono::steady_clock::now();   // when the last window of whoever decodes was over: for reads in line alone
    std::unique_ptr<fnx::BatchDecoder> dec;   // FNX_BATCH_DRAFTS: the batched windows carry drafts
    std::unique_ptr<fnx::LabReplies> replies;   // FNX_REPLIES_IN, FNX_REPLIES_OUT (a lab's)
#if FNX_DS41
    const bool pair_windows = fnx::ds41::paired_server_option();
    const int admit_stride = fnx::ds41::admission_stride(pair_windows);
    const bool overlap = fnx::ds41::admit_overlap_option(pair_windows, admit_stride, m.ds41_rt && m.ds41_rt->cpu_tier);
    const bool prompt_pairs = fnx::ds41::server_prompt_pairs_option(e.can_pair_prompt(), overlap, admit_stride);
    const fnx::ds41::BulkShare shared = fnx::ds41::bulk_share_option(prompt_pairs && e.reads_in_bulk());
    const bool beside = shared.rows && m.ds41_rt && m.ds41_rt->bulk_now.beside;
    const bool solo_routes = fnx::ds41::solo_routes_option(m.ds41_rt && m.ds41_rt->cpu_tier);
    // FNX_DS41_DRAFT_FIRST=1: a request's first token comes out of the first window its lane shares with the others, drafts behind it, and not out
    // of a window of its own that they wait for. (Session::generate reads it too: alone, the first window has drafts.)
    const bool draft_first = fnx::env_int("FNX_DS41_DRAFT_FIRST", 0) != 0;
    fnx::ds41::AdmissionTicket<fnx::BatchDecoder> companion;
#endif

    // Two groups of streams, each with a window of its own on its way: one group's is on the second stage while the first works for
    // the other, and as soon as a window has settled its group's next one starts. (With FNX_DS41_SERVER_PIPE=1, from two streams on, at any
    // temperature.) Whatever else uses the engine drains it first.
    sfnx::ServeSched<fnx::BatchDecoder::Pending> pipe;
    std::vector<std::pair<int, fnx::Finish>> pipe_done;
#if FNX_DS41
    const bool pipe_on = fnx::ds41::server_pipe_option(pair_windows, fnx::nstages(), fnx::windows_at_once());
#else
    const bool pipe_on = fnx::staged() && fnx::stage_slots() >= 2;
#endif

    // the window of the other group behind the one that settles now, for what this group's next one may hold (FNX_DRAFT_EXTRA). None where a prompt is read or waits for it: the groups end for that
    fnx::Beside other_window() {
        const auto* p = pipe.next();
        if (!p || reading >= 0 || reads_on_way() || in.waiting()) return {};
        return {(int) p->rows.size(), (int) p->lanes.size()};
    }
    void settle_pipe(fnx::BatchDecoder::Pending& p, const std::vector<int>& rows, const fnx::Beside& beside = {}) {
        std::vector<int> limit;
        for (int i : rows) limit.push_back(slots[(size_t) i].max_new - slots[(size_t) i].produced);
        const auto got = dec->settle(p, limit, [&](int r, int tok) {
            Slot& sl = slots[(size_t) rows[(size_t) r]];
            say("BT " + std::to_string(rows[(size_t) r]) + " " + std::to_string(tok));
            ++sl.produced;
        }, beside);
        for (size_t r = 0; r < rows.size(); ++r) {
            const int i = rows[r];
            const Slot& sl = slots[(size_t) i];
            const size_t n = pipe_done.size();
            if (got[r].eos) pipe_done.emplace_back(i, fnx::Finish::stop);
            else if (sl.produced >= sl.max_new || slot_stopped(i))
                pipe_done.emplace_back(i, slot_stopped(i) ? fnx::Finish::cancel : fnx::Finish::length);
            if (done_early && pipe_done.size() > n) say_done(i, pipe_done.back().second);
        }
    }

    // FNX_DS41_BALANCE (serve_sched.hpp): who begins together with whom
#if FNX_DS41 || defined(SFNX_SERVER_TEST)
    sfnx::BalanceOption balance{pipe_on};
#else
    sfnx::BalanceOption balance;
#endif
    std::string began;     // FNX_DS41_BALANCE_LOG: the rows of the windows since the last start, and when each began
    int began_left = 0;
    std::chrono::steady_clock::time_point began_at{};
    void say_began() {
        if (!began.empty()) std::fprintf(stderr, "sfnx: two windows went on:%s\n", began.c_str());
        began.clear(), began_left = 0;
    }

    long drains = 0;   // that found a window on its way (busy_line)
    void drain_pipe() {
        drains += !pipe.empty();
        say_began();
        pipe.drain([&](auto& p, const auto& rows) { settle_pipe(p, rows); });
        // finish_slot reads the tier's counters too: only after every window is committed.
        const auto done = std::move(pipe_done);
        pipe_done.clear();
        for (const auto& d : done) finish_slot(d.first, d.second);
    }

    fnx::BatchDecoder::Pending launch_pipe(const std::vector<int>& rows) {
        std::vector<fnx::BatchLane*> ls;
        std::vector<int> left;
        for (int i : rows) {
            Slot& sl = slots[(size_t) i];
            ls.push_back(&sl.bl);
            left.push_back(sl.max_new - sl.produced);
            ++sl.rounds;
        }
        fnx::BatchDecoder::fit(ls);   // (where a lane sat out for want of a page the others may be in other groups than they were fitted in)
        if (began_left > 0) {
            int all = 0;
            for (const fnx::BatchLane* l : ls) all += l->rows();
            char t[48];
            std::snprintf(t, sizeof t, " %d@%.1f", all, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began_at).count());
            began += t;
            if (--began_left == 0) say_began();
        }
        return dec->launch(ls, left);
    }

    bool pipe_ready(const std::vector<int>& rows) {
        if (!pipe_done.empty()) return false;
        std::vector<fnx::BatchLane*> ls;
        for (int i : rows) ls.push_back(&slots[(size_t) i].bl);
        fnx::BatchDecoder::fit(ls);
        int want = 0;
        for (int i : rows) {
            const Slot& sl = slots[(size_t) i];
            want += std::max(0, pages_for(e.lane_pos(sl.lane) + sl.bl.rows()) - e.lane_pages(sl.lane));
        }
        return want <= e.free_pages();   // (a shortage goes the ordinary way, after a drain)
    }

    // slot i's request is ended by BSTOP <i>, or by a STOP that came while it was the latest request line (STOP acts on
    // the latest request, which here decodes in a slot)
    bool slot_stopped(int i) const {
        return in.stopped(i, slots[(size_t) i].seq);
    }

    // free pool pages until `need` are free: the idle lanes' conversations to host memory, least recently used first
    // (never slot `keep`'s); false when the idle lanes do not hold enough
    bool make_room(int need, int keep) {
        drain_pipe();
        while (e.free_pages() < need) {
            int k = -1;
            for (int i = 0; i < (int) slots.size(); ++i) {
                const Slot& s = slots[(size_t) i];
                if (i == keep || i == reading || !s.free() || s.lane < 0 || e.lane_pages(s.lane) == 0) continue;
                if (k < 0 || s.used < slots[(size_t) k].used) k = i;
            }
            if (k < 0) return false;
            const int was = e.lane();
            std::fprintf(stderr, "sfnx: K/V pool short (%d pages free, %d wanted): slot %d's conversation parked\n", e.free_pages(), need, k);
            slots[(size_t) k].sess->park();
            e.use_lane(was);
        }
        return true;
    }

    // FNX_ARENA, while experts are lent: idle lanes past IDLE_PARK parked, then the slots the freed pages allow given
    // back (Engine::arena_reclaim: not within its hold after a lend)
    std::chrono::steady_clock::time_point last_upkeep;
    void upkeep() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_upkeep < UPKEEP) return;
        last_upkeep = now;
        bool lent = false;
        for (int v : e.arena_lent()) lent = lent || v > 0;
        if (!lent) return;
        drain_pipe();
        const int was = e.lane();
        for (int i = 0; i < (int) slots.size(); ++i) {
            Slot& s = slots[(size_t) i];
            if (!s.free() || i == reading || s.lane < 0 || e.lane_pages(s.lane) == 0 || now - s.idle_since < IDLE_PARK) continue;
            std::fprintf(stderr, "sfnx: slot %d idle %.0f s while experts are lent: its conversation parked\n", i,
                         std::chrono::duration<double>(now - s.idle_since).count());
            s.sess->park();
        }
        e.use_lane(was);
        e.arena_reclaim();
    }

    ~Server() { in.hear(nullptr), number_of = nullptr; }   // (the input's thread goes on without it. Under the input's lock: a call that has begun is over by then, and there is no other)
    Server(const Args& args, fnx::Model& model, fnx::Engine& eng, Input& input) : a(args), m(model), e(eng), in(input) {
        number_of = [this](const std::string& line) {
            const std::string what = line.substr(0, line.find(' '));
            if (what == "BT" || what == "BDONE" || what == "BWAIT") return slots[(size_t) std::atoi(line.c_str() + what.size())].number;
            return what == "PP" || what == "T" || what == "DONE" || what == "BADM" || what == "YIELDED" || what == "RESUME" || what == "ERR" ? about : 0;
        };
#if FNX_DS41
        if (solo_routes) std::fprintf(stderr, "sfnx: DS41 frozen solo route snapshots enabled, prompt and verify\n");
        if (prompt_pairs) std::fprintf(stderr, "sfnx: DS41 idle text prompt pairs enabled, progress at most 64 rows apart\n");
        if (pair_windows) {
            fnx::ds41::require_pair_support(fnx::batch_drafts() == fnx::BatchDrafts::block, a.batch,
                                            fnx::nstages(), fnx::stage_slots());
            std::fprintf(stderr, "sfnx: DS41 paired decode enabled for 4..6 greedy slots\n");
            if (overlap) std::fprintf(stderr, "sfnx: DS41 prompt overlap enabled for 1..3 greedy slots\n");
            if (admit_stride == 2) std::fprintf(stderr, "sfnx: DS41 admission stride 2, defer below 300 ms\n");
        }
#endif
#if READS_IN_LINE
        if (e.read_line().how) {
#if FNX_DS41
            if (!shared.rows || overlap || pair_windows)
                throw std::runtime_error("FNX_DS41_READ_LINE needs FNX_DS41_BULK_SHARED, and neither FNX_DS41_ADMIT_OVERLAP nor paired windows");
            line_most = std::min(shared.rows, e.line_most());
#else
            line_most = e.line_most();
#endif
            line_rule.stand_ms = e.read_line().stand_ms, line_beside_to = e.read_line().beside_to;
            lab_start();
            in.hear([this] { e.line_poke(); });
            std::fprintf(stderr, "sfnx: prompts of up to %d tokens in line for the stages, the next one ready when the last is through%s; whoever writes stands still for %d ms at most\n",
                         line_most, e.read_line().together() ? (", or beside it up to " + std::to_string(e.read_line().together()) + " tokens of both").c_str() : "", e.read_line().stand_ms);
        }
#endif
        cache = std::make_shared<fnx::ConvCache>();
        cache->budget = (size_t) a.cache_mib << 20;
        slots.resize((size_t) a.batch);
        slots[0].lane = 0;
        slots[0].sess = std::make_unique<fnx::Session>(e, a.K, a.lookup, EOS, TURN, cache, 0);
        // every lane and every window graph now: what they take, taken before the first request
        for (int i = 1; i < a.batch; ++i) lane_for(i);
        if (a.batch > 1 && fnx::batch_drafts() != fnx::BatchDrafts::off)
            dec = std::make_unique<fnx::BatchDecoder>(e, a.K, a.lookup, EOS, fnx::batch_drafts());
#if FNX_DS41 || defined(SFNX_SERVER_TEST)
        const bool joins = pipe_on && dec;
#else
        const bool joins = false;
#endif
        if (join_at_once && !joins)
            throw std::runtime_error("FNX_JOIN_AT_ONCE needs DeepSeek's two groups of streams: FNX_DS41_SERVER_PIPE=1, FNX_BATCH_DRAFTS and --batch 2 or more");
        if (join_at_once && fnx::env_int("FNX_DS41_DRAFT_FIRST", 0))   // (that one admits without a window, and the next request's first piece would come before the others')
            throw std::runtime_error("FNX_JOIN_AT_ONCE and FNX_DS41_DRAFT_FIRST=1: one or the other");
        if ((replies = fnx::LabReplies::from_env(m.vocab, is_eos))) {
            // the words are set in the batch decoder's windows and at a read's end, and nowhere else
#if FNX_DS41
            const bool elsewhere = pair_windows || overlap || !fnx::ds41::server_slots_option();
#else
            const bool elsewhere = false;   // (a solo request is refused in run())
#endif
            if (!dec || elsewhere) throw std::runtime_error("FNX_REPLIES_IN and FNX_REPLIES_OUT need slots with drafts (--batch 2 or more, FNX_BATCH_DRAFTS), and with DeepSeek FNX_DS41_SERVER_SLOTS=1 and no paired decode");
            std::fprintf(stderr, "sfnx: %s\n", replies->gives() ? replies->loaded().c_str() : "fixed replies are written down: a lab's run");
        }
        e.prefill_windows = [this] { return any_decoding(); };   // progress() below runs their windows
#if !FNX_DS41
        e.warm_graphs();
#else
        vram_watch(fnx::ds41::warm_then_measure(e).mib);
        const long reserve = fnx::ds41::reserve_option(), headroom = (long) fnx::env_int("FNX_DS41_HEADROOM_MIB", 1024);
        for (size_t c = 0; c < vram_low.size(); ++c)
            if (vram_low[c] < reserve)
                throw std::runtime_error("card " + std::to_string(c) + " has " + std::to_string(vram_low[c]) + " MiB free with all in place that requests can need, and FNX_DS41_RESERVE_MIB asks for " +
                                         std::to_string(reserve) + ": FNX_DS41_HEADROOM_MIB=" + std::to_string(headroom + reserve - vram_low[c]) + " leaves it");
#endif
    }

#if FNX_DS41
    // The least memory each card had free so far, looked at after the load and as each request ends. K/V pages, rings and graphs are all there by
    // then, so it should stand still.
    std::vector<long> vram_low;
    void vram_watch() { vram_watch(e.free_vram_mib()); }
    void vram_watch(const std::vector<long>& now) {
        const auto was = vram_low;
        if (was.empty()) vram_low = now;
        for (size_t c = 0; c < now.size(); ++c) vram_low[c] = std::min(vram_low[c], now[c]);
        if (vram_low == was) return;
        std::string low;
        for (const long v : vram_low) low += (low.empty() ? "" : " / ") + std::to_string(v);
        std::fprintf(stderr, "sfnx: VRAM free at its lowest %s MiB\n", low.c_str());
    }
#else
    void vram_watch() {}
#endif

    // the slot's lane and session, made on first use (lane 0 is slot 0's from the start, but lanes move between
    // slots, so any slot may be the one without; a new lane takes pool pages)
    fnx::Session& lane_for(int slot) {
        Slot& sl = slots[(size_t) slot];
        if (sl.lane < 0) {
            sl.lane = e.add_lane();
            sl.sess = std::make_unique<fnx::Session>(e, a.K, a.lookup, EOS, TURN, cache, sl.lane);
        }
        return *sl.sess;
    }

    bool any_decoding() const {
        for (const Slot& s : slots)
            if (s.decoding || s.paused) return true;
        return false;
    }

    // the K/V pool is out of pages for every decoding lane and no idle lane can give any: the most recently admitted
    // decoding slot's conversation goes to host memory (its pages back to the pool) and the slot waits, request intact
    void pause_one(const std::vector<int>& rows) {
        int k = rows[0];
        for (int i : rows)
            if (slots[(size_t) i].t0 > slots[(size_t) k].t0) k = i;
        Slot& sl = slots[(size_t) k];
        const int was = e.lane();
        const auto t_p = std::chrono::steady_clock::now();
        sl.held = sl.sess->unload();
        e.use_lane(was);
        sl.decoding = false;
        sl.sat_out = 0;
        sl.paused = true;
        std::fprintf(stderr, "sfnx: K/V pool full: slot %d paused, its %zu tokens held in host memory in %.0f ms (%d pages free)\n", k,
                     sl.held->tokens.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p).count(),
                     e.free_pages());
    }

    // paused slots back, oldest admission first, while there is room for one (idle lanes are parked for it): its
    // conversation reloaded from the held state (a copy, not a read), then it decodes on from its next token
    void resume_paused() {
        if (reading >= 0 || reads_on_way()) return;   // not while a prompt read holds the engine (its progress runs the decoding windows)
        for (;;) {
            int k = -1;
            for (int i = 0; i < (int) slots.size(); ++i)
                if (slots[(size_t) i].paused && (k < 0 || slots[(size_t) i].t0 < slots[(size_t) k].t0)) k = i;
            if (k < 0) return;
            Slot& sl = slots[(size_t) k];
            // with room for every decoding lane, it included, to grow RESUME_ROOM pages, so it is not paused again at once
            // (alone, its own pages are enough: a conversation always fits the pool)
            int others = 0;
            for (const Slot& o : slots) others += o.decoding;
            const int need = pages_for((int) sl.held->tokens.size() + fnx::MAXT) + (others ? RESUME_ROOM * (others + 1) : 0) -
                             e.lane_pages(sl.lane);
            if (!make_room(need, k)) return;
            const int was = e.lane();
            const auto t_r = std::chrono::steady_clock::now();
            sl.sess->reload(*sl.held);
            e.use_lane(was);
            sl.paused = false;
            sl.decoding = true;
            const size_t n = sl.held->tokens.size();
            sl.held.reset();
            std::fprintf(stderr, "sfnx: slot %d resumed: its %zu tokens reloaded in %.0f ms\n", k, n,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_r).count());
        }
    }

    // FNX_ROUTE_COUNT=1 with FNX_ROUTE_FILE=path: the engine's expert tallies to path after every reply (u32
    // [decode | prompt][NL][NEXP])
    // FNX_ROUTE_TRACE=M with FNX_ROUTE_TRACE_FILE=path: decode's picks since the last reply appended to path
    // (check_route_env makes sure of the paths at start). A file that cannot be written ends that measurement, said on
    // stderr, and the engine serves on
    size_t traced = 0;
    bool trace_failed = false, count_failed = false;
    // v to path (fopen mode `mode`); false with errno set when any step fails
    static bool write_u32s(const char* path, const char* mode, const std::vector<unsigned>& v) {
        std::FILE* f = std::fopen(path, mode);
        if (!f) return false;
        const bool wrote = std::fwrite(v.data(), sizeof(unsigned), v.size(), f) == v.size();
        const int werr = errno;
        if (std::fclose(f) != 0) return false;
        errno = werr;
        return wrote;
    }
    void save_routes() {
        if (!trace_failed)
            if (const std::vector<unsigned> t = e.route_trace(traced); !t.empty()) {
                const char* tpath = std::getenv("FNX_ROUTE_TRACE_FILE");
                if (write_u32s(tpath, traced ? "ab" : "wb", t)) {
                    traced += t.size();
                } else {
                    std::fprintf(stderr, "sfnx: FNX_ROUTE_TRACE_FILE: cannot write %s (%s): route tracing stopped after %zu picks\n", tpath,
                                 std::strerror(errno), traced);
                    trace_failed = true;
                }
            }
        if (count_failed) return;
        const std::vector<unsigned> v = e.route_counts();
        if (v.empty()) return;
        const char* path = std::getenv("FNX_ROUTE_FILE");
        const std::string tmp = std::string(path) + ".tmp";
        if (!write_u32s(tmp.c_str(), "wb", v) || std::rename(tmp.c_str(), path) != 0) {
            std::fprintf(stderr, "sfnx: FNX_ROUTE_FILE: cannot write %s (%s): route counting stopped\n", path, std::strerror(errno));
            count_failed = true;
        }
    }

#if FNX_DS41
    // FNX_DS41_BUSY=1: every five seconds or so, where nothing is in flight, what the cards and the CPU did since the last time. The times are
    // CLOCK_MONOTONIC's, as a client on the same box reads them.
    double busy_since = 0;
    void busy_line() {
        if (e.in_flight() || e.bulk_reading()) return;
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (busy_since > 0 && now - busy_since < 5) return;
        if (const auto line = e.busy_report(); !line.empty() && busy_since > 0) std::fprintf(stderr, "sfnx busy %.3f to %.3f s: %s; %ld drains\n", busy_since, now, line.c_str(), drains);
        e.busy_start();
        drains = 0;
        busy_since = now;
    }
#else
    void busy_line() {}
#endif

    // FNX_DONE_EARLY=1 (off): a stream's BDONE goes out once its own last window has settled, not after the other group's as well, with which it has nothing to do. All that the
    // line says is final then. The slot is taken back as before, when nothing is on its way; a request for it waits until then. (Astra's idea)
    const bool done_early = fnx::env_int("FNX_DONE_EARLY", 0) != 0;
    void say_done(int i, fnx::Finish f) {
        Slot& sl = slots[(size_t) i];
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sl.t0).count();
        char buf[128];
        std::snprintf(buf, sizeof buf, "BDONE %d %d %s %.1f %ld %ld %d", i, sl.produced, fnx::finish_name(f), ms, dec ? sl.bl.accepted : 0L,
                      dec ? sl.bl.offered : 0L, sl.rounds);
        std::string end = buf;
        if (sl.read_ms > 0) std::snprintf(buf, sizeof buf, " %.1f", sl.read_ms), end += buf;
        say(end);
        sl.told = true;
    }

    // a lab's (given_replies.hpp): a request for its slot, before anything of it is looked at. false: it has no reply here, and has been told
    bool reply_begins(const GenReq& r) {
        const int i = r.slot;
        Slot& sl = slots[(size_t) i];
        const uint64_t key = fnx::fnv(r.ids.begin(), r.ids.end());
        if (sl.reply_open && key != sl.prompt_key) reply_ended(i, fnx::Finish::cancel);   // (the one before it left in its read. One that gave way comes with the same prompt)
        try {
            sl.given = replies->reply_to(key, r.max_new);
        } catch (const std::exception& ex) {
            say(std::string("ERR ") + ex.what());
            std::fprintf(stderr, "sfnx: slot %d: A LAB'S RUN IS VOID: %s\n", i, ex.what());
            return false;
        }
        sl.prompt_key = key, sl.reply_open = true;
        sl.bl.ctx.clear();   // (the last request's)
        sl.bl.given = sl.given ? &sl.given->words : nullptr;
        sl.bl.given_from = r.ids.size();
        return true;
    }
    // ... and its reply is over: what its lane has behind the prompt, or the one word it had before it got there
    void reply_ended(int i, fnx::Finish f, std::vector<int> words = {}) {
        Slot& sl = slots[(size_t) i];
        if (!replies || !sl.reply_open) return;
        if (sl.bl.ctx.size() > sl.bl.given_from) words.assign(sl.bl.ctx.begin() + (long) sl.bl.given_from, sl.bl.ctx.end());
        for (const std::string& t : replies->ended(sl.prompt_key, sl.bl.given_from, std::move(words), f, sl.given)) std::fprintf(stderr, "sfnx: slot %d %s\n", i, t.c_str());
        sl.reply_open = false;
        sl.given = nullptr;
        sl.bl.given = nullptr;
    }

    void finish_slot(int i, fnx::Finish f) {
        busy_line();
        Slot& sl = slots[(size_t) i];
        reply_ended(i, f);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sl.t0).count();
        if (!sl.told) say_done(i, f);
        sl.told = false;
        sl.decoding = false;
#if FNX_DS41
        if (pair_windows)
            std::fprintf(stderr, "sfnx: slot %d paired rounds %d of %d\n", i, sl.paired_rounds, sl.rounds);
#endif
        sl.sat_out = 0;
        sl.used = ++clock;
        sl.idle_since = std::chrono::steady_clock::now();
        int busy = 0;
        for (const Slot& o : slots) busy += o.decoding;
        std::fprintf(stderr, "sfnx: slot %d done: %d tokens in %.0f ms (%s), %d slots decoding%s; graph captures so far %llu solo, %llu batched, "
                             "%llu draft, %.0f ms\n",
                     i, sl.produced, ms, fnx::finish_name(f), busy,
                     dec ? (", drafts " + std::to_string(sl.bl.accepted) + " of " + std::to_string(sl.bl.offered)).c_str() : "", e.captures_solo,
                     e.captures_batched, e.captures_draft, e.captures_ms);
#if FNX_NANO || FNX_DS41   // ds41 WP6: the CPU expert tier's hit rate and exposed time since the last line (the decoding slots share windows)
        if (const std::string t = e.tier_line(true); !t.empty()) std::fprintf(stderr, "sfnx: slot %d: %s\n", i, t.c_str());
#endif
        vram_watch();
        save_routes();
    }

    // Who may be without a word for long though nothing is wrong. This alone says it: a request that is let in (it waits for pages, or for those on their way to be through), one whose prompt is in line or is
    // read there, and a stream that is put aside or has no window for want of a page. Not if it has been stopped. And nobody once the line has stood still for LINE_STILL, no visit begun or ended: a read is
    // stuck then, and whoever waits beside it waits for that. (One in line took 2.9 s at the longest of 1,709.)
    // BWAIT <slot> names each of them every ten seconds. The front end stops a request that it hears nothing of while the others go on (stream_silence_s): one that is stuck so much later, and LINE_STILL.
    static constexpr std::chrono::seconds LINE_STILL{30};
    int let_in = -1;                                      // the slot of a request until it is in line, or its read begins, which says by itself how far it is (PP)
    std::chrono::steady_clock::time_point line_moved{};   // when the line last got on, as of the last look at it
    bool may_be_silent(int i) const {
        const Slot& s = slots[(size_t) i];
        const bool waits = i == let_in || s.on_way || s.paused || s.sat_out > 0;
        return waits && !slot_stopped(i) && (!reads_on_way() || std::chrono::steady_clock::now() - line_moved < LINE_STILL);
    }
    std::chrono::milliseconds wait_word{10000};
    std::chrono::steady_clock::time_point waits_said{};
    void say_waits() {   // before each window, and at each step beside reads in line, of which there is one every second at least (READS_LOOK_MS)
        const auto now = std::chrono::steady_clock::now();
        if (now - waits_said < wait_word) return;
        waits_said = now;
        for (int i = 0; i < (int) slots.size(); ++i)
            if (may_be_silent(i)) say("BWAIT " + std::to_string(i));
    }

    // one window for every decoding slot: a row each
    // The decoding slots' next window, or one of theirs already on its way. false: none ran, every one of them waits for a page.
    bool decode_step() {
        say_waits();
        window_at = std::chrono::steady_clock::now();
        const bool ran = next_window();
        if (ran) wrote = std::chrono::steady_clock::now();
        return ran;
    }
    bool next_window() {
        if (!pipe.empty()) {
            bool stopped = false;
            for (int i = 0; i < (int) slots.size(); ++i)
                stopped = stopped || ((slots[(size_t) i].decoding || slots[(size_t) i].paused) && slot_stopped(i));
            if (stopped) drain_pipe();
            else {
                bool ready = true;
                pipe.step([&](auto& p, const auto& rows) { settle_pipe(p, rows, other_window()); },
                          [&](const auto& rows) { return ready = pipe_ready(rows); },
                          [&](const auto& rows) { return launch_pipe(rows); });
                if (!ready || !pipe_done.empty()) drain_pipe();
                return true;
            }
        }
        for (int i = 0; i < (int) slots.size(); ++i)
            if (slots[(size_t) i].paused && slot_stopped(i)) {
                slots[(size_t) i].paused = false;
                slots[(size_t) i].held.reset();
                finish_slot(i, fnx::Finish::cancel);
            }
        resume_paused();
        std::vector<int> rows;
        for (int i = 0; i < (int) slots.size(); ++i) {
            if (!slots[(size_t) i].decoding) continue;
            if (slot_stopped(i)) {
                finish_slot(i, fnx::Finish::cancel);
                continue;
            }
            rows.push_back(i);
        }
#if FNX_DS41
        // Split before the shared MAXT cut so each disjoint group can use a full row budget.
        if (pair_windows && dec && fnx::ds41::paired_server_step(
                e, *dec, slots, rows, pages_for,
                [](int i, int tok) { say("BT " + std::to_string(i) + " " + std::to_string(tok)); },
                [&](int i, bool eos) {
                    finish_slot(i, eos ? fnx::Finish::stop : slot_stopped(i) ? fnx::Finish::cancel : fnx::Finish::length);
                }))
            return true;
#endif
        // with drafts, a lane's rows: within the window's MAXT, then their pages if idle lanes can give them, else its
        // drafts cut to the pages it holds (at least its first row, which the loop below sees to as without drafts)
        std::vector<int> order = rows;   // who begins together: the first half and the rest
        bool pressed = false;            // idle lanes had no room for all of their drafts
        if (dec && rows.size() >= 3 && balance.any()) {
            std::vector<int> have;
            for (int i : rows) have.push_back(slots[(size_t) i].bl.rows());
            const sfnx::Balance b = sfnx::balance_groups(rows, have, fnx::MAXT, newcomer);
            const bool on = balance.now();
            if (on) order = b.order;
            if (balance.log) {
                std::string s;
                for (size_t k = 0; k < rows.size(); ++k) s += " " + std::to_string(rows[k]) + ":" + std::to_string(have[k]);
                std::fprintf(stderr, "sfnx: two windows begin:%s, new %d, halves %d+%d, shared out %d+%d%s, %d change sides; %s\n", s.c_str(), newcomer, b.before[0], b.before[1], b.after[0], b.after[1],
                             b.other ? "" : " as ever", b.moved, on ? "on" : "off");
            }
        }
        const std::vector<int> fitted = rows;
        if (dec && !rows.empty()) {
            struct Window {   // a lane's part in what begins now
                fnx::BatchLane& bl;
                int pos, pages;
                int rows() const { return bl.rows(); }
                void cut(int n) { bl.cut(n); }
            };
            std::vector<Window> now;
            for (int i : order) now.push_back({slots[(size_t) i].bl, e.lane_pos(slots[(size_t) i].lane), e.lane_pages(slots[(size_t) i].lane)});
            sfnx::fit_windows(now, pipe_on, fnx::MAXT, fnx::KVP_POS, pages_for, [&](int want) { return !(pressed = !make_room(want, -1)); });
        }
        auto rows_of = [&](int i) { return dec ? slots[(size_t) i].bl.rows() : 1; };
        // a lane that crosses into a new page needs one free: idle lanes are parked for it, else it sits this window out;
        // when that leaves no lane to run, a decoding slot is paused (its conversation parked) for the others' pages.
        // (also in a window that a request under way has while it is let in: that one goes on, serve_reads.hpp)
        for (;;) {
            if (rows.empty()) return true;
            int grow = 0;
            for (int i : rows) grow += e.lane_pages(slots[(size_t) i].lane) < pages_for(e.lane_pos(slots[(size_t) i].lane) + rows_of(i));
            if (grow == 0 || make_room(grow, -1)) break;
            const auto turn = sfnx::page_turn(rows, e.free_pages(), reading >= 0 || reads_on_way(), [&](int i) {
                const int lane = slots[(size_t) i].lane;
                return e.lane_pages(lane) < pages_for(e.lane_pos(lane) + rows_of(i));
            });
            if (turn.what == sfnx::PageTurn::run || turn.what == sfnx::PageTurn::wait) {
                for (int i : rows)
                    if (std::find(turn.lanes.begin(), turn.lanes.end(), i) == turn.lanes.end() && slots[(size_t) i].sat_out++ == 0)
                        std::fprintf(stderr, "sfnx: K/V pool short (%d pages free): slot %d waits for a page while %zu slot(s) decode%s\n",
                                     e.free_pages(), i, turn.lanes.size(), turn.lanes.empty() ? " and a prompt is read" : "");
                if (turn.what == sfnx::PageTurn::wait) return false;
                rows = turn.lanes;
                break;
            }
            if (turn.what == sfnx::PageTurn::full)
                throw std::runtime_error("the K/V pool is full with one lane decoding: its conversation outgrew the pool");
            pause_one(rows);
            std::vector<int> still;
            for (int i : rows)
                if (slots[(size_t) i].decoding) still.push_back(i);
            rows = still;
        }
        for (int i : rows)
            if (slots[(size_t) i].sat_out > 0) {
                std::fprintf(stderr, "sfnx: slot %d decodes again after waiting %d window(s) for a page\n", i, slots[(size_t) i].sat_out);
                slots[(size_t) i].sat_out = 0;
            }
        if (dec) {
            std::vector<fnx::BatchLane*> ls;
            std::vector<int> limit;
            for (int i : rows) {
                ls.push_back(&slots[(size_t) i].bl);
                limit.push_back(slots[(size_t) i].max_new - slots[(size_t) i].produced);
            }
            if (pipe_on && ls.size() >= 2) {
                if (balance.log && rows.size() >= 3) began_left = 8, began_at = std::chrono::steady_clock::now();   // (nothing is on its way: the last ones have been said)
                pipe.start(pressed || rows != fitted ? rows : order, [&](const auto& group) { return launch_pipe(group); }, newcomer);
                return true;
            }
            for (int i : rows) ++slots[(size_t) i].rounds;
            auto emit = [&](int r, int tok) {
                say("BT " + std::to_string(rows[(size_t) r]) + " " + std::to_string(tok));
                ++slots[(size_t) rows[(size_t) r]].produced;
            };
            std::vector<fnx::BatchDecoder::Emitted> got;
            got = dec->window(ls, limit, emit);
            for (size_t r = 0; r < rows.size(); ++r) {
                const int i = rows[r];
                if (got[r].eos) finish_slot(i, fnx::Finish::stop);
                else if (slots[(size_t) i].produced >= slots[(size_t) i].max_new) finish_slot(i, slot_stopped(i) ? fnx::Finish::cancel : fnx::Finish::length);
            }
            return true;
        }
        std::vector<int> lanes, xs;
        bool sample = false;
        for (int i : rows) {
            lanes.push_back(slots[(size_t) i].lane);
            xs.push_back(slots[(size_t) i].x);
            sample = sample || slots[(size_t) i].s.temperature > 0.f;
        }
        const std::vector<int> o = e.step(lanes, xs);
        for (int i : rows) ++slots[(size_t) i].rounds;
        std::vector<std::vector<std::pair<float, int>>> cand;
        if (sample) {
            fnx::Engine::Penalties pen;
            bool any_pen = false;
            for (int i : rows) any_pen = any_pen || fnx::penalizes(slots[(size_t) i].s);
            if (any_pen)
                for (int i : rows) {
                    const Slot& sl = slots[(size_t) i];
                    pen.rows.push_back(fnx::penalizes(sl.s) ? fnx::penalty_row(sl.recent, sl.s) : fnx::Engine::Penalties::Row{});
                }
            cand = e.top_tokens((int) rows.size(), pen);
        }
        for (size_t r = 0; r < rows.size(); ++r) {
            const int i = rows[r];
            Slot& sl = slots[(size_t) i];
            const int tok = sl.s.temperature > 0.f ? fnx::sample_token(cand[r], sl.s, sl.rng) : o[r];
            say("BT " + std::to_string(i) + " " + std::to_string(tok));
            ++sl.produced;
            sl.x = tok;
            sl.recent.push_back(tok);
            if ((int) sl.recent.size() > 2 * fnx::Engine::PEN_CAP) sl.recent = tail(sl.recent, fnx::Engine::PEN_CAP);
            if (is_eos(tok)) finish_slot(i, fnx::Finish::stop);
            else if (sl.produced >= sl.max_new) finish_slot(i, in.bstopped(i, sl.seq) ? fnx::Finish::cancel : fnx::Finish::length);
        }
        return true;
    }

    // At most a first window's rows are left of a read: its first token is next. (A pass's chunks are reported one by one once all of it is read: what the lane holds by now says whether it was the last)
    bool last_rows(int done, int total) const { return std::max(done, e.lane_pos(e.lane())) >= total - fnx::MAXT; }
    // A read that is asked to give way does so at the end of a piece, as long as more is left than its first window takes in. One that is through keeps its turn: its first token comes sooner than the way could
    // be given. Qwen's and Nano's always do (keeps_end). DeepSeek's only with FNX_DS41_READ_LINE, and while that is on in turn: with pieces of 2,048 rows the only end that a read of 1,024 to 2,047 tokens has
    // is its last one, and with six agents on eight V100s 10 of 15 such reads gave way there and stood in line again for one token (7.5 s to the first word in the mean, the others 3.0). By itself the rule
    // shortened nobody's wait there (#65: 19 in 20 first words 5.4 -> 6.5 s); prompts in line need it
    bool keeps_end = !FNX_DS41;   // (the server's test has both)
    bool yields_now(int slot, long seq, int done, int total) {
        if (keeps_end ? last_rows(done, total) : total - done <= fnx::MAXT && line_now()) return false;
        return slot >= 0 ? in.yielded(slot, seq) : solo_yield_to(seq) >= 0;
    }

    // FNX_JOIN_AT_ONCE=MS (0, off): behind a slot's read, when nothing of it is left but the first window's row, the others get no window of their own any more, and its first
    // token is next, unless they have had none for so long. (A stop for a checkpoint a few rows before the end is not the end: another piece comes behind it.)
    // That window and the wait until nothing is on its way took 53 ms with one other writing and 83 to 116 with two to four, on eight V100s with DeepSeek, behind 257 of 273
    // reads of four to six agents. (Astra's idea) With two groups (DeepSeek's) its first token comes out of the others' next window, in which it has one row: nobody waits for
    // anything more. A window of its own in front of theirs brought it 59 ms sooner, but made their longest pause 7 to 45 ms longer.
    int join_at_once = [] {
        const long long v = fnx::env_int("FNX_JOIN_AT_ONCE", 0);
        if (v < 0 || v > 60000) throw std::runtime_error("FNX_JOIN_AT_ONCE: milliseconds, 0 to 60000, got " + std::to_string(v));
        return (int) v;
    }();
    std::chrono::steady_clock::time_point window_at = std::chrono::steady_clock::now();   // when the decoding slots last had one
    bool joins_now(int slot, int done, int total) const {
        return join_at_once && slot >= 0 && total - done <= 1 && std::chrono::steady_clock::now() - window_at <= std::chrono::milliseconds(join_at_once);
    }

    int newcomer = -1;   // in a decode_step: the slot of a stream that has had no window yet, and goes with the first one now (admit)

    static void say_progress(int done, int total) { say("PP " + std::to_string(done) + " " + std::to_string(total)); }

    // a prompt read's progress for request seq: PP, the end of the read on STOP, on BYIELD or BSTOP for this slot (a
    // batch read; slot -1, a solo read, ends on a BYIELD it can give way to), the decoding slots' windows. A decoding
    // window that finds no room is no failure of the read's request: it ends the engine, as it does outside a read
    std::function<void(int, int)> progress(int slot, long seq, [[maybe_unused]] bool images = false) {
#if FNX_DS41
        const bool paced = fnx::ds41::pace_admission(admit_stride, slot, images);
        return [this, slot, seq, paced, pace = fnx::ds41::AdmissionProgress{}, before = 0, since = std::chrono::steady_clock::now()](int done, int total) mutable {
            const auto now = std::chrono::steady_clock::now();
            const std::chrono::duration<double> took = now - since;
            // A chunk of many rows (FNX_DS41_BULK_SHARED) took as long as a dozen windows: the streams beside it have as many. (A read's
            // last rows wait for nobody: its own first token is next, and then all go on together.)
            const bool turn = shared.rows && !beside && done - before > fnx::ds41::PROMPT_PAIR_ROWS && done < total - 1;
            before = done;
            struct Since {
                std::chrono::steady_clock::time_point& at;
                ~Since() { at = std::chrono::steady_clock::now(); }
            } mark{since};
#else
        auto since = std::make_shared<std::chrono::steady_clock::time_point>(std::chrono::steady_clock::now());
        return [this, slot, seq, since](int done, int total) {
#endif
            say_progress(done, total);
#if FNX_DS41
            const bool served = companion.active();
            if (served) {
                const int width = companion.width(), prompt = companion.prompt_rows();
                if (slot < 0 || slot != reading || !dec) throw std::runtime_error("DS41 overlap: wrong reader");
                // These per-card spans include stream waits. They can overlap.
                auto spans = [&] {
                    std::string out;
                    for (double ms : e.last_card_ms) {
                        if (!out.empty()) out += ',';
                        out += std::to_string(ms);
                    }
                    return out;
                };
                const double prompt_ms = e.last_ms;
                const auto prompt_cards = spans();
                try {
                    companion.settle(e, *dec, slots,
                        [](int i, int token) { say("BT " + std::to_string(i) + " " + std::to_string(token)); },
                        [&](int i, bool eos) {
                            finish_slot(i, eos ? fnx::Finish::stop : slot_stopped(i) ? fnx::Finish::cancel : fnx::Finish::length);
                        });
                } catch (const fnx::Refused& ex) {
                    throw std::runtime_error(std::string("DS41 overlap settle: ") + ex.what());
                }
                std::fprintf(stderr, "sfnx: overlap slot %d at %d/%d prompt_rows %d lanes %d verify_rows %d prompt_ms %.3f settle_wait_ms %.3f draft_ms %.3f capture_ms %.3f prompt_cards_ms %s decode_cards_ms %s\n",
                             slot, done, total, prompt, width, dec->last_rows, prompt_ms, dec->last_verify_ms, dec->last_draft_ms,
                             e.last_capture_ms, prompt_cards.c_str(), spans().c_str());
            }
#endif
            if (in.stop_now || (slot >= 0 && in.bstopped(slot, seq)) || yields_now(slot, seq, done, total)) throw Interrupted{done};
            if (!any_decoding()) return;
#if FNX_DS41
            if (served) return;
            if (paced && pace.defer(done, total, std::chrono::steady_clock::now(), slots,
                                    [&](int i) { return slot_stopped(i); })) {
                std::fprintf(stderr, "sfnx: slot %d deferred decode at prompt row %d of %d\n", slot, done, total);
                return;
            }
#else
            const auto t0 = std::chrono::steady_clock::now();
            const std::chrono::duration<double> pass = t0 - *since;
            // nothing after the last pass: then the read's lane decodes with the others. A prompt of one pass reads as fast as without a share
            const double budget_s = last_rows(done, total) ? 0.0 : pass.count() * read_share / (1.0 - read_share);
#endif
            try {
                if (joins_now(slot, done, total)) {
                    drain_pipe();
                    return;
                }
#if FNX_DS41
                decode_step();
                if (paced) pace.served(std::chrono::steady_clock::now());
                while (turn && any_decoding() && std::chrono::steady_clock::now() - now < took * shared.part) {
                    if (in.stop_now || yields_now(slot, seq, done, total) || (slot >= 0 && in.bstopped(slot, seq))) throw Interrupted{done};
                    if (!decode_step()) break;
                }
#else
                do {
                    if (!decode_step()) break;
                } while (any_decoding() && !in.stop_now && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s);
#endif
                drain_pipe();   // (the next chunk, or a checkpoint, needs the engine)
            } catch (const fnx::Refused& ex) {
                throw std::runtime_error(std::string("a decoding window during a prompt read: ") + ex.what());
            }
#if !FNX_DS41
            *since = std::chrono::steady_clock::now();
#endif
        };
    }

    // the idle slot whose lane holds the longest prefix of the prompt (prefer on a tie; -1: no idle slot)
    int best_slot(const std::vector<int>& ids, int prefer) {
        drain_pipe();
        std::vector<sfnx::LaneOffer> offers;
        for (int i = 0; i < (int) slots.size(); ++i) {
            const Slot& o = slots[(size_t) i];
            size_t k = o.free() && o.lane >= 0 ? common_prefix(e.lane_history(o.lane), ids) : 0;
            if (k && o.sess) k = o.sess->reusable(k, ids.size() - 1);
            offers.push_back({o.free(), in.owed[i] != 0, k});
        }
        return sfnx::lane_to_read_in(offers, prefer);
    }

    void done_line(const fnx::GenStats& st, fnx::Finish f) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "DONE %d %d %.1f %.1f %s %ld %ld %d", st.generated, st.prompt_tokens, st.prompt_ms, st.decode_ms,
                      fnx::finish_name(f), st.drafts_accepted, st.drafts_offered, st.reused);
        say(buf);
    }

    // a prompt read the engine had no room for (fnx::Refused): ERR for the request, and no DONE (the front end reads
    // an ERR as the request's end). The message never starts "BGEN:", which the front end takes for a refused slot with
    // nothing read and sends again; this lane holds what was read, and the next request on it reuses that or parks it
    void read_refused(int slot, const fnx::Refused& ex, const char* cmd) {
        Slot& sl = slots[(size_t) slot];
        sl.idle_since = std::chrono::steady_clock::now();
        std::fprintf(stderr, "sfnx: slot %d: the prompt read failed (%s); its lane holds %d tokens, %d pages free\n", slot, ex.what(),
                     e.lane_pos(sl.lane), e.free_pages());
        say(std::string("ERR prompt read (") + cmd + " slot " + std::to_string(slot) + "): " + ex.what());
    }

    // a BYIELD for solo request seq names the slot its part read is to wait in (the front end holds that slot for it
    // and sends BGEN there after the shorter request): that slot, when it can take the lane (said once if not), else -1
    bool yield_said = false;
    int solo_yield_to(long seq) {
        const int to = in.solo_yield(seq);
        if (to < 0) return -1;
        if (to < (int) slots.size() && slots[(size_t) to].free()) return to;
        if (!yield_said)
            std::fprintf(stderr, "sfnx: BYIELD %d during a solo read: no free slot %d to leave the part read in; the read goes on\n", to, to);
        yield_said = true;
        return -1;
    }

    void solo(const GenReq& r, [[maybe_unused]] bool images = false) {
        drain_pipe();
        const Running running(in, r.seq);
        const About whose(about, r.number);
        yield_said = false;
        for (auto& o : in.owed) o = 0;   // (no slot is anybody's when the front end sends a GEN: who gave way has gone)
        int slot = best_slot(r.ids, 0);
        if (slot < 0) {   // the front end sends GEN only when no slot decodes
            say("ERR GEN: every slot is decoding");
            return;
        }
        fnx::Session& s = lane_for(slot);
        slots[(size_t) slot].used = ++clock;
        // the prompt and the start of its reply, as an admission takes (idle lanes parked for them now); later pages as
        // the reply grows, idle lanes parked for them then (on_pool_short below), so a request that sets no max_tokens
        // (max_new: the rest of the context) does not empty every idle lane before its first token
        const int need = pages_for((int) r.ids.size() + std::min(r.max_new, ADMIT_REPLY) + fnx::MAXT) - e.lane_pages(slots[(size_t) slot].lane);
        if (!make_room(need, slot)) {
            say("ERR GEN: the K/V pool is full: the request needs " + std::to_string(need) + " more pages, " +
                std::to_string(e.free_pages()) + " are free");
            return;
        }
        fnx::GenStats st;
#if FNX_DS41
        // GEN can take a free slot while progress() advances other decoders.
        // Snapshot Model-wide counters only when none can run or resume.
        const bool observe = fnx::ds41::idle_text_prompt(solo_routes, images, slots);
        fnx::ds41::RouteSnapshot start, split;
        if (observe) start = e.frozen_routes();
#endif
        try {
            reading = slot;
#if FNX_DS41
            auto hints = r.hints;
            hints.go_on = [&] { return !in.stop_now && solo_yield_to(r.seq) < 0 && !any_decoding(); };   // (whoever decodes has a turn after each chunk)
            hints.under_way = say_progress;
#else
            const auto& hints = r.hints;
#endif
            s.read(r.ids, st, progress(-1, r.seq), hints);
            reading = -1;
        } catch (const Interrupted& it) {
            reading = -1;
            st.prompt_tokens = it.read;   // as far as the read got (st.reused of them reused), not the whole prompt
            // given way (not stopped): the lane with the part read goes to the slot the BYIELD named, which the front
            // end's BGEN for the rest of this prompt will name
            if (const int to = in.stop_now ? -1 : solo_yield_to(r.seq); to >= 0) {
                if (to != slot) {
                    std::swap(slots[(size_t) slot].lane, slots[(size_t) to].lane);
                    std::swap(slots[(size_t) slot].sess, slots[(size_t) to].sess);
                    slot = to;
                }
                slots[(size_t) slot].idle_since = std::chrono::steady_clock::now();
                in.owed[slot] = r.seq;
                std::fprintf(stderr, "sfnx: solo read gave way after %d of %zu tokens; slot %d holds them\n", it.read, r.ids.size(), slot);
                say("YIELDED " + std::to_string(slot) + " " + std::to_string(it.read) + " " + std::to_string(r.seq));
            }
            done_line(st, fnx::Finish::cancel);
            return;
        } catch (const fnx::Refused& ex) {   // no room for the read: this request fails, the lane keeps what was read
            reading = -1;
            read_refused(slot, ex, "GEN");
            return;
        }
#if FNX_DS41
        if (observe) split = e.frozen_routes();
#endif
        say("RESUME " + std::to_string(st.reused));
        // the reply's pages beyond what was made room for: idle lanes parked as it needs them (nothing else decodes)
        struct PoolShort {
            fnx::Engine& e;
            ~PoolShort() { e.on_pool_short = nullptr; }
        } pool_short{e};
        e.on_pool_short = [this, slot](int, int pages) { make_room(e.free_pages() + pages, slot); };
        const fnx::Finish f = s.generate(r.max_new, r.s, [&](int t) { say("T " + std::to_string(t)); }, &in.stop_now, st);
#if FNX_DS41
        if (observe) {
            const auto report = fnx::ds41::solo_routes_report(m.ds41_rt->plan, r.seq, slot,
                st.prompt_tokens - 1 - st.reused, start, split, e.frozen_routes());
            if (std::fwrite(report.data(), 1, report.size(), stderr) != report.size())
                throw std::runtime_error("ds41 routes: diagnostic write failed");
        }
#endif
        done_line(st, f);
        std::fprintf(stderr, "sfnx: slot %d: prompt %d tokens = %d reused + %d read in %.0f ms, %d generated in %.0f ms (%.1f tok/s), "
                             "drafts %ld of %ld, %d rounds (%d with lookup drafts, %.2f ms a round); graph captures so far %llu solo, "
                             "%llu batched, %llu draft, %.0f ms\n",
                     slot, st.prompt_tokens, st.reused, st.prompt_tokens - st.reused, st.prompt_ms, st.generated, st.decode_ms,
                     st.generated * 1000.0 / std::max(1.0, st.decode_ms), st.drafts_accepted, st.drafts_offered, st.rounds, st.lookup_rounds,
                     st.decode_ms / std::max(1, st.rounds), e.captures_solo, e.captures_batched, e.captures_draft, e.captures_ms);
        // FNX_DECODE_TIMING=1: where its rounds went (with two processes the windows' card time is the first stage's)
        static const bool timing = fnx::env_flag("FNX_DECODE_TIMING");
        if (timing && st.rounds)
            std::fprintf(stderr, "sfnx: slot %d: a round: verify %.2f ms (cards %.2f, launch %.2f), %.2f draft calls %.2f ms (cards %.2f), commit %.2f, "
                                 "the rest %.2f; %.2f rows a window; %d windows started ahead, %d kept\n",
                         slot, st.verify_ms / st.rounds, st.verify_gpu_ms / st.rounds, st.launch_ms / st.rounds, (double) st.draft_calls / st.rounds,
                         st.draft_ms / st.rounds, st.draft_gpu_ms / st.rounds, st.commit_ms / st.rounds,
                         (st.decode_ms - st.verify_ms - st.draft_ms - st.commit_ms) / st.rounds, 1.0 + (double) st.drafts_offered / st.rounds,
                         st.ahead, st.ahead_kept);
#if FNX_NANO || FNX_DS41   // ds41 WP6: the CPU expert tier's hit rate and exposed time over this request (its prompt windows and decode)
        if (const std::string t = e.tier_line(true); !t.empty()) std::fprintf(stderr, "sfnx: slot %d: %s\n", slot, t.c_str());
#endif
        vram_watch();
        slots[(size_t) slot].idle_since = std::chrono::steady_clock::now();
        save_routes();
    }

    // best_slot only considers idle lanes. If a decoding lane holds nearly the same sequence, or one with a part read
    // that waits, clone its committed state instead of re-reading the whole prompt beside it. The server is
    // single-threaded here, so no window is in flight and the donor can go on as soon as the transient host copy has
    // finished.
    struct Donor {
        int slot = -1;          // none
        size_t n = 0;           // what the lane would hold to continue from, the target's own shared prefix (at most) or a donor's checkpoint, where a clone lands
        size_t tokens = 0, shared = 0;
    };
    Donor donor_for(const GenReq& r) {
        auto shared_prefix = [&](int lane) { return common_prefix(e.lane_history(lane), r.ids); };
        Donor d;
        d.n = shared_prefix(slots[(size_t) r.slot].lane);
        for (int j = 0; j < (int) slots.size(); ++j) {
            const Slot& o = slots[(size_t) j];
            if ((!o.decoding && !in.owed[j]) || o.paused || o.lane < 0 || !o.sess) continue;
#if FNX_DS41
            if (e.half_read(o.lane)) continue;   // (cut inside a chunk: only good to be read on)
#endif
            // read() continues a prompt from at most its length - 1 tokens, so that caps the reusable prefix
            const size_t k = std::min(shared_prefix(o.lane), r.ids.size() - 1), h = e.lane_history(o.lane).size();
            // the clone lands at the donor's last checkpoint inside the shared prefix (none: read() would throw the
            // copy away and re-read the whole prompt, the log still saying "cloned"), so that is what must pay
            const size_t c = o.sess->checkpoint_within(k);
            if (sfnx::clone_pays(h, c, d.n)) d = {j, c, h, k};
        }
        return d;
    }
    // The request's slot takes the idle lane that holds most of the prompt (the front end picks slots by what it believes they
    // hold; the lanes are sFNX's to deal)
    fnx::Session& seat(const GenReq& r) {
        const int i = r.slot;
        in.owed[i] = 0;   // (whoever it was owed to has come for it, or never will)
        const int k = best_slot(r.ids, i);
        if (k >= 0 && k != i && slots[(size_t) k].lane >= 0) {
            std::swap(slots[(size_t) i].lane, slots[(size_t) k].lane);
            std::swap(slots[(size_t) i].sess, slots[(size_t) k].sess);
        }
        fnx::Session& s = lane_for(i);
        slots[(size_t) i].used = ++clock;
        slots[(size_t) i].seq = r.seq, slots[(size_t) i].number = r.number;
        slots[(size_t) i].read_ms = 0;
        return s;
    }
    // the pool pages its lane still needs for the prompt and the first ADMIT_REPLY tokens of its reply, and what whoever decodes, or is about to, may need meanwhile
    int pages_to_admit(const GenReq& r) const {
        int growing = 0;
        for (const Slot& o : slots) growing += o.decoding || o.on_way;
        return pages_for((int) r.ids.size() + std::min(r.max_new, ADMIT_REPLY) + fnx::MAXT) + 2 * growing - e.lane_pages(slots[(size_t) r.slot].lane);
    }

    // Its pages, from the idle lanes where the pool is short. false: they do not hold enough. Beside a read on its way one conversation after the other goes to host memory, and whoever writes has a window before each
    bool room_for(const GenReq& r) {
#if READS_IN_LINE
        while (reads_on_way() && pages_to_admit(r) > e.free_pages()) {
            writers_first();
            if (const int want = pages_to_admit(r); want > e.free_pages() && !make_room(std::min(want, e.free_pages() + 1), r.slot)) return false;
        }
#endif
        return make_room(pages_to_admit(r), r.slot);
    }

#if READS_IN_LINE
    // To measure one setting against another without loading the model again. FNX_LAB_SET=1: the line "SET NAME=VALUE" ("SET NAME=": as if it had never been set) changes one, once no prompt is on its way, and is said back.
    // FNX_LAB_TURNS=S,NAME=VALUE[+NAME=VALUE...], a value's commas as colons: of every four times S seconds of the box's monotonic clock the second and the third have these, the others what was set, and the log says when.
    // FNX_DS41_BULK_... and the line's _STAND_MS and _BESIDE_TO can be changed so: what is read again from one prompt to the next
    using LabValue = std::optional<std::string>;
    const bool lab_sets = fnx::env_flag("FNX_LAB_SET");
    struct LabTurns {
        double every = 0;   // s; 0: there are none
        std::string what;
        std::vector<std::pair<std::string, std::string>> with;
        std::vector<LabValue> without;
        bool on = false;
    } lab;
    static bool lab_on(double now, double every) { return ((long long) (now / every) % 4 + 1) / 2 % 2; }
    static std::pair<std::string, std::string> lab_name(const std::string& x) {
        const size_t eq = x.find('=');
        const std::string name = x.substr(0, eq);
        if (eq == std::string::npos || (name.rfind("FNX_DS41_BULK_", 0) && name != "FNX_DS41_READ_LINE_STAND_MS" && name != "FNX_DS41_READ_LINE_BESIDE_TO"))
            throw std::runtime_error("a lab changes FNX_DS41_BULK_NAME=VALUE, or the line's _STAND_MS or _BESIDE_TO, not '" + x + "'");
        return {name, x.substr(eq + 1)};
    }
    void lab_have(const std::vector<std::pair<std::string, LabValue>>& all) {   // and if they won't do, those that were there before
        std::vector<std::pair<std::string, LabValue>> was;
        const auto put = [](const std::string& name, const LabValue& v) { v ? setenv(name.c_str(), v->c_str(), 1) : unsetenv(name.c_str()); };
        for (const auto& [name, v] : all) {
            const char* old = std::getenv(name.c_str());
            was.push_back({name, old ? LabValue(old) : std::nullopt}), put(name, v);
        }
        try {
            e.bulk_settings();
        } catch (const std::exception&) {
            for (const auto& [name, v] : was) put(name, v);
            throw;
        }
        line_rule.stand_ms = e.read_line().stand_ms, line_beside_to = e.read_line().beside_to;
    }
    void lab_set(const std::string& x) {
        drain_pipe();
        try {
            const auto [name, value] = lab_name(x);
            lab_have({{name, value.empty() ? LabValue() : LabValue(value)}});
            say("SET " + x);
        } catch (const std::exception& ex) {
            say(std::string("ERR SET: ") + ex.what());
        }
    }
    void lab_start() {
        const char* v = std::getenv("FNX_LAB_TURNS");
        if (!v || !*v) return;
        std::istringstream is(v);
        std::string x;
        if (char comma; !(is >> lab.every >> comma) || comma != ',' || !(lab.every > 0 && lab.every <= 3600)) throw std::runtime_error("FNX_LAB_TURNS=S,NAME=VALUE[+NAME=VALUE...]: up to 3600 seconds");
        while (std::getline(is, x, '+')) {
            auto one = lab_name(x);
            std::replace(one.second.begin(), one.second.end(), ':', ',');
            const char* old = std::getenv(one.first.c_str());
            lab.with.push_back(one), lab.without.push_back(old ? LabValue(old) : std::nullopt), lab.what += " " + one.first + "=" + one.second;
        }
        if (lab.with.empty()) throw std::runtime_error("FNX_LAB_TURNS: nothing to change");
        lab_change(true), lab_change(false);   // (what won't do ends the start)
    }
    void lab_change(bool on) {
        std::vector<std::pair<std::string, LabValue>> all;
        for (size_t i = 0; i < lab.with.size(); ++i) all.push_back({lab.with[i].first, on ? LabValue(lab.with[i].second) : lab.without[i]});
        lab_have(all), lab.on = on;
    }
    void lab_turn() {
        const double now = clock_s();
        if (!lab.every || lab_on(now, lab.every) == lab.on) return;
        drain_pipe();
        lab_change(!lab.on);
        std::fprintf(stderr, "sfnx: %.3f s: %s from here on\n", now, lab.on ? ("with" + lab.what).c_str() : "as it was set");
    }
    bool line_was = true;   // (when it goes on and off in turn: FNX_DS41_READ_LINE_IN_TURN)
    static double clock_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    bool line_now() const { return line_most && e.read_line().on(clock_s()); }
    bool line_on() {
        const double now = clock_s();
        const bool on = e.read_line().on(now);
        if (on != line_was) std::fprintf(stderr, "sfnx: %.3f s: prompts go %s from here on\n", now, on ? "in line" : "one at a time");
        return line_was = on;
    }
    // How a request's prompt is read, found out on the lane that it has and with its pages there: in line behind those on their way, if it is one piece, and then the line has the request. Else admit()
    // reads it at once: in windows, so short is it, which may go between the others' layers, or with the stages to itself. over: it is refused, or nobody wants it any more, and it has its answer
    enum class Way { in_line, in_windows, alone, over };
    Way line_in(GenReq& r, fnx::Session& s) {
        const int i = r.slot;
        InLine f{i, 0, {}, {}, 0, false};
        auto hints = r.hints;
        hints.before_copy = [this] { writers_first(); };
        hints.unless_stopped = [this, i, n = r.seq](const std::function<void()>& post) { return in.unless_stopped(i, n, post); };
        hints.unwanted = [&in = in, i, n = r.seq] { return in.stopped(i, n); };   // (from then on until a stage begins it)
#if FNX_DS41
        hints.under_way = say_progress;
#endif
        try {
            const While<int> now(reading, i);   // (in the window before copies its lane is nobody's to take either. That window may put a writer aside: serve_reads.hpp)
            f.id = s.line_begin(r.ids, f.st, hints, line_most);
        } catch (const fnx::Refused& ex) {
            read_refused(i, ex, "BGEN");
            return Way::over;
        }
        if (f.id == fnx::Session::STOPPED) return not_read(i), Way::over;
        if (f.id == fnx::Session::ALONE) return Way::alone;
        if (f.id == fnx::Session::IN_WINDOWS) return Way::in_windows;
        f.r = std::move(r);
        f.tokens = f.st.prompt_tokens - 1 - f.st.reused;
        slots[(size_t) i].on_way = true;
        line.push_back(std::move(f));
        return Way::in_line;
    }
    // Nobody wants a request any more that nothing has been read of
    void not_read(int i) {
        slots[(size_t) i].idle_since = std::chrono::steady_clock::now();
        done_line(fnx::GenStats{}, fnx::Finish::cancel);   // (prompt_tokens 0)
        say("BADM " + std::to_string(i) + " 0");
    }
    // Its piece has begun, and that is all there is to say on the control lines. How long it takes is not known yet: 0 ms, and whoever sent it has a clock.
    void answer(InLine& f) {
        const About whose(about, f.r.number);   // (nobody is looked at just now, or another)
        f.answered = true;
        f.st.generated = 0;
        f.st.prompt_ms = f.st.decode_ms = 0;
        done_line(f.st, fnx::Finish::length);
        say("BADM " + std::to_string(f.slot) + " 1");
    }
    // Nobody wants it any more, and it has not begun: as if it had never come. false: it has
    bool withdraw(const InLine& f) {
        Slot& sl = slots[(size_t) f.slot];
        if (!sl.sess->line_drop()) return false;
        const About whose(about, f.r.number);
        sl.on_way = false;
        not_read(f.slot);
        return true;
    }
    // The end of a request that has its answer and will not have a word
    void said_nothing(int i) {
        Slot& sl = slots[(size_t) i];
        sl.produced = sl.rounds = 0;
        sl.bl.accepted = sl.bl.offered = 0;
        sl.t0 = std::chrono::steady_clock::now();
        finish_slot(i, fnx::Finish::cancel);
    }
    // While there is one, the reads in line hold back: for every window that whoever writes stands still for, be it theirs or not. Beside two reads a window waited in every
    // layer for a piece of theirs on the CPU, and whoever wrote for over a second
    struct Held {
        fnx::Engine& e;
        const bool on;
        Held(fnx::Engine& engine, bool hold) : e(engine), on(hold) { if (on) e.line_hold(true); }
        ~Held() { if (on) e.line_hold(false); }
        Held(const Held&) = delete;
    };
    // The oldest is through both stages: its lane is a lane again, and its first word comes, or its end if nobody wants it any more
    void book_read() {
        drain_pipe();
        InLine f = std::move(line.front());
        line.pop_front();
        Slot& sl = slots[(size_t) f.slot];
        sl.sess->line_end(f.st);
        sl.on_way = false;
        sl.read_ms = f.st.prompt_ms;
        if (slot_stopped(f.slot)) return said_nothing(f.slot);   // (too late for its piece)
        const Held held(e, !line.empty());   // (the word has a window of its own)
        first_word(f.r, f.st, true);
    }
    // FNX_BATCH_TRACE=1: a line for every window beside reads in line, by the clock of `prompts go in line`: how long after the last one it began and what this thread did
    // in between, and its own time. Whoever writes stands still for the sum of both.
    struct Between {
        double waited = 0, let_in = 0, booked = 0;   // ms
    } between;
    const bool line_trace = fnx::env_flag("FNX_BATCH_TRACE");
    // Whoever writes has a window while reads are on their way, and these hold back for it. But for one long read alone, which goes on beside them: they have windows all the
    // time then, and it would never get anywhere. false: none of them has a page for it
    bool window_beside(bool shared) {
        const auto from = std::chrono::steady_clock::now();
        const double stood = std::chrono::duration<double, std::milli>(from - wrote).count();
        const Held held(e, !shared);
        bool ran = false;
        try {
            ran = decode_step();
            drain_pipe();
        } catch (const fnx::Refused& ex) {
            throw std::runtime_error(std::string("a decoding window beside a prompt read: ") + ex.what());
        }
        const auto to = std::chrono::steady_clock::now();
        if (ran) wrote = to;   // (its tokens are out)
        if (line_trace)
            std::fprintf(stderr, "sfnx line: %.3f s: a window %.0f ms after the last (waited %.0f, let in %.0f, booked %.0f), its own time %.0f ms%s; %zu on their way\n",
                         std::chrono::duration<double>(from.time_since_epoch()).count(), stood, between.waited, between.let_in, between.booked,
                         std::chrono::duration<double, std::milli>(to - from).count(), held.on ? ", the reads held back" : "", line.size());
        between = {};
        return ran;
    }
    // Before an admission copies a conversation to host memory or back from it (0.14 and 0.10 s with 180,000 tokens), for which whoever writes stands still: their window comes
    // first, so that this is not on top of what they have stood still for already
    void writers_first() {
        if (!line.empty() && std::any_of(slots.begin(), slots.end(), [](const Slot& s) { return s.decoding; })) window_beside(false);
    }
    std::optional<uint64_t> no_page;   // the news at which a window found no page for anybody: there is no use in another one before something has moved
    // One thing of what there is to do while reads are on their way (serve_reads.hpp). false: none is. more: others may join them
    bool reads_step(bool more = true) {
        if (line.empty()) return false;
        const auto at = e.line_look();   // (all from this one: a read that began and got through between two looks would be booked without its answer)
        line_moved = at.moved, say_waits();
        if (InLine& last = line.back(); !last.answered) {
            if (at.line.back().begun) answer(last);
            else if ((at.line.back().unwanted || slot_stopped(last.slot)) && withdraw(last)) return line.pop_back(), no_page.reset(), true;
        }
        bool paused = false;
        for (const Slot& s : slots) paused = paused || s.paused;
        sfnx::ReadsNow now;
        now.on_way = (int) line.size();
        now.through = at.line.front().through;
        now.answered = line.back().answered;
        now.asked = more && !paused && in.next_is("BGEN");   // (one that is paused has its pages back once no prompt is on its way, so the next request is not let in before that: run())
        now.writers = std::any_of(slots.begin(), slots.end(), [](const Slot& s) { return s.decoding; });
        now.no_page = no_page == at.news;
        now.stood_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wrote).count();
        now.fresh = std::any_of(slots.begin(), slots.end(), [&](const Slot& s) { return s.decoding && !s.produced && s.t0 > wrote; });
        now.shared = line.size() == 1 && line.front().tokens >= e.bulk_beside_from() && (!line_beside_to || line.front().tokens < line_beside_to);
        const auto next = sfnx::reads_next(now, line_rule);
        const auto from = std::chrono::steady_clock::now();
        const auto spent = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - std::max(from, wrote)).count(); };   // (since a window within it, if there was one)
        switch (next.what) {
            case sfnx::ReadsNext::window: {
                no_page.reset();
                if (!window_beside(now.shared)) no_page = at.news;
                break;
            }
            case sfnx::ReadsNext::book: book_read(), no_page.reset(), between.booked += spent(); break;
            case sfnx::ReadsNext::take: {
                std::string next_line;
                long seq = 0;
                if (in.next(next_line, seq, false)) request(next_line, seq);
                no_page.reset(), between.let_in += spent();
                break;
            }
            case sfnx::ReadsNext::wait: e.line_wait(at.news, next.ms), between.waited += spent(); break;
        }
        return true;
    }
#endif
    // An admission that waits, for those on their way to be through or for pages, does so here: one thing of what there is to do. Never by decode_step() alone where a read may be on its way: beside one it
    // finds no page for the only one who writes for as long as nobody books that read, and nobody but this thread does
    void go_on() {
#if READS_IN_LINE
        if (reads_step(false)) return;
#endif
        decode_step();
        drain_pipe();
    }

    void admit(GenReq& r, bool images = false) {
        drain_pipe();
        const About whose(about, r.number);
        if (r.slot < 0 || r.slot >= (int) slots.size() || !slots[(size_t) r.slot].free()) {
            say("ERR BGEN: no such free slot " + std::to_string(r.slot) + " (--batch " + std::to_string(slots.size()) + ")");
            return;
        }
        if (replies && !reply_begins(r)) return;
        const Running running(in, r.seq);
        const int i = r.slot;
        fnx::Session& s = seat(r);   // (chosen once: whatever is found out about the prompt from here on holds for this lane, and it is read there)
        Slot& sl = slots[(size_t) i];
        const auto gives_way = [&](int read) {   // and comes back for its lane
            in.owed[i] = r.seq;
            say("YIELDED " + std::to_string(i) + " " + std::to_string(read) + " " + std::to_string(r.seq));
        };
        // the prompt's pages and the first ADMIT_REPLY tokens of its reply (the lane's own count: it may restart), and
        // room for the decoding slots to grow while it reads; short of that, the decoding slots go on until enough of
        // them end. false: it is refused, or nobody wants it any more, and it has its answer
        const auto room = [&] {
            while (!room_for(r)) {
                if (!any_decoding() && !reads_on_way()) {   // (one on its way writes soon, or is over, and has pages to give either way)
                    say("ERR BGEN: the K/V pool is full: the prompt needs " + std::to_string(pages_to_admit(r)) + " more pages, " +
                        std::to_string(e.free_pages()) + " are free");
                    return false;
                }
                if (in.yielded(i, r.seq) || in.bstopped(i, r.seq) || in.stop_now) {
                    if (in.yielded(i, r.seq)) gives_way(0);   // (what it had read before it still has)
                    fnx::GenStats st;   // nothing read: prompt_tokens 0
                    done_line(st, fnx::Finish::cancel);
                    say("BADM " + std::to_string(i) + " 0");
                    return false;
                }
                go_on();
            }
            return true;
        };
        double looked_ms = 0;   // what it took to find out how it is to be read, where that was to be done again
        std::optional<While<int>> waits(std::in_place, let_in, i);
        Donor from;
#if READS_IN_LINE
        // Room for it, then how it is read, and then that at once: nothing comes in between by which its lane, its pages or those on their way could be others than they were found. Whoever has to wait for
        // the others to be through does it all again behind them: whoever writes may have needed its pages meanwhile, and its conversation be in the cache
        const bool lined = line_most && !images && line_on();
        for (;;) {
            if (!room()) return;
            from = donor_for(r);
            if (!lined && !reads_on_way()) break;
            const auto t_look = std::chrono::steady_clock::now();
            const Way way = lined && from.slot < 0 ? line_in(r, s) : Way::alone;
            if (way == Way::in_line || way == Way::over) return;
            if (way == Way::in_windows || !reads_on_way()) break;
            looked_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_look).count();
            while (reads_on_way()) go_on();
        }
        const Held held(e, !line.empty());   // (so short that it is read in windows, whoever is on their way)
#else
        if (!room()) return;
        from = donor_for(r);
#endif
        waits.reset();
        const auto [donor, clone_n, donor_tokens, donor_shared] = from;
        double clone_ms = 0;
        fnx::GenStats st;
        try {
            reading = i;
            if (donor >= 0) {
                const auto t_clone = std::chrono::steady_clock::now();
                try {
                    s.clone_from(*slots[(size_t) donor].sess, clone_n);
                    clone_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_clone).count();
                    std::fprintf(stderr, "sfnx: slot %d cloned %zu tokens from slot %d for a %zu-token shared prefix, kept to its checkpoint at %zu, in %.0f ms\n",
                                 i, donor_tokens, donor, donor_shared, clone_n, clone_ms);
                } catch (const fnx::Refused&) {
                    // The pages reserved for this request cannot hold the donor's whole history at once, and this
                    // path has no eviction callback. ensure_pages takes all the pages or none, so the target lane is
                    // left empty (clone_from parked or dropped its old conversation first) with no pages half
                    // taken: fall through to the normal read, which grows pages incrementally and adapts to
                    // pressure. The host copy was still paid: clone_ms stays accounted below.
                    clone_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_clone).count();
                    std::fprintf(stderr, "sfnx: slot %d: the donor's %zu tokens do not fit the %d free pages; reading normally\n",
                                 i, donor_tokens, e.free_pages());
                }
            }
#if FNX_DS41
            fnx::ds41::ScopedPromptHook hook(e.on_prefill_submitted, overlap, images, [&](int n) {
                if (!dec || in.stop_now || in.yielded(i, r.seq) || in.bstopped(i, r.seq)) return;
                companion.launch(e, *dec, slots, i, n, pages_for, [&](int id) { return slot_stopped(id); });
            });
#endif
#if FNX_DS41
            auto hints = r.hints;
            hints.go_on = [&] { return !in.stop_now && !in.yielded(i, r.seq) && !in.bstopped(i, r.seq) && (beside || !any_decoding()); };
            hints.under_way = say_progress;
            // FNX_DS41_BULK_BESIDE: whoever decodes goes on between the read's layers. Where nobody does the read is told of nobody, and has two chunks on
            // their way at once (10 to 12% of a long one): nobody begins to write while it lasts.
            const bool company = beside && any_decoding();
            hints.beside_from = e.bulk_beside_from();
            if (company) hints.beside = [this] {
                if (!any_decoding()) return false;
                bool ran;
                try {
                    ran = decode_step();
                    drain_pipe();
                } catch (const fnx::Refused& ex) {
                    throw std::runtime_error(std::string("a decoding window beside a prompt read: ") + ex.what());
                }
                return ran;
            };
#else
            const auto& hints = r.hints;
#endif
            s.read(r.ids, st, progress(i, r.seq, images), hints);
            st.prompt_ms += clone_ms + looked_ms;   // the copies are part of this request's prompt cost (0 when there was none)
            reading = -1;
        } catch (const Interrupted& it) {
            reading = -1;
            if (in.yielded(i, r.seq)) gives_way(it.read);
            st.prompt_tokens = it.read;
            st.prompt_ms += clone_ms + looked_ms;   // the copy was paid even though the read was cut short
            done_line(st, fnx::Finish::cancel);
            say("BADM " + std::to_string(i) + " 0");
            return;
        } catch (const fnx::Refused& ex) {
            reading = -1;
            read_refused(i, ex, "BGEN");
            return;
        }
        if (in.bstopped(i, r.seq)) {   // BSTOP after the last chunk (or a prompt with nothing to read): cancelled before its first token
            done_line(st, fnx::Finish::cancel);
            say("BADM " + std::to_string(i) + " 0");
            sl.idle_since = std::chrono::steady_clock::now();
            return;
        }
        first_word(r, st, false);
    }

    // The prompt is read: its first token, and the slot decodes from here on. answered: the request has had its DONE and BADM as its read began, and all that is said
    // of it goes by the slot
    void first_word(const GenReq& r, fnx::GenStats& st, bool answered) {
        const int i = r.slot;
        Slot& sl = slots[(size_t) i];
        fnx::Session& s = *sl.sess;
        const auto t1 = std::chrono::steady_clock::now();
        sl.s = r.s;
        sl.rng.seed(r.s.seed ? *r.s.seed : std::random_device{}());
        sl.recent = tail(r.ids, std::max(1, r.s.pen_last_n));
        const auto join = [&](std::optional<int> first, bool drafted = false, bool drafts = true) {   // the slot decodes from here on. drafted: its lane has begun in the batch decoder
            sfnx::start_decoding(sl, drafted ? nullptr : dec.get(), r.s, r.max_new, r.ids, first, drafts);
#if FNX_DS41
            sl.paired_rounds = 0;
#endif
            sl.t0 = t1;
            int busy = 0;
            for (const Slot& o : slots) busy += o.decoding;
            if (busy == 1 && first) wrote = std::chrono::steady_clock::now();   // (it has had a word, and nobody else has been waiting for one)
            std::fprintf(stderr, "sfnx: slot %d (lane %d) admitted: prompt %d = %d reused + %d read in %.0f ms; %d slots decoding\n", i, sl.lane,
                         st.prompt_tokens, st.reused, st.prompt_tokens - st.reused, st.prompt_ms, busy);
            busy_line();
        };
#if FNX_DS41
        if (draft_first) {
            st.generated = 0;
            st.decode_ms = 0;
            if (!answered) {
                done_line(st, fnx::Finish::length);
                say("BADM " + std::to_string(i) + " 1");
            }
            join(std::nullopt);
            return;
        }
#endif
        // the first token: the prompt's last through a window of this lane alone, with what the read left before it
        const std::vector<int> first = s.unread();
#if FNX_DS41 || defined(SFNX_SERVER_TEST)
        if (join_at_once && pipe_on && dec && first.size() == 1 && any_decoding()) {   // ... or as one row of the others' next, which is on its way before the next request comes
            st.generated = 0;
            st.decode_ms = 0;
            if (!answered) {
                done_line(st, fnx::Finish::length);
                say("BADM " + std::to_string(i) + " 1");
            }
            join(std::nullopt, false, false);
            newcomer = i;
            decode_step();
            newcomer = -1;
            if (reads_on_way()) {   // (no lane goes on or is read into beside a window, and nobody else would settle these before the next one is due)
                drain_pipe();
                wrote = std::chrono::steady_clock::now();
            }
            return;
        }
#endif
        const int rows = (int) first.size(), p0 = e.lane_pos(sl.lane);
        std::vector<int> o;
        try {
            o = rows == 1 ? e.step({sl.lane}, first) : e.verify_rows({sl.lane}, {rows}, first);
        } catch (const fnx::Refused& ex) {   // (no page for it: DeepSeek's reads take that one along) this request fails, and nobody else's
#if READS_IN_LINE
            if (answered) {
                std::fprintf(stderr, "sfnx: slot %d: no first word (%s)\n", i, ex.what());
                return said_nothing(i);
            }
#endif
            read_refused(i, ex, "BGEN");
            return;
        }
        int tok = o.back();
        if (r.s.temperature > 0.f) {
            fnx::Engine::Penalties pen;
            if (fnx::penalizes(r.s)) {
                pen.rows.resize((size_t) rows);   // only the last row picks
                pen.rows.back() = fnx::penalty_row(sl.recent, r.s);
            }
            tok = fnx::sample_token(e.top_tokens(rows, pen).back(), r.s, sl.rng);
        }
        if (sl.given && !sl.given->words.empty()) tok = sl.given->words[0];
        if (rows > 1) e.commit_rows({rows});
        say(answered ? "BT " + std::to_string(i) + " " + std::to_string(tok) : "T " + std::to_string(tok));
        st.generated = 1;
        st.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        const bool more = !is_eos(tok) && r.max_new > 1;
        // the draft layer over the window's rows, where it reads them, before the admission is answered: should the last stage's
        // process fail there, no request was told that it succeeded. Else the answer comes first, and the reply's state after it
        const bool drafts = dec && fnx::batch_drafts() == fnx::BatchDrafts::mtp && (rows > 1 || fnx::reads_last_rows());
        const auto start = [&] {
            std::vector<int> ctx(r.ids);
            ctx.push_back(tok);
            sl.bl.start(sl.lane, r.s, sl.rng, std::move(ctx));
        };
        if (drafts && more) start(), dec->open(sl.bl, first, p0);
        else if (drafts) dec->read(sl.lane, first, p0, tok);
        if (!answered) {
            done_line(st, is_eos(tok) ? fnx::Finish::stop : fnx::Finish::length);
            say("BADM " + std::to_string(i) + (more ? " 1" : " 0"));
        }
        if (!more) {
            reply_ended(i, is_eos(tok) ? fnx::Finish::stop : fnx::Finish::length, {tok});
            sl.idle_since = std::chrono::steady_clock::now();
            if (answered) {
                sl.produced = 1, sl.rounds = 0, sl.t0 = t1;
                sl.bl.accepted = sl.bl.offered = 0;
                finish_slot(i, is_eos(tok) ? fnx::Finish::stop : fnx::Finish::length);
            }
            return;
        }
        sl.recent.push_back(tok);
        join(tok, drafts);
    }

    std::chrono::milliseconds look_every = UPKEEP;   // run(), with nothing asked and nothing decoding (sfnx_server_test: sooner)
    void run() {
        std::string text;
        long seq = 0;
        struct Last {   // at its normal end: a lab's count
            Server& of;
            ~Last() {
                if (!of.replies || std::uncaught_exceptions()) return;
                for (int i = 0; i < (int) of.slots.size(); ++i) of.reply_ended(i, fnx::Finish::cancel);
                for (const std::string& t : of.replies->summary()) std::fprintf(stderr, "sfnx: %s\n", t.c_str());
            }
        } const last{*this};
        for (;;) {
            // requests first; the decoding slots' window when none is waiting
            upkeep();
#if READS_IN_LINE
            if (reads_step()) continue;
            lab_turn();   // (no prompt is on its way)
            if (line_most && in.next_is("BGEN")) resume_paused();   // (before that one: with one prompt behind the other in line there may be no other time for it)
#endif
            if (!any_decoding()) e.check_pair();   // idle: no call finds out that the two processes' pair was stopped
            if (!in.next(text, seq, !any_decoding(), look_every)) {
                if (in.closed()) { drain_pipe(); return; }
                decode_step();
                continue;
            }
            if (!request(text, seq)) return;
        }
    }
    // One line that is no control line; false: it was the last
    bool request(const std::string& text, long seq) {
        if (text.empty()) return true;
        const std::string cmd = text.substr(0, text.find(' '));
        if (cmd == "QUIT") { drain_pipe(); return false; }
#if READS_IN_LINE
        if (cmd == "SET" && lab_sets) { lab_set(text.substr(std::min(text.size(), size_t(4)))); return true; }
#endif
        if (cmd != "GEN" && cmd != "BGEN" && cmd != "GENI" && cmd != "BGENI") {
            say("ERR " + cmd + ": not supported by sfnx");
            return true;
        }
        const About whose(about, number_in(text));
        const bool batch = cmd[0] == 'B', images = cmd.back() == 'I';
        if (replies && !batch) {
            say("ERR " + cmd + ": not with FNX_REPLIES_IN or FNX_REPLIES_OUT, whose words are only set in the slots' windows");
            return true;
        }
        if (batch && a.batch < 2) {
            say("ERR " + cmd + ": sfnx runs without --batch");
            return true;
        }
        if (images && !a.vision) {
            say("ERR this engine was started without --vision");
            return true;
        }
        GenReq r;
        try {
            r = parse_gen(text, m.vocab, (int) m.ple_image, batch, images);
            if ((long) r.ids.size() + r.max_new + 8 > a.max_ctx) throw std::runtime_error(cmd + ": prompt + max_new exceed the context");
            r.seq = seq;
        } catch (const std::exception& ex) {
            say(std::string("ERR ") + ex.what());
            return true;
        }
#if FNX_DS41
        r.hints.pair_prompt = fnx::ds41::idle_text_prompt(prompt_pairs, images, slots) || (shared.rows && !images);
        if (shared.rows) r.hints.chunk_rows = [this] { return any_decoding() ? shared.rows : 0; };
#endif
        if (batch) admit(r, images);
        else solo(r, images);
        return true;
    }
};

// FNX_ROUTE_COUNT and FNX_ROUTE_TRACE (measurements) each need their file's path: checked before the model loads, not
// at the first reply
void check_route_env() {
    if (fnx::env_flag("FNX_ROUTE_COUNT") && !std::getenv("FNX_ROUTE_FILE")) throw std::runtime_error("FNX_ROUTE_COUNT needs FNX_ROUTE_FILE");
    if (fnx::env_int("FNX_ROUTE_TRACE", 0) > 0 && !std::getenv("FNX_ROUTE_TRACE_FILE"))
        throw std::runtime_error("FNX_ROUTE_TRACE needs FNX_ROUTE_TRACE_FILE");
}

// SFNX_TEST_PROMPT replaces every text request's tokens: it starts only beside SFNX_TEST_PROMPT_CONFIRM=1, so the one
// variable leaking into a service's environment cannot turn every answer into the test prompt's
void check_test_prompt() {
    const char* tp = std::getenv("SFNX_TEST_PROMPT");
    if (!tp) return;
    const char* ok = std::getenv("SFNX_TEST_PROMPT_CONFIRM");
    if (!ok || std::string(ok) != "1")
        throw std::runtime_error(std::string("SFNX_TEST_PROMPT=") + tp + " replaces every text request's tokens (measurements only): set "
                                 "SFNX_TEST_PROMPT_CONFIRM=1 beside it, or unset it");
    std::fprintf(stderr, "sfnx: SFNX_TEST_PROMPT: every text request reads %s instead of its own tokens\n", tp);
}

// the engine state after a failure part way is unknown: say why and _exit at once (the front end starts it again). No
// destructors: freeing the conversation cache's pinned memory takes minutes, and the stdin reader thread keeps the
// process up, while the front end waits for the ERR line or EOF
[[noreturn]] void fail(const std::exception& ex) {
    say(std::string("ERR ") + ex.what());
    std::fprintf(stderr, "sfnx: failed: %s\n", ex.what());
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(1);
}

}  // namespace

#ifndef SFNX_SERVER_TEST
int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);   // std::cin is the request lines' alone: with C's stdin behind it each character is a locked call
    Args a;
    try {
        a = parse_args(argc, argv);
        check_route_env();
        check_test_prompt();
#if FNX_DS41
        if (fnx::ds41::window_option().lab) throw std::runtime_error("FNX_DS41_WINDOW_FAST=2 takes settings that have never run together: it is the lab's, no server runs with it");
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sfnx: %s\n", e.what());
        return 2;
    }
#if FNX_DS41
    ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel's code is on the cards before the reserve is looked at, and not with its first launch
#endif
    const auto t_load = std::chrono::steady_clock::now();
    // made in place and failed like the rest, so a card or link refused at load ends with its reason too
    std::optional<fnx::Model> m;
    std::optional<fnx::Mtp> mtp;
    std::optional<fnx::Engine> e;
    try {
        fnx::set_split_context(a.max_ctx, a.batch, !FNX_DS41);   // budget for the draft layer when this build attaches one
        m.emplace(a.gguf.c_str());
#if !FNX_DS41
        mtp.emplace(*m, a.mtp_dir, a.draft_vocab);
#endif
        e.emplace(*m, a.max_ctx, a.batch);
        if(mtp)e->mtp_attach(*mtp);
    } catch (const std::exception& ex) {
        fail(ex);
    }
    Input in;
    try {
        Server srv(a, *m, *e, in);
        std::string vfree;   // each card's, "a / b / c"
        for (const long v : e->free_vram_mib()) vfree += (vfree.empty() ? "" : " / ") + std::to_string(v);
        std::fprintf(stderr,
                     "sfnx: loaded in %.1f s, context %d, MTP K=%d, lookup %d, %d slot(s); %d cards, sums between them %s; K/V pool "
                     "(%s) %d positions free; VRAM free %s MiB\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count(), a.max_ctx, a.K, a.lookup, a.batch,
                     fnx::NCARD, fnx::ring_f32() ? "fp32" : fnx::ring_direct() ? "fp16, straight to every card" : "fp16",
#if FNX_27B
                     "f16", e->free_pages() * fnx::S27_PP, vfree.c_str());
#else
                     fnx::kv_q8() ? "int8" : "f16", e->free_pages() * fnx::KVP_POS, vfree.c_str());
#endif
        if (fnx::NCARD > 3)
            std::fprintf(stderr, "sfnx: %d cards builds and passes the CPU checks but has not been validated on hardware "
                                 "(docs/verification.md, \"Other card counts\")\n", fnx::NCARD);
#if FNX_DS41
        const char* solo = fnx::ds41::server_slots_option() ? " solo=0" : "";
#else
        const char* solo = "";
#endif
        say("INFO engine=sfnx version=0.2 numbers=1 waits=1 spec=" + std::to_string(a.K) + " conversation_cache_mib=" + std::to_string(a.cache_mib) + " turn=" + std::to_string(TURN) +
            (a.batch > 1 ? " batch_slots=" + std::to_string(a.batch) + " slot_cache=1" + solo + srv.announces() : ""));
        say("READY " + std::to_string(a.max_ctx) + " stop");
        std::thread reader([&] { in.run(); });
        reader.detach();
        try {
            srv.run();
        } catch (const std::exception& ex) {
            fail(ex);
        }
    } catch (const std::exception& ex) {
        fail(ex);
    }
    // _Exit skips PipeFirst's destructor. Stop its worker explicitly after sessions
    // have dropped their saved states and run() has drained every window.
    if (fnx::remote_next()) try {
        e->stop_remote();
    } catch (const std::exception& ex) {
        fail(ex);
    }
    std::fflush(stdout);
    std::_Exit(0);
}

#endif
