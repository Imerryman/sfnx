// Reference values for the Flash port, from llama.cpp at 3ea58b12 over its public interface: what each block leaves, what the routers and the
// indexers pick, the logits, the draft block's chain and the GDP state, for one text read as a prompt. For the cut model (tools/gguf_cut.py) or
// the whole one: a text is one pass, so a file larger than the memory is read once.
//
//   flash_ref record MODEL.gguf IDS.txt OUT.ref [draft=DRAFT.gguf] [ngl=0] [threads=8] [ubatch=512]
//   flash_ref compare A.ref B.ref        two runs of one text, say CPU and cards: llama.cpp's own spread, the bar for the engine
//
// IDS.txt: token ids, any white space between. The file: "FREF1\n", then records: name (u32 length, bytes), type (0 f32, 1 i32, 2 bytes), dims (u32
// count, u64 each, slowest first), values. T rows of text, N wide:
//   ids [T]; at.streams, at.indexer, at.logits, at.whole, at.draft: the rows the others below are for
//   streams.B [16][3][N]     block B's residual streams, one after the other
//   picks.B, weights.B [T][10], edge.B [T][2]   experts in order, their weights, and the 10th and 11th best of logit + bias: a near tie may flip
//   indexer.B [64][2048]     the positions kept, ascending: for rows that have more than that to choose from, so none in a shorter text
//   top.ids, top.logits [64][64]; whole [5][vocabulary]
//   draft.ids [64][3], draft.D.ids, draft.D.logits [64][64], draft.D.hidden [64][N]   for D = 1, 2, 3: the draft chain after each row of at.draft,
//                            greedy; picks, weights and edge of the draft block are for the rows before those
//   gdp_state               llama_state_seq_get_data_ext's bytes (partial only): the GDP states and conv rows as llama_memory_recurrent writes them
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

namespace {

struct Record {
    int type = 0;   // 0 f32, 1 i32, 2 bytes
    std::vector<uint64_t> dims;
    std::vector<uint8_t> data;
    size_t count() const { return std::accumulate(dims.begin(), dims.end(), (size_t) 1, std::multiplies<size_t>()); }
};
using File = std::map<std::string, Record>;

void put(File& f, const std::string& name, int type, std::vector<uint64_t> dims, const void* p) {
    Record r;
    r.type = type, r.dims = std::move(dims);
    const size_t n = r.count() * (type == 2 ? 1 : 4);
    r.data.assign((const uint8_t*) p, (const uint8_t*) p + n);
    f[name] = std::move(r);
}
void save(const File& f, const std::string& path) {
    std::ofstream o(path, std::ios::binary);
    o << "FREF1\n";
    auto u32 = [&](uint32_t v) { o.write((const char*) &v, 4); };
    for (const auto& [name, r] : f) {
        u32((uint32_t) name.size()), o.write(name.data(), (std::streamsize) name.size());
        u32((uint32_t) r.type), u32((uint32_t) r.dims.size());
        o.write((const char*) r.dims.data(), (std::streamsize) (8 * r.dims.size()));
        o.write((const char*) r.data.data(), (std::streamsize) r.data.size());
    }
    if (!o.flush()) throw std::runtime_error("cannot write " + path);
}
File load(const std::string& path) {
    std::ifstream i(path, std::ios::binary);
    char magic[6];
    if (!i.read(magic, 6) || std::memcmp(magic, "FREF1\n", 6)) throw std::runtime_error(path + " is not a reference file");
    File f;
    uint32_t n;
    while (i.read((char*) &n, 4)) {
        std::string name(n, 0);
        uint32_t type = 0, nd = 0;
        i.read(name.data(), n), i.read((char*) &type, 4), i.read((char*) &nd, 4);
        Record r;
        r.type = (int) type, r.dims.resize(nd);
        i.read((char*) r.dims.data(), 8 * nd);
        r.data.resize(r.count() * (type == 2 ? 1 : 4));
        if (!i.read((char*) r.data.data(), (std::streamsize) r.data.size())) throw std::runtime_error(path + " ends inside " + name);
        f[name] = std::move(r);
    }
    return f;
}

// n rows of a text of T, evenly from the first to the last; all of them when T is not longer
std::vector<int32_t> spread(int T, int n) {
    std::vector<int32_t> v;
    for (int i = 0; i < std::min(n, T); ++i) v.push_back(n >= T ? i : (int32_t) ((int64_t) i * (T - 1) / (n - 1)));
    return v;
}

// what the scheduler's callback collects while a chunk of the text runs: whole tensors of the names below, cut to the wanted rows
struct Hook {
    int base = 0, rows = 0;                    // the chunk: its first row and its rows
    std::vector<int32_t> streams, indexer;     // the text's rows wanted of l_out and indexer_top_k
    std::map<std::string, std::vector<float>> f;
    std::map<std::string, std::vector<int32_t>> i;
    std::map<std::string, uint64_t> width;
    std::vector<uint8_t> raw;

    static bool call(ggml_tensor* t, bool ask, void* self) { return ((Hook*) self)->take(t, ask); }
    bool take(ggml_tensor* t, bool ask) {
        static const char* const NAMES[] = {"l_out-", "ffn_moe_topk-", "ffn_moe_weights_scaled-", "ffn_moe_probs_biased-", "indexer_top_k-"};
        int k = 0;
        while (k < 5 && std::strncmp(t->name, NAMES[k], std::strlen(NAMES[k]))) ++k;
        if (k == 5) return !ask;
        if (ask) return true;
        const std::string b = t->name + std::strlen(NAMES[k]);
        raw.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const auto at = [&](int64_t x, int64_t y) { return raw.data() + y * (int64_t) t->nb[1] + x * (int64_t) t->nb[0]; };
        const auto fl = [&](int64_t x, int64_t y) { float v; std::memcpy(&v, at(x, y), 4); return v; };
        const auto in = [&](int64_t x, int64_t y) { int32_t v; std::memcpy(&v, at(x, y), 4); return v; };
        if (k == 0) {   // [3 streams][N * rows] as llama.cpp keeps them: a row's streams side by side, value by value
            const int64_t n = t->ne[1] / rows;
            width["streams"] = (uint64_t) n;
            for (int32_t r : streams)
                if (r >= base && r < base + rows)
                    for (int s = 0; s < 3; ++s)
                        for (int64_t v = 0; v < n; ++v) f["streams." + b].push_back(fl(s, (int64_t) (r - base) * n + v));
        } else if (k == 1) {
            for (int r = 0; r < rows; ++r)
                for (int64_t e = 0; e < t->ne[0]; ++e) i["picks." + b].push_back(in(e, r));
        } else if (k == 2) {   // [1][10][rows]
            const float* p = (const float*) raw.data();
            f["weights." + b].insert(f["weights." + b].end(), p, p + ggml_nelements(t));
        } else if (k == 3) {
            std::vector<float> v((size_t) t->ne[0]);
            for (int r = 0; r < rows; ++r) {
                for (int64_t e = 0; e < t->ne[0]; ++e) v[(size_t) e] = fl(e, r);
                std::nth_element(v.begin(), v.begin() + 10, v.end(), std::greater<float>());
                f["edge." + b].push_back(*std::min_element(v.begin(), v.begin() + 10));
                f["edge." + b].push_back(v[10]);
            }
        } else {
            width["indexer"] = (uint64_t) t->ne[0];
            for (int32_t r : indexer)
                if (r >= base && r < base + rows) {
                    std::vector<int32_t> v;
                    for (int64_t e = 0; e < t->ne[0]; ++e) v.push_back(in(e, r - base));
                    std::sort(v.begin(), v.end());
                    i["indexer." + b].insert(i["indexer." + b].end(), v.begin(), v.end());
                }
        }
        return true;
    }
};

struct Top {
    std::vector<int32_t> ids;
    std::vector<float> logits;
    int32_t first() const { return ids[ids.size() - 64]; }
    void add(const float* x, int n) {
        std::vector<int32_t> o((size_t) n);
        std::iota(o.begin(), o.end(), 0);
        std::partial_sort(o.begin(), o.begin() + 64, o.end(), [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        for (int k = 0; k < 64; ++k) ids.push_back(o[(size_t) k]), logits.push_back(x[o[(size_t) k]]);
    }
    void put_as(File& out, const std::string& name) const {
        const uint64_t n = ids.size() / 64;
        put(out, name + "ids", 1, {n, 64}, ids.data()), put(out, name + "logits", 0, {n, 64}, logits.data());
    }
};

void decode(llama_context* c, common_batch& b, const char* what) {
    if (const int rc = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b.get())) throw std::runtime_error(std::string(what) + ": llama_process gave " + std::to_string(rc));
}

int record(int argc, char** argv) {
    std::map<std::string, std::string> opt{{"draft", ""}, {"ngl", "0"}, {"threads", "8"}, {"ubatch", "512"}};
    for (int a = 5; a < argc; ++a) {
        const std::string s = argv[a];
        const size_t e = s.find('=');
        if (e == std::string::npos || !opt.count(s.substr(0, e))) throw std::runtime_error("unknown option " + s);
        opt[s.substr(0, e)] = s.substr(e + 1);
    }
    std::vector<llama_token> ids;
    std::ifstream in(argv[3]);
    for (llama_token t; in >> t;) ids.push_back(t);
    const int T = (int) ids.size(), U = std::atoi(opt["ubatch"].c_str());
    if (T < 70) throw std::runtime_error("the text needs 70 tokens or more");

    llama_backend_init();
    ggml_backend_load_all_from_path(GGML_LIB);   // by itself it looks beside this program
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = std::atoi(opt["ngl"].c_str());
    mp.use_extra_bufts = false;   // the experts stay as the file has them: no repacked copy of them in RAM
    mp.load_mtp = opt["draft"].empty();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[2], mp), llama_model_free), own(nullptr, llama_model_free);
    if (!model) throw std::runtime_error(std::string("cannot load ") + argv[2]);
    const int N = llama_model_n_embd(model.get()), V = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    File out;
    Hook h, hd;
    char kept[32] = "";
    llama_model_meta_val_str(model.get(), "nemochonk.attention.indexer.top_k", kept, sizeof kept);
    const int K = std::atoi(kept);
    if (K < 1) throw std::runtime_error(std::string(argv[2]) + " does not say how many positions its indexer keeps");
    h.streams = spread(T, 16), h.indexer = spread(std::max(0, T - K), 64);
    for (int32_t& r : h.indexer) r += K;
    std::vector<int32_t> steps, whole;
    for (int r = T - 64; r < T; ++r) steps.push_back(r);
    for (int k = 0; k < 5; ++k) whole.push_back(T - 64 + k * 63 / 4);
    put(out, "ids", 1, {(uint64_t) T}, ids.data());
    for (const auto& [n, v] : {std::pair<const char*, const std::vector<int32_t>*>{"at.streams", &h.streams}, {"at.indexer", &h.indexer}, {"at.logits", &steps}, {"at.whole", &whole}, {"at.draft", &steps}})
        put(out, n, 1, {v->size()}, v->data());

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) T + 16, cp.n_batch = cp.n_ubatch = (uint32_t) U, cp.n_seq_max = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = (uint32_t) std::min(U, 64);
    cp.n_threads = cp.n_threads_batch = std::atoi(opt["threads"].c_str());
    cp.cb_eval = Hook::call, cp.cb_eval_user_data = &h;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free), dft(nullptr, llama_free);
    if (!ctx) throw std::runtime_error("cannot make the context");
    llama_set_embeddings_nextn(ctx.get(), true, false);   // every row's last hidden state, the draft block's input

    // the text in chunks of one ubatch, so the hook knows which rows a tensor holds
    std::vector<float> hidden((size_t) T * N), all;
    Top top;
    common_batch b(ctx.get());
    for (int at = 0; at < T; at += U) {
        const int n = std::min(U, T - at);
        b.clear();
        for (int r = at; r < at + n; ++r) b.add(ids[(size_t) r], r, 0, r >= T - 64);
        h.base = at, h.rows = n;
        decode(ctx.get(), b, "the text");
        std::memcpy(&hidden[(size_t) at * N], llama_get_embeddings_nextn(ctx.get()), (size_t) n * N * 4);
        for (int r = std::max(at, T - 64); r < at + n; ++r) {
            const float* x = llama_get_logits_ith(ctx.get(), r - at);
            top.add(x, V);
            if (std::find(whole.begin(), whole.end(), r) != whole.end()) all.insert(all.end(), x, x + V);
        }
        std::fprintf(stderr, "row %d of %d\n", at + n, T);
    }
    top.put_as(out, "top.");
    put(out, "whole", 0, {5, (uint64_t) V}, all.data());
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    state.resize(llama_state_seq_get_data_ext(ctx.get(), state.data(), state.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    put(out, "gdp_state", 2, {state.size()}, state.data());

    // the draft block: cell p holds [the embedding of token p | the trunk's hidden state of p - 1], and its output guesses token p + 1. The chain
    // goes on from its own hidden state for two more steps, whose cells are then taken back, as a server does it
    const llama_model* dm = model.get();
    if (!opt["draft"].empty()) {
        mp.load_mtp = true;
        own.reset(llama_model_load_from_file(opt["draft"].c_str(), mp));
        if (!own) throw std::runtime_error("cannot load " + opt["draft"]);
        dm = own.get();
    }
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP, cp.ctx_other = ctx.get(), cp.cb_eval_user_data = &hd;
    dft.reset(llama_init_from_model(const_cast<llama_model*>(dm), cp));
    if (!dft) throw std::runtime_error("cannot make the draft block's context");
    llama_set_embeddings_nextn(dft.get(), true, true);
    const std::vector<float> none((size_t) N, 0.0f);
    const auto before = [&](int r) { return llama_embd{r ? &hidden[(size_t) (r - 1) * N] : none.data(), 1, (size_t) N}; };
    common_batch db(dft.get());
    const int first = T - 64;
    for (int at = 0; at < first; at += U) {
        const int n = std::min(U, first - at);
        db.clear();
        for (int r = at; r < at + n; ++r) db.set_embd_state(db.add(ids[(size_t) r], r, 0, false), before(r));
        hd.base = at, hd.rows = n;
        decode(dft.get(), db, "the draft block's text");
    }
    for (auto& [name, v] : hd.i)
        if (name[0] == 'p') put(out, name, 1, {(uint64_t) first, v.size() / (size_t) first}, v.data());
    for (auto& [name, v] : hd.f)
        if (name[0] == 'w' || name[0] == 'e') put(out, name, 0, {(uint64_t) first, v.size() / (size_t) first}, v.data());
    std::vector<int32_t> chain;
    std::vector<float> hid[3];
    Top d[3];
    hd.rows = 1;
    for (int r = first; r < T; ++r) {
        llama_token t = ids[(size_t) r];
        for (int k = 0; k < 3; ++k) {
            db.clear();
            db.set_embd_state(db.add(t, r + k, 0, true), k ? llama_embd{hid[k - 1].data() + hid[k - 1].size() - N, 1, (size_t) N} : before(r));
            decode(dft.get(), db, "a draft");
            d[k].add(llama_get_logits_ith(dft.get(), 0), V);
            chain.push_back(t = d[k].first());
            const float* x = llama_get_embeddings_nextn_ith(dft.get(), 0);
            hid[k].insert(hid[k].end(), x, x + N);
        }
        if (!llama_memory_seq_rm(llama_get_memory(dft.get()), 0, r + 1, -1)) throw std::runtime_error("the draft context does not give two cells back");
    }
    put(out, "draft.ids", 1, {64, 3}, chain.data());
    for (int k = 0; k < 3; ++k) {
        const std::string n = "draft." + std::to_string(k + 1) + ".";
        d[k].put_as(out, n);
        put(out, n + "hidden", 0, {64, (uint64_t) N}, hid[k].data());
    }

    for (auto& [name, v] : h.f)
        put(out, name, 0, name[0] == 's' ? std::vector<uint64_t>{h.streams.size(), 3, h.width["streams"]} : std::vector<uint64_t>{(uint64_t) T, v.size() / (size_t) T}, v.data());
    for (auto& [name, v] : h.i)
        put(out, name, 1, name[0] == 'p' ? std::vector<uint64_t>{(uint64_t) T, v.size() / (size_t) T} : std::vector<uint64_t>{v.size() / h.width["indexer"], h.width["indexer"]}, v.data());
    save(out, argv[4]);
    size_t bytes = 0;
    for (const auto& [n, r] : out) bytes += r.data.size();
    std::printf("%s: %d rows of text, %zu records, %.1f MB\n", argv[4], T, out.size(), (double) bytes / 1e6);
    return 0;
}

// a line a kind of record: floats by their squared error over their squared size, picks by the rows whose sets differ, the whole rows by their KL too
int compare(const std::string& pa, const std::string& pb) {
    const File a = load(pa), b = load(pb);
    struct Sum { int type = 0; double n = 0, x = 0, most = 0; };
    std::map<std::string, Sum> sum;
    int missing = 0;
    for (const auto& [name, x] : a) {
        const auto it = b.find(name);
        if (it == b.end() || it->second.dims != x.dims || it->second.type != x.type) {
            std::printf("%s: %s\n", name.c_str(), it == b.end() ? "only in the first" : "of another shape");
            ++missing;
            continue;
        }
        const Record& y = it->second;
        const bool blocks = name.rfind("streams.", 0) == 0 || name.rfind("picks.", 0) == 0 || name.rfind("weights.", 0) == 0 ||
                            name.rfind("edge.", 0) == 0 || name.rfind("indexer.", 0) == 0;
        Sum& s = sum[blocks ? name.substr(0, name.find('.')) : name];
        const auto add = [](Sum& to, int type, double v) { to.type = type, to.n += 1, to.x += v, to.most = std::max(to.most, v); };
        if (x.type == 0) {
            const float *p = (const float*) x.data.data(), *q = (const float*) y.data.data();
            double d2 = 0, a2 = 0;
            for (size_t k = 0; k < x.count(); ++k) d2 += ((double) p[k] - q[k]) * ((double) p[k] - q[k]), a2 += (double) p[k] * p[k];
            add(s, 0, a2 > 0 ? d2 / a2 : d2);
            if (name == "whole")
                for (size_t r = 0, W = x.dims[1]; r < x.dims[0]; ++r) {
                    const float *u = p + r * W, *v = q + r * W;
                    const auto sums = [&](const float* z) {
                        const double m = *std::max_element(z, z + W);
                        double t = 0;
                        for (size_t k = 0; k < W; ++k) t += std::exp(z[k] - m);
                        return m + std::log(t);
                    };
                    const double zu = sums(u), zv = sums(v);
                    double t = 0;
                    for (size_t k = 0; k < W; ++k) t += std::exp(u[k] - zu) * ((u[k] - zu) - (v[k] - zv));
                    add(sum["whole: KL"], 1, t);
                }
        } else if (x.type == 1 && x.dims.size() == 2) {
            const int32_t *p = (const int32_t*) x.data.data(), *q = (const int32_t*) y.data.data();
            for (size_t r = 0, W = x.dims[1]; r < x.dims[0]; ++r) {
                std::vector<int32_t> u(p + r * W, p + (r + 1) * W), v(q + r * W, q + (r + 1) * W), m;
                std::sort(u.begin(), u.end()), std::sort(v.begin(), v.end());
                std::set_difference(u.begin(), u.end(), v.begin(), v.end(), std::back_inserter(m));
                add(s, 2, (double) m.size());
            }
        } else {
            add(s, 3, x.data != y.data);
        }
    }
    for (const auto& [kind, s] : sum) {
        if (s.type == 0) std::printf("%-18s squared error over squared size: mean %.3g, largest %.3g (%.0f records)\n", kind.c_str(), s.x / s.n, s.most, s.n);
        else if (s.type == 1) std::printf("%-18s mean %.3g, largest %.3g (%.0f rows)\n", kind.c_str(), s.x / s.n, s.most, s.n);
        else if (s.type == 2) std::printf("%-18s %.0f values of %.0f rows not in the other's, at most %.0f in one\n", kind.c_str(), s.x, s.n, s.most);
        else std::printf("%-18s %s\n", kind.c_str(), s.x > 0 ? "differs" : "the same");
    }
    return missing ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 5 && !std::strcmp(argv[1], "record")) return record(argc, argv);
        if (argc == 4 && !std::strcmp(argv[1], "compare")) return compare(argv[2], argv[3]);
        std::fprintf(stderr, "usage: flash_ref record MODEL.gguf IDS.txt OUT.ref [draft=F] [ngl=N] [threads=N] [ubatch=N] | compare A.ref B.ref\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "flash_ref: %s\n", e.what());
    }
    return 1;
}
