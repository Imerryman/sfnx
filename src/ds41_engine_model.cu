#include "ds41_vtq_format.hpp"
#include "ds41_tier_admit.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_four_plus_four.hpp"
#include "ds41_runtime.hpp"
#include "ds41_engram_readers.hpp"
#include "ds41_routed_tiles.hpp"
#include "ds41_cold_alloc.hpp"
#include "ds41_copy_list.hpp"
#include "ds41_load_options.hpp"
#include "ds41_index_warp.hpp"
#include "ds41_index_prefix.hpp"
#include "ds41_score_grid.hpp"
#include "ds41_attn_tree.hpp"
#include "ds41_attn.hpp"
#include "ds41_kernels.hpp"
#include <chrono>
#include <sys/resource.h>
#include "quant_host.hpp"
#include "env.hpp"
#include "pipe.hpp"
#include "ds41_tier.hpp"
#include "ds41_bulk.hpp"
#include "ds41_adapt.hpp"
#include "ds41_dspark.hpp"
#include <cuda_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <list>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace fnx::ds41 {
namespace {
void check(cudaError_t e, const char* s) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(e));
}
std::vector<std::string> paths(const char* text) {
    if (!text || !*text) throw std::runtime_error("ds41: FNX_DS41_ENGRAM must list the donor shards, comma separated");
    std::stringstream f(text); std::string x; std::vector<std::string> out;
    while (std::getline(f,x,',')) { if (x.empty()) throw std::runtime_error("ds41: empty donor path"); out.push_back(x); }
    return out;
}
constexpr size_t MiB = size_t(1) << 20;
constexpr int MPOL_DEFAULT_ = 0, MPOL_PREFERRED_ = 1;
// the NUMA node of a CUDA device's PCI function (sysfs), -1 when it does not say
int device_node(int dev) {
    char bus[64] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return -1;
    if constexpr (NCARD == 8) {
        if (!std::memchr(bus, 0, sizeof bus)) return -1;
        return eight_pci_node(bus, [](const std::string& path) {
            std::ifstream in(path);
            int node;
            if (!(in >> node)) return -1;
            in >> std::ws;
            return in.eof() ? node : -1;
        });
    }
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) return -1;
    char id[32]; std::snprintf(id, sizeof id, "%04x:%02x:%02x.%x", dom & 0xffffu, b, d, f);
    std::ifstream in(std::string("/sys/bus/pci/devices/") + id + "/numa_node"); int n = -1;
    return (in >> n) ? n : -1;
}
struct CudaInventory {
    int count() const {
        int n = 0;
        check(cudaGetDeviceCount(&n), "ds41: visible GPUs");
        return n;
    }
    V100Info info(int k) const {
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, k), "ds41: CUDA device identity");
        return {gpu_uuid(p.uuid.bytes), p.name, p.major, p.minor, device_node(k), p.totalGlobalMem};
    }
    bool peer(int a, int b) const {
        int supported = 0;
        check(cudaDeviceCanAccessPeer(&supported, a, b), "ds41: CUDA peer access");
        return supported != 0;
    }
    std::pair<size_t, size_t> memory(int k) const {
        size_t available = 0, total = 0;
        check(cudaSetDevice(k), "ds41: memory preflight device");
        check(cudaMemGetInfo(&available, &total), "ds41: memory preflight");
        return {available, total};
    }
};
// the calling thread's memory policy: preferred `node` (page cache it faults in lands there), or the default for -1.
// Docker's seccomp refuses set_mempolicy without CAP_SYS_NICE; the caller reports that and relies on the CPUs.
bool prefer_node(int node) {
    unsigned long mask[4] = {0, 0, 0, 0};
    if (node < 0) return syscall(SYS_set_mempolicy, MPOL_DEFAULT_, nullptr, 0) == 0;
    mask[node / 64] = 1ul << (node % 64);
    return syscall(SYS_set_mempolicy, MPOL_PREFERRED_, mask, 256) == 0;
}
// the calling thread on node `node`'s CPUs that this process may use (false: none, or refused)
bool run_on_node(int node) {
    try {
        const auto topo = cpu::topology();
        if (node < 0 || !topo.has_node(node)) return false;
        cpu_set_t set; CPU_ZERO(&set); int n = 0;
        for (const auto& c : topo.node_cores(node)) for (int x : c.cpus) { CPU_SET(x, &set); ++n; }
        return n && pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
    } catch (const std::exception&) { return false; }
}
// a file range's pages out of this process's mapping and out of the page cache (whole pages inside the range only:
// the neighbours' partial pages stay). The mapping is PROT_READ/MAP_SHARED, so a later read simply faults them back
void drop_range(const Gguf& g, int shard, int fd, uint64_t off, size_t bytes) {
    const uint64_t pg = uint64_t(sysconf(_SC_PAGESIZE)), a = (off + pg - 1) / pg * pg, b = (off + bytes) / pg * pg;
    if (b <= a) return;
    madvise((void*)(g.shard_base(shard) + a), size_t(b - a), MADV_DONTNEED);
    posix_fadvise(fd, off_t(a), off_t(b - a), POSIX_FADV_DONTNEED);
}

// A few threads that copy one host step's slices (the host node's own thread only waits: it is the driver's, on any
// CPU and policy). Each thread runs on its card's node and prefers it for the pages it faults in.
class Pool {
   public:
    Pool(int n, int node) {
        for (int i = 0; i < n; ++i) th_.emplace_back([this, node] {
            const bool cpus = run_on_node(node), mem = prefer_node(node);
            { std::lock_guard<std::mutex> lk(m_); cpus_ok_ += cpus; mem_ok_ += mem; ++ready_; }
            ready_cv_.notify_all();
            work();
        });
        std::unique_lock<std::mutex> lk(m_); ready_cv_.wait(lk, [&] { return ready_ == (int)th_.size(); });
    }
    ~Pool() { { std::lock_guard<std::mutex> lk(m_); stop_ = true; } cv_.notify_all(); for (auto& t : th_) t.join(); }
    void run(int n, const std::function<void(int)>& f) {
        if (n <= 0) return;
        { std::lock_guard<std::mutex> lk(m_); job_ = &f; count_ = n; next_ = 0; left_ = n; ++gen_; }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(m_); done_cv_.wait(lk, [&] { return left_ == 0; }); job_ = nullptr;
    }
    int threads() const { return (int)th_.size(); }
    int cpus_ok() const { return cpus_ok_; }
    int mem_ok() const { return mem_ok_; }

   private:
    void work() {
        unsigned seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || (gen_ != seen && next_ < count_); });
            if (stop_) return;
            seen = gen_;
            while (next_ < count_) {
                const int i = next_++; const auto* f = job_;
                lk.unlock(); (*f)(i); lk.lock();
                if (--left_ == 0) done_cv_.notify_all();
            }
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_; std::condition_variable cv_, done_cv_, ready_cv_;
    const std::function<void(int)>* job_ = nullptr;
    int count_ = 0, next_ = 0, left_ = 0, ready_ = 0, cpus_ok_ = 0, mem_ok_ = 0; unsigned gen_ = 0; bool stop_ = false;
};
}  // namespace

// WP9c: the bounded cold backing (FNX_DS41_BACKING=ring). One slab a card, `entries` slices of the card's expert size,
// on the card's NUMA node, pinned and mapped for every device (cudaHostRegister: the copy kernel reads it as it read
// WP9b's cudaHostAlloc backing). A slab entry keeps its slice until CLOCK-like reuse needs it, so a miss of a slice
// still in the slab skips the read. A host step never overwrites an entry its own list uses, and the stream runs it
// after the previous layer's copy has read the slab, so `entries` >= MAXT*TOPK (a layer's most distinct misses) is
// always enough. The bytes copied are expert_slice's, the same as the full backing's: only the backing changes.
struct ColdStager {
    struct Card;
    struct Arg { ColdStager* s; int card, layer; };
    struct Card {
        int node = -1; size_t entry = 0, dn_off = 0; const CardPlan* plan = nullptr;
        cpu::NodeMem mem; char* slab = nullptr; bool registered = false, host_alloc = false;
        int entries = 0, hand = 0; unsigned epoch = 0;
        std::vector<int> tag; std::vector<unsigned> stamp; std::vector<int> where;
        int* list = nullptr;                          // pinned: the planned copy list, fetched before the host step
        const char** tab_gu = nullptr; const char** tab_dn = nullptr;   // pinned [NL*NEXP]: refreshed rows go up
        std::unique_ptr<Pool> pool;
        Arg args[NL];
        std::atomic<unsigned long long> listed{0}, staged{0}, reused{0};
        std::string fault;
    };
    const Gguf& g;
    std::vector<std::unique_ptr<Card>> cards;
    // page cache of the slices read: whole experts (gate, up, down of one layer's expert e, every card's part), least
    // recently read dropped past `budget` bytes (0: never dropped)
    std::mutex pc_m; size_t budget = 0, cached = 0; std::list<int> lru; std::vector<std::list<int>::iterator> lru_at;
    std::vector<char> in_lru; std::vector<int> fds; std::atomic<unsigned long long> dropped{0};
    const Tensor* mats[NL][3] = {};

    ColdStager(const Gguf& gg, const LoadPlan& p, int entries, int threads, size_t pc_budget) : g(gg), budget(pc_budget) {
        for (int l = 0; l < p.model.stages.back().hi; ++l)
            for (int m = 0; m < 3; ++m)
                mats[l][m] = &g.t("blk." + std::to_string(l) + ".ffn_" + (m == 0 ? "gate" : m == 1 ? "up" : "down") + "_exps.weight");
        for (int s = 0; s < g.shards(); ++s) fds.push_back(::open(g.shard_path(s).c_str(), O_RDONLY | O_CLOEXEC));
        lru_at.resize(size_t(NL) * NEXP); in_lru.assign(size_t(NL) * NEXP, 0);
        for (size_t k = 0; k < p.model.cards.size(); ++k) {
            auto c = std::make_unique<Card>();
            const auto& cp = p.model.cards[k];
            c->plan = &cp; c->entry = cp.expert; c->dn_off = 2 * size_t(cp.fb1 - cp.fb0) * 32 * N / 32 * 17;
            c->node = device_node(int(k)); c->entries = entries;
            const size_t bytes = c->entry * size_t(entries);
            if (c->node >= 0) {
                try {
                    cpu::AllocOpts o; o.hugetlb = false;   // leave the box's explicit huge page pool alone
                    c->mem = cpu::node_alloc(bytes, c->node, o); c->slab = (char*)c->mem.p;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ds41 ring card %zu: node %d slab refused (%s); unplaced pinned memory\n", k, c->node, e.what());
                }
            }
            if (c->slab) {
                check(cudaHostRegister(c->slab, c->mem.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped), "ds41 ring slab register");
                c->registered = true;
                void* d = nullptr; check(cudaHostGetDevicePointer(&d, c->slab, 0), "ds41 ring slab device pointer");
                if (d != c->slab) throw std::runtime_error("ds41 ring: the slab's device address differs from its host address");
            } else {
                void* h = nullptr; check(cudaHostAlloc(&h, bytes, cudaHostAllocPortable | cudaHostAllocMapped), "ds41 ring slab");
                c->slab = (char*)h; c->host_alloc = true;
            }
            c->tag.assign(entries, -1); c->stamp.assign(entries, 0); c->where.assign(size_t(NL) * NEXP, -1);
            void* h = nullptr;
            check(cudaHostAlloc(&h, (MAXT * TOPK + 1) * sizeof(int), cudaHostAllocPortable), "ds41 ring list"); c->list = (int*)h;
            check(cudaHostAlloc(&h, size_t(NL) * NEXP * sizeof(char*), cudaHostAllocPortable), "ds41 ring table"); c->tab_gu = (const char**)h;
            check(cudaHostAlloc(&h, size_t(NL) * NEXP * sizeof(char*), cudaHostAllocPortable), "ds41 ring table"); c->tab_dn = (const char**)h;
            std::fill(c->tab_gu, c->tab_gu + size_t(NL) * NEXP, nullptr); std::fill(c->tab_dn, c->tab_dn + size_t(NL) * NEXP, nullptr);
            c->pool = std::make_unique<Pool>(threads, c->node);
            for (int l = 0; l < NL; ++l) c->args[l] = {this, int(k), l};
            cards.push_back(std::move(c));
        }
    }
    ~ColdStager() {
        for (auto& c : cards) {
            c->pool.reset();
            if (c->registered) { cudaHostUnregister(c->slab); cpu::node_free(c->mem); }
            if (c->host_alloc) cudaFreeHost(c->slab);
            cudaFreeHost(c->list); cudaFreeHost((void*)c->tab_gu); cudaFreeHost((void*)c->tab_dn);
        }
        for (int fd : fds) if (fd >= 0) ::close(fd);
    }
    size_t expert_file_bytes(int l) const {
        size_t b = 0; for (int m = 0; m < 3; ++m) b += size_t(mats[l][m]->ne[1]) * mats[l][m]->row_bytes(); return b;
    }
    void drop_expert(int gi) {
        const int l = gi / NEXP, e = gi % NEXP;
        for (int m = 0; m < 3; ++m) {
            const Tensor& t = *mats[l][m]; const size_t eb = size_t(t.ne[1]) * t.row_bytes();
            const uint64_t off = uint64_t(t.data - g.shard_base(t.shard)) + uint64_t(e) * eb;
            if (fds[size_t(t.shard)] >= 0) drop_range(g, t.shard, fds[size_t(t.shard)], off, eb);
        }
        ++dropped;
    }
    void touch(const std::vector<int>& read) {
        std::vector<int> out;
        {
            std::lock_guard<std::mutex> lk(pc_m);
            for (int gi : read) {
                if (in_lru[size_t(gi)]) { lru.splice(lru.begin(), lru, lru_at[size_t(gi)]); continue; }
                lru.push_front(gi); lru_at[size_t(gi)] = lru.begin(); in_lru[size_t(gi)] = 1; cached += expert_file_bytes(gi / NEXP);
            }
            while (budget && cached > budget && lru.size() > read.size()) {
                const int v = lru.back(); lru.pop_back(); in_lru[size_t(v)] = 0; cached -= expert_file_bytes(v / NEXP); out.push_back(v);
            }
        }
        for (int v : out) drop_expert(v);
    }
    // the host step (a host node: no CUDA calls here)
    void stage(int k, int l) {
        Card& c = *cards[size_t(k)];
        const int n = c.list[0];
        if (const char* fault = take_copy_list(c.list, l, c.entries)) {
            std::fprintf(stderr, "ds41 ring card %d layer %d: %s (%d listed, room for %d)\n", k, l, fault, n, c.entries);
            const char* none = nullptr;
            copy_fault.compare_exchange_strong(none, fault);
            std::fill_n(c.tab_gu + size_t(l) * NEXP, NEXP, c.slab), std::fill_n(c.tab_dn + size_t(l) * NEXP, NEXP, c.slab + c.dn_off);   // (memory the cards can read meanwhile)
            return;
        }
        if (n == 0) return;
        const unsigned ep = ++c.epoch;
        for (int i = 0; i < n; ++i) {
            const int gi = c.list[1 + i];
            if (const int j = c.where[size_t(gi)]; j >= 0) c.stamp[size_t(j)] = ep;
        }
        std::vector<std::pair<int, int>> todo;   // (slab entry, expert id)
        for (int i = 0; i < n; ++i) {
            const int gi = c.list[1 + i];
            int j = c.where[size_t(gi)];
            if (j < 0) {
                while (c.stamp[size_t(c.hand)] == ep) c.hand = (c.hand + 1) % c.entries;
                j = c.hand; c.hand = (c.hand + 1) % c.entries;
                if (c.tag[size_t(j)] >= 0) c.where[size_t(c.tag[size_t(j)])] = -1;
                c.tag[size_t(j)] = gi; c.where[size_t(gi)] = j; c.stamp[size_t(j)] = ep;
                todo.emplace_back(j, gi);
            }
            char* at = c.slab + size_t(j) * c.entry;
            c.tab_gu[gi] = at; c.tab_dn[gi] = at + c.dn_off;
        }
        c.pool->run(int(todo.size()), [&](int i) {
            const auto [j, gi] = todo[size_t(i)];
            char* at = c.slab + size_t(j) * c.entry;
            expert_slice(g, *c.plan, l, gi % NEXP, at, at + c.dn_off);
        });
        c.listed += unsigned(n); c.staged += todo.size(); c.reused += unsigned(n) - todo.size();
        std::vector<int> read; read.reserve(todo.size()); for (auto& t : todo) read.push_back(t.second);
        touch(read);
    }
    static void CUDART_CB host_step(void* a) { auto* x = (Arg*)a; x->s->stage(x->card, x->layer); }
};

Runtime::~Runtime() { stager.reset(); for (void* p : backing) cudaFreeHost(p); }

void stage_misses(Runtime& r, int k, int l, const int* list, const char** host_gu, const char** host_dn, void* stv) {
    if (r.mode != Backing::RING) return;
    auto& c = *r.stager->cards.at(size_t(k)); auto st = (cudaStream_t)stv;
    check(cudaMemcpyAsync(c.list, list, (MAXT * TOPK + 1) * sizeof(int), cudaMemcpyDeviceToHost, st), "ds41 ring list");
    check(cudaLaunchHostFunc(st, ColdStager::host_step, &c.args[l]), "ds41 ring host step");
    check(cudaMemcpyAsync(const_cast<int*>(list), c.list, sizeof(int), cudaMemcpyHostToDevice, st), "ds41 ring list length");   // (none, where the step found a fault)
    check(cudaMemcpyAsync((void*)(host_gu + size_t(l) * NEXP), c.tab_gu + size_t(l) * NEXP, NEXP * sizeof(char*), cudaMemcpyHostToDevice, st), "ds41 ring table gu");
    check(cudaMemcpyAsync((void*)(host_dn + size_t(l) * NEXP), c.tab_dn + size_t(l) * NEXP, NEXP * sizeof(char*), cudaMemcpyHostToDevice, st), "ds41 ring table down");
}
StageStats stage_stats(const Runtime& r, int k) {
    StageStats s;
    if (!r.stager) return s;
    const auto& c = *r.stager->cards.at(size_t(k));
    s.listed = c.listed; s.staged = c.staged; s.reused = c.reused; s.dropped = r.stager->dropped;
    return s;
}

void expert_slice(const Gguf& g, const CardPlan& c, int l, int e, char* gu, char* dn) {
    const int ff = (c.fb1-c.fb0)*32;
    for (int m=0; m<3; ++m) {
        const auto& t = g.t("blk."+std::to_string(l)+".ffn_"+(m==0?"gate":m==1?"up":"down")+"_exps.weight");
        if (t.type != T_MXFP4) throw std::runtime_error("ds41: copy cache requires native MXFP4");
        const size_t rb = size_t(m<2?N:ff)/32*17;
        const auto* p = t.data+size_t(e)*t.ne[1]*t.row_bytes();
        char* dst = m<2 ? gu+size_t(m)*ff*rb : dn;
        for (int r=0; r<(m<2?ff:N); ++r)
            std::memcpy(dst+size_t(r)*rb,p+size_t(r+(m<2?c.fb0*32:0))*t.row_bytes()+(m<2?0:size_t(c.fb0)*17),rb);
    }
}
namespace {
size_t meminfo_kib(const char* key) {
    std::ifstream mem("/proc/meminfo"); std::string line; const size_t n = std::strlen(key);
    while (std::getline(mem, line)) if (line.compare(0, n, key) == 0) { std::istringstream v(line.substr(n)); size_t kib = 0; if (v >> kib) return kib; }
    return 0;
}
// WP9c: what the load holds and may hold, host and device
void print_budget(const Runtime& r, const Gguf& g, size_t pc_budget, bool dropped_loaded, const std::string& cg) {
    const auto& cards = r.plan.model.cards;
    const char* mode = r.cpu_tier ? "pool mailbox" : r.mode == Backing::RING ? "ring" : r.mode == Backing::FULL ? "full" : "sync";
    size_t pinned = pool_mailbox_bytes(r); // ds41 WP6b: the pool has mailboxes instead of copy slabs
    if (r.stager) {
        for (size_t k = 0; k < r.stager->cards.size(); ++k) {
            const auto& c = *r.stager->cards[k];
            const size_t b = c.registered ? c.mem.bytes : c.entry * size_t(c.entries); pinned += b;
            std::string place = "unplaced (cudaHostAlloc)";
            if (c.registered) {
                const auto pl = cpu::placement(c.slab, c.mem.bytes, c.node, 4096);
                place = "node " + std::to_string(c.node) + (c.mem.mbind ? " mbind" : " first touch (mbind: " + c.mem.mbind_err + ")") +
                        ", " + (pl.checked ? std::to_string(pl.on_node) + "/" + std::to_string(pl.pages) + " sampled pages there" : "placement " + pl.method);
            }
            std::fprintf(stderr, "ds41 budget: card %zu ring slab %zu MiB = %d slices x %.1f MB, %s; %d copy threads (on node CPUs %d, node policy %d)\n",
                         k, b / MiB, c.entries, c.entry / 1e6, place.c_str(), c.pool->threads(), c.pool->cpus_ok(), c.pool->mem_ok());
        }
    }
    if (!r.stager && !r.cpu_tier) {
        size_t nc = 0; for (int l = 0; l < r.plan.model.stages.back().hi; ++l) for (int e = 0; e < NEXP; ++e) nc += !r.plan.resident[l][e];
        for (const auto& c : cards) pinned += c.expert * (r.mode == Backing::FULL ? nc : size_t(MAXT * TOPK));
    }
    const size_t engram = r.plan.model.engram.bytes;
    const size_t emb = g.t("token_embd.weight").nbytes;
    const size_t locked = pool_locked_bytes(r);
    std::fprintf(stderr, "ds41 budget: host pinned %zu MiB (%s backing) and %zu MiB of cold experts\n", pinned / MiB, mode, locked / MiB);
    std::fprintf(stderr, "ds41 budget: host page cache: cold experts %s, token embedding <= %zu MiB and Engram rows <= %zu MiB "
                         "(read on demand); loaded weights' pages %s\n",
                 r.cpu_tier ? "read at load into the NUMA arena; no decode file reads" : r.mode != Backing::RING ? "read once at load (full) / per window (sync), not tracked"
                     : pc_budget ? ("<= " + std::to_string(pc_budget / MiB) + " MiB (FNX_DS41_PAGECACHE_MIB, least recently read dropped)").c_str()
                                 : "not dropped (FNX_DS41_PAGECACHE_MIB=0)",
                 emb / MiB, engram / MiB, dropped_loaded ? "dropped after the load (FNX_DS41_DROP_LOADED=0 keeps them)" : "kept (FNX_DS41_DROP_LOADED=0)");
    const size_t pc_est = (r.mode == Backing::RING ? pc_budget : 0);
    std::fprintf(stderr, "ds41 budget: host total pinned + tracked page cache <= %zu MiB; MemAvailable %zu MiB, cgroup memory.max %s\n",
                 (pinned + locked + pc_est) / MiB, meminfo_kib("MemAvailable:") / 1024, cg.c_str());
    for (size_t k = 0; k < r.loader->cards.size(); ++k) {
        const auto& lc = r.loader->cards[k]; const auto& m = lc.memory; size_t freev = 0, total = 0;
        cudaSetDevice(lc.device); cudaMemGetInfo(&freev, &total);
        std::fprintf(stderr, "ds41 budget: card %zu VRAM (device %d, node %d): weights %zu + %zu resident experts %zu + K/V pages %zu + rings %zu + "
                             "staging %zu + scratch %zu + padding %zu = %zu MiB of usable %zu; room for %d experts more, that move; free now %zu of %zu MiB\n",
                     k, lc.device, device_node(lc.device), m.weights / MiB, lc.experts.size() - size_t(r.adapt.swaps), m.experts / MiB, m.pages / MiB, m.rings / MiB,
                     m.staging / MiB, m.scratch / MiB, m.padding / MiB, m.total() / MiB, cards[k].usable / MiB, r.adapt.swaps, freev / MiB, total / MiB);
    }
}
}  // namespace
// Every resident expert's gate|up and down turned to two planes where they lie, through the card's scratch (no Engine has
// it yet). An expert keeps its address and its bytes' room. Matrices in i-quants came as the kernels read them.
static void split_experts(Runtime& r) {
    for (auto& c : r.loader->cards) {
        check(cudaSetDevice(c.device), "ds41 planes device");
        const auto& cp = r.plan.model.cards[c.logical];
        const size_t matrix = size_t(cp.fb1 - cp.fb0) * N * 17;   // gate, up and down take as much each
        if (c.memory.scratch < 2 * matrix) throw std::runtime_error("ds41: no room to turn the experts to two planes");
        for (const auto& e : c.experts)
            for (auto [p, bytes, mx] : {std::tuple<void*, size_t, bool>{e.gu, 2 * matrix, e.kinds.mx_gu()}, {e.down, matrix, e.kinds.mx_dn()}}) {
                if (!mx) continue;
                mx_split_planes(p, c.scratch, bytes / 17, 0);
                check(cudaMemcpyAsync(p, c.scratch, bytes, cudaMemcpyDeviceToDevice, 0), "ds41 planes back");
            }
        check(cudaDeviceSynchronize(), "ds41 planes");
    }
    std::fprintf(stderr, "ds41 experts: codes and scales in two planes\n");
}
thread_local bool vision_widths = false;
void set_vision_widths(bool enabled) { vision_widths = enabled; }

std::shared_ptr<Runtime> make_runtime(const Gguf& g, int prefix) {
    const auto arch = g.str_keys().find("general.architecture");
    const bool vtq_source = arch != g.str_keys().end() && arch->second == VTQ_ARCH;
    std::unique_ptr<Gguf> vtq_draft;
    if (vtq_source) {
        const char* engram = std::getenv("FNX_DS41_ENGRAM");
        check_vtq_load_options(arch->second, vision_widths, engram ? engram : "");
        if (const char* path = std::getenv("FNX_DSPARK")) {
            vtq_draft = std::make_unique<Gguf>(path);
            const auto draft_arch = vtq_draft->str_keys().find("general.architecture");
            if (draft_arch != vtq_draft->str_keys().end()) check_vtq_draft(draft_arch->second);
        }
    }
    const LoadOptions o = load_options(prefix);
    const bool cpu_pool = o.cpu_pool, compact = o.compact;
    const auto& adapt = o.adapt;
    auto r = std::make_shared<Runtime>();
    r->trace_engram = o.engram.trace;
    r->prompt_rows = o.prompt_rows;
    r->bulk = o.bulk;
    r->prompt_pipeline = o.pipeline;
    r->routed_tile = o.tile;
    r->mx_split = o.split;
    r->compact = compact;
    r->adapt = adapt;
    r->index_warp = o.index_warp;
    r->index_prefix = o.index_prefix;
    r->score_grid = o.score_grid;
    r->attn_tree = o.attn_tree;
    if (o.attn_tree) std::fprintf(stderr, "ds41 attention: warp reduction of split dots\n");
    if (o.score_grid) std::fprintf(stderr, "ds41 indexer: at most %d score blocks per query, mask suffix in parallel\n", ds41_attn::score_blocks);
    if (o.index_prefix) std::fprintf(stderr, "ds41 indexer: trim masked suffix and emit full identity prefixes\n");
    if (o.index_warp) std::fprintf(stderr, "ds41 indexer: one warp per score, four warps per block\n");
    if (r->routed_tile) std::fprintf(stderr, "ds41 routed: target MXFP4 tile %d, full job retained\n", r->routed_tile);
    r->mode = o.backing == "ring" ? Backing::RING : o.backing == "full" ? Backing::FULL : Backing::SYNC;
    r->bounded = r->mode == Backing::SYNC;
    const std::string engram_path = std::getenv("FNX_DS41_ENGRAM");
    std::shared_ptr<const Fp8Engram> fp8_engram;
    auto ml = layout_of(g);
    Layout el;
    if (engram_index_path(engram_path)) {
        fp8_engram = std::make_shared<Fp8Engram>(engram_path);
    } else {
        r->donor = std::make_unique<Gguf>(paths(engram_path.c_str()));
        el = layout_of(*r->donor);
    }
    const char* draft_path = std::getenv("FNX_DSPARK");
    const int owner = o.drafter;
    CudaInventory devices8;
    std::vector<Card> inventory;
    if (NCARD == 8) {
        inventory = checked_islands(std::getenv("CUDA_VISIBLE_DEVICES"), devices8);
    }
    Layout dl;
    if (draft_path) {
        r->draft_model = vtq_draft ? std::move(vtq_draft) : std::make_unique<Gguf>(draft_path);
        dl = layout_of(*r->draft_model);
    }
    auto p=plan(ml,r->donor?&el:nullptr,r->draft_model?&dl:nullptr,stages_for(prefix?4:NCARD,o.cut),inventory,bool(fp8_engram));
    if (fp8_engram) {
        r->engram = std::make_unique<EngramView>(p, fp8_engram_map(engram_path, p, ml), fp8_engram);
        std::fprintf(stderr, "ds41 Engram: mapped FP8 safetensors rows in %s\n", engram_path.c_str());
    }
    if (prefix) p=prefix_plan(p,g,prefix,int(env_int("FNX_DS41_RANGE_CUT",0)),env_int("FNX_DS41_RANGE_ONE",0)!=0);
    if (!experts_mxfp4(p) && (!cpu_pool || !o.split || !o.pack8 || tier_admit_option())) {
        const char* format = experts_vtq(p) ? "VTQ_T2P5" : "i-quants";
        throw std::runtime_error(std::string("ds41: this file has experts in ") + format +
                                 ", which need the full CPU pool (FNX_CPU_POOL=1, FNX_DS41_COLD=pool), FNX_DS41_MX_SPLIT=1, FNX_DS41_CPU_PACK8=1 and FNX_TIER_ADMIT=0");
    }
    if (const int n = experts_mxfp4(p) ? 0 : empty_experts(p, g)) {
        const auto what = "ds41: " + std::to_string(n) + " of the file's experts are empty, nothing but zeros: a copy with holes in it, or a stand-in for tests";
        if (env_int("FNX_DS41_EMPTY_EXPERTS", 0) != 1) throw std::runtime_error(what + " (which FNX_DS41_EMPTY_EXPERTS=1 loads)");
        std::fprintf(stderr, "%s. Another expert of the layer takes the place of each. NOTHING THAT THIS LOAD SAYS IS THE MODEL'S, and no check of bytes says that the file is right\n", what.c_str());
    }
    if (!experts_mxfp4(p) && o.adapt.swaps) {   // their free slots come in sizes, two at least of each: what they really take, not load_options' bound
        size_t most = 0;
        for (const auto& c : p.cards) most = std::max(most, moving_bytes(p, c, o.adapt.swaps));
        require_graph_room(graph_room(prompt_stage_table(o.pipeline), windows_at_once()), int(most >> 20) + 1, o.headroom);
    }
    if (NCARD == 8) {
        reserve_eight(p, devices8, size_t(o.headroom) << 20, size_t(o.vision_mib) << 20);
        if (o.vision_mib) std::fprintf(stderr, "ds41: vision reserves %lld MiB on logical CUDA 2\n", o.vision_mib);
    } else if (owner >= 0) {
        int visible = 0;
        check(cudaGetDeviceCount(&visible), "DSpark visible devices");
        if (visible < int(p.cards.size())) throw std::runtime_error("ds41: DSpark needs the complete target CUDA device set");
        for (auto& c : p.cards) {
            size_t free = 0, total = 0;
            check(cudaSetDevice(c.dev), "DSpark preflight device");
            check(cudaMemGetInfo(&free, &total), "DSpark preflight memory");
            if ((total > (size_t(20) << 30)) != (c.vram > (size_t(20) << 30)))
                throw std::runtime_error("ds41: unexpected VRAM capacity class on logical CUDA " + std::to_string(c.dev) + "; keep the target device order");
            c.usable = std::min(c.usable, free);
        }
    }
    if (vision_widths && o.vision_mib) p.vision_card = 2;
    // Pinned mappings and graph executables consume VRAM outside the loader arena.
    const size_t target_headroom = size_t(prefix ? 256 : o.headroom) << 20;
    if (NCARD != 8) for (auto& c : p.cards) {
        if (c.usable <= target_headroom) throw std::runtime_error("ds41: insufficient target headroom on logical CUDA " + std::to_string(c.dev));
        c.usable -= target_headroom;
    }
    r->plan=load_plan(p,ml,prefix?256:0,prefix?1:0,cpu_pool?pool_rank(p):std::vector<ExpertId>{},
                      owner,owner>=0?dspark_scratch_bytes():0,o.staging,
                      !compact ? WindowNeed{} : [&, taps = owner >= 0](const CardPlan& c, const StagePlan& st) {
                          return window_bytes(c, st, o.prompt_rows, load_context(), taps && st.head && c.dev == p.cards[st.card0].dev && c.dev != owner,
                                              bulk_bytes(r->bulk, p, c, st, load_context()), stage_vtq(p, st));
                      });
    if (const auto& d = r->plan.draft; d.enabled())
        std::fprintf(stderr, "ds41 DSpark plan: CUDA %d, taps CUDA %d, weights %zu B, buffers %zu B, graph/allocator allowance %zu B, reserve %zu B\n",
                     d.owner, d.tap_card, d.weights, d.buffers, DS_GRAPH_MARGIN, d.reserve());
    if (const auto& d = r->plan.draft; d.part)
        std::fprintf(stderr, "ds41 DSpark plan: its head and chain over the last stage's cards, each other one keeps %zu B free for its part\n", d.part);
    if (!fp8_engram) r->engram=std::make_unique<EngramView>(r->plan.model,g,r->donor.get());
    const auto advised = fp8_engram ? (o.engram.random ? fp8_engram->advise_random() : 0) :
        advise_engram(o.engram, r->plan.model, *r->engram, *r->donor);
    if (advised) std::fprintf(stderr, "ds41 Engram: MADV_RANDOM on %d tables, %zu interior bytes\n", EG_LAYERS, advised);
    r->engram_readers = make_engram_readers(o.engram, *r->engram);
    if (r->engram_readers) {
        std::fprintf(stderr, "ds41 Engram: %d readers including caller, mapped rows, cached token map\n", o.engram.readers);
    }
    const auto& cards = r->plan.model.cards;
    const int n=int(cards.size());
    r->host_gu.resize(n,std::vector<const char*>(NL*NEXP)); r->host_dn=r->host_gu;
    size_t nc=0;
    for (int l=0;l<p.stages.back().hi;++l) for(int e=0;e<NEXP;++e) nc+=!r->plan.resident[l][e];
    // ring: the same number of entries on every card (every card misses the same experts), at least a layer's most
    // distinct misses, at most the cold set
    size_t per_slice=0; for (const auto& c:cards) per_slice+=c.expert;
    size_t entries=std::max<size_t>(MAXT*TOPK,(size_t(o.slab_mib)*MiB)/per_slice);
    entries=std::min(entries,std::max<size_t>(nc,1));
    if (r->mode==Backing::RING && size_t(o.slab_mib)*MiB<per_slice*std::min<size_t>(MAXT*TOPK,std::max<size_t>(nc,1)))
        std::fprintf(stderr,"ds41: FNX_DS41_SLAB_MIB %lld is below a layer's misses; the slab holds %zu slices\n",o.slab_mib,entries);
    size_t total=0;
    for (int k=0;k<n;++k)
        total+=cards[k].expert*(r->mode==Backing::FULL?nc:r->mode==Backing::SYNC?size_t(MAXT*TOPK):entries);
    if(cpu_pool)total=0;
    // Refuse before populating a cold arena that cannot fit the job's cgroup.
    std::ifstream cap("/sys/fs/cgroup/memory.max"); std::string s; cap>>s;
    if (!s.empty() && s!="max" && total+(size_t(3)<<30)>std::stoull(s))
        throw std::runtime_error("ds41: pinned cold backing exceeds cgroup memory (FNX_DS41_BACKING=ring bounds it)");
    if (total+(size_t(3)<<30)>meminfo_kib("MemAvailable:")*1024)
        throw std::runtime_error("ds41: insufficient MemAvailable for pinned cold backing and 3 GiB reserve");
    std::fprintf(stderr,"ds41: %s cold backing %zu MiB pinned (%zu cold slices a card), cgroup memory.max %s\n",o.backing.c_str(),total>>20,nc,s.c_str());
    if (cpu_pool) {
        r->cpu_tier=pool_load(*r,g,o.pack8);
    } else if (r->mode==Backing::RING) {
        r->stager=std::make_unique<ColdStager>(g,r->plan,int(entries),int(o.stage_threads),size_t(o.pagecache_mib)*MiB);
    } else for(int k=0;k<n;++k) {
        const auto& c=cards[k]; const size_t gu=2*size_t(c.fb1-c.fb0)*32*N/32*17;
        const size_t bytes=c.expert*(r->mode==Backing::SYNC?MAXT*TOPK:nc);
        void* h=nullptr; check(cudaHostAlloc(&h,bytes,cudaHostAllocPortable|cudaHostAllocMapped),"ds41 cold backing");
        r->backing.push_back(h);
        if (r->mode==Backing::FULL) {
            size_t i=0;
            for(int l=p.stages[c.stage].lo;l<p.stages[c.stage].hi;++l)for(int e=0;e<NEXP;++e)if(!r->plan.resident[l][e]) {
                char* at=(char*)h+i++*c.expert; expert_slice(g,c,l,e,at,at+gu);
                r->host_gu[k][l*NEXP+e]=at; r->host_dn[k][l*NEXP+e]=at+gu;
            }
        }
    }
    std::vector<int> devices(n); for(int k=0;k<n;++k)devices[k]=k;
    // The load's reads fault the weights' pages in from this thread: prefer the cards' node while it runs.
    std::set<int> nodes; for(int k=0;k<n;++k)nodes.insert(device_node(k));
    const bool pref = nodes.size()==1 && *nodes.begin()>=0 && prefer_node(*nodes.begin());
    r->loader=std::make_unique<CardLoader>(r->plan,g,-1,devices);
    if (pref) prefer_node(-1);
    if (r->mx_split) split_experts(*r);
    if (r->adapt.swaps) adapt_load(*r);
    // Everything uploaded is in VRAM; what the run reads again (cold slices, embedding rows) faults back on demand.
    if (o.drop_loaded) for(int sh=0;sh<g.shards();++sh){
        const int fd=::open(g.shard_path(sh).c_str(),O_RDONLY|O_CLOEXEC);
        if(fd>=0){drop_range(g,sh,fd,0,g.shard_size(sh));::close(fd);}
    }
    std::fprintf(stderr,"ds41: loaded with the cards' node %s for the load's page cache\n",
                 pref?("preferred (node "+std::to_string(*nodes.begin())+")").c_str():"not set (refused or cards on several nodes)");
    print_budget(*r,g,!cpu_pool&&r->mode==Backing::RING?size_t(o.pagecache_mib)*MiB:0,o.drop_loaded,s);
    return r;
}
void engram_rows(const Runtime& r, const Gguf& g, int p0, int T, const std::function<int(int)>& tok, float* out) {
    const auto gather = [&] {
        gather_engram_rows(r.engram_readers.get(), r.plan.model, *r.engram, p0, T, tok, out);
    };
    if (!r.trace_engram) return gather();
    // Process counters include helpers and any other thread active during this interval.
    using Clock = std::chrono::steady_clock;
    rusage a{}, b{};
    if (getrusage(RUSAGE_SELF, &a)) throw std::runtime_error("ds41: Engram initial rusage failed");
    const auto begin = Clock::now();
    gather();
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
    if (getrusage(RUSAGE_SELF, &b)) throw std::runtime_error("ds41: Engram final rusage failed");
    if (std::fprintf(stderr, "ds41_engram_v1 readers=%d pos=%d tokens=%d rows=%d gather_us=%.3f "
                             "process_minflt=%ld process_majflt=%ld process_inblock=%ld\n",
                     r.engram_readers ? r.engram_readers->readers() : 0, p0, T, T * EG_LAYERS * EG_COLS,
                     us, b.ru_minflt - a.ru_minflt, b.ru_majflt - a.ru_majflt, b.ru_inblock - a.ru_inblock) < 0)
        throw std::runtime_error("ds41: Engram trace write failed");
}
void engram_table(const Runtime& r, const Gguf& g, int table, int p0, int T, const std::function<int(int)>& tok, float* out) {
    if (r.engram_readers) return r.engram_readers->gather(r.plan.model, *r.engram, table, p0, T, tok, out);
    if (!table)
        for (int t = 0; t < T; t += MAXT) engram_rows(r, g, p0 + t, std::min(MAXT, T - t), tok, out + size_t(t) * EG_LAYERS * EG_COLS * EG_DIM);
}
}
namespace fnx {
Model::Model(const std::string& path,Load how,Store*,const std::string*)
    : g(split_shards_present(ds41::routed_model_path(path, how == Load::PLAIN && ds41::pool_enabled()))) {
    if(how!=Load::PLAIN)throw std::runtime_error("ds41: holder images are not supported");
    tok_embd = &g.t("token_embd.weight");
    const auto arch = g.str_keys().find("general.architecture");
    const bool vtq_source = arch != g.str_keys().end() && arch->second == ds41::VTQ_ARCH;
    if (tok_embd->type != T_Q8_0 && !(vtq_source && tok_embd->type == T_BF16))
        throw std::runtime_error("ds41: token embedding must be Q8_0, or BF16 for VTQ_T2P5");
    ds41_rt=ds41::make_runtime(g); const auto& p=ds41_rt->plan.model;
    eps=p.eps;ctx_train=p.ctx_train;vocab=ds41::VOCAB;resident=ds41_rt->plan.resident;
    ple_image = ds41::IMAGE_ID;
    for(const auto& c:p.cards) { CardW w; w.dev=c.dev;w.ff0=c.fb0*32;w.ff1=c.fb1*32;w.v0=c.v0;w.v1=c.v1;cards.push_back(w); }
}
void Model::choose_residency(){throw std::runtime_error("ds41: residency is fixed by LoadPlan");}
void Model::place_experts() {throw std::runtime_error("ds41: experts already loaded");}
void Model::free_experts() {throw std::runtime_error("ds41: experts owned by CardLoader");}
std::string Model::image() const {throw std::runtime_error("ds41: no holder image");}
void Model::restore(const std::string&,const Store&) {throw std::runtime_error("ds41: no holder image");}
Mtp::Mtp(const Model&,const std::string&,const std::string&){throw std::runtime_error("ds41: no MTP head; DSpark is WP11");}
Mtp::~Mtp()=default;
}
