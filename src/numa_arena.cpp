// numa_arena.hpp: the box's nodes and cores, memory placed on a node, the block-major cold arena
#include "numa_arena.hpp"

#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace fnx::cpu {

namespace {

constexpr size_t HUGE_2M = (size_t) 2 << 20;
constexpr int MPOL_PREFERRED_ = 1, MPOL_BIND_ = 2;
constexpr int MADV_POPULATE_WRITE_ = 23;   // Linux 5.14

std::string slurp(const std::string& path, bool* ok = nullptr) {
    std::ifstream f(path);
    if (ok) *ok = (bool) f;
    if (!f) return std::string();
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    return s;
}

uint64_t huge2m_free() {
    bool a = false, b = false;
    const std::string fr = slurp("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages", &a);
    const std::string rs = slurp("/sys/kernel/mm/hugepages/hugepages-2048kB/resv_hugepages", &b);
    if (!a || !b || fr.empty() || rs.empty()) return 0;
    const unsigned long long f = std::strtoull(fr.c_str(), nullptr, 10), r = std::strtoull(rs.c_str(), nullptr, 10);
    return f > r ? (f - r) * HUGE_2M : 0;
}

std::vector<int> allowed_cpus() {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof cs, &cs) != 0) throw std::runtime_error(std::string("sched_getaffinity: ") + std::strerror(errno));
    std::vector<int> v;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &cs)) v.push_back(c);
    return v;
}

// the mapping's VMAs that overlap [a, b): their ranges, from /proc/self/maps
std::vector<std::pair<uintptr_t, uintptr_t>> vmas_over(uintptr_t a, uintptr_t b) {
    std::vector<std::pair<uintptr_t, uintptr_t>> v;
    std::ifstream f("/proc/self/maps");
    std::string line;
    while (std::getline(f, line)) {
        unsigned long s = 0, e = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &s, &e) != 2) continue;
        if (s < b && e > a) v.push_back({(uintptr_t) s, (uintptr_t) e});
    }
    return v;
}

// huge-page bytes of the VMAs over [a, b): AnonHugePages (THP) and the hugetlb counters of /proc/self/smaps
size_t huge_bytes_over(uintptr_t a, uintptr_t b) {
    std::ifstream f("/proc/self/smaps");
    std::string line;
    bool in = false;
    size_t kb = 0;
    while (std::getline(f, line)) {
        unsigned long s = 0, e = 0;
        char c = 0;
        // a VMA's header starts with its range; the fields' lines with a name and a colon
        if (std::sscanf(line.c_str(), "%lx-%lx %c", &s, &e, &c) == 3 && line.find(':') > line.find(' ')) {
            in = s < b && e > a;
            continue;
        }
        if (!in) continue;
        unsigned long v = 0;
        if (std::sscanf(line.c_str(), "AnonHugePages: %lu kB", &v) == 1 || std::sscanf(line.c_str(), "Private_Hugetlb: %lu kB", &v) == 1 ||
            std::sscanf(line.c_str(), "Shared_Hugetlb: %lu kB", &v) == 1)
            kb += v;
    }
    return kb * 1024;
}

}  // namespace

// ---------------------------------------------------------------- the box
std::vector<int> parse_cpulist(const std::string& s0) {
    std::vector<int> v;
    std::string s = s0;
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
    if (s.empty()) return v;
    std::stringstream ss(s);
    std::string part;
    auto num = [&](const std::string& t) {
        if (t.empty() || t.size() > 6 || t.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("cpu list '" + s0 + "': '" + t + "' is not a CPU number");
        return std::atoi(t.c_str());
    };
    while (std::getline(ss, part, ',')) {
        const size_t d = part.find('-');
        if (d == std::string::npos) {
            v.push_back(num(part));
            continue;
        }
        const int a = num(part.substr(0, d)), b = num(part.substr(d + 1));
        if (b < a) throw std::runtime_error("cpu list '" + s0 + "': range " + part + " runs backwards");
        for (int c = a; c <= b; ++c) v.push_back(c);
    }
    return v;
}

bool Topology::has_node(int node) const { return std::find(nodes.begin(), nodes.end(), node) != nodes.end(); }

const std::vector<Core>& Topology::node_cores(int node) const {
    for (size_t i = 0; i < nodes.size(); ++i)
        if (nodes[i] == node) return cores[i];
    throw std::runtime_error("NUMA node " + std::to_string(node) + ": this process may run on none of its CPUs");
}

bool Topology::mem_ok(int node) const {
    return mems.empty() ? node == 0 : std::find(mems.begin(), mems.end(), node) != mems.end();
}

Topology topology() {
    Topology t;
    const std::vector<int> cpus = allowed_cpus();
    std::map<int, int> node_of;   // cpu -> node
    bool have_nodes = false;
    const std::string online = slurp("/sys/devices/system/node/online", &have_nodes);
    if (have_nodes && !online.empty()) {
        for (int n : parse_cpulist(online)) {
            bool ok = false;
            const std::string cl = slurp("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist", &ok);
            if (!ok) continue;
            for (int c : parse_cpulist(cl)) node_of[c] = n;
        }
    }
    std::map<int, std::map<int, Core>> by_node;   // node -> (core key -> core)
    for (int c : cpus) {
        const auto it = node_of.find(c);
        const int n = it == node_of.end() ? 0 : it->second;   // (no NUMA in sysfs: one node 0)
        bool ok = false;
        std::string sib = slurp("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list", &ok);
        int key = c;
        if (ok && !sib.empty()) {
            const std::vector<int> s = parse_cpulist(sib);
            if (!s.empty()) key = *std::min_element(s.begin(), s.end());
        }
        by_node[n][key].cpus.push_back(c);
    }
    for (auto& kv : by_node) {
        t.nodes.push_back(kv.first);
        std::vector<Core> cs;
        for (auto& kc : kv.second) {
            std::sort(kc.second.cpus.begin(), kc.second.cpus.end());
            cs.push_back(kc.second);
        }
        std::sort(cs.begin(), cs.end(), [](const Core& a, const Core& b) { return a.cpus[0] < b.cpus[0]; });
        t.cores.push_back(cs);
    }
    const std::string st = slurp("/proc/self/status");
    const size_t at = st.find("Mems_allowed_list:");
    if (at != std::string::npos) {
        std::string v = st.substr(at + 18, st.find('\n', at) - at - 18);
        v.erase(0, v.find_first_not_of(" \t"));
        t.mems = parse_cpulist(v);
    }
    if (t.nodes.empty()) throw std::runtime_error("topology: this process may run on no CPU");
    return t;
}

bool pin_self(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    return pthread_setaffinity_np(pthread_self(), sizeof cs, &cs) == 0;
}

// ---------------------------------------------------------------- memory on a node
// What a node can give without swapping or killing: its free memory and the page cache the kernel can drop.
static size_t node_spare(int node) {
    std::ifstream in("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    size_t kib = 0;
    for (std::string line; std::getline(in, line);) {
        std::istringstream f(line);
        std::string skip, key;
        size_t v = 0;
        f >> skip >> skip >> key >> v;   // "Node 0 MemFree: 7038668 kB"
        if (key == "MemFree:" || key == "Active(file):" || key == "Inactive(file):") kib += v;
        else if (key == "Dirty:" || key == "Writeback:") kib -= std::min(kib, v);
    }
    return kib * 1024;
}
static NodeMem map_node(size_t bytes, int node, const AllocOpts& o, const Topology& topo) {
    if (bytes == 0) throw std::runtime_error("node_alloc: 0 bytes");
    if (node < 0 || node >= 255) throw std::runtime_error("node_alloc: NUMA node " + std::to_string(node));
    if (!topo.mem_ok(node))
        throw std::runtime_error("node_alloc: this process may not take memory from NUMA node " + std::to_string(node) +
                                 " (Mems_allowed)");
    NodeMem m;
    m.node = node;
    m.bytes = (bytes + HUGE_2M - 1) / HUGE_2M * HUGE_2M;
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
    void* p = MAP_FAILED;
    if (o.hugetlb && huge2m_free() >= m.bytes) {
        p = ::mmap(nullptr, m.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT), -1, 0);
        m.hugetlb = p != MAP_FAILED;
    }
    if (p == MAP_FAILED) {
        // 2 MB aligned, so every 2 MB of it can be a transparent huge page
        void* q = ::mmap(nullptr, m.bytes + HUGE_2M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (q == MAP_FAILED)
            throw std::runtime_error("node_alloc: mmap of " + std::to_string(m.bytes) + " bytes: " + std::strerror(errno));
        const uintptr_t a = ((uintptr_t) q + HUGE_2M - 1) & ~(uintptr_t) (HUGE_2M - 1);
        if (a > (uintptr_t) q) ::munmap(q, a - (uintptr_t) q);
        const uintptr_t end = (uintptr_t) q + m.bytes + HUGE_2M;
        if (end > a + m.bytes) ::munmap((void*) (a + m.bytes), end - (a + m.bytes));
        p = (void*) a;
        if (o.thp) m.thp = ::madvise(p, m.bytes, MADV_HUGEPAGE) == 0;
    }
    m.p = p;
    unsigned long mask[4] = {0, 0, 0, 0};
    mask[node / 64] = 1ul << (node % 64);
    m.bound = o.bind && node_spare(node) >= m.bytes + (size_t(4) << 30);
    if (o.bind && !m.bound)
        std::fprintf(stderr, "numa arena: node %d can spare %zu MiB for %zu: its pages are preferred there, not bound\n", node,
                     node_spare(node) >> 20, m.bytes >> 20);
    if (syscall(SYS_mbind, p, m.bytes, m.bound ? MPOL_BIND_ : MPOL_PREFERRED_, mask, 256, 0) == 0) {
        m.mbind = true;
    } else {
        try {
            m.mbind_err = std::strerror(errno);
        } catch (...) {
            node_free(m);
            throw;
        }
    }
    return m;
}

static void populate(char* a, size_t n) noexcept {
    if (n == 0 || ::madvise(a, n, MADV_POPULATE_WRITE_) == 0) return;
    for (size_t off = 0; off < n; off += 4096) ((volatile char*) a)[off] = 0;
}

NodeMem node_alloc(size_t bytes, int node, const AllocOpts& o) {
    const Topology topo = topology();
    NodeMem m = map_node(bytes, node, o, topo);
    void* p = m.p;
    // the first touch from the node's own CPUs (where mbind was refused, it alone puts the pages there)
    std::vector<int> touch;
    if (topo.has_node(node))
        for (const Core& c : topo.node_cores(node)) touch.push_back(c.cpus[0]);
    int nt = o.touch_threads > 0 ? o.touch_threads : std::min<int>(16, std::max<int>(1, (int) touch.size()));
    nt = std::max(1, std::min<int>(nt, (int) (m.bytes / HUGE_2M)));
    std::vector<std::thread> th;
    const size_t chunks = m.bytes / HUGE_2M;
    std::atomic<int> unpinned{0};   // first-touch threads that could not pin themselves to the node's CPUs
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] {
            if (!touch.empty() && !pin_self(touch[(size_t) i % touch.size()])) unpinned.fetch_add(1);
            const size_t c0 = chunks * (size_t) i / (size_t) nt, c1 = chunks * (size_t) (i + 1) / (size_t) nt;
            char* a = (char*) p + c0 * HUGE_2M;
            const size_t n = (c1 - c0) * HUGE_2M;
            populate(a, n);
        });
    for (auto& t : th) t.join();
    // without mbind the first touch is what places the pages: say so when it could not run on the node (a part whose
    // memory sits on the other socket reads it across QPI at about half the bandwidth; placement() tells where it is)
    if (!m.mbind && touch.empty())
        std::fprintf(stderr, "numa arena: node %d: mbind refused (%s) and no CPU of the node is this process's: its %zu MiB land where the "
                             "kernel puts them\n", node, m.mbind_err.c_str(), m.bytes >> 20);
    else if (!m.mbind && unpinned.load())
        std::fprintf(stderr, "numa arena: node %d: mbind refused (%s) and %d of %d first-touch threads could not pin to the node's CPUs: some of "
                             "its %zu MiB may be on another node\n", node, m.mbind_err.c_str(), unpinned.load(), nt, m.bytes >> 20);
    return m;
}

void node_free(NodeMem& m) {
    if (m.p) ::munmap(m.p, m.bytes);
    m.p = nullptr;
    m.bytes = 0;
}

Placement placement_status(const std::vector<int>& status, int node) {
    Placement r;
    r.method = "move_pages";
    r.pages = status.size();
    std::map<int, size_t> per;
    for (const int s : status) {
        // move_pages(2): only -ENOENT confirms absence. Even -EFAULT can mean a shared zero page.
        if (s == -ENOENT) ++r.absent;
        else if (s < 0) ++r.unknown;
        else if (s == node) ++r.on_node;
        else ++r.elsewhere;
        ++per[s];
    }
    r.checked = r.pages > 0 && !r.unknown;
    std::ostringstream d;
    for (const auto& kv : per)
        d << (kv.first >= 0 ? "N" + std::to_string(kv.first) : "err" + std::to_string(-(long long) kv.first)) << "=" << kv.second << " ";
    r.detail = d.str() + "(of " + std::to_string(r.pages) + " sampled pages)";
    return r;
}

Placement placement(const void* p, size_t bytes, int node, size_t samples) {
    Placement r;
    if (!p || bytes == 0) {
        r.method = "nothing to check";
        return r;
    }
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, b = (uintptr_t) p + bytes;
    r.huge_bytes = huge_bytes_over(a, b);
    const size_t pages = (b - a + 4095) / 4096;
    const size_t n = std::max<size_t>(1, std::min(samples, pages));
    std::vector<void*> pg(n);
    std::vector<int> st(n, -1);
    for (size_t i = 0; i < n; ++i) pg[i] = (void*) (a + (n > 1 ? (pages - 1) * i / (n - 1) : 0) * 4096);
    const long rc = syscall(SYS_move_pages, 0, (unsigned long) n, pg.data(), nullptr, st.data(), 0);
    if (rc == 0) {
        Placement samples_seen = placement_status(st, node);
        samples_seen.huge_bytes = r.huge_bytes;
        return samples_seen;
    }
    const std::string mp_err = std::strerror(errno);
    // the mapping's per-node counts instead (all its pages, of its VMAs: approximate when a VMA reaches past the range)
    const auto vm = vmas_over(a, b);
    std::ifstream f("/proc/self/numa_maps");
    if (!f || vm.empty()) {
        r.method = "move_pages: " + mp_err + "; /proc/self/numa_maps unreadable";
        return r;
    }
    std::string line;
    std::map<int, size_t> per;
    bool wider = false, any = false;
    while (std::getline(f, line)) {
        unsigned long s = 0;
        if (std::sscanf(line.c_str(), "%lx", &s) != 1) continue;
        for (const auto& v : vm) {
            if (v.first != s) continue;
            any = true;
            wider = wider || v.first < a || v.second > b;
            std::stringstream ss(line);
            std::string tok;
            size_t kb = 4;
            std::map<int, size_t> here;
            while (ss >> tok) {
                int nd = 0;
                size_t cnt = 0;
                if (std::sscanf(tok.c_str(), "N%d=%zu", &nd, &cnt) == 2) here[nd] += cnt;
                else std::sscanf(tok.c_str(), "kernelpagesize_kB=%zu", &kb);
            }
            for (const auto& kv : here) per[kv.first] += kv.second * (kb / 4);   // in 4 KiB pages
        }
    }
    if (!any) {
        r.method = "move_pages: " + mp_err + "; no numa_maps line for the mapping";
        return r;
    }
    r.checked = true;
    r.method = "numa_maps (move_pages: " + mp_err + ")" + (wider ? ", the VMA reaches past the range" : "");
    std::ostringstream d;
    for (const auto& kv : per) {
        r.pages += kv.second;
        (kv.first == node ? r.on_node : r.elsewhere) += kv.second;
        d << "N" << kv.first << "=" << kv.second << " ";
    }
    r.unknown = pages > r.pages ? pages - r.pages : 0;
    if (r.pages == 0 || r.unknown) r.checked = false;
    r.detail = d.str() + "(4 KiB pages)";
    return r;
}

// ---------------------------------------------------------------- expert shapes
void ExpertShape::check() const {
    std::string e;
    auto bad = [&](const std::string& m) { e += (e.empty() ? "" : "; ") + m; };
    if (k_in <= 0 || k_in % 32) bad("k_in " + std::to_string(k_in) + " is not whole 32-value blocks");
    if (ff <= 0 || ff % 32) bad("ff " + std::to_string(ff) + " is not whole 32-value blocks");
    if (n_out <= 0 || n_out % 8) bad("n_out " + std::to_string(n_out) + " is not whole 8-row groups");
    if (nexp <= 0) bad("nexp " + std::to_string(nexp));
    if (act == Act::SWIGLU && !gated) bad("SwiGLU needs a gate");
    if (act == Act::RELU2 && gated) bad("relu^2 runs on up alone (no gate)");
    if (!e.empty()) throw std::runtime_error("expert shape: " + e);
}

// ---------------------------------------------------------------- the arena
NumaArena::NumaArena(const ExpertShape& s, const std::vector<int>& part_nodes, const std::vector<int>& slots,
                     const AllocOpts& o, const std::vector<LayerKinds>& kinds)
    : s_(s), pack8_(o.pack8), slots_(slots.begin(), slots.end()), kinds_(kinds.begin(), kinds.end()) {
    s_.check();
    if (kinds.empty()) kinds_.resize(slots.size());
    if (kinds_.size() != slots_.size())
        throw std::runtime_error("NumaArena: kinds of " + std::to_string(kinds_.size()) + " layers for " + std::to_string(slots_.size()));
    for (const LayerKinds& k : kinds_) {
        if (k.vtq() && (!pack8_ || !s_.gated || s_.k_in % vtq::BLOCK || s_.ff % vtq::BLOCK))
            throw std::runtime_error("NumaArena: VTQ_T2P5 needs packed gate/up/down with whole 128-value rows");
        const bool gu = k.gu != iq::Kind::MXFP4, dn = k.dn != iq::Kind::MXFP4;
        if ((gu && (!s_.gated || s_.k_in % iq::BLOCK)) || (dn && s_.ff % iq::BLOCK))
            throw std::runtime_error(std::string("NumaArena: ") + iq::name(gu ? k.gu : k.dn) + " needs a gate and rows of whole 256-value blocks");
    }
    const int P = (int) part_nodes.size(), nb = s_.nb();
    if (P < 1 || P > 4) throw std::runtime_error("NumaArena: 1 to 4 parts, not " + std::to_string(P));
    if (nb < P) throw std::runtime_error("NumaArena: " + std::to_string(nb) + " FF blocks over " + std::to_string(P) + " parts");
    if (slots_.empty()) throw std::runtime_error("NumaArena: no layers");
    for (size_t l = 0; l < slots_.size(); ++l)
        if (slots_[l] < 0 || slots_[l] > 65535)
            throw std::runtime_error("NumaArena: layer " + std::to_string(l) + " has " + std::to_string(slots_[l]) + " slots");
    part_.resize((size_t) P);
    for (int p = 0; p < P; ++p) {
        Part& pt = part_[(size_t) p];
        // the first parts one block more when they do not divide evenly (card_split.hpp's rule)
        pt.b0 = p * (nb / P) + std::min(p, nb % P);
        pt.b1 = (p + 1) * (nb / P) + std::min(p + 1, nb % P);
        size_t off = 0;
        for (size_t l = 0; l < slots_.size(); ++l) {
            pt.layer_off.push_back(off);
            size_t per_slot = 0;
            for (int m = GATE; m <= DBLK; ++m)
                if (has(m)) per_slot += (size_t) units(p, (int) l, m) * unit_bytes((int) l, m);
            off += (size_t) slots_[l] * per_slot;
            off = (off + 63) / 64 * 64;
        }
        pt.used = off;
    }
    try {
        if (!o.paced_parts) {
            for (int p = 0; p < P; ++p)
                part_[p].mem = node_alloc(std::max<size_t>(part_[p].used, 1), part_nodes[p], o);
        } else {
            // Give reclaim on each node time to catch up before allocating another chunk there.
            // The policy is still preferred, so the placement check in CpuPool remains essential.
            const Topology topo = topology();
            int cpus[4]{};
            size_t largest = 0;
            for (int p = 0; p < P; ++p) {
                const int node = part_nodes[p];
                if (!topo.has_node(node))
                    throw std::runtime_error("NumaArena: paced first touch needs an allowed CPU on node " +
                                             std::to_string(node));
                cpus[p] = topo.node_cores(node).front().cpus.front();
                Part& pt = part_[p];
                pt.mem = map_node(std::max<size_t>(pt.used, 1), node, o, topo);
                largest = std::max(largest, pt.mem.bytes);
            }
            int failed = -1;
            // Keep affinity changes inside one helper. No allocation or throwing work in the helper.
            std::thread worker([&]() noexcept {
                constexpr size_t step = 64u << 20;
                for (size_t off = 0; off < largest; off += step) {
                    for (int p = 0; p < P; ++p) {
                        const NodeMem& mem = part_[p].mem;
                        if (off >= mem.bytes) continue;
                        if (!pin_self(cpus[p])) {
                            failed = p;
                            return;
                        }
                        populate((char*) mem.p + off, std::min(step, mem.bytes - off));
                    }
                }
            });
            worker.join();
            if (failed >= 0)
                throw std::runtime_error("NumaArena: first touch could not pin to CPU " + std::to_string(cpus[failed]));
        }
        where_.resize(part_.size() * slots_.size());
        for (int p = 0; p < parts(); ++p)
            for (int l = 0; l < layers(); ++l) {
                Where& w = where_[(size_t) p * slots_.size() + (size_t) l];
                w.slots = (uint32_t) slots_[(size_t) l];
                for (int m = GATE; m <= DBLK; ++m) w.at[m] = (uint8_t*) part_[(size_t) p].mem.p + part_[(size_t) p].layer_off[(size_t) l] + mat_off(p, l, m), w.unit[m] = (uint32_t) unit_bytes(l, m);
            }
        for (size_t l = 0; l < slots_.size(); ++l) {
            slot_of_.emplace_back((size_t) s_.nexp, -1);
            expert_of_.emplace_back((size_t) slots_[l], -1);
        }
    } catch (...) {
        for (Part& pt : part_) node_free(pt.mem);
        throw;
    }
}

NumaArena::~NumaArena() {
    for (Part& pt : part_) node_free(pt.mem);
}

size_t NumaArena::mat_off(int p, int l, int m) const {
    size_t off = 0;
    for (int k = GATE; k < m; ++k)
        if (has(k)) off += span_bytes(p, l, k);
    return off;
}

const uint8_t* NumaArena::unit(int p, int l, int m, int b, int s) const { return where(p)[l].of(m, b, s); }
uint8_t* NumaArena::unit(int p, int l, int m, int b, int s) { return where(p)[l].of(m, b, s); }

// Eight 17-byte MXFP4 blocks. Keep the exponents in row order, followed by four contiguous
// 32-byte pieces with rows p and p+4 in opposite halves.
static void pack_mx8(uint8_t* dst, const uint8_t* src, size_t stride) {
    for (int r = 0; r < 8; ++r) {
        const uint8_t* block = src + r * stride;
        dst[r] = block[0];
        std::memcpy(dst + 8 + (r % 4) * 32 + (r / 4) * 16, block + 1, 16);
    }
}

void NumaArena::fill_part(int p, int l, int s, const void* gate, const void* up, const void* down) {
    if (p < 0 || p >= parts() || l < 0 || l >= layers() || s < 0 || s >= slots_[(size_t) l])
        throw std::runtime_error("NumaArena::fill: part " + std::to_string(p) + " layer " + std::to_string(l) + " slot " +
                                 std::to_string(s) + " out of range");
    if (!up || !down || (s_.gated != (gate != nullptr)))
        throw std::runtime_error("NumaArena::fill: the expert's matrices do not match the shape (gate, up, down)");
    const Part& pt = part_[(size_t) p];
    const LayerKinds& kd = kinds(l);
    if (kd.vtq()) {
        const size_t step = vtq::gu_unit(s_.k_in);
        const auto* g = static_cast<const uint8_t*>(gate);
        const auto* u = static_cast<const uint8_t*>(up);
        for (int b = 0; b < nbp(p); ++b) {
            const size_t at = size_t(pt.b0 + b) * step;
            vtq::pack_gu(g + at, s_.k_in, unit(p, l, GATE, b, s));
            vtq::pack_gu(u + at, s_.k_in, unit(p, l, UP, b, s));
        }
        for (int b = 0; b < vtq_down_count(p); ++b)
            vtq::pack_dn(static_cast<const uint8_t*>(down), s_.n_out, s_.ff,
                         vtq_down_first(p) + b, unit(p, l, DOWN, b, s));
        return;
    }
    const size_t rb = s_.row_bytes_in(), rd = s_.row_bytes_ff();
    for (int m = GATE; m <= UP; ++m) {
        if (!has(m)) continue;
        const uint8_t* src = (const uint8_t*) (m == GATE ? gate : up);
        if (kd.gu != iq::Kind::MXFP4) {
            const size_t row = (size_t) s_.k_in / iq::BLOCK * iq::block_bytes(kd.gu);
            for (int b = 0; b < nbp(p); ++b) iq::pack_gu(kd.gu, src + (size_t) (pt.b0 + b) * 32 * row, s_.k_in, unit(p, l, m, b, s));
            continue;
        }
        for (int b = 0; b < nbp(p); ++b) {
            const uint8_t* first = src + (size_t) (pt.b0 + b) * 32 * rb;
            uint8_t* dst = unit(p, l, m, b, s);
            if (!pack8_) {
                std::memcpy(dst, first, 32 * rb);
                continue;
            }
            for (int r = 0; r < 32; r += 8)
                for (int k = 0; k < s_.kb(); ++k)
                    pack_mx8(dst + r * rb + k * size_t(136), first + r * rb + k * size_t(17), rb);
        }
    }
    // down: row n's block b of the part to unit b's row n
    const uint8_t* src = (const uint8_t*) down;
    if (kd.dn != iq::Kind::MXFP4) {
        for (int b = 0; b < nbp(p); ++b) iq::pack_dn(kd.dn, src, s_.n_out, s_.ff, pt.b0 + b, unit(p, l, DOWN, b, s));
        for (int b = d0(p); b < d1(p); ++b) iq::pack_d(kd.dn, src, s_.n_out, s_.ff, b, unit(p, l, DBLK, b - d0(p), s));
        return;
    }
    std::vector<uint8_t*> u((size_t) nbp(p));
    for (int b = 0; b < nbp(p); ++b) u[(size_t) b] = unit(p, l, DOWN, b, s);
    if (pack8_) {
        for (int n = 0; n < s_.n_out; n += 8) {
            const uint8_t* row = src + (size_t) n * rd + (size_t) pt.b0 * 17;
            for (int b = 0; b < nbp(p); ++b) pack_mx8(u[(size_t) b] + (size_t) n * 17, row + (size_t) b * 17, rd);
        }
        return;
    }
    for (int n = 0; n < s_.n_out; ++n) {
        const uint8_t* row = src + (size_t) n * rd + (size_t) pt.b0 * 17;
        for (int b = 0; b < nbp(p); ++b) std::memcpy(u[(size_t) b] + (size_t) n * 17, row + (size_t) b * 17, 17);
    }
}

void NumaArena::fill(int l, int s, const void* gate, const void* up, const void* down) {
    for (int p = 0; p < parts(); ++p) fill_part(p, l, s, gate, up, down);
}

void NumaArena::set_slot(int l, int e, int s) {
    if (l < 0 || l >= layers() || e < 0 || e >= s_.nexp || s < -1 || s >= slots_[(size_t) l])
        throw std::runtime_error("NumaArena::set_slot: layer " + std::to_string(l) + " expert " + std::to_string(e) + " slot " +
                                 std::to_string(s) + " out of range");
    std::vector<int>& so = slot_of_[(size_t) l];
    std::vector<int>& eo = expert_of_[(size_t) l];
    if (s >= 0 && eo[(size_t) s] >= 0 && eo[(size_t) s] != e)
        throw std::runtime_error("NumaArena::set_slot: layer " + std::to_string(l) + " slot " + std::to_string(s) + " holds expert " +
                                 std::to_string(eo[(size_t) s]) + ", not free for expert " + std::to_string(e));
    const int old = so[(size_t) e];
    if (old >= 0) eo[(size_t) old] = -1;
    __atomic_store_n(&so[(size_t) e], s, __ATOMIC_RELEASE);
    if (s >= 0) eo[(size_t) s] = e;
}

Placement NumaArena::placement(int p, size_t samples) const {
    const Part& pt = part_[(size_t) p];
    return fnx::cpu::placement(pt.mem.p, pt.used, pt.mem.node, samples);
}

std::string NumaArena::describe() const {
    std::ostringstream o;
    for (int p = 0; p < parts(); ++p) {
        const NodeMem& m = part_[(size_t) p].mem;
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.2f GB", (double) part_[(size_t) p].used / 1e9);
        o << "part " << p << ": node " << m.node << ", FF blocks [" << b0(p) << ", " << b1(p) << "), " << buf << ", "
          << (m.hugetlb ? "2 MB pages" : m.thp ? "THP advised" : "4 KiB pages") << ", "
          << (m.bound ? "mbind bound" : m.mbind ? "mbind preferred" : "first touch only (mbind: " + m.mbind_err + ")") << "\n";
    }
    return o.str();
}

}  // namespace fnx::cpu
