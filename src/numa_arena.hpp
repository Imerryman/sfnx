// The cold experts' home in RAM, for the CPU expert pool (src/cpu_pool.hpp) and the prompt path's streaming: a
// block-major arena on each NUMA node, and the box's nodes and cores as this process may use them.
//
// Each cold expert's FF width is split across the parts (one part a NUMA node): part p holds FF blocks [b0(p), b1(p))
// of every cold expert, for all three matrices, so every expert's computation reads both memory controllers and each
// part computes gate / up and a down partial over its own blocks (h never crosses QPI). In a part, a layer's bytes
// are [matrix][FF block][cold slot][unit]: a unit is one FF block (32 values) of one expert, k_in x 17 bytes for gate
// and up (32 rows of k_in / 32 MXFP4 blocks, the GGUF's rows as they are) and n_out x 17 for down (every output row's
// block of those 32 inputs, so a [32, n_out] MXFP4 matrix of its own). The pool reads whole units; a card's FF range
// of every cold slot of a layer is one span per matrix per part, for the prompt path's copies.
//
// An opt-in frozen CPU pool can pack groups of eight rows within each unit. The slot, block and
// part sizes stay fixed. This representation cannot be copied into device weights or migrated.
//
// A layer's matrices may be i-quants instead (LayerKinds, src/iq_units.hpp): their units are that header's, always packed
// and the same bytes on a card, and down has a fourth matrix beside it, DBLK: the f16 scales of its 256-column blocks,
// a unit for each such block that the part's FF blocks touch (two parts share one where the cut falls inside it).
//
// Placement: mmap, explicit 2 MB pages when the kernel's pool has room (else MADV_HUGEPAGE where THP allows it), then
// mbind(MPOL_PREFERRED, node) and a first touch from threads on the node's own CPUs, so the pages land there even
// where mbind is refused (a container without CAP_SYS_NICE: Docker's seccomp refuses mbind and move_pages). Preferred,
// not bound: a full node lends pages rather than the kernel ending the process. placement() reports where the pages
// are (move_pages, else /proc/self/numa_maps).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include "iq_units.hpp"
#include "vtq_units.hpp"

namespace fnx::cpu {

// ---------------------------------------------------------------- the box
struct Core {
    std::vector<int> cpus;   // the logical CPUs of one physical core this process may run on, the lowest first
};
struct Topology {
    std::vector<int> nodes;                  // NUMA nodes with a CPU this process may run on, ascending
    std::vector<std::vector<Core>> cores;    // cores[i]: node nodes[i]'s physical cores, by their first CPU
    std::vector<int> mems;                   // the nodes this process may take memory from (Mems_allowed_list)
    bool has_node(int node) const;
    const std::vector<Core>& node_cores(int node) const;   // throws when the process may run on none of its CPUs
    bool mem_ok(int node) const;                           // memory from it is allowed
};
Topology topology();   // sysfs and sched_getaffinity; throws when sysfs says nothing usable
std::vector<int> parse_cpulist(const std::string& s);   // "0-3,8,10-11" -> 0 1 2 3 8 10 11; throws on anything else

// the calling thread on one logical CPU (false: refused)
bool pin_self(int cpu);

// ---------------------------------------------------------------- memory on a node
struct AllocOpts {
    bool hugetlb = true;      // explicit 2 MB pages when the kernel's pool has room for the whole mapping
    bool thp = true;          // else MADV_HUGEPAGE (transparent huge pages in "madvise" mode)
    int touch_threads = 0;    // first-touch threads on the node's CPUs (0: one a core, at most 16)
    bool paced_parts = false; // NumaArena only: one pinned helper alternates parts in 64 MiB steps
    bool pack8 = false;       // NumaArena only, frozen CPU experts
    // Take the pages from the node alone (MPOL_BIND), where it can spare them: the kernel then drops the node's page
    // cache for them. Preferred, it takes the other node's memory while this one's is full of cache.
    bool bind = false;
};
struct NodeMem {
    void* p = nullptr;
    size_t bytes = 0;        // mapped (a multiple of 2 MB)
    int node = -1;
    bool hugetlb = false;    // explicit 2 MB pages
    bool thp = false;        // MADV_HUGEPAGE accepted
    bool mbind = false;      // mbind accepted; else the first touch alone placed the pages
    bool bound = false;      // and it was MPOL_BIND, not MPOL_PREFERRED
    std::string mbind_err;   // why not
};
// `bytes` of zeroed memory on NUMA node `node`, placed as the header says; throws when it cannot be mapped or the
// process may not take memory from the node
NodeMem node_alloc(size_t bytes, int node, const AllocOpts& o = {});
void node_free(NodeMem& m);

// where a range's pages are: `samples` pages spread over it (move_pages' query), else the mapping's per-node page
// counts in /proc/self/numa_maps; checked false (with `method` saying why) when neither can be read
struct Placement {
    bool checked = false;
    std::string method;          // "move_pages", "numa_maps" or what failed
    size_t pages = 0;            // counted
    size_t on_node = 0;          // on the expected node
    size_t elsewhere = 0;        // on another node
    size_t absent = 0;           // move_pages reported -ENOENT
    size_t unknown = 0;          // individual query errors or pages not accounted for by the VMA counts
    size_t huge_bytes = 0;       // backed by huge pages (smaps AnonHugePages + hugetlb)
    std::string detail;          // the per-node counts as read
    bool ok() const { return checked && pages > 0 && !unknown && !absent && on_node == pages; }
};
Placement placement_status(const std::vector<int>& status, int node);   // successful move_pages query
Placement placement(const void* p, size_t bytes, int node, size_t samples = 65536);

// ---------------------------------------------------------------- expert shapes
enum class Act : uint8_t {
    SWIGLU,   // silu(min(g, L)) * clamp(u, -L, L) (DeepSeek: L = the layer's swiglu clamp; L <= 0: no clamp)
    RELU2,    // relu(c tanh(u / c))^2 on up alone (Nano: c = 16; c <= 0: relu(u)^2)
};
struct ExpertShape {
    int k_in = 0;       // the input width: gate / up's columns (5120 DeepSeek, 768 Nano's latent)
    int ff = 0;         // the FF width (2304, 4096)
    int n_out = 0;      // down's rows (5120, 768)
    int nexp = 0;       // experts a layer (the ids a request may name)
    bool gated = true;  // gate and up (SwiGLU) or up alone
    Act act = Act::SWIGLU;
    // MXFP4 everywhere: 32 values a block, 17 bytes (an E8M0 scale, 16 bytes of codes)
    int kb() const { return k_in / 32; }
    int nb() const { return ff / 32; }
    size_t row_bytes_in() const { return (size_t) kb() * 17; }   // a gate / up row
    size_t row_bytes_ff() const { return (size_t) nb() * 17; }   // a down row (GGUF layout)
    void check() const;   // throws naming every problem: widths in whole blocks, n_out in 8-row groups, ...
};

// A vector on cache lines of its own. The pool's threads, on both sockets, read the ones below for every job. If something lies on the same line that is written meanwhile, each of them has to
// fetch it anew, and what the heap puts beside a small block is chance
template <class T> struct OwnLines {
    using value_type = T;
    OwnLines() = default;
    template <class U> OwnLines(const OwnLines<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new((n * sizeof(T) + 63) / 64 * 64, std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U> bool operator==(const OwnLines<U>&) const { return true; }
    template <class U> bool operator!=(const OwnLines<U>&) const { return false; }
};
template <class T> using LineVector = std::vector<T, OwnLines<T>>;

// ---------------------------------------------------------------- the arena
struct LayerKinds {   // a layer's matrices: gate and up of one kind, down of its own
    iq::Kind gu;
    iq::Kind dn : 7;
    bool t2p5 : 1;

    // The pool keeps these two bytes in its per-run cache line.
    constexpr LayerKinds(iq::Kind gate_up = iq::Kind::MXFP4, iq::Kind down = iq::Kind::MXFP4, bool vtq = false)
        : gu(gate_up), dn(down), t2p5(vtq) {}
    bool vtq() const { return t2p5; }
    bool mx_gu() const { return !vtq() && gu == iq::Kind::MXFP4; }
    bool mx_dn() const { return !vtq() && dn == iq::Kind::MXFP4; }
    bool mx() const { return mx_gu() && mx_dn(); }
    bool operator==(const LayerKinds& o) const { return gu == o.gu && dn == o.dn && vtq() == o.vtq(); }
    iq::Slot slot(int fb0, int fb1, int cols, int rows) const {
        if (!vtq()) return iq::slot(gu, dn, fb0, fb1, cols, rows);
        const auto s = fnx::vtq::slot(fb0, fb1, cols, rows);
        return {s.up, s.down, s.bytes, s.bytes};   // VTQ down already holds its scales
    }
};
static_assert(sizeof(LayerKinds) == 2, "the pool keeps layer kinds on its plan cache line");
class alignas(64) NumaArena {   // (as OwnLines)
public:
    static constexpr int GATE = 0, UP = 1, DOWN = 2, DBLK = 3;
    // part_nodes: each part's NUMA node (a node may repeat, to run the parts' code on a box or container with one
    // node); slots[l]: layer l's cold slots (0 for a layer with none); kinds[l]: its matrices (none given: MXFP4 all)
    NumaArena(const ExpertShape& s, const std::vector<int>& part_nodes, const std::vector<int>& slots,
              const AllocOpts& o = {}, const std::vector<LayerKinds>& kinds = {});
    ~NumaArena();
    NumaArena(const NumaArena&) = delete;
    NumaArena& operator=(const NumaArena&) = delete;

    const ExpertShape& shape() const { return s_; }
    bool packed8() const { return pack8_; }
    int parts() const { return (int) part_.size(); }
    int node(int p) const { return part_[(size_t) p].mem.node; }
    int layers() const { return (int) slots_.size(); }
    int slots(int l) const { return slots_[(size_t) l]; }
    int b0(int p) const { return part_[(size_t) p].b0; }   // part p's FF blocks [b0, b1)
    int b1(int p) const { return part_[(size_t) p].b1; }
    int nbp(int p) const { return b1(p) - b0(p); }
    int d0(int p) const { return iq::d_first(b0(p)); }   // the 256-column blocks of down that part p reads [d0, d1)
    int d1(int p) const { return d0(p) + iq::d_count(b0(p), b1(p)); }
    bool has(int m) const { return m != GATE || s_.gated; }
    const LayerKinds& kinds(int l) const { return kinds_[(size_t) l]; }
    int units(int p, int m) const { return m == DBLK ? d1(p) - d0(p) : nbp(p); }   // a slot's, of matrix m in part p
    int vtq_down_first(int p) const { return vtq::dn_first(b0(p)); }
    int vtq_down_count(int p) const { return vtq::dn_count(b0(p), b1(p)); }
    int units(int p, int l, int m) const {
        return m == DOWN && kinds(l).vtq() ? vtq_down_count(p) : units(p, m);
    }
    size_t unit_bytes(int m) const { return m == DOWN ? (size_t) s_.n_out * 17 : (size_t) s_.k_in * 17; }   // MXFP4's
    size_t unit_bytes(int l, int m) const {   // (0: DBLK of an MXFP4 down)
        const LayerKinds& k = kinds(l);
        if (k.vtq()) return m == DBLK ? 0 : m == DOWN ? vtq::dn_block(s_.n_out) : vtq::gu_unit(s_.k_in);
        return m == DBLK ? iq::d_block(k.dn, s_.n_out) : m == DOWN ? iq::dn_unit(k.dn, s_.n_out) : iq::gu_unit(k.gu, s_.k_in);
    }
    // Where a layer's units lie in a part: all that a job needs to find its weights, on one cache line (measured on the server: 0.5 us less in the fixed part of a call)
    struct alignas(64) Where {
        uint8_t* at[4] = {};     // matrix m's unit of block 0, slot 0
        uint32_t unit[4] = {};   // its units' bytes (0: the layer has none)
        uint32_t slots = 0;
        uint8_t* of(int m, int b, int s) const { return at[m] + ((size_t) b * slots + (size_t) s) * unit[m]; }
        size_t stride(int m) const { return (size_t) slots * unit[m]; }   // from a slot's block b to its block b + 1
    };
    const Where* where(int p) const { return where_.data() + (size_t) p * slots_.size(); }   // [layer]
    // the unit of matrix m, part p's local FF block b (0 .. nbp(p) - 1; DBLK: block d0(p) + b), cold slot s of layer l
    const uint8_t* unit(int p, int l, int m, int b, int s) const;
    uint8_t* unit(int p, int l, int m, int b, int s);
    // bytes from a slot's block b to its block b + 1 in part p (slots(l) units)
    size_t block_stride(int l, int m) const { return (size_t) slots_[(size_t) l] * unit_bytes(l, m); }
    // a layer's span of matrix m in part p: blocks [0, nbp(p)) of every slot (the prompt path's copies)
    const uint8_t* span(int p, int l, int m) const { return unit(p, l, m, 0, 0); }
    size_t span_bytes(int p, int l, int m) const { return (size_t) units(p, l, m) * block_stride(l, m); }
    // Slot s's units of matrix m that FF blocks [b0, b1) take (DBLK: the D-blocks they touch), a run of them for each part that has some:
    // f(the run's first unit, how far apart they lie, its place among the units asked for, how many)
    template <class F> void runs(int l, int m, int s, int b0, int b1, F f) const {
        if (!unit_bytes(l, m)) return;
        const bool d = m == DBLK, vd = m == DOWN && kinds(l).vtq();
        const int from = vd ? vtq::dn_first(b0) : d ? iq::d_first(b0) : b0;
        const int to = vd ? from + vtq::dn_count(b0, b1) : d ? from + iq::d_count(b0, b1) : b1;
        for (int p = 0, next = from; p < parts() && next < to; ++p) {
            const int first = vd ? vtq_down_first(p) : d ? d0(p) : this->b0(p);
            const int end = std::min(to, first + units(p, l, m));
            if (next >= end) continue;   // (two parts can have the same D-block: the first one's)
            f(unit(p, l, m, next - first, s), block_stride(l, m), next - from, end - next);
            next = end;
        }
    }

    // one expert's matrices, in the GGUF's layout (gate / up: ff rows of k_in / 32 blocks; down: n_out rows of
    // ff / 32 blocks; gate null when the shape has none), into slot s of layer l, every part (or part p alone: a
    // loader thread on the part's node writes its own memory)
    void fill(int l, int s, const void* gate, const void* up, const void* down);
    void fill_part(int p, int l, int s, const void* gate, const void* up, const void* down);

    // which expert each cold slot holds: -1 none. The pool reads it for each request, so an expert's entry may change only
    // while no request can name that expert; other entries of the layer may be read meanwhile
    int slot_of(int l, int e) const { return __atomic_load_n(&slot_of_[(size_t) l][(size_t) e], __ATOMIC_ACQUIRE); }
    int expert_of(int l, int s) const { return expert_of_[(size_t) l][(size_t) s]; }
    void set_slot(int l, int e, int s);   // s -1 clears; throws when s holds another expert

    const NodeMem& mem(int p) const { return part_[(size_t) p].mem; }
    size_t part_bytes(int p) const { return part_[(size_t) p].used; }
    Placement placement(int p, size_t samples = 65536) const;
    std::string describe() const;   // each part: node, blocks, bytes, page kind, mbind

private:
    struct Part {
        NodeMem mem;
        int b0 = 0, b1 = 0;
        size_t used = 0;
        LineVector<size_t> layer_off;   // [layer]
    };
    ExpertShape s_;
    bool pack8_;
    LineVector<int> slots_;
    LineVector<LayerKinds> kinds_;   // [layer]
    LineVector<Part> part_;
    LineVector<Where> where_;   // [part][layer]
    std::vector<std::vector<int>> slot_of_, expert_of_;
    size_t mat_off(int p, int l, int m) const;
};

}  // namespace fnx::cpu
