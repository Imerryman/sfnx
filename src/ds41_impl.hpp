// ds41's per-card window and lane state. The shared Engine owns scheduling,
// commits, sampling, lookup drafts and graph slots; this header supplies its hooks.
#pragma once
#include "ds41_copy_list.hpp"
#include "ds41_runtime.hpp"
#include "ds41_window_option.hpp"
#include "ds41_kernels.hpp"
#include "ds41_attn.hpp"
#include "ds41_ring.cuh"
#include "owned.hpp"
#include "ds41_block.hpp"
#include "tier_dev.hpp"
#include <cuda_fp16.h>
#include <string>
#include <vector>
#include <map>
namespace fnx {
namespace ds41 {
enum class AdmissionPhase { warmup, prefill, window, prefix, count };
void pool_tick(Runtime&, AdmissionPhase, bool busy = false);

class PoolWarmup {
public:
    explicit PoolWarmup(Runtime& rt);
    ~PoolWarmup() noexcept;
    PoolWarmup(const PoolWarmup&) = delete;
    PoolWarmup& operator=(const PoolWarmup&) = delete;
    void finish();
private:
    void finish_on_error() noexcept;
    Runtime* rt_ = nullptr;
};

// Both the gate and the heat buffer keep their addresses for the lifetime of the graph.
inline cudaError_t set_heat_pause(unsigned* paused, bool on, cudaStream_t stream) {
    cudaStreamCaptureStatus capture;
    const auto status = cudaStreamIsCapturing(stream, &capture);
    if (status != cudaSuccess) return status;
    // A failed window capture can unwind before EndCapture. Never add a gate write to that graph.
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    return cudaMemsetAsync(paused, on, sizeof(*paused), stream);
}

template<int K>
__global__ void record_routes(const int* picks, const int* slots, unsigned* heat, const unsigned* paused,
                              unsigned long long* stats, unsigned long long* ls, int rows) {
    if (threadIdx.x) return;
    const bool track_heat = *paused == 0;
    unsigned cold = 0;
    for (int i = 0; i < rows * K; ++i) {
        const int e = picks[i];
        if (track_heat) atomicAdd(heat + e, 1u);
        cold += slots[e] < 0;
    }
    atomicAdd(stats + tier::S_CALLS, 1ull);
    atomicAdd(stats + tier::S_PICKS, (unsigned long long) rows * K);
    atomicAdd(stats + tier::S_COLD, (unsigned long long) cold);
    atomicAdd(ls + tier::L_CALLS, (unsigned long long) rows);
    atomicAdd(ls + tier::L_COLD, (unsigned long long) cold);
}
}  // namespace ds41

// ds41 WP9d: shared ticket scheduling and stage output slots.
#define FNX_MODEL_STAGES 1
struct PipeLink;
struct DsLane {
    int index=0;
    ds41_attn::Window* window[NL] = {};
    float *raw_a[NL] = {}, *raw_g[NL] = {};
    ds41_attn::Compressed** pages[NL] = {};
    ds41_attn::IndexKey** keys[NL] = {};
};
struct LaneDev {
    int *pt=nullptr,*ctl=nullptr,*mrope=nullptr,*mrope_buf=nullptr;
    std::vector<float*> S=std::vector<float*>(NL),chist=std::vector<float*>(NL);
    DsLane meta; DsLane* gpu=nullptr;
    ds41_attn::Compressed** rows_host[NL]={};ds41_attn::IndexKey** keys_host[NL]={};   // page-locked copies of its tables
};
struct CardBuf {
    // ds41 WP11b: head card only; Engine owns the lifetime.
    ds41::DsBlockSource* draft_state = nullptr;  // owner card only, for reset and state copies on this card's stream; with FNX_DS41_DRAFT_HEADS=4 every card of its stage
    int draft_card = 0;                          // ... and which of them this is (0: the owner)
    ds41::DsBlockSource* draft_seed = nullptr;   // head lead only, for the graph's tap capture and seed
    float *draft_taps = nullptr, *draft_tap = nullptr;
    ds41::DsSeedRow* draft_rows = nullptr;
    int dev=0,n_pages=0;
    cudaStream_t st=nullptr,st2=nullptr;
    cudaEvent_t ev0=nullptr,ev1=nullptr,fork=nullptr,join=nullptr,commit_ev=nullptr,rows_commit_ev=nullptr;
    float *R=nullptr,*res=nullptr,*mix=nullptr,*x=nullptr,*bo=nullptr,*hfin=nullptr,*ple_rows=nullptr;
    void *xq=nullptr,*tmpq=nullptr;
    int8_t *tq=nullptr,*tmp_tq=nullptr;float *td=nullptr,*tmp_td=nullptr;
    int8_t *atq=nullptr;float *atd=nullptr;   // the attention output's split q8 rows, every group's (dense_rows)
    float *hc_scratch=nullptr,*qr=nullptr,*q=nullptr,*kv=nullptr,*apart=nullptr,*att=nullptr,*z=nullptr;
    float *ca=nullptr,*cg=nullptr,*latent=nullptr,*key=nullptr,*iq=nullptr,*iw=nullptr,*score=nullptr,*bscore=nullptr;
    int *sel=nullptr,*blocks=nullptr,*entries=nullptr,*counts=nullptr,*nblocks=nullptr;
    float *egkv=nullptr,*lg=nullptr,*topw=nullptr,*gu=nullptr,*part=nullptr,*shgu=nullptr,*shout=nullptr;
    void *ehq=nullptr,*shhq=nullptr;
    int *topi=nullptr,*njobs=nullptr,*ncpu=nullptr,*cache_list=nullptr;
    unsigned* answer_seen=nullptr;   // [1] FNX_DS41_ANSWER_SHARE: what the first block has seen of the CPU's answer; null without it
    unsigned *gmask=nullptr,*counter=nullptr,*err=nullptr;
    Job* jobs=nullptr;
    ds41_attn::Row* desc=nullptr;
    ds41_attn::Row* all_desc=nullptr;int *row_counts=nullptr;   // FNX_DS41_MERGE: every layer's rows (layer - the stage's first, row), and what each row sees at ratio 1, 2
    ds41::StageShare share;   // FNX_DS41_SHARE
    ds41_attn::PickShare picks;   // FNX_DS41_SCORE_SHARE
    float* soft=nullptr;   // FNX_DS41_SMALL_CODE: RouteOut::soft
    uint16_t* router16=nullptr;   // FNX_DS41_ROUTER16: the stage's routers as BF16, NEXP * N a layer
    std::vector<ds41::EngramTask> engram;   // FNX_DS41_ENGRAM_SHARE: the projections this stage's cards make together
    DsLane* current=nullptr; DsLane active;
    int *ctl=nullptr,*pt=nullptr,*mrope=nullptr,*row_pos=nullptr,*pipe_seq=nullptr;
    ds41::StageRing ring;
    std::vector<std::pair<unsigned long long*,int>> turn_words;   // all the turns of this card (ds41_turns.hpp), whoever takes them, and how many sets: cleared where the tags begin again
    ExpertCache ec;
    ds41::Runtime* runtime=nullptr; const Gguf* mapping=nullptr;
    ds41::WindowOption win;   // this Engine's settings for the card time of a window, as they were when it was made
    bool asks=false;          // the card of its stage that asks the CPU, counts the picks and guesses (pool_askers)
    unsigned late=0;          // FNX_DS41_LATE_CARD: the window (its ticket) whose part this card begins 12 s after the others; 0: none
    int logical=0,groups=0,ffs=0,stride=0;
    unsigned* pipe_cnt=nullptr;
    char* pipe_records=nullptr;
    ds41_attn::Compressed* row_store[NL]={};ds41_attn::IndexKey* key_store[NL]={};   // every lane's pages: page i of positions at rows i * 512 / ratio
    char* bulk=nullptr;size_t bulk_bytes=0;   // FNX_DS41_BULK_ROWS: the bulk read's room (ds41_bulk.cu)
    struct SlotBufs {
        float *hfin=nullptr,*head_logits=nullptr,*best_v=nullptr;
        int* best_i=nullptr;
        std::vector<float*> snap,hsnap;
        cudaEvent_t ev0=nullptr,ev1=nullptr;
    };
    std::vector<SlotBufs> slots;
    size_t diagnostic_copies=0;
    std::map<std::string,const ds41::DeviceTensor*> weights;
    std::vector<LaneDev> lanes;
    std::vector<float*> S=std::vector<float*>(NL),chist=std::vector<float*>(NL),snap=std::vector<float*>(NL),hsnap=std::vector<float*>(NL);
    float *head_logits=nullptr,*best_v=nullptr;int* best_i=nullptr;unsigned long long* am_keys=nullptr;
    int *tk_pen_tok=nullptr,*tk_pen_cnt=nullptr,*tk_pen_n=nullptr,*tk_i=nullptr;
    int* tk_none=nullptr;float* tk_none_par=nullptr;   // [MAXT] zeros and [MAXT][3] neutral parameters: no penalties, written once (FNX_DS41_TOP_BEHIND)
    float *tk_v=nullptr,*tk_par=nullptr;unsigned* tk_err=nullptr;
    ds41::CardCount* card_count=nullptr;   // the drafter's card alone (FNX_DS41_CARD_DRAFT): what it needs to count the kept words of the window that is on it
    char* stage[2]={};cudaEvent_t stage_ev[2]={};
    CopyJob *commit_jobs=nullptr,*rows_commit_jobs=nullptr;
    float *mtp_emb=nullptr,*mtp_src=nullptr,*mtp_logits=nullptr,*mtp_bv=nullptr,*mtp_pen_par=nullptr,*mtp_tk_v=nullptr;
    int *mtp_bi=nullptr,*mtp_ctl=nullptr,*mtp_pen=nullptr,*mtp_tk_i=nullptr,*mtp_zero=nullptr;unsigned* mtp_tk_err=nullptr;
    struct GraphSlot {cudaGraphExec_t exec=nullptr;std::vector<cudaGraphExec_t> rest;std::vector<int> key;unsigned long long used=0;};   // rest: none here (engine_impl.hpp)
    static constexpr int GSLOTS=4;
    std::vector<GraphSlot> win_graphs=std::vector<GraphSlot>((MAXT+1)*GSLOTS),mtp_graphs=win_graphs,batch_graphs=win_graphs;
    std::vector<std::vector<GraphSlot>> mtp_lane_graphs;
    std::vector<const int**> lane_rows=std::vector<const int**>((MAXT+1)*GSLOTS);
    std::vector<float**> lane_gdn=std::vector<float**>((MAXT+1)*GSLOTS);
    std::vector<const int**> seg_ctl=std::vector<const int**>((MAXT+1)*GSLOTS);
    std::vector<int*> seg_row0=std::vector<int*>((MAXT+1)*GSLOTS);
};
// a card's share of a tensor, by its name
inline const ds41::DeviceTensor& weight(CardBuf& b,const std::string& name){auto i=b.weights.find(name);if(i==b.weights.end())throw std::runtime_error("ds41: missing device tensor "+name);return *i->second;}
inline const float* fweight(CardBuf& b,const std::string& name){const auto& w=weight(b,name);if(w.type!=T_F32)throw std::runtime_error("ds41: expected F32 "+name);return (const float*)w.p;}
inline Q8S qweight(const ds41::DeviceTensor& w){if(w.type!=T_Q8_0)throw std::runtime_error("ds41: expected Q8_0 "+w.slice.name);return {(int8_t*)w.q,(uint16_t*)w.d};}
inline ds41::HcMix mixw(CardBuf& b,const std::string& base,const char* kind){std::string n=base+"hc_"+kind;return {fweight(b,n+"_fn.weight"),fweight(b,n+"_scale.weight"),fweight(b,n+"_base.weight"),b.win.has(ds41::WIN_WEIGHTS_ONCE)};}
constexpr int ROW_W=N,LANE_ROW_COLS=3,HIST_JOBS=0;
// HC streams + lagged pre[4] + candidate blocks + latest picks + packed source-20 row/key, padded.
constexpr int PIPE_ROW_BYTES=D*4+16+2048*4+512*4+368;
inline void card_slot(CardBuf& b,int s){const auto& o=b.slots.at(s);
    b.hfin=o.hfin;b.head_logits=o.head_logits;b.best_v=o.best_v;b.best_i=o.best_i;b.snap=o.snap;b.hsnap=o.hsnap;
}
inline void lane_row_extra(const int** p,int r,const LaneDev& l){p[2*MAXT+r]=(const int*)l.gpu;}
inline void card_lane(CardBuf& b,const LaneDev& l){b.pt=l.pt;b.current=l.gpu;b.active=l.meta;b.S=l.S;b.chist=l.chist;}
cudaError_t reset_hists(CardBuf&);
// The packed page j of source l that a lane with these pages has: its rows' place in the stores.
inline size_t packed_row(const std::vector<int>& pages,int ratio,size_t j){const size_t per=size_t(KVP_POS)/(size_t(256)*ratio);return (size_t(pages.at(j/per))*per+j%per)*256;}
void ds41_lane_pages(CardBuf&,int lane,const std::vector<int>& pages,size_t from);   // its tables from page `from` on, in stream order
inline int hist_jobs(CopyJob*,const CardBuf&,const LaneDev*,size_t){return 0;}
inline const float* draft_src(const CardBuf& b,bool){return b.hfin;}
constexpr bool MTP_HEAD_EVERY_ROW=false;
inline unsigned* err_word(CardBuf& b){return b.err;}
inline size_t state_floats(const CardW&){return 0;}
inline const char* window_error(unsigned e,bool){
    if(const char* fault=ds41::copy_fault.load())return fault;
    if(e&1)return "ds41 P2P sum timed out";
    if(e&2)return "ds41 P2P sum saw nonfinite values";
    if(e&4)return "ds41 hyper-connection barrier timed out";
    if(e&128)return "ds41 stage hand-off timed out";
    if(e&(1u<<12))return "ds41 CPU pool timed out";
    if(e&(1u<<13))return "ds41 CPU pool aborted request";
    if(e&16)return "ds41 logits contain nonfinite values";
    return e?"ds41 unknown device error":nullptr;
}
std::vector<std::pair<char*,size_t>> state_pieces(CardBuf&,const CardW&,bool,int,bool,unsigned,const std::vector<int>&);
// The same stage-local loop is used by the shared Engine and the bounded checker.
void ds41_layers(std::vector<CardBuf*>&,int T,bool batched,size_t table,
                 const std::function<void(int,const float*,int)>& dump={},
                 const std::vector<PipeLink>* links=nullptr,int slot=0);
void ds41_buffers(CardBuf&,ds41::Runtime&,const Gguf&,int logical);
void ds41_connect(std::vector<CardBuf*>&);
}
