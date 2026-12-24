#include "engine_parts.hpp"
#include "peer_probe.hpp"
#include "ds41_runtime.hpp"
#include "quant_host.hpp"
#include "env.hpp"
#include "pipe.cuh"
#include "ds41_tier.hpp"
#include "ds41_bulk.hpp"
#include "ds41_attn_range.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <cstdio>

namespace fnx {
namespace {
struct Bump {
    char* p;size_t left;
    template<class T>T* take(size_t n){
        const size_t a=std::max<size_t>(alignof(T),8),pad=(a-uintptr_t(p)%a)%a,bytes=n*sizeof(T);
        if(pad>left||bytes>left-pad)throw std::runtime_error("ds41: loader buffer reservation exhausted");
        p+=pad;T* out=(T*)p;p+=bytes;left-=pad+bytes;return out;
    }
};
template<class T>void upload(T* d,const std::vector<T>& h){ck(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice),"ds41 table");}
__global__ void descriptors(ds41_attn::Row* out,int* counts,const int* ctl,DsLane* solo,const int*const* lanes,int l,int source,int ratio,int T){
    int t=threadIdx.x;if(t>=T)return;
    DsLane* m=lanes?(DsLane*)lanes[2*MAXT+t]:solo;
    int pos=lanes?*lanes[t]:ctl[0]+t;
    ds41_attn::Row r{};r.pos=pos;r.ring=m->window[l];
    if(source>=0){r.raw_a=m->raw_a[source];r.raw_g=m->raw_g[source];r.compressed=m->pages[source];r.keys=m->keys[source];}
    out[t]=r;if(ratio)counts[t]=(pos+1)/ratio;
}
// The same for every layer of a stage in one launch, a thread a layer and row, as the window begins (FNX_DS41_MERGE).
struct LayerRows{int8_t source[NL];int lo=0,n=0;};
__global__ void all_descriptors(ds41_attn::Row* out,int* counts,const int* ctl,DsLane* solo,const int*const* lanes,LayerRows a,int pitch,int T){
    const int e=blockIdx.x*blockDim.x+threadIdx.x,t=e%T,i=e/T;if(i>=a.n)return;
    DsLane* m=lanes?(DsLane*)lanes[2*MAXT+t]:solo;
    const int pos=lanes?*lanes[t]:ctl[0]+t,l=a.lo+i,source=a.source[l];
    ds41_attn::Row r{};r.pos=pos;r.ring=m->window[l];
    if(source>=0){r.raw_a=m->raw_a[source];r.raw_g=m->raw_g[source];r.compressed=m->pages[source];r.keys=m->keys[source];}
    out[size_t(i)*pitch+t]=r;if(!i)counts[t]=pos+1,counts[pitch+t]=(pos+1)/2;
}
// ---- ds41 WP11b
__global__ void seed_descriptors(ds41::DsSeedRow* rows,const int* ctl,DsLane* solo,const int*const* lanes,int T){
    int t=threadIdx.x;if(t>=T)return;
    DsLane* m=lanes?(DsLane*)lanes[2*MAXT+t]:solo;
    rows[t]={m->index,lanes?*lanes[t]:ctl[0]+t};
}
// ---- end ds41 WP11b
__global__ void scale32(float* x,int T){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<T*32)x[i]*=1.f/64;}
// The registered q8 twins address the same row offset as the packed input.
// Preserve the original q8s_gemv specializations and the output matrix pitch.
void window_projection(const Q8S& w, int out, int in, const void* xq, float* y, int ys, int T, cudaStream_t st) {
    ds41::prompt_tiles(T, [&](int start, int count) {
        q8s_gemv(w, out, in, static_cast<const char*>(xq) + size_t(start) * q8_1_bytes(in),
                 y + size_t(start) * ys, ys, count, st);
    });
}
void project(CardBuf& b,const std::string& name,const float* x,float* y,int T,int xs=0,int ys=0,int row0=0,int rows=0){
    const auto& w=weight(b,name);const int in=w.slice.cols,out=rows?rows:w.slice.rows;
    const bool hc_read=x==b.x&&in==N&&(!xs||xs==N);
    const void* input=hc_read?b.xq:b.tmpq;
    if(!hc_read)ds41::quantize_rows(x,xs?xs:in,in,b.tmpq,b.tmp_tq,b.tmp_td,T,b.st);
    auto q=qweight(w);q.q+=size_t(row0)*in;q.d+=size_t(row0)*in/32;
    window_projection(q,out,in,input,y,ys?ys:out,T,b.st);
}
// Matrices of a layer whose inputs are ready together, for one launch.
struct DenseSet{
    ds41::DenseSeg s[ds41::DENSE_SEGS];int n=0;
    void add(CardBuf& b,const std::string& name,const int8_t* q,const float* d,int xs,float* y,int ys=0,int row0=0,int rows=0){
        const auto& w=weight(b,name);const int in=w.slice.cols,out=rows?rows:w.slice.rows;auto m=qweight(w);
        if(n==ds41::DENSE_SEGS||in>xs)throw std::logic_error("ds41: a projection outside its launch: "+name);
        m.q+=size_t(row0)*in;m.d+=size_t(row0)*in/32;s[n++]={m,q,d,y,out,in,xs,ys?ys:out};
    }
    void run(CardBuf& b,int T,const ds41::ShareMixing& due={}){ds41::dense_rows_mixing(s,n,T,b.share,due,b.st,b.win.has(ds41::WIN_SUM_HALVES),b.win.has(ds41::WIN_LOADS_FIRST),b.win.has(ds41::WIN_WEIGHTS_ONCE));n=0;}
};
void boundary(CardBuf& b,const std::string& base,const char* kind,bool pending,int T,float* tap=nullptr){
    const auto& p=b.runtime->plan.model;
    ds41::hc_boundary(b.res,b.mix,{pending?b.bo:nullptr,N},mixw(b,base,kind),{fweight(b,base+kind+"_norm.weight"),b.x,b.xq,b.tq,b.td},tap,b.hc_scratch,b.err,T,p.eps,p.hc_eps,b.st,b.win.has(ds41::WIN_SMALL_CODE));
}
void cache_backing(CardBuf& b,int l,int T){
    auto& rt=*b.runtime;if(!rt.bounded)return;
    ck(cudaStreamSynchronize(b.st),"ds41 route sync");
    std::vector<int> picks(size_t(T)*TOPK),slots(NEXP);
    ck(cudaMemcpy(picks.data(),b.topi,picks.size()*4,cudaMemcpyDeviceToHost),"ds41 picks");
    ck(cudaMemcpy(slots.data(),b.ec.slot_of+l*NEXP,NEXP*4,cudaMemcpyDeviceToHost),"ds41 slots");
    std::set<int> miss;for(int e:picks){if(e<0||e>=NEXP)throw std::runtime_error("ds41 router returned invalid expert");if(slots[e]<0)miss.insert(e);}
    b.diagnostic_copies+=miss.size();
    const auto& c=rt.plan.model.cards[b.logical];size_t at=0;
    for(int e:miss){char* p=(char*)rt.backing[b.logical]+at++*c.expert;ds41::expert_slice(*b.mapping,c,l,e,p,p+b.ec.dn_off[0]);rt.host_gu[b.logical][l*NEXP+e]=p;rt.host_dn[b.logical][l*NEXP+e]=p+b.ec.dn_off[0];}
    // Only misses are dereferenced by moe_cache. Evicted pointers may name an old
    // slab row; the next miss replaces them before the planner can copy it.
    ck(cudaMemcpyAsync((void*)(b.ec.host_gu+l*NEXP),rt.host_gu[b.logical].data()+l*NEXP,NEXP*sizeof(char*),cudaMemcpyHostToDevice,b.st),"ds41 miss backing gu");
    ck(cudaMemcpyAsync((void*)(b.ec.host_dn+l*NEXP),rt.host_dn[b.logical].data()+l*NEXP,NEXP*sizeof(char*),cudaMemcpyHostToDevice,b.st),"ds41 miss backing down");
}
// A window's buffers in a card's scratch arena, in order. ds41_buffers hands them out; window_bytes counts them.
template<class S>void window_scratch(CardBuf& b,S& scratch,int rows,int vocab,bool taps,size_t bulk){
    if (taps) {
        // The remote path's source buffers come from the head card's already budgeted target scratch arena.
        b.draft_taps = scratch.template take<float>(rows * ds41::DS_TAP_W);
        b.draft_tap = scratch.template take<float>(rows * N);
        b.draft_rows = scratch.template take<ds41::DsSeedRow>(rows);
    }
    auto floats=[&](size_t n){return scratch.template take<float>(n);};
    auto ints=[&](size_t n){return scratch.template take<int>(n);};
    auto wide=[&](size_t bytes){return scratch.template take<int4>((bytes+15)/16);};   // rows the kernels read 16 bytes at a time
    b.R=floats(rows*N);b.res=floats(rows*D);b.mix=floats(rows*ds41::HC_MIX);b.x=floats(rows*N);b.bo=floats(rows*N);b.hfin=floats(rows*N);
    // A one-card range has eight output groups (8192 input columns for Wo_b).
    const int tmp_cols=std::max(6144,b.groups*1024);
    b.xq=wide(rows*q8_1_bytes(N));b.tmpq=wide(rows*q8_1_bytes(tmp_cols));
    b.tq=(int8_t*)wide(rows*N);b.td=floats(rows*N/32);b.tmp_tq=(int8_t*)wide(rows*tmp_cols);b.tmp_td=floats(rows*tmp_cols/32);
    b.ple_rows=floats(rows*2*6144);b.egkv=floats(rows*5*N);b.hc_scratch=floats(ds41::hc_scratch_floats(rows));
    b.qr=floats(rows*1280);b.q=floats(rows*b.groups*4096);b.kv=floats(rows*512);
    b.apart=floats(ds41_attn::part_floats(rows,b.groups));b.att=floats(rows*b.groups*4096);b.z=floats(rows*b.groups*1024);
    b.atq=(int8_t*)wide(rows*b.groups*4096);b.atd=floats(rows*b.groups*128);
    b.ca=floats(rows*512);b.cg=floats(rows*512);b.latent=floats(rows*512);b.key=floats(rows*128);
    b.iq=floats(rows*4096);b.iw=floats(rows*32);b.score=floats(size_t(rows)*b.stride);b.bscore=floats(size_t(rows)*((b.stride+7)/8));
    b.sel=ints(rows*512);b.blocks=ints(rows*2048);b.entries=ints(rows*16384);b.counts=ints(rows);b.nblocks=ints(rows);
    b.desc=scratch.template take<ds41_attn::Row>(rows);
    b.lg=floats(rows*NEXP);b.topi=ints(rows*TOPK);b.topw=floats(rows*TOPK);
    b.jobs=scratch.template take<Job>(rows*TOPK);b.njobs=ints(1);b.ncpu=ints(1);b.gmask=scratch.template take<unsigned>(rows);
    b.gu=floats(size_t(rows)*TOPK*2*b.ffs);b.ehq=wide(size_t(rows)*TOPK*q8_1_bytes(b.ffs));b.part=floats(size_t(rows)*TOPK*N);
    b.shgu=floats(rows*2*b.ffs);b.shhq=wide(rows*q8_1_bytes(b.ffs));b.shout=floats(rows*N);
    b.head_logits=floats(size_t(rows)*std::max(1,vocab));
    if(bulk){b.bulk=scratch.template take<char>(bulk+256);b.bulk+=(256-uintptr_t(b.bulk)%256)%256;b.bulk_bytes=bulk;}
}
// FNX_DS41_SHARE: what the cards of a stage have in common about a layer. in: its attention's boundary is theirs together (each has the streams' and the
// output's own columns); next: the one after it is
struct LayerShare{bool on=false,in=false,next=false;};
ds41::ShareMixing due(CardBuf& b,const std::string& base,const char* kind){
    const auto& p=b.runtime->plan.model;return {b.mix,mixw(b,base,kind),std::string(kind)=="ffn"?0:1,p.eps,p.hc_eps};
}
// FNX_DS41_ENGRAM_SHARE: the projection that Engram layer l begins with, where the stage's cards make it together for a window of T rows
const ds41::EngramTask* shares_engram(const CardBuf& b,int l,int T){
    for(const auto& t:b.engram)if(t.layer==l&&T<=MAXT)return &t;
    return nullptr;
}
// What a layer does before its attention, on the hyper-connections' stream: the Engram rows, then the boundary. Its rows are b.x, b.tq, b.td after it.
void layer_input(CardBuf& b,int l,int T,bool pending,bool taps){
    const auto& p=b.runtime->plan.model;const auto& bl=p.blocks[l];const std::string base="blk."+std::to_string(l)+".";
    if(bl.engram>=0){
        const auto* gate=fweight(b,base+"engram_gate.weight");const ds41::HcWrite w{pending?b.bo:nullptr,N};
        if(const auto* g=shares_engram(b,l,T))ds41::engram_gate_shared(b.res,b.mix,w,*g,gate,T,p.eps,b.st);
        else{project(b,base+"engram_kv.weight",b.ple_rows+bl.engram*6144,b.egkv,T,2*6144);ds41::engram_gate(b.res,b.mix,w,b.egkv,5*N,gate,T,p.eps,b.st);}
    }
    // ds41 WP11b: hc_boundary emits the stream mean after the pending write.
    float* tap=taps&&b.draft_seed&&l>=ds41::DS_TARGET0?b.draft_tap:nullptr;
    boundary(b,base,"attn",pending&&bl.engram<0,T,tap);
    if(tap)ck(cudaMemcpy2DAsync(b.draft_taps+(l-ds41::DS_TARGET0)*N,ds41::DS_TAP_W*4,tap,N*4,N*4,T,cudaMemcpyDeviceToDevice,b.st),"DSpark taps");
}
// The attention's two output projections, from the split rows b.atq, b.atd into b.bo.
void output_projections(CardBuf& b,const std::string& base,int T,DenseSet& dense){
    const int cols=b.groups*4096;
    for(int g=0;g<b.groups;++g){
        dense.add(b,base+"attn_output_a.weight",b.atq+g*4096,b.atd+g*128,cols,b.z+g*1024,b.groups*1024,g*1024,1024);
        if(dense.n==ds41::DENSE_SEGS)dense.run(b,T);
    }
    if(dense.n)dense.run(b,T);
    ds41::quantize_rows(b.z,b.groups*1024,b.groups*1024,nullptr,b.tmp_tq,b.tmp_td,T,b.st);
    dense.add(b,base+"attn_output_b.weight",b.tmp_tq,b.tmp_td,b.groups*1024,b.bo);dense.run(b,T);
}
// layer_attention with FNX_DS41_MERGE: the same numbers from half the launches. The projections wait for nothing but each other's inputs.
void layer_attention_merged(CardBuf& b,int l,int T,bool pending,bool taps,const LayerShare& share){
    const auto& p=b.runtime->plan.model;const auto& bl=p.blocks[l];const std::string base="blk."+std::to_string(l)+".";
    const int rows=b.runtime->prompt_rows,lo=p.stages[p.cards[b.logical].stage].lo;
    const ds41_attn::Row* at=b.all_desc+size_t(l-lo)*rows;
    const bool yarn=bl.ratio!=0;
    b.share.use=l;   // (of every shared launch until the next layer's first)
    if(share.in)ds41::share_attention(b.share,b.res,b.mix,{pending?b.bo:nullptr,N},mixw(b,base,"attn"),{fweight(b,base+"attn_norm.weight"),nullptr,nullptr,b.tq,b.td},T,p.eps,p.hc_eps,b.st,b.win.has(ds41::WIN_SHARE_ONE));
    else layer_input(b,l,T,pending,taps);
    DenseSet dense;
    dense.add(b,base+"attn_q_a.weight",b.tq,b.td,N,b.qr);dense.add(b,base+"attn_kv.weight",b.tq,b.td,N,b.kv);
    if(bl.kv_own){dense.add(b,base+"attn_compressor_kv.weight",b.tq,b.td,N,b.ca);if(bl.ratio==2)dense.add(b,base+"attn_compressor_gate.weight",b.tq,b.td,N,b.cg);}
    if(bl.idx_own)dense.add(b,base+"indexer.proj.weight",b.tq,b.td,N,b.iw);
    dense.run(b,T,share.in?due(b,base,"attn"):ds41::ShareMixing{});
    ds41_attn::Norms n;
    n.qr=b.qr;n.qr_norm=fweight(b,base+"attn_q_a_norm.weight");n.qr_q=b.tmp_tq;n.qr_d=b.tmp_td;
    n.kv=b.kv;n.kv_norm=fweight(b,base+"attn_kv_a_norm.weight");n.rows=at;
    int8_t* latent_q=b.tmp_tq+size_t(rows)*1280;float* latent_d=b.tmp_td+size_t(rows)*1280/32;   // (the queries' rows take 1,280 of a row's 6,144 columns)
    if(bl.kv_own){n.ratio=bl.ratio;n.ca=b.ca;n.cg=bl.ratio==2?b.cg:nullptr;n.latent_norm=fweight(b,base+"attn_compressor_norm.weight");n.latent_q=latent_q;n.latent_d=latent_d;}
    ds41_attn::norms(n,256,T,yarn,p.eps,b.st);
    dense.add(b,base+"attn_q_b.weight",b.tmp_tq,b.tmp_td,1280,b.q);if(bl.idx_own)dense.add(b,base+"indexer.attn_q_b.weight",b.tmp_tq,b.tmp_td,1280,b.iq);
    if(bl.kv_own)dense.add(b,base+"indexer.attn_k.weight",latent_q,latent_d,512,b.key);
    dense.run(b,T);
    if(bl.kv_own)ds41_attn::key_rows(b.key,fweight(b,base+"indexer.k_norm.weight"),at,bl.ratio,T,p.eps,b.st);
    if(bl.idx_own){
        const int stride=bl.cand_use?16384:b.stride;const int *ids=bl.cand_use?b.entries:nullptr,*seen=bl.cand_use?b.nblocks:b.row_counts+(bl.ratio-1)*rows;
        const bool several=b.picks.in&&T<=MAXT;const int blocks=(b.stride+7)/8;   // FNX_DS41_SCORE_SHARE
        if(several){
            ds41_attn::index_scores_share(b.iq,b.iw,at,bl.ratio,ids,bl.cand_use?b.nblocks:nullptr,b.score,stride,T,b.picks,b.st);
            ds41_attn::top_share(b.score,ids,seen,stride,512,b.sel,T,b.picks,0,2*l,false,b.st);
        }else{
            ds41_attn::index_scores_raw(b.iq,b.iw,at,bl.ratio,ids,bl.cand_use?b.nblocks:nullptr,b.score,stride,T,b.st);
            ds41_attn::top(b.score,ids,seen,stride,512,b.sel,T,b.st,b.runtime->index_prefix,bl.cand_use?nullptr:b.entries);   // (the candidates' room, idle until layer 20 has some)
        }
        if(bl.cand_src){
            if(several){
                ds41_attn::candidate_scores_share(b.score,at,b.bscore,b.nblocks,b.stride,blocks,T,b.picks,b.st);
                ds41_attn::top_share(b.bscore,nullptr,b.nblocks,blocks,2048,b.blocks,T,b.picks,1,2*l+1,true,b.st);   // (the other set of words: no sum of the stage since the picks)
            }else{
                ds41_attn::candidate_scores(b.score,at,b.bscore,b.nblocks,b.stride,blocks,T,b.st);
                ds41_attn::top(b.bscore,nullptr,b.nblocks,blocks,2048,b.blocks,T,b.st,b.runtime->index_prefix,b.entries);
            }
            ds41_attn::candidate_expand_wide(b.blocks,at,b.entries,b.nblocks,T,b.st);
        }
    }
    ds41_attn::attention_rows(b.q,fweight(b,base+"attn_sinks.weight")+p.cards[b.logical].g0*8,at,256,bl.ratio,bl.ratio?b.sel:nullptr,b.apart,b.atq,b.atd,b.groups,T,b.st,b.win.has(ds41::WIN_LEAN_ATTENTION));
    output_projections(b,base,T,dense);
    if(!share.on)ds41::stage_sum(b.ring,b.bo,T,(unsigned*)(b.ctl+1),2*l,b.st);   // (else the FFN's boundary adds the parts up)
}
// A layer on one card in three parts, each launched on every card of the stage before the next. rows: a batch's lane table
// (null: the card's own lane); pending: the layer before left its output in b.bo; taps: keep the draft's.
void layer_attention(CardBuf& b,int l,int T,const int*const* rows,bool pending,bool taps=true,const LayerShare& share={}){
    if(b.win.has(ds41::WIN_MERGE))return layer_attention_merged(b,l,T,pending,taps,share);
    const auto& p=b.runtime->plan.model;const auto& bl=p.blocks[l];const std::string base="blk."+std::to_string(l)+".";
    descriptors<<<1,32,0,b.st>>>(b.desc,b.counts,b.ctl,b.current,rows,l,bl.kv_src,bl.ratio,T);
    layer_input(b,l,T,pending,taps);
    const bool fused=b.runtime->dense_fast;DenseSet dense;
    if(fused){
        // All that read this layer's input, then all that read the query's low-rank rows.
        dense.add(b,base+"attn_q_a.weight",b.tq,b.td,N,b.qr);dense.add(b,base+"attn_kv.weight",b.tq,b.td,N,b.kv);
        if(bl.kv_own){dense.add(b,base+"attn_compressor_kv.weight",b.tq,b.td,N,b.ca);if(bl.ratio==2)dense.add(b,base+"attn_compressor_gate.weight",b.tq,b.td,N,b.cg);}
        if(bl.idx_own)dense.add(b,base+"indexer.proj.weight",b.tq,b.td,N,b.iw);
        dense.run(b,T);ds41_attn::rms(b.qr,fweight(b,base+"attn_q_a_norm.weight"),1280,T,p.eps,b.st);
        ds41::quantize_rows(b.qr,1280,1280,nullptr,b.tmp_tq,b.tmp_td,T,b.st);
        dense.add(b,base+"attn_q_b.weight",b.tmp_tq,b.tmp_td,1280,b.q);if(bl.idx_own)dense.add(b,base+"indexer.attn_q_b.weight",b.tmp_tq,b.tmp_td,1280,b.iq);
        dense.run(b,T);
    }else{
        project(b,base+"attn_q_a.weight",b.x,b.qr,T);ds41_attn::rms(b.qr,fweight(b,base+"attn_q_a_norm.weight"),1280,T,p.eps,b.st);
        project(b,base+"attn_q_b.weight",b.qr,b.q,T);
    }
    ds41_attn::rope(b.q,b.desc,512,b.groups*8,T,bl.ratio!=0,false,b.st);
    if(!fused)project(b,base+"attn_kv.weight",b.x,b.kv,T);
    ds41_attn::rms(b.kv,fweight(b,base+"attn_kv_a_norm.weight"),512,T,p.eps,b.st);ds41_attn::window_store(b.kv,b.desc,256,T,bl.ratio!=0,b.st);
    if(bl.kv_own){if(!fused){project(b,base+"attn_compressor_kv.weight",b.x,b.ca,T);if(bl.ratio==2)project(b,base+"attn_compressor_gate.weight",b.x,b.cg,T);}
        ds41_attn::compress(b.ca,bl.ratio==2?b.cg:nullptr,fweight(b,base+"attn_compressor_norm.weight"),b.latent,b.desc,256,bl.ratio,T,b.st);
        project(b,base+"indexer.attn_k.weight",b.latent,b.key,T);ds41_attn::rms(b.key,fweight(b,base+"indexer.k_norm.weight"),128,T,p.eps,b.st);
        ds41_attn::key_store(b.key,b.desc,bl.ratio,T,b.st);ds41_attn::compressed_store(b.latent,b.desc,bl.ratio,T,b.st);
    }
    if(bl.idx_own){if(!fused)project(b,base+"indexer.attn_q_b.weight",b.qr,b.iq,T);ds41_attn::rope(b.iq,b.desc,128,32,T,true,false,b.st);ds41_attn::round(b.iq,4096,T,ds41_attn::Grid::IndexFP4,b.st);
        if(!fused)project(b,base+"indexer.proj.weight",b.x,b.iw,T);
        scale32<<<(T*32+127)/128,128,0,b.st>>>(b.iw,T);
        int stride=bl.cand_use?16384:b.stride;
        ds41_attn::index_scores(b.iq,b.iw,b.desc,bl.ratio,bl.cand_use?b.entries:nullptr,bl.cand_use?b.nblocks:nullptr,
                                b.score,stride,T,b.st,b.runtime->index_warp,b.runtime->score_grid);
        ds41_attn::top(b.score,bl.cand_use?b.entries:nullptr,bl.cand_use?b.nblocks:b.counts,stride,512,b.sel,T,b.st,b.runtime->index_prefix,bl.cand_use?nullptr:b.entries);   // (the candidates' room, idle until layer 20 has some)
        if(bl.cand_src){int blocks=(b.stride+7)/8;ds41_attn::candidate_scores(b.score,b.desc,b.bscore,b.nblocks,b.stride,blocks,T,b.st);ds41_attn::top(b.bscore,nullptr,b.nblocks,blocks,2048,b.blocks,T,b.st,b.runtime->index_prefix,b.entries);ds41_attn::candidate_expand(b.blocks,b.desc,b.entries,b.nblocks,T,b.st,b.runtime->score_grid);}
    }
    ds41_attn::attention(b.q,fweight(b,base+"attn_sinks.weight")+p.cards[b.logical].g0*8,b.desc,256,bl.ratio,bl.ratio?b.sel:nullptr,b.apart,b.att,b.groups,T,b.st,b.runtime->attn_tree);
    ds41_attn::output_input(b.att,b.desc,b.groups,T,bl.ratio!=0,b.st);
    if(fused){
        ds41::quantize_rows(b.att,b.groups*4096,b.groups*4096,nullptr,b.atq,b.atd,T,b.st);
        output_projections(b,base,T,dense);
    }else{
        for(int g=0;g<b.groups;++g)project(b,base+"attn_output_a.weight",b.att+g*4096,b.z+g*1024,T,b.groups*4096,b.groups*1024,g*1024,1024);
        project(b,base+"attn_output_b.weight",b.z,b.bo,T);
    }
    ds41::stage_sum(b.ring,b.bo,T,(unsigned*)(b.ctl+1),2*l,b.st);
}
// On the side stream, behind the layer's experts: the hint for the next layer, that nothing waits for, and an Engram layer's projection ahead of its time
void layer_beside(CardBuf& b,int l,int T){
    const auto& p=b.runtime->plan.model;
    if(b.runtime->cpu_tier)ds41::pool_hint(b,l,T);
    if(!b.engram.empty()&&T<=MAXT)ds41::engram_ahead(b.engram.data(),int(b.engram.size()),p.stages[p.cards[b.logical].stage].lo,l,T,b.st2,b.win.has(ds41::WIN_SUM_HALVES));   // (it depends on the window's tokens alone)
}
void layer_route(CardBuf& b,int l,int T,const ds41::Publish& pub,const LayerShare& share={}){
    const auto& p=b.runtime->plan.model;const std::string base="blk."+std::to_string(l)+".";
    if(!share.on)boundary(b,base,"ffn",true,T);
    const bool pool=bool(b.runtime->cpu_tier);
    auto route_experts=[&]{
    // ds41 WP6b: only residents become GPU jobs; the lead publishes all cold picks.
    const auto* narrow=b.router16?b.router16+size_t(l-p.stages[p.cards[b.logical].stage].lo)*NEXP*N:nullptr;
    const ds41::RouteW rw{fweight(b,base+"ffn_gate_inp.weight"),fweight(b,base+"exp_probs_b.bias"),p.expert_scale,pool?b.ec.slot_of+l*NEXP:nullptr,narrow,narrow&&b.win.has(ds41::WIN_WEIGHTS_ONCE)};
    const ds41::RouteOut out{b.lg,b.topi,b.topw,b.jobs,b.njobs,b.gmask,b.ncpu,b.counter,share.on||b.win.has(ds41::WIN_SMALL_CODE)?b.soft:nullptr};   // (soft: the router in less code)
    const auto* asks=pool&&b.logical==p.stages[p.cards[b.logical].stage].card0?&pub:nullptr;
    if(share.on)ds41::share_ffn(b.share,b.res,b.mix,{b.bo,N},mixw(b,base,"ffn"),{fweight(b,base+"ffn_norm.weight"),b.x,b.xq,b.tq,b.td},rw,out,asks,T,p.eps,p.hc_eps,b.st,b.win.has(ds41::WIN_SHARE_ONE));
    else ds41::route(rw,b.x,out,asks,T,b.st);
    if(pool)ds41::pool_record(b,l,T);
    };
    // ds41 WP6b: publish before shared work can occupy the SMs; overlap the CPU with both GPU experts.
    if(pool)route_experts();
    // FNX_DS41_SHARED_FIRST: on a stream of its own, whose blocks go to the next free SMs. The routed experts' first launch fills the card for as long as it takes, and what stands behind it in the queue starts
    // when it is through: so the shared expert's three short launches, each waiting for the one before, ended a layer alone on a nearly empty card. Now they run while the card is full anyway
    const bool first=b.win.has(ds41::WIN_SHARED_FIRST);const auto side=first?b.st3:b.st2;
    ck(cudaEventRecord(b.fork,b.st),"ds41 fork");ck(cudaStreamWaitEvent(side,b.fork,0),"ds41 fork wait");
    // The gate view starts the loader's gate | up planes.
    ds41::shared_expert(qweight(weight(b,base+"ffn_gate_shexp.weight")),qweight(weight(b,base+"ffn_down_shexp.weight")),b.ffs,b.xq,p.clamp_shexp[l],b.shgu,b.shhq,b.shout,N,T,side,b.win.has(ds41::WIN_SUM_HALVES),
                        b.win.has(ds41::WIN_SHARED_PLANES)?b.tq:nullptr,b.td,b.win.has(ds41::WIN_WEIGHTS_ONCE));ck(cudaEventRecord(b.join,side),"ds41 shared done");
    if(!first)layer_beside(b,l,T);
    if(!pool)route_experts();
}
void layer_experts(CardBuf& b,int l,int T,bool combine=true){   // combine: else the sum behind it does (share_sum's `from`)
    const auto& p=b.runtime->plan.model;
    if(!b.runtime->cpu_tier){cache_backing(b,l,T);cache_plan_topi(b.topi,T*TOPK,l,b.ec,b.cache_list,b.st);
    ds41::stage_misses(*b.runtime,b.logical,l,b.cache_list,(const char**)b.ec.host_gu,(const char**)b.ec.host_dn,b.st);moe_cache(l,b.ec.dn_off[0],b.ec.slot_bytes[0]-b.ec.dn_off[0],b.ec,b.cache_list,b.st);}
    const ds41::MxExperts gu{nullptr,0,b.ec.ep_gu+l*NEXP},dn{nullptr,0,b.ec.ep_dn+l*NEXP};
    if(b.runtime->mx_split)ds41::experts_split(gu,dn,b.ffs,b.jobs,b.njobs,T*TOPK,T*TOPK,b.tq,b.td,b.topw,p.clamp_exp[l],b.gu,b.ehq,b.part,N,T,b.st,b.win.has(ds41::WIN_SUM_HALVES),b.win.has(ds41::WIN_WEIGHTS_ONCE));
    else{ds41::experts_gu(gu,b.ffs,b.jobs,b.njobs,T*TOPK,b.xq,b.topw,p.clamp_exp[l],b.gu,b.ehq,T,b.st,b.runtime->routed_tile);
        ds41::experts_down(dn,b.ffs,b.jobs,b.njobs,T*TOPK,b.ehq,b.part,N,T,b.st,b.runtime->routed_tile);}
    if(b.store.gu&&b.store.layers[size_t(l)])   // the same jobs: each of them has its slices in one of the two tables, or on other cards
        ds41::experts_split({nullptr,0,b.store.gu+l*NEXP},{nullptr,0,b.store.dn+l*NEXP},b.store.ffs,b.jobs,b.njobs,T*TOPK,T*TOPK,b.tq,b.td,b.topw,p.clamp_exp[l],b.store.f32,b.store.h,b.part,N,T,b.st,
                            b.win.has(ds41::WIN_SUM_HALVES),b.win.has(ds41::WIN_WEIGHTS_ONCE));
    if(b.win.has(ds41::WIN_SHARED_FIRST)){ck(cudaEventRecord(b.behind,b.st),"ds41 experts done");ck(cudaStreamWaitEvent(b.st2,b.behind,0),"ds41 side wait");layer_beside(b,l,T);}
    ck(cudaStreamWaitEvent(b.st,b.join,0),"ds41 shared join");
    if(combine)ds41::moe_combine(b.part,N,b.gmask,b.shout,N,b.bo,N,T,b.st);
}
}
namespace ds41 {
namespace {
// Bump's walk without the memory: the bytes the same calls would take.
struct Count {
    size_t used=0;
    template<class T>T* take(size_t n){const size_t a=std::max<size_t>(alignof(T),8);used=(used+a-1)/a*a+n*sizeof(T);return nullptr;}
};
}
WindowBytes window_bytes(const CardPlan& c,const StagePlan& st,int rows,int context,bool taps,size_t bulk){
    Count scratch;
    CardBuf b;b.groups=c.g1-c.g0;b.ffs=(c.fb1-c.fb0)*32;b.stride=std::max(context,16384);
    window_scratch(b,scratch,rows,c.v1-c.v0,taps,bulk);
    // An arena starts 256-byte aligned, so its first allocation needs no padding; the lanes' ring entries need up to 16 bytes.
    return {(scratch.used+255)/256*256,(ring_in_words(st.ncard,rows)+ring_ag_words(rows))*8+256};
}
}
// What this card's weights allow at most in fp16 (ds41_attn_range.hpp): K = V by the file's norms, the queries by the rows of their matrix here, and every Q8_0 matrix of a layer by its largest element
static ds41::Fp16Range fp16_range(CardBuf& b,const Gguf& g){
    ds41::Fp16Range r;auto* words=dalloc<unsigned>(2);
    const auto norm=[&](const std::string& name){return reinterpret_cast<const float*>(g.t(name).data);};
    for(const auto& [name,w]:b.weights){
        if(w->type!=T_Q8_0||name.compare(0,4,"blk.")||!w->q||!w->d)continue;
        const auto m=ds41::matrix_most(qweight(*w),w->slice.cols,w->slice.rows,words,b.st);r.weights.add(m.element,name);
        const auto at=name.find(".attn_q_b.weight");if(at==std::string::npos)continue;
        const std::string layer=name.substr(0,at);
        const std::string by=layer+".attn_q_a_norm.weight";
        r.queries.add(ds41::normed_most(norm(by),ds41::QLR),by);r.queries.add(ds41::query_most(m.row,norm(by),ds41::QLR),name);   // what the queries are made from, too: its q8_1 scales are fp16
        r.keys.add(ds41::normed_most(norm(layer+".attn_kv_a_norm.weight"),ds41::HD),layer+".attn_kv_a_norm.weight");
    }
    return r;
}
void ds41_buffers(CardBuf& b,ds41::Runtime& rt,const Gguf& g,int k){
    auto& lc=rt.loader->cards.at(k);const auto& cp=rt.plan.model.cards.at(k);const auto& sp=rt.plan.model.stages.at(cp.stage);
    const auto win=b.win=ds41::window_option();ds41::window_stage(win,sp.ncard);
    b.late=ds41::late_window(win,k);
    if(!k)std::fprintf(stderr,"ds41 window settings: %s; ring %d\n",ds41::window_names(win.on).c_str(),win.ring);
    if(win.has(ds41::WIN_SHARE)&&!(rt.cpu_tier&&rt.sum_first))throw std::runtime_error("FNX_DS41_SHARE=1 needs FNX_DS41_SUM_FIRST=1 and the CPU pool");
    if(win.has(ds41::WIN_MERGE)&&!(rt.dense_fast&&ds41_attn::fast()&&ds41_attn::mma()))throw std::runtime_error("FNX_DS41_MERGE=1 needs FNX_DS41_DENSE_FAST, _ATTN_FAST and _ATTN_MMA=1");
    b.dev=lc.device;b.logical=k;b.runtime=&rt;b.mapping=&g;b.groups=cp.g1-cp.g0;b.ffs=(cp.fb1-cp.fb0)*32;b.stride=std::max(rt.plan.context,16384);
    for(const auto& t:lc.tensors)if(t.slice.expert<0)b.weights.emplace(t.slice.name,&t);
    for(int l=sp.lo;l<sp.hi;++l){
        const auto base="blk."+std::to_string(l)+".";
        ds41::require_shared_q8_stack(lc,weight(b,base+"ffn_gate_shexp.weight"),weight(b,base+"ffn_up_shexp.weight"),l,cp.fb0*32,b.ffs);
    }
    for(const auto& [name,t]:b.weights){
        const bool f32_matrix=name.find("hc_")!=std::string::npos ||
            name.find("ffn_gate_inp.weight")!=std::string::npos || name.find("engram_gate.weight")!=std::string::npos;
        if(t->slice.rows>1&&!f32_matrix&&t->type!=T_Q8_0)
            throw std::runtime_error("ds41: window projections require Q8_0: "+name);
    }
    ck(cudaSetDevice(b.dev),"ds41 device");ds41_attn::init();
    ck(cudaStreamCreateWithFlags(&b.st,cudaStreamNonBlocking),"ds41 stream");own_stream(b.st);
    ck(cudaStreamCreateWithFlags(&b.st2,cudaStreamNonBlocking),"ds41 side stream");own_stream(b.st2);
    if(win.has(ds41::WIN_SHARED_FIRST)){
        int least=0,greatest=0;ck(cudaDeviceGetStreamPriorityRange(&least,&greatest),"ds41 priorities");
        if(greatest>=0)throw std::runtime_error("FNX_DS41_SHARED_FIRST=1: this card knows no higher priority than a stream has anyway");
        ck(cudaStreamCreateWithPriority(&b.st3,cudaStreamNonBlocking,greatest),"ds41 shared expert's stream");own_stream(b.st3);
    }
    for(auto e:{&b.ev0,&b.ev1,&b.fork,&b.join,&b.behind,&b.side}){ck(cudaEventCreate(e),"ds41 event");own_event(*e);}
    Bump scratch{(char*)lc.scratch,lc.memory.scratch},rings{(char*)lc.rings,lc.memory.rings},pages{(char*)lc.pages,lc.memory.pages};
    const int rows=rt.prompt_rows;
    const auto& draft = rt.plan.draft;
    window_scratch(b, scratch, rows, cp.v1-cp.v0, draft.enabled() && k == draft.tap_card && k != draft.owner,
                   ds41::bulk_bytes(rt.bulk, cp, sp, rt.plan.context));
    ck(cudaMemset(lc.rings,0,lc.memory.rings),"ds41 rings clear");ck(cudaMemset(lc.pages,0,lc.memory.pages),"ds41 pages clear");
    const int tmp_cols=std::max(6144,b.groups*1024);
    q8_twin(b.xq,rows*q8_1_bytes(N),b.tq,b.td);q8_twin(b.tmpq,rows*q8_1_bytes(tmp_cols),b.tmp_tq,b.tmp_td);
    const void* xq=b.xq;const void* tmpq=b.tmpq;own([xq,tmpq]{q8_untwin(xq);q8_untwin(tmpq);});
    ds41::hc_prepare(b.hc_scratch);
    b.err=dalloc<unsigned>(1);b.counter=dalloc<unsigned>(1);if(win.has(ds41::WIN_SMALL_CODE)||win.has(ds41::WIN_SHARE))b.soft=dalloc<float>(size_t(rows)*NEXP);
    b.best_v=dalloc<float>(rows);b.best_i=dalloc<int>(rows);b.am_keys=dalloc<unsigned long long>(rows);
    b.ctl=dalloc<int>(2);b.row_pos=dalloc<int>(rows);b.n_pages=rt.plan.pool/KVP_POS;
    static_assert(KVP_POS==ds41::PAGE_POSITIONS&&ds41_attn::PAGE==256,"a page of positions in whole packed pages");
    std::set<int> sources(sp.rows_from.begin(),sp.rows_from.end());
    for(int l=sp.lo;l<sp.hi;++l)if(rt.plan.model.blocks[l].kv_own)sources.insert(l);
    for(int l:sources){const size_t n=size_t(rt.plan.pool)/rt.plan.model.blocks[l].ratio;b.row_store[l]=pages.take<ds41_attn::Compressed>(n);b.key_store[l]=pages.take<ds41_attn::IndexKey>(n);}
    for(int lane=0;lane<rt.plan.lanes;++lane){
        LaneDev L;L.meta.index=lane;L.pt=dalloc<int>(b.n_pages);L.ctl=dalloc<int>(2);L.gpu=dalloc<DsLane>(1);
        for(int l=sp.lo;l<sp.hi;++l){L.meta.window[l]=rings.take<ds41_attn::Window>(256);
            if(rt.plan.model.blocks[l].kv_own){L.meta.raw_a[l]=rings.take<float>(256*512);if(rt.plan.model.blocks[l].ratio==2)L.meta.raw_g[l]=rings.take<float>(256*512);}
        }
        for(int l:sources){   // null until the lane has the page (ds41_lane_pages): a read past it faults instead of finding another lane's rows
            const size_t np=size_t(rt.plan.context+KVP_POS-1)/KVP_POS*KVP_POS/(size_t(rt.plan.model.blocks[l].ratio)*256);
            L.meta.pages[l]=pages.take<ds41_attn::Compressed*>(np);L.meta.keys[l]=pages.take<ds41_attn::IndexKey*>(np);
            L.rows_host[l]=halloc<ds41_attn::Compressed*>(np);L.keys_host[l]=halloc<ds41_attn::IndexKey*>(np);
        }
        ck(cudaMemcpy(L.gpu,&L.meta,sizeof(DsLane),cudaMemcpyHostToDevice),"ds41 lane meta");b.lanes.push_back(L);
    }
    if(win.has(ds41::WIN_MERGE)){b.all_desc=dalloc<ds41_attn::Row>(size_t(sp.hi-sp.lo)*rows);b.row_counts=dalloc<int>(size_t(2)*rows);}
    const auto turns=[&](ds41::Turns& t,int sets){t.in=dalloc<unsigned long long>(sets*ds41::TURN_PEERS);t.tag=(unsigned*)(b.ctl+1);b.turn_words.push_back({t.in,sets});};
    if(win.has(ds41::WIN_ENGRAM_SHARE)&&sp.ncard>1)for(int l=sp.lo+1;l<sp.hi;++l)if(const int k2=rt.plan.model.blocks[l].engram;k2>=0){   // for the windows that decode: 4.3 MB on a card of four
        const auto& w=weight(b,"blk."+std::to_string(l)+".engram_kv.weight");const int in=w.slice.cols,out=ds41::EG_WIDTH/sp.ncard;
        ds41::EngramTask t;t.layer=l;t.rows=b.ple_rows+k2*in;t.stride=2*in;t.cols=in;t.part=qweight(w);t.part.q+=size_t(k-sp.card0)*out*in;t.part.d+=size_t(k-sp.card0)*out*in/32;
        t.q=dalloc<int8_t>(MAXT*in);t.d=dalloc<float>(MAXT*in/32);t.own=dalloc<float>(size_t(MAXT)*out);
        t.share.card=k-sp.card0;t.share.count=sp.ncard;t.share.err=b.err;t.share.in=dalloc<unsigned long long>(ds41::engram_words(MAXT));
        turns(t.share.turns,1);
        ck(cudaEventCreate(&t.done),"ds41 Engram event");own_event(t.done);b.engram.push_back(t);
    }
    if(win.has(ds41::WIN_ROUTER16)){   // the window's routers from half the bytes, beside the F32 ones that the bulk read and the hints use
        b.router16=dalloc<uint16_t>(size_t(sp.hi-sp.lo)*NEXP*N);auto* lost=dalloc<unsigned>(1);unsigned n=0;
        for(int l=sp.lo;l<sp.hi;++l)ds41::narrow_router(fweight(b,"blk."+std::to_string(l)+".ffn_gate_inp.weight"),size_t(NEXP)*N,b.router16+size_t(l-sp.lo)*NEXP*N,lost,b.st);
        ck(cudaStreamSynchronize(b.st),"ds41 routers");ck(cudaMemcpy(&n,lost,4,cudaMemcpyDeviceToHost),"ds41 routers");
        if(n)throw std::runtime_error("FNX_DS41_ROUTER16=1: "+std::to_string(n)+" of the routers' values are not BF16");
    }
    card_lane(b,b.lanes[0]);
    b.ring.card=k-sp.card0;b.ring.count=sp.ncard;b.ring.err=b.err;b.ring.pitch=rows;
    if(win.has(ds41::WIN_WITNESS_APART)&&sp.ncard>1)b.ring.apart=true,turns(b.ring.turns,2);
    b.ring.in=rings.take<unsigned long long>(ds41::ring_in_words(sp.ncard,rows));b.ring.ag=rings.take<unsigned long long>(ds41::ring_ag_words(rows));
    if(win.has(ds41::WIN_SCORE_SHARE)&&sp.ncard>1){   // 3.1 MB
        auto& q=b.picks;q.card=b.ring.card;q.count=b.ring.count;q.rows=MAXT;q.err=b.err;
        q.in=dalloc<unsigned long long>(ds41_attn::pick_share_words(MAXT));q.local=dalloc<unsigned long long>(ds41_attn::pick_share_local(MAXT));
        turns(q.turns,1);
    }
    if(win.has(ds41::WIN_SHARE)&&sp.ncard>1){   // 2.4 MB
        auto& q=b.share;q.card=b.ring.card;q.count=b.ring.count;q.rows=MAXT;q.in_rows=b.ring.pitch;q.in=b.ring.in;q.err=b.err;q.bar=dalloc<unsigned>(1);
        if(b.ring.apart)q.apart=true,turns(q.turns,ds41::SHARE_WITNESSES);
        q.words=dalloc<unsigned long long>(ds41::share_words(MAXT));q.streams=dalloc<unsigned long long>(ds41::share_stream_words(MAXT));
    }
    auto& ec=b.ec;const int hot=int(lc.experts.size()),cold=rt.compact?0:MAXT*TOPK;
    ec.n_slots=hot+cold;ec.n_pools=1;ec.s0[0]=hot;ec.n[0]=cold;ec.slot_bytes[0]=cp.expert;ec.dn_off[0]=size_t(2)*b.ffs*N/32*17;
    if(cold)ec.pool[0]=scratch.take<char>(cold*cp.expert);
    ec.ep_gu=dalloc<const char*>(NL*NEXP);ec.ep_dn=dalloc<const char*>(NL*NEXP);
    ec.host_gu=dalloc<const char*>(NL*NEXP);ec.host_dn=dalloc<const char*>(NL*NEXP);ec.slot_of=dalloc<int>(NL*NEXP);ec.owner=dalloc<int>(ec.n_slots);ec.ref=dalloc<unsigned char>(ec.n_slots);ec.hand=dalloc<int>(1);ec.lent=dalloc<int>(1);
    std::vector<int> so(NL*NEXP,-1),owner(ec.n_slots,-1);std::vector<const char*> gu=rt.host_gu[k],dn=rt.host_dn[k];
    for(int j=0;j<hot;++j){const auto& e=lc.experts[j];if(e.layer<0)continue;int gidx=e.layer*NEXP+e.expert;so[gidx]=j;owner[j]=gidx;gu[gidx]=(char*)e.gu;dn[gidx]=(char*)e.down;}
    upload(ec.ep_gu,gu);upload(ec.ep_dn,dn);upload((const char**)ec.host_gu,rt.host_gu[k]);upload((const char**)ec.host_dn,rt.host_dn[k]);upload(ec.slot_of,so);upload(ec.owner,owner);
    if(rt.cpu_tier)ds41::pool_attach(b); // ds41 WP6b
    b.cache_list=dalloc<int>(MAXT*TOPK+1);
    rt.fp16.add(fp16_range(b,g));
    std::fprintf(stderr,"ds41 card %d: %d groups, %d FF, %d hot + %d copy slots, scratch %zu MiB left\n",k,b.groups,b.ffs,hot,cold,scratch.left>>20);
}
void ds41_lane_pages(CardBuf& b,int lane,const std::vector<int>& pages,size_t from){
    auto& L=b.lanes.at(size_t(lane));
    if(from>=pages.size())return;
    ck(cudaSetDevice(b.dev),"ds41 pages device");
    for(int l=0;l<NL;++l)if(L.meta.pages[l]){
        const int ratio=b.runtime->plan.model.blocks[l].ratio;const size_t per=size_t(KVP_POS)/(size_t(256)*ratio),lo=from*per,n=pages.size()*per-lo;
        for(size_t j=lo;j<lo+n;++j){const size_t row=packed_row(pages,ratio,j);L.rows_host[l][j]=b.row_store[l]+row;L.keys_host[l][j]=b.key_store[l]+row;}
        ck(cudaMemcpyAsync(L.meta.pages[l]+lo,L.rows_host[l]+lo,n*sizeof(void*),cudaMemcpyHostToDevice,b.st),"ds41 row pages");
        ck(cudaMemcpyAsync(L.meta.keys[l]+lo,L.keys_host[l]+lo,n*sizeof(void*),cudaMemcpyHostToDevice,b.st),"ds41 key pages");
    }
}
void ds41_connect(std::vector<CardBuf*>& b){
    const auto& p=b[0]->runtime->plan.model;
    for(const auto& sp:p.stages){std::vector<int> dev;
        for(int k=sp.card0;k<sp.card0+sp.ncard;++k){ck(cudaSetDevice(b[k]->dev),"ds41 device");dev.push_back(b[k]->dev);
            for(int j=sp.card0;j<sp.card0+sp.ncard;++j)if(j!=k){auto e=cudaDeviceEnablePeerAccess(b[j]->dev,0);if(e!=cudaSuccess&&e!=cudaErrorPeerAccessAlreadyEnabled)ck(e,"ds41 peer enable");cudaGetLastError();}
            int next=sp.card0+(k-sp.card0+1)%sp.ncard;b[k]->ring.next_in=b[next]->ring.in;b[k]->ring.next_ag=b[next]->ring.ag;
            b[k]->ring.mode=b[k]->win.ring;
            for(int j=0;j<sp.ncard;++j){b[k]->ring.peer_in[j]=b[sp.card0+j]->ring.in;b[k]->ring.peer_ag[j]=b[sp.card0+j]->ring.ag;b[k]->ring.turns.peer[j]=b[sp.card0+j]->ring.turns.in;
                auto& q=b[k]->share;const auto& o=b[sp.card0+j]->share;q.peer_in[j]=o.in;q.peer[j]=o.words;q.peer_streams[j]=o.streams;q.turns.peer[j]=o.turns.in;
                b[k]->picks.peer[j]=b[sp.card0+j]->picks.in;b[k]->picks.turns.peer[j]=b[sp.card0+j]->picks.turns.in;
                for(size_t e=0;e<b[k]->engram.size();++e){auto& mine=b[k]->engram[e].share;const auto& o=b[sp.card0+j]->engram.at(e).share;mine.peer[j]=o.in;mine.turns.peer[j]=o.turns.in;}}
        }
        if(sp.ncard>1)for(const auto& s:peer_report(probe_peer_stores(dev),sp.ncard))std::fprintf(stderr,"%s\n",s.c_str());
    }
}
cudaError_t reset_hists(CardBuf& b){
    if (b.draft_state) b.draft_state->reset(b.active.index, b.st);
    for(int l=0;l<NL;++l){
        if(b.active.window[l]){auto e=cudaMemsetAsync(b.active.window[l],0,256*sizeof(ds41_attn::Window),b.st);if(e!=cudaSuccess)return e;}
        if(b.active.raw_a[l]){auto e=cudaMemsetAsync(b.active.raw_a[l],0,256*512*4,b.st);if(e!=cudaSuccess)return e;}
        if(b.active.raw_g[l]){auto e=cudaMemsetAsync(b.active.raw_g[l],0,256*512*4,b.st);if(e!=cudaSuccess)return e;}
    }
    return cudaSuccess;
}
// ds41 WP9d: copy only the newly completed source-20 records. Every receiver
// installs all rows before any indexer/attention consumer can read its pages.
__global__ void pipe_records(char* records,const int* ctl,DsLane* solo,const int*const* lanes,int T,int ratio,bool receive){
    int t=blockIdx.x;if(t>=T)return;
    DsLane* m=lanes?(DsLane*)lanes[2*MAXT+t]:solo;
    int pos=lanes?*lanes[t]:ctl[0]+t;
    if((pos+1)%ratio)return;
    int j=(pos+1)/ratio-1;
    char* v=(char*)(m->pages[20][j/256]+j%256);char* k=(char*)(m->keys[20][j/256]+j%256);
    for(int i=threadIdx.x;i<356;i+=blockDim.x){char* q=i<288?v+i:k+i-288;
        if(receive)*q=records[t*368+i];else records[t*368+i]=*q;
    }
}
PipeRow ds41_pipe_row(CardBuf& b){PipeRow r;r.add(b.res,D*4,D*4);r.add(b.mix,16,ds41::HC_MIX*4);
    r.add(b.blocks,8192,8192);r.add(b.sel,2048,2048);r.add(b.pipe_records,368,368);return r;}
void ds41_layers(std::vector<CardBuf*>& cards,int T,bool batched,size_t table,const std::function<void(int,const float*,int)>& dump,const std::vector<PipeLink>* links,int slot){
    if (T > MAXT && (batched || dump || !links || !cards.at(0)->runtime->cpu_tier))
        throw std::runtime_error("ds41: wide rows require a staged solo pool prompt");
    (void) ds41::prompt_bucket(T, T > MAXT, cards.at(0)->runtime->prompt_rows);
    const auto& p=cards[0]->runtime->plan.model;
    if(links && cards.size()==p.cards.size()){for(const auto& sp:p.stages){
        std::vector<CardBuf*> group(cards.begin()+sp.card0,cards.begin()+sp.card0+sp.ncard);
        ds41_layers(group,T,batched,table,dump,links,slot);
    }return;}
    const auto& sp=p.stages[p.cards[cards[0]->logical].stage];
    const int si=p.cards[cards[0]->logical].stage;
    auto each=[&](auto f){for(auto* b:cards){ck(cudaSetDevice(b->dev),"ds41 device");f(*b);}};
    LayerRows stage_rows;stage_rows.lo=sp.lo;stage_rows.n=sp.hi-sp.lo;
    for(int l=0;l<NL;++l)stage_rows.source[l]=int8_t(p.blocks[l].kv_src);
    // (b.err is not cleared: a card that has flagged an error once has nothing for any later window, ds41_words.cuh)
    each([&](CardBuf& b){
        if(b.win.has(ds41::WIN_MERGE))all_descriptors<<<(stage_rows.n*T+255)/256,256,0,b.st>>>(b.all_desc,b.row_counts,b.ctl,b.current,batched?b.lane_rows[table]:nullptr,stage_rows,b.runtime->prompt_rows,T);
        if(!si)ds41::hc_init(b.R,b.res,b.mix,T,b.st);
        else {if(!links)throw std::runtime_error("ds41: missing stage link");
            pipe_recv(links->at(si-1),slot,ds41_pipe_row(b),T,b.pipe_seq,0,b.err,b.st);
            if(sp.rows_from.empty())return;   // (cut at layer 20: that layer's rows, picks and candidates are all made here)
            pipe_records<<<T,128,0,b.st>>>(b.pipe_records,b.ctl,b.current,batched?b.lane_rows[table]:nullptr,T,p.blocks[20].ratio,true);
            descriptors<<<1,32,0,b.st>>>(b.desc,b.counts,b.ctl,b.current,batched?b.lane_rows[table]:nullptr,sp.lo,20,p.blocks[20].ratio,T);
            if(b.win.has(ds41::WIN_MERGE))ds41_attn::candidate_expand_wide(b.blocks,b.desc,b.entries,b.nblocks,T,b.st);
            else ds41_attn::candidate_expand(b.blocks,b.desc,b.entries,b.nblocks,T,b.st,b.runtime->score_grid);
        }});
    bool pending=false;
    // FNX_DS41_SHARE. An Engram layer gates the streams and the draft reads their mean: those want them whole, and so does whoever takes them after the stage
    const bool together=cards[0]->win.has(ds41::WIN_SHARE)&&sp.ncard>1&&T<=ds41::share_rows(sp.ncard)&&!dump,drafts=std::any_of(cards.begin(),cards.end(),[](const CardBuf* b){return b->draft_seed!=nullptr;});
    const auto apart=[&](int l){return together&&l<sp.hi&&p.blocks[l].engram<0&&!(drafts&&l>=ds41::DS_TARGET0);};
    for(int l=sp.lo;l<sp.hi;++l){
        const LayerShare share{together,apart(l),apart(l+1)};
        each([&](CardBuf& b){layer_attention(b,l,T,batched?b.lane_rows[table]:nullptr,pending,true,share);});
        // Launch every peer's sum before a diagnostic host sync can wait on one.
        each([&](CardBuf& b){layer_route(b,l,T,b.runtime->cpu_tier?ds41::pool_publish(b,l):ds41::Publish{},share);});
        each([&](CardBuf& b){
            const bool cpu=bool(b.runtime->cpu_tier),first=b.runtime->sum_first,parts=b.win.has(ds41::WIN_SUM_PARTS)&&cpu&&first&&b.ring.count>1;   // parts: the cards' sum adds them up itself
            layer_experts(b,l,T,!share.next&&!parts);
            // The cards' own experts need nothing from the CPU: summed first, their exchange passes while it still computes.
            // Then every card adds the CPU's part itself, the same values to the same sum, so the cards stay equal.
            const auto mixing=share.on?due(b,"blk."+std::to_string(l)+".","ffn"):ds41::ShareMixing{};
            const ds41::Combine from{b.part,N,b.gmask,b.shout,N};
            if(share.next){   // each card its columns, the CPU's part too
                ds41::share_sum(b.share,b.bo,T,mixing,b.st,&from);
                if(cpu){const auto own=ds41::share_columns(b.share);ds41::pool_wait(b,l,T,own.first,own.count);}
                return;
            }
            if(cpu&&!first)ds41::pool_wait(b,l,T);
            ds41::stage_sum(b.ring,b.bo,T,(unsigned*)(b.ctl+1),2*l+1,b.st,parts?&from:nullptr);
            if(cpu&&first)ds41::pool_wait(b,l,T);
            if(share.on)ds41::share_mixes(b.share,mixing,T,b.st),ds41::share_streams(b.share,b.res,T,b.st);
        });pending=true;
        if(dump){each([&](CardBuf& b){ds41::hc_boundary(b.res,b.mix,{b.bo,N},{},{},nullptr,b.hc_scratch,b.err,T,p.eps,p.hc_eps,b.st,b.win.has(ds41::WIN_SMALL_CODE));});pending=false;dump(l,cards[0]->res,D);}
    }
    each([&](CardBuf& b){if(b.win.has(ds41::WIN_SHARED_FIRST)){ck(cudaEventRecord(b.side,b.st2),"ds41 side done");ck(cudaStreamWaitEvent(b.st,b.side,0),"ds41 side join");}});   // (a recording ends with all of it joined)
    // ds41 WP11b: all rows, including rejected verify rows, reseed their positions.
    each([&](CardBuf& b){if(b.draft_seed){
        seed_descriptors<<<1,ds41::WIDE_PROMPT,0,b.st>>>(b.draft_rows,b.ctl,b.current,batched?b.lane_rows[table]:nullptr,T);
        b.draft_seed->seed_from_trunk(T, b.draft_taps, b.draft_rows);
    }});
    each([&](CardBuf& b){if(sp.head){ds41::head_collapse(b.res,b.mix,{pending?b.bo:nullptr,N},{fweight(b,"output_norm.weight"),b.hfin,b.xq,b.tq,b.td},b.hc_scratch,b.err,T,p.eps,b.st,b.win.has(ds41::WIN_SMALL_CODE));const auto& c=p.cards[b.logical];window_projection(qweight(weight(b,"output.weight")),c.v1-c.v0,N,b.xq,b.head_logits,c.v1-c.v0,T,b.st);argmax(b.head_logits,c.v1-c.v0,T,c.v0,b.best_v,b.best_i,b.am_keys,b.err,b.st);
        if(b.draft_seed)b.draft_seed->join_seed();}else {
        if(pending)ds41::hc_boundary(b.res,b.mix,{b.bo,N},{},{},nullptr,b.hc_scratch,b.err,T,p.eps,p.hc_eps,b.st,b.win.has(ds41::WIN_SMALL_CODE));
        if(links && si+1<int(p.stages.size())){if(!p.stages[si+1].rows_from.empty())pipe_records<<<T,128,0,b.st>>>(b.pipe_records,b.ctl,b.current,batched?b.lane_rows[table]:nullptr,T,p.blocks[20].ratio,false);
            pipe_send(links->at(si),slot,ds41_pipe_row(b),b.ring.card,T,b.pipe_seq,0,b.pipe_cnt,b.st);}
    }});
}
}
