// The initial prompt path uses ordinary windows. WP10 can replace this without
// changing lane state, packed pages, commits or the stage-local layer loop.
#include "engine_parts.hpp"
#include "env.hpp"
#include "ds41_tier.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_routed_tiles.hpp"
#include "ds41_engram_readers.hpp"
#include "ds41_phase_report.hpp"
#include "ds41_route_report.hpp"
#include "quant_host.hpp"
#include "pipe.cuh"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <cstdio>

namespace fnx {
Engine::Engine(Model& m,int max_ctx,int lanes):m_(m),max_ctx_(max_ctx){
    (void)ring_f32();
    const auto& rt=*m.ds41_rt;
    if (batch_drafts() == BatchDrafts::block && !rt.plan.draft.enabled())
        throw std::runtime_error("FNX_BATCH_DRAFTS=block needs FNX_DSPARK=GGUF");
    if(max_ctx<1||max_ctx>rt.plan.context||lanes<1||lanes>rt.plan.lanes)
        throw std::runtime_error("ds41: Engine context/lanes exceed the loader plan");
    for(const char* key:{"FNX_ARENA","FNX_KV8","FNX_ROPE_SCALE","FNX_ROUTE_COUNT","FNX_ROUTE_TRACE","FNX_PREFETCH_PROBE"})
        if(std::getenv(key))throw std::runtime_error(std::string("ds41: unsupported setting ")+key);
    if(int(m.cards.size())!=NCARD)throw std::runtime_error("ds41: stage card count differs from shared Engine build");
    // Read before any graph: this Engine's captures keep the kernels chosen here.
    const auto fast=env_int("FNX_DS41_ATTN_FAST",0);
    if(fast!=0&&fast!=1)throw std::runtime_error("FNX_DS41_ATTN_FAST: 0 or 1");
    ds41_attn::set_fast(fast!=0);
    const auto mma=env_int("FNX_DS41_ATTN_MMA",0);
    if((mma!=0&&mma!=1)||(mma&&!fast))throw std::runtime_error("FNX_DS41_ATTN_MMA: 0 or 1, with FNX_DS41_ATTN_FAST=1");
    ds41_attn::set_mma(mma!=0);
    const auto top=env_int("FNX_DS41_TOP_FAST",0);
    if(top!=0&&top!=1)throw std::runtime_error("FNX_DS41_TOP_FAST: 0 or 1");
    ds41_attn::set_pick(top!=0);
    const auto dense=env_int("FNX_DS41_DENSE_FAST",0);
    if(dense!=0&&dense!=1)throw std::runtime_error("FNX_DS41_DENSE_FAST: 0 or 1");
    m.ds41_rt->dense_fast=dense!=0;
    const auto sums=env_int("FNX_DS41_SUM_FIRST",0);
    if(sums!=0&&sums!=1)throw std::runtime_error("FNX_DS41_SUM_FIRST: 0 or 1");
    m.ds41_rt->sum_first=sums!=0;
    std::fprintf(stderr,"ds41 engine: ring %d, fast attention %d, experts in planes %d, fast draft %d, fused projections %d, sum first %d\n",
                 ds41::ring_mode_option(),int(fast),int(rt.mx_split),int(ds41::draft_fast_option()),int(dense),int(sums));
    ds41::adapt_reset(*m.ds41_rt);   // before the cards' tables are made
    for(int c=0;c<NCARD;++c){auto* b=new CardBuf;cb_.push_back(b);ds41_buffers(*b,*m.ds41_rt,m.g,c);m.cards[c].ec=b->ec;}
    ds41_connect(cb_);lanes_.emplace_back();
    const int rows=rt.prompt_rows;
    if (rows != MAXT && (!staged() || !rt.cpu_tier))
        throw std::runtime_error("ds41: wide prefill requires a staged CPU pool");
    // ds41 WP9d: scratch is stream ordered; head outputs survive until their ticket commits.
    if(staged()){
        for(int c=0;c<NCARD;++c){auto& b=*cb_[c];ck(cudaSetDevice(b.dev),"ds41 slots");
            b.pipe_seq=dalloc<int>(1);b.pipe_cnt=dalloc<unsigned>(1);b.pipe_records=dalloc<char>(rows*368);
            b.slots.resize(stage_slots());
            for(int k=0;k<stage_slots();++k){auto& o=b.slots[k];o.snap=b.snap;o.hsnap=b.hsnap;
                if(!k){o.hfin=b.hfin;o.head_logits=b.head_logits;o.best_v=b.best_v;o.best_i=b.best_i;o.ev0=b.ev0;o.ev1=b.ev1;}
                else {o.hfin=dalloc<float>(rows*N);o.head_logits=dalloc<float>(size_t(rows)*std::max(1,m.cards[c].v1-m.cards[c].v0));o.best_v=dalloc<float>(rows);o.best_i=dalloc<int>(rows);
                    for(auto e:{&o.ev0,&o.ev1}){ck(cudaEventCreate(e),"ds41 slot event");own_event(*e);}}
            }
        }stages_init();
    }
    if (const auto& d = rt.plan.draft; d.enabled()) {
        auto& owner = *cb_.at(d.owner);
        auto& head = *cb_.at(d.tap_card);
        if (owner.dev != d.owner || !rt.draft_model) throw std::runtime_error("ds41: draft upload disagrees with placement");
        auto source = std::make_shared<ds41::DsBlockSource>(*rt.draft_model, m.g, d, rt.plan.lanes, owner.st, rt.mx_split);
        source->attach_taps(head.dev, head.st);
        if (d.owner == d.tap_card) {
            head.draft_taps = source->taps;
            head.draft_tap = source->tap;
            head.draft_rows = source->seed_rows;
        }
        owner.draft_state = head.draft_seed = source.get();
        block_source_ = std::move(source);
    }
    for(int i=cb_[0]->n_pages;i-->0;)free_pages_.push_back(i);
    for(auto* b:cb_){ck(cudaSetDevice(b->dev),"ds41 device");ck(cudaDeviceSynchronize(),"ds41 init sync");}
}
void Engine::clear_rings(){
    stage_drain();
    for(auto* b:cb_){ck(cudaSetDevice(b->dev),"ds41 device");ck(cudaDeviceSynchronize(),"ds41 clear sync");}
    for(auto* b:cb_){ck(cudaSetDevice(b->dev),"ds41 device");ck(cudaMemset(b->ring.in,0,ds41::ring_in_words(b->ring.count,b->ring.pitch)*8),"ds41 clear reduce");ck(cudaMemset(b->ring.ag,0,ds41::ring_ag_words(b->ring.pitch)*8),"ds41 clear gather");}
}
void Engine::tags_room(unsigned n){if(tag_max_+n+1>=TAG_END){clear_rings();ds41::pool_restart(*m_.ds41_rt);tag_max_=1;}}
void Engine::pf_clear_ring(int){}
void Engine::pf_seq_reset(unsigned){}
void Engine::prefill_alloc(){}
void Engine::arena_reclaim(double){}
void Engine::arena_churn(){
    // Apply residency changes only after every stage has committed its windows.
    ds41::pool_tick(*m_.ds41_rt, admission_prefill_ ? ds41::AdmissionPhase::prefill : ds41::AdmissionPhase::window, stage_busy());
}
std::string Engine::tier_line(bool delta){return ds41::pool_stats(*m_.ds41_rt,delta);}
ds41::PoolPhaseSnapshot Engine::pool_phase_snapshot() const {
    if (in_flight() || !pending_.empty() || !rows_pending_.lanes.empty())
        throw std::runtime_error("ds41 phase timing: uncommitted window at snapshot");
    return ds41::pool_phase_snapshot(*m_.ds41_rt);
}
ds41::RouteSnapshot Engine::frozen_routes() const {
    if (in_flight() || !pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || !m_.ds41_rt)
        throw std::runtime_error("ds41 routes: outstanding work or missing runtime");
    return ds41::pool_route_snapshot(*m_.ds41_rt);
}
std::vector<int> Engine::arena_lent()const{return {};}
std::vector<unsigned long long> Engine::probe_counts()const{return {};}
std::vector<unsigned> Engine::route_counts()const{return {};}
std::vector<unsigned> Engine::route_trace(size_t)const{return {};}
int Engine::lane_block_pages()const{return 0;}
int Engine::add_lane(){
    if(!pending_.empty()||!rows_pending_.lanes.empty()||sync_rows_||stage_busy())throw std::runtime_error("ds41 add_lane: uncommitted window");
    int n=int(lanes_.size());if(n>=m_.ds41_rt->plan.lanes)throw Refused("ds41: all preallocated lanes are in use");
    lanes_.emplace_back();return n;
}
void Engine::ensure_pages(int n){ensure_pages_of(cur_,n);}
void Engine::ensure_pages_of(int lane,int n){
    if(n<0||n>max_ctx_)throw Refused("ds41: context full");
    auto& L=lanes_.at(lane);const int want=(n+KVP_POS-1)/KVP_POS;const size_t had=L.pages.size();
    if(want-int(L.pages.size())>int(free_pages_.size()))throw Refused("ds41: logical page pool full");
    while(int(L.pages.size())<want){L.pages.push_back(free_pages_.back());free_pages_.pop_back();}
    if(L.pages.size()>had)for(auto* b:cb_)ds41_lane_pages(*b,lane,L.pages,had);
}
std::vector<int> Engine::graph_key(const std::vector<int>& lanes)const{return lanes;}
void Engine::enqueue(int T,bool dumps){
    ds41_layers(cb_,T,false,0,dumps?std::function<void(int,const float*,int)>([&](int l,const float* p,int n){dump_dev("residual",l,p,T,n,stage(layer_stage(l)).c0);}):std::function<void(int,const float*,int)>{},staged()?&links_:nullptr,cap_slot_);
}
void Engine::enqueue_batch(const std::vector<int>& lanes){ds41_layers(cb_,int(lanes.size()),true,gtab_,{},staged()?&links_:nullptr,cap_slot_);}
void Engine::enqueue_rows(const std::vector<int>&,const std::vector<int>& counts){int T=0;for(int n:counts)T+=n;ds41_layers(cb_,T,true,gtab_,{},staged()?&links_:nullptr,cap_slot_);}
void Engine::mtp_attach(const Mtp&){throw std::runtime_error("ds41: DSpark attachment is WP11");}
void Engine::mtp_enqueue(int){throw std::runtime_error("ds41: no MTP head");}
bool Engine::ngram_late()const{return false;}
bool Engine::ngram_reads_ahead()const{return false;}
void Engine::ngram_prefetch(const std::vector<int>&)const{}
void Engine::embed_tokens_into(int,int,int,const std::function<int(int)>&){throw std::runtime_error("ds41: no late Engram path");}
void Engine::rows_upload_tokens(CardBuf&,int){throw std::runtime_error("ds41: no late Engram path");}
void Engine::ngram_rows_late(int,int,const std::function<int(int)>&,unsigned){throw std::runtime_error("ds41: no late Engram path");}
void Engine::embed_rows(int p0,int T,const std::function<int(int)>& tok,float* emb,float* ple)const{
    if(const auto* r=m_.ds41_rt->engram_readers.get();r&&r->ahead){   // the token rows too, two pages each
        const Tensor& te=*m_.tok_embd;
        for(int t=0;t<T;++t)if(const int id=tok(p0+t);id>=0&&id<m_.vocab)ds41::read_ahead(te.data+size_t(id)*te.row_bytes(),te.row_bytes());
    }
    for(int t=0;t<T;++t)embed_token(tok(p0+t),p0+t,emb+size_t(t)*N);
    if(!ple)throw std::runtime_error("ds41: Engram rows missing");
    ds41::engram_rows(*m_.ds41_rt,m_.g,p0,T,tok,ple);
}
void Engine::embed_into(int r,int T,int p0,const std::function<int(int)>& tok,const char*){
    if(!h_.ple)h_.ple=halloc<float>(MAXT*2*6144);
    embed_rows(p0,T,tok,h_.R0+size_t(r)*N,h_.ple+size_t(r)*2*6144);
}
void Engine::rows_upload(CardBuf& b,int T){
    ck(cudaMemcpyAsync(b.R,h_.R0,size_t(T)*N*4,cudaMemcpyHostToDevice,b.st),"ds41 embeddings");
    ck(cudaMemcpyAsync(b.ple_rows,h_.ple,size_t(T)*2*6144*4,cudaMemcpyHostToDevice,b.st),"ds41 Engram rows");
}
bool Engine::can_pair_prompt() const {
    const auto& rt = m_.ds41_rt;
    return rt && rt->prompt_pipeline && rt->prompt_rows == ds41::WIDE_PROMPT && rt->cpu_tier &&
           !on_prefill_chunk && !on_prefill_submitted && !dump;
}

void Engine::prefill(const std::vector<int>& tokens,int after){
    if(mtp_)throw std::runtime_error("ds41: no MTP prompt path");
    (void)after;
    if(!pending_.empty()||!rows_pending_.lanes.empty()||sync_rows_||stage_busy())throw std::runtime_error("ds41 prefill: uncommitted window");
    if(pos_+int(tokens.size())>max_ctx_)throw Refused("ds41 prefill: context full");
    struct PrefillPhase {
        bool& active;
        bool previous = active;
        ~PrefillPhase() { active = previous; }
    } phase{admission_prefill_};
    admission_prefill_ = true;
    const int width=m_.ds41_rt->prompt_rows;
    const auto& rt=*m_.ds41_rt;
    const int chain=ds41::chained_windows(rt.prompt_pipeline, bool(on_prefill_chunk),
                                          bool(on_prefill_submitted), bool(dump), tokens.size(), width);
    if (chain) {
        if (!rt.cpu_tier || !sched_ || sched_->stages()!=2 || sched_->slots()<2 || stage_busy())
            throw std::runtime_error("ds41: invalid prompt pipeline configuration");
        // Refuse insufficient pages and clear any nearly exhausted tag space
        // before launch. A full commit advances host history without rollback
        // copies. Each stage sees this lane's writes in stream order.
        ensure_pages(pos_+int(tokens.size()));
        tags_room(unsigned(chain)+3u);
        auto launch = [&](int n) {
            const auto start=tokens.begin()+n*width;
            const StageKind kind=n?SW_PROMPT_NEXT:(width==ds41::WIDE_PROMPT?SW_PROMPT32:SW_VERIFY);
            return stage_launch(kind, {}, {}, std::vector<int>(start,start+width)).id;
        };
        auto submit = [&](Ticket t) {
            for(const auto& p:sched_->due(t)) stage_part(stage_win(p.first),p.second);
        };
        auto settle = [&](Ticket t) {
            auto& w=stage_win(t);
            if (w.kind!=SW_VERIFY || w.ctl[0]!=pos_ || w.tokens.size()!=size_t(width))
                throw std::runtime_error("ds41: prompt pipeline out of order");
            stage_finish(w);
            commit(width);
        };
        try {
            ds41::prompt_chain(chain,launch,submit,settle);
        } catch(const Refused& e) {
            throw std::runtime_error(std::string("ds41: prompt pipeline failed: ")+e.what());
        }
        if (stage_busy() || !pending_.empty()) throw std::runtime_error("ds41: unfinished prompt pipeline");
        std::fprintf(stderr,"ds41 prompt pipeline: full_windows=%d width=%d successors=%d tail=%zu\n",
                     chain,width,chain-1,tokens.size()-size_t(chain)*width);
    }
    for(size_t i=size_t(chain)*width;i<tokens.size();){
        const size_t end=i+ds41::prompt_chunk(tokens.size()-i,width);
        const std::vector<int> chunk(tokens.begin()+i,tokens.begin()+end);
        if (chunk.size() == ds41::WIDE_PROMPT) {
            stage_finish(stage_launch(SW_PROMPT32, {}, {}, chunk));
            commit(ds41::WIDE_PROMPT);
        } else if (!on_prefill_submitted) {
            window(chunk);
        } else {
            if (!staged() || !on_prefill_chunk) throw std::runtime_error("ds41 overlap: missing stages or chunk callback");
            // This is window(chunk) split at the first-stage submission. Keep
            // SW_VERIFY and the ordinary prefix history and graph keys intact.
            auto& prompt = stage_launch(SW_VERIFY, {}, {}, chunk);
            try {
                on_prefill_submitted(int(chunk.size()));
                stage_finish(prompt);
                commit(int(chunk.size()));
            } catch (const Refused& ex) {
                // After launch neither ticket can be abandoned as a recoverable read error.
                throw std::runtime_error(std::string("ds41 overlap: in-flight refusal: ") + ex.what());
            }
        }
        i=end;
        if(on_prefill_chunk)on_prefill_chunk(int(end));
        if (on_prefill_submitted && stage_busy()) throw std::runtime_error("ds41 overlap: chunk left a ticket outstanding");
    }
}
std::vector<std::pair<char*,size_t>> state_pieces(CardBuf& b,const CardW&,bool mtp,int pos,bool kv,unsigned,const std::vector<int>& pages){
    if(mtp)throw std::runtime_error("ds41: no MTP state");
    ck(cudaSetDevice(b.dev),"ds41 state device");
    std::vector<std::pair<char*,size_t>> out;const auto& p=b.runtime->plan.model;
    for(int l=0;l<NL;++l){
        if(b.active.window[l])out.emplace_back((char*)b.active.window[l],256*sizeof(ds41_attn::Window));
        if(b.active.raw_a[l])out.emplace_back((char*)b.active.raw_a[l],256*512*4);
        if(b.active.raw_g[l])out.emplace_back((char*)b.active.raw_g[l],256*512*4);
        if(kv&&b.active.pages[l]){
            const int ratio=p.blocks[l].ratio;const size_t np=size_t(pos+ratio*256-1)/(size_t(ratio)*256);
            for(size_t j=0;j<np;++j){const size_t at=packed_row(pages,ratio,j);
                out.emplace_back((char*)(b.row_store[l]+at),256*sizeof(ds41_attn::Compressed));out.emplace_back((char*)(b.key_store[l]+at),256*sizeof(ds41_attn::IndexKey));
            }
        }
    }
    // Rings belong to the owner's state pieces, so the existing checkpoint and parked-lane copy runs on their device.
    if (b.draft_state) out.push_back(b.draft_state->lane_state(b.active.index));
    return out;
}
}

namespace fnx::ds41 {
int prefix_run(const std::string& model,const std::vector<int>& tokens,const std::string& prefix,int hi){
    if(hi<1||hi>NL)throw std::runtime_error("ds41 prefix: HI must be in 1..40");
    if(tokens.empty()||tokens.size()>256)throw std::runtime_error("ds41 prefix: prompt must hold 1..256 tokens");
    Gguf g(split_shards_present(routed_model_path(model, false)));auto rt=make_runtime(g,hi);
    std::vector<CardBuf*> cards;
    struct Cleanup {std::vector<CardBuf*>& c;~Cleanup(){for(auto* b:c){cudaSetDevice(b->dev);cudaDeviceSynchronize();}auto o=take_owned();for(auto i=o.rbegin();i!=o.rend();++i)(*i)();for(auto* b:c)delete b;}} cleanup{cards};
    for(int k=0;k<int(rt->plan.model.cards.size());++k){auto* b=new CardBuf;cards.push_back(b);ds41_buffers(*b,*rt,g,k);
        if(rt->plan.model.stages.size()>1){b->pipe_seq=dalloc<int>(1);b->pipe_cnt=dalloc<unsigned>(1);b->pipe_records=dalloc<char>(MAXT*368);}
        ds41_lane_pages(*b,0,{0},0);
    }ds41_connect(cards);
    std::vector<PipeLink> links;
    if(rt->plan.model.stages.size()>1)links.push_back(pipe_link_alloc(1,MAXT,PIPE_ROW_BYTES,1,[](void* p){own_pinned(p);}));
    const auto& te=g.t("token_embd.weight");
    for(size_t start=0;start<tokens.size();start+=MAXT){pool_tick(*rt);int T=int(std::min<size_t>(MAXT,tokens.size()-start));std::vector<float> emb(size_t(T)*N),eg(size_t(T)*2*6144);
        for(int t=0;t<T;++t){int id=tokens[start+t];if(id<0||id>=VOCAB)throw std::runtime_error("ds41 prefix: invalid token");Tensor row=te;row.ne[1]=row.ne[2]=row.ne[3]=1;row.data=te.data+size_t(id)*te.row_bytes();row.nbytes=row.row_bytes();auto x=dequant(row);std::copy(x.begin(),x.end(),emb.begin()+size_t(t)*N);}
        engram_rows(*rt,g,int(start),T,[&](int p){return tokens.at(p);},eg.data());int ctl[2]={int(start),int(start/MAXT+2)};
        for(auto* b:cards){ck(cudaSetDevice(b->dev),"prefix device");ck(cudaMemcpyAsync(b->R,emb.data(),emb.size()*4,cudaMemcpyHostToDevice,b->st),"prefix embeddings");ck(cudaMemcpyAsync(b->ple_rows,eg.data(),eg.size()*4,cudaMemcpyHostToDevice,b->st),"prefix Engram");ck(cudaMemcpyAsync(b->ctl,ctl,8,cudaMemcpyHostToDevice,b->st),"prefix ctl");if(b->pipe_seq)ck(cudaMemcpyAsync(b->pipe_seq,ctl+1,4,cudaMemcpyHostToDevice,b->st),"prefix seq");}
        ds41_layers(cards,T,false,0,[&](int l,const float* p,int width){
            // Every peer's write has been enqueued before waiting on the lead.
            auto* lead=cards[rt->plan.model.stages.size()>1 && l>=rt->plan.model.stages[1].lo?1:0];
            ck(cudaSetDevice(lead->dev),"prefix dump device");ck(cudaStreamSynchronize(lead->st),"prefix dump sync");std::vector<float> v(size_t(T)*width);ck(cudaMemcpy(v.data(),p,v.size()*4,cudaMemcpyDeviceToHost),"prefix dump");
            for(int t=0;t<T;++t){std::ofstream f(prefix+"-l"+std::to_string(l)+"-p"+std::to_string(start+t)+".bin",std::ios::binary);uint32_t len=8,nd=2;int64_t shape[2]={N,HC};f.write((char*)&len,4);f.write("residual",8);f.write((char*)&nd,4);f.write((char*)shape,16);f.write((char*)(v.data()+size_t(t)*width),width*4);if(!f)throw std::runtime_error("prefix dump write failed");}
        },links.empty()?nullptr:&links);
        for(auto* b:cards){ck(cudaSetDevice(b->dev),"prefix device");ck(cudaStreamSynchronize(b->st),"prefix sync");unsigned e=0;ck(cudaMemcpy(&e,b->err,4,cudaMemcpyDeviceToHost),"prefix error");if(const char* s=window_error(e,false))throw std::runtime_error(s);}
    }
    if(rt->cpu_tier)std::fprintf(stderr,"%s\n",pool_stats(*rt,false).c_str());
    for(auto* b:cards){
        if(rt->cpu_tier)continue;
        if(rt->mode==Backing::RING){const auto s=stage_stats(*rt,b->logical);
            std::printf("ds41 prefix card %d: %llu cold expert slices copied (ring: %llu read from the mapping, %llu still in the slab; %llu experts' file pages dropped)\n",b->logical,s.listed,s.staged,s.reused,s.dropped);}
        else std::printf("ds41 prefix card %d: %zu cold expert slices copied\n",b->logical,b->diagnostic_copies);
    }
    {std::ifstream st("/proc/self/status");std::string line;while(std::getline(st,line))if(line.rfind("VmHWM:",0)==0||line.rfind("VmRSS:",0)==0)std::printf("ds41 prefix %s\n",line.c_str());}
    const char* mode=rt->mode==Backing::RING?"ring":rt->mode==Backing::FULL?"full":"sync";
    std::printf("ds41 prefix [0,%d): %zu tokens, %zu physical cards, %zu stages, cold=%s backing=%s PASS (comparison is separate)\n",hi,tokens.size(),cards.size(),rt->plan.model.stages.size(),rt->cpu_tier?"pool":"copy",mode);return 0;
}
}
