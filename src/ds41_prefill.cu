// The initial prompt path uses ordinary windows. WP10 can replace this without
// changing lane state, packed pages, commits or the stage-local layer loop.
#include "engine_parts.hpp"
#include "env.hpp"
#include "ds41_tier.hpp"
#include "ds41_tries.hpp"
#include "ds41_sets.hpp"
#include "ds41_bulk.hpp"
#include "ds41_bulk_lane.hpp"
#include "ds41_host_cpus.hpp"
#include "ds41_prompt_pipeline.hpp"
#include "ds41_routed_tiles.hpp"
#include "ds41_engram_readers.hpp"
#include "ds41_phase_report.hpp"
#include "ds41_route_report.hpp"
#include "quant_host.hpp"
#include "pipe.cuh"
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <cstdio>
#include <mutex>
#include <thread>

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
    const auto mma=env_int("FNX_DS41_ATTN_MMA",0);
    if((mma!=0&&mma!=1)||(mma&&!fast))throw std::runtime_error("FNX_DS41_ATTN_MMA: 0 or 1, with FNX_DS41_ATTN_FAST=1");
    const auto top=env_int("FNX_DS41_TOP_FAST",0);
    if(top!=0&&top!=1)throw std::runtime_error("FNX_DS41_TOP_FAST: 0 or 1");
    const auto dense=env_int("FNX_DS41_DENSE_FAST",0);
    if(dense!=0&&dense!=1)throw std::runtime_error("FNX_DS41_DENSE_FAST: 0 or 1");
    const auto sums=env_int("FNX_DS41_SUM_FIRST",0);
    if(sums!=0&&sums!=1)throw std::runtime_error("FNX_DS41_SUM_FIRST: 0 or 1");
    const auto bulk=ds41::bulk_option(true,rt.compact);
    if(bulk.rows>rt.bulk.rows)throw std::runtime_error("FNX_DS41_BULK_ROWS: more than the Model was loaded with");
    {   // Every prerequisite as this Engine really has it. Up to here nothing has been written that another Engine uses, neither the process's settings nor the Model's: one that is refused leaves the other as it was
        const unsigned tries=ds41::tries_option();
        const int tile_rows=ds41::tile_rows_option();
        const auto has=ds41::stands(rt.mx_split,bulk.rows);
        ds41::settings_fit(tries,tile_rows,has);
        tries_held_=ds41::hold_tries({tries,tile_rows,fast!=0,mma!=0,top!=0});
        std::fprintf(stderr,"%s\n",ds41::settings_told(tries,tile_rows,has).c_str());
    }
    ds41_attn::set_fast(fast!=0),ds41_attn::set_mma(mma!=0),ds41_attn::set_pick(top!=0);
    m.ds41_rt->dense_fast=dense!=0,m.ds41_rt->sum_first=sums!=0,m.ds41_rt->bulk_now=bulk;
    std::fprintf(stderr,"ds41 engine: ring %d, fast attention %d, experts in planes %d, fast draft %d, fused projections %d, sum first %d\n",
                 ds41::ring_mode_option(),int(fast),int(rt.mx_split),int(ds41::draft_fast_option()),int(dense),int(sums));
    graphs_by_rows_=staged()&&ds41::graph_by_rows_option(stage_slots());
    graph_limit_=int(env_int("FNX_DS41_GRAPH_LIMIT",-1));
    const auto tags=env_int("FNX_DS41_RING_TAGS",TAG_END);
    if(tags<64||tags>TAG_END)throw std::runtime_error("FNX_DS41_RING_TAGS: 64 to "+std::to_string(TAG_END));
    tag_end_=unsigned(tags);
    const auto fetched=env_int("FNX_DS41_FETCH",0);
    if(fetched!=0&&fetched!=1)throw std::runtime_error("FNX_DS41_FETCH: 0 or 1");
    fetch_=fetched==1;
    const auto next=env_int("FNX_DS41_NEXT_FIRST",0);
    if(next!=0&&next!=1)throw std::runtime_error("FNX_DS41_NEXT_FIRST: 0 or 1");
    next_first_=next==1;
    ds41::host_cpus();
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
        if (ds41::draft_cards_option()) {
            if (!d.part) throw std::runtime_error("FNX_DS41_DRAFT_CARDS=1 has to be set when the model is loaded, too: the stage's other cards keep room for it");
            const Stage& sd = stage(stage_of(d.owner));
            const auto card = [&](int c) {
                auto& b = *cb_[(size_t) c];
                return ds41::DsBlockSource::Card{b.dev, b.st, qweight(weight(b, "output.weight")), m.cards[c].v0, m.cards[c].v1};
            };
            std::vector<ds41::DsBlockSource::Card> others;
            for (int c = sd.c0; c < sd.c0 + sd.nc; ++c)
                if (c != d.owner) others.push_back(card(c));
            const auto table = [&](const char* name) {
                const auto& t = rt.draft_model->t(name);
                if (t.type != T_BF16 || t.ne[0] != ds41::DS_MARKOV || t.ne[1] != ds41::VOCAB) throw std::runtime_error(std::string("FNX_DS41_DRAFT_CARDS: ") + name + " is not BF16 [129280][256]");
                return reinterpret_cast<const uint16_t*>(t.data);
            };
            source->attach_cards(card(d.owner), others, table("markov_w1.weight"), table("markov_w2.weight"));
            if (ds41::draft_heads_option() == 2) source->attach_help();
            if (d.split() != (ds41::draft_experts_option()[ds41::MEET_CARDS] != 0)) throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS has to be the same as when the model was loaded: the cards keep room for it");
            if (d.split()) {
                std::vector<ds41::StageRing> rings;   // (of the stage's sums, whose turns the draft's follow: ds41_draft_cards.hpp)
                for (int c = sd.c0; c < sd.c0 + sd.nc; ++c) rings.push_back(cb_[(size_t) c]->ring);
                source->attach_split(rings, *rt.draft_model, m.g);
                for (int c = 1; c < sd.nc; ++c)
                    if (source->rings_on(c)) cb_[(size_t) (sd.c0 + c)]->draft_state = source.get(), cb_[(size_t) (sd.c0 + c)]->draft_card = c;
            }
        }
        else if (d.split() || ds41::draft_experts_option()[ds41::MEET_CARDS]) throw std::runtime_error("FNX_DS41_DRAFT_EXPERTS needs FNX_DS41_DRAFT_CARDS=1: it is the stage's cards that take them");
        else if (ds41::draft_heads_option()) throw std::runtime_error("FNX_DS41_DRAFT_HEADS needs FNX_DS41_DRAFT_CARDS=1: it is the stage's other cards that take the heads");
        source->exclusive([this, s = stage_of(d.owner)] { return bulk_gate(s); });
        owner.draft_state = head.draft_seed = source.get();
        block_source_ = std::move(source);
    }
    for(int i=cb_[0]->n_pages;i-->0;)free_pages_.push_back(i);
    if(rt.bulk_now.rows)bulk_=std::make_shared<ds41::Bulk>(*m.ds41_rt,rt.bulk_now,cb_);
    read_line_=ds41::read_line_option(bulk_&&rt.bulk_now.beside);
    if(read_line_.how)bulk_->line(2,read_line_.together());
    const auto busy=env_int("FNX_DS41_BUSY",0);
    if(busy!=0&&busy!=1)throw std::runtime_error("FNX_DS41_BUSY: 0 or 1");
    if(busy){
        if(nstages()!=2||!rt.cpu_tier)throw std::runtime_error("FNX_DS41_BUSY=1 needs two stages and the CPU pool");
        busy_=std::make_shared<ds41::BusyClock>();
        for(int s=0;s<2;++s){ck(cudaSetDevice(cb_[size_t(stage(s).c0)]->dev),"ds41 device");ck(cudaEventCreate(&busy_->mark[s]),"ds41 busy mark");own_event(busy_->mark[s]);}
        if(bulk_)bulk_->busy=busy_.get();
        busy_start();
    }
    if(staged())stage_capture_rows();
    for(auto* b:cb_){ck(cudaSetDevice(b->dev),"ds41 device");ck(cudaDeviceSynchronize(),"ds41 init sync");}
}
// Where a lab has the tags begin again (FNX_DS41_RING_TAGS): is an old turn left in anything that this card's kernels are given? Asked of those, not of the list that was cleared
static void turns_gone(const CardBuf& b){
    const auto look=[](const ds41::Turns& t,int sets,const char* whose){
        if(!t.in)return;
        std::vector<unsigned long long> words(size_t(sets)*ds41::TURN_PEERS);
        ck(cudaMemcpy(words.data(),t.in,words.size()*8,cudaMemcpyDeviceToHost),"ds41 turns");
        for(const auto w:words)if(w)throw std::runtime_error(std::string("ds41: an old turn of ")+whose+" is left where the tags begin again");
    };
    look(b.ring.turns,2,"the ring");look(b.share.turns,ds41::SHARE_WITNESSES,"the shared boundaries");look(b.picks.turns,1,"the picks");for(const auto& t:b.engram)look(t.share.turns,1,"the Engram rows");
}
void Engine::clear_rings(){
    stage_drain();
    for(auto* b:cb_){ck(cudaSetDevice(b->dev),"ds41 device");ck(cudaDeviceSynchronize(),"ds41 clear sync");}
    for(auto* b:cb_){
        ck(cudaSetDevice(b->dev),"ds41 device");ds41::ring_clear(b->ring);
        for(const auto& [words,sets]:b->turn_words)if(words!=b->ring.turns.in){ds41::Turns t;t.in=words;ds41::turns_clear(t,sets);}   // (they say the tag, too; ring_clear has seen to its own)
        if(tag_end_!=TAG_END)turns_gone(*b);
    }
}
void Engine::tags_room(unsigned n){if(tag_max_+n+1>=tag_end_){clear_rings();ds41::pool_restart(*m_.ds41_rt);tag_max_=1;++ring_restarts;}}
void Engine::pf_clear_ring(int){}
void Engine::pf_seq_reset(unsigned){}
void Engine::prefill_alloc(){}
void Engine::arena_reclaim(double){}
void Engine::arena_churn(){
    fault_check();   // (what a failed window picked is no reason to move an expert, whoever asks)
    // Apply residency changes only after every stage has committed its windows.
    ds41::pool_tick(*m_.ds41_rt, admission_prefill_ ? ds41::AdmissionPhase::prefill : ds41::AdmissionPhase::window, stage_busy());
}
std::string Engine::tier_line(bool delta){return ds41::pool_stats(*m_.ds41_rt,delta);}
std::array<uint64_t, 3> Engine::experts_moved() const { return ds41::adapt_moves(*m_.ds41_rt); }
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
std::vector<int> Engine::graph_key(const std::vector<int>& lanes)const{return ds41::window_graph_key(lanes,cb_[0]->win);}
std::vector<int> Engine::rows_key(int slot)const{return ds41::rows_graph_key(slot,cb_[0]->win);}
void Engine::enqueue(int T,bool dumps){
    ds41_layers(cb_,T,false,0,dumps?std::function<void(int,const float*,int)>([&](int l,const float* p,int n){dump_dev("residual",l,p,T,n,stage(layer_stage(l)).c0);}):std::function<void(int,const float*,int)>{},staged()?&links_:nullptr,cap_slot_);
}
void Engine::enqueue_batch(const std::vector<int>& lanes){ds41_layers(cb_,int(lanes.size()),true,gtab_,{},staged()?&links_:nullptr,cap_slot_);}
void Engine::enqueue_rows(const std::vector<int>&,const std::vector<int>& counts){int T=0;for(int n:counts)T+=n;ds41_layers(cb_,T,true,gtab_,{},staged()?&links_:nullptr,cap_slot_);}
void Engine::mtp_attach(const Mtp&){throw std::runtime_error("ds41: DSpark attachment is WP11");}
void Engine::mtp_enqueue(int){throw std::runtime_error("ds41: no MTP head");}
int Engine::pf_pass()const{return 1;}   // (the size of a link between two processes, which ds41 has not: pipe.hpp)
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

bool Engine::reads_in_bulk() const { return bulk_ != nullptr; }
int Engine::bulk_beside_from() const { return m_.ds41_rt->bulk_now.beside_from; }
bool Engine::bulk_reading() const { return bulk_ && bulk_->reading(); }
Engine::VramLeft Engine::vram_left() const { return {free_vram_mib(), device_allocations + captures_solo + captures_batched + captures_draft}; }
std::unique_lock<std::mutex> Engine::bulk_gate(int stage) const { return bulk_ ? std::unique_lock<std::mutex>(bulk_->gate(stage)) : std::unique_lock<std::mutex>{}; }
int Engine::prompt_segment(size_t left) const {
    return can_pair_prompt() ? ds41::segment_rows(left, bulk_ ? m_.ds41_rt->bulk_now.least : 0, read_to() != 0) : 0;
}

// The chunks of a long prompt, each through every layer it has to go through at once.
int Engine::prompt_bulk(const std::vector<int>& tokens) {
    auto& rt = *m_.ds41_rt;
    ds41::Bulk::Read r;
    auto o = rt.bulk_now;
    if (bulk_most) o.rows = std::min(o.rows, bulk_most);
    r.chunks = ds41::bulk_chunks(tokens.size(), o);
    if (r.chunks.empty()) return 0;
    // (a read in bulk has both stages to itself. The server sees to that; should one get here all the same, its request is refused with nothing of the lane changed, and the others go on)
    if (!in_line_.empty()) throw Refused("ds41 bulk: " + std::to_string(tokens.size()) + " tokens to read in bulk while prompts are in line");
    if (nstages() != 2 || !rt.cpu_tier || stage_busy()) throw std::runtime_error("ds41 bulk: two idle stages and the CPU pool");
    const auto held = history_;   // (beside the read other lanes become the current one)
    const auto token = [&](int q) { return q < int(held.size()) ? held[size_t(q)] : tokens[size_t(q) - held.size()]; };
    r.pos0 = pos_;
    r.embed = [&](int row0, int n, float* emb) {
        for (int t = 0; t < n; ++t) embed_token(token(r.pos0 + row0 + t), r.pos0 + row0 + t, emb + size_t(t) * N);
    };
    r.engram = [&](int row0, int n, int table, float* ple) { ds41::engram_table(rt, m_.g, table, r.pos0 + row0, n, token, ple); };
    r.go_on = bulk_go_on;
    r.through = bulk_through;
    bulk_->lane = cur_;
    const int rows = bulk_on_lane(tokens, r.chunks[0].whole, o.beside ? bulk_beside : nullptr, [&](const std::function<bool()>& beside) {
        r.beside = beside;
        return bulk_->read(r);
    });
    if (bulk_->beside_failed) std::rethrow_exception(std::exchange(bulk_->beside_failed, nullptr));
    ds41::adapt_read(rt, bulk_->picks().data());   // what the prompt asked for, its answer will
    return rows;
}

int Engine::line_least() const { return std::max(2, m_.ds41_rt->bulk_now.least); }
int Engine::line_most() const { return m_.ds41_rt->bulk_now.rows; }
long Engine::line_post(const std::vector<int>& tokens, std::function<bool()> unwanted) {
    const auto& rt = *m_.ds41_rt;
    const int n = int(tokens.size()), pos0 = pos_;
    if (!bulk_ || !read_line_.how) throw std::logic_error("ds41 read line: FNX_DS41_READ_LINE is off");
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy()) throw std::runtime_error("ds41 read line: uncommitted window");
    if (n < line_least() || n > line_most()) throw std::logic_error("ds41 read line: " + std::to_string(n) + " tokens are not one piece");
    // (whose picture a token is goes by the current lane)
    if (std::any_of(tokens.begin(), tokens.end(), [](int t) { return t >= IMAGE_TOK; })) throw std::logic_error("ds41 read line: text only");
    if (read_to()) refuse_half_read(cur_, "ds41 read line");
    if (pos0 + n > max_ctx_) throw Refused("ds41 read line: context full");
    ensure_pages(ds41::read_room(pos0, size_t(n), max_ctx_));
    auto all = std::make_shared<std::vector<int>>();   // (another lane may be the current one by the time they are looked up)
    all->reserve(history_.size() + tokens.size());
    all->assign(history_.begin(), history_.end());
    all->insert(all->end(), tokens.begin(), tokens.end());
    ds41::Bulk::Prompt p;
    p.lane = cur_, p.pos0 = pos0, p.unwanted = std::move(unwanted);
    p.chunk = {n, 0, rt.bulk_now.skip != 1};
    p.embed = [this, all, pos0, n](float* emb) {
        for (int t = 0; t < n; ++t) embed_token((*all)[size_t(pos0 + t)], pos0 + t, emb + size_t(t) * N);
    };
    p.engram = [this, all, pos0, n](int table, float* ple) { ds41::engram_table(*m_.ds41_rt, m_.g, table, pos0, n, [&](int q) { return (*all)[size_t(q)]; }, ple); };
    return line_lend(tokens, p.chunk.whole, [&] { return bulk_->post(p); });
}
bool Engine::line_drop(long id) {
    if (!bulk_->drop(id)) return false;
    line_return(id);
    return true;
}
void Engine::line_book(long id) {
    if (!pending_.empty() || !rows_pending_.lanes.empty() || sync_rows_ || stage_busy()) throw std::runtime_error("ds41 read line: uncommitted window");
    bulk_->collect(id);
    line_settle(id);
    ds41::adapt_read(*m_.ds41_rt, bulk_->picks().data());
}
ds41::LineLook Engine::line_look() const { return bulk_->in_line().look(); }
void Engine::line_wait(uint64_t seen, double ms) { bulk_->in_line().wait(seen, ms); }
void Engine::line_poke() { bulk_->in_line().poke(); }
void Engine::line_hold(bool on) { bulk_->hold(on); }

void Engine::bulk_settings() {
    auto& rt = *m_.ds41_rt;
    if (!bulk_) throw std::runtime_error("ds41 bulk: an Engine without FNX_DS41_BULK_ROWS");
    auto o = ds41::bulk_option(true, rt.compact);
    if (!o.rows || o.rows > rt.bulk_now.rows) throw std::runtime_error("ds41 bulk: more rows than the Engine has room for");
    o.at_once = rt.bulk_now.at_once;
    // A lab's arm changes these under a loaded Engine: what its settings stand on is asked once more, of the windows and the attention that it was made with, before anything changes
    auto has = ds41::stands(rt.mx_split, o.rows);
    has.fast = ds41_attn::fast(), has.win = cb_.at(0)->win;
    ds41::settings_fit(ds41::tries_on.load(), ds41::tile_from.load(), has);
    rt.bulk_now = o;
    bulk_->settings(o);
}
void Engine::hold_experts(bool on) { ds41::adapt_hold(*m_.ds41_rt, on); }

// A card's copy of a lane: its rings and compressed rows as they lie there.
struct Engine::LaneCopy {
    std::vector<ds41_attn::Window> window[NL];
    std::vector<ds41_attn::Compressed> rows[NL];
    std::vector<ds41_attn::IndexKey> keys[NL];
    std::vector<ds41_attn::Window> draft;   // the drafter's rows of the lane, on its card
};
// Of the current lane, with `rows` positions, from every card.
std::vector<Engine::LaneCopy> Engine::lane_copy(size_t rows) const {
    const auto& blocks = m_.ds41_rt->plan.model.blocks;
    const auto& pages = lanes_.at(size_t(cur_)).pages;
    std::vector<LaneCopy> out(cb_.size());
    for (size_t c = 0; c < cb_.size(); ++c) {
        const auto& a = cb_[c]->active;
        ck(cudaSetDevice(cb_[c]->dev), "ds41 compare device");
        ck(cudaDeviceSynchronize(), "ds41 compare sync");
        const auto get = [&](auto& to, const auto* from, size_t n) { to.resize(n); ck(cudaMemcpy(to.data(), from, n * sizeof(to[0]), cudaMemcpyDeviceToHost), "ds41 compare"); };
        if (const auto* d = cb_[c]->draft_state) {
            const auto [p, bytes] = d->lane_state(cur_, cb_[c]->draft_card);
            get(out[c].draft, reinterpret_cast<const ds41_attn::Window*>(p), bytes / sizeof(ds41_attn::Window));
        }
        for (int l = 0; l < NL; ++l) {
            if (a.window[l]) get(out[c].window[l], a.window[l], 256);
            if (!a.pages[l]) continue;
            const int ratio = blocks[size_t(l)].ratio;
            const size_t n = rows / size_t(ratio);
            std::vector<ds41_attn::Compressed> v;
            std::vector<ds41_attn::IndexKey> k;
            for (size_t j = 0; j * 256 < n; ++j) {
                const size_t at = packed_row(pages, ratio, j), m = std::min<size_t>(256, n - j * 256);
                get(v, cb_[c]->row_store[l] + at, m), get(k, cb_[c]->key_store[l] + at, m);
                out[c].rows[l].insert(out[c].rows[l].end(), v.begin(), v.end()), out[c].keys[l].insert(out[c].keys[l].end(), k.begin(), k.end());
            }
        }
    }
    // FNX_DS41_DRAFT_HEADS=4: a place that writes one card's rings alone would show as fewer drafts kept, and as nothing else
    const LaneCopy* first = nullptr;
    for (size_t c = 0; c < out.size(); ++c) {
        if (out[c].draft.empty()) continue;
        if (first && (first->draft.size() != out[c].draft.size() || std::memcmp(first->draft.data(), out[c].draft.data(), out[c].draft.size() * sizeof(ds41_attn::Window))))
            throw std::runtime_error("ds41 compare: the drafter's rings on card " + std::to_string(c) + " are not those of its first card");
        if (!first) first = &out[c];
    }
    return out;
}

int Engine::draft_rings_level(int lane, bool spoil) const {
    std::vector<const CardBuf*> with;
    for (const auto* c : cb_) if (c->draft_state) with.push_back(c);
    std::vector<char> first, other;
    std::string wrong;
    int was = 0;
    ck(cudaGetDevice(&was), "ds41 rings device");
    for (size_t i = 0; i < with.size(); ++i) {
        const auto [p, bytes] = with[i]->draft_state->lane_state(lane, with[i]->draft_card);
        ck(cudaSetDevice(with[i]->dev), "ds41 rings device"), ck(cudaDeviceSynchronize(), "ds41 rings sync");
        const auto turn = [&, at = p + bytes / 2] {
            char b = 0;
            ck(cudaMemcpy(&b, at, 1, cudaMemcpyDeviceToHost), "ds41 rings byte"), b = char(b ^ 1), ck(cudaMemcpy(at, &b, 1, cudaMemcpyHostToDevice), "ds41 rings byte");
        };
        const bool here = spoil && i && i + 1 == with.size();
        if (here) turn();
        auto& to = i ? other : first;
        to.resize(bytes), ck(cudaMemcpy(to.data(), p, bytes, cudaMemcpyDeviceToHost), "ds41 rings");
        if (here) turn();
        if (i && other != first) wrong += " " + std::to_string(with[i]->dev);
    }
    ck(cudaSetDevice(was), "ds41 rings device");
    if (std::all_of(first.begin(), first.end(), [](char b) { return b == 0; })) throw std::runtime_error("ds41 rings: lane " + std::to_string(lane) + " has none, or empty ones");
    if (!wrong.empty()) throw std::runtime_error("ds41 rings: lane " + std::to_string(lane) + "'s differ from the first card's on card" + wrong);
    return int(with.size());
}

uint64_t Engine::lane_bits() const {
    uint64_t h = 14695981039346656037ull;
    const auto add = [&](const void* from, size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(from);
        for (uint64_t w = 0; bytes; p += std::min<size_t>(8, bytes), bytes -= std::min<size_t>(8, bytes)) {
            w = 0, std::memcpy(&w, p, std::min<size_t>(8, bytes));
            h = (h ^ w) * 1099511628211ull, h ^= h >> 29;
        }
    };
    const size_t end = size_t(pos_);
    const auto last_of = [&](const ds41_attn::Window* ring, size_t length) {   // (older places of a ring hold what was there before)
        for (size_t i = end - std::min({end, length, size_t(128)}); i < end; ++i) add(ring + i % length, sizeof *ring);
    };
    for (const auto& c : lane_copy(end)) {
        for (int l = 0; l < NL; ++l) {
            if (!c.window[l].empty()) last_of(c.window[l].data(), c.window[l].size());
            add(c.rows[l].data(), c.rows[l].size() * sizeof(ds41_attn::Compressed)), add(c.keys[l].data(), c.keys[l].size() * sizeof(ds41_attn::IndexKey));
        }
        const size_t ring = c.draft.size() / ds41::DS_BLOCKS;
        for (size_t d = 0; ring && d < size_t(ds41::DS_BLOCKS); ++d) last_of(c.draft.data() + d * ring, ring);
    }
    return h;
}

// A lane parked and brought back, on every card and on the drafter's too: the same bits, or what differs.
std::string Engine::park_compare(const std::vector<int>& prompt, bool* same) {
    reset();
    prefill(prompt);
    const auto a = lane_copy(prompt.size());
    const auto parked = save_state(true);
    // meanwhile the lane has another text
    reset();
    prefill(std::vector<int>(prompt.rbegin(), prompt.rend()));
    reset();
    load_state(*parked);
    const auto b = lane_copy(prompt.size());
    const auto differ = [](const auto& x, const auto& y) { return x.size() != y.size() || std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) != 0; };
    std::string out;
    size_t drafts = 0, kept = 0;
    for (const auto* q : cb_) kept += q->draft_state != nullptr;
    for (size_t c = 0; c < a.size(); ++c) {
        int layers = 0;
        for (int l = 0; l < NL; ++l) layers += differ(a[c].window[l], b[c].window[l]) || differ(a[c].rows[l], b[c].rows[l]) || differ(a[c].keys[l], b[c].keys[l]);
        const bool draft = differ(a[c].draft, b[c].draft);
        drafts += !a[c].draft.empty();
        if (layers || draft) out += "  card " + std::to_string(c) + ": " + std::to_string(layers) + " layers" + (draft ? " and the draft's rows" : "") + " came back with other bits\n";
    }
    *same = out.empty() && drafts == kept && (kept != 0) == bool(block_source_);
    return "ds41 parked and brought back, " + std::to_string(prompt.size()) + " rows, the draft's on card " + (block_source_ ? std::to_string(m_.ds41_rt->plan.draft.owner) : "none") + ": " +
           (*same ? "the same bits\n" : "FAILED\n" + out);
}

std::string Engine::bulk_compare(const std::vector<int>& prompt, double* worst) {
    if (!bulk_ || prompt.size() < size_t(m_.ds41_rt->bulk_now.least)) throw std::runtime_error("ds41 bulk: a prompt of FNX_DS41_BULK_LEAST rows and FNX_DS41_BULK_ROWS");
    const auto take = [&] { return lane_copy(prompt.size()); };
    const auto e4 = [](unsigned c) { const float v = (c & 127) >> 3 ? std::ldexp(1.f + float(c & 7) / 8, int((c & 127) >> 3) - 7) : std::ldexp(float(c & 7), -9); return c & 128 ? -v : v; };
    const auto e2 = [](unsigned c) { constexpr float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return c & 8 ? -v[c & 7] : v[c & 7]; };
    const auto window = [&](const ds41_attn::Window& w, int d) { return std::ldexp(e4(w.code[d]), w.scale[d / 32]); };
    const auto row = [&](const ds41_attn::Compressed& w, int d) { return e2(w.code[d / 2] >> 4 * (d & 1) & 15) * e4(w.scale[d / 16]); };
    const auto key = [&](const ds41_attn::IndexKey& w, int d) { return std::ldexp(e2(w.code[d / 2] >> 4 * (d & 1) & 15), int(w.scale[d / 32]) - 127); };
    // rows from .. to of either; of a ring those that lie at their number's place in it
    double most = 0;
    const auto apart = [&](const auto& a, const auto& b, int n, auto value, size_t from, size_t to, size_t ring = SIZE_MAX) {
        double diff = 0, all = 0;
        for (size_t i = from; i < to; ++i)
            for (int d = 0; d < n; ++d) {
                const double x = value(a[i % ring], d), y = value(b[i % ring], d);
                diff += (x - y) * (x - y), all += x * x;
            }
        const double d = all > 0 ? std::sqrt(diff / all) : diff > 0 ? 1. : 0.;
        most = std::max(most, d);
        return d;
    };
    // FNX_DS41_BULK_AGAINST, in place of bulk against windows, with every cold expert copied to the cards so that both do the same sums. 1: chunks
    // that shed rows against the same ones whole. Their attention begins its batches at other rows, and rounds otherwise. 2 says by how
    // much: whole chunks against whole ones half as long. What is shed must not show beside that. 3: a read stopped after its first chunk, parked,
    // brought back and read on, against one that was not: the same bits, if the rest makes the chunks it would have made (as a length of whole chunks does). Any other is refused.
    const auto against = env_int("FNX_DS41_BULK_AGAINST", 0);
    if (against == 3) {
        auto o = m_.ds41_rt->bulk_now;
        if (bulk_most) o.rows = std::min(o.rows, bulk_most);
        if (!ds41::pool_direct(*m_.ds41_rt).pinned) o.copy = 0;   // (as the read itself does)
        if (const auto no = ds41::bulk_stop_refusal(prompt.size(), o, m_.ds41_rt->plan.model.stages.at(1).lo); !no.empty()) throw std::runtime_error("ds41 bulk: " + no);
    }
    const auto read = [&](bool in_bulk) {
        reset();
        const auto was = m_.ds41_rt->bulk_now;
        auto& now = m_.ds41_rt->bulk_now;
        if (against) now.skip = against == 1 && in_bulk ? 1 : 2;
        if (against == 2 && in_bulk) now.rows = std::max(512, now.rows / 512 * 256);
        if (!against && !in_bulk) now.rows = 0;
        if (against == 3) now.skip = was.skip;
        if (against == 3 && in_bulk) {
            bulk_go_on = [] { return false; };
            prefill(prompt);
            bulk_go_on = nullptr;
            if (!half_read(cur_)) throw std::runtime_error("ds41 bulk: a prompt of several chunks to stop between them");
            // such a lane is good for reading on, and none of these may take it for a whole one
            const auto refused = [&](auto f) { try { f(); } catch (const std::logic_error& e) { return std::strstr(e.what(), "was stopped at") != nullptr; } return false; };
            if (!refused([&] { verify({0}); }) || !refused([&] { launch_rows({cur_}, {1}, {0}); }) || !refused([&] { step({cur_}, {0}); }) || !refused([&] { save_state(false); }) ||
                (block_source_ && !refused([&] { draft_block({cur_}, {0}); })))
                throw std::runtime_error("ds41 bulk: a half-read lane was taken for a whole one");
            const auto parked = save_state(true);
            reset();
            load_state(*parked);
        }
        prefill(std::vector<int>(prompt.begin() + pos_, prompt.end()));
        m_.ds41_rt->bulk_now = was;
        return take();
    };
    const auto a = read(false), b = read(true);
    std::string out = std::string(against == 1 ? "ds41 bulk, rows shed against none, " : against == 3 ? "ds41 bulk, stopped, parked and read on against at once, " : against ? "ds41 bulk, whole chunks against whole ones half as long, " : "ds41 bulk against windows, ") + std::to_string(prompt.size()) +
                      " rows: |difference| / |value| of a layer's last 128 K/V rows, those a later row can see, then of all its compressed rows and index keys\n";
    char text[200];
    const size_t end = prompt.size(), n = std::min<size_t>(128, end);
    for (int l = 0; l < NL; ++l) {
        for (size_t c = 0; c < cb_.size(); ++c) {
            if (a[c].window[l].empty() && a[c].rows[l].empty()) continue;
            std::snprintf(text, sizeof text, "  layer %2d card %zu: ", l, c), out += text;
            if (!a[c].window[l].empty()) std::snprintf(text, sizeof text, "rows %.2e", apart(a[c].window[l], b[c].window[l], 512, window, end - n, end, 256)), out += text;
            if (!a[c].rows[l].empty()) {
                const size_t m = a[c].rows[l].size();
                std::snprintf(text, sizeof text, " compressed %.2e (first half %.2e) keys %.2e", apart(a[c].rows[l], b[c].rows[l], 512, row, 0, m),
                              apart(a[c].rows[l], b[c].rows[l], 512, row, 0, m / 2), apart(a[c].keys[l], b[c].keys[l], 128, key, 0, m));
                out += text;
            }
            out += "\n";
            const auto& lead = m_.ds41_rt->plan.model.stages[size_t(m_.ds41_rt->plan.model.cards[c].stage)];
            if (int(c) == lead.card0) continue;
            // the cards of a stage hold the same rows, bit for bit
            const size_t z = size_t(lead.card0);
            const bool same = std::memcmp(b[c].window[l].data(), b[z].window[l].data(), b[c].window[l].size() * sizeof(ds41_attn::Window)) == 0 &&
                              std::memcmp(b[c].rows[l].data(), b[z].rows[l].data(), b[c].rows[l].size() * sizeof(ds41_attn::Compressed)) == 0 &&
                              std::memcmp(b[c].keys[l].data(), b[z].keys[l].data(), b[c].keys[l].size() * sizeof(ds41_attn::IndexKey)) == 0;
            out.resize(out.rfind("  layer"));
            if (!same) std::snprintf(text, sizeof text, "  layer %2d: card %zu holds other bits than card %zu\n", l, c, z), out += text;
        }
    }
    for (size_t c = 0; c < cb_.size(); ++c) {
        const size_t ring = a[c].draft.size() / ds41::DS_BLOCKS;
        for (size_t d = 0; ring && d < size_t(ds41::DS_BLOCKS); ++d) {
            const std::vector<ds41_attn::Window> x(a[c].draft.begin() + long(d * ring), a[c].draft.begin() + long((d + 1) * ring)), y(b[c].draft.begin() + long(d * ring), b[c].draft.begin() + long((d + 1) * ring));
            const size_t rows = std::min(n, ring);
            std::snprintf(text, sizeof text, "  draft block %zu card %zu: rows %.2e", d, c, apart(x, y, 512, window, end - rows, end, ring)), out += text;
            // a row nobody seeded is as reset() left it: missing, not merely apart
            const auto blank = [](const ds41_attn::Window& w) { return std::all_of(std::begin(w.code), std::end(w.code), [](auto v) { return v == 0; }); };
            size_t missing = 0;
            for (size_t i = end - rows; i < end; ++i) missing += blank(y[i % ring]) && !blank(x[i % ring]);
            if (missing) most = std::max(most, 2.), out += ", " + std::to_string(missing) + " of them missing";
            out += "\n";
        }
    }
    if (worst) *worst = most;
    return out;
}

void Engine::prefill(const std::vector<int>& all,int after){
    if(mtp_)throw std::runtime_error("ds41: no MTP prompt path");
    (void)after;
    if(!pending_.empty()||!rows_pending_.lanes.empty()||sync_rows_||stage_busy())throw std::runtime_error("ds41 prefill: uncommitted window");
    if(pos_+int(all.size())>max_ctx_)throw Refused("ds41 prefill: context full");
    if(read_to()==LANE_LOST)refuse_half_read(cur_,"ds41 prefill");
    if(read_to()&&pos_+int(all.size())<read_to())throw std::logic_error("ds41 prefill: a lane whose read stopped has to be read on to "+std::to_string(read_to()));
    const PromptPhase phase(*this);
    const int width=m_.ds41_rt->prompt_rows;
    const auto& rt=*m_.ds41_rt;
    ensure_pages(ds41::read_room(pos_,all.size(),max_ctx_));   // all of them or none, before anybody beside it takes one
    const bool plain=!on_prefill_chunk&&!on_prefill_submitted&&!dump;
    if(plain&&bulk_&&rt.bulk_now.rows&&prompt_bulk(all))return;   // all of it, or as much as bulk_go_on let it
    const auto& tokens=all;
    const auto launch_own=[&](StageKind kind,const std::vector<int>& rows)->StageWin&{
        const PromptRows own(*this);
        return stage_launch(kind,{},{},rows);
    };
    const int chain=ds41::chained_windows(rt.prompt_pipeline, bool(on_prefill_chunk),
                                          bool(on_prefill_submitted), bool(dump), tokens.size(), width);
    if (chain) {
        if (!rt.cpu_tier || !sched_ || sched_->stages()!=2 || sched_->slots()<2 || stage_busy())
            throw std::runtime_error("ds41: invalid prompt pipeline configuration");
        // Clear any nearly exhausted tag space before launch. A full commit
        // advances host history without rollback copies. Each stage sees this
        // lane's writes in stream order.
        tags_room(unsigned(chain)+3u);
        auto launch = [&](int n) {
            const auto start=tokens.begin()+n*width;
            const StageKind kind=n?SW_PROMPT_NEXT:(width==ds41::WIDE_PROMPT?SW_PROMPT32:SW_VERIFY);
            return launch_own(kind, std::vector<int>(start,start+width)).id;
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
            stage_finish(launch_own(SW_PROMPT32, chunk));
            commit(ds41::WIDE_PROMPT);
        } else if (!on_prefill_submitted) {
            const PromptRows own(*this);   // (no callback in there)
            window(chunk);
        } else {
            if (!staged() || !on_prefill_chunk) throw std::runtime_error("ds41 overlap: missing stages or chunk callback");
            // This is window(chunk) split at the first-stage submission. Keep
            // SW_VERIFY and the ordinary prefix history and graph keys intact.
            auto& prompt = launch_own(SW_VERIFY, chunk);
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
    if (b.draft_state) out.push_back(b.draft_state->lane_state(b.active.index, b.draft_card));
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
