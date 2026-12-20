// ds41 WP6b: CPU misses overlap the VRAM experts; admission runs only between windows.
#include "engine_parts.hpp"
#include "ds41_tier.hpp"
#include "cpu_pool.hpp"
#include "expert_tier.hpp"
#include "tier_kernels.cuh"
#include "env.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <sstream>
#include <fstream>
#include <iomanip>

namespace fnx::ds41 {
bool pool_enabled() {
    const auto on=env_int("FNX_CPU_POOL",0);
    if(on!=0&&on!=1)throw std::runtime_error("FNX_CPU_POOL: 0 or 1");
    const char* mode=std::getenv("FNX_DS41_COLD");
    if(mode&&std::string(mode)!="copy"&&std::string(mode)!="pool")throw std::runtime_error("FNX_DS41_COLD: copy or pool");
    if(mode&&std::string(mode)=="pool"&&!on)throw std::runtime_error("FNX_DS41_COLD=pool needs FNX_CPU_POOL=1");
    return on && (!mode||std::string(mode)!="copy");
}
std::vector<ExpertId> pool_rank(const Plan& p) {
    const char* path=std::getenv("FNX_EXPERT_ROUTES");
    auto counts=tier::read_profile(path?path:FNX_DIR "/data/expert-routes-ds41.bin",NL,NEXP);
    std::vector<ExpertId> rank;
    std::vector<tier::PlaceLayer> layers(NL);
    for(int l=0;l<NL;++l){layers[l].bytes=EXPERT_BYTES;layers[l].count.assign(counts.begin()+l*NEXP,counts.begin()+(l+1)*NEXP);}
    for(const auto& st:p.stages)for(int l=st.lo;l<st.hi;++l)for(int e=0;e<NEXP;++e)rank.push_back({l,e});
    std::vector<double> prices(NL*NEXP);
    for(int l=0;l<NL;++l)for(int e=0;e<NEXP;++e)prices[l*NEXP+e]=tier::price(layers[l],e);
    std::stable_sort(rank.begin(),rank.end(),[&](auto a,auto b){double x=prices[a.layer*NEXP+a.expert],y=prices[b.layer*NEXP+b.expert];return x!=y?x>y:a.layer!=b.layer?a.layer<b.layer:a.expert<b.expert;});
    return rank;
}
struct CpuTier {
    struct Stage {void* box=nullptr;void* gpu=nullptr;cpu::MbLayout L;CardBuf* lead=nullptr;unsigned *heat=nullptr;unsigned long long *stats=nullptr,*ls=nullptr;std::vector<unsigned long long> last;};
    Runtime& rt;
    std::unique_ptr<cpu::NumaArena> arena;
    std::unique_ptr<cpu::CpuPool> pool;
    std::unique_ptr<cpu::MbService> service;
    cpu::SvcOpts so;
    std::vector<Stage> stage;
    std::vector<CardBuf*> cards;
    std::vector<std::vector<const char*>> gu,dn;
    std::unique_ptr<tier::Admission> admission;
    unsigned long long limit=0;
    explicit CpuTier(Runtime& r):rt(r){}
    ~CpuTier(){service.reset();pool.reset();for(auto& s:stage)if(s.box)cudaFreeHost(s.box);}
    void start(){std::vector<cpu::MbService::Box> boxes;for(auto& s:stage)boxes.push_back({s.box,s.L});service=std::make_unique<cpu::MbService>(*pool,boxes,so);}
};
std::shared_ptr<CpuTier> pool_load(Runtime& rt,const Gguf& g){
    auto t=std::make_shared<CpuTier>(rt);
    auto topo=cpu::topology();std::vector<int> nodes;
    if(const char* text=std::getenv("FNX_CPU_POOL_NODES")){std::stringstream in(text);std::string s;while(std::getline(in,s,',')){size_t n=0;int v=std::stoi(s,&n);if(n!=s.size()||!topo.has_node(v)||!topo.mem_ok(v))throw std::runtime_error("ds41 pool: invalid NUMA node");nodes.push_back(v);}}
    else for(int n:topo.nodes)if(topo.mem_ok(n))nodes.push_back(n);
    if(nodes.empty()||nodes.size()>cpu::MB_MAX_PARTS)throw std::runtime_error("ds41 pool: one to four NUMA parts required");
    // fill_cold walks cold_ranges' same read-only tensor slices. A combined range lets one arena serve both stages.
    auto combined=rt.plan;combined.model.stages[0].hi=rt.plan.model.stages.back().hi;
    size_t bytes=0;for(const auto& r:cold_ranges(combined,g,0))bytes+=r.bytes;
    std::ifstream cap("/sys/fs/cgroup/memory.max");std::string c;cap>>c;
    if(c!="max"&&!c.empty()&&bytes+(size_t(3)<<30)>std::stoull(c))throw std::runtime_error("ds41 pool: cold arena plus 3 GiB reserve exceeds cgroup");
    if(bytes+(size_t(3)<<30)>size_t(std::max<long>(0,host_available_mib()))*1048576)throw std::runtime_error("ds41 pool: cold arena plus 3 GiB reserve exceeds MemAvailable");
    t->arena=fill_cold(combined,g,0,nodes);
    std::fprintf(stderr,"ds41 pool: %s\n",t->arena->describe().c_str());
    auto po=cpu::PoolOpts::from_env();po.caller_cpu=topo.node_cores(nodes[0])[0].cpus[0];
    if(!std::getenv("FNX_CPU_POOL_THREADS"))po.threads=std::max(1,int(topo.node_cores(nodes[0]).size())-1);
    po.max_rows=MAXT*TOPK;po.max_ent=std::min(NEXP,MAXT*TOPK);
    t->pool=std::make_unique<cpu::CpuPool>(*t->arena,po);t->so.cpu=po.caller_cpu;t->so.lim.assign(rt.plan.model.clamp_exp.begin(),rt.plan.model.clamp_exp.end());
    const auto ms=env_int("FNX_CPU_POOL_WAIT_MS",2000);if(ms<1||ms>2000)throw std::runtime_error("FNX_CPU_POOL_WAIT_MS: 1..2000");t->limit=ms*1000000ull;
    t->cards.resize(rt.plan.model.cards.size());t->gu.resize(t->cards.size());t->dn=t->gu;
    t->stage.resize(rt.plan.model.stages.size());
    for(auto& s:t->stage){s.L={N,N,t->arena->parts(),std::min(NEXP,MAXT*TOPK),64};if(MAXT>cpu::MB_ROWS||!s.L.ok())throw std::runtime_error("ds41 pool: mailbox smaller than window");ck(cudaHostAlloc(&s.box,s.L.bytes(),cudaHostAllocPortable|cudaHostAllocMapped),"ds41 mailbox");std::memset(s.box,0,s.L.bytes());s.last.resize(NL*tier::L_N);}
    auto ho=tier::HeatOpts::from_env();if(!std::getenv("FNX_TIER_MARGIN"))ho.margin=2;if(!std::getenv("FNX_TIER_PLUS"))ho.plus=4;
    const auto admit=env_int("FNX_TIER_ADMIT",1);
    if(admit!=0&&admit!=1)throw std::runtime_error("FNX_TIER_ADMIT: 0 or 1");
    if(admit)t->admission=std::make_unique<tier::Admission>(rt.plan.resident,ho);
    t->start();return t;
}
size_t pool_mailbox_bytes(const Runtime& rt){size_t bytes=0;if(rt.cpu_tier)for(const auto& s:rt.cpu_tier->stage)bytes+=s.L.bytes();return bytes;}
void pool_attach(CardBuf& b){auto& t=*b.runtime->cpu_tier;
    // A Model can outlive an Engine. New device counters/tags start from zero,
    // while the arena and the resident weights keep the previous admission state.
    if(b.logical==0&&t.cards[0]){pool_restart(*b.runtime);for(auto& s:t.stage)std::fill(s.last.begin(),s.last.end(),0);}
    t.cards[b.logical]=&b;
    auto& gu=t.gu[b.logical];auto& dn=t.dn[b.logical];gu.resize(NL*NEXP);dn.resize(NL*NEXP);
    for(const auto& e:b.runtime->loader->cards[b.logical].experts){gu[e.layer*NEXP+e.expert]=(char*)e.gu;dn[e.layer*NEXP+e.expert]=(char*)e.down;}
    const int si=t.rt.plan.model.cards[b.logical].stage;
    auto& s=t.stage[si];if(b.logical==t.rt.plan.model.stages[si].card0){s.lead=&b;ck(cudaHostGetDevicePointer(&s.gpu,s.box,0),"ds41 mailbox map");s.heat=dalloc<unsigned>(NL*NEXP);s.stats=dalloc<unsigned long long>(tier::S_N);s.ls=dalloc<unsigned long long>(NL*tier::L_N);}
}
Publish pool_publish(CardBuf& b,int l){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];return {s.gpu,s.L,b.xq,(unsigned*)(b.ctl+1),l,l};}
__global__ void record(const int* picks,const int* slots,unsigned* heat,unsigned long long* stats,unsigned long long* ls,int T){if(threadIdx.x)return;unsigned cold=0;for(int i=0;i<T*TOPK;++i){int e=picks[i];atomicAdd(heat+e,1u);cold+=slots[e]<0;}atomicAdd(stats+tier::S_CALLS,1ull);atomicAdd(stats+tier::S_PICKS,(unsigned long long)T*TOPK);atomicAdd(stats+tier::S_COLD,(unsigned long long)cold);atomicAdd(ls+tier::L_CALLS,(unsigned long long)T);atomicAdd(ls+tier::L_COLD,(unsigned long long)cold);}
void pool_record(CardBuf& b,int l,int T){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];if(s.lead==&b)record<<<1,1,0,b.st>>>(b.topi,b.ec.slot_of+l*NEXP,s.heat+l*NEXP,s.stats,s.ls+l*tier::L_N,T);}
void pool_wait(CardBuf& b,int l,int T){auto& t=*b.runtime->cpu_tier;auto& s=t.stage[t.rt.plan.model.cards[b.logical].stage];if(s.lead!=&b)return;tier::CallDev c;c.box=s.gpu;c.L=s.L;c.ctl=b.ctl;c.call=l;c.layer=l;c.nent=b.ncpu;c.stats=s.stats;c.lstats=s.ls+l*tier::L_N;tier::k_tier_wait_add<<<tier::WAIT_BLOCKS,tier::WAIT_THREADS,0,b.st>>>(c,T,b.bo,N,b.err,t.limit);}
// Reconstruct native matrices from the arena, or assemble them from the cards. Neither path reads the GGUF.
using Mats=std::vector<std::vector<uint8_t>>;
Mats matrices(){return {std::vector<uint8_t>(size_t(FF)*N/32*17),std::vector<uint8_t>(size_t(FF)*N/32*17),std::vector<uint8_t>(size_t(N)*FF/32*17)};}
void pool_tick(Runtime& rt){if(!rt.cpu_tier)return;auto& t=*rt.cpu_tier;if(!t.admission)return;
    for(auto* b:t.cards){if(!b)throw std::runtime_error("ds41 pool: missing stage card");ck(cudaSetDevice(b->dev),"pool device");ck(cudaStreamSynchronize(b->st),"pool window fence");}
    std::vector<unsigned> heat(NL*NEXP),h(heat.size());int rows=0;
    for(auto& s:t.stage){ck(cudaSetDevice(s.lead->dev),"pool device");ck(cudaMemcpy(h.data(),s.heat,h.size()*4,cudaMemcpyDeviceToHost),"pool heat");ck(cudaMemset(s.heat,0,h.size()*4),"pool heat clear");for(size_t i=0;i<h.size();++i)heat[i]+=h[i];}
    unsigned long long sum=0;for(auto x:heat)sum+=x;rows=int(sum/(TOPK*std::max(1,t.rt.plan.model.stages.back().hi)));if(!rows)return;t.admission->window(heat.data(),rows);
    for(auto sw:t.admission->tick()){
        int l=sw.layer,slot=t.arena->slot_of(l,sw.in);auto in=matrices(),out=matrices();
        for(int p=0;p<t.arena->parts();++p)for(int b=0;b<t.arena->nbp(p);++b)for(int m=0;m<3;++m){int gb=t.arena->b0(p)+b;auto* src=t.arena->unit(p,l,m,b,slot);if(m<2)std::memcpy(in[m].data()+size_t(gb)*N*17,src,size_t(N)*17);else for(int r=0;r<N;++r)std::memcpy(in[m].data()+(size_t(r)*FF/32+gb)*17,src+r*17,17);}
        for(auto* c:t.cards){const auto& cp=rt.plan.model.cards[c->logical];if(l<rt.plan.model.stages[cp.stage].lo||l>=rt.plan.model.stages[cp.stage].hi)continue;
            ck(cudaSetDevice(c->dev),"pool swap device");size_t gb=size_t(c->ffs)*N/32*17,db=size_t(N)*c->ffs/32*17;std::vector<uint8_t> oldgu(2*gb),olddn(db),newgu(2*gb),newdn(db);int idx=l*NEXP+sw.out;
            ck(cudaMemcpy(oldgu.data(),t.gu[c->logical][idx],2*gb,cudaMemcpyDeviceToHost),"pool demote GU");ck(cudaMemcpy(olddn.data(),t.dn[c->logical][idx],db,cudaMemcpyDeviceToHost),"pool demote down");
            for(int m=0;m<2;++m){std::memcpy(out[m].data()+size_t(cp.fb0)*N*17,oldgu.data()+m*gb,gb);std::memcpy(newgu.data()+m*gb,in[m].data()+size_t(cp.fb0)*N*17,gb);}
            for(int r=0;r<N;++r){size_t full=(size_t(r)*FF/32+cp.fb0)*17,part=size_t(r)*c->ffs/32*17;std::memcpy(out[2].data()+full,olddn.data()+part,c->ffs/32*17);std::memcpy(newdn.data()+part,in[2].data()+full,c->ffs/32*17);}
            ck(cudaMemcpy((void*)t.gu[c->logical][idx],newgu.data(),2*gb,cudaMemcpyHostToDevice),"pool promote GU");ck(cudaMemcpy((void*)t.dn[c->logical][idx],newdn.data(),db,cudaMemcpyHostToDevice),"pool promote down");
            int ii=l*NEXP+sw.in;const char* a=t.gu[c->logical][idx],*d=t.dn[c->logical][idx];t.gu[c->logical][ii]=a;t.dn[c->logical][ii]=d;t.gu[c->logical][idx]=t.dn[c->logical][idx]=nullptr;
            int vs=-1;ck(cudaMemcpy(&vs,c->ec.slot_of+idx,4,cudaMemcpyDeviceToHost),"pool resident slot");int minus=-1;ck(cudaMemcpy(c->ec.slot_of+ii,&vs,4,cudaMemcpyHostToDevice),"pool promote slot");ck(cudaMemcpy(c->ec.slot_of+idx,&minus,4,cudaMemcpyHostToDevice),"pool demote slot");
            ck(cudaMemcpy(c->ec.ep_gu,t.gu[c->logical].data(),NL*NEXP*sizeof(char*),cudaMemcpyHostToDevice),"pool GU flip");ck(cudaMemcpy(c->ec.ep_dn,t.dn[c->logical].data(),NL*NEXP*sizeof(char*),cudaMemcpyHostToDevice),"pool down flip");
            rt.loader->cards[c->logical].slot_of[ii]=vs;rt.loader->cards[c->logical].slot_of[idx]=-1;
            for(auto& expert:rt.loader->cards[c->logical].experts)if(expert.layer==l&&expert.expert==sw.out)expert.expert=sw.in;
            for(auto& tensor:rt.loader->cards[c->logical].tensors)if(tensor.slice.layer==l&&tensor.slice.expert==sw.out)tensor.slice.expert=sw.in;
            for(auto& slice:rt.plan.slices[c->logical])if(slice.layer==l&&slice.expert==sw.out)slice.expert=sw.in;
        }
        t.arena->fill(l,slot,out[0].data(),out[1].data(),out[2].data());t.arena->set_slot(l,sw.in,-1);t.arena->set_slot(l,sw.out,slot);t.admission->finish(sw);rt.plan.resident[l][sw.in]=1;rt.plan.resident[l][sw.out]=0;
        std::fprintf(stderr,"ds41 pool admission: layer %d promote %d demote %d (VRAM writeback)\n",l,sw.in,sw.out);
    }
}
void pool_restart(Runtime& rt){if(!rt.cpu_tier)return;auto& t=*rt.cpu_tier;t.service.reset();for(auto& s:t.stage)std::memset(s.box,0,s.L.bytes());t.start();}
std::string pool_stats(Runtime& rt,bool delta){if(!rt.cpu_tier)return {};auto& t=*rt.cpu_tier;std::ostringstream o;o<<"ds41 cpu tier swaps="<<(t.admission?t.admission->finished:0)<<std::fixed<<std::setprecision(3);for(auto& s:t.stage){if(!s.lead)continue;ck(cudaSetDevice(s.lead->dev),"pool stats device");std::vector<unsigned long long> v(NL*tier::L_N);ck(cudaMemcpy(v.data(),s.ls,v.size()*8,cudaMemcpyDeviceToHost),"pool stats");for(int l=0;l<NL;++l){auto at=l*tier::L_N;auto rows=v[at]- (delta?s.last[at]:0),cold=v[at+1]-(delta?s.last[at+1]:0),ns=v[at+3]-(delta?s.last[at+3]:0);if(rows)o<<" L"<<l<<" hit="<<(1.-double(cold)/(rows*TOPK))*100<<"% cpu_exposed_ms="<<ns/1e6;}if(delta)s.last=v;}return o.str();}
}
