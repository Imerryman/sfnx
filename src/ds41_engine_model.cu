#include "ds41_runtime.hpp"
#include "quant_host.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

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
}
Runtime::~Runtime() { for (void* p : backing) cudaFreeHost(p); }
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
std::shared_ptr<Runtime> make_runtime(const Gguf& g, int prefix) {
    const char* cold = std::getenv("FNX_DS41_COLD");
    if (!cold || std::string(cold)!="copy") throw std::runtime_error("ds41: set FNX_DS41_COLD=copy (CPU pool integration is separate)");
    auto r = std::make_shared<Runtime>(); r->bounded = prefix != 0;
    r->donor = std::make_unique<Gguf>(paths(std::getenv("FNX_DS41_ENGRAM")));
    auto ml=layout_of(g), el=layout_of(*r->donor);
    auto p=plan(ml,&el,nullptr,stages_for(4,L0_DEFAULT));
    if (prefix) p=prefix_plan(p,g,prefix);
    else if (NCARD != 4) throw std::runtime_error("ds41: six-card execution needs WP5's stage transport; use four cards or the two-card prefix checker");
    // Pinned mappings and graph executables consume VRAM outside the loader arena.
    for (auto& c:p.cards) c.usable -= size_t(prefix?256:1024)<<20;
    r->plan=load_plan(p,g,prefix?256:0,prefix?1:0);
    r->engram=std::make_unique<EngramView>(r->plan.model,g,r->donor.get());
    const int n=int(p.cards.size());
    r->host_gu.resize(n,std::vector<const char*>(NL*NEXP)); r->host_dn=r->host_gu;
    size_t total=0;
    for (int k=0;k<n;++k) {
        size_t nc=0;
        for (int l=0;l<p.stages[0].hi;++l) for(int e=0;e<NEXP;++e) nc+=!r->plan.resident[l][e];
        total+=p.cards[k].expert*(prefix?MAXT*TOPK:nc);
    }
    // Refuse before populating a cold arena that cannot fit the job's cgroup.
    std::ifstream cap("/sys/fs/cgroup/memory.max"); std::string s; cap>>s;
    if (!s.empty() && s!="max" && total+(size_t(3)<<30)>std::stoull(s))
        throw std::runtime_error("ds41: native cold backing exceeds cgroup memory; prefix diagnostics use bounded backing");
    std::ifstream mem("/proc/meminfo");std::string line;
    while(std::getline(mem,line))if(line.compare(0,13,"MemAvailable:")==0){
        std::istringstream value(line.substr(13));size_t kib=0;
        if(!(value>>kib)||total+(size_t(3)<<30)>kib*1024)
            throw std::runtime_error("ds41: insufficient MemAvailable for native cold backing and 3 GiB reserve");
        break;
    }
    std::fprintf(stderr,"ds41: %s cold backing %zu MiB, cgroup memory.max %s\n",prefix?"bounded":"stable",total>>20,s.c_str());
    for(int k=0;k<n;++k) {
        const auto& c=p.cards[k]; const size_t gu=2*size_t(c.fb1-c.fb0)*32*N/32*17;
        size_t nc=0; for(int l=0;l<p.stages[0].hi;++l)for(int e=0;e<NEXP;++e)nc+=!r->plan.resident[l][e];
        const size_t bytes=c.expert*(prefix?MAXT*TOPK:nc);
        void* h=nullptr; check(cudaHostAlloc(&h,bytes,cudaHostAllocPortable|cudaHostAllocMapped),"ds41 cold backing");
        r->backing.push_back(h);
        if (!prefix) {
            size_t i=0;
            for(int l=0;l<p.stages[0].hi;++l)for(int e=0;e<NEXP;++e)if(!r->plan.resident[l][e]) {
                char* at=(char*)h+i++*c.expert; expert_slice(g,c,l,e,at,at+gu);
                r->host_gu[k][l*NEXP+e]=at; r->host_dn[k][l*NEXP+e]=at+gu;
            }
        }
    }
    std::vector<int> devices(n); for(int k=0;k<n;++k)devices[k]=k;
    r->loader=std::make_unique<CardLoader>(r->plan,g,0,devices);
    return r;
}
void engram_rows(const Runtime& r,const Gguf& g,int p0,int T,const std::function<int(int)>& tok,float* out) {
    const auto map=g.ia("deepseek41.engram.token_map"); const auto& p=r.plan.model;
    for(int t=0;t<T;++t)for(int e=0;e<EG_LAYERS;++e) {
        uint64_t ids[4];
        for(int j=0;j<4;++j) { int id=p0+t>=j?tok(p0+t-j):p.eg_pad_token;
            if(id<0||id>=VOCAB)throw std::runtime_error("ds41 Engram token out of range"); ids[j]=map[id]; }
        for(int h=0;h<EG_COLS;++h) {
            const int order=h/EG_HEADS+2; uint64_t hash=0;
            for(int j=0;j<order;++j)hash^=ids[j]*uint64_t(p.eg_mult[e*4+j]);
            const int a=e*EG_COLS+h; const auto* row=r.engram->row(e,h,int64_t(hash%uint64_t(p.eg_vocab[a])));
            Tensor v;v.name="Engram row";v.type=r.engram->tables[e]->type;v.ne[0]=EG_DIM;v.data=row;v.nbytes=v.row_bytes();
            auto x=dequant(v);std::copy(x.begin(),x.end(),out+(size_t(t)*EG_LAYERS+e)*6144+h*256);
        }
    }
}
}
namespace fnx {
Model::Model(const std::string& path,Load how,Store*,const std::string*) : g(split_shards_present(path)) {
    if(how!=Load::PLAIN)throw std::runtime_error("ds41: holder images are not supported");
    tok_embd=&g.t("token_embd.weight"); if(tok_embd->type!=T_Q8_0)throw std::runtime_error("ds41: token embedding must be Q8_0");
    ds41_rt=ds41::make_runtime(g); const auto& p=ds41_rt->plan.model;
    eps=p.eps;ctx_train=p.ctx_train;vocab=ds41::VOCAB;resident=ds41_rt->plan.resident;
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
