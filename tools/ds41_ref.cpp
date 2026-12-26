// CPU-only GGUF reference. No engine loader or CUDA dependency.
// Run through remote.sh --kind long; see --help for file formats and controls.
#include "../src/ds41_ref.hpp"
#include "gguf.h"
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
using namespace fnx::ds41_ref;
using Batch=std::vector<Vec>;
constexpr int D=5120;
// SPEC section 14: F32 dequantized-weight oracle by default; optionally simulate
// model.py:181-207 FP8 GEMM inputs. The four explicit attention grids always apply.
static bool fp8_gemm_inputs=false;
// --dense-q8: the dense matrices that a file has in Q6_K, BF16 or F16 go through Q8_0 first, as the engine's loader puts them on the cards. Against a run
// without it: what that rounding does to the logits, whatever the kernels do.
static bool dense_q8=false;
struct Tensor {
    int type;std::array<int64_t,4> ne;const uint8_t* data;size_t bytes;
    size_t row_bytes()const{auto q=quant(type);return size_t(ne[0]/q.block)*q.bytes;}
    Vec row(int64_t r)const{require(r>=0&&r<ne[1]*ne[2]*ne[3],"tensor row range");Vec y(ne[0]);dequant(type,data+r*row_bytes(),y.data(),y.size());return y;}
};
struct File {
    int fd=-1;void* base=MAP_FAILED;size_t bytes=0;gguf_context* meta=nullptr;
    explicit File(const std::string& path){
        meta=gguf_init_from_file(path.c_str(),{true,nullptr});if(!meta)throw std::runtime_error("GGUF header: "+path);
        fd=open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("open: "+path);struct stat st{};require(fstat(fd,&st)==0,"fstat");bytes=st.st_size;
        base=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);require(base!=MAP_FAILED,"mmap");
        // Main matrices are read by contiguous output-row bands. Allow readahead;
        // only the random Engram table lookups should disable it. Layer release
        // bounds resident model pages to about one layer, below the 40 GB cap.
        int advice=path.find("Engram-Q6_K")!=std::string::npos?MADV_RANDOM:MADV_NORMAL;
        require(madvise(base,bytes,advice)==0,"madvise access pattern");
    }
    ~File(){if(base!=MAP_FAILED)munmap(base,bytes);if(fd>=0)close(fd);if(meta)gguf_free(meta);}
};
struct Weights {
    std::vector<std::unique_ptr<File>> files;std::map<std::string,Tensor> tensors;
    void add(const std::string& path){
        auto f=std::make_unique<File>(path);auto* g=f->meta;
        for(int64_t i=0;i<gguf_get_n_tensors(g);++i){size_t off=gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i),bytes=gguf_get_tensor_size(g,i);
            require(off<=f->bytes&&bytes<=f->bytes-off,"tensor outside mapping");Tensor t{int(gguf_get_tensor_type(g,i)),{},static_cast<const uint8_t*>(f->base)+off,bytes};
            std::copy_n(gguf_get_tensor_ne(g,i),4,t.ne.begin());std::string name=gguf_get_tensor_name(g,i);
            require(tensors.emplace(name,t).second,"duplicate tensor across shards");
        }files.push_back(std::move(f));
    }
    const Tensor& at(const std::string& name)const{auto i=tensors.find(name);if(i==tensors.end())throw std::runtime_error("missing tensor: "+name);return i->second;}
    Vec small(const std::string& name)const{auto& t=at(name);size_t n=t.ne[0]*t.ne[1]*t.ne[2]*t.ne[3];require(n<1000000,"small tensor too large");Vec v(n);dequant(t.type,t.data,v.data(),n);return v;}
    std::vector<uint64_t> array(const std::string& key)const{
        auto* g=files.front()->meta;int64_t i=gguf_find_key(g,key.c_str());require(i>=0,"missing metadata array");require(gguf_get_kv_type(g,i)==GGUF_TYPE_ARRAY,"expected array");
        size_t n=gguf_get_arr_n(g,i);auto type=gguf_get_arr_type(g,i);auto* p=static_cast<const uint8_t*>(gguf_get_arr_data(g,i));std::vector<uint64_t> v(n);
        require(type==GGUF_TYPE_UINT64||type==GGUF_TYPE_INT64||type==GGUF_TYPE_INT32||type==GGUF_TYPE_UINT32,"metadata array integer type");
        for(size_t j=0;j<n;++j){if(type==GGUF_TYPE_UINT64||type==GGUF_TYPE_INT64)std::memcpy(&v[j],p+8*j,8);else{uint32_t u;std::memcpy(&u,p+4*j,4);v[j]=u;}}return v;
    }
    void release()const{for(auto& f:files)require(madvise(f->base,f->bytes,MADV_DONTNEED)==0,"madvise release");}
};
// Decode each weight row once for all rows in this call. Parallelize output rows;
// SIMD reduction changes only the F32 summation order, never the weight values.
static Batch mm(const Tensor& t,const Batch& input,int expert=0,int group=0,int groups=1,bool round_input=true){
    Batch rounded; if(fp8_gemm_inputs && round_input && (t.type==8||t.type==14||t.type==39||is_i_quant(t.type))){rounded=input;for(auto& row:rounded)round_activation(row.data(),int(row.size()),Round::WindowFP8);}
    const Batch& x=rounded.empty()?input:rounded;
    require(!x.empty(),"empty matrix batch");require(groups>0,"matrix groups");quant(t.type);int in=t.ne[0],out=t.ne[1]/groups;require(in%quant(t.type).block==0,"matrix block width");
    require(t.ne[1]%groups==0&&expert>=0&&expert<t.ne[2]&&group>=0&&group<groups,"matrix slice shape");
    const uint8_t* first=t.data+(size_t(expert)*t.ne[1]+group*out)*t.row_bytes();
    if(dense_q8&&(t.type==14||t.type==30||t.type==1)){
        const size_t rb=size_t(in/32)*34;std::vector<uint8_t> q8(size_t(out)*rb);
        #pragma omp parallel for schedule(static)
        for(int r=0;r<out;++r){Vec v(in);dequant(t.type,first+size_t(r)*t.row_bytes(),v.data(),v.size());ggml_quantize_chunk(GGML_TYPE_Q8_0,v.data(),q8.data()+size_t(r)*rb,0,1,in,nullptr);}
        return batch_linear(8,q8.data(),in,out,x);
    }
    return batch_linear(t.type,first,in,out,x);
}
static void norm(Batch& x,const Vec& w){for(auto& r:x){require(r.size()==w.size(),"norm width");rmsnorm(r.data(),w.data(),int(w.size()));}}
struct LayerState {WindowRing ring;Compressor compressor;Vec compressed,keys;explicit LayerState(int r):compressor(r?r:1){} };
struct Model {
    Weights w;std::vector<LayerState> state;std::vector<uint64_t> token_map,multipliers,primes,offsets;
    std::vector<int> history;int position=0;std::string dump;std::set<int> dump_positions;
    // ds41 WP11: DSpark's input, each position's stream means entering layers 37, 38, 39 side by side (model.py:1267-1269)
    bool record_taps=false;std::vector<Vec> taps;
    Model(const std::string& root,const std::string& main_dir){   // main_dir: another file of the same model, every shard but its Engram tables'
        const std::string main=root+"/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-";
        if(main_dir.empty())for(int n:{1,2,3,4,5,6,7,9}){char s[64];std::snprintf(s,sizeof(s),"%05d-of-00009.gguf",n);w.add(main+s);}
        else{std::set<std::string> shards;for(const auto& f:std::filesystem::directory_iterator(main_dir))if(f.path().extension()==".gguf")shards.insert(f.path().string());
            require(!shards.empty(),"--main: no .gguf in the folder");for(const auto& f:shards)w.add(f);}
        const std::string engram=root+"/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-";
        for(int n:{4,5}){char s[64];std::snprintf(s,sizeof(s),"%05d-of-00005.gguf",n);w.add(engram+s);}
        token_map=w.array("deepseek41.engram.token_map");multipliers=w.array("deepseek41.ple.layer_multipliers");primes=w.array("deepseek41.ple.head_vocab_sizes");offsets=w.array("deepseek41.ple.head_offsets");
        require(token_map.size()==129280&&multipliers.size()==8&&primes.size()==48&&offsets.size()==48,"Engram metadata geometry");
        auto ratios=w.array("deepseek41.attention.compress_ratios");require(ratios.size()==43,"compress ratio count");
        for(int l=0;l<43;++l)require(ratios[l]==uint64_t(l<2||l>=40?0:l<20?2:1),"compress ratio geometry");
        require(w.array("deepseek41.attention.kv_source_layers")==std::vector<uint64_t>({2,8,14,20}),"KV source layers");
        require(w.array("deepseek41.attention.indexer.source_layers")==std::vector<uint64_t>({2,8,14,20,24,28,32,36}),"index source layers");
        require(offsets[24]==0||offsets[24]==384006168,"unsupported Engram table base");
        for(const char* key:{"deepseek41.swiglu_clamp_exp","deepseek41.swiglu_clamp_shexp"}){
            auto* g=w.files.front()->meta;int64_t id=gguf_find_key(g,key);require(id>=0,"missing SwiGLU clamps");
            require(gguf_get_kv_type(g,id)==GGUF_TYPE_ARRAY && gguf_get_arr_type(g,id)==GGUF_TYPE_FLOAT32 && gguf_get_arr_n(g,id)==40,"SwiGLU clamp array");
            auto* v=static_cast<const float*>(gguf_get_arr_data(g,id));for(int l=0;l<40;++l)require(v[l]==10,"unsupported SwiGLU clamp");}
        // This harness has fixed geometry. Reject a mismatched tensor before any
        // parallel operation or fixed-offset head/stream slice can touch it.
        auto shape=[&](const std::string& name,int64_t in,int64_t out=1,int64_t experts=1){
            const auto& t=w.at(name);require(t.ne==std::array<int64_t,4>{in,out,experts,1},("tensor shape: "+name).c_str());quant(t.type);
        };
        shape("token_embd.weight",D,129280);shape("output.weight",D,129280);shape("output_norm.weight",D);
        for(uint64_t id:token_map)require(id<99092,"Engram token map range");
        for(uint64_t prime:primes)require(prime>0,"Engram modulus");
        for(int l=0;l<40;++l){std::string b="blk."+std::to_string(l)+".";
            shape(b+"attn_q_a.weight",D,1280);shape(b+"attn_q_a_norm.weight",1280);shape(b+"attn_q_b.weight",1280,32768);
            shape(b+"attn_kv.weight",D,512);shape(b+"attn_kv_a_norm.weight",512);shape(b+"attn_sinks.weight",64);
            shape(b+"attn_output_a.weight",4096,8192);shape(b+"attn_output_b.weight",8192,D);
            shape(b+"attn_norm.weight",D);shape(b+"ffn_norm.weight",D);shape(b+"ffn_gate_inp.weight",D,384);shape(b+"exp_probs_b.bias",384);
            for(const char* kind:{"attn","ffn"}){std::string h=b+"hc_"+kind;shape(h+"_fn.weight",4*D,24);shape(h+"_base.weight",24);shape(h+"_scale.weight",3);}
            for(const char* kind:{"gate","up"}){shape(b+"ffn_"+kind+"_shexp.weight",D,2304);shape(b+"ffn_"+kind+"_exps.weight",D,2304,384);}
            shape(b+"ffn_down_shexp.weight",2304,D);shape(b+"ffn_down_exps.weight",2304,D,384);
            if(l==2||l==8||l==14||l==20){shape(b+"attn_compressor_kv.weight",D,512);shape(b+"attn_compressor_norm.weight",512);
                if(l<20)shape(b+"attn_compressor_gate.weight",D,512);shape(b+"indexer.attn_k.weight",512,128);shape(b+"indexer.k_norm.weight",128);}
            if(l==2||l==8||l==14||l==20||l==24||l==28||l==32||l==36){shape(b+"indexer.attn_q_b.weight",1280,4096);shape(b+"indexer.proj.weight",D,32);}
            if(l==1||l==14){shape(b+"engram_kv.weight",6144,25600);shape(b+"engram_gate.weight",D,4);shape(b+"engram_embd.weight",256,l==1?384006168:384016682);}
        }
        for(int l=0;l<40;++l)state.emplace_back(l<2?0:l<20?2:1);
        std::fprintf(stderr,"mapped %zu tensors in %zu files\n",w.tensors.size(),w.files.size());
    }
    Batch project(const std::string& name,const Batch& x){
        // model.py:181-207,444-448,516-517,1011: these matrices are F32/BF16
        // in the checkpoint despite Q8_0 storage in this GGUF.
        bool fp8=name!="output.weight" && name.find("attn_compressor_")==std::string::npos && name.find("indexer.attn_k.")==std::string::npos && name.find("indexer.proj.")==std::string::npos;
        return mm(w.at(name),x,0,0,1,fp8);
    }
    void dump_rows(const Batch& X,int layer,int start){if(dump.empty())return;for(size_t r=0;r<X.size();++r)if(dump_positions.count(start+int(r))){
        std::string path=dump+"-l"+std::to_string(layer)+"-p"+std::to_string(start+r)+".bin";std::ofstream f(path,std::ios::binary);require(bool(f),"open dump");
        std::string name="residual";uint32_t len=name.size(),nd=2;int64_t ne[]={D,4};f.write(reinterpret_cast<char*>(&len),4);f.write(name.data(),len);f.write(reinterpret_cast<char*>(&nd),4);f.write(reinterpret_cast<char*>(ne),16);f.write(reinterpret_cast<const char*>(X[r].data()),4*X[r].size());require(bool(f),"write dump");}}
    void engram(Batch& X,int layer,int start){int e=layer==1?0:1;std::string b="blk."+std::to_string(layer)+".";Batch rows(X.size(),Vec(6144));
        const Tensor& table=w.at(b+"engram_embd.weight");require(table.type==14&&table.ne[0]==256,"Engram table format");
        for(size_t r=0;r<X.size();++r){std::array<uint64_t,4> ids{};int p=start+r;for(int k=0;k<4;++k)ids[k]=token_map[k<=p?history[p-k]:2];
            uint64_t base=e?offsets[24]:0;
            auto hash=engram_hash(ids,multipliers.data()+4*e,primes.data()+24*e,offsets.data()+24*e);
            for(int j=0;j<24;++j){uint64_t row=hash[j]-base;Vec v=table.row(row);std::copy(v.begin(),v.end(),rows[r].begin()+256*j);}}
        auto kv=project(b+"engram_kv.weight",rows);Vec gate=w.small(b+"engram_gate.weight");
        for(size_t r=0;r<X.size();++r)engram_gate(X[r],kv[r].data(),kv[r].data()+4*D,gate.data());
    }
    std::vector<HCMix> mixes(const Batch& X,const std::string& b,const std::string& kind){
        auto m=project(b+"hc_"+kind+"_fn.weight",X);Vec scale=w.small(b+"hc_"+kind+"_scale.weight"),base=w.small(b+"hc_"+kind+"_base.weight");std::vector<HCMix> a(X.size());
        for(size_t r=0;r<X.size();++r){float z=1/std::sqrt(dot(X[r].data(),X[r].data(),4*D)/(4*D)+1e-20f);for(float& v:m[r])v*=z;a[r]=hc_split_sinkhorn(m[r].data(),scale.data(),base.data());}return a;
    }
    Batch forward(const std::vector<int>& tokens,bool all_logits=true){
        require(!tokens.empty(),"empty forward");int start=position;history.insert(history.end(),tokens.begin(),tokens.end());Batch X;
        for(int t:tokens){require(t>=0&&t<129280,"token range");Vec e=w.at("token_embd.weight").row(t),x(4*D);for(int k=0;k<4;++k)std::copy(e.begin(),e.end(),x.begin()+k*D);X.push_back(std::move(x));}
        std::vector<std::array<float,4>> pre(X.size(),{1,0,0,0});std::vector<std::vector<int>> picks(X.size());std::vector<std::vector<bool>> candidates(X.size());int owner=-1;
        for(int l=0;l<40;++l){auto begin=std::chrono::steady_clock::now();std::string b="blk."+std::to_string(l)+".";bool compressed=l>=2;
            // model.py:1262-1270: Engram precedes this block; carry the previous FFN pre.
            if(l==1||l==14)engram(X,l,start);
            if(record_taps&&l>=dspark::TARGET0&&l<dspark::TARGET0+dspark::TAPS){   // after Engram, before the block
                if(taps.size()<size_t(start)+X.size())taps.resize(size_t(start)+X.size(),Vec(size_t(dspark::TAPS)*D));
                for(size_t r=0;r<X.size();++r){float* t=taps[size_t(start)+r].data()+size_t(l-dspark::TARGET0)*D;const float* x=X[r].data();
                    for(int i=0;i<D;++i)t[i]=(((x[i]+x[D+i])+x[2*D+i])+x[3*D+i])*0.25f;}}
            auto a=mixes(X,b,"attn");Batch x(X.size());for(size_t r=0;r<X.size();++r)x[r]=hc_pre(X[r],pre[r]);norm(x,w.small(b+"attn_norm.weight"));
            auto qr=project(b+"attn_q_a.weight",x);norm(qr,w.small(b+"attn_q_a_norm.weight"));auto q=project(b+"attn_q_b.weight",qr);
            auto kv=project(b+"attn_kv.weight",x);norm(kv,w.small(b+"attn_kv_a_norm.weight"));
            // model.py:1169-1183: only source layers append; consumers reuse their rows/picks.
            bool producer=l==2||l==8||l==14||l==20;bool index=producer||l==24||l==28||l==32||l==36;
            Batch cv,cg,iq,iw;Vec cn;if(producer){owner=l;cv=project(b+"attn_compressor_kv.weight",x);cn=w.small(b+"attn_compressor_norm.weight");if(l<20)cg=project(b+"attn_compressor_gate.weight",x);}
            if(index){iq=project(b+"indexer.attn_q_b.weight",qr);iw=project(b+"indexer.proj.weight",x);}
            Batch o(X.size(),Vec(32768));Vec sinks=w.small(b+"attn_sinks.weight");
            // Preserve per-position causality even when projections are batched: write one
            // ring row, complete its pool, select visible blocks, then attend before advancing.
            for(size_t r=0;r<X.size();++r){int p=start+r;
                rope(kv[r].data()+448,p,compressed);round_activation(kv[r].data(),512,Round::WindowFP8);state[l].ring.append(p,kv[r].data());
                if(producer){Vec c=state[l].compressor.append(p,cv[r].data(),l<20?cg[r].data():nullptr,cn.data());if(!c.empty()){
                    // model.py:537-549,752-759: index keys see the UNROTATED latent.
                    Batch key=project(b+"indexer.attn_k.weight",{c});norm(key,w.small(b+"indexer.k_norm.weight"));int cp=(int(state[l].compressed.size())/512)*(l<20?2:1);
                    rope(key[0].data()+64,cp,true);round_activation(key[0].data(),128,Round::IndexFP4);state[l].keys.insert(state[l].keys.end(),key[0].begin(),key[0].end());
                    rope(c.data()+448,cp,true);round_activation(c.data(),512,Round::CompressedFP4);state[l].compressed.insert(state[l].compressed.end(),c.begin(),c.end());}}
                if(index){int n=compressed_visible(p,l<20?2:1);for(int h=0;h<32;++h)rope(iq[r].data()+h*128+64,p,true);round_activation(iq[r].data(),4096,Round::IndexFP4);for(float& v:iw[r])v/=64;
                    Vec scores=indexer_score(iq[r].data(),iw[r].data(),state[owner].keys.data(),n);if(l==20)candidates[r]=select_candidate_blocks(scores);picks[r]=indexer_topk(scores,l>20?&candidates[r]:nullptr);}
                auto rows=state[l].ring.rows(p);if(compressed)for(int j:picks[r])rows.push_back(state[owner].compressed.data()+size_t(j)*512);
                #pragma omp parallel for schedule(static)
                for(int h=0;h<64;++h){float* query=q[r].data()+h*512;rope(query+448,p,compressed);Vec out=sparse_attn(query,rows,sinks[h]);rope(out.data()+448,p,compressed,true);std::copy(out.begin(),out.end(),o[r].begin()+h*512);}
                round_activation(o[r].data(),32768,Round::WindowFP8);
            }
            // model.py:784-791: eight block-diagonal 4096 -> 1024 projections.
            Batch z(X.size(),Vec(8192));for(int g=0;g<8;++g){Batch og;for(auto& row:o)og.emplace_back(row.begin()+g*4096,row.begin()+(g+1)*4096);auto zg=mm(w.at(b+"attn_output_a.weight"),og,0,g,8);for(size_t r=0;r<X.size();++r)std::copy(zg[r].begin(),zg[r].end(),z[r].begin()+g*1024);}
            auto y=project(b+"attn_output_b.weight",z);for(size_t r=0;r<X.size();++r)X[r]=hc_post(y[r],X[r],a[r]);
            // Attention produces the pre used by this FFN; this FFN produces next layer's.
            auto f=mixes(X,b,"ffn");for(size_t r=0;r<X.size();++r)x[r]=hc_pre(X[r],a[r].pre);norm(x,w.small(b+"ffn_norm.weight"));
            auto logits=project(b+"ffn_gate_inp.weight",x);Vec bias=w.small(b+"exp_probs_b.bias");std::vector<Routing> routes;for(auto& row:logits)routes.push_back(router(row,bias.data()));
            auto gate=project(b+"ffn_gate_shexp.weight",x),up=project(b+"ffn_up_shexp.weight",x);for(size_t r=0;r<X.size();++r)swiglu(gate[r].data(),up[r].data(),2304);y=project(b+"ffn_down_shexp.weight",gate);
            // model.py:888-906: group all rows by expert so each weight row is read once.
            for(int e=0;e<384;++e){std::vector<int> rr;Vec weights;Batch ex;
                for(size_t r=0;r<X.size();++r)for(size_t k=0;k<routes[r].ids.size();++k)if(routes[r].ids[k]==e){rr.push_back(r);weights.push_back(routes[r].weights[k]);ex.push_back(x[r]);}
                if(ex.empty())continue;auto eg=mm(w.at(b+"ffn_gate_exps.weight"),ex,e),eu=mm(w.at(b+"ffn_up_exps.weight"),ex,e);
                for(size_t r=0;r<ex.size();++r)swiglu(eg[r].data(),eu[r].data(),2304,weights[r]);auto ey=mm(w.at(b+"ffn_down_exps.weight"),eg,e);
                for(size_t r=0;r<rr.size();++r)for(int i=0;i<D;++i)y[rr[r]][i]+=ey[r][i];
            }
            for(size_t r=0;r<X.size();++r){X[r]=hc_post(y[r],X[r],f[r]);pre[r]=f[r].pre;}
            dump_rows(X,l,start);w.release();double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();std::fprintf(stderr,"position %d rows %zu layer %d %.3fs\n",start,X.size(),l,sec);
        }
        Batch h;for(size_t r=0;r<X.size();++r)if(all_logits||r+1==X.size())h.push_back(hc_pre(X[r],pre[r]));norm(h,w.small("output_norm.weight"));auto logits=project("output.weight",h);w.release();position+=tokens.size();return logits;
    }
};
template<class T>static void write(std::ofstream& f,T v){f.write(reinterpret_cast<const char*>(&v),sizeof(v));require(bool(f),"output write");}

// ---------------------------------------------------------------- ds41 WP11: DSpark after the trunk (--draft)
// The draft rounds of a teacher-forced pass: after the trunk has read the prompt and the teacher's tokens, every main
// position p of the continuation drafts the block [S[p+1], noise x 4] from the taps of positions <= p, and its drafts
// are held to the trunk's own greedy tokens g[q] (the argmax of the logits at q - 1, every position teacher-forced).
// A round counts where the anchor S[p+1] is the trunk's greedy token (a greedy decoder at context S[0..p] drafts from
// it). Draft i is accepted when it is g at its position and every draft before it was; the round stops being known (is
// censored) past an accepted position where the teacher S leaves g (the trunk's logits are for S's context, not the
// drafts'), or past the sequence's end. Inside the matched greedy prefix every round is exactly a greedy speculative round.
namespace dsp=fnx::ds41_ref::dspark;
static dsp::Mat mat_of(const Tensor& t){return {t.type,int(t.ne[0]),int(t.ne[1]),int(t.ne[2]),t.data};}
static float meta_float_array_all(const Weights& w,const char* key,int n){   // every value of an f32 array, which must agree
    auto* g=w.files.front()->meta;int64_t id=gguf_find_key(g,key);require(id>=0,"missing DSpark float array");
    require(gguf_get_kv_type(g,id)==GGUF_TYPE_ARRAY&&gguf_get_arr_type(g,id)==GGUF_TYPE_FLOAT32&&int(gguf_get_arr_n(g,id))==n,"DSpark float array shape");
    auto* v=static_cast<const float*>(gguf_get_arr_data(g,id));for(int i=1;i<n;++i)require(v[i]==v[0],"DSpark clamps differ by block");
    require(v[0]>0,"DSpark clamp");return v[0];
}
static dsp::Weights dspark_weights(const Weights& ds,const Weights& trunk){
    auto shape=[&](const Weights& src,const std::string& name,int64_t a,int64_t b=1,int64_t c=1){
        require(src.at(name).ne==std::array<int64_t,4>{a,b,c,1},("DSpark tensor shape: "+name).c_str());};
    {auto* g=ds.files.front()->meta;int64_t id=gguf_find_key(g,"general.architecture");
        require(id>=0&&std::string(gguf_get_val_str(g,id))=="dflash","DSpark: not a dflash GGUF");}
    dsp::Weights w;const float le=meta_float_array_all(ds,"dflash.swiglu_clamp_exp",dsp::BLOCKS),ls=meta_float_array_all(ds,"dflash.swiglu_clamp_shexp",dsp::BLOCKS);
    for(int b=0;b<dsp::BLOCKS;++b){dsp::Block& L=w.blk[b];const std::string p="blk."+std::to_string(b)+".";
        shape(ds,p+"attn_q_a.weight",dsp::DIM,dsp::QLR);shape(ds,p+"attn_q_b.weight",dsp::QLR,dsp::HEADS*dsp::HDIM);shape(ds,p+"attn_kv.weight",dsp::DIM,dsp::HDIM);
        shape(ds,p+"attn_output_a.weight",4096,dsp::GROUPS*dsp::OLR);shape(ds,p+"attn_output_b.weight",dsp::GROUPS*dsp::OLR,dsp::DIM);shape(ds,p+"ffn_gate_inp.weight",dsp::DIM,dsp::NEXP);
        shape(ds,p+"ffn_gate_exps.weight",dsp::DIM,dsp::FF,dsp::NEXP);shape(ds,p+"ffn_up_exps.weight",dsp::DIM,dsp::FF,dsp::NEXP);shape(ds,p+"ffn_down_exps.weight",dsp::FF,dsp::DIM,dsp::NEXP);
        shape(ds,p+"ffn_gate_shexp.weight",dsp::DIM,dsp::FF);shape(ds,p+"ffn_up_shexp.weight",dsp::DIM,dsp::FF);shape(ds,p+"ffn_down_shexp.weight",dsp::FF,dsp::DIM);
        L.attn_norm=ds.small(p+"attn_norm.weight");L.q_a_norm=ds.small(p+"attn_q_a_norm.weight");L.kv_norm=ds.small(p+"attn_kv_a_norm.weight");
        L.sinks=ds.small(p+"attn_sinks.weight");L.ffn_norm=ds.small(p+"ffn_norm.weight");L.router=ds.small(p+"ffn_gate_inp.weight");L.bias=ds.small(p+"exp_probs_b.bias");
        L.hc_attn_fn=ds.small(p+"hc_attn_fn.weight");L.hc_attn_scale=ds.small(p+"hc_attn_scale.weight");L.hc_attn_base=ds.small(p+"hc_attn_base.weight");
        L.hc_ffn_fn=ds.small(p+"hc_ffn_fn.weight");L.hc_ffn_scale=ds.small(p+"hc_ffn_scale.weight");L.hc_ffn_base=ds.small(p+"hc_ffn_base.weight");
        L.q_a=mat_of(ds.at(p+"attn_q_a.weight"));L.q_b=mat_of(ds.at(p+"attn_q_b.weight"));L.kv=mat_of(ds.at(p+"attn_kv.weight"));
        L.o_a=mat_of(ds.at(p+"attn_output_a.weight"));L.o_b=mat_of(ds.at(p+"attn_output_b.weight"));
        L.sh_gate=mat_of(ds.at(p+"ffn_gate_shexp.weight"));L.sh_up=mat_of(ds.at(p+"ffn_up_shexp.weight"));L.sh_down=mat_of(ds.at(p+"ffn_down_shexp.weight"));
        L.gate=mat_of(ds.at(p+"ffn_gate_exps.weight"));L.up=mat_of(ds.at(p+"ffn_up_exps.weight"));L.down=mat_of(ds.at(p+"ffn_down_exps.weight"));
        L.lim_exp=le;L.lim_sh=ls;}
    shape(ds,"fc.weight",dsp::TAPS*dsp::DIM,dsp::DIM);shape(ds,"markov_w1.weight",dsp::RANK,dsp::VOCAB);shape(ds,"markov_w2.weight",dsp::RANK,dsp::VOCAB);
    shape(ds,"conf_proj.weight",dsp::DIM+dsp::RANK);
    w.fc=mat_of(ds.at("fc.weight"));w.markov_w1=mat_of(ds.at("markov_w1.weight"));w.markov_w2=mat_of(ds.at("markov_w2.weight"));
    w.head=mat_of(trunk.at("output.weight"));w.embd=mat_of(trunk.at("token_embd.weight"));
    w.enc_norm=ds.small("enc.output_norm.weight");w.out_norm=ds.small("output_norm.weight");w.conf=ds.small("conf_proj.weight");
    return w;
}
// the rounds' outcome against the trunk's greedy tokens (see above): reached[i] / kept[i] for draft i (1-based)
struct DraftStats {long rounds=0,greedy_anchor=0,clean=0,reached[6]={},kept[6]={},clean_kept=0,teacher_match[6]={},teacher_n[6]={};};
static void draft_round(DraftStats& s,int p,const std::array<int,5>& o,const std::vector<int>& S,const std::vector<int>& g,int known){
    ++s.rounds;for(int i=1;i<=5;++i){size_t q=size_t(p+1+i);if(q<S.size()){++s.teacher_n[i];s.teacher_match[i]+=o[size_t(i-1)]==S[q];}}
    if(g[size_t(p+1)]!=S[size_t(p+1)])return;
    ++s.greedy_anchor;bool clean=true;for(int i=1;i<=5;++i){int q=p+1+i;clean=clean&&q<int(S.size())&&q<=known&&S[size_t(q)]==g[size_t(q)];}
    if(clean){++s.clean;int k=0;while(k<5&&o[size_t(k)]==S[size_t(p+2+k)])++k;s.clean_kept+=k;}
    for(int i=1;i<=5;++i){int q=p+1+i;if(q>=int(S.size())||q>known)return;++s.reached[i];
        if(o[size_t(i-1)]!=g[size_t(q)])return;++s.kept[i];if(S[size_t(q)]!=g[size_t(q)])return;}
}
static void draft_summary(const DraftStats& s,FILE* f){
    std::fprintf(f,"dspark rounds %ld, greedy anchors %ld, clean %ld\n",s.rounds,s.greedy_anchor,s.clean);
    double cum=1,tokens=1;for(int i=1;i<=5;++i){double a=s.reached[i]?double(s.kept[i])/s.reached[i]:0;cum*=a;tokens+=cum;
        std::fprintf(f,"dspark position %d: kept %ld of %ld (%.4f), cumulative %.4f, teacher match %ld of %ld\n",i,s.kept[i],s.reached[i],a,cum,s.teacher_match[i],s.teacher_n[i]);}
    std::fprintf(f,"dspark expected tokens a round %.3f (1 + accepted drafts %.3f); clean rounds' mean accepted %.3f\n",tokens,tokens-1,s.clean?double(s.clean_kept)/s.clean:0.0);
}
// S: the sequence (prompt, then the teacher's tokens); fed: its first `fed` tokens went through the trunk; g[q]: the
// trunk's argmax at position q - 1. Rounds from the prompt's last position to the last fed one
static void run_drafts(Model& model,const std::vector<int>& S,int fed,int prompt,const std::vector<int>& g,const std::string& dspark_path,
                       const std::string& out_path,int chunk,const std::string& dump_path){
    auto begin=std::chrono::steady_clock::now();
    model.w.release();Weights ds;ds.add(dspark_path);dsp::Weights w=dspark_weights(ds,model.w);
    require(int(model.taps.size())>=fed,"DSpark: taps for every fed position");
    // the rings: every position a round can read, each block's row (SPEC 10.3)
    const int first=std::max(0,prompt-dsp::WIN),n=fed-first;std::array<std::vector<Vec>,dsp::BLOCKS> ring;
    {std::vector<Vec> t(model.taps.begin()+first,model.taps.begin()+fed);std::vector<int> pos(static_cast<size_t>(n));for(int i=0;i<n;++i)pos[size_t(i)]=first+i;
        auto m=dsp::main_rows(w,t);for(int b=0;b<dsp::BLOCKS;++b)ring[size_t(b)]=dsp::ring_rows(w,b,m,pos);}
    std::fprintf(stderr,"dspark: seeded positions %d..%d (%.1fs)\n",first,fed-1,std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
    std::vector<int> ps;for(int p=prompt-1;p<fed&&p+1<int(S.size());++p)ps.push_back(p);
    auto round_of=[&](int p){dsp::Round r;r.pos=p;r.anchor=S[size_t(p+1)];for(int b=0;b<dsp::BLOCKS;++b)for(int j=std::max(0,p-dsp::WIN+1);j<=p;++j)r.ring[size_t(b)].push_back(ring[size_t(b)][size_t(j-first)].data());return r;};
    std::vector<dsp::Draft> drafts;
    for(size_t at=0;at<ps.size();at+=size_t(chunk)){std::vector<dsp::Round> rs;for(size_t i=at;i<std::min(ps.size(),at+size_t(chunk));++i)rs.push_back(round_of(ps[i]));
        auto d=dsp::draft(w,rs);drafts.insert(drafts.end(),d.begin(),d.end());ds.release();model.w.release();
        std::fprintf(stderr,"dspark: rounds %zu..%zu drafted (%.1fs)\n",at,at+rs.size()-1,std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());}
    std::ofstream f(out_path);require(bool(f),"open draft output");
    f<<"# p anchor greedy_anchor d1..d5 conf1..conf5 gap1..gap5 S[p+2..p+6] g[p+2..p+6] (-1: past the end)\n";DraftStats st;
    for(size_t k=0;k<ps.size();++k){int p=ps[k];const dsp::Draft& d=drafts[k];f<<p<<' '<<S[size_t(p+1)]<<' '<<g[size_t(p+1)];
        for(int v:d.token)f<<' '<<v;for(float v:d.conf)f<<' '<<v;for(float v:d.gap)f<<' '<<v;
        for(int i=2;i<=6;++i)f<<' '<<(size_t(p+i)<S.size()?S[size_t(p+i)]:-1);for(int i=2;i<=6;++i)f<<' '<<(p+i<=fed?g[size_t(p+i)]:-1);f<<'\n';
        draft_round(st,p,d.token,S,g,fed);}
    require(bool(f),"write draft output");draft_summary(st,stderr);
    if(!dump_path.empty()){   // the GPU test's input: six rounds spread over the continuation, their taps and the reference's drafts
        std::vector<size_t> pick;for(int i=0;i<6;++i)pick.push_back(ps.size()<=6?size_t(i)%ps.size():(ps.size()-1)*size_t(i)/5);
        int lo=INT32_MAX,hi=0;for(size_t k:pick){lo=std::min(lo,std::max(0,ps[k]-dsp::WIN+1));hi=std::max(hi,ps[k]);}
        std::ofstream o(dump_path,std::ios::binary);require(bool(o),"open DSpark dump");o.write("DSPK",4);write<int32_t>(o,int32_t(pick.size()));
        for(size_t k:pick){const dsp::Draft& d=drafts[k];write<int32_t>(o,ps[k]);write<int32_t>(o,S[size_t(ps[k]+1)]);
            for(int v:d.token)write<int32_t>(o,v);for(float v:d.conf)write<float>(o,v);for(float v:d.gap)write<float>(o,v);}
        write<int32_t>(o,lo);write<int32_t>(o,hi-lo+1);for(int q=lo;q<=hi;++q)o.write(reinterpret_cast<const char*>(model.taps[size_t(q)].data()),sizeof(float)*model.taps[size_t(q)].size());
        require(bool(o),"write DSpark dump");std::fprintf(stderr,"dspark: dumped %zu rounds and taps of positions %d..%d to %s\n",pick.size(),lo,hi,dump_path.c_str());}
}
static std::vector<int> read_prompt(const std::string& path){std::ifstream f(path,std::ios::binary);require(bool(f),"open prompt");uint32_t n=0,nd=0;f.read(reinterpret_cast<char*>(&n),4);require(n==6,"prompt name length");char name[6];f.read(name,6);require(std::string(name,6)=="tokens","prompt record name");f.read(reinterpret_cast<char*>(&nd),4);require(nd==1,"prompt rank");int64_t count=0;f.read(reinterpret_cast<char*>(&count),8);require(count>0&&count<=1048576,"prompt size");Vec x(count);f.read(reinterpret_cast<char*>(x.data()),4*count);require(bool(f),"truncated prompt");std::vector<int> ids;for(float v:x){require(std::isfinite(v)&&v>=0&&v<129280&&v==std::floor(v),"prompt token");ids.push_back(int(v));}return ids;}
struct Lgr {std::ofstream f;std::streampos steps_at;int steps=0;
    Lgr(const std::string& path,const std::vector<int>& prompt):f(path,std::ios::binary){require(bool(f),"open lgr");f.write("LGR1",4);write<uint32_t>(f,64);write<int32_t>(f,prompt.size());for(int i:prompt)write<int32_t>(f,i);steps_at=f.tellp();write<int32_t>(f,0);}
    void append(const Vec& logits,int taken){auto ids=topk(logits,64);require(ids.size()==64,"lgr vocabulary");float mx=logits[ids[0]],sum=0;for(float v:logits){require(std::isfinite(v),"nonfinite logits");sum+=std::exp(v-mx);}write<int32_t>(f,taken);write<float>(f,mx+std::log(sum));for(int i:ids){write<int32_t>(f,i);write<float>(f,logits[i]);}++steps;auto end=f.tellp();f.seekp(steps_at);write<int32_t>(f,steps);f.seekp(end);f.flush();}
};
int main(int argc,char** argv){try{
    if(argc<4){std::fprintf(stderr,"usage: ds41_ref MODELS_ROOT PROMPT.bin OUT.lgr [--main DIR] [--dense-q8 0|1] [--decode N] [--teacher IDS.bin] [--batch N] [--threads N] [--gemm-activation f32|fp8] [--dump PREFIX --positions P,P,...] [--draft OUT.txt [--dspark FILE] [--draft-chunk N] [--dump-draft FILE]]\nDefault: teacher-forced logits for each prompt position. --teacher scores a continuation; --decode generates greedily. Dumps use refio records.\n--main: another GGUF of the model in place of UD-Q4_K_XL (its shards, not the Engram tables'). --dense-q8 1: its dense matrices rounded to Q8_0 as the engine loads them.\n--draft (with --teacher): DSpark drafts from every continuation position, held to the trunk's greedy tokens (ds41 WP11).\n");return 2;}
    int decode=0,batch=1024,threads=18,draft_chunk=128;std::string teacher,dump,draft_out,dspark_path,dump_draft,main_dir;std::set<int> positions;
    i_quant=[](int type)->Decode{return ggml_get_type_traits(ggml_type(type))->to_float;};
    for(int i=4;i<argc;++i){std::string arg=argv[i];require(i+1<argc,"missing option value");std::string value=argv[++i];if(arg=="--decode")decode=std::stoi(value);else if(arg=="--batch")batch=std::stoi(value);else if(arg=="--threads")threads=std::stoi(value);else if(arg=="--gemm-activation"){require(value=="f32"||value=="fp8","GEMM activation mode");fp8_gemm_inputs=value=="fp8";}else if(arg=="--main")main_dir=value;else if(arg=="--dense-q8"){require(value=="0"||value=="1","--dense-q8: 0 or 1");dense_q8=value=="1";}else if(arg=="--teacher")teacher=value;else if(arg=="--draft")draft_out=value;else if(arg=="--dspark")dspark_path=value;else if(arg=="--draft-chunk")draft_chunk=std::stoi(value);else if(arg=="--dump-draft")dump_draft=value;else if(arg=="--dump")dump=value;else if(arg=="--positions"){size_t at=0;do{size_t end=value.find(',',at);positions.insert(std::stoi(value.substr(at,end-at)));if(end==std::string::npos)break;at=end+1;}while(true);}else throw std::runtime_error("unknown option: "+arg);}
    require(decode>=0&&batch>0&&batch<=4096&&threads>0&&threads<=18,"invalid run limits");require(!(decode&&!teacher.empty()),"choose decode or teacher");omp_set_num_threads(threads);
    require(draft_out.empty()||!teacher.empty(),"--draft needs --teacher");require(draft_chunk>0&&draft_chunk<=1024,"--draft-chunk");
    if(dspark_path.empty())dspark_path=std::string(argv[1])+"/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf";
    auto begin=std::chrono::steady_clock::now();auto ids=read_prompt(argv[2]);Model model(argv[1],main_dir);model.dump=dump;model.dump_positions=positions;model.record_taps=!draft_out.empty();Lgr out(argv[3],ids);Vec last;
    std::vector<int> greedy;   // ds41 WP11: greedy[q], the trunk's argmax at position q - 1
    auto work=ids;std::vector<int> expected;int prefix=0;bool mismatch=false;
    // A causal batched pass has the same conditional logits as one-token decode.
    // Equality to every teacher token proves greedy equality up to the first mismatch.
    if(!teacher.empty()){expected=read_prompt(teacher);work.insert(work.end(),expected.begin(),expected.end()-1);}
    for(size_t at=0;at<work.size();at+=batch){size_t end=std::min(work.size(),at+batch);auto logits=model.forward(std::vector<int>(work.begin()+at,work.begin()+end),!decode);last=logits.back();
        if(!decode){greedy.resize(end+1,-1);for(size_t r=0;r<logits.size();++r)greedy[at+r+1]=topk(logits[r],1)[0];}
        if(!decode)for(size_t r=0;r<logits.size();++r){size_t p=at+r;
            if(expected.empty())out.append(logits[r],p+1<ids.size()?ids[p+1]:topk(logits[r],1)[0]);
            else if(p+1>=ids.size()){size_t j=p+1-ids.size();auto top=topk(logits[r],2);out.append(logits[r],expected[j]);
                if(!mismatch){if(top[0]==expected[j])++prefix;else{mismatch=true;std::fprintf(stderr,"first difference %zu expected %d got %d top2_gap %.9g expected_gap %.9g\n",j,expected[j],top[0],logits[r][top[0]]-logits[r][top[1]],logits[r][top[0]]-logits[r][expected[j]]);}}}}
    }
    if(!expected.empty())std::fprintf(stderr,"matched greedy prefix %d / %zu (batched teacher-forced comparison)\n",prefix,expected.size());
    if(!draft_out.empty()){std::vector<int> S=ids;S.insert(S.end(),expected.begin(),expected.end());run_drafts(model,S,int(work.size()),int(ids.size()),greedy,dspark_path,draft_out,draft_chunk,dump_draft);}
    for(int j=0;j<decode;++j){auto top=topk(last,2);int token=top[0];out.append(last,token);std::printf("%d\n",token);std::fflush(stdout);std::fprintf(stderr,"decode %d id %d top2_gap %.9g\n",j,token,last[top[0]]-last[top[1]]);if(token==1)break;if(j+1<decode)last=model.forward({token},false).back();}
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);std::fprintf(stderr,"elapsed %.3fs peak_RSS_KiB %ld steps %d\n",std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count(),usage.ru_maxrss,out.steps);std::fprintf(stderr,"cpu_user_s %.3f cpu_system_s %.3f major_faults %ld\n",usage.ru_utime.tv_sec+usage.ru_utime.tv_usec/1e6,usage.ru_stime.tv_sec+usage.ru_stime.tv_usec/1e6,usage.ru_majflt);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"ds41_ref: %s\n",e.what());return 1;}}
