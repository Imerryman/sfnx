#include "../src/ds41_ref.hpp"
#include "ggml.h"
#include <cstdio>
#include <random>
#include <omp.h>
using namespace fnx::ds41_ref;
static void check(bool ok,const char* msg){require(ok,msg);}
static void near(float x,float y,float tol,const char* msg){if(!(std::abs(x-y)<=tol)){std::fprintf(stderr,"%s: %.9g != %.9g\n",msg,x,y);throw std::runtime_error(msg);}}
static void dequant_test(){
    std::mt19937 rng(1441);
    i_quant=[](int type)->Decode{return ggml_get_type_traits(ggml_type(type))->to_float;};
    for(int type:{0,1,30,8,14,39,16,17,18,21,22}) {
        auto q=quant(type);int n=256*8;check(q.block==ggml_blck_size(ggml_type(type))&&size_t(q.bytes)==ggml_type_size(ggml_type(type)),"a type's block");std::vector<uint8_t> data(n/q.block*q.bytes);Vec got(n),ref(n);
        for(int trial=0;trial<32;++trial){for(auto& c:data)c=rng();
            // Finite scales and scalars; exercise signs, subnormals and all packed codes.
            if(type==0)for(int i=0;i<n;++i){float v=float(int(rng()%20001)-10000)/32;std::memcpy(data.data()+4*i,&v,4);}
            if(type==1||type==30)for(int i=0;i<n;++i){uint16_t v=uint16_t(rng());if(type==1 && (v&0x7c00)==0x7c00)v^=0x400;if(type==30 && (v&0x7f80)==0x7f80)v^=0x80;std::memcpy(data.data()+2*i,&v,2);}
            if(type==8||type==14||is_i_quant(type))for(int b=0;b<n/q.block;++b){uint16_t h=uint16_t(0x1800+rng()%0x4000);std::memcpy(data.data()+b*q.bytes+(type==14?208:0),&h,2);}
            if(type==39)for(int b=0;b<n/32;++b)data[b*17]=uint8_t(rng()%245);
            dequant(type,data.data(),got.data(),n);
            auto* tr=ggml_get_type_traits(ggml_type(type));check(tr,"ggml missing type");if(type==0)std::memcpy(ref.data(),data.data(),n*4);else{check(tr->to_float,"ggml missing decoder");tr->to_float(data.data(),ref.data(),n);}
            for(int i=0;i<n;++i)if(got[i]!=ref[i]){std::fprintf(stderr,"dequant type %d trial %d index %d: %.9g != %.9g\n",type,trial,i,got[i],ref[i]);throw std::runtime_error("dequant mismatch");}
        }std::printf("dequant type %d: 65536 values equal ggml\n",type);
    }
}
static void hc_test(){
    std::mt19937 rng(41);std::uniform_real_distribution<float> u(-1,1);float m[24],b[24],s[]={.1f,.2f,.3f};
    for(int t=0;t<100;++t){for(int i=0;i<24;++i){m[i]=u(rng);b[i]=u(rng);}auto a=hc_split_sinkhorn(m,s,b);
        for(int j=0;j<4;++j){float row=0,col=0;for(int k=0;k<4;++k){row+=a.comb[4*j+k];col+=a.comb[4*k+j];}near(row,1,3e-6,"Sinkhorn row");near(col,1,3e-6,"Sinkhorn column");}
    }
    HCMix a; a.post={1,2,3,4};for(int j=0;j<4;++j)a.comb[4*j+(j+1)%4]=1;
    Vec X={1,10,100,1000},y={2};auto z=hc_post(y,X,a);check(z==Vec({1002,5,16,108}),"HC source/destination orientation");
    check(hc_pre(X,{1,0,0,0})==Vec({1}),"initial lagged pre");
}
static void boundary_test(){
    WindowRing ring(1);for(int p=0;p<260;++p){float v[512]={float(p)};ring.append(p,v);auto rows=ring.rows(p);check(rows.size()==size_t(std::min(p+1,128)),"window length");near(*rows.front(),float(std::max(0,p-127)),0,"window oldest");near(*rows.back(),v[0],0,"window self");}
    for(int r:{1,2,3,8}){Compressor c(r,2);int emitted=0;for(int p=0;p<260;++p){float v[]={float(p+1),float(p+2)},g[]={float(p%3),-float(p%3)};Vec out=c.append(p,v,g,nullptr);if(!out.empty())++emitted;check(emitted==compressed_visible(p,r),"compression visibility");check(out.empty()==bool((p+1)%r),"compression completion");}}
}
static void attention_test(){
    // Independent double-precision dense softmax vs scored/selected path, up to 512 blocks.
    const int d=8;Vec q(d),keys(512*d),w={1},iq(d,1);for(int i=0;i<d;++i)q[i]=float(i)/d;
    for(size_t i=0;i<keys.size();++i)keys[i]=std::sin(float(i)*.13f);
    for(int n:{0,1,127,128,129,511,512}){auto scores=indexer_score(iq.data(),w.data(),keys.data(),n,1,d);auto cand=select_candidate_blocks(scores);auto ids=indexer_topk(scores,&cand);
        check(ids.size()==size_t(n),"all <=512 selected");std::vector<const float*> rows;for(int i:ids)rows.push_back(keys.data()+i*d);
        float sink=.7f;auto o=sparse_attn(q.data(),rows,sink,d);double den=std::exp(double(sink));std::vector<double> ref(d);
        for(int j=0;j<n;++j){double s=0;for(int i=0;i<d;++i)s+=double(q[i])*keys[j*d+i];double e=std::exp(s/std::sqrt(double(d)));den+=e;for(int i=0;i<d;++i)ref[i]+=e*keys[j*d+i];}
        for(int i=0;i<d;++i)near(o[i],float(ref[i]/den),2e-6,"dense sparse");}
    float z=0,v=4;auto o=sparse_attn(&z,{&v},std::log(3.f),1);near(o[0],1,1e-6,"sink denominator only");
    Vec scores(25,1);scores[0]=10;auto c=select_candidate_blocks(scores,1,8);for(int j=0;j<25;++j)check(c[j]==(j>=24),"newest candidate block forced");
    scores={2,3,3,1};check(topk(scores,2)==std::vector<int>({1,2}),"topk tie lower index");
}
static void batch_linear_test(){
    constexpr int in=256,out=13;Vec weights(in*out);std::vector<Vec> x(7,Vec(in));
    for(int i=0;i<in*out;++i)weights[i]=std::sin(float(i)*.037f)*.2f;
    for(size_t r=0;r<x.size();++r)for(int k=0;k<in;++k)x[r][k]=std::cos(float(k)*.13f+float(r));
    for(int threads:{1,18}){omp_set_num_threads(threads);auto got=batch_linear(0,weights.data(),in,out,x);
        for(size_t r=0;r<x.size();++r){auto expected=linear(x[r],weights.data(),out);for(int j=0;j<out;++j)near(got[r][j],expected[j],2e-5f*(1+std::abs(expected[j])),"batched matrix vs scalar");}}
}
static void numeric_test(){
    Vec v={3,4};rmsnorm(v.data(),nullptr,2);near(dot(v.data(),v.data(),2)/2,1,2e-7,"RMS statistic");
    float bias[]={100,0,0};auto r=router({-4,3,2},bias,2);check(r.ids==std::vector<int>({0,1}),"router biased selection");
    near(r.weights[0]+r.weights[1],1.5f,2e-7,"router scale");check(r.weights[0]<r.weights[1],"router unbiased weights");
    float gate[]={-20,20,2},up[]={20,-20,3};swiglu(gate,up,3,.5f);
    near(gate[0],-20*sigmoid(-20)*10*.5f,1e-10,"gate not clamped below");near(gate[1],10*sigmoid(10)*-10*.5f,1e-5,"up and upper gate clamps");
    near(round_grid(.25f,true),0,0,"E2M1 tie even zero");near(round_grid(.75f,true),1,0,"E2M1 tie even one");near(round_grid(5,true),4,0,"E2M1 tie even four");
    for(auto kind:{Round::WindowFP8,Round::CompressedFP4,Round::IndexFP4}){
        Vec row(512);for(int i=0;i<512;++i)row[i]=std::sin(float(i))*.3f;round_activation(row.data(),512,kind);auto once=row;round_activation(row.data(),512,kind);check(row==once,"activation grid idempotent");
        std::fill(row.begin(),row.end(),0);round_activation(row.data(),512,kind);for(float x:row)check(x==0&&std::isfinite(x),"zero quant group");}
    float values[]={1,3,2,4},scores[]={0,0,0,0};Compressor c(2,2);check(c.append(0,values,scores,nullptr).empty(),"partial pool");auto pooled=c.append(1,values+2,scores+2,nullptr);
    Vec expected={1.5f,3.5f};rmsnorm(expected.data(),nullptr,2);for(int i=0;i<2;++i)near(pooled[i],expected[i],1e-7,"channel softmax pool");
    uint64_t mul[]={3,5,7,9},primes[24],offsets[24];for(int j=0;j<24;++j){primes[j]=101+j;offsets[j]=1000*j;}
    auto hash=engram_hash({1,2,3,4},mul,primes,offsets);uint64_t h=3;for(int k=1;k<4;++k){h^=uint64_t(k+1)*mul[k];for(int j=0;j<8;++j)check(hash[(k-1)*8+j]==h%primes[(k-1)*8+j]+offsets[(k-1)*8+j],"Engram hash offsets");}
    auto lookup=engram_lookup(hash,[](uint64_t id){return Vec(256,float(id));});near(lookup[256],float(hash[1]),0,"Engram lookup order");
    Vec X(8,0);float keys[8]={},value[2]={2,-4},weight[8]={};engram_gate(X,keys,value,weight);
    for(int k=0;k<4;++k){near(X[k*2],2*sigmoid(.001f),1e-7,"Engram gate minimum");near(X[k*2+1],-4*sigmoid(.001f),2e-7,"Engram value broadcast");}
}
static void rope_test(){
    // ggml's CPU RoPE operation, not a transcription of its constants.
    ggml_init_params ip{1<<20,nullptr,false};auto* ctx=ggml_init(ip);check(ctx,"ggml init");
    float max_rope_error=0;
    for(bool compressed:{false,true})for(int p:{0,1,127,128,129,65536}){
        auto* x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,64,1,1);auto* pos=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
        Vec a(64);for(int i=0;i<64;++i)a[i]=std::sin(float(i));std::memcpy(x->data,a.data(),256);std::memcpy(pos->data,&p,4);
        auto* y=ggml_rope_ext(ctx,x,pos,nullptr,64,0,65536,compressed?160000.f:10000.f,compressed?1.f/16:1.f,compressed?1.f:0.f,compressed?1.f/(1.f+.1f*std::log(16.f)):1.f,32.f,1.f);
        // CPU backend lives separately; evaluate the graph there.
        auto* graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
        extern void ds41_compute(ggml_cgraph*);ds41_compute(graph);
        rope(a.data(),p,compressed);for(int i=0;i<64;++i){max_rope_error=std::max(max_rope_error,std::abs(a[i]-static_cast<float*>(y->data)[i]));near(a[i],static_cast<float*>(y->data)[i],p<1000?3e-5f:.015f,"ggml rope");}
        rope(a.data(),p,compressed,true);for(int i=0;i<64;++i)near(a[i],std::sin(float(i)),3e-6,"inverse rope");
    }std::printf("ggml RoPE max absolute error %.9g (independent F32 frequency construction)\n",max_rope_error);ggml_free(ctx);
}
#include "ggml-cpu.h"
void ds41_compute(ggml_cgraph* g){auto plan=ggml_graph_plan(g,1,nullptr);std::vector<uint8_t> work(plan.work_size);plan.work_data=work.data();check(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"ggml graph compute");}
int main(){try{omp_set_num_threads(18);dequant_test();hc_test();boundary_test();attention_test();numeric_test();batch_linear_test();rope_test();std::puts("ds41_ref_test: PASS");return 0;}catch(const std::exception& e){std::fprintf(stderr,"ds41_ref_test: FAIL: %s\n",e.what());return 1;}}
