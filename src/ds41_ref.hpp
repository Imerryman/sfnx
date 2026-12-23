// Scalar, CUDA-free DeepSeek-V4.1 operations. Shapes are row-major [out][in].
// Citations name the pinned official ref/ds41-hf/inference_{model,kernel,engram}.py.
// F32 intermediates follow the spec's Maya comparison convention; no implicit BF16 casts.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fnx::ds41_ref {
using Vec = std::vector<float>;
inline void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
inline float bits_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t load16(const uint8_t* p) { uint16_t u; std::memcpy(&u,p,2); return u; }
inline float f16(uint16_t h) {
    unsigned s=h>>15, e=(h>>10)&31, m=h&1023;
    if (!e) return std::copysign(std::ldexp(float(m),-24),s ? -1.f : 1.f);
    return bits_float((s<<31) | (e==31 ? 0x7f800000u : (e+112)<<23) | (m<<13));
}
struct Quant { int block, bytes; };
inline Quant quant(int type) {
    switch(type) { case 0:return {1,4}; case 1:case 30:return {1,2}; case 8:return {32,34};
        case 14:return {256,210}; case 39:return {32,17};
        case 16:return {256,66}; case 17:return {256,74}; case 18:return {256,98}; case 21:return {256,110}; case 22:return {256,82};
        default:throw std::runtime_error("ds41_ref: unsupported weight type"); }
}
// IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S: ggml's own decoder, handed in by the program that reads such a file. Its tables are not repeated here.
inline bool is_i_quant(int type) { return type==16||type==17||type==18||type==21||type==22; }
using Decode = void (*)(const void* blocks, float* y, int64_t n);
inline Decode (*i_quant)(int type) = nullptr;
inline float e2m1(unsigned q) {
    constexpr float v[]={0,.5,1,1.5,2,3,4,6}; return (q&8) ? -v[q&7] : v[q&7];
}
// GGUF storage, not the checkpoint's activation quantizers (kernel.py:40-204).
inline void dequant(int type, const void* data, float* y, size_t n) {
    const auto q=quant(type); require(n%q.block==0,"dequant: incomplete block");
    if(is_i_quant(type)) { require(i_quant,"dequant: no decoder for i-quants"); i_quant(type)(data,y,int64_t(n)); return; }
    const auto* p=static_cast<const uint8_t*>(data);
    for(size_t b=0;b<n/size_t(q.block);++b,p+=q.bytes,y+=q.block) {
        if(type==0) std::memcpy(y,p,4);
        else if(type==1) *y=f16(load16(p));
        else if(type==30) *y=bits_float(uint32_t(load16(p))<<16);
        else if(type==8) { float d=f16(load16(p)); for(int i=0;i<32;++i)y[i]=d*float(int8_t(p[i+2])); }
        else if(type==39) {
            // ggml E8M0 uses half the usual scale with its doubled E2M1 LUT.
            float d=bits_float(uint32_t(p[0])<<23);
            if(!p[0]) d=std::ldexp(1.f,-127);
            for(int i=0;i<16;++i) { y[i]=d*e2m1(p[i+1]&15); y[i+16]=d*e2m1(p[i+1]>>4); }
        } else {
            float d=f16(load16(p+208));
            for(int half=0;half<2;++half)for(int k=0;k<4;++k)for(int i=0;i<32;++i) {
                int low=p[64*half+32*(k&1)+i]; low=k>=2?low>>4:low&15;
                int v=(low | (((p[128+32*half+i]>>(2*k))&3)<<4))-32;
                y[128*half+32*k+i]=d*float(int8_t(p[192+8*half+2*k+i/16]))*float(v);
            }
        }
    }
}
inline float dot(const float* a,const float* b,int n) { float s=0; for(int i=0;i<n;++i)s+=a[i]*b[i]; return s; }
inline Vec linear(const Vec& x,const float* w,int out) {
    Vec y(out); for(int i=0;i<out;++i)y[i]=dot(x.data(),w+size_t(i)*x.size(),int(x.size())); return y;
}
// Batched CPU harness helper: four output rows share each input load. Each weight
// row is decoded once for the entire batch. Ordinary scalar C++ without OpenMP;
// the CPU harness enables OpenMP/SIMD, with only F32 reduction-order differences.
inline std::vector<Vec> batch_linear(int type,const void* data,int in,int out,const std::vector<Vec>& x) {
    auto q=quant(type);require(in>0&&in%q.block==0&&out>0&&!x.empty(),"batch linear geometry");
    for(const auto& row:x)require(row.size()==size_t(in),"batch linear input width");
    size_t rb=size_t(in/q.block)*q.bytes;const auto* bytes=static_cast<const uint8_t*>(data);
    std::vector<Vec> y(x.size(),Vec(out));
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        Vec weights(size_t(4)*in);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for(int tile=0;tile<(out+3)/4;++tile){
            int j=4*tile,count=std::min(4,out-j);
            for(int h=0;h<count;++h)dequant(type,bytes+size_t(j+h)*rb,weights.data()+size_t(h)*in,in);
            const float* a=weights.data();const float* b=a+in;const float* c=b+in;const float* d=c+in;
            for(size_t r=0;r<x.size();++r){
                if(count==4){float s0=0,s1=0,s2=0,s3=0;const float* v=x[r].data();
#ifdef _OPENMP
                    #pragma omp simd reduction(+:s0,s1,s2,s3)
#endif
                    for(int k=0;k<in;++k){float z=v[k];s0+=a[k]*z;s1+=b[k]*z;s2+=c[k]*z;s3+=d[k]*z;}
                    y[r][j]=s0;y[r][j+1]=s1;y[r][j+2]=s2;y[r][j+3]=s3;
                }else for(int h=0;h<count;++h)y[r][j+h]=dot(x[r].data(),weights.data()+size_t(h)*in,in);
            }
        }
    }
    return y;
}
// model.py:289-302. Statistics and reduction deliberately F32, eps 1e-20.
inline void rmsnorm(float* x,const float* w,int n,float eps=1e-20f) {
    float r=1/std::sqrt(dot(x,x,n)/n+eps); for(int i=0;i<n;++i)x[i]*=r*(w?w[i]:1.f);
}
inline float sigmoid(float x) { return x>=0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x)); }
struct HCMix { std::array<float,4> pre{},post{}; std::array<float,16> comb{}; };
// kernel.py:406-462: rows are sources, columns destinations. pre is NOT normalized.
inline HCMix hc_split_sinkhorn(const float* m,const float* scale,const float* base,int iters=20,float eps=1e-6f) {
    require(iters>0,"Sinkhorn needs iterations"); HCMix a;
    for(int j=0;j<4;++j) {
        a.pre[j]=sigmoid(m[j]*scale[0]+base[j])+eps;
        a.post[j]=2*sigmoid(m[4+j]*scale[1]+base[4+j]);
        float mx=-INFINITY,s=0;
        for(int k=0;k<4;++k)mx=std::max(mx,a.comb[4*j+k]=m[8+4*j+k]*scale[2]+base[8+4*j+k]);
        for(int k=0;k<4;++k)s+=(a.comb[4*j+k]=std::exp(a.comb[4*j+k]-mx));
        for(int k=0;k<4;++k)a.comb[4*j+k]=a.comb[4*j+k]/s+eps;
    }
    for(int t=0;t<iters;++t) {
        if(t)for(int j=0;j<4;++j){float s=eps;for(int k=0;k<4;++k)s+=a.comb[4*j+k];for(int k=0;k<4;++k)a.comb[4*j+k]/=s;}
        for(int k=0;k<4;++k){float s=eps;for(int j=0;j<4;++j)s+=a.comb[4*j+k];for(int j=0;j<4;++j)a.comb[4*j+k]/=s;}
    } return a;
}
// model.py:950-968. Caller carries lagged pre across sublayers (model.py:978-995).
inline HCMix hc_mixes(const Vec& X,const float* fn,const float* scale,const float* base) {
    Vec m=linear(X,fn,24); float r=1/std::sqrt(dot(X.data(),X.data(),int(X.size()))/X.size()+1e-20f);
    for(float& v:m)v*=r; return hc_split_sinkhorn(m.data(),scale,base);
}
inline Vec hc_pre(const Vec& X,const std::array<float,4>& pre) {
    require(X.size()%4==0,"hc_pre shape"); size_t d=X.size()/4; Vec y(d);
    for(int k=0;k<4;++k)for(size_t i=0;i<d;++i)y[i]+=pre[k]*X[k*d+i]; return y;
}
inline Vec hc_post(const Vec& y,const Vec& X,const HCMix& a) {
    size_t d=y.size(); require(X.size()==4*d,"hc_post shape"); Vec z(X.size());
    for(int k=0;k<4;++k)for(size_t i=0;i<d;++i){float v=a.post[k]*y[i];for(int j=0;j<4;++j)v+=a.comb[4*j+k]*X[j*d+i];z[k*d+i]=v;}return z;
}
// model.py:368-406, 681-699: adjacent pairs in the last 64 dims, no mscale.
inline std::array<float,32> rope_freqs(bool compressed) {
    std::array<float,32> f{}; for(int i=0;i<32;++i) {
        float v=1/std::pow(compressed?160000.f:10000.f,float(2*i)/64);
        float ramp=std::clamp(float(i-15)/10,0.f,1.f); f[i]=compressed?v*(1-ramp)+v/16*ramp:v;
    } return f;
}
inline void rope(float* tail,int pos,bool compressed,bool inverse=false) {
    auto f=rope_freqs(compressed); for(int i=0;i<32;++i) {
        float a=float(pos)*f[i],c=std::cos(a),s=std::sin(a)*(inverse?-1:1),x=tail[2*i],y=tail[2*i+1];
        tail[2*i]=x*c-y*s;tail[2*i+1]=x*s+y*c;
    }
}
inline float e4m3(unsigned c) { int e=c>>3,m=c&7;return e?std::ldexp(1+float(m)/8,e-7):std::ldexp(float(m),-9); }
// kernel.py:40-204. Positive grids are ordered, allowing explicit nearest-even ties.
inline float round_grid(float x,bool fp4) {
    float a=std::abs(x),best=INFINITY,value=0; unsigned code=0;
    unsigned lo=0,hi=fp4?7:126;
    while(lo<hi){unsigned mid=(lo+hi)/2;float v=fp4?e2m1(mid):e4m3(mid);if(v<a)lo=mid+1;else hi=mid;}
    for(unsigned c=(lo?lo-1:0);c<=lo;++c) {float v=fp4?e2m1(c):e4m3(c),err=std::abs(v-a);
        if(err<best || (err==best && !(c&1))){best=err;value=v;code=c;} }
    (void)code;return std::copysign(value,x);
}
// kernel.py:22-33 takes ceil(log2) from the exponent field, which is exact for normal p.
// std::exp2(std::ceil(std::log2(p))) in F32 is not: log2 rounds back to exactly k while it stays
// under half an ulp of k, so it keeps the scale 2^k for p up to 33 floats above 2^k at |k|=126
// (where the index grid works; the band is empty for |k|<=4) and then clamps amax at 6*2^k.
// frexp reads the same exponent field, agrees with the device's ilogbf everywhere, and leaves no
// libm rounding to chase between hosts. The amax floors keep p >= 2^-126, so p is normal and
// finite: the field's zero exponent (subnormal p, which kernel.py answers with 2^-126) cannot come.
inline int log2_ceil(float p){int e;return std::frexp(p,&e)==0.5f?e-1:e;}
enum class Round { WindowFP8, CompressedFP4, IndexFP4 };
inline void round_activation(float* x,int n,Round kind) {
    bool fp4=kind!=Round::WindowFP8, e4scale=kind==Round::CompressedFP4; int block=e4scale?16:32;
    require(n%block==0,"activation block shape");
    for(int j=0;j<n;j+=block){float a=fp4?(e4scale?6*std::ldexp(1.f,-9):6*std::ldexp(1.f,-126)):1e-4f;
        for(int i=0;i<block;++i)a=std::max(a,std::abs(x[j+i]));
        float s=e4scale?round_grid(a/6,false):std::ldexp(1.f,log2_ceil(a/(fp4?6:448)));
        for(int i=0;i<block;++i)x[j+i]=round_grid(std::clamp(x[j+i]/s,fp4?-6.f:-448.f,fp4?6.f:448.f),fp4)*s;
    }
}
// model.py:409-426,701-721. Write before attend; return absolute positions oldest first.
struct WindowRing {
    int width,next=0; Vec data; explicit WindowRing(int d=512):width(d),data(128*d){}
    void append(int p,const float* row){require(p==next,"noncontiguous window append");std::copy_n(row,width,data.data()+size_t(p%128)*width);++next;}
    std::vector<const float*> rows(int p) const {require(p==next-1,"window query must follow append");std::vector<const float*> r;
        for(int j=std::max(0,p-127);j<=p;++j)r.push_back(data.data()+size_t(j%128)*width);return r;}
};
inline int compressed_visible(int p,int ratio){require(p>=0&&ratio>0,"compression visibility");return (p+1)/ratio;}
// model.py:429-485. Pool separately per channel, preserve partial groups across chunks.
struct Compressor {
    int ratio,width,next=0; Vec values,scores;
    Compressor(int r,int d=512):ratio(r),width(d),values(r*d),scores(r*d){require(r>0,"compression ratio");}
    Vec append(int p,const float* v,const float* g,const float* norm) {
        require(p==next++,"noncontiguous compressor append");int slot=p%ratio;
        std::copy_n(v,width,values.data()+slot*width); if(ratio>1){require(g,"compressor gate missing");std::copy_n(g,width,scores.data()+slot*width);}
        if((p+1)%ratio)return {};Vec c(width);
        for(int i=0;i<width;++i){if(ratio==1)c[i]=v[i];else{float mx=-INFINITY,s=0;for(int j=0;j<ratio;++j)mx=std::max(mx,scores[j*width+i]);
            for(int j=0;j<ratio;++j){float w=std::exp(scores[j*width+i]-mx);s+=w;c[i]+=values[j*width+i]*w;}c[i]/=s;}}
        rmsnorm(c.data(),norm,width);return c;
    }
};
// model.py:551-581. weights_proj(x) is scaled by 1/64 by the caller.
inline Vec indexer_score(const float* q,const float* weights,const float* keys,int rows,int heads=32,int d=128) {
    Vec s(rows);for(int j=0;j<rows;++j)for(int h=0;h<heads;++h)s[j]+=weights[h]*std::max(0.f,dot(q+h*d,keys+size_t(j)*d,d));return s;
}
inline std::vector<int> topk(const Vec& s,int k) {
    require(k>=0,"negative topk");std::vector<int> ids(s.size());std::iota(ids.begin(),ids.end(),0);
    auto cmp=[&](int a,int b){return s[a]>s[b] || (s[a]==s[b]&&a<b);};k=std::min(k,int(s.size()));
    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),cmp);ids.resize(k);return ids;
}
// model.py:584-611. Newest block is forced in, including a partially filled block.
inline std::vector<bool> select_candidate_blocks(const Vec& s,int k=2048,int block=8) {
    require(block>0,"candidate block size");Vec scores((s.size()+block-1)/block,-INFINITY);
    for(size_t j=0;j<s.size();++j)scores[j/block]=std::max(scores[j/block],s[j]);
    if(!scores.empty())scores.back()=INFINITY;std::vector<bool> keep(s.size());
    for(int b:topk(scores,k))if(scores[b]>-INFINITY)for(int j=b*block;j<std::min(int(s.size()),(b+1)*block);++j)keep[j]=true;return keep;
}
inline std::vector<int> indexer_topk(Vec scores,const std::vector<bool>* candidates=nullptr,int k=512) {
    if(candidates){require(candidates->size()==scores.size(),"candidate shape");for(size_t i=0;i<scores.size();++i)if(!(*candidates)[i])scores[i]=-INFINITY;}
    auto ids=topk(scores,k);ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i){return scores[i]==-INFINITY;}),ids.end());
    std::sort(ids.begin(),ids.end());return ids;
}
// kernel.py:310-403. F32 analytic oracle; sink contributes denominator only.
inline Vec sparse_attn(const float* q,const std::vector<const float*>& rows,float sink,int d=512) {
    Vec o(d),s(rows.size());float mx=sink;for(size_t j=0;j<rows.size();++j)mx=std::max(mx,s[j]=dot(q,rows[j],d)/std::sqrt(float(d)));
    float den=std::exp(sink-mx);for(size_t j=0;j<rows.size();++j){float w=std::exp(s[j]-mx);den+=w;for(int i=0;i<d;++i)o[i]+=w*rows[j][i];}
    for(float& x:o)x/=den;return o;
}
// model.py:771-791: q LoRA and block-diagonal grouped output LoRA.
inline Vec q_lora(const Vec& x,const float* a,const float* norm,const float* b,int rank=1280,int heads=64,int d=512) {
    Vec qr=linear(x,a,rank);rmsnorm(qr.data(),norm,rank);return linear(qr,b,heads*d);
}
inline Vec grouped_output_lora(const Vec& o,const float* a,const float* b,int groups=8,int rank=1024,int out=5120) {
    require(o.size()%groups==0,"output groups");int d=int(o.size())/groups;Vec z(groups*rank);
    for(int g=0;g<groups;++g)for(int j=0;j<rank;++j)z[g*rank+j]=dot(o.data()+g*d,a+size_t(g*rank+j)*d,d);return linear(z,b,out);
}
struct Routing { std::vector<int> ids; Vec weights; };
// model.py:813-837: bias selects, unbiased scores scale; softplus uses threshold 20.
inline Routing router(const Vec& logits,const float* bias,int k=6,float scale=1.5f) {
    Vec s(logits.size()),selection(logits.size());for(size_t i=0;i<s.size();++i){float x=logits[i];s[i]=std::sqrt(x>20?x:std::log1p(std::exp(x)));selection[i]=s[i]+bias[i];}
    Routing r{topk(selection,k),{}};float sum=1e-20f;for(int i:r.ids)sum+=s[i];for(int i:r.ids)r.weights.push_back(s[i]/sum*scale);return r;
}
// model.py:853-865: route weight is applied BEFORE down projection/activation rounding.
inline void swiglu(float* gate,const float* up,int n,float weight=1,float limit=10) {
    for(int i=0;i<n;++i){float g=std::min(gate[i],limit),u=std::clamp(up[i],-limit,limit);gate[i]=g*sigmoid(g)*u*weight;}
}
inline Vec expert(const Vec& x,const float* gate,const float* up,const float* down,int ff=2304,float weight=1) {
    Vec a=linear(x,gate,ff),b=linear(x,up,ff);swiglu(a.data(),b.data(),ff,weight);return linear(a,down,int(x.size()));
}
// inference_engram.py:157-184: current id first; caller supplies mapped pad and lookback ids.
inline std::array<uint64_t,24> engram_hash(const std::array<uint64_t,4>& tokens,const uint64_t* multipliers,const uint64_t* primes,const uint64_t* offsets) {
    std::array<uint64_t,24> rows{};uint64_t h=tokens[0]*multipliers[0];for(int i=1;i<4;++i){h^=tokens[i]*multipliers[i];for(int j=0;j<8;++j)rows[(i-1)*8+j]=h%primes[(i-1)*8+j]+offsets[(i-1)*8+j];}return rows;
}
// model.py:319-334. A reader callback keeps the 161 GB tables mmap-backed;
// it decodes only the 24 selected rows, never materializes the table.
template<class ReadRow> inline Vec engram_lookup(const std::array<uint64_t,24>& ids,ReadRow read_row) {
    Vec values(6144);
    for(int j=0;j<24;++j){Vec row=read_row(ids[j]);require(row.size()==256,"Engram lookup row width");std::copy(row.begin(),row.end(),values.begin()+256*j);}
    return values;
}
// model.py:888-906: the shared expert has unit weight, routed outputs are already weighted.
inline Vec moe_sum(Vec shared,const std::vector<Vec>& routed) {
    for(const Vec& row:routed){require(row.size()==shared.size(),"expert output width");for(size_t i=0;i<row.size();++i)shared[i]+=row[i];}
    return shared;
}
// model.py:347-365: GGUF engram_gate stores the product q_weight*k_weight.
inline void engram_gate(Vec& X,const float* keys,const float* value,const float* weight) {
    int d=int(X.size())/4;for(int k=0;k<4;++k){float* h=X.data()+k*d;const float* key=keys+k*d;float v=0;
        for(int i=0;i<d;++i)v+=h[i]*weight[k*d+i]*key[i];v/=std::sqrt(dot(h,h,d)/d+1e-20f)*std::sqrt(dot(key,key,d)/d+1e-20f)*std::sqrt(float(d));
        float gate=sigmoid(std::copysign(std::sqrt(std::max(std::abs(v),1e-6f)),v));for(int i=0;i<d;++i)h[i]+=gate*value[i];}
}
inline Vec head(const Vec& X,const std::array<float,4>& pre,const float* norm,const float* output,int vocab=129280) {
    Vec h=hc_pre(X,pre);rmsnorm(h.data(),norm,int(h.size()));return linear(h,output,vocab);
}

// ---------------------------------------------------------------- DSpark, the block drafter (ds41 WP11)
// SPEC-DS41 section 10, from the official inference/model.py:1022-1159 (DSparkAttention, DSparkMarkovHead,
// DSparkConfidenceHead, DSparkBlock), 1210-1216 (its blocks share the trunk's embedding and head) and 1277-1285
// (forward_spec). Batched over draft rounds (a round: one lane's block of 5 rows), every weight row decoded once for all
// rounds' rows, as the CPU harness's trunk does. F32 as the rest of this file; with Weights::q8 it also rounds every
// quantized GEMM's input to q8_1 as the card does (src/ds41_kernels.cu, q8_put), the GPU test's exact emulation.
namespace dspark {
constexpr int BLOCKS = 3, BLOCK = 5, NOISE = 128799, RANK = 256, NEXP = 128, TOPK = 3, TAPS = 3, TARGET0 = 37;
constexpr int DIM = 5120, HDIM = 512, HEADS = 64, QLR = 1280, GROUPS = 8, OLR = 1024, FF = 2304, VOCAB = 129280, WIN = 128;

// a matrix as the GGUF stores it: ggml type, ne0 (values a row), ne1 (rows), ne2 (experts)
struct Mat {
    int type = 0, in = 0, out = 0, n = 1;
    const void* data = nullptr;
    size_t row_bytes() const { const Quant q = quant(type); return size_t(in / q.block) * size_t(q.bytes); }
    const uint8_t* row(int expert, int r) const {
        return static_cast<const uint8_t*>(data) + (size_t(expert) * size_t(out) + size_t(r)) * row_bytes();
    }
};
// x times rows [r0, r0 + rows) of expert e's matrix
inline std::vector<Vec> mat_rows(const Mat& m, const std::vector<Vec>& x, int e = 0, int r0 = 0, int rows = -1) {
    if (rows < 0) rows = m.out - r0;
    require(m.data && e >= 0 && e < m.n && r0 >= 0 && rows > 0 && r0 + rows <= m.out, "DSpark matrix slice");
    return batch_linear(m.type, m.row(e, r0), m.in, rows, x);
}
// f32 to f16 bits, to nearest even (as __float2half), subnormals and overflow included
inline uint16_t half_bits(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    const int e = int(exp) - 112;   // f16's biased exponent
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = sign | (uint32_t(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(h);
}
// the card's q8_1 rows read back: per 32 values d = amax / 127, q = round(v / d), the value q * f16(d)
inline void q8_roundtrip(float* x, int n) {
    require(n % 32 == 0, "q8_1 rows of whole blocks");
    for (int j = 0; j < n; j += 32) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(x[j + i]));
        const float d = amax / 127.0f, dh = f16(half_bits(d));
        for (int i = 0; i < 32; ++i) x[j + i] = amax == 0.0f ? 0.0f : std::round(x[j + i] / d) * dh;
    }
}
template <class F> inline void par_for(int n, F f) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int i = 0; i < n; ++i) f(i);
}

struct Block {
    Vec attn_norm, q_a_norm, kv_norm, sinks, ffn_norm, router, bias;
    Vec hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
    Mat q_a, q_b, kv, o_a, o_b, sh_gate, sh_up, sh_down, gate, up, down;
    float lim_exp = 10, lim_sh = 10;
};
struct Weights {
    Block blk[BLOCKS];
    Mat fc, markov_w1, markov_w2;   // fc: main_proj [5120][15360]; the Markov head's embed and head [129280][256]
    Mat head, embd;                 // the trunk's output.weight and token_embd (model.py:1210-1216)
    Vec enc_norm, out_norm, conf;   // main_norm, mtp.2.norm, the confidence head's proj [5376]
    float scale = 1.5f;             // the routed weights after normalizing
    bool q8 = false;                // round every quantized GEMM's input to q8_1, as the card does
};
// a quantized GEMM as the card runs it: its input rows rounded to q8_1 first (Weights::q8)
inline std::vector<Vec> mm(const Weights& w, const Mat& m, const std::vector<Vec>& x, int e = 0, int r0 = 0, int rows = -1) {
    if (!w.q8) return mat_rows(m, x, e, r0, rows);
    std::vector<Vec> q = x;
    for (Vec& r : q) q8_roundtrip(r.data(), int(r.size()));
    return mat_rows(m, q, e, r0, rows);
}

// SPEC 10.3, model.py:1131-1133, 1046-1049: every main position's row m = rmsnorm(main_proj t, main_norm), t the
// stream means entering the target layers 37, 38, 39 side by side [rows][3 x 5120]; shared by the three blocks
inline std::vector<Vec> main_rows(const Weights& w, const std::vector<Vec>& taps) {
    for (const Vec& t : taps) require(t.size() == size_t(TAPS * DIM), "DSpark taps: 3 x 5120 a row");
    std::vector<Vec> m = mm(w, w.fc, taps);
    for (Vec& r : m) rmsnorm(r.data(), w.enc_norm.data(), DIM);
    return m;
}
// block b's ring row of each main row at its position: fp8round32(rope_pos(kv_norm(wkv m))), theta 10000 plain
inline std::vector<Vec> ring_rows(const Weights& w, int b, const std::vector<Vec>& m, const std::vector<int>& pos) {
    require(m.size() == pos.size(), "DSpark ring rows: a position a row");
    std::vector<Vec> kv = mm(w, w.blk[b].kv, m);
    for (size_t r = 0; r < kv.size(); ++r) {
        rmsnorm(kv[r].data(), w.blk[b].kv_norm.data(), HDIM);
        rope(kv[r].data() + HDIM - 64, pos[r], false);
        round_activation(kv[r].data(), HDIM, ds41_ref::Round::WindowFP8);
    }
    return kv;
}

// a round: one lane's block. pos: its last main position (seeded); anchor: the trunk's token at pos + 1; each block's
// ring rows for positions max(0, pos - 127) .. pos (any order: attention is over the set)
struct Round {
    int pos = 0, anchor = 0;
    std::array<std::vector<const float*>, BLOCKS> ring;
};
struct Draft {
    std::array<int, BLOCK> token{};    // o_1 .. o_5, the drafts for positions pos + 2 .. pos + 6
    std::array<float, BLOCK> conf{};   // confidence logits: sigmoid is the predicted acceptance of token[i]
    std::array<float, BLOCK> gap{};    // each step's top-2 gap of the biased logits (near ties)
    std::vector<Vec> hidden;           // the rows' h = hc_pre(X, pre) after block 2 (keep_hidden)
    std::vector<Vec> logits;           // the rows' logits, the Markov bias added (keep_hidden)
    std::array<std::array<std::array<int, TOPK>, BLOCK>, BLOCKS> picks{};   // each block's picks a row, the router's order
    std::array<std::array<float, BLOCK>, BLOCKS> pick_gap{};                // its last pick's biased score less the next's
    std::array<std::vector<Vec>, BLOCKS> x_attn, y_ffn;   // each block's rows after its attention's write, its FFN output (keep_hidden)
};

// MoE.forward (model.py:891-906) with DSpark's Gate (128 experts, top 3, sqrt-softplus, normalized, x scale)
inline std::vector<Vec> moe(const Weights& w, const Block& L, const std::vector<Vec>& x, std::vector<std::array<int, TOPK>>* picks = nullptr,
                            std::vector<float>* gaps = nullptr) {
    const int T = int(x.size());
    std::vector<Routing> routes(static_cast<size_t>(T));
    if (picks) picks->assign(size_t(T), {});
    if (gaps) gaps->assign(size_t(T), 0.0f);
    par_for(T, [&](int t) {
        const Vec lg = linear(x[size_t(t)], L.router.data(), NEXP);
        routes[size_t(t)] = router(lg, L.bias.data(), TOPK, w.scale);
        if (picks)
            for (int k = 0; k < TOPK; ++k) (*picks)[size_t(t)][size_t(k)] = routes[size_t(t)].ids[size_t(k)];
        if (gaps) {
            Vec sel(static_cast<size_t>(NEXP));
            for (int i = 0; i < NEXP; ++i) sel[size_t(i)] = std::sqrt(lg[size_t(i)] > 20 ? lg[size_t(i)] : std::log1p(std::exp(lg[size_t(i)]))) + L.bias[size_t(i)];
            const std::vector<int> ids = topk(sel, TOPK + 1);
            (*gaps)[size_t(t)] = sel[size_t(ids[TOPK - 1])] - sel[size_t(ids[TOPK])];
        }
    });
    std::vector<Vec> g = mm(w, L.sh_gate, x), u = mm(w, L.sh_up, x);
    for (int t = 0; t < T; ++t) swiglu(g[size_t(t)].data(), u[size_t(t)].data(), FF, 1.0f, L.lim_sh);
    std::vector<Vec> y = mm(w, L.sh_down, g);
    for (int e = 0; e < NEXP; ++e) {
        std::vector<int> rr;
        Vec wt;
        std::vector<Vec> ex;
        for (int t = 0; t < T; ++t)
            for (size_t k = 0; k < routes[size_t(t)].ids.size(); ++k)
                if (routes[size_t(t)].ids[k] == e) rr.push_back(t), wt.push_back(routes[size_t(t)].weights[k]), ex.push_back(x[size_t(t)]);
        if (ex.empty()) continue;
        std::vector<Vec> eg = mm(w, L.gate, ex, e), eu = mm(w, L.up, ex, e);
        for (size_t j = 0; j < ex.size(); ++j) swiglu(eg[j].data(), eu[j].data(), FF, wt[j], L.lim_exp);
        std::vector<Vec> ey = mm(w, L.down, eg, e);
        for (size_t j = 0; j < rr.size(); ++j)
            for (int i = 0; i < DIM; ++i) y[size_t(rr[j])][size_t(i)] += ey[j][size_t(i)];
    }
    return y;
}

// The draft's state between steps: each row's four streams X, the pre its next read collapses with, its position
struct State {
    std::vector<Vec> X;
    std::vector<std::array<float, 4>> pre;
    std::vector<int> pos;
};
// forward_embed (model.py:1131-1138): [anchor, noise x 4] at positions pos + 1 .. pos + 5, each row's embedding in the
// 4 streams, pre one-hot (make_identity_pre_mix)
inline State embed(const Weights& w, const std::vector<Round>& rounds) {
    const int R = int(rounds.size()), T = R * BLOCK;
    require(R > 0, "DSpark: no rounds");
    for (const Round& r : rounds) {
        require(r.pos >= 0 && r.anchor >= 0 && r.anchor < VOCAB, "DSpark round: position and anchor");
        for (int b = 0; b < BLOCKS; ++b) require(int(r.ring[size_t(b)].size()) == std::min(WIN, r.pos + 1), "DSpark round: its ring rows");
    }
    State s;
    s.X.assign(size_t(T), Vec(size_t(4 * DIM)));
    s.pre.assign(size_t(T), {1, 0, 0, 0});
    s.pos.assign(size_t(T), 0);
    Vec noise(DIM), y(DIM);
    dequant(w.embd.type, w.embd.row(0, NOISE), noise.data(), DIM);
    for (int r = 0; r < R; ++r) {
        dequant(w.embd.type, w.embd.row(0, rounds[size_t(r)].anchor), y.data(), DIM);
        for (int i = 0; i < BLOCK; ++i) {
            const Vec& e = i ? noise : y;
            for (int k = 0; k < 4; ++k) std::copy(e.begin(), e.end(), s.X[size_t(r * BLOCK + i)].begin() + k * DIM);
            s.pos[size_t(r * BLOCK + i)] = rounds[size_t(r)].pos + 1 + i;
        }
    }
    return s;
}
// the attention sublayer (DSparkAttention, model.py:1060-1077, inside Block.forward's hyper-connections): from the
// block's input rows s.X and the previous FFN's pre, its output y and this sublayer's mixes a (a.pre: the FFN's read;
// a.post / a.comb: the write of y). Every query attends to its round's ring rows and all 5 block rows
struct AttnOut {
    std::vector<Vec> y;
    std::vector<HCMix> a;
};
inline AttnOut attention(const Weights& w, int b, const std::vector<Round>& rounds, const State& s) {
    const Block& L = w.blk[b];
    const int T = int(s.X.size());
    require(T == int(rounds.size()) * BLOCK && int(s.pre.size()) == T && int(s.pos.size()) == T, "DSpark attention: a state of the rounds' rows");
    AttnOut out;
    out.a.resize(size_t(T));
    std::vector<Vec> x(static_cast<size_t>(T));
    par_for(T, [&](int t) {
        out.a[size_t(t)] = hc_mixes(s.X[size_t(t)], L.hc_attn_fn.data(), L.hc_attn_scale.data(), L.hc_attn_base.data());
        x[size_t(t)] = hc_pre(s.X[size_t(t)], s.pre[size_t(t)]);
        rmsnorm(x[size_t(t)].data(), L.attn_norm.data(), DIM);
    });
    std::vector<Vec> qr = mm(w, L.q_a, x);
    for (Vec& v : qr) rmsnorm(v.data(), L.q_a_norm.data(), QLR);
    std::vector<Vec> q = mm(w, L.q_b, qr), kv = mm(w, L.kv, x);
    for (int t = 0; t < T; ++t) {
        rmsnorm(kv[size_t(t)].data(), L.kv_norm.data(), HDIM);
        rope(kv[size_t(t)].data() + HDIM - 64, s.pos[size_t(t)], false);
        round_activation(kv[size_t(t)].data(), HDIM, ds41_ref::Round::WindowFP8);
    }
    std::vector<Vec> o(size_t(T), Vec(size_t(HEADS * HDIM)));
    par_for(T * HEADS, [&](int th) {
        const int t = th / HEADS, h = th % HEADS, r = t / BLOCK;
        float* qh = q[size_t(t)].data() + size_t(h) * HDIM;
        rope(qh + HDIM - 64, s.pos[size_t(t)], false);
        std::vector<const float*> rows = rounds[size_t(r)].ring[size_t(b)];
        for (int j = 0; j < BLOCK; ++j) rows.push_back(kv[size_t(r * BLOCK + j)].data());
        Vec oh = sparse_attn(qh, rows, L.sinks[size_t(h)]);
        rope(oh.data() + HDIM - 64, s.pos[size_t(t)], false, true);
        std::copy(oh.begin(), oh.end(), o[size_t(t)].begin() + size_t(h) * HDIM);
    });
    for (Vec& v : o) round_activation(v.data(), HEADS * HDIM, ds41_ref::Round::WindowFP8);
    std::vector<Vec> z(size_t(T), Vec(size_t(GROUPS * OLR)));
    for (int g = 0; g < GROUPS; ++g) {
        std::vector<Vec> og(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) og[size_t(t)].assign(o[size_t(t)].begin() + g * 4096, o[size_t(t)].begin() + (g + 1) * 4096);
        std::vector<Vec> zg = mm(w, L.o_a, og, 0, g * OLR, OLR);
        for (int t = 0; t < T; ++t) std::copy(zg[size_t(t)].begin(), zg[size_t(t)].end(), z[size_t(t)].begin() + g * OLR);
    }
    out.y = mm(w, L.o_b, z);
    return out;
}
// the FFN sublayer (MoE.forward, model.py:891-906): from the rows after the attention's write X and that attention's
// pre, its output y, its mixes f (f.pre: the next block's read), the picks and their margins
struct FfnOut {
    std::vector<Vec> y;
    std::vector<HCMix> f;
    std::vector<std::array<int, TOPK>> picks;
    std::vector<float> gap;
};
inline FfnOut ffn(const Weights& w, int b, const std::vector<Vec>& X, const std::vector<std::array<float, 4>>& pre) {
    const Block& L = w.blk[b];
    const int T = int(X.size());
    FfnOut out;
    out.f.resize(size_t(T));
    std::vector<Vec> x(static_cast<size_t>(T));
    par_for(T, [&](int t) {
        out.f[size_t(t)] = hc_mixes(X[size_t(t)], L.hc_ffn_fn.data(), L.hc_ffn_scale.data(), L.hc_ffn_base.data());
        x[size_t(t)] = hc_pre(X[size_t(t)], pre[size_t(t)]);
        rmsnorm(x[size_t(t)].data(), L.ffn_norm.data(), DIM);
    });
    out.y = moe(w, L, x, &out.picks, &out.gap);
    return out;
}
// what a block leaves for a test: its rows after its attention's write, its FFN output, its picks and their margins
struct BlockTrace {
    std::vector<Vec> x_attn, y_ffn;
    std::vector<std::array<int, TOPK>> picks;
    std::vector<float> gap;
};
// one DSpark block (Block.forward, model.py:970-996): s.X becomes the rows after the FFN's write, s.pre that FFN's pre
inline BlockTrace block(const Weights& w, int b, const std::vector<Round>& rounds, State& s) {
    const int T = int(s.X.size());
    AttnOut at = attention(w, b, rounds, s);
    for (int t = 0; t < T; ++t) s.X[size_t(t)] = hc_post(at.y[size_t(t)], s.X[size_t(t)], at.a[size_t(t)]);
    std::vector<std::array<float, 4>> pa(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) pa[size_t(t)] = at.a[size_t(t)].pre;
    FfnOut ff = ffn(w, b, s.X, pa);
    BlockTrace tr;
    tr.x_attn = s.X;
    for (int t = 0; t < T; ++t) {
        s.X[size_t(t)] = hc_post(ff.y[size_t(t)], s.X[size_t(t)], ff.f[size_t(t)]);
        s.pre[size_t(t)] = ff.f[size_t(t)].pre;
    }
    tr.y_ffn = std::move(ff.y);
    tr.picks = std::move(ff.picks);
    tr.gap = std::move(ff.gap);
    return tr;
}
// forward_head (model.py:1140-1159): h = hc_pre(X, the last FFN's pre); logits = head(rmsnorm(h, mtp.2.norm)); token by
// token the Markov bias of the previous token added before the argmax (temperature 0); confidence = proj([h; embed])
inline std::vector<Draft> head(const Weights& w, const std::vector<Round>& rounds, const State& s, bool keep_hidden = false) {
    const int R = int(rounds.size()), T = R * BLOCK;
    require(int(s.X.size()) == T, "DSpark head: a state of the rounds' rows");
    std::vector<Vec> h(static_cast<size_t>(T)), xn(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        h[size_t(t)] = hc_pre(s.X[size_t(t)], s.pre[size_t(t)]);
        xn[size_t(t)] = h[size_t(t)];
        rmsnorm(xn[size_t(t)].data(), w.out_norm.data(), DIM);
    }
    std::vector<Vec> logits = mm(w, w.head, xn);
    std::vector<Draft> out(static_cast<size_t>(R));
    std::vector<int> cur(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) cur[size_t(r)] = rounds[size_t(r)].anchor;
    for (int i = 0; i < BLOCK; ++i) {
        std::vector<Vec> e(static_cast<size_t>(R), Vec(static_cast<size_t>(RANK)));
        for (int r = 0; r < R; ++r) dequant(w.markov_w1.type, w.markov_w1.row(0, cur[size_t(r)]), e[size_t(r)].data(), RANK);
        const std::vector<Vec> bias = mat_rows(w.markov_w2, e);   // unquantized on the card too
        for (int r = 0; r < R; ++r) {
            const int t = r * BLOCK + i;
            Vec& zl = logits[size_t(t)];
            int best = 0;
            float b1 = -INFINITY, b2 = -INFINITY;
            for (int v = 0; v < VOCAB; ++v) {
                const float sv = zl[size_t(v)] += bias[size_t(r)][size_t(v)];
                if (sv > b1) b2 = b1, b1 = sv, best = v;
                else if (sv > b2) b2 = sv;
            }
            out[size_t(r)].token[size_t(i)] = best;
            out[size_t(r)].gap[size_t(i)] = b1 - b2;
            out[size_t(r)].conf[size_t(i)] = dot(w.conf.data(), h[size_t(t)].data(), DIM) + dot(w.conf.data() + DIM, e[size_t(r)].data(), RANK);
            cur[size_t(r)] = best;
        }
    }
    if (keep_hidden)
        for (int r = 0; r < R; ++r) {
            out[size_t(r)].hidden.assign(h.begin() + r * BLOCK, h.begin() + (r + 1) * BLOCK);
            out[size_t(r)].logits.assign(logits.begin() + r * BLOCK, logits.begin() + (r + 1) * BLOCK);
        }
    return out;
}
// forward_spec at start_pos > 0 for a batch of rounds: embed, the three blocks, the head
inline std::vector<Draft> draft(const Weights& w, const std::vector<Round>& rounds, bool keep_hidden = false) {
    State s = embed(w, rounds);
    std::array<BlockTrace, BLOCKS> tr;
    for (int b = 0; b < BLOCKS; ++b) tr[size_t(b)] = block(w, b, rounds, s);
    std::vector<Draft> out = head(w, rounds, s, keep_hidden);
    for (size_t r = 0; r < out.size(); ++r)
        for (int b = 0; b < BLOCKS; ++b) {
            for (int i = 0; i < BLOCK; ++i) {
                out[r].picks[size_t(b)][size_t(i)] = tr[size_t(b)].picks[r * BLOCK + size_t(i)];
                out[r].pick_gap[size_t(b)][size_t(i)] = tr[size_t(b)].gap[r * BLOCK + size_t(i)];
            }
            if (keep_hidden) {
                out[r].x_attn[size_t(b)].assign(tr[size_t(b)].x_attn.begin() + r * BLOCK, tr[size_t(b)].x_attn.begin() + (r + 1) * BLOCK);
                out[r].y_ffn[size_t(b)].assign(tr[size_t(b)].y_ffn.begin() + r * BLOCK, tr[size_t(b)].y_ffn.begin() + (r + 1) * BLOCK);
            }
        }
    return out;
}
} // namespace dspark
} // namespace fnx::ds41_ref
