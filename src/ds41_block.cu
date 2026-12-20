#include "ds41_block.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <set>
#include <string>
namespace fnx::ds41 {
namespace {
void check(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
}
template<class T>T* DsBlockSource::alloc(size_t n){T* p=nullptr;check(cudaMalloc(&p,n*sizeof(T)),"DSpark allocation");allocations_.emplace_back(p,[device=device_](void* q){cudaSetDevice(device);cudaFree(q);});return p;}
DsBlockSource::DsBlockSource(const Gguf& ds,const Gguf& main,int device,int n,cudaStream_t stream)
    :device_(device),nlanes_(n),stream_(stream){
    if(n<1||n>DS_LANES)throw std::runtime_error("DSpark: 1..6 lanes");
    check(cudaSetDevice(device_),"DSpark device");
    weights_=std::make_unique<DsparkDev>(ds,main);
    w_=weights_->w;init();
}
DsBlockSource::DsBlockSource(const DsparkW& weights,int device,int n,cudaStream_t stream)
    :device_(device),nlanes_(n),stream_(stream),w_(weights){
    if(n<1||n>DS_LANES||weights.v0!=0||weights.v1!=VOCAB)throw std::runtime_error("DSpark: full head, 1..6 lanes required");
    check(cudaSetDevice(device_),"DSpark device");init();
}
void DsBlockSource::init(){
    const int n=nlanes_;
    rings=alloc<ds41_attn::Window>(size_t(n)*DS_BLOCKS*DS_RING);
    lanes=alloc<DsLane>(n);std::vector<DsLane> host(n);
    for(int l=0;l<n;++l)for(int b=0;b<DS_BLOCKS;++b)host[l].ring[b]=rings+(l*DS_BLOCKS+b)*DS_RING;
    check(cudaMemcpy(lanes,host.data(),n*sizeof(DsLane),cudaMemcpyHostToDevice),"DSpark lanes");
    check(cudaMemset(rings,0,size_t(n)*DS_BLOCKS*DS_RING*sizeof(*rings)),"DSpark clear");
    scratch_=dspark_scratch(alloc<char>(dspark_scratch_bytes()));dspark_prepare(scratch_);
    taps=alloc<float>(DS_SEED_ROWS*DS_TAP_W);tap=alloc<float>(DS_SEED_ROWS*N);
    seed_rows=alloc<DsSeedRow>(DS_SEED_ROWS);reqs_=alloc<DsReq>(DS_LANES);
    tokens_=alloc<int>(DS_ROWS);confidence_=alloc<float>(DS_ROWS);
    values_=alloc<float>(DS_ROWS*TOPK_N);indices_=alloc<int>(DS_ROWS*TOPK_N);
    zero_=alloc<int>(DS_ROWS);pen_=alloc<float>(DS_ROWS*3);
    check(cudaMemset(zero_,0,DS_ROWS*4),"DSpark penalty counts");
    std::vector<float> pen(DS_ROWS*3);for(int i=0;i<DS_ROWS;++i)pen[i*3]=1;
    check(cudaMemcpy(pen_,pen.data(),pen.size()*4,cudaMemcpyHostToDevice),"DSpark penalties");
}
DsBlockSource::~DsBlockSource(){cudaSetDevice(device_);cudaStreamSynchronize(stream_);for(auto g:graphs_)if(g)cudaGraphExecDestroy(g);allocations_.clear();weights_.reset();}
void DsBlockSource::reset(int lane){if(lane<0||lane>=nlanes_)throw std::runtime_error("DSpark reset: invalid lane");check(cudaMemsetAsync(rings+lane*DS_BLOCKS*DS_RING,0,DS_BLOCKS*DS_RING*sizeof(*rings),stream_),"DSpark reset");}
void DsBlockSource::seed(int T){dspark_seed(w_,lanes,seed_rows,T,taps,scratch_,stream_);}
std::vector<BlockDraft> DsBlockSource::draft(const std::vector<BlockRequest>& requests){
    const int L=int(requests.size());if(L<1||L>DS_LANES)throw std::runtime_error("DSpark: 1..6 requests");
    check(cudaSetDevice(device_),"DSpark device");std::vector<DsReq> rq;std::set<int> seen;
    for(auto r:requests){if(r.lane<0||r.lane>=nlanes_||r.pos<0||r.anchor<0||r.anchor>=VOCAB||!seen.insert(r.lane).second)throw std::runtime_error("DSpark: invalid request");rq.push_back({r.lane,r.pos,r.anchor});}
    check(cudaMemcpyAsync(reqs_,rq.data(),L*sizeof(DsReq),cudaMemcpyHostToDevice,stream_),"DSpark requests");
    if(!graphs_[L]){
        check(cudaStreamSynchronize(stream_),"DSpark capture sync");
        check(cudaStreamBeginCapture(stream_,cudaStreamCaptureModeThreadLocal),"DSpark capture");
        check(cudaMemsetAsync(scratch_.err,0,4,stream_),"DSpark errors");
        dspark_draft(w_,lanes,reqs_,L,tokens_,confidence_,scratch_,stream_);
        top_tokens(scratch_.logits,VOCAB,L*DS_BLOCK,0,zero_,zero_,zero_,1,pen_,values_,indices_,scratch_.err,stream_);
        cudaGraph_t graph=nullptr;check(cudaStreamEndCapture(stream_,&graph),"DSpark capture end");
        auto result=cudaGraphInstantiate(&graphs_[L],graph,nullptr,nullptr,0);cudaGraphDestroy(graph);check(result,"DSpark graph");
    }
    check(cudaGraphLaunch(graphs_[L],stream_),"DSpark launch");
    std::vector<int> ids(L*DS_BLOCK),idx(L*DS_BLOCK*TOPK_N);std::vector<float> cf(ids.size()),v(idx.size());unsigned err=0;
    check(cudaMemcpyAsync(ids.data(),tokens_,ids.size()*4,cudaMemcpyDeviceToHost,stream_),"DSpark tokens");
    check(cudaMemcpyAsync(cf.data(),confidence_,cf.size()*4,cudaMemcpyDeviceToHost,stream_),"DSpark confidence");
    check(cudaMemcpyAsync(idx.data(),indices_,idx.size()*4,cudaMemcpyDeviceToHost,stream_),"DSpark candidates");
    check(cudaMemcpyAsync(v.data(),values_,v.size()*4,cudaMemcpyDeviceToHost,stream_),"DSpark logits");
    check(cudaMemcpyAsync(&err,scratch_.err,4,cudaMemcpyDeviceToHost,stream_),"DSpark error");
    check(cudaStreamSynchronize(stream_),"DSpark finish");if(err)throw std::runtime_error("DSpark: device error "+std::to_string(err));
    std::vector<BlockDraft> out(L);
    for(int l=0;l<L;++l)for(int j=0;j<DS_BLOCK;++j){int row=l*DS_BLOCK+j;BlockPosition p;p.token=ids[row];p.acceptance=block_acceptance(cf[row]);for(int k=0;k<TOPK_N;++k)p.candidates.emplace_back(v[row*TOPK_N+k],idx[row*TOPK_N+k]);out[l].push_back(std::move(p));}
    return out;
}
}
