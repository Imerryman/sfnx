// Model-free sm70 eligibility and timing probe. One independent translation unit
// with the exact engine kernels, including private DP4A helpers, as reference.
// Build with make FNX_MODEL=ds41 ARCH=70 bin/ds41_mx884_test. No default run.
#include "../src/ds41_kernels.cu"
#include "../src/ds41_mx884.cuh"
#include "ds41_mx884_owner.hpp"

#include <cstdio>
#include <cstring>
#include <random>

namespace fnx::ds41 {
namespace {
void cu(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
template<class T> struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { cu(cudaMalloc(&p,n*sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void poison() { cu(cudaMemset(p,0xa5,n*sizeof(T))); }
    void put(const std::vector<T>& data, cudaStream_t stream) {
        need(data.size() == n, "input size");
        // The consumer uses a nonblocking stream. Make ordering explicit, and
        // keep even a temporary vector alive until its upload is complete.
        cu(cudaMemcpyAsync(p,data.data(),n*sizeof(T),cudaMemcpyHostToDevice,stream));
        cu(cudaStreamSynchronize(stream));
    }
    std::vector<unsigned char> bytes() const {
        std::vector<unsigned char> out(n*sizeof(T));
        cu(cudaMemcpy(out.data(),p,out.size(),cudaMemcpyDeviceToHost));
        return out;
    }
};
struct Output {
    Buffer<float> gu, down;
    Buffer<block_q8_1> h;
    Output(int picks, int ffs) : gu(picks*2*ffs), down(picks*N), h(picks*(ffs/32)) {}
    void poison() { gu.poison(); down.poison(); h.poison(); }
    void compare(const Output& ref) const {
        const auto compare_one = [](const char* name, auto& a, auto& b) {
            const auto x = a.bytes(), y = b.bytes();
            const auto i = std::mismatch(x.begin(),x.end(),y.begin()).first;
            if (i != x.end()) throw std::runtime_error(std::string(name)+" first differing byte "+std::to_string(i-x.begin()));
        };
        compare_one("gate and up", gu, ref.gu);
        compare_one("Q8_1 activation", h, ref.h);
        compare_one("down", down, ref.down);
    }
};

void run(int ffs, int n, bool table, bool time, cudaStream_t st) {
    constexpr int cap=4, T=16, picks=T*TOPK;
    std::printf("mx884 ffs=%d rows=%d table=%d\n",ffs,n,int(table));
    // Slot 2 has no device weights in the pointer case. Slot 3 lies beyond njobs.
    const int jobs = table ? 3 : 2;
    const size_t stride = size_t(2)*ffs*GU_KB*17, down_stride=size_t(N)*(ffs/32)*17;
    std::mt19937 rng(unsigned(217+n*7+ffs));
    Buffer<uint8_t> weights(2*stride), down(2*down_stride);
    for (auto* buf : {&weights,&down}) {
        std::vector<uint8_t> src(buf->n);
        for (size_t i=0; i<src.size(); ++i) src[i] = (i%17 ? rng()&255 : 116+rng()%9);
        buf->put(src,st);
    }
    Buffer<const char*> ep(3), epd(3);
    ep.put({(const char*)weights.p,(const char*)weights.p+stride,nullptr},st);
    epd.put({(const char*)down.p,(const char*)down.p+down_stride,nullptr},st);
    const MxExperts gu{table ? nullptr : weights.p,stride,table ? ep.p : nullptr};
    const MxExperts dn{table ? nullptr : down.p,down_stride,table ? epd.p : nullptr};
    Buffer<Job> jb(cap);
    Buffer<int> nj(1);
    Buffer<float> tw(picks), x(T*N);
    Buffer<block_q8_1> q(T*GU_KB);
    Buffer<unsigned> checks(3);
    std::vector<float> pw(picks), input(T*N);
    for (int i=0; i<picks; ++i) pw[i]=(1+i%11)*0.05f;
    tw.put(pw,st);
    nj.put({jobs},st);
    Output ref(picks,ffs), alt(picks,ffs);
    unsigned generation = 0;
    const auto prepare = [&](int round) {
        std::vector<Job> list(cap);
        for (int i=0; i<jobs; ++i) {
            Job& job = list[i];
            job.w = i;
            job.n = i ? (round ? 1 : 7) : (round ? 17-n : n);
            for (int j=0; j<job.n; ++j) {
                job.y[j] = (j*5 + i + round) % T;
                job.out[j] = job.y[j]*TOPK+i;
            }
        }
        jb.put(list,st);
        for (size_t i=0; i<input.size(); ++i)
            input[i] = (i%109==0 ? 0.f : float(int(rng()%8191)-4095)/2048.f);
        // Each 32-value block gets one known extremum. Flip it on *every*
        // prepare, including transitions between direct, captured and timed work.
        ++generation;
        for (size_t i=0; i<q.n; ++i) input[32*i] = ((i+generation)&1) ? -2.f : 2.f;
        x.put(input,st);
        const auto uploaded = x.bytes();
        need(std::memcmp(uploaded.data(),input.data(),uploaded.size()) == 0,"activation upload mismatch");
        quantize_rows(x.p,N,N,q.p,nullptr,nullptr,T,st);
        cu(cudaStreamSynchronize(st));
        std::vector<block_q8_1> actual(q.n);
        cu(cudaMemcpy(actual.data(),q.p,q.n*sizeof(block_q8_1),cudaMemcpyDeviceToHost));
        for (size_t i=0; i<q.n; ++i)
            if (actual[i].qs[0] != (((i+generation)&1) ? -127 : 127))
                throw std::runtime_error("stale quantized block "+std::to_string(i));
        ref.poison();
        alt.poison();
        cu(cudaDeviceSynchronize());
    };
    const auto ordinary = [&] {
        experts_gu(gu,ffs,jb.p,nj.p,cap,q.p,tw.p,7.f,ref.gu.p,ref.h.p,T,st);
    };
    const auto candidate = [&](bool check) {
        FfnArgs a{(const uint8_t*)gu.p,gu.stride,gu.ep,nullptr,nullptr,ffs,jb.p,nj.p,T,q.p,alt.gu.p,tw.p,7.f,alt.h.p,nullptr,0};
        const dim3 grid(2*ffs/8,cap,2);
        if (check) mx884::gate_up<true><<<grid,256,0,st>>>(a,checks.p);
        else mx884::gate_up<false><<<grid,256,0,st>>>(a,nullptr);
        ck("mx884 projection");
        k_ffn_h<<<dim3(ffs/32,cap),H_THREADS,0,st>>>(a);
        ck("mx884 activation");
    };
    const auto finish = [&](Output& out) {
        experts_down(dn,ffs,jb.p,nj.p,cap,out.h.p,out.down.p,N,T,st);
    };
    prepare(0);
    cu(cudaMemsetAsync(checks.p,0,3*sizeof(unsigned),st));
    ordinary();
    finish(ref);
    candidate(true);
    finish(alt);
    cu(cudaStreamSynchronize(st));
    unsigned count[3];
    cu(cudaMemcpy(count,checks.p,sizeof(count),cudaMemcpyDeviceToHost));
    // First and last eight gate/up coordinates for each group, including masked tail columns.
    need(count[0] == 2u*((n+7)/8+1)*64*GU_KB && !count[1] && !count[2], "integer dot or scale mismatch");
    alt.compare(ref);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
    candidate(false);
    finish(alt);
    cu(cudaStreamEndCapture(st,&graph));
    cu(cudaGraphInstantiate(&exec,graph,0));
    for (int round : {0,1}) {
        prepare(round);
        ordinary();
        finish(ref);
        cu(cudaGraphLaunch(exec,st));
        cu(cudaStreamSynchronize(st));
        alt.compare(ref);
    }
    cu(cudaGraphExecDestroy(exec));
    cu(cudaGraphDestroy(graph));
    if (time) {
        // Device events cover gate/up and the identical activation, no down, copies, checks or graph capture.
        prepare(0);
        ordinary();
        candidate(false);
        cu(cudaStreamSynchronize(st));
        cudaEvent_t start, end;
        cu(cudaEventCreate(&start));
        cu(cudaEventCreate(&end));
        for (int arm : {0,1,1,0}) {
            cu(cudaEventRecord(start,st));
            for (int i=0; i<16; ++i) {
                if (arm) candidate(false);
                else ordinary();
            }
            cu(cudaEventRecord(end,st));
            cu(cudaEventSynchronize(end));
            float ms;
            cu(cudaEventElapsedTime(&ms,start,end));
            std::printf("gu_activation_v1 ffs=%d primary_rows=%d second_rows=7 candidate=%d calls=16 elapsed_ms=%.6f\n",ffs,n,arm,ms);
        }
        cu(cudaEventDestroy(end));
        cu(cudaEventDestroy(start));
        alt.compare(ref);
    }
}
} // namespace
} // namespace fnx::ds41

int main() {
    using namespace fnx::ds41;
    try {
        int count = 0;
        cu(cudaGetDeviceCount(&count));
        need(count == 1, "requires one visible CUDA device");
        cu(cudaSetDevice(0));
        cu(cudaFree(nullptr));
        cudaDeviceProp cap{};
        cu(cudaGetDeviceProperties(&cap,0));
        need(cap.major==7 && cap.minor==0, "requires selected sm70 device");
        need(mx884_owner::await_host(cap.uuid.bytes), "host did not authorize original CUDA owner");
        cudaStream_t st;
        cu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        for (int n=1; n<=16; ++n) run(32,n,n%2,false,st);
        for (int ffs : {384,608,928,1152})
            for (int n : {2,8,16}) run(ffs,n,true,true,st);
        cu(cudaStreamDestroy(st));
        std::puts("PASS MXFP4 x Q8_1 sampled dots and scales, all GU, activation and down bytes, changed-input graph replays");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"mx884 failure %s\n",e.what());
        return 1;
    }
}
