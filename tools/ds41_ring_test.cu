// Real stage peers, independent of the build count. Default: pair3's two.
// Pass 4 only in the coordinator's node0 window, with four visible devices.
#include "../src/ds41_ring.cuh"
#include "../src/peer_probe.hpp"
#include <cstdio>
#include <vector>
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
}
int main(int argc, char** argv) {
    using namespace fnx::ds41;
    try {
        const std::string count = argc == 2 ? argv[1] : "2";
        if (argc > 2 || (count != "2" && count != "4")) throw std::runtime_error("usage: ds41_ring_test [2|4]");
        const int peers = count == "2" ? 2 : 4;
        int devices;
        ck(cudaGetDeviceCount(&devices));
        if (devices != peers) throw std::runtime_error("ds41_ring_test requires exactly the requested visible device count");
        std::vector<StageRing> ring(peers);
        std::vector<cudaStream_t> st(peers);
        std::vector<cudaGraphExec_t> exec(peers);
        std::vector<float*> x(peers);
        std::vector<unsigned*> tag(peers);
        std::vector<int> devs;
        for (int c = 0; c < peers; ++c) {
            devs.push_back(c);
            ck(cudaSetDevice(c));
            for (int p = 0; p < peers; ++p) if (p != c) {
                auto e = cudaDeviceEnablePeerAccess(p, 0);
                if (e != cudaErrorPeerAccessAlreadyEnabled) ck(e);
                cudaGetLastError();
            }
            ring[c].card = c; ring[c].count = peers;
            ring[c].in = alloc<unsigned long long>(ring_in_words(peers));
            ring[c].ag = alloc<unsigned long long>(ring_ag_words());
            ring[c].err = alloc<unsigned>(1);
            x[c] = alloc<float>(size_t(fnx::MAXT) * N);
            tag[c] = alloc<unsigned>(1);
            ck(cudaStreamCreateWithFlags(&st[c], cudaStreamNonBlocking));
        }
        for (const auto& line : fnx::peer_report(fnx::probe_peer_stores(devs), peers)) std::puts(line.c_str());
        for (int c = 0; c < peers; ++c) {
            ring[c].next_in = ring[(c+1)%peers].in; ring[c].next_ag = ring[(c+1)%peers].ag;
        }
        for (int T : {1,6,16}) {
            for (int c = 0; c < peers; ++c) {
                ck(cudaSetDevice(c));
                ck(cudaStreamBeginCapture(st[c], cudaStreamCaptureModeThreadLocal));
                for (int call = 0; call < 4; ++call) stage_sum(ring[c], x[c], T, tag[c], call, st[c]);
                cudaGraph_t g;
                ck(cudaStreamEndCapture(st[c], &g));
                ck(cudaGraphInstantiate(&exec[c], g, 0));
                ck(cudaGraphDestroy(g));
            }
            for (unsigned seq : {1u,2u,127u,128u,65535u,0xffffffu}) {
                std::vector<std::vector<float>> input(peers);
                for (int c = 0; c < peers; ++c) {
                    input[c].resize(size_t(T) * N);
                    for (int e = 0; e < T * N; ++e) input[c][e] = float((e * 13 + c * 7 + int(seq % 31)) % 127 - 63) / 8;
                    ck(cudaSetDevice(c));
                    ck(cudaMemcpy(x[c], input[c].data(), input[c].size()*4, cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(tag[c], &seq, 4, cudaMemcpyHostToDevice));
                }
                for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaGraphLaunch(exec[c], st[c])); }
                for (int c = 0; c < peers; ++c) {
                    ck(cudaSetDevice(c)); ck(cudaStreamSynchronize(st[c]));
                    std::vector<float> got(input[c].size());
                    ck(cudaMemcpy(got.data(), x[c], got.size()*4, cudaMemcpyDeviceToHost));
                    unsigned err;
                    ck(cudaMemcpy(&err, ring[c].err, 4, cudaMemcpyDeviceToHost));
                    if (err) throw std::runtime_error("stage ring error bits " + std::to_string(err));
                    for (size_t e = 0; e < got.size(); ++e) {
                        float sum = 0;
                        for (int p = 0; p < peers; ++p) sum += input[p][e];
                        if (got[e] != peers*peers*peers*sum) throw std::runtime_error("stage ring sum mismatch");
                    }
                }
            }
            for (int c = 0; c < peers; ++c) { ck(cudaSetDevice(c)); ck(cudaGraphExecDestroy(exec[c])); }
            std::printf("%d peers T=%d: four sums, buffer reuse, graph replay and tag boundaries exact\n", peers, T);
        }
        for (int c = 0; c < peers; ++c) {
            ck(cudaSetDevice(c));
            ck(cudaStreamDestroy(st[c]));
            for (void* p : {static_cast<void*>(ring[c].in), static_cast<void*>(ring[c].ag), static_cast<void*>(ring[c].err),
                            static_cast<void*>(x[c]), static_cast<void*>(tag[c])}) ck(cudaFree(p));
        }
        std::puts("ds41_ring_test: PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ds41_ring_test: %s\n", e.what());
        return 1;
    }
}
