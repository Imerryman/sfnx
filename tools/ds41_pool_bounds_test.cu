// ds41 WP6b: invalid device calls fail before touching request pointers; no-cold waits touch no mailbox.
#include "../src/tier_kernels.cuh"
#include <cstdio>
#include <stdexcept>
#include <string>
using namespace fnx;
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(){try{
    int* n=nullptr;unsigned* err=nullptr;ck(cudaMalloc(&n,4));ck(cudaMalloc(&err,4));
    tier::CallDev c;c.nent=n;c.k=6;c.L={5120,5120,2,96,64};
    for(int test=0;test<3;++test){
        c.L={5120,5120,2,test==1?1:96,64};if(test==2)c.L.k_in=0;
        const int T=test==0?cpu::MB_ROWS+1:cpu::MB_ROWS;
        ck(cudaMemset(n,0,4));ck(cudaMemset(err,0,4));
        tier::k_tier_publish<<<1,tier::PUB_THREADS>>>(c,nullptr,nullptr,T,nullptr);
        tier::k_tier_wait_add<<<tier::WAIT_BLOCKS,tier::WAIT_THREADS>>>(c,T,nullptr,5120,err,1000000);
        int got=0;unsigned e=0;ck(cudaMemcpy(&got,n,4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(&e,err,4,cudaMemcpyDeviceToHost));
        if(got!=-1||e!=tier::ERR_ABORT)throw std::runtime_error("invalid publication did not fail before dereferencing its null arguments");
    }
    ck(cudaMemset(n,0,4));ck(cudaMemset(err,0,4));
    tier::k_tier_wait_add<<<tier::WAIT_BLOCKS,tier::WAIT_THREADS>>>(c,cpu::MB_ROWS,nullptr,5120,err,1000000);
    unsigned e=1;ck(cudaMemcpy(&e,err,4,cudaMemcpyDeviceToHost));if(e)throw std::runtime_error("no-cold wait touched the mailbox");
    ck(cudaFree(n));ck(cudaFree(err));std::puts("ds41_pool_bounds_test: overflow/layout/capacity rejected; no-cold wait returns without a mailbox; PASS");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"ds41_pool_bounds_test: %s\n",e.what());return 1;}}
