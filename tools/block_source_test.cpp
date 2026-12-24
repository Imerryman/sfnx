#include "../src/block_source.hpp"
#include <cstdio>
#include <limits>
int main(){
    int checks=0;
    auto check=[&](bool ok){++checks;if(!ok)throw std::runtime_error("block source test "+std::to_string(checks));};
    using namespace fnx;
    check(block_acceptance(0)==0.5f);check(block_acceptance(100)==1);check(block_acceptance(-100)<1e-30);
    BlockDraft b{{1,.9f,{}},{2,.8f,{}},{3,.6f,{}}};
    auto r=block_reach(b,.7f,5);check(r.size()==2);check(std::abs(r[1]-.72)<1e-6);
    check(block_reach(b,0,1).size()==1);check(block_reach(b,1,5).empty());check(block_reach(b,0,0).empty());
    check(block_expected(r)>block_expected({.5,.25}));
    auto bad=[&](auto f){bool threw=false;try{f();}catch(const std::runtime_error&){threw=true;}check(threw);};
    bad([&]{block_acceptance(std::numeric_limits<float>::quiet_NaN());});bad([&]{block_reach(b,-1,5);});
    b[0].acceptance=2;bad([&]{block_reach(b,0,5);});
    for(int m=8;m<=64;++m)check(behind_stands(m)>=behind_stands(m-1)&&behind_stands(m)<1&&behind_stands(m)>=.5);   // (a longer match says no less)
    std::printf("block_source_test: %d checks PASS\n",checks);
}
