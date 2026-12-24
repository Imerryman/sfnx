// Include the production Server itself. Only model/Engine/Session/BatchDecoder execution is instrumented.
#define SFNX_SERVER_TEST
#include "sfnx.cpp"
#include <sstream>
#include <unistd.h>

static void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
struct Capture {
    FILE* file=std::tmpfile(); int saved=dup(STDOUT_FILENO);
    Capture() { std::fflush(stdout); dup2(fileno(file),STDOUT_FILENO); }
    std::string read() { std::fflush(stdout); std::rewind(file); std::string out; char b[512]; while(std::fgets(b,sizeof b,file)) out+=b; return out; }
    ~Capture() { std::fflush(stdout); dup2(saved,STDOUT_FILENO); close(saved); std::fclose(file); }
};
struct Fixture {
    Args args;
    fnx::Model model;
    fnx::Engine engine;
    Input input;
    std::unique_ptr<Server> server;
    Fixture() {
        args.batch=3;
        server=std::make_unique<Server>(args,model,engine,input);
        for(int i=0;i<2;++i) {
            auto& sl=server->slots[i]; sl.decoding=true; sl.seq=i+1; sl.max_new=100; sl.produced=1;
            sl.bl.lane=sl.lane; sl.t0=std::chrono::steady_clock::now();
        }
        engine.histories[2]={11,12};
    }
    void launch() { server->decode_step(); check(engine.tickets.size()==2,"real Server did not launch both groups"); }
    void idle() { engine.idle("test: state/checkpoint after Server boundary"); check(server->pipe.empty(),"Server left FIFO pending"); }
};
int main() {
    try {
        { Fixture f; f.launch(); check(f.server->best_slot({11,12,13},2)==2,"prefix selection"); f.idle(); }
        { Fixture f; f.launch(); f.engine.available=0; check(f.server->make_room(1,-1),"park did not make room"); f.idle(); check(f.engine.parks==1,"real idle session not parked"); }
        { Fixture f; f.launch(); f.engine.lent=true; f.server->slots[2].idle_since=std::chrono::steady_clock::now()-IDLE_PARK;
          f.server->upkeep(); f.idle(); check(f.engine.reclaims==1 && f.engine.parks==1,"arena upkeep did not park/reclaim"); }
        { Fixture f; f.launch(); f.server->progress(2,3)(10,20); f.idle(); check(f.engine.commits.size()==3,"prompt progress should settle/relaunch then drain"); }
        {   // a share of a long read's time: after a pass of 30 ms about 30 ms of windows, after the last pass one window
            setenv("FNX_READ_DECODE_SHARE","0.5",1); Fixture f; unsetenv("FNX_READ_DECODE_SHARE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.engine.after_settle=[]{ usleep(1000); };
            const auto progress=f.server->progress(2,3);
            auto pass=[&](int done) { const size_t n=f.engine.commits.size(); usleep(30000); progress(done,8000); f.idle(); return (int)(f.engine.commits.size()-n); };
            const int middle=pass(4000), last=pass(7999);
            check(middle>=10 && middle<=60,"the lanes' share of a pass's time"); check(last<=4,"the last pass is not held up");
            f.engine.use_lane(2); f.engine.histories[2].assign(7995,1);   // its first chunk, reported when both are read
            check(pass(4000)<=4,"nor is its first of two chunks"); }
        { Fixture f; f.launch(); GenReq r; r.slot=2; r.seq=3; r.max_new=1; r.ids={11,12,13}; f.server->admit(r); f.idle(); }
        { Fixture f; f.launch(); GenReq r; r.seq=3; r.max_new=1; r.ids={11,12,13}; f.server->solo(r); f.idle(); }
        for(bool early:{false,true}) {   // FNX_DONE_EARLY: a stream that is through is reported before the other group's window has settled, once, and its slot is taken back after that as ever
            if(early) setenv("FNX_DONE_EARLY","1",1); Capture output; Fixture f; unsetenv("FNX_DONE_EARLY");
            const auto ends=[&] { const std::string said=output.read(); int n=0; for(size_t at=0;(at=said.find("BDONE 0 ",at))!=std::string::npos;++at) ++n; return n; };
            f.server->slots[0].max_new=2; f.server->slots[1].max_new=1<<30; f.launch();
            int settled=0, told=-1; bool kept=false;
            f.engine.after_settle=[&] { if(++settled==2) { told=ends(); kept=f.server->slots[0].decoding; } };   // (as the other group's has settled)
            f.server->decode_step(); f.idle(); f.engine.after_settle=nullptr;
            check(settled>=2 && kept,"a slot was given back with a window on its way");
            check(told==(early ? 1 : 0),early ? "the end waited for the other group's window" : "the end was told early, though it is off");
            check(ends()==1 && !f.server->slots[0].decoding,"one end, and the slot taken back");
            auto& sl=f.server->slots[0]; sl.decoding=true; sl.produced=1; f.launch(); f.server->decode_step(); f.idle();   // the next one in it
            check(ends()==2 && !sl.decoding,"the next stream in that slot has an end as well"); }
        for(int held:{0,2}) for(float temperature:{0.f,1.f}) {   // a read that leaves the prompt's tail: its rows in the first window, all kept, then the draft layer's
            Fixture f; f.server->slots[2].sess->held=held; f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=9; r.ids={11,12,13,14}; r.s.temperature=temperature; f.server->admit(r);
            const std::vector<int> rows=held ? std::vector<int>{12,13,14} : std::vector<int>{};
            check(f.engine.opened==rows && f.server->dec->opened==rows,"the first window and the draft layer read what the read left");
            check(!held || f.server->dec->opened_at==0,"from the lane's position before them");
            check(f.server->slots[2].decoding && f.server->slots[2].bl.ctx==std::vector<int>({11,12,13,14,17}),"the lane goes on from the token after the prompt"); }
        // an admission's first window of one row or with a prompt's tail, its reply going on or over with it: with the new
        // settings the draft layer reads the window's rows, and does so before DONE and BADM say that all went well. Where it
        // reads nothing (nor ever with drafts from lookup alone) they are said first, before the prompt is copied for a reply that goes on
        for(auto from:{fnx::BatchDrafts::mtp,fnx::BatchDrafts::lookup}) for(bool on:{false,true}) for(int held:{0,2}) for(int max_new:{1,9}) for(bool gone:{false,true}) {
            fnx::drafts_from=from; fnx::new_settings=on; Capture output; Fixture f; auto& dec=*f.server->dec; dec.peer_gone=gone;
            int answered_at_start=-1;
            fnx::BatchLane::starting=[&] { const std::string said=output.read(); answered_at_start=said.find("DONE ")!=std::string::npos && said.find("BADM 2 1")!=std::string::npos; };
            f.server->slots[2].sess->held=held; f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=max_new; r.ids={11,12,13,14};
            const bool called=from==fnx::BatchDrafts::mtp && (on || held); bool failed=false;
            try { f.server->admit(r); } catch(const std::exception&) { failed=true; }
            const std::string said=output.read(); const bool answered=said.find("DONE ")!=std::string::npos || said.find("BADM ")!=std::string::npos;
            check(failed==(called && gone) && answered==!failed,"an admission answered before the draft layer was through, or with no reason not to be");
            check(answered_at_start==(max_new==1 ? -1 : !called),"the reply's state made before the answer where nothing needs it, or after it where the draft layer does");
            const std::vector<int> rows=held ? std::vector<int>{12,13,14} : std::vector<int>{14};
            check(gone || (max_new>1 ? dec.opened : dec.read_rows)==(called ? rows : std::vector<int>{}),"the rows the draft layer reads after a first window");
            check((max_new>1 ? dec.read_rows : dec.opened).empty(),"one call for them, with a draft or without"); }
        for(bool on:{false,true}) {   // batched windows without drafts (FNX_BATCH_DRAFTS=0): no decoder, and an admission goes on all the same
            fnx::new_settings=on; Capture output; Fixture f; f.server->dec.reset(); f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=9; r.ids={11,12,13}; f.server->admit(r);
            check(f.server->slots[2].decoding && f.server->slots[2].x==17 && output.read().find("BADM 2 1")!=std::string::npos,"an admission with no batch decoder"); }
        fnx::new_settings=false; fnx::drafts_from=fnx::BatchDrafts::mtp; fnx::BatchLane::starting=nullptr;
        // a decoding lane that shares 5,900 of its 6,000 tokens with a new prompt is copied to where it can be gone on from, its
        // last checkpoint inside them: worth it while no more than LIVE_CLONE_TAIL of what is copied lies past that. How near
        // the prompts part to the donor's end says nothing: from 1,904 of 6,000 on it pays, from 1,903 the prompt is read
        for(const size_t at:{(size_t)0,(size_t)1000,(size_t)1100,(size_t)1903,(size_t)1904,(size_t)5800,(size_t)5950}) {
            Capture output; Fixture f; auto& s=f.server->slots; std::vector<int>& donor=f.engine.histories[s[0].lane];
            donor.resize(6000); for(size_t i=0;i<donor.size();++i) donor[i]=100+(int)i;
            s[0].sess->checkpoint=at; f.engine.histories[s[2].lane]={}; const fnx::Session* from=s[0].sess.get();
            GenReq r; r.slot=2; r.seq=3; r.max_new=1; r.ids.assign(donor.begin(),donor.begin()+5900); r.ids.insert(r.ids.end(),50,7); f.server->admit(r);
            const fnx::Session& got=*s[2].sess; const bool pays=at==1904 || at==5800;   // 5,950: past what the two share
            check((got.cloned!=nullptr)==pays,("a live lane copied from a checkpoint at "+std::to_string(at)+" of 6,000, or not").c_str()); check(!pays || (got.cloned==from && got.cloned_at==at),"the copy ends at the donor's checkpoint"); }
        {   // a reply of one token: the draft layer reads the prompt's tail all the same, the lane's next turn goes on from it
            Fixture f; f.server->slots[2].sess->held=2; f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=1; r.ids={11,12,13,14}; f.server->admit(r);
            const auto& dec=*f.server->dec;
            check(!f.server->slots[2].decoding && dec.read_rows==std::vector<int>({12,13,14}) && dec.read_at==0 && dec.read_next==17 && dec.read_lane==f.server->slots[2].lane,
                  "a one-token reply's prompt tail never reached the draft layer"); }
        { Fixture f; f.launch(); f.input.bstop_upto[0]=1; f.server->decode_step(); f.idle(); check(!f.server->slots[0].decoding,"BSTOP not finished"); }
        for(const long number:{0L,17L}) {   // number=: every line about a request ends with the number the front end gave it, and without one the lines are as they always were
            Capture output; Fixture f; f.engine.histories[2]={}; f.server->slots[0].number=number ? 5 : 0; GenReq r=parse_gen("BGEN 2 9 "+(number ? "number="+std::to_string(number)+" " : std::string())+"11,12,13",1000,0,true,false);
            r.seq=3; f.server->admit(r); f.server->decode_step(); f.server->drain_pipe(); GenReq again; again.slot=2; again.seq=4; again.number=number ? 18 : 0; again.max_new=9; again.ids={11}; f.server->admit(again);
            const std::string said=output.read(), end=number ? " #17\n" : "\n"; auto says=[&](const std::string& what) { return said.find(what)!=std::string::npos; };
            check(says("PP 3 3"+end) && says("T 17"+end) && says("length 0 0 0"+end) && says("BADM 2 1"+end) && says("BT 2 17"+end),"a request's lines with its number");
            check(says(number ? "BT 0 17 #5\n" : "BT 0 17\n") && says("BT 1 17\n") && (number || said.find('#')==std::string::npos),"and nobody else's");
            check(says(number ? "ERR BGEN: no such free slot 2 (--batch 3) #18\n" : "ERR BGEN: no such free slot 2 (--batch 3)\n") && f.server->slots[2].decoding && f.server->slots[2].number==number,"a slot that decodes is nobody else's"); }
        {   // what is wrong with a request has its number too, and what ends the engine has none
            Capture output; Fixture f; f.engine.available=100; for(auto& s:f.server->slots) s.decoding=false;
            std::istringstream lines("BGEN 2 0 number=7 1,2\nBGENI 1 9 number=8 /x 1,2\nQUIT\n"); f.input.run(lines); f.server->run();
            fnx::new_settings=true; f.server->dec->peer_gone=true; f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.number=9; r.max_new=9; r.ids={11,12,13}; bool threw=false;
            try { f.server->admit(r); } catch(const std::exception&) { threw=true; }
            fnx::new_settings=false; say("ERR the last stage is gone"); const std::string said=output.read();
            check(said.find("a number >= 1 #7\n")!=std::string::npos && said.find("without --vision #8\n")!=std::string::npos,"the number of a request that is refused as it is");
            check(threw && said.find("ERR the last stage is gone\n")!=std::string::npos,"an error of the engine's own with a request's number"); }
        for(bool quit:{false,true}) {
            Fixture f; f.launch(); if(quit) { std::istringstream commands("QUIT\n"); f.input.run(commands); } else f.input.eof=true;
            f.server->run(); f.idle(); check(f.engine.commits.size()==2,"QUIT/EOF did not commit both groups");
        }
        {   // stdin open and nothing asked: the pair is well at the first look and stopped after it, and the next look says so
            Fixture f; f.server->slots[0].decoding=f.server->slots[1].decoding=false;
            f.server->look_every=std::chrono::milliseconds(50); f.engine.well=1;
            std::atomic<bool> over{false}; bool ended=false;
            std::thread late([&] {   // stdin closed after 5 s: a server that looks no more would wait for ever
                for(int i=0;i<500 && !over;++i) usleep(10000);
                { std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=true; } f.input.cv.notify_one(); });
            const auto t0=std::chrono::steady_clock::now();
            try { f.server->run(); } catch(const std::exception& ex) { ended=std::strstr(ex.what(),"the pair was stopped"); }
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
            over=true; late.join();
            check(ended && f.engine.looks==2 && ms>=50 && ms<4000,"a pair stopped while the server waits for its next request"); }
        {   // while windows run they find out: no look of its own
            Fixture f; f.engine.well=0; f.input.eof=true; f.server->run(); f.idle(); check(!f.engine.looks,"a look at the pair between windows"); }
        { Fixture f; f.engine.histories[0].resize(190); f.engine.histories[1].resize(190);
          f.engine.available=0; f.launch(); f.engine.queried_pending.clear(); f.server->decode_step(); f.idle();
          check(std::find(f.engine.queried_pending.begin(),f.engine.queried_pending.end(),1)!=f.engine.queried_pending.end(),"shortage not tested with other group in flight");
          check(f.engine.commits==std::vector<int>({1,2}),"shortage relaunched or failed to drain other group"); }
        for(const int every:{0,10000}) {   // BWAIT: whoever has to wait for pages says so, once in a while, and nobody else does
            Capture output; Fixture f; auto& s=f.server->slots; f.server->wait_word=std::chrono::milliseconds(every);
            s[1].decoding=false; s[1].paused=true; s[1].held=std::make_shared<fnx::Engine::SeqState>(); s[1].held->tokens={1,2,3}; s[1].number=5; f.engine.available=0;
            for(int i=0;i<3;++i) f.server->decode_step();
            const std::string said=output.read(); int n=0; for(size_t at=0;(at=said.find("BWAIT 1 #5\n",at))!=std::string::npos;++at) ++n;
            check(s[1].paused && n==(every ? 1 : 3),"a paused stream says that it waits, no more often than it is to");
            check(said.find("BWAIT 0")==std::string::npos && said.find("BWAIT 2")==std::string::npos,"one that writes does not, nor does an empty slot"); }
        {   // ... and a request that is let in once there are pages for its prompt, until there are
            Capture output; Fixture f; f.server->wait_word=std::chrono::milliseconds(0); f.engine.histories[2]={}; f.engine.pages[2]=0; f.engine.available=0;
            int windows=0; f.engine.after_settle=[&]{ if(++windows==3) f.engine.available=100; };
            GenReq r; r.slot=2; r.seq=3; r.number=7; r.max_new=9; r.ids={11,12,13,14}; f.server->admit(r);
            const std::string said=output.read(); const size_t waits=said.find("BWAIT 2 #7\n"), in=said.find("BADM 2 1");
            check(waits!=std::string::npos && in!=std::string::npos && waits<in && said.find("BWAIT",in)==std::string::npos && said.find("BWAIT 0")==std::string::npos,
                  "a request that waits for pages says so until it is let in"); }
        { Capture output; Fixture f; f.launch(); f.engine.eos=true; f.engine.after_settle=[&]{f.input.bstop_upto[0]=1;};
          f.server->decode_step(); f.idle(); check(!f.server->slots[0].decoding,"terminal group not finished");
          check(output.read().find("BDONE 0 2 stop ")!=std::string::npos,"EOS must precede concurrent cancellation as on sequential path"); }
        std::puts("sfnx_server_test: real Server prefix/park/arena/prompt/admission/solo/BSTOP/QUIT/EOF and shortage-with-peer barriers: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"sfnx_server_test: %s\n",ex.what()); return 1; }
}
