// Include the production Server itself. Only model/Engine/Session/BatchDecoder execution is instrumented.
#define SFNX_SERVER_TEST
#include "sfnx.cpp"
#include <fstream>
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
        for(int ms:{60000,0,1}) {   // FNX_JOIN_AT_ONCE: behind a read's end the others have no window of their own; before it they do, however little is left; nor do they go without one for longer than it says
            if(ms) setenv("FNX_JOIN_AT_ONCE",std::to_string(ms).c_str(),1); Fixture f; unsetenv("FNX_JOIN_AT_ONCE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.launch();
            const auto progress=f.server->progress(2,3), alone=f.server->progress(-1,4);
            auto windows=[&](int done,bool solo=false) { const size_t n=f.engine.commits.size(); if(ms==1) usleep(5000); (solo ? alone : progress)(done,8000); f.idle(); return f.engine.commits.size()-n; };
            check(windows(4000)>0,"in the middle of a read the others have a window");
            for(int left:{fnx::MAXT+1,fnx::MAXT,8,2}) check(windows(8000-left)>0,"a stop before the read's end, another piece comes behind it: the others have a window");
            check(windows(7999,true)>0,"a read outside the slots joins nobody");
            const auto last=windows(7999);
            if(ms==60000) check(last==0,"the others had a window behind the read's last piece");
            if(ms==0) check(last>0,"it is off, and they had none");
            if(ms==1) check(last>0,"they had none for longer than it says, and again none"); }
        for(int without:{0,1}) {   // it does nothing by halves: no two groups, or no drafts, and the server does not start
            setenv("FNX_JOIN_AT_ONCE","500",1); fnx::drafts_from=without ? fnx::BatchDrafts::off : fnx::BatchDrafts::mtp; fnx::two_groups=without; std::string why;
            try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); fnx::drafts_from=fnx::BatchDrafts::mtp; fnx::two_groups=true;
            check(why.find("FNX_JOIN_AT_ONCE needs")!=std::string::npos,"a server that takes the setting and cannot do it"); }
        for(int join:{0,500}) {   // nor with the setting that admits without any window
            if(join) setenv("FNX_JOIN_AT_ONCE","500",1); setenv("FNX_DS41_DRAFT_FIRST","1",1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_DS41_DRAFT_FIRST");
            check((why.find("one or the other")!=std::string::npos)==(join>0),"both settings together, or one of them alone refused"); }
        for(int others:{0,1,2}) for(int max_new:{1,9}) for(bool on:{false,true}) {   // ... and beside others that stream's first row goes with the first of their windows, which begin before the next request is looked at
            if(on) setenv("FNX_JOIN_AT_ONCE","60000",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].decoding=i<others;
            f.engine.telling=true; f.engine.histories[0]={1,2,3,4,5}; f.engine.histories[1]={1,2,3,4,5,6,7}; f.server->slots[0].bl.ctx={41}; f.server->slots[1].bl.ctx={42};
            f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=max_new; r.ids={11,12,13}; f.server->admit(r);
            auto says=[&](const char* what) { return output.read().find(what)!=std::string::npos; };
            if(!on || !others) { check(says("T 3003\n") && f.engine.tickets.empty() && f.engine.lane_history(2)==r.ids,"a first window that nobody else waits behind"); continue; }
            check(says("DONE 0 3") && says("BADM 2 1") && !says("\nT ") && !says("BT 2"),"the answer comes as the read ends, and the first word by the slot");
            const std::vector<std::vector<int>> together=others==1 ? std::vector<std::vector<int>>{{0,2}} : std::vector<std::vector<int>>{{0,2},{1}};
            check(f.engine.tickets.size()==together.size() && f.engine.groups==together,"it goes with the first of the others' windows");
            check(f.server->slots[2].bl.rows()==1 && f.server->slots[2].bl.ctx==r.ids,"its one row there is the prompt's last token");
            f.server->decode_step();
            // (3003: its lane's, behind the prompt's three tokens; 1006: the first one's, behind its five and the row it had)
            const std::string words=output.read(); check(words.find("BT 2 3003\n")!=std::string::npos && words.find("BT 0 1006\n")!=std::string::npos,"each stream has the word of its own row");
            check(f.engine.histories[2]==r.ids && f.engine.histories[0]==std::vector<int>({1,2,3,4,5,41}),"what went into each lane is its own next token");
            check(max_new==1 || words.find("BT 1")==std::string::npos,"its first word comes with that window");
            if(max_new==1) { f.idle(); check(!f.server->slots[2].decoding && says("BDONE 2 1 length"),"a reply of one word"); continue; }
            check(f.engine.tickets.size()==2 && f.engine.groups.back()==(others==1 ? std::vector<int>{2} : std::vector<int>{0,2}),"and it goes on, two streams with a window each");
            f.server->drain_pipe(); check(says("BT 2 3004\n") && f.engine.histories[2]==std::vector<int>({11,12,13,3003}),"its second word is the next row's, which was its first word"); f.engine.groups.clear(); f.server->decode_step();
            const std::vector<std::vector<int>> later=others==1 ? std::vector<std::vector<int>>{{0},{2}} : std::vector<std::vector<int>>{{0,1},{2}};
            check(f.engine.groups==later,"after that it is one like the others"); f.server->drain_pipe(); f.idle();
            std::istringstream all(output.read()); for(std::string w,slot,token; all>>w;) if(w=="BT") { all>>slot>>token; check(std::stoi(token)/1000==std::stoi(slot)+1,"a word went to another stream"); } }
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
        { Capture output; Fixture f; f.launch(); f.engine.eos=true; f.engine.after_settle=[&]{f.input.bstop_upto[0]=1;};
          f.server->decode_step(); f.idle(); check(!f.server->slots[0].decoding,"terminal group not finished");
          check(output.read().find("BDONE 0 2 stop ")!=std::string::npos,"EOS must precede concurrent cancellation as on sequential path"); }
        {   // a lab's replies (src/given_replies.hpp): written down and given again, word for word, whatever the engine picks by then, wherever the first word comes from, and beside whomever
            const std::string file="/tmp/sfnx_server_test."+std::to_string(getpid());
            struct Ask { int slot, max_new; std::vector<int> ids; };
            struct Load {   // a server with these settings, and what it said to the requests, each beside those before it
                std::string said, log;
                std::vector<std::vector<int>> words;   // of each slot, in the order they came
                std::string why;
            };
            const auto load=[&](const char* in,const char* out,const std::vector<Ask>& asks,int join,bool early,const std::function<void(Fixture&)>& then={}) {
                Load l; std::FILE* err=std::tmpfile(); std::fflush(stderr); const int was=dup(STDERR_FILENO); dup2(fileno(err),STDERR_FILENO);
                for(const auto& [k,v]:{std::pair{"FNX_REPLIES_IN",in},{"FNX_REPLIES_OUT",out},{"FNX_REPLIES_CONFIRM","1"}}) v ? setenv(k,v,1) : unsetenv(k);
                if(join) setenv("FNX_JOIN_AT_ONCE","60000",1); if(early) setenv("FNX_DONE_EARLY","1",1);
                try {
                    Capture output; Fixture f; for(auto& s:f.server->slots) s.decoding=false; for(auto& h:f.engine.histories) h.clear(); f.engine.telling=true; f.engine.available=1000;
                    long seq=0; for(const auto& a:asks) { GenReq r; r.slot=a.slot; r.seq=++seq; r.max_new=a.max_new; r.ids=a.ids; f.server->admit(r); f.server->decode_step(); }
                    if(then) then(f);
                    for(int i=0;i<400 && f.server->any_decoding();++i) f.server->decode_step();
                    f.server->drain_pipe(); check(!f.server->any_decoding(),"a reply that does not end"); l.said=output.read();
                    f.input.eof=true; f.server->run();
                } catch(const std::exception& ex) { l.why=ex.what(); }
                for(const char* k:{"FNX_REPLIES_IN","FNX_REPLIES_OUT","FNX_REPLIES_CONFIRM","FNX_JOIN_AT_ONCE","FNX_DONE_EARLY"}) unsetenv(k);
                std::fflush(stderr); dup2(was,STDERR_FILENO); close(was); std::rewind(err); char b[1024]; while(std::fgets(b,sizeof b,err)) l.log+=b; std::fclose(err);
                l.words.resize(3); std::istringstream lines(l.said); int slot=-1; std::vector<int> first;
                for(std::string line;std::getline(lines,line);) { std::istringstream is(line); std::string what; int x=0,y=0; is>>what>>x>>y; if(what=="T") first={x}; else if(what=="BADM") { slot=x; for(int t:first) l.words[slot].push_back(t); first.clear(); } else if(what=="BT") l.words.at(x).push_back(y); }
                return l;
            };
            const auto key=[](const std::vector<int>& ids) { return fnx::LabReplies::hex(fnx::fnv(ids.begin(),ids.end())); };
            const std::vector<Ask> asks{{0,6,{11,12,13}},{1,1,{21,22}},{2,9,{31,32,33,34}}};
            for(int join:{0,1}) for(bool early:{false,true}) {
                std::remove(file.c_str());
                const Load own=load(nullptr,file.c_str(),asks,join,early); check(own.why.empty(),own.why.c_str());
                check(own.words[0].size()==6 && own.words[1].size()==1 && own.words[2].size()==9 && own.log.find("sfnx: slot 2 reply written: 9 tokens, prompt 4 tokens, key "+key({31,32,33,34})+"\n")!=std::string::npos && own.log.find("sfnx: slot 1 reply written: 1 tokens, prompt 2 tokens, key "+key({21,22})+"\n")!=std::string::npos && own.log.find("sfnx: fixed replies written: 3 replies, 16 tokens; cancelled: 0\n")!=std::string::npos,"three replies written down");
                // the same prompts in other lanes, with other company: the engine would say other words there
                const std::vector<Ask> turned{{2,6,{11,12,13}},{0,9,{31,32,33,34}},{1,1,{21,22}}};
                const Load plain=load(nullptr,nullptr,turned,join,early), given=load(file.c_str(),nullptr,turned,join,early);
                check(plain.words[2]!=own.words[0] && plain.words[0]!=own.words[2],"(it would)");
                check(given.why.empty() && given.words[2]==own.words[0] && given.words[0]==own.words[2] && given.words[1]==own.words[1],"other words than the recorded ones");
                std::ifstream had(file); const std::string all((std::istreambuf_iterator<char>(had)),std::istreambuf_iterator<char>());
                const std::string sum="sfnx: fixed replies: 3 replies, 16 tokens, checksum "+fnx::sha256_16(all)+"\n";
                const auto times=[&](const std::string& what) { int n=0; for(size_t at=0;(at=given.log.find(what,at))!=std::string::npos;++at) ++n; return n; };
                // (the bench's scoring reads these, word for word, and one for each request)
                for(const std::string& has:{sum,"sfnx: slot 2 reply from the file: 6 tokens, prompt 3 tokens, key "+key({11,12,13})+"\n","sfnx: slot 1 reply from the file: 1 tokens, prompt 2 tokens, key "+key({21,22})+"\n",
                                     "sfnx: slot 0 reply from the file: 9 tokens, prompt 4 tokens, key "+key({31,32,33,34})+"\n",
                                     std::string("sfnx: replies from the file: 3 of 3 requests, 16 tokens; not in it: 0\n")}) check(times(has)==1,has.c_str());
                check(times("reply from the file:")==3 && times("replies from the file:")==1 && given.said.find("BDONE 2 6 ")!=std::string::npos && given.said.find("BDONE 0 9 ")!=std::string::npos,"a line for each request, with the count that its end reports");
                // written down, a prompt that comes again has the reply it had
                std::remove(file.c_str());
                const Load twice=load(nullptr,file.c_str(),asks,join,early,[&](Fixture& f) { while(f.server->any_decoding()) f.server->decode_step(); GenReq r; r.slot=1; r.seq=9; r.max_new=6; r.ids={11,12,13}; f.server->admit(r); });
                check(twice.why.empty() && std::vector<int>(twice.words[1].begin()+1,twice.words[1].end())==own.words[0] && twice.log.find("fixed replies written: 3 replies, 16 tokens; cancelled: 0\n")!=std::string::npos,"the same prompt once more"); }
            const auto write=[&](const std::string& text) { std::FILE* f=std::fopen(file.c_str(),"w"); std::fputs(text.c_str(),f); std::fclose(f); };
            for(int join:{0,1}) {   // its last word ends a reply, its first one does, its client leaves (in time, later than it did, or in the read), and one that nobody asks for
                write(key({11,12,13})+" 3 stop 7,8,"+std::to_string(EOS[0])+"\n"+key({21,22})+" 1 stop "+std::to_string(EOS.back())+"\n"+key({31,32})+" 2 cancel 5,6\n"+key({41})+" 1 length 9\n");
                const Load l=load(file.c_str(),nullptr,{{0,6,{11,12,13}},{1,50,{21,22}},{2,50,{31,32}}},join,false,[&](Fixture& f) { for(int i=0;i<8;++i) f.server->decode_step(); f.input.bstop_upto[2]=3; });
                check(l.why.empty() && l.words[0]==std::vector<int>({7,8,EOS[0]}) && l.words[1]==std::vector<int>({EOS.back()}) && l.words[2].size()>4 && l.words[2][0]==5 && l.words[2][1]==6,"words given, and ends");
                check(l.said.find("BDONE 0 3 stop ")!=std::string::npos && l.log.find("sfnx: slot 2 reply from the file: "+std::to_string(l.words[2].size())+" tokens, prompt 2 tokens, key "+key({31,32})+"\n")!=std::string::npos && l.log.find("never asked for: 1; tokens of the engine's own behind cancelled ones: "+std::to_string(l.words[2].size()-2)+"\n")!=std::string::npos,l.log.c_str()); }
            {   // a prompt that is not in it, and one whose limit is another: its request alone ends with an error, nothing of it is read, and its slot is free
                write(key({11,12,13})+" 6 length 1,3,5,7,9,11\n");
                const Load l=load(file.c_str(),nullptr,{{0,6,{11,12,13}},{1,6,{11,12,14}},{2,7,{11,12,13}},{1,6,{11,12,13}}},0,false);
                check(l.why.empty() && l.words[0]==std::vector<int>({1,3,5,7,9,11}) && l.words[1]==l.words[0] && l.words[2].empty(),"the others go on");
                check(l.said.find("ERR the prompt "+key({11,12,14})+" is not in FNX_REPLIES_IN: this load is void")!=std::string::npos && l.said.find("the request's limit is 7: this load is void")!=std::string::npos,l.said.c_str());
                check(l.log.find("A LAB'S RUN IS VOID")!=std::string::npos && l.log.find("replies from the file: 2 of 4 requests, 12 tokens; not in it: 2\n")!=std::string::npos,l.log.c_str()); }
            {   // one whose client leaves in its read has no word, and that is written down when the next one comes for its slot, or at the end; one that gives way comes back for its reply
                std::remove(file.c_str());
                const auto left=[](Fixture& f,int slot,long seq,std::vector<int> ids,bool yields) {
                    GenReq r; r.slot=slot; r.seq=seq; r.max_new=3; r.ids=std::move(ids);
                    f.engine.read_hook=[&f,slot,seq,yields] { (yields ? f.input.yield_upto : f.input.bstop_upto)[slot]=seq; }; f.server->admit(r); f.engine.read_hook={}; };
                const Load l=load(nullptr,file.c_str(),{},0,false,[&](Fixture& f) {
                    left(f,0,1,{51,52,53},false); left(f,0,2,{61,62,63},true); GenReq r; r.slot=0; r.seq=3; r.max_new=3; r.ids={61,62,63}; f.server->admit(r); left(f,1,4,{71,72,73},false); });
                check(l.why.empty(),l.why.c_str()); std::ifstream f(file); const std::string all((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
                check(all.rfind(key({51,52,53})+" 0 cancel -\n"+key({61,62,63})+" 3 length ",0)==0 && all.size()>key({71,72,73}).size()+13 && all.substr(all.size()-28)==key({71,72,73})+" 0 cancel -\n",all.c_str()); }
            {   // one word, in a slot where somebody had more before: it is that one word that is written down
                std::remove(file.c_str());
                const Load l=load(nullptr,file.c_str(),{{0,6,{11,12,13}}},0,false,[&](Fixture& f) { while(f.server->any_decoding()) f.server->decode_step(); GenReq r; r.slot=0; r.seq=9; r.max_new=1; r.ids={81,82}; f.server->admit(r); });
                std::ifstream f(file); const std::string all((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
                check(l.why.empty() && all.find(key({81,82})+" 1 length ")!=std::string::npos && std::count(all.begin(),all.end(),',')==5,all.c_str()); }
            {   // not outside the slots' windows, and not without drafts
                Capture output; setenv("FNX_REPLIES_IN",file.c_str(),1); setenv("FNX_REPLIES_CONFIRM","1",1); Fixture f; for(auto& s:f.server->slots) s.decoding=false;
                std::istringstream lines("GEN 5 11,12,13\n"); f.input.run(lines); f.server->run(); check(output.read().find("ERR GEN: not with FNX_REPLIES_IN")!=std::string::npos,"a request that runs alone");
                fnx::drafts_from=fnx::BatchDrafts::off; std::string why; try { Fixture g; } catch(const std::exception& ex) { why=ex.what(); } fnx::drafts_from=fnx::BatchDrafts::mtp;
                check(why.find("need slots with drafts")!=std::string::npos,"a server without drafts");
                unsetenv("FNX_REPLIES_CONFIRM"); why.clear(); try { Fixture g; } catch(const std::exception& ex) { why=ex.what(); } unsetenv("FNX_REPLIES_IN");
                check(why.find("set FNX_REPLIES_CONFIRM=1")!=std::string::npos,"a variable that leaked"); }
            std::remove(file.c_str()); }
        std::puts("sfnx_server_test: real Server prefix/park/arena/prompt/admission/solo/BSTOP/QUIT/EOF and shortage-with-peer barriers: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"sfnx_server_test: %s\n",ex.what()); return 1; }
}
