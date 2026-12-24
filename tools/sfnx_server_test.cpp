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
    explicit Fixture(int slots=3) {
        args.batch=slots;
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
            fnx::tail_rows=9;   // FNX_READ_TAIL: a read that leaves so many to the first window is at its end there
            for(int left:{fnx::MAXT,11}) check(windows(8000-left)>0,"more is left than goes in the first window");
            for(int left:{10,2}) check((windows(8000-left)==0)==(ms==60000),"the rest goes in the first window: the read is over");
            fnx::tail_rows=0;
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
        for(int held:{0,2}) for(int others:{0,1,2}) for(int max_new:{1,9}) for(bool on:{false,true}) {   // ... and beside others that stream's first row goes with the first of their windows, which begin before the next request is looked at
            if(on) setenv("FNX_JOIN_AT_ONCE","60000",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].decoding=i<others;
            f.engine.telling=true; f.engine.histories[0]={1,2,3,4,5}; f.engine.histories[1]={1,2,3,4,5,6,7}; f.server->slots[0].bl.ctx={41}; f.server->slots[1].bl.ctx={42};
            f.server->slots[2].sess->held=held; fnx::tail_rows=held;   // the read leaves so many rows of the prompt to the first window: they come first there
            f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=max_new; r.ids={11,12,13}; f.server->admit(r); fnx::tail_rows=0;
            auto says=[&](const char* what) { return output.read().find(what)!=std::string::npos; };
            if(!on || !others) { check(says("T 3003\n") && f.engine.tickets.empty() && f.engine.lane_history(2)==r.ids,"a first window that nobody else waits behind"); continue; }
            check(says("DONE 0 3") && says("BADM 2 1") && !says("\nT ") && !says("BT 2"),"the answer comes as the read ends, and the first word by the slot");
            const std::vector<std::vector<int>> together=others==1 ? std::vector<std::vector<int>>{{0,2}} : std::vector<std::vector<int>>{{0,2},{1}};
            check(f.engine.tickets.size()==together.size() && f.engine.groups==together,"it goes with the first of the others' windows");
            check(f.server->slots[2].bl.rows()==1+held && f.server->slots[2].bl.ctx==r.ids,"its rows there are the prompt's last tokens");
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
        for(int slot:{2,-1}) {   // asked to give way, a read does while more than a window's rows are left of it; its last rows it reads. A stop ends it anywhere
            Fixture f; if(slot<0) f.input.solo_yield_slot=2, f.input.solo_yield_upto=3; else f.input.yield_upto[2]=3;
            const auto progress=f.server->progress(slot,3);
            auto ended=[&](int done) { try { progress(done,8000); } catch(const Interrupted& it) { check(it.read==done,"as far as the read got"); return true; } return false; };
            check(ended(4096) && ended(8000-fnx::MAXT-1),"a read asked to give way"); check(!ended(8000-fnx::MAXT) && !ended(7995),"no way given with the first token next");
            f.engine.use_lane(2); f.engine.histories[2].assign(7995,1); check(!ended(4096),"nor after a pass's first chunk once both are read");
            if(slot<0) f.input.stop_now=true; else f.input.bstop_upto[2]=3;
            check(ended(7995),"a stopped read"); }
        for(const char* row:{"0","9","2x"}) { setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW",row,1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW"); check(why.find("FNX_READS_IN_ROW")!=std::string::npos,"a number of reads in a row that there is not"); }
        { setenv("FNX_READS_IN_ROW","2",1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); } unsetenv("FNX_READS_IN_ROW");
            check(why.find("with FNX_JOIN_AT_ONCE")!=std::string::npos,"reads in a row whose streams have a window of their own"); }
        // FNX_READS_IN_ROW: beside others a request has its answer when the first stage is through with its prompt, ahead of the window that the others have then, and the next
        // one's read follows without a window for everybody, as long as fewer than so many have. Each stream's words are its own rows' all the same
        for(int most:{1,2,3}) for(int held:{0,2}) for(int others:{1,2}) {
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW",std::to_string(most).c_str(),1); Capture output; Fixture f(5); unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].decoding=i<others;
            f.engine.telling=true; f.engine.histories[0]={1,2,3,4,5}; f.engine.histories[1]={1,2,3,4,5,6,7}; f.server->slots[0].bl.ctx={41}; f.server->slots[1].bl.ctx={42}; fnx::tail_rows=held;
            int behind=0;
            for(int k=0;k<3;++k) {
                const int slot=2+k; const std::string s=std::to_string(slot); f.server->slots[slot].sess->held=held; f.engine.histories[slot]={};
                GenReq r; r.slot=slot; r.seq=3+k; r.max_new=1<<20; r.ids={11,12,13,14+k}; const size_t before=output.read().size(); usleep(3000); f.server->admit(r);
                const std::string said=output.read().substr(before); const size_t done=said.find("DONE 0 4 "), told=said.find("BADM "+s+" 1\n"), word=said.find("BT 0 ");
                check(done!=std::string::npos && done<told && said.find("DONE ",done+1)==std::string::npos && said.find("\nT ")==std::string::npos,"one answer, and no word on the control lines");
                check(word!=std::string::npos && (told<word)==(most>1),"the answer comes ahead of the others' window between the stages");
                if(k) check(said.find("BT "+std::to_string(slot-1)+" ")!=std::string::npos,"whoever joined before has a window beside the next read");
                behind=(behind+1)%most; check(f.engine.tickets.empty()==(behind>0),"so many reads one behind the other, then a window for everybody");
                check(f.server->slots[slot].decoding && f.server->slots[slot].bl.lead==held,"it joins with what its read left");
                if(!behind) check(std::count(f.engine.groups.at(f.engine.groups.size()-2).begin(),f.engine.groups.at(f.engine.groups.size()-2).end(),slot)==1 || f.engine.tickets.size()==1,"and goes with the first of the windows");
                f.server->drain_pipe();
            }
            fnx::tail_rows=0; for(int k=0;k<4;++k) f.server->next_step(); f.server->drain_pipe(); f.idle();
            for(int slot=2;slot<5;++slot) { const auto& h=f.engine.histories[slot]; check(h.size()>4 && std::vector<int>(h.begin(),h.begin()+4)==std::vector<int>({11,12,13,12+slot}) && h[4]==1000*(slot+1)+4,"its prompt once, then its own words"); }
            std::istringstream all(output.read()); for(std::string w,slot,token; all>>w;) if(w=="BT") { all>>slot>>token; check(std::stoi(token)/1000==std::stoi(slot)+1,"a word went to another stream"); } }
        for(const std::string how:{"stopped","told to give way","the others are through","stopped before"}) {   // what comes between the answer and the first word
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=how=="the others are through" ? 2 : 1<<30;
            f.engine.telling=true; f.engine.histories[2]={}; bool after=false;
            f.engine.after_settle=[&]{ if(after) return; after=true; check(output.read().find("BADM 2 1 #17\n")!=std::string::npos,"the others' window comes behind the answer, which has its request's number"); if(how=="stopped") f.input.bstop_upto[2]=3; if(how=="told to give way") f.input.yield_upto[2]=3; };
            if(how=="stopped before") f.input.bstop_upto[2]=3;
            GenReq r; r.slot=2; r.seq=3; r.number=17; r.max_new=2; r.ids={11,12,13}; usleep(3000); fnx::Session::ends=2; f.server->admit(r); fnx::Session::ends=1; f.engine.after_settle=nullptr;
            check(f.engine.tickets.empty(),"the next request is looked for first");
            if(how=="stopped before") { check(output.read().find("DONE 0 2 ")!=std::string::npos && output.read().find("cancel")!=std::string::npos && output.read().find("BADM 2 0 #17\n")!=std::string::npos && !f.server->slots[2].decoding,"stopped before its answer: that is the answer"); f.idle(); continue; }
            for(int k=0;k<4 && f.server->slots[2].decoding;++k) f.server->next_step();
            f.server->drain_pipe(); const std::string said=output.read(); int answers=0; for(size_t at=0;(at=said.find("DONE ",at))!=std::string::npos;++at) answers+=!at || said[at-1]=='\n';
            check(answers==1 && said.find("YIELDED")==std::string::npos && !f.server->slots[2].decoding,"one answer, whatever comes behind it");
            check(said.rfind("PP ")<said.find("BADM 2 1"),"no word of its progress behind the answer");
            check(how=="stopped" ? said.find("BDONE 2 0 cancel")!=std::string::npos && said.find("BT 2 ")==std::string::npos : said.find("BT 2 3003 #17\n")!=std::string::npos && said.find("BDONE 2 2 length")!=std::string::npos,("its end ("+how+")").c_str()); f.idle(); }
        {   // the server's own loop: the next request's line comes behind the answer, and its read begins before anybody has a window but the one between the stages
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f(5); unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.engine.telling=true; for(int slot:{2,3}) f.engine.histories[slot]={};
            const auto line=[&](int slot) { std::lock_guard<std::mutex> lk(f.input.mu); f.input.lines.push_back({"BGEN "+std::to_string(slot)+" 9 11,12,"+std::to_string(20+slot),3+slot}); };
            size_t reads_at=0, windows_between=0; int sent=1; line(2);
            f.engine.after_settle=[&]{ const std::string said=output.read();
                if(sent==1 && said.find("BADM 2 1\n")!=std::string::npos) line(3), sent=2, reads_at=f.engine.commits.size();
                else if(sent==2 && said.find("BADM 3 1\n")!=std::string::npos) windows_between=f.engine.commits.size()-reads_at, sent=3;
                else if(sent==3 && said.find("BT 3 ")!=std::string::npos) { std::lock_guard<std::mutex> lk(f.input.mu); f.input.lines.push_back({"QUIT",0}); sent=4; } };
            usleep(3000); f.server->run(); f.engine.after_settle=nullptr; f.idle();
            const std::string said=output.read(); check(sent==4 && said.find("ERR")==std::string::npos && said.find("BT 2 3003\n")!=std::string::npos && said.find("BT 3 4003\n")!=std::string::npos,"both requests have their words");
            check(windows_between<=2,"windows for everybody between two reads in a row"); }
        for(int most:{1,2}) for(int held:{0,3}) for(const std::string how:{"room","no room","no row for the third"}) {   // as long as one window has room for every lane's prompt rows and a row a slot
            setenv("FNX_JOIN_AT_ONCE","60000",1); setenv("FNX_READS_IN_ROW",std::to_string(most).c_str(),1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW"); fnx::tail_rows=held;
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].bl.ctx.assign(20,40+i);
            f.server->slots[2].sess->held=held; f.engine.histories[2]={};
            const auto others=[&]{ f.server->slots[0].bl.lead=fnx::MAXT-3-held+(how!="room"); if(how=="no row for the third") f.server->slots[1].decoding=false; };
            if(most>1) others(); else fnx::Session::read_over=others;   // (it is looked at when the read is over, and with reads in a row as the first stage is through)
            GenReq r; r.slot=2; r.seq=3; r.max_new=9; r.ids={11,12,13,14,15}; f.server->admit(r); fnx::Session::read_over=nullptr; fnx::tail_rows=0;
            const bool joined=output.read().find("DONE 0 5")!=std::string::npos;
            check(joined==(how=="room") && f.engine.tickets.empty()==(!joined || most>1) && f.server->slots[2].decoding,("a window with more rows than it has, or one refused that has room ("+how+")").c_str()); f.server->drain_pipe(); }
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
            check(says("PP 2 3"+end) && says("T 17"+end) && says("length 0 0 0"+end) && says("BADM 2 1"+end) && says("BT 2 17"+end),"a request's lines with its number");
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
