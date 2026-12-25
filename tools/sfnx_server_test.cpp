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
    std::string read(long from=0) { std::fflush(stdout); std::fseek(file,from,SEEK_SET); std::string out; char b[512]; while(std::fgets(b,sizeof b,file)) out+=b; return out; }
    ~Capture() { std::fflush(stdout); dup2(saved,STDOUT_FILENO); close(saved); std::fclose(file); }
};
struct Fixture {
    Args args;
    fnx::Model model;
    fnx::Engine engine;
    Input input;
    std::unique_ptr<Server> server;
    explicit Fixture(int batch=3) {
        args.batch=batch;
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
// Prompts in line for the stages (FNX_DS41_READ_LINE). Both ends of the server's pipe and the cards are in `steps`: what happens at each of its waits, one after another. No clock: who writes has
// stood still for a long time where a step says so (overdue)
struct InLine {
    struct On { On() { fnx::Engine::line_option.how=2; } ~On() { fnx::Engine::line_option.how=0; } } on;
    Capture output; Fixture f; fnx::Engine& e=f.engine; Server& s=*f.server; std::vector<std::function<void()>> steps; std::string failed;
    explicit InLine(int batch=3) : f(batch) {
        for(auto& sl:s.slots) sl.decoding=false;
        e.histories[2]={}; s.wrote=std::chrono::steady_clock::now(); s.line_rule.stand_ms=10000;
    }
    static std::string ids(int n,int salt) { std::string out; for(int i=0;i<n;++i) out+=(i?",":"")+std::to_string(1000*salt+i%900+100); return out; }
    void ask(const std::string& lines) { std::istringstream is(lines+"\n"); f.input.run(is); std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=false; }
    static inline bool numbers=false;   // the front end gives each request a number (INFO numbers=1): here one that says its slot and its tokens, so that every line can be held to its own request
    static std::string number(int slot,int n) { return numbers ? "number="+std::to_string(100000*(slot+1)+n)+" " : std::string(); }
    void bgen(int slot,int n,int max_new=9) { ask("BGEN "+std::to_string(slot)+" "+std::to_string(max_new)+" "+number(slot,n)+ids(n,slot+1)); }
    void writes(int slot) { auto& sl=s.slots[(size_t)slot]; sl.decoding=true; sl.seq=1000000; sl.number=numbers ? 100000*(slot+1) : 0; sl.max_new=1000; sl.produced=1; sl.bl.lane=sl.lane; sl.t0=std::chrono::steady_clock::now(); }
    void overdue() { s.wrote-=std::chrono::hours(1); }
    void aside(int slot) { auto& sl=s.slots[(size_t)slot]; sl.decoding=false; sl.paused=true; sl.held=std::make_shared<fnx::Engine::SeqState>(); sl.held->tokens={5,6}; }   // it wrote, and has no pages any more
    static void own(const std::string& kind,const std::string& a,const std::string& b,const std::string& finish,long of,long& answer,const std::string& l) {   // a line's number is its request's
        const long slot=kind=="BT" || kind=="BDONE" || kind=="BADM" || kind=="BWAIT" ? std::stol(a) : -1, n=kind=="PP" || (kind=="DONE" && finish!="cancel") ? std::stol(b) : -1;
        if(numbers ? !of || (slot>=0 && of/100000!=slot+1) || (n>=0 && of%100000!=n) || (kind=="BADM" && of!=answer) : of!=0) throw std::runtime_error("another request's number, or none: "+l+" #"+std::to_string(of));
        if(kind=="DONE") answer=of;
    }
    std::string said() {   // DONE and BDONE without their figures, and every line without its number once that is found right
        std::istringstream is(output.read()); std::string out,l; long answer=0;
        while(std::getline(is,l)) { long of=0; if(const size_t at=l.rfind(" #"); at!=std::string::npos) of=std::stol(l.substr(at+2)),l.erase(at);
            std::istringstream w(l); std::string a,b,c,d,e,f; w>>a>>b>>c>>d>>e>>f; own(a,b,c,f,of,answer,l); if(a=="BWAIT") continue; out+=(out.empty()?"":"; ")+(a=="DONE" ? "DONE "+c+" "+f : a=="BDONE" ? "BDONE "+b+" "+c+" "+d+(w>>a>>e>>f ? " read "+f : "") : l); }
        return out;
    }
    long heard=0; void ten() { s.waits_said={}; }   // ten seconds are over since the last word on who waits
    void named(const std::string& want,const char* what) {   // the slots that BWAIT has named since the last call, one after another
        const std::string more=output.read(heard); heard+=long(more.size()); std::istringstream is(more); std::string got;
        for(std::string l; std::getline(is,l);) if(l.rfind("BWAIT ",0)==0) got+=(got.empty() ? "" : " ")+l.substr(6,l.find(' ',6)-6);
        if(got!=want) throw std::runtime_error(std::string(what)+": BWAIT for \""+got+"\", not \""+want+"\"");
    }
    void run() {
        e.meanwhile=[this](int i) { if(size_t(i)>=steps.size()) throw std::runtime_error("the server waits, and nothing is left to happen"); steps[(size_t)i](); };
        try { s.run(); } catch(const std::exception& ex) { failed=ex.what(); }
    }
    void expect(const std::string& want,const char* what) {
        const std::string got=said();
        if(got!=want || !failed.empty()) throw std::runtime_error(std::string(what)+": \""+got+"\", not \""+want+"\""+(failed.empty()?"":" ("+failed+")"));
        check(e.in_line.empty() && s.line.empty() && e.waits.size()==steps.size(),what);
    }
};
void reads_in_line() {
    {   // The next request is let in once the first one's piece has begun, and begins while that is on its way. Each is answered as it begins, and all that follows goes by the slot
        InLine t; t.bgen(0,300);
        t.steps={[&] { check(t.said().empty() && !t.s.slots[0].free(),"an answer before the piece has begun, or a slot that looks idle"); t.e.in_line.at(1).begun=true; },
                 [&] { check(t.said()=="DONE 300 length; BADM 0 1","the answer as the piece begins"); t.bgen(1,200); },
                 [&] { check(t.e.in_line.size()==2 && t.said()=="DONE 300 length; BADM 0 1","the second in line, not answered yet"); t.e.in_line.at(2).begun=true; },
                 [&] { t.e.in_line.at(1).through=true; },
                 [&] { check(t.s.slots[0].decoding && t.e.waits.back()>0 && t.e.waits.back()<=1000,"the first one writes, while the other is read"); t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; DONE 200 length; BADM 1 1; BT 0 17; BT 1 17","two reads one behind the other");
        check(t.e.windows_held==1 && !t.e.windows_free && !t.e.held,"the second read holds back for the first one's word, and for no longer");
        check(t.e.pokes>=3 && t.e.histories[t.s.slots[1].lane].size()==200 && t.s.slots[1].decoding,"a line is heard of, and the second lane holds its prompt"); }
    {   // Two requests there at once: the control lines are the first one's until it has its answer, so the second is not even looked at before
        InLine t; t.bgen(0,300); t.bgen(1,200);
        t.steps={[&] { check(t.e.in_line.size()==1 && t.s.slots[1].free(),"a request taken before the last one had its answer"); t.e.in_line.at(1).begun=true; }, [&] { t.e.in_line.at(2).begun=t.e.in_line.at(1).through=true; }, [&] { t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; DONE 200 length; BADM 1 1; BT 0 17; BT 1 17","two requests there at once"); }
    {   // Who writes has a window once they have stood still for long enough, whatever else there is to do: a read's end, or another request
        InLine t; t.writes(2); t.bgen(0,200);
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.e.in_line.at(1).through=true; t.bgen(1,100); t.overdue(); }, [&] { t.e.in_line.at(2).begun=true; t.overdue(); }, [&] { t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 200 length; BADM 0 1; BT 2 17; BT 0 17; DONE 100 length; BADM 1 1; BT 0 17; BT 2 17; BT 1 17","those who write are not kept waiting");
        check(t.e.windows_held==3 && !t.e.windows_free && !t.e.held,"the reads hold back for a window that is due, and for no longer"); }
    {   // One who has just come and is without a word yet has a window at once, and one who had theirs waits like the others
        for(const bool word:{false,true}) {
            InLine t; t.writes(2); auto& sl=t.s.slots[2]; sl.produced=word; t.s.wrote=sl.t0-std::chrono::milliseconds(1); t.bgen(0,200);
            t.steps={[&] { t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
            t.run(); t.expect(word ? "DONE 200 length; BADM 0 1; BT 0 17" : "BT 2 17; DONE 200 length; BADM 0 1; BT 0 17","a first word out of a window for all"); } }
    {   // Beside one long read they go on all the time, and no longer when another request is there
        InLine t; t.writes(2); t.bgen(0,600); int windows=0;
        t.e.after_settle=[&] { if(++windows==2) t.e.in_line.at(1).begun=true; if(windows==4) t.bgen(1,100); };
        t.steps={[&] { check(windows==4 && t.e.in_line.size()==2,"four windows beside the long read, none beside two"); t.e.in_line.at(2).begun=t.e.in_line.at(1).through=true; }, [&] { t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.e.after_settle=nullptr; t.expect("BT 2 17; BT 2 17; DONE 600 length; BADM 0 1; BT 2 17; BT 2 17; DONE 100 length; BADM 1 1; BT 0 17; BT 1 17","windows beside a long read"); check(t.e.windows_free==4 && t.e.windows_held==1,"one long read alone goes on beside them, and the other one holds back for its word"); }
    for(const int to:{0,599,600}) {   // FNX_DS41_READ_LINE_BESIDE_TO: from so many tokens on a read alone shares with nobody, as a short one, and those who write have a window when it is due. (The prompt's last token is not read)
        InLine t; t.writes(2); t.s.line_beside_to=to; t.bgen(0,600); int windows=0; const bool shares=to!=599;
        t.e.after_settle=[&] { if(++windows==(shares ? 3 : 1)) t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true, t.ask("QUIT"); };
        if(!shares) t.steps={[&] { check(!windows,"a window beside a read that shares with nobody"); }, [&] { t.overdue(); }};
        t.run(); t.e.after_settle=nullptr; t.expect(shares ? "BT 2 17; BT 2 17; BT 2 17; DONE 600 length; BADM 0 1; BT 0 17" : "BT 2 17; DONE 600 length; BADM 0 1; BT 0 17","who shares the cards with those who write"); check((shares ? t.e.windows_free : t.e.windows_held)>=1,"and who holds back"); }
    {   // A lab changes settings while the model stays: by a line of its own, once no prompt is on its way, and what won't do changes nothing
        struct Env { Env() { setenv("FNX_LAB_SET","1",1); } ~Env() { for(const char* n:{"FNX_LAB_SET","FNX_DS41_READ_LINE_STAND_MS","FNX_DS41_READ_LINE_BESIDE_TO"}) unsetenv(n); fnx::Engine::line_option.stand_ms=150, fnx::Engine::line_option.beside_to=0; } } env;
        InLine t; auto& s=t.s; t.bgen(0,300,1);
        t.steps={[&] { t.e.in_line.at(1).begun=true; t.ask("SET FNX_DS41_READ_LINE_STAND_MS=300\nSET FNX_DS41_READ_LINE_BESIDE_TO=1024\nSET FNX_DS41_READ_LINE_STAND_MS=5\nSET FNX_DS41_POOL_POSITIONS=1"); }, [&] { check(!t.e.settings,"changed beside a prompt"); t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); check(t.failed.empty() && t.e.settings==2 && s.line_rule.stand_ms==300 && s.line_beside_to==1024 && std::string(std::getenv("FNX_DS41_READ_LINE_STAND_MS"))=="300",("a lab's settings: "+t.failed).c_str());
        const std::string all=t.output.read(); check(all.find("SET FNX_DS41_READ_LINE_BESIDE_TO=1024\nERR SET: out of its range\nERR SET: a lab changes FNX_DS41_BULK_NAME=VALUE")!=std::string::npos,("and what it says: "+all).c_str()); }
    {   // or in turn, by the clock: off, on, on, off
        std::string turns; for(int k=0;k<8;++k) turns+=Server::lab_on(40*k+1,40) ? '1' : '0'; check(turns=="01100110","off, on, on, off");
        struct Env { Env() { setenv("FNX_LAB_TURNS","3600,FNX_DS41_READ_LINE_STAND_MS=300+FNX_DS41_READ_LINE_BESIDE_TO=1024",1); } ~Env() { unsetenv("FNX_LAB_TURNS"); fnx::Engine::line_option.stand_ms=150, fnx::Engine::line_option.beside_to=0; } } env;
        InLine t; auto& s=t.s; check(t.e.settings==2 && !s.lab.on && s.line_rule.stand_ms==10000 && !s.line_beside_to && !std::getenv("FNX_DS41_READ_LINE_STAND_MS"),"both are tried at the start, and it begins as it was set");
        s.lab_change(true); check(s.line_rule.stand_ms==300 && s.line_beside_to==1024,"with them"); s.lab_change(false); check(s.line_rule.stand_ms==150 && !s.line_beside_to && !std::getenv("FNX_DS41_READ_LINE_BESIDE_TO"),"and as it was set"); }
    for(const char* stop:{"BSTOP 0","STOP"}) {   // Nobody wants it before it has begun: it leaves the line, and another one takes its slot
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.ask(stop); t.bgen(0,200); }, [&] { check(t.s.slots[0].on_way && t.e.in_line.count(2),"the next one in its place"); t.e.in_line.at(2).begun=t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 0 cancel; BADM 0 0; DONE 200 length; BADM 0 1; BT 0 17","ended before it began"); }
    for(const int later:{0,1,2}) {   // The stop is noted behind the posting, and a stage would begin it before the server has looked again: it does not, and nothing is read. 1: by BSTOP. 2: the STOP is the next request's by the time the server looks
        InLine t; auto& e=t.e; t.bgen(0,300);
        t.steps={[&] { t.ask(later==1 ? "BSTOP 0" : "STOP"); check(!e.claim(e.in_line.at(1)),"a stage begins what nobody wants any more"); if(later==2) t.bgen(1,200), t.ask("STOP"); t.ask("QUIT"); }};
        t.run(); t.expect(later==2 ? "DONE 0 cancel; BADM 0 0; DONE 0 cancel; BADM 1 0" : "DONE 0 cancel; BADM 0 0","stopped between its posting and its beginning"); check(e.in_line.empty() && e.histories[0].empty(),"nothing of it was read"); }
    for(const int when:{0,1}) {   // After it has begun, with the other read on its way: it goes through, and all there is to say is that it is over. 0: before its answer went out, 1: long after
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.e.in_line.at(1).begun=true; if(!when) t.ask("BSTOP 0"); }, [&] { t.bgen(1,200); }, [&] { t.e.in_line.at(2).begun=true; if(when) t.ask("BSTOP 0"); }, [&] { t.e.in_line.at(1).through=true; },
                 [&] { check(t.s.slots[0].free() && t.e.histories[t.s.slots[0].lane].size()==299,"its lane is idle, and holds what was read"); t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; DONE 200 length; BADM 1 1; BDONE 0 0 cancel read 5.0; BT 1 17","ended after it began"); }
    {   // a STOP is for the latest request: too late for its piece, it ends it all the same, and not the one before
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.bgen(1,200); }, [&] { t.e.in_line.at(2).begun=true; t.ask("STOP"); }, [&] { t.e.in_line.at(1).through=true; }, [&] { t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; DONE 200 length; BADM 1 1; BT 0 17; BDONE 1 0 cancel read 5.0","a STOP for the later one"); }
    {   // A stage fails with both on their way: the engine is through, and says it once (main has the last word)
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.bgen(1,200); }, [&] { t.e.in_line.at(2).begun=true; }, [&] { t.e.broken="a stage failed"; }};
        t.run(); check(t.failed=="a stage failed" && t.said()=="DONE 300 length; BADM 0 1; DONE 200 length; BADM 1 1","an engine that fails between the two"); }
    {   // One with no pages for it fails by itself, and the one before it goes on
        InLine t; t.bgen(0,300); t.s.slots[1].sess->refused=true;
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.bgen(1,200); }, [&] { check(t.e.in_line.size()==1 && t.s.slots[1].free(),"it is not in line"); t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; ERR prompt read (BGEN slot 1): no pages; BT 0 17","no pages for the second"); }
    for(const int max_new:{1,9}) {   // It begins and is through right behind a look at the line that found it waiting: it has its answer before its first word all the same
        InLine t; t.bgen(0,300,max_new);
        t.steps={[&] { t.e.after_look=[&] { t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; }; t.ask("QUIT"); }};
        t.run(); t.expect(max_new==1 ? "DONE 300 length; BADM 0 1; BT 0 17; BDONE 0 1 length read 5.0" : "DONE 300 length; BADM 0 1; BT 0 17","a read that begins and ends between two looks"); }
    for(const int n:{200,300}) for(const bool fresh:{false,true}) {   // The only one who writes needs a page and nobody has one: no window can run until the read is through, and the server does not try for ever, but books it. fresh: without a word yet. 300: a long read alone, beside which they would have windows all the time
        InLine t; t.writes(2); t.bgen(0,n); auto& e=t.e; e.histories[2].assign(fnx::KVP_POS,7); e.after_look=[&] { e.available=0; e.pages[1]=0; };
        const auto due=[&] { t.overdue(); if(fresh) t.s.slots[2].produced=0; };
        const std::string answer="DONE "+std::to_string(n)+" length; BADM 0 1";
        t.steps={[&] { e.in_line.at(1).begun=true; due(); }, due, [&] { check(t.said()==answer && e.waits.back()>=1000,"nobody had a window, and the server waits for something to happen"); due(); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect(answer+"; BT 0 17","a writer without a page beside a read"); check(t.s.slots[2].decoding && t.s.slots[2].sat_out>0,"it still waits for one"); }
    {   // A window that fails while a prompt is let in ends the engine, and leaves nobody as the one that is read
        InLine t; auto& e=t.e; t.writes(2); t.bgen(0,200); int as=-1;
        t.steps={[&] { e.in_line.at(1).begun=true; e.restores=true; e.after_settle=[&] { as=t.s.reading; throw std::runtime_error("the cards"); }; t.bgen(1,200); }};
        t.run(); e.after_settle=nullptr; check(t.failed.find("the cards")!=std::string::npos && as==1 && t.s.reading==-1,"a window that fails while a prompt is let in"); }
    {   // BWAIT beside reads in line, every ten seconds, though no window runs: one that is being read and has its answer, and the one in line behind it. Not one that writes, or has been stopped. And nobody once the line has stood still for thirty seconds
        InLine t; auto& e=t.e; t.writes(2); t.bgen(0,200);
        t.steps={[&] { t.named("0","in line, and no stage has begun it"); e.in_line.at(1).begun=true; t.bgen(1,100); }, [&] { t.named("","before ten seconds are over"); t.ten(); },
                 [&] { t.named("0 1","one that is being read, and the one behind it"); e.still_s=29; e.no_news=true; t.ten(); }, [&] { t.named("0 1","a visit that takes its time"); e.still_s=31; t.ten(); },
                 [&] { t.named("","a line that stands still"); e.still_s=0; t.ask("BSTOP 0"); t.ten(); }, [&] { t.named("1","one that has been stopped"); e.in_line.at(1).through=true; t.ten(); },
                 [&] { t.named("1","and one that is over"); e.in_line.at(2).begun=e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 200 length; BADM 0 1; BDONE 0 0 cancel read 5.0; DONE 100 length; BADM 1 1; BT 1 17","who may be silent beside reads in line"); }
    for(const bool stop:{false,true}) {   // One who writes and has no page, while the server sleeps beside a read and nothing is new: no window is tried then in which it could be named. stop: nor is it named once it has been stopped, or behind its end, while the read goes on
        InLine t; auto& e=t.e; t.writes(2); t.s.slots[2].seq=t.f.input.slot_seq[2]=1; t.bgen(0,200); e.histories[2].assign(fnx::KVP_POS,7); e.after_look=[&] { e.available=0; e.pages[1]=0; };   // (seq: a BSTOP is for it)
        t.steps={[&] { e.in_line.at(1).begun=true; t.overdue(); t.ten(); }, [&] { t.named("0 0","it has not been without a page before"); check(t.s.slots[2].sat_out>0,"it has a page"); e.no_news=true; t.ten(); },
                 [&] { t.named("0 2","one without a page, and nothing is new"); if(stop) t.ask("BSTOP 2"); t.ten(); }, [&] { t.named(stop ? "0" : "0 2","one that has been stopped is not named, and nobody else is forgotten"); e.no_news=true; t.ten(); },
                 [&] { t.named(stop ? "0" : "0 2","nor is one that is over"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect(stop ? "DONE 200 length; BADM 0 1; BDONE 2 1 cancel; BT 0 17" : "DONE 200 length; BADM 0 1; BT 0 17","one without a page beside a read"); }
    {   // One who wrote and is put aside comes back when nobody is on the way any more, and is named until then
        InLine t; auto& e=t.e; t.writes(2); t.s.slots[2].seq=t.f.input.slot_seq[2]=1; t.bgen(0,200);
        t.steps={[&] { t.named("0","it still writes"); e.in_line.at(1).begun=true; t.aside(2); t.ten(); }, [&] { t.named("0 2","one that is put aside"); e.no_news=true; t.ten(); }, [&] { t.named("0 2","and nothing is new"); t.ask("BSTOP 2"); t.ten(); },
                 [&] { t.named("0","one that is put aside, and has been stopped"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 200 length; BADM 0 1; BT 0 17","one that is put aside beside a read"); }
    {   // A request with a long prompt waits for those in line to be through, and is named until its read begins, which says by itself how far it is
        InLine t; auto& e=t.e; t.writes(2); t.bgen(0,200);
        t.steps={[&] { e.in_line.at(1).begun=true; t.bgen(1,3000); }, [&] { t.named("0","it has just come"); t.ten(); }, [&] { t.named("0 1","a long prompt behind one in line"); e.still_s=31; t.ten(); },
                 [&] { t.named("","behind one that is stuck"); e.still_s=0; t.s.wait_word=std::chrono::milliseconds(0); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.output.read(); const size_t read=all.find("PP 3000 3000"); check(t.failed.empty() && read!=std::string::npos && all.find("BWAIT",read)==std::string::npos && all.find("BADM 1 1",read)!=std::string::npos,("a long prompt behind one in line: "+t.failed+" "+all).c_str()); }
    {   // ... and so is one that waits for pages, until it has them
        InLine t; auto& e=t.e; t.writes(2); t.bgen(0,200,1);
        t.steps={[&] { e.in_line.at(1).begun=true; e.available=e.pages[1]=0; t.bgen(1,20); }, [&] { t.named("0","it has just come"); t.ten(); }, [&] { t.named("0 1","one that waits for pages"); t.overdue(); t.ten(); }, [&] { t.named("0 1","though a window comes first"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("BADM 1 1")!=std::string::npos,("a request that waits for pages beside a read: "+t.failed+" "+all).c_str()); }
    for(const bool enough:{true,false}) {   // A prompt of a few tokens out of the cache, beside a read on its way. There is just enough room for it: whoever writes takes a page before it is read, and that was set aside for them; it is read at once.
        // Or a page less: it waits, as nobody has any to give but the one that is being read. That one is booked and its reply ends, there is room, and the prompt is read. (Behind it the end of the input is heard as well)
        InLine t; auto& e=t.e; e.paged=true; e.available=enough ? 5 : 4; t.writes(2); e.histories[2].assign(fnx::KVP_POS-1,7); t.bgen(0,200,1);
        t.steps={[&] { e.in_line.at(1).begun=true; e.restores=true; t.bgen(1,20); },
                 [&] { const std::string so=t.said(); check(!e.in_line.empty() && so.rfind("DONE 200 length; BADM 0 1; BT 2 17",0)==0 && (so.find("DONE 20 length; BADM 1 1")!=std::string::npos)==enough && e.pages[2]==2,enough ? "there was room for it" : "the short one waits for a page"); t.overdue(); },
                 [&] { e.in_line.at(1).through=true; { std::lock_guard<std::mutex> lk(t.f.input.mu); t.f.input.eof=true; } }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && e.in_line.empty() && all.find("BT 0 17; BDONE 0 1 length read 5.0")!=std::string::npos && all.find("DONE 20 length; BADM 1 1")!=std::string::npos && all.find("ERR")==std::string::npos,
                                                       ("a short prompt beside a read, "+std::string(enough ? "with just enough pages: " : "a page short: ")+t.failed+" "+all).c_str()); }
    {   // There is no page for it, and whoever wrote is through before there is one: nobody is refused for want of pages while a read is on its way, for that one will have some to give
        InLine t; auto& e=t.e; t.writes(2); t.s.slots[2].max_new=2; t.bgen(0,200,1);
        t.steps={[&] { e.in_line.at(1).begun=true; e.available=e.pages[1]=0; t.bgen(1,20); },
                 [&] { const std::string so=t.said(); check(!t.s.any_decoding() && so.find("BDONE 2 2 length")!=std::string::npos && so.find("ERR")==std::string::npos && so.find("DONE 20 ")==std::string::npos,"refused beside a read on its way"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("ERR")==std::string::npos && all.find("DONE 20 length; BADM 1 1")!=std::string::npos,("a short prompt without a page and nobody who writes: "+t.failed+" "+all).c_str()); }
    {   // Two idle lanes begin as a prompt does. The one that goes along with it for longer is rewound to its checkpoint, and by then the other one holds more of the prompt, but has no checkpoint: read there, it would have to
        // begin anew, in bulk, beside a read on its way. It has one lane, and is read on that, in windows
        InLine t(4); auto& e=t.e; e.paged=e.real=true; const auto prompt=[&](size_t n) { std::vector<int> v; for(size_t k=0;k<n;++k) v.push_back(1000+int(k)%900); return v; };
        e.histories[1]=prompt(1195), e.histories[1].resize(1400,5), t.s.slots[1].sess->at={1185}; e.histories[3]=prompt(1190), e.histories[3].resize(1300,6); e.pages[1]=e.pages[3]=9; t.bgen(0,200);
        std::string line="BGEN 2 9 "+t.number(2,1201); { const auto ids=prompt(1201); for(size_t k=0;k<ids.size();++k) line+=(k ? "," : "")+std::to_string(ids[k]); }
        t.steps={[&] { e.in_line.at(1).begun=true; t.ask(line); }, [&] { check(e.in_line.size()==1 && t.s.slots[2].decoding && t.s.slots[2].lane==1,"it writes by now, on the lane that was got ready for it"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("ERR")==std::string::npos && all.find("DONE 1201 length; BADM 2 1")!=std::string::npos,("a short prompt with two lanes that begin alike: "+t.failed+" "+all).c_str());
        check(std::count(e.actions.begin(),e.actions.end(),"windows-beside")==1 && std::count(e.actions.begin(),e.actions.end(),"rewind")==1,"it was got ready once, and read in windows"); }
    {   // Should the engine have to refuse a read because prompts are in line (Engine::prompt_bulk), that is the end of that request alone: those in line are read, and have their words
        InLine t; auto& e=t.e; e.paged=e.real=true; e.available=40; e.beside=[](int,const std::vector<int>&) { throw fnx::Refused("tokens to read in bulk while prompts are in line"); }; t.bgen(0,200);
        t.steps={[&] { e.in_line.at(1).begun=true; t.bgen(1,20); }, [&] { check(t.s.slots[1].free(),"the slot is free again"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("ERR")!=std::string::npos && all.find("while prompts are in line")!=std::string::npos && all.find("BADM 1")==std::string::npos && all.find("DONE 200 length; BADM 0 1")!=std::string::npos &&
              all.find("BT 0 17")!=std::string::npos,("one that the engine refuses beside those in line: "+t.failed+" "+all).c_str()); }
    {   // No page is free, whoever writes needs one, and a prompt is let in on the only idle lane, which has more than enough: it goes on from a checkpoint in what that lane holds, which goes to host memory first, and
        // the cache has no room for it. In the window before that copy nobody takes that lane: the writer waits for the pages that the prompt does not need
        InLine t; auto& e=t.e; e.paged=e.real=true; e.keeps=0; e.available=3; t.writes(2); e.histories[2].assign(size_t(fnx::KVP_POS-1),7); t.bgen(0,200,1);
        std::vector<int> held; for(int k=0;k<1400;++k) held.push_back(1000+k%900); e.histories[1]=held; e.pages[1]=fnx::Engine::pages_of(held.size()); t.s.slots[1].sess->at={300};
        std::string line="BGEN 1 9 "+t.number(1,400); for(int k=0;k<400;++k) line+=(k ? "," : "")+std::to_string(k<350 ? held[size_t(k)] : 5);
        t.steps={[&] { e.in_line.at(1).begun=true; e.available=0; t.ask(line); }, [&] { check(e.in_line.size()==2 && !e.parks,"nobody has had its lane emptied"); for(auto& [id,x]:e.in_line) x.begun=x.through=true; t.ask("QUIT"); }};
        t.run(); std::istringstream is(t.output.read()); std::string l,done; while(std::getline(is,l)) if(l.rfind("DONE 0 400 ",0)==0) done=l;
        check(t.failed.empty() && done.find(" length 0 0 300")!=std::string::npos,("a prompt on the only idle lane, with no page free: "+t.failed+" "+done).c_str()); }
    for(const char* stop:{"STOP","BSTOP 1"}) for(const bool wanted:{false,true}) {   // It is stopped while its conversation comes out of the cache: it does not go in line, and the stages have nothing of it. wanted: it is not, and does
        InLine t; auto& e=t.e; t.bgen(0,200); e.copying=[&] { if(!wanted) t.ask(stop); };
        t.steps={[&] { e.in_line.at(1).begun=true; e.restores=true; t.bgen(1,300); }, [&] { check(e.in_line.size()==(wanted ? 2u : 1u) && t.s.slots[1].free()==!wanted,"in line, though nobody wants it any more, or not, though somebody does"); for(auto& [id,x]:e.in_line) x.begun=x.through=true; t.ask("QUIT"); }};
        t.run(); e.copying=nullptr; t.expect(wanted ? "DONE 200 length; BADM 0 1; DONE 300 length; BADM 1 1; BT 0 17; BT 1 17" : "DONE 200 length; BADM 0 1; DONE 0 cancel; BADM 1 0; BT 0 17","stopped before it was in line"); }
    {   // One that was put aside for want of pages comes back before another request joins those on their way, however many wait
        InLine t; auto& p=t.s.slots[2]; t.writes(2); t.bgen(0,300); t.e.after_look=[&] { t.aside(2); };
        t.steps={[&] { t.e.in_line.at(1).begun=true; t.bgen(1,200); }, [&] { check(t.e.in_line.size()==1 && t.s.slots[1].free(),"nobody else is let in line while one is put aside"); t.e.in_line.at(1).through=true; },
                 [&] { check(p.decoding && !p.held && t.e.in_line.count(2),"it is back, and then the next one is let in"); t.e.in_line.at(2).begun=t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); const auto& a=t.e.actions; const auto last=[&](const char* what) { return std::find(a.rbegin(),a.rend(),what)-a.rbegin(); };
        check(t.failed.empty() && last("reload")>last("line-begin"),("a paused slot goes before the next request "+t.failed).c_str()); }
    for(const int copies:{0,1,2,3}) {   // Whoever writes has a window right before an admission copies a conversation, while another read is on its way: 1 one that makes room, 2 one that comes out of the cache, 3 both. 0: none is copied, and there is none
        InLine t(4); auto& e=t.e; t.writes(2); t.bgen(0,200); std::vector<double> stood; int windows=0; const auto since=[&] { return std::chrono::duration<double>(std::chrono::steady_clock::now()-t.s.wrote).count(); };
        e.histories[3]={1,2,3}; e.after_settle=[&] { ++windows; }; e.copying=[&] { stood.push_back(since()); };
        t.steps={[&] { e.in_line.at(1).begun=true; if(copies&1) e.available=3, e.pages[3]=9; e.restores=copies&2; t.s.wrote-=std::chrono::seconds(5); t.bgen(1,200); },
                 [&] { check(e.in_line.size()==2 && windows==(copies==3 ? 2 : copies>0),"a window before each copy, and none without"); e.in_line.at(1).through=e.in_line.at(2).begun=e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); e.after_settle=nullptr;
        check(t.failed.empty() && e.parks==(copies&1) && stood.size()==size_t((copies&1)+(copies>>1)) && std::all_of(stood.begin(),stood.end(),[](double s) { return s<1; }),("who writes stood still for a copy, and for what was before it "+t.failed).c_str()); }
    {   // With FNX_JOIN_AT_ONCE its first word comes out of the others' next window: its answer has gone out long before and does not again, and that window is taken in at once where another read is on its way
        setenv("FNX_JOIN_AT_ONCE","500",1); InLine t; unsetenv("FNX_JOIN_AT_ONCE"); t.writes(2); t.bgen(0,200); const std::string both="DONE 200 length; BADM 0 1; BT 0 17; BT 2 17";
        t.steps={[&] { t.e.in_line.at(1).begun=true; t.bgen(1,100); }, [&] { t.e.in_line.at(1).through=true; }, [&] { check(t.said()==both && t.e.tickets.empty(),"a first word in the others' window, beside a read"); t.e.in_line.at(2).begun=t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.rfind(both+"; DONE 100 length; BADM 1 1; BT ",0)==0 && all.find("BT 1 17")!=std::string::npos && all.find("DONE",all.find("BADM 1"))==std::string::npos,("each has its answer once "+all+t.failed).c_str()); }
    {   // What it takes to find out that a prompt does not go in line is part of its reading time
        InLine t; t.bgen(0,200); t.steps={[&] { t.e.in_line.at(1).begun=true; t.e.look_ms=30; t.ask("BGEN 1 9 "+t.ids(3000,1)); }, [&] { t.e.in_line.at(1).through=true; t.ask("QUIT"); }}; t.run();
        std::istringstream is(t.output.read()); std::string l; double ms=-1; while(std::getline(is,l)) if(l.rfind("DONE 1 3000",0)==0) { std::istringstream w(l); std::string x; w>>x>>x>>x>>ms; }
        check(t.failed.empty() && ms>=30 && ms<3000,"the look at a prompt is missing in its reading time"); }
    for(const char* other:{"BGEN 1 9 ","GEN 9 "}) {   // Whatever is no prompt of one piece has the stages to itself: those on their way are through before it begins, and have their first words
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.ask(other+t.number(other[0]=='B' ? 1 : 8,3000)+t.ids(3000,5)); }, [&] { check(t.said()=="DONE 300 length; BADM 0 1","nothing of the other yet"); t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said();
        const auto at=[&](const char* what) { const auto& a=t.e.actions; return std::find(a.begin(),a.end(),what)-a.begin(); };
        check(t.failed.empty() && all.rfind("DONE 300 length; BADM 0 1; BT 0 17; ",0)==0 && at("line-end")<at("read-start") && at("read-start")<(long)t.e.actions.size() && t.e.waits.size()==3,"a prompt of more pieces waits for those in line"); }
    {   // One so short that it is read in windows waits for nobody on their way, and nobody for it: it has its answer and its first word as ever
        InLine t; t.bgen(0,200);
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.bgen(1,20); }, [&] { check(t.e.in_line.size()==1 && t.s.slots[1].decoding,"it writes, and the other is still being read"); t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 200 length; BADM 0 1; PP 20 20; T 17; DONE 20 length; BADM 1 1; BT 0 17","a prompt of a few tokens");
        check(t.e.windows_held==2 && !t.e.windows_free && !t.e.held,"the read on its way holds back for the short one's windows and for its word"); }
    {   // The lane of one on its way is nobody's: not for a prompt that begins as it does, nor to be parked
        InLine t; auto& s=t.s; const auto mine=[&](int n) { std::vector<int> v; std::istringstream is(t.ids(n,1)); for(std::string x; std::getline(is,x,',');) v.push_back(std::stoi(x)); return v; };
        t.e.histories[0]=mine(120); t.bgen(0,300);
        t.steps={[&] { check(s.best_slot(mine(200),1)==1 && s.slots[0].on_way,"another prompt that begins as its lane does"); t.e.lent=true; for(auto& sl:s.slots) sl.idle_since-=std::chrono::hours(1); s.last_upkeep={}; s.upkeep();
                       check(t.e.parks==2 && t.e.histories[0].size()==120,"the idle lanes parked, not this one"); check(!s.make_room(1000,-1),"nor for room"); t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; BT 0 17","a lane whose prompt is on its way"); check(t.e.histories[0].size()==300,"it goes on from what it held"); }
    for(const bool eos:{false,true}) {   // a reply that is over with its first word: BT, then BDONE
        InLine t; t.bgen(0,300,eos ? 9 : 1); if(eos) t.e.word=EOS[0];
        t.steps={[&] { t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect(eos ? "DONE 300 length; BADM 0 1; BT 0 "+std::to_string(EOS[0])+"; BDONE 0 1 stop read 5.0" : "DONE 300 length; BADM 0 1; BT 0 17; BDONE 0 1 length read 5.0","a reply of one token"); check(t.s.slots[0].free(),"its slot is free"); }
    {   // asked to give way it does not: it has begun, or is about to
        InLine t; t.bgen(0,300);
        t.steps={[&] { t.ask("BYIELD 0"); }, [&] { t.e.in_line.at(1).begun=true; t.ask("BYIELD 0"); }, [&] { t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); t.expect("DONE 300 length; BADM 0 1; BT 0 17","a BYIELD for one in line"); }
    {   // A slot that waits for pages has its conversation back once no prompt is on its way, and nobody waits for it meanwhile
        InLine t; auto& p=t.s.slots[2]; t.writes(2); t.bgen(0,300); t.overdue(); t.e.after_look=[&] { t.aside(2); };
        t.steps={[&] { check(!t.s.decode_step() || p.paused,"it came back beside a prompt"); t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; }};
        t.e.after_settle=[&] { if(p.decoding && t.f.input.lines.empty()) t.ask("QUIT"); };
        t.run(); t.e.after_settle=nullptr; check(t.failed.empty() && p.decoding && !p.held && t.e.waits.size()==1 && t.said().rfind("DONE 300 length; BADM 0 1; BT 0 17; ",0)==0,"a paused slot beside a prompt in line"); }
    for(const bool turn:{false,true}) {   // and with the setting off nothing of it: a read as ever. turn: it goes off (to measure it) with one on its way, which is through first
        InLine t; check(std::string(t.s.announces())==" line=1","the front end is told that prompts may be read in line"); if(!turn) { t.s.line_most=0; check(!*t.s.announces(),"and not with the setting off"); t.bgen(0,300); t.ask("QUIT"); t.run(); t.expect("PP 300 300; T 17; DONE 300 length; BADM 0 1","the setting off"); continue; }
        t.bgen(0,300); t.steps={[&] { t.e.in_line.at(1).begun=true; fnx::Engine::line_option.off=true; t.bgen(1,200); }, [&] { t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); fnx::Engine::line_option.off=false; t.expect("DONE 300 length; BADM 0 1; BT 0 17; PP 200 200; BT 0 17; T 17; DONE 200 length; BADM 1 1","turned off with one on its way"); }
}
// FNX_DS41_BALANCE: who begins together goes by the rows that each has in hand
void shared_out() {
    struct Err { FILE* file=std::tmpfile(); int saved=dup(STDERR_FILENO); Err() { std::fflush(stderr); dup2(fileno(file),STDERR_FILENO); }
        std::string end() { std::fflush(stderr); dup2(saved,STDERR_FILENO); std::rewind(file); std::string out; char b[512]; while(std::fgets(b,sizeof b,file)) out+=b; return out; }
        ~Err() { dup2(saved,STDERR_FILENO); close(saved); std::fclose(file); } };
    using Groups=std::vector<std::vector<int>>;
    const auto writes=[](Fixture& f,const std::vector<int>& have) { for(size_t i=0;i<have.size();++i) { auto& sl=f.server->slots[i]; sl.decoding=true; sl.seq=long(i)+1; sl.max_new=1<<30; sl.produced=1; sl.bl.lane=sl.lane;
        sl.bl.ctx={int(41+i)}; sl.bl.drafts.assign(size_t(have[i]-1),0); sl.t0=std::chrono::steady_clock::now(); f.engine.histories[size_t(sl.lane)]={1,2}; } };
    struct Set { explicit Set(const char* how) { if(how) setenv("FNX_DS41_BALANCE",how,1); } ~Set() { unsetenv("FNX_DS41_BALANCE"); } };
    const auto make=[](const char* how) { const Set set(how); return std::make_unique<Fixture>(4); };
    const Groups ever={{0,1},{2,3}}, evened={{0,2},{1,3}};
    for(const char* how:{"1","0",(const char*)nullptr}) {
        auto f=make(how); writes(*f,{7,6,1,2}); f->engine.telling=true; Capture output; f->server->decode_step(); const bool on=how && *how=='1';
        check(f->engine.groups==(on ? evened : ever),"7 6 1 2 rows: 8 and 8, or as ever 13 and 3");
        f->engine.groups.clear(); for(int k=0;k<4;++k) f->server->decode_step();
        const auto& g=on ? evened : ever; check(f->engine.groups==Groups({g[0],g[1],g[0],g[1]}),"the two groups stay as they began");
        f->server->drain_pipe(); std::istringstream all(output.read()); int n=0; for(std::string w,slot,token; all>>w;) if(w=="BT") { all>>slot>>token; ++n; check(std::stoi(token)/1000==std::stoi(slot)+1,"a word went to another stream"); }
        check(n==12,"every window's words"); f->idle(); }
    {   auto f=make("1"); writes(*f,{10,9,1,1}); f->server->decode_step(); check(f->engine.groups==evened && f->server->slots[0].bl.rows()==10 && f->server->slots[1].bl.rows()==9,"no draft is cut where the other window has room");
        f->server->drain_pipe(); auto o=make("0"); writes(*o,{10,9,1,1}); o->server->decode_step(); check(o->engine.groups==ever && o->server->slots[0].bl.rows()+o->server->slots[1].bl.rows()==fnx::MAXT,"as ever they are cut"); o->server->drain_pipe(); }
    {   auto f=make("1"); writes(*f,{3,3,2,3}); f->server->decode_step(); check(f->engine.groups==ever,"a difference of one row is left as it is"); f->server->drain_pipe(); }
    {   auto f=make("1"); writes(*f,{2,2,6,1}); f->server->newcomer=3; f->server->decode_step(); f->server->newcomer=-1; check(f->engine.groups==Groups({{2,3},{0,1}}),"a new one goes with the first window");
        f->server->drain_pipe(); auto o=make("0"); writes(*o,{2,2,6,1}); o->server->newcomer=3; o->server->decode_step(); check(o->engine.groups==Groups({{0,3},{1,2}}),"as ever"); o->server->newcomer=-1; o->server->drain_pipe(); }
    {   // nobody has room to give: their drafts end with their pages, and they begin as ever
        auto f=make("1"); writes(*f,{7,6,1,2}); f->engine.paged=true; f->engine.available=0; for(int i=0;i<4;++i) f->engine.histories[size_t(i)].assign(fnx::KVP_POS-3,7);
        f->server->decode_step(); check(f->engine.groups==ever && f->server->slots[0].bl.rows()==2,"short of pages"); f->server->drain_pipe(); }
    {   auto f=make("1"); writes(*f,{7,6}); f->server->decode_step(); check(f->engine.groups==Groups({{0},{1}}),"two streams"); f->server->drain_pipe(); }
    {   // a lab's file, looked at whenever two windows begin, and the lines about it
        const std::string file="/tmp/sfnx_server_test.balance."+std::to_string(getpid()); const auto put=[&](const char* s) { FILE* x=std::fopen(file.c_str(),"w"); std::fputs(s,x); std::fclose(x); };
        put("0\n"); setenv("FNX_DS41_BALANCE_LOG","1",1); auto f=make(file.c_str()); unsetenv("FNX_DS41_BALANCE_LOG"); Err err;
        for(const char* s:{"0\n","1\n","","0"}) { put(s); f->engine.groups.clear(); writes(*f,{7,6,1,2}); f->server->decode_step(); f->server->drain_pipe(); check(f->engine.groups[1]==(*s=='0' ? ever : evened)[1],"the file says it, and an empty one nothing new"); }
        writes(*f,{7,6,1,2}); f->server->decode_step(); for(int k=0;k<8;++k) f->server->decode_step(); f->server->drain_pipe();
        const std::string said=err.end(); int begin=0,went=0; std::istringstream is(said); std::string last; for(std::string l; std::getline(is,l);) if(l.rfind("sfnx: two windows begin:",0)==0) ++begin; else if(l.rfind("sfnx: two windows went on:",0)==0) ++went,last=l;
        check(said.find("sfnx: two windows begin: 0:7 1:6 2:1 3:2, new -1, halves 13+3, shared out 8+8, 1 change sides; on\n")!=std::string::npos && begin==5 && went==5,"a line for every start, and one for its windows");
        check(std::count(last.begin(),last.end(),'@')==8 && last.rfind("sfnx: two windows went on: 13@",0)==0,"the rows of eight windows"); std::remove(file.c_str());
        std::string why; try { make("/tmp/there/is/none"); } catch(const std::exception& ex) { why=ex.what(); } check(why.find("does not begin with 0 or 1")!=std::string::npos,"no such file"); why.clear();
        try { make("2"); } catch(const std::exception& ex) { why=ex.what(); } check(why.find("0, 1 or a file's path")!=std::string::npos,"another value"); why.clear();
        fnx::two_groups=false; try { make("1"); } catch(const std::exception& ex) { why=ex.what(); } fnx::two_groups=true; check(why.find("two windows on their way")!=std::string::npos,"a server with one window at a time"); }
}
// FNX_DRAFT_EXTRA: as a window settles, the decoder hears of the other group's, unless the groups are about to end
void other_window() {
    Fixture f(4); auto& s=*f.server; for(int i=0;i<4;++i) { auto& sl=s.slots[i]; sl.decoding=true; sl.seq=i+1; sl.max_new=1<<30; sl.produced=1; sl.bl.lane=sl.lane; sl.bl.drafts.assign(size_t(i),0); sl.t0=std::chrono::steady_clock::now(); }
    auto& told=s.dec->beside; const auto last=[&] { return std::make_pair(told.back().rows,told.back().lanes); }; using P=std::pair<int,int>;
    s.decode_step(); check(told.empty() && f.engine.tickets.size()==2,"two windows begin");   // (lanes 0 and 1 with 1 and 2 rows, 2 and 3 with 3 and 4)
    s.decode_step(); check(last()==P(7,2),"the first settles beside the second's seven rows"); s.decode_step(); check(last()==P(3,2),"and the second beside the first one's next");
    s.reading=2; s.decode_step(); check(last()==P(0,0),"a prompt is read"); s.reading=-1; s.decode_step(); check(last()==P(3,2),"and is through");
    { std::istringstream is("BGEN 1 9 1,2,3\n"); f.input.run(is); std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=false; }
    s.decode_step(); check(last()==P(0,0),"a request waits"); { std::lock_guard<std::mutex> lk(f.input.mu); f.input.lines.clear(); } s.decode_step(); check(last()==P(3,2),"it is gone");
    const size_t n=told.size(); s.drain_pipe(); check(told.size()==n+2 && last()==P(0,0) && told[n].lanes==0,"a drain: nothing begins behind it");
}
// Any order of things, by chance: a front end that asks, stops, makes others give way and quits when it likes, reads that get on when they like, and a pool so small that somebody is short of pages most of the time.
// It asks as clients do: conversations of which some begin alike, and some branch off from another; the next turn goes on from all that was said or from most of it; and whoever gave way comes back. The lanes are got
// ready as the real session does it (Engine::real). Whatever is asked for has one answer, no word before it, and one end; who fits is not refused; nobody goes in line whom nobody wants any more, nor does a stage begin them there; and the server hears a QUIT or the end of its input. So
// it does in each state that it can wait in: with reads on their way or none, one of them through or not, nobody who writes, one or more, with a page or without, or put aside. how: FNX_DS41_READ_LINE
struct AnyOrder {
    struct On { explicit On(int how) { fnx::Engine::line_option.how=how; } ~On() { fnx::Engine::line_option.how=0; } } on;
    const int how; const bool roomy, lonely; std::mt19937 r; Capture output; Fixture f; fnx::Engine& e=f.engine; Server& s=*f.server; const int most; const bool early, numbers=up(4)>0;   // roomy: six agents or seven with one system message, and a pool that holds them all: who comes finds its beginning on several lanes. lonely: one who writes for long in a small pool, and others who come for a word or two. early: QUIT or the end of the input whenever it likes
    int asked=0, sent=0, ended=0, control=-1, total=0, rested=0; bool answered=false, quit=false, closed=false; int unwanted=0; long heard=0, gave=0; std::string all;   // control: the slot that is being asked for. unwanted: and it was stopped, 1 before it was in line, 2 there, before a stage had begun it
    struct Talk { std::vector<int> told; bool idle=true; }; std::vector<Talk> talks; std::vector<std::vector<int>> systems, endings;   // what was said in each conversation, what some begin with, and all that branches go on from
    struct Turn { int talk=-1; std::vector<int> ids; std::string head; size_t whole=0; long number=0; int words=0; bool busy=false, live=false, stopped=false; }; std::vector<Turn> turns; std::vector<int> owed;   // by slot. whole: the prompt and all that may come. owed: who gave way there and comes back
    std::map<std::string,long> seen;   // how often each state came up
    std::map<int,int> named; int still=0; long oldest=0;   // named: how often each slot since the last sleep. still: so many sleeps ago the line came to stand still, with `oldest` at its head by the last one
    int up(int n) { return int(r()%unsigned(n)); }
    std::vector<int> some(int n) { std::vector<int> v; for(;n>0;--n) v.push_back(100+up(100000)); return v; }
    const int slow=up(2) ? 1 : roomy || up(2) ? 60 : 500, lasts=lonely ? 500 : slow;   // a read may take so long that whoever writes beside it runs out of pages, and with one who writes alone it does
    AnyOrder(unsigned seed,int how) : on(how), how(how), roomy(seed%7<2), lonely(seed%7>4), r(seed), f(roomy ? 6+int(seed%7) : 3+int(seed%4)), most(roomy ? 40+up(60) : 4+up(9)), early(up(4)==0), turns(s.slots.size()) {
        for(auto& sl:s.slots) sl.decoding=false;
        e.histories[2].clear(); e.paged=e.real=true; e.available=roomy ? 40+up(60) : !lonely && up(3) ? 16+up(16) : 5+up(14); total=pages(); e.keeps=size_t(up(2) ? 0 : 1+up(5)), e.marks=size_t(1+up(roomy ? 2 : 4)); s.look_every=std::chrono::milliseconds(1); s.line_rule.stand_ms=10000; s.keeps_end=false; if(const bool always=!up(3); always || lonely) s.wait_word=std::chrono::milliseconds(0);   // (DeepSeek's)
        for(int k=0;k<2;++k) systems.push_back(some(!roomy && e.available>=28 && up(3)==0 ? 1100+up(200) : 40+up(400)));
        e.after_settle=[this] { hear(); grows(); if(control>=0 && !up(40)) stop(control); if(!up(3)) act(); };
        e.meanwhile=[this](int) { hear(); sleeps(); };
        e.resting=[this] { hear(); rests(); };
        e.beside=[this](int lane,const std::vector<int>& ids) {   // a short prompt is read between the others' layers, on the lane that was got ready for it. What if the lane were chosen now?
            decltype(&s.slots[0]) other=nullptr; size_t most=e.histories[size_t(lane)].size();
            for(auto& o:s.slots) if(o.free() && o.lane>=0 && o.lane!=lane) if(const size_t k=common_prefix(e.histories[size_t(o.lane)],ids); k>most) most=k, other=&o;
            if(!other) return;
            ++seen["another idle lane holds more of it by then"];
            if(ids.size()-1-fnx::Session::usable(e.histories[size_t(other->lane)],other->sess->at,other->sess->half,ids)>=fnx::Session::LEAST) ++seen["another idle lane holds more of it by then, and would begin anew"];
        };
        e.posting=[this] { need(!unwanted,"a prompt goes in line that nobody wants any more"); };
    }
    // Whoever writes may do so faster than the tests' tokens come: another page at each window, as long as its whole reply is to have it anyway. So the pool runs short while somebody is being let in, but by no more than
    // the windows in between can take, and nobody gets a page back but from a lane that gives it up
    const bool fast=up(2)>0 && !lonely; std::vector<int> had;   // had: each lane's pages behind the last window
    void grows() {
        had.resize(e.pages.size());
        for(size_t i=0;i<turns.size();++i) if(const auto& sl=s.slots[i]; sl.decoding && fast && e.available>0 && up(2)) {
            int& has=e.pages[size_t(sl.lane)]; if(has==had[size_t(sl.lane)] && has<fnx::Engine::pages_of(turns[i].whole)) ++has, --e.available;
        }
        had=e.pages;
    }
    int pages() const { int n=e.available; for(int p:e.pages) n+=p; return n; }
    static void need(bool ok,const std::string& what) { if(!ok) throw std::logic_error(what); }
    void tell(const std::string& l) { std::istringstream is(l+"\n"); f.input.run(is); std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=closed; }
    void over(int i) { Turn& t=turns[size_t(i)]; talks[size_t(t.talk)]={t.ids,true}; endings.push_back(t.ids); t.busy=t.live=false; ++ended; }
    void hear() {
        const std::string more=output.read(heard); heard+=long(more.size()); all+=more; std::istringstream is(more);
        for(std::string l; std::getline(is,l);) {
            long of=0; if(const size_t n=l.rfind(" #"); n!=std::string::npos) of=std::stol(l.substr(n+2)), l.erase(n);
            std::istringstream w(l); std::string kind; int a=-1,b=-1; w>>kind>>a>>b; const int whose=kind=="BT" || kind=="BDONE" || kind=="BWAIT" ? a : control; Turn* const t=whose<0 ? nullptr : &turns.at(size_t(whose));
            need(of==(t ? t->number : 0),"another request's number: "+l+" #"+std::to_string(of));
            need(kind!="ERR","somebody who fits was refused: "+l);
            if(kind=="BWAIT") { need(t->live || (a==control && !answered),"it says of one that it waits who is not there"), need(!t->stopped,"it says that one waits who has been stopped"); ++named[a], ++seen["BWAIT"]; }
            if(kind=="YIELDED") need(control==a && !answered,"somebody else gave way"), w>>gave;
            if(kind=="T") need(t && !answered,"a first word behind its answer"), t->words=1, t->ids.push_back(a);
            if(kind=="DONE") need(t && !answered,"an answer for nobody, or a second one"), answered=true;
            if(kind=="BADM") {
                need(a==control && answered,"BADM for another slot, or before DONE"); control=-1, answered=false;
                const long n=std::exchange(gave,0); need(!n || !b,"it gave way, and goes on");
                need(!b || unwanted!=2,"it was stopped before a stage had begun it, and goes on"); if(unwanted==2) ++seen["stopped in line, before a stage begins it"];
                if(b) t->live=true;
                else if(n && up(3)) ++seen["gave way"], owed.push_back(a);
                else { over(a); if(n) tell("BGONE "+std::to_string(a)+" "+std::to_string(n)); }   // (its client has gone: nobody comes for what it had read)
            }
            if(kind=="BT") need(t->live,"a word before its answer, or behind its end"), ++t->words, t->ids.push_back(b);
            if(kind=="BDONE") need(t->live && b==t->words,"an end for nobody, or words that got lost"), over(a);
        }
    }
    bool its(const fnx::Engine::Read& x) const { return control>=0 && s.slots[size_t(control)].on_way && s.slots[size_t(control)].lane==x.lane; }   // whoever is being asked for is in line, and this is it
    bool begin(fnx::Engine::Read& x) { const bool b=e.claim(x); need(!b || !unwanted || !its(x),"a stage begins a prompt that nobody wants any more"); return b; }
    bool get_on() {   // the oldest read that is not through gets further, or the one behind it begins. One that is stopped by then doesn't, and waits for the server
        if(e.held) return false;   // (they hold back)
        fnx::Engine::Read *first=nullptr,*second=nullptr;
        for(auto& [id,x]:e.in_line) if(!x.through && !x.refused) { if(!first) first=&x; else if(!second) second=&x; }
        if(!first) return false;
        if(!first->begun && !up(4)) { e.after_look=[this,first] { if(begin(*first)) first->through=true; }; ++e.moved; return true; }   // (all of it behind the server's next look at the line, before it does anything)
        ++e.moved;
        if(!first->begun) { if(begin(*first)) first->through=!up(4); return true; }
        if(second && !second->begun && how==2 && up(2)) return begin(*second), true;
        return first->through=true;
    }
    bool send(int i) {
        Turn& t=turns[size_t(i)]; t.number=numbers ? 1000+ ++sent : 0; t.words=0; t.stopped=false; control=i; unwanted=0;
        std::string l=t.head+(numbers ? "number="+std::to_string(t.number)+" " : ""); for(size_t k=0;k<t.ids.size();++k) l+=(k ? "," : "")+std::to_string(t.ids[k]);
        tell(l); if(!up(40)) stop(i);   // (its line is still in the queue)
        return true;
    }
    bool ask() {
        if(quit || control>=0) return false;
        std::vector<int> idle, waits; for(size_t i=0;i<turns.size();++i) if(!turns[i].busy) idle.push_back(int(i));
        for(size_t k=0;k<talks.size();++k) if(talks[k].idle) waits.push_back(int(k));
        if(!owed.empty() && (idle.empty() || asked==most || up(2))) { const size_t k=size_t(up(int(owed.size()))); const int i=owed[k]; owed.erase(owed.begin()+long(k)); ++seen["came back"]; return send(i); }
        if(asked==most || idle.empty()) return false;
        const int i=idle[size_t(up(int(idle.size())))], max_new=1+up(roomy ? 30 : lonely ? (asked%4 ? 3 : 8000) : up(4) ? 4000 : 60); Turn t; t.busy=true;
        const bool beside=!e.in_line.empty() && up(3);   // a short turn, to be read between the others' layers
        const auto anew=[&](std::vector<int> ids) { t.talk=int(talks.size()), talks.push_back({}), t.ids=std::move(ids); };
        if(roomy && (talks.size()<turns.size() || !up(3))) anew(systems[0]);
        else if(!waits.empty() && (beside || up(3)) && up(3)) t.talk=waits[size_t(up(int(waits.size())))], t.ids=talks[size_t(t.talk)].told;
        else if(!endings.empty() && up(3)) anew(endings[size_t(up(int(endings.size())))]);
        else anew(systems[size_t(up(roomy ? 6 : 2)==1)]);
        if(!t.ids.empty() && !up(3)) for(int k=1+up(30);k>0 && size_t(k)<t.ids.size();--k) t.ids[t.ids.size()-size_t(k)]=90;   // (its last words come back otherwise than they were written)
        const auto adds=[&](int n) { t.ids.push_back(TURN); for(int x:some(n)) t.ids.push_back(x); };
        adds(beside || up(2) ? 1+up(20) : up(8) ? 40+up(400) : 2100+up(200));
        if(fnx::Engine::pages_of(t.ids.size()+size_t(max_new)+fnx::MAXT)>=total) t.ids=some(20+up(200)), adds(1+up(60));   // (by itself everybody fits)
        const int words=std::min(max_new,(total-1)*fnx::KVP_POS-int(t.ids.size())-fnx::MAXT); t.whole=t.ids.size()+size_t(words+fnx::MAXT);
        t.head="BGEN "+std::to_string(i)+" "+std::to_string(words)+(up(roomy ? 2 : 4) ? " " : " ckpt=0 ");
        talks[size_t(t.talk)].idle=false; turns[size_t(i)]=std::move(t); ++asked; return send(i);
    }
    void leave() { quit=true; if(up(2)) return tell("QUIT"); closed=true; { std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=true; } e.line_poke(); }
    void stop(int i) {   // whoever is being asked for by STOP or BSTOP, the others by BSTOP. From here on it is not to go in line, and if it is there, no stage is to begin it that has not yet
        if(i==control) { unwanted=s.slots[size_t(i)].on_way ? 2 : 1; for(const auto& [id,x]:e.in_line) if(its(x) && x.begun) unwanted=0; }
        turns[size_t(i)].stopped=true;
        tell(i==control && up(2) ? "STOP" : "BSTOP "+std::to_string(i));
    }
    bool act() {
        if(early && !quit && !up(30)) return leave(), true;
        switch(up(12)) {
            case 0: case 1: if(up(lasts)) break; return get_on();
            case 2: case 3: return ask();
            case 4: if(const int i=up(int(turns.size())); turns[size_t(i)].busy && std::find(owed.begin(),owed.end(),i)==owed.end() && !up(4)) stop(i); else if(control>=0 && up(2)) tell("BYIELD "+std::to_string(control)); return false;
            default: if(e.in_line.empty()) return false;   // (time goes by: whoever writes has a window due)
        }
        s.wrote-=std::chrono::hours(1);
        return std::any_of(s.slots.begin(),s.slots.end(),[](const auto& sl) { return sl.decoding; });
    }
    void sleeps() {   // it has looked at the line as it stands, and waits for news
        int writes=0,aside=0; for(const auto& sl:s.slots) writes+=sl.decoding, aside+=sl.paused;
        ++seen["sleeps, "+std::to_string(e.in_line.size())+" on their way, "+(writes ? "some write" : aside ? "some are put aside" : "nobody writes")+(e.available ? "" : ", no page")];
        need(!e.in_line.empty() && !e.in_line.begin()->second.through,"the server sleeps, and the oldest read is through");
        for(const auto& sl:s.slots) if(sl.sat_out) { ++seen["sleeps, and somebody waits for a page"]; break; }
        if(aside) ++seen["sleeps, and somebody is put aside"];
        if(!s.wait_word.count()) {   // (ten seconds are always over)
            const bool same=std::exchange(oldest,e.in_line.begin()->first)==oldest;
            for(size_t i=0;i<turns.size();++i) if(const auto& sl=s.slots[i]; !still && !turns[i].stopped && (sl.on_way || sl.paused || sl.sat_out>0 || int(i)==s.let_in)) {
                need(named[int(i)],"the server sleeps, and has not said who may be silent: slot "+std::to_string(i)); ++seen[sl.on_way ? (turns[i].live ? "named: read, and answered" : "named: in line") : sl.paused ? "named: put aside" : sl.sat_out>0 ? "named: without a page" : "named: let in"]; }
            if(still>1 && same) { for(const auto& [i,n]:named) need(!n,"the line stands still, and slot "+std::to_string(i)+" is named"); ++seen["nobody is named, the line stands still"]; }
            named.clear(); still=still ? (up(3) ? still+1 : 0) : !up(12); e.still_s=still ? 31 : up(30);
        }
        { std::lock_guard<std::mutex> lk(f.input.mu); if(f.input.running>0) ++seen["sleeps, and an admission waits"]; }
        if(!up(5)) { ++seen["nothing is new, the wait is over by its time"]; e.no_news=true; return; }
        if(((roomy || up(2)) && ask()) || act()) return;   // (somebody comes while it is being read)
        if(writes && up(lasts)) { s.wrote-=std::chrono::hours(1); return; }
        need(get_on(),"the server sleeps, and nothing is left to wake it");
    }
    void rests() {   // nobody writes, and nothing is on its way
        need(++rested<5000,"the server rests for ever");
        if(bool nothing=false; [&] { std::lock_guard<std::mutex> lk(f.input.mu); return nothing=f.input.lines.empty(); }()) need(control<0 && ended+int(owed.size())==asked,"the server rests, and somebody has no answer or no end");
        if(control<0 && !ask() && !quit) leave();
    }
    std::string run() {
        try { s.run(); hear(); } catch(const std::exception& ex) { return ex.what(); }
        if(!quit) return "the server ended by itself";
        if(!early && (ended!=asked || control>=0)) return "it ended before the last of them had their end";
        for(const auto& what:e.actions) if(what=="unload" || what=="reload" || what=="park" || what=="restore" || what=="rewind" || what=="clone" || what=="windows-beside" || what=="no-room" || what=="stopped-first" || what=="not-begun" || what=="line-drop") ++seen[what];
        return pages()==total ? "" : "pages that nobody has";
    }
};
void any_order() {
    std::map<std::string,long> seen; long requests=0;
    for(unsigned seed=1;seed<=400;++seed) for(int how:{0,1,2}) {
        if(seed%2) setenv("FNX_DONE_EARLY","1",1); if(seed%3==0) setenv("FNX_JOIN_AT_ONCE","60000",1);
        AnyOrder t(seed,how); unsetenv("FNX_DONE_EARLY"); unsetenv("FNX_JOIN_AT_ONCE");
        const std::string why=t.run(); requests+=t.asked;
        for(const auto& [what,n]:t.seen) seen[what]+=n;
        if(!why.empty()) throw std::runtime_error("any order, seed "+std::to_string(seed)+", FNX_DS41_READ_LINE="+std::to_string(how)+": "+why+"\n"+t.all);
    }
    std::string all; for(const auto& [w,n]:seen) all+="; "+w+": "+std::to_string(n);
    std::fprintf(stderr,"sfnx_server_test: any order, %ld requests%s\n",requests,all.c_str());
    for(const char* what:{"sleeps, 1 on their way, some write, no page","sleeps, 2 on their way, some write","sleeps, 1 on their way, nobody writes","sleeps, and somebody waits for a page","sleeps, and an admission waits","unload","reload",
                          "park","gave way","came back","restore","rewind","windows-beside","another idle lane holds more of it by then, and would begin anew","stopped-first","stopped in line, before a stage begins it","not-begun","named: read, and answered","named: in line","named: without a page","named: let in","nobody is named, the line stands still"})
        if(!seen[what]) throw std::runtime_error(std::string("any order never came to: ")+what);
}
int main() {
    try {
        shared_out();
        other_window();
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
        {   // it counts from where their last window began, however long that one took
            setenv("FNX_JOIN_AT_ONCE","50",1); Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.launch(); f.engine.after_settle=[] { usleep(80000); }; f.server->decode_step(); f.engine.after_settle=nullptr;
            const size_t n=f.engine.groups.size(); f.server->progress(2,3)(7999,8000); f.idle(); check(f.engine.groups.size()>n,"their last window began 80 ms ago, and with 50 they go without another"); }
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
        for(int slot:{2,-1}) {   // asked to give way, a read does while more than a window's rows are left of it; its last rows it reads. A stop ends it anywhere
            Fixture f; if(slot<0) f.input.solo_yield_slot=2, f.input.solo_yield_upto=3; else f.input.yield_upto[2]=3;
            const auto progress=f.server->progress(slot,3);
            auto ended=[&](int done) { try { progress(done,8000); } catch(const Interrupted& it) { check(it.read==done,"as far as the read got"); return true; } return false; };
            check(ended(4096) && ended(8000-fnx::MAXT-1),"a read asked to give way"); check(!ended(8000-fnx::MAXT) && !ended(7995),"no way given with the first token next");
            f.engine.use_lane(2); f.engine.histories[2].assign(7995,1); check(!ended(4096),"nor after a pass's first chunk once both are read");
            if(slot<0) f.input.stop_now=true; else f.input.bstop_upto[2]=3;
            check(ended(7995),"a stopped read"); }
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
        for(int line:{0,1,2}) {   // DeepSeek's read that is asked to give way: in its middle it does. Once it is through it keeps its turn where prompts go in line, and only there: not where they go one at a time for now (1); a BSTOP ends it all the same
            const bool keeps=line==2; std::optional<InLine::On> on; if(line) on.emplace(); fnx::Engine::line_option.off=line==1; struct Off { ~Off() { fnx::Engine::line_option.off=false; } } off;
            Fixture f; f.server->keeps_end=false; f.input.yield_upto[2]=3;
            const auto ends=[&](int done) { try { f.server->progress(2,3)(done,1200); } catch(const Interrupted& it) { check(it.read==done,"where the read ended"); return true; } f.idle(); return false; };
            check(ends(600) && ends(1200-fnx::MAXT-1),"a read with more to come did not give way");
            check(ends(1200-fnx::MAXT)==!keeps && ends(1199)==!keeps,"a read that is through gave way, or one that should have did not");
            f.input.bstop_upto[2]=3; check(ends(1199),"a BSTOP at the read's end was not heard"); }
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
        { InLine t; check(bool(t.f.input.heard),"prompts in line, and nobody hears of a line"); t.f.server.reset(); check(!t.f.input.heard,"a line would be told to a server that is gone"); }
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
            for(int join:{0,1}) {   // prompts in line for the stages (FNX_DS41_READ_LINE): the first word comes by the slot there, out of a window of its own or the others', and one is withdrawn
                const auto prompt=[](int slot,int n) { std::vector<int> v; for(int i=0;i<n;++i) v.push_back(1000*(slot+1)+i%900+100); return v; };
                write(key(prompt(0,100))+" 3 length 7,8,9\n"+key(prompt(1,100))+" 1 length 5\n"+key(prompt(2,100))+" 0 cancel -\n");
                setenv("FNX_REPLIES_IN",file.c_str(),1); setenv("FNX_REPLIES_CONFIRM","1",1); if(join) setenv("FNX_JOIN_AT_ONCE","60000",1);
                std::string words; { InLine t; for(const char* k:{"FNX_REPLIES_IN","FNX_REPLIES_CONFIRM","FNX_JOIN_AT_ONCE"}) unsetenv(k);
                    t.bgen(0,100,3); t.bgen(1,100,1); int left=2;
                    t.e.meanwhile=[&](int i) {   // one thing at each wait: a piece begins, or is through
                        if(i>60) throw std::runtime_error("in line: the server waits for ever");
                        t.overdue();
                        for(auto& [id,p]:t.e.in_line) { if(!p.begun) { p.begun=true; return; } if(!p.through) { p.through=true; if(!--left) t.ask("QUIT"); return; } } };
                    t.s.run(); for(int i=0;i<100 && t.s.any_decoding();++i) t.s.decode_step();
                    t.s.drain_pipe(); words=t.output.read(); }
                for(const char* has:{"BT 0 7\n","BT 0 8\n","BT 0 9\n","BDONE 0 3 length ","BT 1 5\n","BDONE 1 1 length "}) check(words.find(has)!=std::string::npos,(std::string("in line: ")+has+": "+words).c_str());
                check(words.find("BT 0 17")==std::string::npos && words.find("BT 1 17")==std::string::npos,"a word of the engine's own among prompts in line"); }
            {   // not outside the slots' windows, and not without drafts
                Capture output; setenv("FNX_REPLIES_IN",file.c_str(),1); setenv("FNX_REPLIES_CONFIRM","1",1); Fixture f; for(auto& s:f.server->slots) s.decoding=false;
                std::istringstream lines("GEN 5 11,12,13\n"); f.input.run(lines); f.server->run(); check(output.read().find("ERR GEN: not with FNX_REPLIES_IN")!=std::string::npos,"a request that runs alone");
                fnx::drafts_from=fnx::BatchDrafts::off; std::string why; try { Fixture g; } catch(const std::exception& ex) { why=ex.what(); } fnx::drafts_from=fnx::BatchDrafts::mtp;
                check(why.find("need slots with drafts")!=std::string::npos,"a server without drafts");
                unsetenv("FNX_REPLIES_CONFIRM"); why.clear(); try { Fixture g; } catch(const std::exception& ex) { why=ex.what(); } unsetenv("FNX_REPLIES_IN");
                check(why.find("set FNX_REPLIES_CONFIRM=1")!=std::string::npos,"a variable that leaked"); }
            std::remove(file.c_str()); }
        std::puts("sfnx_server_test: a lab's replies: ok");
        any_order();
        for(const char* early:{"0","1"}) for(const bool numbers:{false,true}) setenv("FNX_DONE_EARLY",early,1), InLine::numbers=numbers, reads_in_line();   // (neither an end that is told early nor a number changes anything)
        unsetenv("FNX_DONE_EARLY"); InLine::numbers=false;
        std::puts("sfnx_server_test: real Server prefix/park/arena/prompt/admission/solo/BSTOP/QUIT/EOF and shortage-with-peer barriers: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"sfnx_server_test: %s\n",ex.what()); return 1; }
}
