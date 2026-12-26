// Include the production Server itself. Only model/Engine/Session/BatchDecoder execution is instrumented.
#define SFNX_SERVER_TEST
#include "sfnx.cpp"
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
    struct On { explicit On(int how=2) { fnx::Engine::line_option.how=how; } ~On() { fnx::Engine::line_option.how=0; } } on;   // (before the server is made, which reads it then)
    Capture output; Fixture f; fnx::Engine& e=f.engine; Server& s=*f.server; std::vector<std::function<void()>> steps; std::string failed;
    explicit InLine(int batch=3,int how=2) : on(how), f(batch) {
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
        t.run(); const std::string all=t.output.read(); const size_t read=all.find("PP 2999 3000"); check(t.failed.empty() && read!=std::string::npos && all.find("BWAIT",read)==std::string::npos && all.find("BADM 1 1",read)!=std::string::npos,("a long prompt behind one in line: "+t.failed+" "+all).c_str()); }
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
        t.run(); t.expect("DONE 200 length; BADM 0 1; PP 19 20; T 17; DONE 20 length; BADM 1 1; BT 0 17","a prompt of a few tokens");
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
        InLine t; check(std::string(t.s.announces())==" line=1","the front end is told that prompts may be read in line"); if(!turn) { t.s.line_most=0; check(!*t.s.announces(),"and not with the setting off"); t.bgen(0,300); t.ask("QUIT"); t.run(); t.expect("PP 299 300; T 17; DONE 300 length; BADM 0 1","the setting off"); continue; }
        t.bgen(0,300); t.steps={[&] { t.e.in_line.at(1).begun=true; fnx::Engine::line_option.off=true; t.bgen(1,200); }, [&] { t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); fnx::Engine::line_option.off=false; t.expect("DONE 300 length; BADM 0 1; BT 0 17; PP 199 200; BT 0 17; T 17; DONE 200 length; BADM 1 1","turned off with one on its way"); }
}
// Any order of things, by chance: a front end that asks, stops, makes others give way and quits when it likes, reads that get on when they like, and a pool so small that somebody is short of pages most of the time.
// It asks as clients do: conversations of which some begin alike, and some branch off from another; the next turn goes on from all that was said or from most of it; and whoever gave way comes back. The lanes are got
// ready as the real session does it (Engine::real). Whatever is asked for has one answer, no word before it, and one end; who fits is not refused; nobody goes in line whom nobody wants any more, nor does a stage begin them there; and the server hears a QUIT or the end of its input. So
// it does in each state that it can wait in: with reads on their way or none, one of them through or not, nobody who writes, one or more, with a page or without, or put aside. how: FNX_DS41_READ_LINE
struct AnyOrder {
    struct On { explicit On(int how=2) { fnx::Engine::line_option.how=how; } ~On() { fnx::Engine::line_option.how=0; } } on;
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
// A writer that was paused for want of pages goes on, though others come without end: each while the one before it still writes. A pool of 30 pages, 8 of them for its text: beside anybody it takes 16
// more for each of the two, which is more than there are. (Codex's finding of 24 December 2026: with every page that came free the next request was let in.)
void paused_goes_on() {
    for(const int how:{0,2}) for(const int tokens:{4,120}) for(const bool stopped:{false,true}) {   // (4 are read in windows, 120 go in line where there is one)
        InLine t(4,how); check((t.s.line_most>0)==(how>0),"a server with prompts in line, or without"); auto& e=t.e; auto& p=t.s.slots[1]; e.paged=true; e.available=30-4;     // (each lane has one page from the start)
        t.writes(0); t.s.slots[0].max_new=6; t.aside(1); p.held->tokens.assign(1500,5); p.seq=2; p.max_new=3; p.produced=1;
        int asked=0, before=-1; bool beside=false;
        const auto answered=[&] { const std::string said=t.output.read(); int n=0; for(size_t at=0;(at=said.find("BADM ",at))!=std::string::npos;++at) ++n; return n; };
        e.after_settle=[&] {                                                    // (as the front end: one at a time, and the next as soon as only one writes)
            beside=beside || (p.paused && !e.in_line.empty());
            if(before<0 && !p.paused) before=asked, t.f.input.eof=true;
            int writes=0, slot=-1; for(int i=0;i<4;++i) { const auto& sl=t.s.slots[(size_t)i]; writes+=sl.decoding; if(i!=1 && sl.free()) slot=i; }
            if(before<0 && asked==60) t.f.input.eof=true;
            if(before<0 && asked<60 && writes<2 && slot>=0 && answered()==asked) ++asked, t.bgen(slot,tokens,6);
            if(stopped && asked==1) t.f.input.bstop_upto[1]=2;
        };
        e.meanwhile=[&](int) { beside=beside || (p.paused && !e.in_line.empty()); for(auto& [id,x]:e.in_line) x.begun=x.through=true; };
        std::string failed; try { t.s.run(); } catch(const std::exception& ex) { failed=ex.what(); }
        e.after_settle=nullptr;
        check(!beside,"a prompt went in line while a writer was paused"); check((e.posted>0)==(how>0 && tokens>32 && asked>0),"the prompt that waited goes in line where it is long enough");
        if(!failed.empty() || before<0 || before>1) throw std::runtime_error("a paused writer waits behind "+std::to_string(asked)+" requests that came later ("+failed+")"+(how ? ", prompts in line" : ""));
        const std::string said=t.output.read(); const size_t its=said.find("BT 1 "), next=said.find("BADM ");
        check(stopped ? its==std::string::npos : its!=std::string::npos && (next==std::string::npos || its<next),"who was paused goes on before the next one is let in, or it was told to stop");
    }
}

static void yielded_reads() {
    std::string failures;
    {   // The arena has lent experts and the lane was idle before this read started.
        Capture output;
        Fixture f;
        f.engine.paged=f.engine.telling=true;
        auto& s=*f.server;
        s.slots[2].idle_since=std::chrono::steady_clock::now()-IDLE_PARK;
        f.engine.passing=[&](int) { f.input.yield_upto[2]=3; };
        GenReq r;
        r.slot=2; r.seq=3; r.max_new=9; r.ids.assign(700,5);
        s.admit(r);
        const int held=f.engine.lane_pos(s.slots[2].lane);
        check(held==350 && f.input.owed[2]==3,"a partially read prompt gave way");
        f.engine.lent=true;
        s.last_upkeep={};
        s.upkeep();
        if(f.engine.parks || f.engine.lane_pos(s.slots[2].lane)!=held)
            failures+="arena upkeep parked a read that just gave way; ";
    }
    for(const bool enabled:{false,true}) {
        if(enabled) {
            setenv("FNX_JOIN_AT_ONCE","1",1);
            setenv("FNX_READS_IN_ROW","2",1);
        }
        Capture output;
        Fixture f(4);
        unsetenv("FNX_JOIN_AT_ONCE");
        unsetenv("FNX_READS_IN_ROW");
        f.engine.real=f.engine.paged=true;
        f.engine.histories[2].clear();
        auto& s=*f.server;
        GenReq reader;
        reader.slot=2; reader.seq=3; reader.number=3; reader.max_new=9; reader.ids.assign(12001,5);
        f.engine.passing=[&](int) { f.input.yield_upto[2]=3; };
        s.admit(reader);
        f.engine.passing=nullptr;
        const std::string yielded=output.read();
        const size_t pass=yielded.find("PP 6000 12001 #3\n"), gave=yielded.find("YIELDED 2 6000 3 #3\n");
        check(pass<gave && gave!=std::string::npos,"the whole read gave way at its first pass");
        const bool wrote=yielded.find("BT 0 ",pass)<gave;
        if(wrote!=enabled) failures+="wrong writer window before giving way; ";

        GenReq short_turn;
        short_turn.slot=3; short_turn.seq=4; short_turn.number=4; short_turn.max_new=9; short_turn.ids.assign(20,6);
        s.admit(short_turn);
        check(output.read().find("BADM 3 1 #4\n")!=std::string::npos,"the short turn was admitted");
        if(!enabled) continue;
        check(s.in_row==1 && !s.slots[3].produced,"the short turn joined and waits for its first window");
        const size_t before=output.read().size();
        reader.seq=reader.number=5;
        s.admit(reader);
        const auto resumed=output.read().substr(before);
        const size_t read=resumed.find("PP 6000 12001 #5\n");
        check(read!=std::string::npos,"the whole read resumed from its saved prefix");
        if(resumed.find("BT 0 ")>=read || resumed.find("BT 3 ")>=read)
            failures+="writers waited for the resumed long pass; ";
        s.drain_pipe();
        f.idle();
    }
    if(!failures.empty()) throw std::runtime_error(failures);
}

int main() {
    try {
        yielded_reads();
        paused_goes_on();
        for (int batch : {6, 8, 10}) {
            InLine t(batch);
            for (int i = 0; i < batch; ++i) t.writes(i);
            t.f.launch();
            t.s.drain_pipe();
            t.f.idle();
            for (int i = 0; i < batch; ++i)
                check(t.s.slots[i].produced == 2, "each conversation emitted one token");
            const std::string last = std::to_string(batch - 1);
            t.ask("BGEN " + last + " 100 1");
            std::string request;
            check(t.f.input.next(request, t.s.slots.back().seq, false), "the last slot has a request number");
            t.f.launch();
            t.ask("BSTOP " + last);
            t.s.drain_pipe();
            t.f.idle();
            check(!t.s.slots.back().decoding, "the last conversation stopped with a window in flight");
            t.writes(batch - 1);
            t.f.launch();
            t.s.drain_pipe();
            t.f.idle();
            check(t.s.slots.back().produced == 2, "the last conversation rejoined");
        }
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
        for(int without:{0,1,2,3}) for(const char* rows:{"0","1","2"}) {   // it does nothing by halves: no two groups, or no drafts, or no second process for the reads in a row, and the server does not start
            setenv("FNX_JOIN_AT_ONCE","500",1); setenv("FNX_READS_IN_ROW",rows,1); fnx::drafts_from=without==1 ? fnx::BatchDrafts::off : fnx::BatchDrafts::mtp; fnx::two_groups=without; fnx::two_processes=without!=2; std::string why;
            try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW"); fnx::drafts_from=fnx::BatchDrafts::mtp; fnx::two_groups=fnx::two_processes=true;
            check(without==3 || (without==2 && *rows=='0') ? why.empty() : why.find(*rows=='0' ? "FNX_JOIN_AT_ONCE needs DeepSeek's two groups" : "FNX_READS_IN_ROW needs")==0,"a server that takes the setting and cannot do it"); }
        for(const bool alone:{true,false}) for(const char* rows:{"","0","1","2"}) {   // Flash-Next's joins with FNX_READS_IN_ROW and not without, DeepSeek's by itself; and nothing but that setting changes what else a server does
            const bool in_row=*rows>'0'; std::string why, says; bool later=false; fnx::joins_alone=alone; setenv("FNX_JOIN_AT_ONCE","500",1); if(*rows) setenv("FNX_READS_IN_ROW",rows,1);
            try { Fixture f; later=f.server->cache->runs_ahead; says=f.server->announces(); } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW"); fnx::joins_alone=true;
            check(why.empty()==(alone || in_row) && (why.empty() || why.find("FNX_JOIN_AT_ONCE needs DeepSeek's two groups of streams")==0),"with the setting off a server is what it was");
            if(why.empty()) check(later==in_row,"whether a checkpoint's other half is waited for"); if(why.empty()) check(says==(*rows=='2' ? " line=1" : ""),"what the front end is told of the answers"); }
        {   // it counts from where their last window began, however long that one took
            setenv("FNX_JOIN_AT_ONCE","50",1); Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.launch(); f.engine.after_settle=[] { usleep(80000); }; f.server->decode_step(); f.engine.after_settle=nullptr;
            const size_t n=f.engine.groups.size(); f.server->progress(2,3)(7999,8000); f.idle(); check(f.engine.groups.size()>n,"their last window began 80 ms ago, and with 50 they go without another"); }
        for(int join:{0,500}) {   // nor with the setting that admits without any window
            if(join) setenv("FNX_JOIN_AT_ONCE","500",1); setenv("FNX_DS41_DRAFT_FIRST","1",1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_DS41_DRAFT_FIRST");
            check((why.find("one or the other")!=std::string::npos)==(join>0),"both settings together, or one of them alone refused"); }
        for(int held:{0,2}) for(int others:{0,1,2}) for(int max_new:{1,9}) for(int on:{0,1,2}) {   // ... and beside others that stream's first row goes with the first of their windows, which begin before the next request is looked at
            if(on) setenv("FNX_JOIN_AT_ONCE","60000",1); if(on==2) setenv("FNX_READS_IN_ROW","1",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].decoding=i<others;
            f.engine.telling=true; f.engine.histories[0]={1,2,3,4,5}; f.engine.histories[1]={1,2,3,4,5,6,7}; f.server->slots[0].bl.ctx={41}; f.server->slots[1].bl.ctx={42};
            f.server->slots[2].sess->held=held; fnx::tail_rows=held;   // the read leaves so many rows of the prompt to the first window: they come first there
            f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=max_new; r.ids={11,12,13}; f.server->admit(r); fnx::tail_rows=0;
            auto says=[&](const char* what) { return output.read().find(what)!=std::string::npos; };
            if(!on || !others || (held && on==1)) { check(says("T 3003\n") && f.engine.tickets.empty() && f.engine.lane_history(2)==r.ids,"a first window that nobody else waits behind"); continue; }   // (DeepSeek's joins with one row)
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
        for(const char* row:{"-1","9","2x"}) { setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW",row,1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); }
            unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW"); check(why.find("FNX_READS_IN_ROW")!=std::string::npos,"a number of reads in a row that there is not"); }
        { setenv("FNX_READS_IN_ROW","2",1); std::string why; try { Fixture f; } catch(const std::exception& ex) { why=ex.what(); } unsetenv("FNX_READS_IN_ROW");
            check(why.find("FNX_READS_IN_ROW needs FNX_JOIN_AT_ONCE")==0,"reads in a row whose streams have a window of their own"); }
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
        for(const bool alike:{false,true}) for(const std::string how:{"stopped","told to give way","the others are through","stopped before"}) {   // what comes between the answer and the first word. alike: both chunks of the last pass say its end
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=how=="the others are through" ? 3-alike : 1<<30;   // (a word behind its last pass's first chunk, if that is not its end yet, and one behind its answer)
            f.engine.telling=true; f.engine.histories[2]={}; bool after=false;
            f.engine.after_settle=[&]{ usleep(3000); if(after || output.read().find("BADM 2 1 #17\n")==std::string::npos) return; after=true; if(how=="stopped") f.input.bstop_upto[2]=3; if(how=="told to give way") f.input.yield_upto[2]=3; };
            if(how=="stopped before") f.input.bstop_upto[2]=3;
            GenReq r; r.slot=2; r.seq=3; r.number=17; r.max_new=2; r.ids={11,12,13}; usleep(3000); fnx::Session::chunks=2; fnx::Session::alike=alike; f.server->admit(r); fnx::Session::chunks=1; fnx::Session::alike=false; f.engine.after_settle=nullptr;
            check(f.engine.tickets.empty(),"the next request is looked for first"); check(after==(how!="stopped before"),"the others have a window behind the answer, which has its request's number");
            if(how=="stopped before") { check(output.read().find(alike ? "DONE 0 2 " : "DONE 0 1 ")!=std::string::npos && output.read().find("cancel")!=std::string::npos && output.read().find("BADM 2 0 #17\n")!=std::string::npos && !f.server->slots[2].decoding,"stopped before its answer: that is the answer"); f.idle(); continue; }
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
        for(const bool stop:{false,true}) {   // a read is over with its last pass and not a few rows before it: a checkpoint at 2,040 of 2,048 tokens, up to 15 of which could go in the first window, and a pass behind it all the same
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.engine.telling=true; f.engine.histories[2]={}; f.engine.passing=[](int) { usleep(3000); }; fnx::tail_rows=15; fnx::Session::passes={1000,2040};
            std::vector<size_t> held; f.engine.after_settle=[&]{ const size_t n=f.engine.histories[2].size(); if(held.empty() || held.back()!=n) held.push_back(n); if(stop && n==2040) f.input.bstop_upto[2]=3; };
            GenReq r; r.slot=2; r.seq=3; r.max_new=9; r.ids.assign(2048,5); f.server->admit(r); f.engine.after_settle=nullptr; f.engine.passing=nullptr; fnx::tail_rows=0; fnx::Session::passes={};
            const std::string said=output.read(); size_t at=0; for(const char* l:{"PP 0 2048\n","PP 1000 2048\n","PP 2040 2048\n","PP 2047 2048\n","DONE 0 ","BADM 2 "}) { at=said.find(l,at); check(at!=std::string::npos,"its progress to the end, and then its answer"); }
            check(said.find(stop ? "BADM 2 0\n" : "BADM 2 1\n")!=std::string::npos && (said.find(" cancel ")!=std::string::npos)==stop && f.server->slots[2].decoding!=stop,"a stop before the last pass is heard");
            check(held==(stop ? std::vector<size_t>{1000,2040} : std::vector<size_t>{1000,2040,2047}),"the lane holds what the progress says, as the others have their window"); f.server->drain_pipe(); }
        for(int held:{0,2}) {   // between its answer and the end of its read a request may be without a word, and says so; stopped before its first window it says what of its prompt is not in its lane
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.engine.telling=true; f.engine.histories[2]={}; f.engine.passing=[](int) { usleep(3000); }; fnx::tail_rows=f.server->slots[2].sess->held=held; int asked=0;
            f.engine.after_settle=[&]{ if(output.read().find("BADM 2 1 #17\n")==std::string::npos || asked++) return; usleep(5000); check(!f.server->slots[2].free() && f.server->may_be_silent(2),"its slot is nobody else's, and it has nothing to say yet"); };
            GenReq r; r.slot=2; r.seq=3; r.number=17; r.max_new=9; r.ids={11,12,13,14,15}; f.server->waits_said={}; f.server->slots[2].number=17; f.server->admit(r); f.engine.after_settle=nullptr; f.engine.passing=nullptr; fnx::tail_rows=0;
            std::string said=output.read(); const size_t told=said.find("BADM 2 1 #17\n"), waits=said.find("BWAIT 2 #17\n"); check(asked && told!=std::string::npos && waits!=std::string::npos && told<waits,"it is said to wait from its answer on");
            check(f.server->slots[2].decoding && !f.server->may_be_silent(2),"and no longer once its read is over: its first word is next"); f.input.bstop_upto[2]=3; f.server->waits_said={}; f.server->next_step(); f.server->drain_pipe();
            said=output.read(); check(said.find("BWAIT",waits+1)==std::string::npos && said.find("BT 2 ")==std::string::npos,"stopped before its first window");
            std::istringstream is(said.substr(said.find("BDONE 2 "))); std::vector<std::string> w; for(std::string x; is>>x && x[0]!='#';) w.push_back(x);
            check(w.size()==10 && w[2]=="0" && w[3]=="cancel" && std::stod(w[8])>=5 && w[9]==std::to_string(1+held),"its end, the rest of its read's time, and how many of its tokens are left"); }
        // Two processes (LastStage), and the last stage is still at a pass of a request that is over here, however that came about: stopped behind its answer, in its read, between that and its first word, or alone with the
        // engine, in its read or right behind it; or out of pages in the middle; or it has given way. Its lane and its pages are the next one's when the last stage is through and not sooner. That is no matter of the ways
        // out: whoever takes the lane asks. And if the last stage never gets through the server says so in its time, also with nobody left who would ask for anything
        for(const std::string how:{"answered","reading","read","alone","alone, read","refused","gives way"}) for(const std::string then:{"the next","nobody"}) for(const bool slow:{true,false}) for(const size_t keeps:{0,5}) {
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            auto& e=f.engine; auto& s=*f.server; const int pool=5, first=700, half=first-1-(first-1)/2, second=1500; const bool alone=how.rfind("alone",0)==0, next=then=="the next", writes=how=="answered" || how=="reading" || how=="read";
            const std::string over=how=="answered" ? "BDONE 2 0 cancel" : how=="refused" ? "ERR prompt read" : alone ? " cancel " : "BADM 2 0", name=how+", "+then+(slow ? "" : ", stuck");
            for(auto& h:e.histories) h.clear(); e.paged=e.real=true; e.keeps=keeps; e.available=pool; s.look_every=std::chrono::milliseconds(2); s.slots[1].decoding=false; s.slots[0].max_new=1<<30; s.slots[0].decoding=writes;
            e.last=std::make_unique<fnx::LastStage>(3,pool,slow ? 20 : 0.5); auto& last=*e.last; last.sh->stand=how=="refused" || how=="gives way" ? half : first-1;
            const auto line=[&](const std::string& l) { std::istringstream is(l+"\n"); f.input.run(is); std::lock_guard<std::mutex> lk(f.input.mu); f.input.eof=false; };
            std::thread frees; bool stopped=false, given=false; int looks=0;
            const auto stop=[&] { stopped=true; if(how!="refused") line(how=="gives way" ? "BYIELD 2" : alone ? "STOP" : "BSTOP 2"); if(slow) frees=std::thread([&last] { usleep(200000); last.sh->stand=0; }); };
            const std::string want=how=="gives way" ? "BGEN 1 3 " : "BGEN 2 3 ", done=how=="gives way" ? "BDONE 1 3 length" : "BDONE 2 3 length";
            e.passing=[&](int end) { usleep(3000); if(stopped) return; if(end==first-1 && (how=="reading" || how=="alone")) stop(); if(end==half && how=="gives way") stop(); if(end==first-1 && how=="refused") { stop(); throw fnx::Refused("no pages for the rest"); } };
            fnx::Session::read_over=[&] { if((how=="read" || how=="alone, read") && !stopped) stop(); };
            e.after_settle=[&] { e.eos=(how=="reading" || how=="read") && !stopped; if(how!="answered" || stopped || output.read().find("BADM 2 1\n")==std::string::npos) return; e.eos=true; stop(); };
            e.resting=[&] {   // nobody asks for anything, and nobody writes
                const std::string said=output.read();
                if(!given && said.find(over)!=std::string::npos) { given=true; if(next) line(want+InLine::ids(second,2)); }
                else if(said.find(done)!=std::string::npos || (given && !next && e.idled && !last.behind()) || ++looks>600) line("QUIT"); };
            line((alone ? "GEN 9 " : "BGEN 2 9 ")+InLine::ids(first,1)); std::string failed; try { s.run(); } catch(const std::exception& ex) { failed=ex.what(); }
            if(frees.joinable()) frees.join(); e.after_settle=nullptr; e.resting=nullptr; e.passing=nullptr; fnx::Session::read_over=nullptr;
            const std::string said=output.read(); check(said.find("PP 0 700\n")!=std::string::npos,"it is said from where its read goes on, before any of it is read"); check(stopped && given && (!writes || (said.find("BDONE 0 ")!=std::string::npos && said.find("BDONE 0 ")<said.find(over))),("the only one who wrote is through first, and its own end is told: "+name).c_str());
            if(!slow) { check(failed.find("waiting for the last stage to be through with what it was told")!=std::string::npos,("a last stage that never gets through, found by nobody: "+name+": "+failed).c_str()); e.last.reset(); continue; }
            check(failed.empty() && (!next || said.find(done)!=std::string::npos),("the next request has the slot, the lane and its pages, "+name+": "+failed+said.substr(said.size()>300 ? said.size()-300 : 0)).c_str());
            check(next ? e.awaited==1 && e.parks>0 : !e.awaited && e.idled==1,("who takes the lane waits for the last stage, and with nothing asked the server does, "+name+": "+std::to_string(e.awaited)+" and "+std::to_string(e.idled)).c_str());
            check(last.ends_well(),("the last stage found every lane as it was told: "+name).c_str()); e.last.reset(); }
        for(const bool gone:{false,true}) {   // and until it is through its request may be without a word, though its read is over in the first process, and is said to wait. Then its first word is due. Nobody waits in a slot whose request is over
            setenv("FNX_JOIN_AT_ONCE","1",1); setenv("FNX_READS_IN_ROW","2",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); unsetenv("FNX_READS_IN_ROW");
            auto& e=f.engine; auto& s=*f.server; const int first=700; for(auto& h:e.histories) h.clear(); e.paged=e.real=true; e.keeps=0; e.available=20; s.slots[1].decoding=false; s.slots[0].max_new=1<<30;
            e.last=std::make_unique<fnx::LastStage>(3,20,20); auto& last=*e.last; last.sh->stand=first-1; e.passing=[](int) { usleep(3000); };
            GenReq r; r.slot=2; r.seq=3; r.max_new=9; for(int i=0;i<first;++i) r.ids.push_back(100+i); s.admit(r); e.passing=nullptr;
            const auto named=[&] { const size_t from=output.read().size(); s.waits_said={}; s.say_waits(); return output.read().substr(from); };
            check(output.read().find("BADM 2 1\n")!=std::string::npos && s.slots[2].decoding && last.behind()>0 && named()=="BWAIT 2\n","its read is over here and not in the last stage: it waits");
            if(gone) { s.slots[0].decoding=false; f.input.bstop_upto[2]=3; s.next_step(); check(output.read().find("BDONE 2 0 cancel")!=std::string::npos && last.behind()>0 && named().empty(),"a slot whose request is over is said to wait");
                std::swap(s.slots[1].lane,s.slots[2].lane), std::swap(s.slots[1].sess,s.slots[2].sess), s.slots[1].produced=0; check(named().empty(),"nor does one without a request that has the lane by now (seat)"); last.sh->stand=0; e.last.reset(); continue; }
            last.sh->stand=0; for(int k=0;k<5000 && last.behind();++k) usleep(1000);
            check(!last.behind() && named().empty(),"it is through, and nothing keeps its first word any more"); s.next_step(); s.drain_pipe(); check(output.read().find("BT 2 ")!=std::string::npos && !e.awaited,"which comes with the next window");
            check(last.ends_well(),"the last stage found every lane as it was told"); e.last.reset(); }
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
        { InLine t; check(bool(t.f.input.heard),"prompts in line, and nobody hears of a line"); t.f.server.reset(); check(!t.f.input.heard,"a line would be told to a server that is gone"); }
        any_order();
        for(const char* early:{"0","1"}) for(const bool numbers:{false,true}) setenv("FNX_DONE_EARLY",early,1), InLine::numbers=numbers, reads_in_line();   // (neither an end that is told early nor a number changes anything)
        unsetenv("FNX_DONE_EARLY"); InLine::numbers=false;
        std::puts("sfnx_server_test: real Server prefix/park/arena/prompt/admission/solo/BSTOP/QUIT/EOF and shortage-with-peer barriers: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"sfnx_server_test: %s\n",ex.what()); return 1; }
}
