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
    void bgen(int slot,int n,int max_new=9) { ask("BGEN "+std::to_string(slot)+" "+std::to_string(max_new)+" "+ids(n,slot+1)); }
    void writes(int slot) { auto& sl=s.slots[(size_t)slot]; sl.decoding=true; sl.seq=1000000; sl.max_new=1000; sl.produced=1; sl.bl.lane=sl.lane; sl.t0=std::chrono::steady_clock::now(); }
    void overdue() { s.wrote-=std::chrono::hours(1); }
    void aside(int slot) { auto& sl=s.slots[(size_t)slot]; sl.decoding=false; sl.paused=true; sl.held=std::make_shared<fnx::Engine::SeqState>(); sl.held->tokens={5,6}; }   // it wrote, and has no pages any more
    std::string said() {   // DONE and BDONE without their figures
        std::istringstream is(output.read()); std::string out,l;
        while(std::getline(is,l)) { std::istringstream w(l); std::string a,b,c,d,e,f; w>>a>>b>>c>>d>>e>>f; out+=(out.empty()?"":"; ")+(a=="DONE" ? "DONE "+c+" "+f : a=="BDONE" ? "BDONE "+b+" "+c+" "+d+(w>>a>>e>>f ? " read "+f : "") : l); }
        return out;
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
    for(const bool on:{false,true}) for(const bool another:{false,true}) {   // FNX_JOIN_AT_ONCE: whose prompt was in line has its first word out of a window with those who write. another: a read is still on its way then
        if(on) setenv("FNX_JOIN_AT_ONCE","60000",1); InLine t; unsetenv("FNX_JOIN_AT_ONCE"); t.writes(2); t.bgen(0,200); std::string words;
        if(another) t.steps={[&] { t.e.in_line.at(1).begun=true; t.bgen(1,100); }, [&] { t.e.in_line.at(2).begun=t.e.in_line.at(1).through=true; }, [&] { words=t.said(); t.e.in_line.at(2).through=true; t.ask("QUIT"); }};
        else t.steps={[&] { t.e.in_line.at(1).begun=t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); check(t.failed.empty(),"a stream that joins those who write"); const std::string all=t.said(), head="DONE 200 length; BADM 0 1; ";
        if(another && words!=head+"DONE 100 length; BADM 1 1; "+(on ? "BT 0 17; BT 2 17" : "BT 0 17")) throw std::runtime_error("its first word, with another read on its way: \""+words+"\"");
        check(all.rfind(head,0)==0 && all.find("BT 0 17")!=std::string::npos && all.find("DONE 0")==std::string::npos,"answered once, and its word by the slot");
        check(on ? !t.e.groups.empty() && t.e.groups[0].size()==2 : t.e.groups.empty() || t.e.groups[0].size()==1,on ? "one window for both" : "off, a window of its own");
        check(!another || (t.e.windows_held==1 && !t.e.windows_free && !t.e.held),"the other read holds back for it either way"); }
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
        std::string line="BGEN 2 9 "; { const auto ids=prompt(1201); for(size_t k=0;k<ids.size();++k) line+=(k ? "," : "")+std::to_string(ids[k]); }
        t.steps={[&] { e.in_line.at(1).begun=true; t.ask(line); }, [&] { check(e.in_line.size()==1 && t.s.slots[2].decoding && t.s.slots[2].lane==1,"it writes by now, on the lane that was got ready for it"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("ERR")==std::string::npos && all.find("DONE 1201 length; BADM 2 1")!=std::string::npos,("a short prompt with two lanes that begin alike: "+t.failed+" "+all).c_str());
        check(std::count(e.actions.begin(),e.actions.end(),"windows-beside")==1 && std::count(e.actions.begin(),e.actions.end(),"rewind")==1,"it was got ready once, and read in windows"); }
    {   // Should the engine have to refuse a read because prompts are in line (Engine::prompt_bulk), that is the end of that request alone: those in line are read, and have their words
        InLine t; auto& e=t.e; e.paged=e.real=true; e.available=40; e.beside=[](int,const std::vector<int>&) { throw fnx::Refused("tokens to read in bulk while prompts are in line"); }; t.bgen(0,200);
        t.steps={[&] { e.in_line.at(1).begun=true; t.bgen(1,20); }, [&] { check(t.s.slots[1].free(),"the slot is free again"); e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); const std::string all=t.said(); check(t.failed.empty() && all.find("ERR")!=std::string::npos && all.find("while prompts are in line")!=std::string::npos && all.find("BADM 1")==std::string::npos && all.find("DONE 200 length; BADM 0 1")!=std::string::npos &&
              all.find("BT 0 17")!=std::string::npos,("one that the engine refuses beside those in line: "+t.failed+" "+all).c_str()); }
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
        t.steps={[&] { t.e.in_line.at(1).begun=true; }, [&] { t.ask(other+t.ids(3000,5)); }, [&] { check(t.said()=="DONE 300 length; BADM 0 1","nothing of the other yet"); t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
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
        InLine t; if(!turn) { t.s.line_most=0; t.bgen(0,300); t.ask("QUIT"); t.run(); t.expect("PP 300 300; T 17; DONE 300 length; BADM 0 1","the setting off"); continue; }
        t.bgen(0,300); t.steps={[&] { t.e.in_line.at(1).begun=true; fnx::Engine::line_option.off=true; t.bgen(1,200); }, [&] { t.e.in_line.at(1).through=true; t.ask("QUIT"); }};
        t.run(); fnx::Engine::line_option.off=false; t.expect("DONE 300 length; BADM 0 1; BT 0 17; PP 200 200; BT 0 17; T 17; DONE 200 length; BADM 1 1","turned off with one on its way"); }
}
// Any order of things, by chance: a front end that asks, stops, makes others give way and quits when it likes, reads that get on when they like, and a pool so small that somebody is short of pages most of the time.
// It asks as clients do: conversations of which some begin alike, and some branch off from another; the next turn goes on from all that was said or from most of it; and whoever gave way comes back. The lanes are got
// ready as the real session does it (Engine::real). Whatever is asked for has one answer, no word before it, and one end; who fits is not refused; nobody goes in line whom nobody wants any more; and the server hears a QUIT or the end of its input. So
// it does in each state that it can wait in: with reads on their way or none, one of them through or not, nobody who writes, one or more, with a page or without, or put aside. how: FNX_DS41_READ_LINE
struct AnyOrder {
    struct On { explicit On(int how) { fnx::Engine::line_option.how=how; } ~On() { fnx::Engine::line_option.how=0; } } on;
    const int how; const bool roomy, lonely; std::mt19937 r; Capture output; Fixture f; fnx::Engine& e=f.engine; Server& s=*f.server; const int most; const bool early, numbers=up(4)>3;   // roomy: six agents or seven with one system message, and a pool that holds them all: who comes finds its beginning on several lanes. lonely: one who writes for long in a small pool, and others who come for a word or two. early: QUIT or the end of the input whenever it likes
    int asked=0, sent=0, ended=0, control=-1, total=0, rested=0; bool answered=false, unwanted=false, quit=false, closed=false; long heard=0, gave=0; std::string all;   // control: the slot that is being asked for. unwanted: and it was stopped
    struct Talk { std::vector<int> told; bool idle=true; }; std::vector<Talk> talks; std::vector<std::vector<int>> systems, endings;   // what was said in each conversation, what some begin with, and all that branches go on from
    struct Turn { int talk=-1; std::vector<int> ids; std::string head; size_t whole=0; long number=0; int words=0; bool busy=false, live=false; }; std::vector<Turn> turns; std::vector<int> owed;   // by slot. whole: the prompt and all that may come. owed: who gave way there and comes back
    std::map<std::string,long> seen;   // how often each state came up
    int up(int n) { return int(r()%unsigned(n)); }
    std::vector<int> some(int n) { std::vector<int> v; for(;n>0;--n) v.push_back(100+up(100000)); return v; }
    const int slow=up(2) ? 1 : roomy || up(2) ? 60 : 500;   // a read may take so long that whoever writes beside it runs out of pages
    AnyOrder(unsigned seed,int how) : on(how), how(how), roomy(seed%7<2), lonely(seed%7>4), r(seed), f(roomy ? 6+int(seed%7) : 3+int(seed%4)), most(roomy ? 40+up(60) : 4+up(9)), early(up(4)==0), turns(s.slots.size()) {
        for(auto& sl:s.slots) sl.decoding=false;
        e.histories[2].clear(); e.paged=e.real=true; e.available=roomy ? 40+up(60) : !lonely && up(3) ? 16+up(16) : 5+up(14); total=pages(); e.keeps=size_t(up(2) ? 0 : 1+up(5)), e.marks=size_t(1+up(roomy ? 2 : 4)); s.look_every=std::chrono::milliseconds(1); s.line_rule.stand_ms=10000;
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
    const bool fast=up(2)>0; std::vector<int> had;   // had: each lane's pages behind the last window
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
            std::istringstream w(l); std::string kind; int a=-1,b=-1; w>>kind>>a>>b; const int whose=kind=="BT" || kind=="BDONE" ? a : control; Turn* const t=whose<0 ? nullptr : &turns.at(size_t(whose));
            need(of==(t ? t->number : 0),"another request's number: "+l+" #"+std::to_string(of));
            need(kind!="ERR","somebody who fits was refused: "+l);
            if(kind=="YIELDED") need(control==a && !answered,"somebody else gave way"), w>>gave;
            if(kind=="T") need(t && !answered,"a first word behind its answer"), t->words=1, t->ids.push_back(a);
            if(kind=="DONE") need(t && !answered,"an answer for nobody, or a second one"), answered=true;
            if(kind=="BADM") {
                need(a==control && answered,"BADM for another slot, or before DONE"); control=-1, answered=false;
                const long n=std::exchange(gave,0); need(!n || !b,"it gave way, and goes on");
                if(b) t->live=true;
                else if(n && up(3)) ++seen["gave way"], owed.push_back(a);
                else { over(a); if(n) tell("BGONE "+std::to_string(a)+" "+std::to_string(n)); }   // (its client has gone: nobody comes for what it had read)
            }
            if(kind=="BT") need(t->live,"a word before its answer, or behind its end"), ++t->words, t->ids.push_back(b);
            if(kind=="BDONE") need(t->live && b==t->words,"an end for nobody, or words that got lost"), over(a);
        }
    }
    bool get_on() {   // the oldest read that is not through gets further, or the one behind it begins
        if(e.held) return false;   // (they hold back)
        fnx::Engine::Read *first=nullptr,*second=nullptr;
        for(auto& [id,x]:e.in_line) if(!x.through) { if(!first) first=&x; else if(!second) second=&x; }
        if(!first) return false;
        if(!first->begun && !up(4)) { e.after_look=[first] { first->begun=first->through=true; }; ++e.moved; return true; }   // (all of it behind the server's next look at the line, before it does anything)
        ++e.moved;
        if(!first->begun) return first->begun=true, first->through=!up(4), true;
        if(second && !second->begun && how==2 && up(2)) return second->begun=true;
        return first->through=true;
    }
    bool send(int i) {
        Turn& t=turns[size_t(i)]; t.number=numbers ? 1000+ ++sent : 0; t.words=0; control=i; unwanted=false;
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
    void stop(int i) {   // whoever is being asked for by STOP or BSTOP, the others by BSTOP. From here on it is not to go in line, if it isn't yet
        if(i==control && !s.slots[size_t(i)].on_way) unwanted=true;
        tell(i==control && up(2) ? "STOP" : "BSTOP "+std::to_string(i));
    }
    bool act() {
        if(early && !quit && !up(30)) return leave(), true;
        switch(up(12)) {
            case 0: case 1: if(up(slow)) break; return get_on();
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
        { std::lock_guard<std::mutex> lk(f.input.mu); if(f.input.running>0) ++seen["sleeps, and an admission waits"]; }
        if(((roomy || up(2)) && ask()) || act()) return;   // (somebody comes while it is being read)
        if(writes && up(slow)) { s.wrote-=std::chrono::hours(1); return; }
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
        for(const auto& what:e.actions) if(what=="unload" || what=="reload" || what=="park" || what=="restore" || what=="rewind" || what=="clone" || what=="windows-beside" || what=="stopped-first") ++seen[what];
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
                          "park","gave way","came back","restore","rewind","windows-beside","another idle lane holds more of it by then, and would begin anew","stopped-first"})
        if(!seen[what]) throw std::runtime_error(std::string("any order never came to: ")+what);
}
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
        for(int ms:{0,60000,1}) {   // FNX_JOIN_AT_ONCE: behind a read's last piece the others have no window of their own, in its middle they do; nor do they go without one for longer than it says
            if(ms) setenv("FNX_JOIN_AT_ONCE",std::to_string(ms).c_str(),1); Fixture f; unsetenv("FNX_JOIN_AT_ONCE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.launch();
            const auto progress=f.server->progress(2,3);
            auto windows=[&](int done) { const size_t n=f.engine.commits.size(); if(ms==1) usleep(5000); progress(done,8000); f.idle(); return f.engine.commits.size()-n; };
            check(windows(4000)>0,"in the middle of a read the others have a window");
            check(windows(8000-fnx::MAXT-1)>0,"and as long as more is to come than its first window takes in");
            const bool none=windows(8000-fnx::MAXT)==0 && windows(7999)==0;
            check(none==(ms==60000),ms==60000 ? "the others had a window behind the read's last piece" : "they had none, though it is off or they have waited for long"); }
        {   // it counts from where their last window began, however long that one took
            setenv("FNX_JOIN_AT_ONCE","50",1); Fixture f; unsetenv("FNX_JOIN_AT_ONCE"); for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30;
            f.launch(); f.engine.after_settle=[] { usleep(80000); }; f.server->decode_step(); f.engine.after_settle=nullptr;
            const size_t n=f.engine.groups.size(); f.server->progress(2,3)(7999,8000); f.idle(); check(f.engine.groups.size()>n,"their last window began 80 ms ago, and with 50 they go without another"); }
        for(int others:{0,1,2}) for(int max_new:{1,9}) for(bool on:{false,true}) {   // ... and beside others that stream's first row goes with the first of their windows, which begin before the next request is looked at
            if(on) setenv("FNX_JOIN_AT_ONCE","60000",1); Capture output; Fixture f; unsetenv("FNX_JOIN_AT_ONCE");
            for(int i=0;i<2;++i) f.server->slots[i].max_new=1<<30, f.server->slots[i].decoding=i<others;
            f.engine.histories[2]={}; GenReq r; r.slot=2; r.seq=3; r.max_new=max_new; r.ids={11,12,13}; f.server->admit(r);
            auto says=[&](const char* what) { return output.read().find(what)!=std::string::npos; };
            if(!on || !others) { check(says("T 17") && f.engine.tickets.empty() && f.engine.lane_history(2)==std::vector<int>({17}),"a first window that nobody else waits behind"); continue; }
            check(says("DONE 0 3") && says("BADM 2 1") && !says("T 17") && !says("BT 2"),"the answer comes as the read ends, and the first word by the slot");
            const std::vector<std::vector<int>> together=others==1 ? std::vector<std::vector<int>>{{0,2}} : std::vector<std::vector<int>>{{0,2},{1}};
            check(f.engine.tickets.size()==together.size() && f.engine.groups==together,"it goes with the first of the others' windows");
            check(f.server->slots[2].bl.rows()==1,"it has one row there");
            f.server->decode_step();
            const std::string words=output.read(); check(words.find("BT 2 17")!=std::string::npos && (max_new==1 || words.find("BT 1")==std::string::npos),"its first word comes with that window");
            if(max_new==1) { f.idle(); check(!f.server->slots[2].decoding && says("BDONE 2 1 length"),"a reply of one word"); continue; }
            check(f.engine.tickets.size()==2 && f.engine.groups.back()==(others==1 ? std::vector<int>{2} : std::vector<int>{0,2}),"and it goes on, two streams with a window each");
            f.server->drain_pipe(); f.engine.groups.clear(); f.server->decode_step();
            const std::vector<std::vector<int>> later=others==1 ? std::vector<std::vector<int>>{{0},{2}} : std::vector<std::vector<int>>{{0,1},{2}};
            check(f.engine.groups==later,"after that it is one like the others"); f.server->drain_pipe(); f.idle(); }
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
        for(bool keeps:{false,true}) {   // a read that is asked to give way: in its middle it does. Once it is through it keeps its turn where the model says so; a BSTOP ends it all the same
            Fixture f; f.server->through_keeps_turn=keeps; f.input.yield_upto[2]=3;
            const auto ends=[&](int done) { try { f.server->progress(2,3)(done,1200); } catch(const Interrupted& it) { check(it.read==done,"where the read ended"); return true; } f.idle(); return false; };
            check(ends(600) && ends(1200-fnx::MAXT-1),"a read with more to come did not give way");
            check(ends(1200-fnx::MAXT)==!keeps && ends(1199)==!keeps,"a read that is through gave way, or one that should have did not");
            f.input.bstop_upto[2]=3; check(ends(1199),"a BSTOP at the read's end was not heard"); }
        { Fixture f; f.launch(); f.input.bstop_upto[0]=1; f.server->decode_step(); f.idle(); check(!f.server->slots[0].decoding,"BSTOP not finished"); }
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
        for(const char* early:{"0","1"}) setenv("FNX_DONE_EARLY",early,1), reads_in_line();   // (an end that is told early while others are read changes nothing)
        unsetenv("FNX_DONE_EARLY");
        std::puts("sfnx_server_test: real Server prefix/park/arena/prompt/admission/solo/BSTOP/QUIT/EOF and shortage-with-peer barriers: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"sfnx_server_test: %s\n",ex.what()); return 1; }
}
