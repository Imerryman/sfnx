// Instrumented backend for sfnx_server_test only. The Server, stdin parser and FIFO are production code.
#pragma once
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <deque>
#include <utility>
#include "../src/pipe_chan.hpp"
namespace fnx {
constexpr int N = 8, MAXT = 16, KVP_POS = 192;
inline double rope_scale() { return 1; }
inline bool two_groups=true;   // (a build or a setting without them)
inline bool staged() { return two_groups; }
inline bool two_processes=true;
inline bool remote_next() { return two_processes; }
inline bool new_settings=false;   // reads_last_rows(): two processes, or FNX_READ_TAIL
inline bool reads_last_rows() { return new_settings; }
inline int tail_rows=0;   // FNX_READ_TAIL
inline bool joins_alone=true;   // FNX_JOIN_AT_ONCE by itself: DeepSeek's does, and Flash-Next's needs FNX_READS_IN_ROW
inline int read_tail() { return tail_rows; }
inline int stage_slots() { return 2; }
enum class BatchDrafts { off, lookup, mtp };
inline BatchDrafts drafts_from=BatchDrafts::mtp;
inline BatchDrafts batch_drafts() { return drafts_from; }
struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };
struct Model { int vocab = 300000, ple_image = 0; };
struct Sampling {
    float temperature=0, top_p=1, min_p=0, pen_repeat=1, pen_freq=0, pen_present=0;
    int top_k=0, pen_last_n=64;
    std::optional<uint64_t> seed;
};
enum class Finish { stop, length, cancel };
inline const char* finish_name(Finish f) { return f==Finish::stop ? "stop" : f==Finish::cancel ? "cancel" : "length"; }
struct GenStats {
    int prompt_tokens=0, reused=0, generated=0, rounds=0, lookup_rounds=0;
    double prompt_ms=0, decode_ms=0, verify_ms=0, verify_gpu_ms=0, launch_ms=0, draft_ms=0, draft_gpu_ms=0, commit_ms=0;
    int draft_calls=0, ahead=0, ahead_kept=0;
    long drafts_accepted=0, drafts_offered=0;
};
inline int pages_for_tokens(size_t tokens) { return int(tokens)/KVP_POS+1; }
// The last stage as a process of its own, over the real channel (src/pipe_chan.hpp), as sfnx_stage is: what each lane holds there, out of the commands in the order they were sent, and the pages for that by its
// own count. With every window the two are compared. It stands still at a pass of a prompt while the test says so
struct LastStage {
    struct Shared { std::atomic<int> stand{0}, stands{0}; };   // stand: at the pass that brings a prompt to so many tokens (0: at none). stands: it does
    PipeChan chan; Shared* sh=nullptr; pid_t child=-1; std::string path;
    LastStage(int lanes,int pages,double limit_s) : path("/dev/shm/sfnx_server_test."+std::to_string(getpid())) {
        void* at=mmap(nullptr,sizeof(Shared),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0); if(at==MAP_FAILED) throw std::runtime_error("no shared page"); sh=new(at) Shared;
        PipeLayout l; l.d=64, l.maxt=4, l.nl=2, l.row_bytes=256, l.win_slots=2, l.win_senders=1, l.pf_slots=2, l.pf_rows=8, l.cmd_bytes=1<<20, l.res_bytes=1<<16;
        chan.create(path,l,77); chan.limit_s=limit_s; child=fork(); if(child<0) throw std::runtime_error("fork");
        if(!child) { PipeChan c; try { c.attach(path,77,5); serve(c,*sh,lanes,pages); _exit(0); } catch(const std::exception& x) { if(c.hdr()) c.fail(x.what()); } _exit(5); }
    }
    ~LastStage() { if(child>0) kill(child,SIGKILL), waitpid(child,nullptr,0); munmap(sh,sizeof(Shared)); unlink(path.c_str()); }
    bool ends_well() { chan.post(PK_STOP,PipeMsg{}); int status=0; const bool gone=waitpid(child,&status,0)==child; child=-1; return gone && WIFEXITED(status) && !WEXITSTATUS(status); }
    LastStage(const LastStage&) = delete;
    static int sum(const std::vector<int>& tokens) { uint32_t h=2166136261u; for(int t:tokens) h=(h^uint32_t(t))*16777619u; return int(h); }
    static void serve(PipeChan& c,Shared& sh,int lanes,int pool) {
        std::vector<std::vector<int>> held((size_t)lanes); std::vector<int> pages((size_t)lanes,1);
        for(;;) {
            uint32_t kind=0; uint64_t n=0; PipeMsg m,out; c.next_cmd(kind,n,m); if(kind==PK_STOP) return;
            for(int k=m.get(); k-->0;) {
                const size_t lane=size_t(m.get()); auto& h=held.at(lane);
                if(kind==PK_LOAD) h.clear();
                if(kind==PK_PREFILL && m.get()!=int(h.size())) throw std::runtime_error("the last stage: a pass from a place where lane "+std::to_string(lane)+" is not");
                const auto more=m.get_list();
                if(kind==PK_PREFILL) while(sh.stand==int(h.size()+more.size())) sh.stands=1, usleep(200);
                h.insert(h.end(),more.begin(),more.end()); const int takes=(h.empty() ? 0 : pages_for_tokens(h.size()))-pages[lane]; pages[lane]+=takes, pool-=takes;
                if(pool<0) throw std::runtime_error("the last stage has no page for lane "+std::to_string(lane));
                out.put(sum(h));
            }
            m.done(); if(kind==PK_WINDOW) c.reply(PK_TOKENS,n,out);
            pipe_st(&c.hdr()->done,n);
        }
    }
    static void one(PipeMsg& m,int lane,const std::vector<int>& rows) { m.put(lane), m.put_list(rows); }
    void holds(int lane,const std::vector<int>& all) { PipeMsg m; m.put(1), one(m,lane,all); chan.post(PK_LOAD,m); }                // from here on the lane holds this, whatever it held
    void more(int lane,const std::vector<int>& rows) { PipeMsg m; m.put(1), one(m,lane,rows); chan.post(PK_COMMIT_ROWS,m); }        // and this as well
    void pass(int lane,size_t from,const std::vector<int>& rows) { PipeMsg m; m.put(1), m.put(lane), m.put(int(from)), m.put_list(rows); chan.post(PK_PREFILL,m); }
    uint64_t window(const std::vector<int>& lanes,const std::vector<std::vector<int>>& rows) { PipeMsg m; m.put(int(lanes.size())); for(size_t i=0;i<lanes.size();++i) one(m,lanes[i],rows[i]); return chan.post(PK_WINDOW,m); }
    void same(uint64_t asked,const std::vector<int>& lanes,const std::vector<std::vector<int>>& held) {   // the window's answer: every lane of it holds there what it holds here
        uint32_t kind=0; uint64_t n=0; PipeMsg m; chan.take_result(kind,n,m); if(kind!=PK_TOKENS || n!=asked) throw std::logic_error("another window's answer");
        for(int lane:lanes) if(m.get()!=sum(held.at((size_t)lane))) throw std::logic_error("the two stages hold different conversations in lane "+std::to_string(lane));
    }
    uint64_t behind() const { return chan.posted()-pipe_ld(&chan.hdr()->done); }   // commands it has not done yet
    bool through(uint64_t told) const { return pipe_ld(&chan.hdr()->done)>=told; }   // (PipeRemote::through, and its test is tools/pipe_state_test.cpp's)
    void await(uint64_t told) const { chan.wait([&] { return through(told); },"the last stage to be through with what it was told"); }
};
struct ReadLine { int how=0, stand_ms=150; bool off=false; int together() const { return how==2 ? 2048 : 0; } bool on(double) const { return how && !off; } };
struct Engine {
    static constexpr int PEN_CAP=4096, IMAGE_TOK=1<<30;
    struct Image { int cell,n,nx,ny; const float* rows; };
    struct Penalties { struct Row {}; std::vector<Row> rows; };
    struct SeqState { std::vector<int> tokens; };
    std::vector<std::vector<int>> histories{{}};
    std::vector<int> pages{1};
    std::deque<int> tickets;
    std::vector<int> commits, queried_pending;
    std::vector<std::vector<int>> groups;   // the lanes of every window that was launched
    std::vector<std::string> actions;
    std::function<void()> after_settle;
    int current=0, available=100, serial=0, parks=0, reclaims=0;
    bool lent=false, eos=false;
    // telling: a token says whose row made it and behind how many: 1000 a lane and the tokens in it, and a read leaves its prompt but the last token in its lane.
    // What a window puts into a lane is the row it was given, as it was when it was launched.
    bool telling=false; int word=17;   // word: what step() says else
    int says(int lane) const { return telling ? 1000*(lane+1)+int(histories.at(lane).size()) : word; }
    mutable int looks=0; int well=1<<30;   // looks at the pair of processes; it is stopped after the first `well` of them
    std::function<void()> resting;   // called at each of them: nothing is asked and nobody writes
    std::unique_ptr<LastStage> last;   // the other process, with `real`; null: there is none
    void check_pair() const { if(++looks>well) throw std::runtime_error("the pair was stopped"); if(last) last->chan.check_peer(); if(resting) resting(); }
    // owed: of each lane, the last pass that went to the last stage. A lane changes hands in one place (Session::take_, whose own test is tools/session_ahead_test.cpp). awaited: how often somebody had to wait there, idle: with nothing asked
    std::map<int,uint64_t> owed; int awaited=0, idled=0;
    bool lane_through(int lane) const { return !last || !owed.count(lane) || last->through(owed.at(lane)); }
    void take_lane(int lane) { if(lane_through(lane)) return; ++awaited; last->await(owed.at(lane)); }
    void await_pair() { if(!last || !last->behind()) return; ++idled; last->await(last->chan.posted()); }
    void holds(int lane) { if(last) last->holds(lane,histories.at(size_t(lane))); }
    std::function<void(int)> passing;   // called as a pass of a read is run, with where it ends: it takes its time
    // paged: pages are counted. A lane takes what its tokens and the rows it is given need, and keeps it until it is parked; a window that lacks one is the server's mistake
    bool paged=false;
    // real: and a lane is found and got ready for a prompt as src/session.cpp does it, for it is what the server makes of that which is tested (Session::begin)
    bool real=false; std::function<void()> posting; std::function<void(int,const std::vector<int>&)> beside;   // posting: as a prompt goes in line. beside: as one is read in windows beside those in line, on which lane
    size_t keeps=5, marks=6;   // how many conversations the cache has room for, and a lane checkpoints
    static int pages_of(size_t tokens) { return pages_for_tokens(tokens); }
    bool fits(int lane,size_t tokens) const { return !paged || pages_of(tokens)-pages.at(lane)<=available; }
    void take(int lane,size_t tokens) { if(!fits(lane,tokens)) throw std::logic_error("a window without its pages"); if(const int more=paged ? pages_of(tokens)-pages.at(lane) : 0; more>0) available-=more, pages[lane]+=more; }
    unsigned long long captures_solo=0,captures_batched=0,captures_draft=0;
    double captures_ms=0;
    std::function<void(int,int)> on_pool_short;
    std::function<bool()> prefill_windows;
    void idle(const std::string& op) {
        if (!tickets.empty()) throw std::runtime_error(op + ": pending window at state access");
        actions.push_back(op);
    }
    int add_lane() { idle("add_lane"); histories.emplace_back(); pages.push_back(1); return histories.size()-1; }
    int lane() const { return current; }
    void use_lane(int i) { idle("use_lane"); current=i; }
    const std::vector<int>& history() { idle("history"); return histories.at(current); }
    const std::vector<int>& lane_history(int i) { idle("lane_history"); return histories.at(i); }
    int lane_pos(int i) const { return histories.at(i).size(); }
    int lane_pages(int i) const { return pages.at(i); }
    bool refuses(int lane,size_t tokens) const { return !fits(lane,tokens); }
    int free_pages() { queried_pending.push_back(tickets.size()); if(queried_pending.size()>200000) throw std::runtime_error("the server asks for pages for ever"); return available; }
    std::vector<int> arena_lent() const { return {lent ? 1 : 0}; }
    void arena_reclaim() { idle("arena_reclaim"); ++reclaims; }
    void warm_graphs() { idle("warm"); }
    std::vector<unsigned> route_trace(size_t) { idle("route_trace"); return {}; }
    std::vector<unsigned> route_counts() { idle("route_counts"); return {}; }
    std::vector<int> step(const std::vector<int>& lanes,const std::vector<int>& rows) {
        idle("step"); ran(); std::vector<int> out; for (size_t i=0;i<lanes.size();++i) { take(lanes[i],histories[lanes[i]].size()+1); histories[lanes[i]].push_back(rows.at(i)); out.push_back(says(lanes[i])); }
        if(last) { std::vector<std::vector<int>> fed; for(int t:rows) fed.push_back({t}); last->same(last->window(lanes,fed),lanes,histories); } return out;
    }
    std::vector<int> opened;   // the rows of the last prompt-tail window
    std::vector<int> verify_rows(const std::vector<int>& lanes,const std::vector<int>& counts,const std::vector<int>& rows) {
        idle("verify_rows"); ran(); if(lanes.size()!=1 || counts!=std::vector<int>{(int)rows.size()}) throw std::runtime_error("one lane's rows");
        opened=rows; take(lanes[0],histories[lanes[0]].size()+rows.size()); for(int t:rows) histories[lanes[0]].push_back(t); std::vector<int> o(rows.size(),17); o.back()=says(lanes[0]);
        if(last) last->same(last->window(lanes,{rows}),lanes,histories); return o;
    }
    void commit_rows(const std::vector<int>& keep) { idle("commit_rows"); if(keep!=std::vector<int>{(int)opened.size()}) throw std::runtime_error("a prompt's rows all stay"); }
    std::vector<std::vector<std::pair<float,int>>> top_tokens(int n,const Penalties&) { idle("top"); return std::vector<std::vector<std::pair<float,int>>>(n,{{1,17}}); }
    // Prompts one behind the other on their way through the stages (FNX_DS41_READ_LINE). Nothing moves by itself: the test's `meanwhile` is called wherever the server waits, and sees to what happens then
    static inline ReadLine line_option;
    struct Read { int lane=0; size_t tokens=0; bool begun=false, through=false, refused=false; std::function<bool()> unwanted; };   // refused: a stage was about to begin it, and nobody wanted it any more
    bool claim(Read& r) { if(!r.begun && !r.refused && r.unwanted && r.unwanted()) r.refused=true, actions.push_back("not-begun"); return r.begun=r.begun || !r.refused; }   // a stage begins it, as VisitLine does
    std::map<long,Read> in_line; long posted=0; std::vector<double> waits;
    std::function<void(int)> meanwhile;   // (how many waits there were before this one)
    std::atomic<int> pokes{0}; std::string broken;   // broken: a stage's thread failed, and every call says so
    const ReadLine& read_line() const { return line_option; }
    int line_most() const { return 2048; }
    int bulk_beside_from() const { return 256; }
    void line_well() const { if(!broken.empty()) throw std::runtime_error(broken); }
    bool lane_in_line(int lane) const { for(const auto& [id,r]:in_line) if(r.lane==lane) return true; return false; }
    struct Look { uint64_t news=0; std::chrono::steady_clock::time_point moved{}; struct One { long id=0; bool begun=false, through=false, unwanted=false; }; std::vector<One> line; };
    int moved=0, rounds=0; std::function<void()> after_look;   // after_look: what happens right behind the next look at the line, once
    int still_s=0; bool no_news=false;   // still_s: the line has stood still for so long. no_news: nothing is new behind the next wait, it is over by its time
    Look line_look() { line_well(); if(++rounds>200000) throw std::runtime_error("the server goes round and round"); Look now{uint64_t(moved+pokes),std::chrono::steady_clock::now()-std::chrono::seconds(still_s),{}}; for(const auto& [id,r]:in_line) now.line.push_back({id,r.begun,r.through,r.refused}); if(after_look) std::exchange(after_look,nullptr)(), ++moved; return now; }
    void line_wait(uint64_t seen,double ms) {
        if(held) throw std::logic_error("the reads hold back, and nobody lets them go");
        if(seen!=uint64_t(moved+pokes)) return;
        waits.push_back(ms); if(!meanwhile || waits.size()>50000) throw std::runtime_error("the server waits for ever"); meanwhile(int(waits.size())-1); moved+=!std::exchange(no_news,false); line_well();
    }
    std::function<void()> copying; bool restores=false; double look_ms=0;   // copying: called at each copy of a conversation. restores: the next prompt's comes out of the cache. look_ms: what a look at a prompt takes
    void line_poke() { ++pokes; }
    bool held=false; int windows_held=0, windows_free=0;   // the reads hold back, and what ran on the cards meanwhile and otherwise while one is in line
    void line_hold(bool on) { if(on==held) throw std::logic_error("held twice, or let go twice"); held=on; }
    void ran() { if(!in_line.empty()) ++(held ? windows_held : windows_free); }
};
inline bool penalizes(const Sampling&) { return false; }
inline void check_sampling(const Sampling&) {}
inline Engine::Penalties::Row penalty_row(const std::vector<int>&,const Sampling&) { return {}; }
inline int sample_token(const std::vector<std::pair<float,int>>& v,const Sampling&,std::mt19937_64&) { return v.front().second; }
struct ReadHints { int keep=-1; bool cache=true; std::vector<Engine::Image> images; std::function<void(int,int)> under_way; std::function<void()> before_copy; std::function<bool(const std::function<void()>&)> unless_stopped; std::function<bool()> unwanted; };
struct CacheStats { int checkpoints=0,parked=0; size_t bytes=0; long evictions=0; };
struct ConvCache { size_t budget=0; bool runs_ahead=false; struct Talk { std::vector<int> tokens; std::vector<size_t> at; size_t half=0; }; std::vector<Talk> parked; };   // (parked: with Engine::real)
struct Session {
    Engine& e; int id;
    Session(Engine& e,int,int,std::vector<int>,int turn,std::shared_ptr<ConvCache> cache,int id):e(e),id(id),turn(turn),cache(std::move(cache)) {}
    // Engine::real. at: the positions of the lane's checkpoints. half: how far a read that gave way in the middle of a piece has to go before the lane is whole again (0: it is). A prompt goes on from all that the
    // lane or a parked conversation holds if it goes along with all of it, else from the last checkpoint inside what they share. A read stops for a checkpoint at the end of the system message and where the last
    // message begins; of the pieces between, those of LEAST tokens and more are read in bulk
    static constexpr size_t LEAST=33, KEEP=64, LEAVE=128;   // KEEP: the least that is parked. LEAVE: or left behind by a prompt and worth parking
    int turn; std::shared_ptr<ConvCache> cache; std::vector<size_t> at; size_t half=0;
    std::optional<std::pair<std::vector<int>,size_t>> ready;   // what line_begin() has left to read(): the prompt, and from where
    static size_t usable(const std::vector<int>& held,const std::vector<size_t>& at,size_t half,const std::vector<int>& ids) {
        size_t c=0; while(c<held.size() && c+1<ids.size() && held[c]==ids[c]) ++c;
        if(c==held.size() && ids.size()>half) return c;
        size_t best=0; for(size_t k:at) if(k<=c) best=std::max(best,k); return best;
    }
    void to_cache() {
        const auto& h=e.histories[id]; if(h.size()<KEEP || !e.keeps) return;
        for(const auto& t:cache->parked) if(t.tokens==h) return;
        cache->parked.push_back({h,at,half}); if(cache->parked.size()>e.keeps) cache->parked.erase(cache->parked.begin());
    }
    void back_to(size_t n) {   // the pages past it go back to the pool
        e.histories[id].resize(n); while(!at.empty() && at.back()>n) at.pop_back();
        half=0; trim(); e.holds(id);
    }
    void trim() { if(const int more=e.pages[id]-Engine::pages_of(e.histories[id].size()); more>0) e.pages[id]-=more, e.available+=more; }
    size_t begin(const std::vector<int>& ids,const ReadHints& hints,bool asks=true) {   // one window before the copies that are to come. From there on nobody else runs: the pages first, then the lane's own out, then the other one in
        auto& h=e.histories[id]; const size_t live=usable(h,at,half,ids); const bool leaves=live*2<h.size() || h.size()-live>=LEAVE; std::vector<std::vector<int>> no_room;
        for(;;) {
            int best=-1; size_t far=live;
            for(size_t k=0;k<cache->parked.size();++k) { const auto& t=cache->parked[k]; if(const size_t u=usable(t.tokens,t.at,t.half,ids); u>far && !std::count(no_room.begin(),no_room.end(),t.tokens)) far=u, best=int(k); }
            if(asks && hints.before_copy && (best>=0 || (hints.cache && leaves))) { hints.before_copy(); return begin(ids,hints,false); }
            if(best<0) break;
            const ConvCache::Talk t=cache->parked[size_t(best)];
            if(!e.fits(id,t.tokens.size())) { no_room.push_back(t.tokens); e.actions.push_back("no-room"); continue; }
            e.take(id,t.tokens.size()); if(hints.cache) to_cache();
            if(far==t.tokens.size()) cache->parked.erase(std::remove_if(cache->parked.begin(),cache->parked.end(),[&](const auto& x) { return x.tokens==t.tokens; }),cache->parked.end());
            e.idle("restore"); h=t.tokens, at=t.at, half=t.half; if(far<h.size()) back_to(far); trim(); e.holds(id); return h.size();
        }
        if(live<h.size()) { e.idle("rewind"); if(leaves && hints.cache) to_cache(); back_to(live); }
        return h.size();
    }
    std::vector<size_t> stops(const std::vector<int>& ids,size_t from,bool keeps) const {
        size_t first=0,last=0; for(size_t k=1;k+1<ids.size();++k) if(ids[k]==turn) { if(!first) first=k; last=k; }
        std::vector<size_t> all; if(keeps && first>from) all.push_back(first); if(keeps && last>first && last>from+32) all.push_back(last); return all;
    }
    void read_for_real(const std::vector<int>& ids,GenStats& st,const std::function<void(int,int)>& progress,const ReadHints& hints) {
        take_(); auto& h=e.histories[id]; const auto was=std::exchange(ready,std::nullopt); if(!was || was->first!=ids || was->second!=h.size()) begin(ids,hints);
        prompt=ids; st.prompt_tokens=int(ids.size()), st.reused=int(h.size()); e.idle("read-start"); e.ran(); if(e.refuses(id,ids.size())) throw Refused("no pages"); e.take(id,ids.size());
        auto to=stops(ids,h.size(),hints.cache); to.push_back(ids.size()-1); ends=int(ids.size())-1; if(hints.under_way) hints.under_way(int(h.size()),int(ids.size()));
        for(const size_t stop:to) {
            const size_t n=stop-std::min(stop,h.size()); if(!e.in_line.empty()) { if(n>=LEAST) throw Refused("in bulk while prompts are in line"); e.actions.push_back("windows-beside"); if(e.beside) e.beside(id,ids); }   // (as Engine::prompt_bulk)
            const auto pass=[&](size_t end,const std::function<void()>& then) {   // the last stage is told of it as src/prompt_passes.hpp does: behind the windows that run in its report, if there are any
                const size_t from=h.size(); pipe_pass_told(e.prefill_windows && e.prefill_windows(),[&] { if(e.last) e.last->pass(id,from,{ids.begin()+long(from),ids.begin()+long(end)}), e.owed[id]=e.last->chan.posted(); },
                    [&] { if(e.passing) e.passing(int(end)); h.assign(ids.begin(),ids.begin()+long(end)); then(); },[&] { progress(int(end),int(ids.size())); });
            };
            if(n>300) pass(stop-n/2,[&] { half=stop; });
            pass(stop,[&] { half=0; if(stop+1<ids.size()) at.push_back(stop); if(at.size()>e.marks) at.erase(at.begin()); });
        }
        e.idle("read-checkpoint"); if(read_over) read_over();
    }
    long begin_for_real(const std::vector<int>& ids,GenStats& st,const ReadHints& hints,int most) {
        ready.reset(); const size_t from=begin(ids,hints), n=ids.size()-1-from; const bool alone=!stops(ids,from,hints.cache).empty() || half || n>size_t(most);
        e.current=id; prompt=ids; st.prompt_tokens=int(ids.size()), st.reused=int(from);
        if(alone || n<LEAST) { ready.emplace(ids,from); return alone ? ALONE : IN_WINDOWS; }
        if(e.refuses(id,ids.size())) throw Refused("no pages");
        const auto post=[&] { if(e.posting) e.posting(); e.take(id,ids.size()); line=++e.posted; e.in_line[line].lane=id; e.in_line[line].tokens=n; e.in_line[line].unwanted=hints.unwanted; };
        if(!hints.unless_stopped) post(); else if(!hints.unless_stopped(post)) return e.actions.push_back("stopped-first"), STOPPED;
        return line;
    }
    void take_() const { if(cache->runs_ahead) e.take_lane(id); }   // (as src/session.hpp has it)
    void park() { take_(); e.idle("park"); if(e.real) to_cache(), at.clear(), half=0, ready.reset(); if(e.lane_in_line(id)) throw std::logic_error("a lane parked whose prompt is on its way"); if(e.copying) e.copying(); ++e.parks; e.available+=e.pages[id]; e.pages[id]=0; e.histories[id].clear(); e.holds(id); }
    std::shared_ptr<Engine::SeqState> unload() { take_(); e.idle("unload"); auto s=std::make_shared<Engine::SeqState>(); s->tokens=e.histories[id]; if(e.real) { back_to(0); e.available+=e.pages[id]; e.pages[id]=0; ready.reset(); return s; } park(); return s; }
    void reload(const Engine::SeqState& s) { take_(); e.idle("reload"); ready.reset(); e.take(id,s.tokens.size()); e.histories[id]=s.tokens; e.holds(id); }
    size_t checkpoint=0, cloned_at=0; const Session* cloned=nullptr;   // its last one; where a clone into this one landed, and whose it is
    void clone_from(const Session& from,size_t upto) {
        from.take_(); if(e.real) { park(); upto=from.checkpoint_within(upto); at.clear(); for(size_t k:from.at) if(k<=upto) at.push_back(k); }
        e.idle("clone"); cloned=&from; cloned_at=upto; e.take(id,upto); e.histories[id].assign(e.histories[from.id].begin(),e.histories[from.id].begin()+(long)upto); e.holds(id); }
    size_t checkpoint_within(size_t n) const { if(e.real) { size_t best=0; for(size_t k:at) if(k<=n) best=std::max(best,k); return best; } return checkpoint<=n ? checkpoint : 0; }
    size_t reusable(size_t shared,size_t) const { return shared; }   // (no read of a lane fails here)
    CacheStats cache_stats() const { return {}; }
    std::vector<int> prompt; int held=0;   // held: the tail a read leaves to the first window (FNX_READ_TAIL)
    static inline std::function<void()> read_over;   // as the others stand when a read ends
    // The passes of a read end at `passes` and where the prompt does, but for what is left to the first window; each is reported when the lane holds so much of the prompt, and no more. `chunks`: the last one's are
    // reported one by one once all of it is read, each by its own end (a token apart), or with `alike` by what the lane holds then, the end of them all
    static inline std::vector<int> passes; static inline int chunks=1; static inline bool alike=false;
    int ends=0; int ends_at() const { return ends; }
    std::vector<int> unread() const { return std::vector<int>(prompt.end()-1-held,prompt.end()); }
    void read(const std::vector<int>& ids,GenStats& st,const std::function<void(int,int)>& progress,const ReadHints& hints) {
        if(e.real) return read_for_real(ids,st,progress,hints);
        prompt=ids; e.idle("read-start"); e.ran(); if(e.refuses(id,ids.size())) throw Refused("no pages"); e.take(id,ids.size());
        if(e.last) throw std::logic_error("the last stage goes with Engine::real");
        const auto from=std::chrono::steady_clock::now(); const int n=int(ids.size()); st.prompt_tokens=n, ends=n-1-held; if(hints.under_way) hints.under_way(0,n);
        auto to=passes; if(e.paged) to.push_back(n/2); to.push_back(ends);
        for(const int stop:to) {
            if(stop<1 || stop>ends) continue;
            if(e.passing) e.passing(stop);
            if(e.telling || e.paged) e.histories[id].assign(ids.begin(),ids.begin()+stop);
            for(int k=stop==ends ? chunks : 1; k-->0 && progress;) progress(alike ? stop : stop-k,n);
        }
        st.prompt_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-from).count(); e.idle("read-checkpoint");
        if(read_over) read_over();
    }
    // read() in two halves: line_begin, and once it is through line_end
    static constexpr long ALONE=0, IN_WINDOWS=-1, STOPPED=-2; long line=0; bool refused=false;   // refused: no pages for it
    long line_begin(const std::vector<int>& ids,GenStats& st,const ReadHints& hints,int most) {
        e.idle("line-begin"); if(line) throw std::logic_error("two prompts in one lane");
        if(e.look_ms) std::this_thread::sleep_for(std::chrono::duration<double,std::milli>(e.look_ms));
        if(e.real) return begin_for_real(ids,st,hints,most);
        if(std::exchange(e.restores,false)) { if(hints.before_copy) { hints.before_copy(); if(e.paged) hints.before_copy(); } e.idle("restore"); if(e.copying) e.copying(); }
        if(e.paged) { auto& h=e.histories[id]; size_t k=0; while(k<h.size() && k+1<ids.size() && h[k]==ids[k]) ++k; h.resize(k); }   // (it goes on from what the two share)
        e.current=id; st.prompt_tokens=ids.size(); st.reused=std::min(e.histories[id].size(),ids.size()-1);
        const size_t n=ids.size()-1-size_t(st.reused); if(n>size_t(most)) return ALONE; if(n<33) return IN_WINDOWS;
        if(refused || e.refuses(id,ids.size())) throw Refused("no pages");
        const auto post=[&] { e.take(id,ids.size()); prompt=ids; line=++e.posted; e.in_line[line].lane=id; e.in_line[line].tokens=n; e.in_line[line].unwanted=hints.unwanted; };
        if(!hints.unless_stopped) post(); else if(!hints.unless_stopped(post)) return STOPPED;
        return line;
    }
    void line_end(GenStats& st) { e.idle("line-end"); if(!e.in_line.at(line).through) throw std::logic_error("booked before it is through"); e.in_line.erase(line); line=0; e.current=id; e.histories[id].assign(prompt.begin(),prompt.end()-1); st.prompt_ms=5; }
    bool line_drop() { if(e.in_line.at(line).begun) return false; e.actions.push_back("line-drop"); e.in_line.erase(line); line=0; return true; }
    Finish generate(int,const Sampling&,const std::function<void(int)>&,const std::atomic<bool>* stop,GenStats&) { e.idle("generate"); return stop && *stop ? Finish::cancel : Finish::length; }   // (stopped: before its first window)
};
struct BatchLane {
    int lane=-1; long accepted=0,offered=0;
    std::vector<int> ctx,drafts;
    int lead=0;
    int rows() const { return lead+1+drafts.size(); }
    void cut(int n) { const int d=std::max(0,n-1-lead); if ((int)drafts.size()>d) drafts.resize(d); }
    static inline std::function<void()> starting;
    void start(int i,const Sampling&,const std::mt19937_64&,std::vector<int> v) { if(starting) starting(); lane=i; ctx=std::move(v); lead=0; }
};
struct BatchDecoder {
    Engine& e;
    std::vector<int> opened; int opened_at=-1;
    bool peer_gone=false;   // the last stage's process, at the draft layer's next call
    void draft_call() const { if(peer_gone) throw std::runtime_error("the last stage is gone"); }
    void open(BatchLane& l,const std::vector<int>& rows,int p0) { if(batch_drafts()!=BatchDrafts::mtp) return; e.idle("open"); draft_call(); if(l.ctx.empty()) throw std::runtime_error("open before start"); opened=rows; opened_at=p0; }
    std::vector<int> read_rows; int read_at=-1,read_next=-1,read_lane=-1;
    void read(int lane,const std::vector<int>& rows,int p0,int next) { if(batch_drafts()!=BatchDrafts::mtp) return; e.idle("read"); draft_call(); read_rows=rows; read_at=p0; read_next=next; read_lane=lane; }
    BatchDecoder(Engine& e,int,int,std::vector<int>,BatchDrafts):e(e) {}
    struct Pending { int ticket; std::vector<BatchLane*> lanes; std::vector<std::vector<int>> fed; std::vector<int> rows; uint64_t asked=0; };   // fed: each lane's own rows, first what its read left of the prompt. rows: how many, with its drafts
    struct Emitted { int n; bool eos; };
    static void fit(const std::vector<BatchLane*>&) {}
    void join(BatchLane& l,int id,const Sampling& s,const std::mt19937_64& rng,std::vector<int> ctx,int first) { l.start(id,s,rng,std::move(ctx)); l.drafts.assign(first>1 ? 2 : 0,0); }
    Pending launch(const std::vector<BatchLane*>& lanes,const std::vector<int>& ={}) {
        if(e.tickets.size()==2) throw std::runtime_error("too many pending groups");
        e.ran(); e.groups.emplace_back(); std::vector<std::vector<int>> fed;
        for(const auto* l:lanes) e.take(l->lane,e.histories[l->lane].size()+size_t(l->rows())), e.groups.back().push_back(l->lane), fed.push_back(l->ctx.empty() ? std::vector<int>{17} : std::vector<int>(l->ctx.end()-1-l->lead,l->ctx.end()));
        std::vector<int> rows; for(const auto* l:lanes) rows.push_back(l->rows());
        int id=++e.serial; e.tickets.push_back(id); return {id,lanes,fed,rows,e.last ? e.last->window(e.groups.back(),fed) : 0};
    }
    std::vector<Emitted> settle(Pending& p,const std::vector<int>& left,const std::function<void(int,int)>& emit) {
        if(e.tickets.empty() || e.tickets.front()!=p.ticket) throw std::runtime_error("non-FIFO commit");
        e.tickets.pop_front(); e.commits.push_back(p.ticket);
        if(e.last) { auto after=e.histories; std::vector<int> of; for(size_t i=0;i<p.lanes.size();++i) { const int lane=p.lanes[i]->lane; of.push_back(lane); after[size_t(lane)].insert(after[size_t(lane)].end(),p.fed[i].begin(),p.fed[i].end()); } e.last->same(p.asked,of,after); }
        for(size_t i=0;i<p.lanes.size();++i) { auto& l=*p.lanes[i]; auto& h=e.histories[l.lane]; h.insert(h.end(),p.fed[i].begin(),p.fed[i].end()); l.lead=0; const size_t own=h.size();
            const int token=e.says(l.lane); l.ctx.push_back(token); emit(i,token);
            if(e.paged) { for(int k=1;k<std::min(p.rows[i],left.at(i));++k) h.push_back(17), emit(i,17); l.drafts.assign(size_t(e.serial*7%16),0); }
            if(e.last && h.size()>own) e.last->more(l.lane,{h.begin()+long(own),h.end()}); }   // (every draft is right there, and the next window has as many as it likes)
        if(e.after_settle) e.after_settle();
        return std::vector<Emitted>(p.lanes.size(),{1,e.eos});
    }
    std::vector<Emitted> window(const std::vector<BatchLane*>& lanes,const std::vector<int>& lim,const std::function<void(int,int)>& emit) { auto p=launch(lanes); return settle(p,lim,emit); }
};
} // namespace fnx
