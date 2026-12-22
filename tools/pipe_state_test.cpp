// Real protocol rings/processes and actual Engine::SeqState accounting, without an Engine/model/CUDA context.
#include "../src/engine.hpp"
#include "../src/pipe_state.hpp"
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <map>
#include <cstdio>

using namespace fnx;
static void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
static PipeLayout layout() {
    PipeLayout l; l.d=64;l.maxt=4;l.nl=2;l.row_bytes=256;l.win_slots=2;l.win_senders=1;l.pf_slots=2;l.pf_rows=8;
    l.cmd_bytes=1<<16;l.res_bytes=1<<16;return l;
}
struct Child {
    pid_t pid;
    ~Child() { if(pid>0) { kill(pid,SIGKILL); int status; waitpid(pid,&status,0); } }
};
static int worker(const std::string& path,int mode) {
    PipeRemote r; r.chan.attach(path,77,3);
    std::map<uint64_t,std::shared_ptr<Engine::SeqState>> states;
    for(;;) {
        uint32_t kind;uint64_t number;PipeMsg msg;r.chan.next_cmd(kind,number,msg);
        if(kind==PK_STOP) return 0;
        if(kind==PK_SAVE) {
            if(mode==1) { usleep(300000); continue; } // consume command, stay alive, deliberately omit reply
            if(mode==2) { r.chan.reply(PK_TOKENS,number,PipeMsg{}); continue; }
            pipe_save_reply(r,number,msg,states,[](bool kv) {
                auto s=std::make_shared<Engine::SeqState>(); s->kv=kv; s->bytes=kv ? std::vector<size_t>{41,59} : std::vector<size_t>{7,13}; return s;
            });
        } else if(kind==PK_DROP) { states.erase(msg.get_u64()); }
        pipe_st(&r.chan.hdr()->done,number);
    }
}
int main() {
    alarm(15);
    try {
        check(PK_READY==68 && PK_SAVED==69,"existing result ordinals must stay stable");
        for(int mode:{0,1,2}) {
            auto remote=std::make_shared<PipeRemote>();
            const std::string path="/dev/shm/pipe_state_test."+std::to_string(getpid());
            remote->chan.create(path,layout(),77);
            const pid_t child=fork();
            if(child==0) { try { _exit(worker(path,mode)); } catch(...) { _exit(3); } }
            if(child<0) throw std::runtime_error("fork failed");
            Child cleanup{child};
            bool refused=false;
            {
                Engine::SeqState state;
                state.bytes={11,19};
                try {
                    pipe_save_remote(remote,state,true,mode==1 ? 0.1 : 2);
                    check(mode==0,"bad/missing reply unexpectedly accepted");
                    check(state.remote_bytes==100 && state.total()==130,"actual SeqState total must budget both stages");
                    // The same budget is insufficient for this real saved state if either half is omitted.
                    check(state.total()>129 && state.total()<=130,"saved-state cache budget boundary");
                    Engine::SeqState checkpoint;
                    checkpoint.bytes={2,3};
                    bool meanwhile=false;   // the other process's half is saved while this one copies its own
                    pipe_save_remote(remote,checkpoint,false,1,[&] {
                        const PipeHdr* h=remote->chan.hdr();
                        for(int i=0;i<2000 && !meanwhile;++i) { usleep(1000); meanwhile=pipe_ld(&h->res_w)!=pipe_ld(&h->res_r); }
                    });
                    check(meanwhile,"the last stage waited for the first's copy before its own");
                    check(checkpoint.remote_id!=state.remote_id && checkpoint.total()==25,"checkpoint transaction/accounting");
                } catch(const std::exception& ex) {
                    if(mode==0) throw;
                    refused=std::string(ex.what()).find(mode==1 ? "waiting for" : "kind")!=std::string::npos;
                }
            } // actual SeqState destructors post PK_DROP before STOP
            remote->post(PK_STOP,PipeMsg{});
            int status=0;waitpid(child,&status,0); cleanup.pid=0;
            check(WIFEXITED(status) && WEXITSTATUS(status)==0,"worker did not exit cleanly");
            check(mode==0 || refused,"missing/wrong reply must fail within its finite timeout");
            unlink(path.c_str());
        }
        std::puts("pipe_state_test: real PK_SAVE/PK_SAVED, SeqState local+remote totals and budget boundary, drops, missing/wrong replies: ok");
    } catch(const std::exception& ex) { std::fprintf(stderr,"pipe_state_test: %s\n",ex.what());return 1; }
}
