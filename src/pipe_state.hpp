// The saved-state transaction shared by Engine and sfnx_stage; CPU-callable over the real command/result rings. timeout_s:
// 0, the default and the engine's: the channel's limit (FNX_PIPE_REPLY_S).
#pragma once
#include "pipe_remote.hpp"

namespace fnx {
// local: this process's own half, copied while the other process saves its. later: back without the other's answer, for a checkpoint. Its bytes are known from the one before, and its answer is held
// to them where it comes by (PipeRemote::wait)
template<class State, class Local>
void pipe_save_remote(const std::shared_ptr<PipeRemote>& remote, State& state, bool kv, Local local, double timeout_s = 0, bool later = false) {
    PipeMsg request;
    state.remote_id = ++remote->next_id;
    state.remote = remote;
    request.put_u64(state.remote_id);
    request.put((int) kv);
    const uint64_t asked = remote->post(PK_SAVE, request);
    local();
    if (later && !kv && remote->checkpoint_bytes) {
        remote->unwaited.emplace(asked, remote->checkpoint_bytes);
        state.remote_bytes = remote->checkpoint_bytes;
        return;
    }
    PipeMsg saved = remote->wait(asked, PK_SAVED, timeout_s);
    state.remote_bytes = saved.get_u64();
    saved.done();
    if (!kv) remote->checkpoint_bytes = state.remote_bytes;
}

// A saved state back into both processes: the other's half, kept there under `id`, while local copies this one's. Back once
// both are in: until then no window may run on the lane, and the caller keeps the state. A half that fails leaves the two
// with different conversations, so the pair is stopped, whoever catches the error here
template<class Local>
void pipe_load_remote(PipeRemote& remote, uint64_t id, Local local, double timeout_s = 0) {
    PipeMsg request;
    request.put_u64(id);
    const uint64_t asked = remote.post(PK_LOAD, request);
    try {
        local();
        remote.chan.wait([&] { return pipe_ld(&remote.chan.hdr()->done) >= asked; }, "the last stage's half of a restored state", timeout_s);
    } catch (const std::exception& x) {
        remote.chan.fail(std::string("a saved state came back in part: ") + x.what());
        throw;
    }
}

template<class States, class Save>
void pipe_save_reply(PipeRemote& remote, uint64_t number, PipeMsg request, States& states, Save save) {
    const uint64_t id = request.get_u64();
    const int kv = request.get();
    request.done();
    states[id] = save(kv != 0);
    PipeMsg saved;
    saved.put_u64(states[id]->total());
    remote.chan.reply(PK_SAVED, number, saved);
}
} // namespace fnx
