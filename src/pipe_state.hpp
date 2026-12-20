// The saved-state transaction shared by Engine and sfnx_stage; CPU-callable over the real command/result rings.
#pragma once
#include "pipe_remote.hpp"

namespace fnx {
template<class State>
void pipe_save_remote(const std::shared_ptr<PipeRemote>& remote, State& state, bool kv, double timeout_s = 60) {
    PipeMsg request;
    state.remote_id = ++remote->next_id;
    state.remote = remote;
    request.put_u64(state.remote_id);
    request.put((int) kv);
    PipeMsg saved = remote->wait(remote->post(PK_SAVE, request), PK_SAVED, timeout_s);
    state.remote_bytes = saved.get_u64();
    saved.done();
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
