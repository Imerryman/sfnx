// Saved-state ownership/accounting is host-only, including the other process's payload and drop command.
#include "engine.hpp"
#include "pipe_remote.hpp"
#include <cstdlib>

namespace fnx {
size_t Engine::SeqState::total() const {
    size_t t = remote_bytes;
    for (size_t b : bytes) t += b;
    return t;
}
Engine::SeqState::~SeqState() {
    for (void* p : host) std::free(p);
    if (remote && remote_id) {
        try {
            PipeMsg m;
            m.put_u64(remote_id);
            remote->post(PK_DROP, m);
        } catch (...) { // the other process is gone: nothing to free there
        }
    }
}
} // namespace fnx
