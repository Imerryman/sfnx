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
        } catch (const std::exception& e) {
            // gone, and nothing to free there; or it hangs, and must not go on with a state nobody asks for: the pair stops, this
            // process at its next call, or where it looks (check_pair)
            remote->chan.fail(std::string("a saved state could not be dropped: ") + e.what());
        }
    }
}
} // namespace fnx
