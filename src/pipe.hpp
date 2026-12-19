// The pipeline prototype (12-18, Mistral 5 Nano 12-19): one process runs blocks [lo, hi) of the model on its cards and
// hands each window's rows to the process that runs the blocks after them, through page-locked host memory both map
// (cards on two sockets have no peer access on this box). FNX_LAYERS=lo,hi turns it on; FNX_PIPE_SHM names the shared
// file (a /dev/shm path). The first stage (lo 0) embeds the tokens; the last (hi NL) runs the head and the draft layer.
// A row crosses as the model's residual with the last block's pending write folded in (Nano: its three streams).
// Decode windows only (verify, verify_rows): no prompt path (prefill refuses; a driver reads prompts through windows),
// no batched step(), no saved states. tools/fnx_pipe.cpp drives both stages through a run the engine recorded (FNX_REC).
// This branch's stages are Nano's (nano_engine.cu); Flash-Next's prototype is branch pipe-proto.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.hpp"

namespace fnx {

struct PipeRange {
    int lo = 0, hi = NL;
    bool on = false;   // FNX_LAYERS given
};

// FNX_LAYERS=lo,hi (0 <= lo < hi <= NL), read once
inline const PipeRange& pipe_range() {
    static const PipeRange r = [] {
        PipeRange p;
        const char* s = std::getenv("FNX_LAYERS");
        if (!s) return p;
#if !FNX_NANO
        throw std::runtime_error("FNX_LAYERS: this branch's pipeline stages are Nano's (make FNX_MODEL=nano); Flash-Next's prototype is branch pipe-proto");
#endif
        int lo = -1, hi = -1, n = 0;
        if (std::sscanf(s, "%d,%d%n", &lo, &hi, &n) != 2 || s[n] || lo < 0 || hi <= lo || hi > NL)
            throw std::runtime_error(std::string("FNX_LAYERS: lo,hi with 0 <= lo < hi <= ") + std::to_string(NL) + ", not '" + s + "'");
        p.lo = lo, p.hi = hi, p.on = true;
        return p;
    }();
    return r;
}
inline bool pipe_on() { return pipe_range().on; }
inline bool pipe_has(int l) { return l >= pipe_range().lo && l < pipe_range().hi; }
inline bool pipe_first() { return pipe_range().lo == 0; }
inline bool pipe_last() { return pipe_range().hi == NL; }
inline int pipe_layers() { return pipe_range().hi - pipe_range().lo; }
// a stage of a pipeline of two or more (FNX_LAYERS=0,NL is the whole model in one process: no hand-off)
inline bool pipe_stage() { return pipe_on() && !(pipe_first() && pipe_last()); }

constexpr int PIPE_SLOTS = 4;          // windows in flight between two stages, at most (fnx_pipe: lane groups <= 4)
constexpr unsigned PIPE_ERR = 128u;    // a window's error bit: the rows from the stage before did not come
constexpr int PIPE_WAIT_S = 20;        // how long a stage's cards wait for them
// a row as it crosses: Nano's three streams of N (nano_kernels.hpp's NANO_ROW), Flash-Next's four of N (D)
#if FNX_NANO
constexpr int PIPE_ROW = nano::NSTREAM * N;
#else
constexpr int PIPE_ROW = D;
#endif

// the shared file's layout (zeroed before either stage maps it)
struct PipeShm {
    unsigned flag[PIPE_SLOTS][32];               // a slot's window number once its rows are in (128 bytes apart)
    unsigned long long sync[16][16];             // the drivers' (tools/fnx_pipe.cpp)
    float rows[PIPE_SLOTS][MAXT * PIPE_ROW];     // the rows, MAXT of PIPE_ROW floats a slot
};

// the process's shared memory: FNX_PIPE_SHM mapped and registered with the CUDA runtime (portable, mapped) at the first
// call; its host address, which the cards use too (UVA). engine_common.cu
PipeShm* pipe_shm();

// FNX_REC=FILE: every engine call that changes its state, one a line with its arguments (and a window's greedy tokens),
// appended (engine_common.cu); tools/fnx_pipe.cpp replays them. rec_ints: a list as "n v1 .. vn"
bool rec_on();
std::string rec_ints(const std::vector<int>& v);
void rec_line(const std::string& s);

}  // namespace fnx
