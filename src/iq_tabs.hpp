// ggml's grids and signs on the host for iq_units.hpp's decoders and the CPU pool's kernels: ggml-common.h's own tables (ggml, MIT, Copyright
// (c) 2023-2026 The ggml authors), included and not copied. The includer is built with -I$(GG)/include -I$(GG)/src.
#pragma once

#include "ggml.h"
#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "ggml-common.h"

#include "iq_units.hpp"

namespace fnx::iq {

static inline const Tabs& ggml_tabs() {   // (each includer's own, as the tables are)
    static const Tabs t{iq2xxs_grid, iq2xs_grid, iq2s_grid, iq3xxs_grid, iq3s_grid, ksigns_iq2xs};
    return t;
}

}  // namespace fnx::iq
