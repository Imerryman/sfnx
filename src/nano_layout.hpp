// A Layout (src/nano_model.hpp) read back from tools/gguf_layout.py's text, so a real file's layout is checked
// without the file (data/nano-layout/*.txt, made from the first bytes of the files on the Hub). The reader is shared
// (src/gguf_layout.hpp)
#pragma once

#include "gguf_layout.hpp"
#include "nano_model.hpp"

namespace fnx::nano {

using fnx::read_layout;
using fnx::type_named;
using fnx::whole_int;

}  // namespace fnx::nano
