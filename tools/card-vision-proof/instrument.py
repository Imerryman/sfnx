"""Instrument an isolated build directory after preserving its production binary."""
import argparse
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("--baseline", action="store_true")
args = parser.parse_args()
root = args.checkout.resolve()

def edit(path, old, new):
    file = root / path
    text = file.read_text()
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one insertion point in {path}")
    file.write_text(text.replace(old, new))

shutil.copyfile(Path(__file__).with_name("score.hpp"), root / "tools/card_vision_proof_score.hpp")
edit("tools/sfnx.cpp", '#include "sfnx_input.hpp"\n',
     '#include "sfnx_input.hpp"\n#include <fstream>\n#include "card_vision_proof_score.hpp"\n')
edit("tools/sfnx.cpp", '        if (cmd == "QUIT") { drain_pipe(); return false; }\n',
     '''        if (cmd == "QUIT") { drain_pipe(); return false; }
        if (cmd == "SCORE" || cmd == "PROOFPLAN") {
            if (any_decoding()) throw std::runtime_error("proof command while a request is writing");
            drain_pipe();
            if (cmd == "SCORE") say(card_vision_proof::score(text, m, e));
            else { card_vision_proof::plan(m); say("PROOFPLAN OK"); }
            return true;
        }
''')
if args.baseline:
    edit("src/ds41_engine_model.cu",
         '        reserve_eight(p, devices8, size_t(o.headroom) << 20);\n',
         '''        const long long mib = env_int("FNX_DS41_VISION_RESERVE_MIB", 0);
        if (mib < 0 || mib >= 16 * 1024) throw std::runtime_error("bad proof reserve");
        reserve_eight(p, devices8, size_t(o.headroom) << 20, size_t(mib) << 20);
''')
    edit("src/ds41_four_plus_four.hpp",
         'size_t allowance = size_t(1) << 30) {',
         'size_t allowance = size_t(1) << 30, size_t vision = 0) {')
    edit("src/ds41_four_plus_four.hpp",
         '''        if (v100_class(total) != c.vram || available > total || std::min(available, c.usable) <= allowance)
            throw std::runtime_error("ds41: inconsistent or insufficient VRAM on logical CUDA " + std::to_string(c.dev));
        c.usable = std::min(available, c.usable) - allowance;
''',
         '''        const size_t cap = c.dev == 2 && vision ? total - vision : total;
        const size_t usable = std::min({available, c.usable, cap});
        if (v100_class(total) != c.vram || available > total || usable <= allowance)
            throw std::runtime_error("ds41: inconsistent or insufficient VRAM on logical CUDA " + std::to_string(c.dev));
        c.usable = usable - allowance;
''')
else:
    edit("tools/sfnx.cpp", 'fnx::ds41::set_vision_widths(a.vision);',
         'fnx::ds41::set_vision_widths(a.vision && !std::getenv("SFNX_PROOF_LEGACY_WIDTHS"));')
