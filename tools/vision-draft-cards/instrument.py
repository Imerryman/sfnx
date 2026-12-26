"""Add card-proof controls to an isolated DS41 build tree."""
import argparse
import shutil
from pathlib import Path

COMMANDS = r"""
        if (cmd == "SCORE" || cmd == "PROOFPLAN") {
            drain_pipe();
            if (any_decoding() || reading != -1) throw std::runtime_error("text proof command while serving");
            if (cmd == "SCORE") say(card_vision_proof::score(text, m, e));
            else { card_vision_proof::plan(m); say("PROOFPLAN OK"); }
            return true;
        }
        if (cmd == "VDMODE" || cmd == "VDRESET" || cmd == "VDPOINT" ||
            cmd == "VDPARK" || cmd == "VDSTOPNEXT" || cmd == "VDTRACE" || cmd == "VDPLAN") {
            drain_pipe();
            if (any_decoding() || reading != -1) throw std::runtime_error("draft proof command while serving");
            if (cmd == "VDMODE" || cmd == "VDRESET") {
                const While<size_t> clear_without_parking(cache->budget, 0);
                for (auto& sl : slots) sl.sess->park();
                cache->parked.clear();
                if (cmd == "VDMODE") {
                    if (text != "VDMODE 0" && text != "VDMODE 1") throw std::runtime_error("invalid draft proof mode");
                    fnx::ds41::draft_proof_mode = int(text.back() == '1');
                }
            }
            if (cmd == "VDSTOPNEXT") draft_proof_stop = true;
            if (cmd == "VDTRACE") {
                if (text != "VDTRACE 0" && text != "VDTRACE 1") throw std::runtime_error("invalid draft proof trace");
                fnx::ds41::draft_proof_trace = text.back() == '1';
            }
            if (cmd == "VDPLAN") {
                uint64_t hash = 0xcbf29ce484222325ull;
                for (const auto& rows : m.resident) hash = sfnx_wire::fnv1a(rows.data(), rows.size(), hash);
                for (const auto& card : m.cards) {
                    const int fields[] = {card.dev, card.ff0, card.ff1};
                    hash = sfnx_wire::fnv1a(fields, sizeof fields, hash);
                }
                for (const auto n : e.experts_moved()) hash = sfnx_wire::fnv1a(&n, sizeof n, hash);
                say("VDPLAN " + std::to_string(hash));
            } else if (cmd == "VDPOINT" || cmd == "VDPARK") {
                e.use_lane(slots[0].lane);
                const int pos = e.pos();
                if (cmd == "VDPARK") {
                    const size_t before = cache->parked.size();
                    slots[0].sess->park();
                    if (e.pos() || cache->parked.size() != before + 1 ||
                        cache->parked.back().kv->tokens.size() != size_t(pos))
                        throw std::runtime_error("draft proof failed to park its full prefix");
                    say("VDPARK " + std::to_string(pos));
                } else {
                    say("VDPOINT " + std::to_string(pos) + " " + std::to_string(e.read_to()));
                }
            } else {
                say(cmd + " OK");
            }
            return true;
        }
"""

def replace(root, file, old, new):
    path = root / file
    contents = path.read_text()
    if contents.count(old) != 1:
        raise ValueError(f"expected exactly one proof insertion in {file}: {old[:100]!r}")
    path.write_text(contents.replace(old, new))


def instrument(root):
    score = Path(__file__).resolve().parents[1] / "card-vision-proof" / "score.hpp"
    shutil.copyfile(score, root / "tools/card_vision_proof_score.hpp")
    replace(root, "tools/sfnx.cpp", '#include "sfnx_input.hpp"\n',
            '#include "sfnx_input.hpp"\n#include <fstream>\n#include "card_vision_proof_score.hpp"\n')
    replace(root, "src/ds41_vision.hpp", '#include "gguf.hpp"\n', '#include "gguf.hpp"\n#include <atomic>\n')
    replace(root, "src/ds41_vision.hpp", 'inline bool vision_drafts() { return env_flag("FNX_DS41_VISION_DRAFTS"); }',
            '''inline std::atomic<int> draft_proof_mode{-1};
inline bool draft_proof_trace = false;   // written and read by the idle server thread
inline bool vision_drafts() {
    const int override = draft_proof_mode.load(std::memory_order_relaxed);
    return override < 0 ? env_flag("FNX_DS41_VISION_DRAFTS") : override != 0;
}''')
    replace(root, "tools/sfnx.cpp", "    bool yield_said = false;",
            "    bool draft_proof_stop = false;\n    bool yield_said = false;")
    replace(root, "tools/sfnx.cpp",
            '            hints.go_on = [&] { return !in.stop_now && solo_yield_to(r.seq) < 0 && !any_decoding(); };',
            '''            const bool stop_at_first_bulk_chunk = std::exchange(draft_proof_stop, false);
            hints.go_on = [&] {
                if (stop_at_first_bulk_chunk) in.stop_now = true;
                return !in.stop_now && solo_yield_to(r.seq) < 0 && !any_decoding();
            };''')
    needle = '        if (cmd == "QUIT") { drain_pipe(); return false; }\n'
    replace(root, "tools/sfnx.cpp", needle, needle + COMMANDS)
    needle = "        int n = h + 1;   // rows that stand: the prompt's and x, then the drafts\n"
    replace(root, "src/session.cpp", needle, '''        const auto proof_top = ds41::draft_proof_trace
            ? e_.top_tokens(int(rows.size()), {})
            : std::vector<std::vector<std::pair<float, int>>>{};
''' + needle)
    needle = "            emit(o[j]);\n            ++used;"
    replace(root, "src/session.cpp", needle, '''            if (!proof_top.empty()) {
                const auto& top = proof_top.at(size_t(j));
                if (top.size() < 2) throw std::runtime_error("draft proof needs two logits");
                std::printf("VDGAP %d %d %.9g\\n", top[0].second, top[1].second,
                            double(top[0].first) - double(top[1].first));
            }
''' + needle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    instrument(parser.parse_args().checkout)
