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
            cmd == "VDPARK" || cmd == "VDRESTORE" || cmd == "VDSTOPNEXT" ||
            cmd == "VDTRACE" || cmd == "VDNOSPEC" || cmd == "VDFIXED" || cmd == "VDPLAN") {
            drain_pipe();
            if (any_decoding() || reading != -1) throw std::runtime_error("draft proof command while serving");
            if (cmd == "VDMODE" || cmd == "VDRESET") {
                const While<size_t> clear_without_parking(cache->budget, 0);
                for (auto& sl : slots) sl.sess->park();
                cache->parked.clear();
                fnx::ds41::draft_proof_parked.clear();
                if (cmd == "VDMODE") {
                    if (text != "VDMODE 0" && text != "VDMODE 1") throw std::runtime_error("invalid draft proof mode");
                    fnx::ds41::draft_proof_mode = int(text.back() == '1');
                }
            }
            if (cmd == "VDSTOPNEXT") draft_proof_stop = true;
            if (cmd == "VDRESTORE" && !fnx::ds41::draft_proof_parked.empty())
                throw std::runtime_error("draft proof never restored the parked ring");
            if (cmd == "VDNOSPEC") {
                if (text != "VDNOSPEC 0" && text != "VDNOSPEC 1") throw std::runtime_error("invalid draft proof control");
                draft_proof_nospec = text.back() == '1';
            }
            if (cmd == "VDFIXED") {
                long long fixed = 0;
                if (text.size() <= 8 || !fnx::parse_whole(text.c_str() + 8, fixed) ||
                    fixed < -1 || fixed >= fnx::MAXT || !dec)
                    throw std::runtime_error("invalid draft proof fixed plan");
                dec->draft_proof_fixed(int(fixed));
            }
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
                    fnx::ds41::draft_proof_parked = e.draft_proof_ring();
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
inline std::vector<char> draft_proof_parked;
inline bool vision_drafts() {
    const int override = draft_proof_mode.load(std::memory_order_relaxed);
    return override < 0 ? env_flag("FNX_DS41_VISION_DRAFTS") : override != 0;
}''')
    replace(root, "tools/sfnx.cpp", "    bool yield_said = false;",
            "    bool draft_proof_stop = false, draft_proof_nospec = false;\n    bool yield_said = false;")
    replace(root, "tools/sfnx.cpp",
            '            hints.go_on = [&] { return !in.stop_now && solo_yield_to(r.seq) < 0 && !any_decoding(); };',
            '''            const bool stop_at_first_bulk_chunk = std::exchange(draft_proof_stop, false);
            hints.go_on = [&] {
                if (stop_at_first_bulk_chunk) in.stop_now = true;
                return !in.stop_now && solo_yield_to(r.seq) < 0 && !any_decoding();
            };''')
    needle = '        if (cmd == "QUIT") { drain_pipe(); return false; }\n'
    replace(root, "tools/sfnx.cpp", needle, needle + COMMANDS)
    replace(root, "tools/sfnx.cpp", 'if (what == "BT" || what == "BDONE" || what == "BWAIT")',
            'if (what == "BT" || what == "BDONE" || what == "BWAIT" || what == "VDBATCH")')
    needle = "        const fnx::Finish f = s.generate(r.max_new,"
    replace(root, "tools/sfnx.cpp", needle,
            "        const While<bool> plain_control(s.speculate, !draft_proof_nospec);\n" + needle)
    needle = "    void done_line(const fnx::GenStats& st, fnx::Finish f) {\n"
    replace(root, "tools/sfnx.cpp", needle, needle + """        if (fnx::ds41::draft_proof_trace)
            say("VDSOLO " + st.proof_block.wire() + " " + st.proof_lookup.wire());
""")
    needle = "        say(end);\n        sl.told = true;"
    replace(root, "tools/sfnx.cpp", needle, """        say("VDBATCH " + std::to_string(i) + " " + sl.bl.proof_block.wire() + " " + sl.bl.proof_lookup.wire());
""" + needle)
    needle = "struct GenStats {\n"
    replace(root, "src/session.hpp", needle, """struct DraftProofCounts {
    long offered = 0, accepted = 0, rejected = 0;
    void add(size_t n, int used, bool missed) {
        offered += long(n);
        accepted += used - 1;
        rejected += int(missed);
    }
    std::string wire() const {
        return std::to_string(offered) + " " + std::to_string(accepted) + " " + std::to_string(rejected);
    }
};

""" + needle + "    DraftProofCounts proof_block, proof_lookup;\n")
    needle = "    long offered = 0, accepted = 0;   // drafts over its reply"
    replace(root, "src/batch.hpp", needle, needle + "\n    DraftProofCounts proof_block, proof_lookup;")
    needle = "    static void fit(const std::vector<BatchLane*>& lanes);"
    replace(root, "src/batch.hpp", needle,
            needle + "\n    void draft_proof_fixed(int n) { fixed_ = n; }")
    needle = "    offered = accepted = 0;\n"
    replace(root, "src/batch.cpp", needle, needle + "    proof_block = proof_lookup = {};\n")
    needle = "        L.offered += (long) L.drafts.size();"
    replace(root, "src/batch.cpp", needle, """        (L.block ? L.proof_block : L.proof_lookup).add(L.drafts.size(), used, a < k && used == a);
""" + needle)
    needle = "    st.drafts_offered += (long) drafts.size();"
    replace(root, "src/session.cpp", needle, """        (ds41_lookup_round ? st.proof_lookup : st.proof_block).add(drafts.size(), used,
                                                                   n < int(rows.size()) && used == n - h);
""" + needle)
    needle = "        if (ck_parked >= 0) e_.load_state(*c.ckpts[(size_t) ck_parked]);\n"
    replace(root, "src/session.cpp", needle, needle + """        if (!ds41::draft_proof_parked.empty()) {
            if (e_.draft_proof_ring() != ds41::draft_proof_parked)
                throw std::runtime_error("DSpark: ring changed across picture restore");
            ds41::draft_proof_parked.clear();
        }
""")
    needle = "    std::array<uint64_t, 3> experts_moved() const;   // ds41::adapt_moves"
    replace(root, "src/engine.hpp", needle, needle + "\n    std::vector<char> draft_proof_ring() const;")
    needle = "struct Engine::LaneCopy {\n"
    replace(root, "src/ds41_prefill.cu", needle, """std::vector<char> Engine::draft_proof_ring() const {
    for (const auto* card : cb_) {
        if (!card->draft_state) continue;
        const auto [data, bytes] = card->draft_state->lane_state(cur_);
        std::vector<char> result(bytes);
        int device = 0;
        ck(cudaGetDevice(&device), "DSpark ring proof current device");
        ck(cudaSetDevice(card->dev), "DSpark ring proof owner");
        ck(cudaDeviceSynchronize(), "DSpark ring proof sync");
        ck(cudaMemcpy(result.data(), data, bytes, cudaMemcpyDeviceToHost), "DSpark ring proof copy");
        ck(cudaSetDevice(device), "DSpark ring proof restore device");
        return result;
    }
    throw std::runtime_error("DSpark: no ring to prove");
}

""" + needle)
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
