"""Add picture bulk measurements and planted faults to an isolated proof checkout."""
import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("draft_instrument", ROOT.parent / "vision-draft-cards/instrument.py")
draft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draft)

COMMANDS = r"""
        if (cmd == "VPMODE" || cmd == "VPREAD" || cmd == "VPSCORE" || cmd == "VPSTATE" ||
            cmd == "VPDECOY" || cmd == "VPMOVE") {
            drain_pipe();
            if (any_decoding() || reading != -1) throw std::runtime_error("picture proof requires idle lanes");
            std::istringstream request(text);
            std::string name, ids, wire, extra;
            int number = 0;
            request >> extra;
            if (cmd == "VPMODE") {
                int fault = 0, resume = 0;
                if (!(request >> number >> fault >> resume) || request >> extra ||
                    number < 0 || number > fnx::MAXT || fault < 0 || fault > 3 || (number && fault) ||
                    resume < 0 || resume > 1) throw std::runtime_error("invalid picture proof mode");
                fnx::ds41::bulk_proof_width = number;
                fnx::ds41::bulk_proof_fault = fault;
                setenv("FNX_DS41_VISION_BULK", number ? "0" : "1", 1);
                setenv("FNX_DS41_VISION_RESUME_BULK", resume ? "1" : "0", 1);
            } else if (cmd == "VPREAD") {
                if (!(request >> number) || number < 0 || number > 2)
                    throw std::runtime_error("invalid picture proof read mode");
                std::getline(request >> std::ws, wire);
                auto r = parse_gen(wire, m.vocab, int(m.ple_image), false, wire.rfind("GENI ", 0) == 0);
                const bool stop = number == 1;
                const While<bool> text_windows(fnx::ds41::bulk_proof_text_windows, number == 2);
                r.hints.pair_prompt = number != 2;
                r.hints.go_on = [stop] { return !stop; };
                fnx::GenStats stats;
                bool stopped = false;
                try {
                    slots.at(0).sess->read(r.ids, stats, [&](int done, int) {
                        if (stop) throw Interrupted{done};
                    }, r.hints);
                } catch (const Interrupted&) { stopped = true; }
                if (stopped != stop) throw std::runtime_error("did not stop the first bulk chunk");
                say("VPREAD " + std::to_string(stats.reused) + " " + std::to_string(e.pos()) + " " +
                    std::to_string(e.read_to()) + " " + std::to_string(stats.prompt_ms));
                return true;
            } else if (cmd == "VPMOVE") {
                if (!(request >> ids) || request >> extra) throw std::runtime_error("invalid move prompt");
                e.use_lane(slots.at(0).lane);
                say(picture_bulk_proof::move(m, e, ids));
                return true;
            } else if (cmd == "VPDECOY") {
                std::getline(request >> std::ws, wire);
                bulk_proof_decoy = parse_gen(wire, m.vocab, int(m.ple_image), false, true);
                e.use_lane(slots.at(1).lane);
                e.set_images(bulk_proof_decoy.hints.images);
                fnx::ds41::bulk_proof_other_lane = e.lane();
            } else if (cmd == "VPSCORE") {
                if (!(request >> name >> number >> ids) || request >> extra)
                    throw std::runtime_error("invalid picture proof score");
                e.use_lane(slots.at(0).lane);
                say(picture_bulk_proof::score(m, e, name, ids, number));
                return true;
            } else {
                if (!(request >> name >> number) || request >> extra)
                    throw std::runtime_error("invalid picture proof state request");
                e.use_lane(slots.at(0).lane);
                e.bulk_proof_rows(number, picture_bulk_proof::path(name));
            }
            say(cmd + " OK");
            return true;
        }
"""

STATE = r"""
void Engine::bulk_proof_rows(int first, const std::string& path) const {
    if (read_to() || first < 0 || first >= pos_ || pos_ - first > 256)
        throw std::runtime_error("picture proof needs committed positions inside the window ring");
    std::ofstream window(path + ".win", std::ios::binary), compressed(path + ".cmp", std::ios::binary),
                  keys(path + ".key", std::ios::binary);
    const auto save = [](auto& file, const auto* device_row) {
        using Row = std::remove_cv_t<std::remove_pointer_t<decltype(device_row)>>;
        Row row;
        ck(cudaMemcpy(&row, device_row, sizeof row, cudaMemcpyDeviceToHost), "picture proof read stored row");
        file.write(reinterpret_cast<const char*>(&row), sizeof row);
    };
    int dev = 0;
    ck(cudaGetDevice(&dev), "picture proof get device");
    for (int l = 0; l < NL; ++l) {
        const auto owner = std::find_if(cb_.begin(), cb_.end(), [l](const CardBuf* b) { return b->active.window[l]; });
        if (owner == cb_.end()) throw std::runtime_error("picture proof has no window owner");
        const auto* card = *owner;
        ck(cudaSetDevice(card->dev), "picture proof read device");
        for (int pos = first; pos < pos_; ++pos) save(window, card->active.window[l] + pos % 256);
        if (!card->active.pages[l]) continue;
        const int ratio = card->runtime->plan.model.blocks[l].ratio;
        const auto& pages = lanes_[size_t(cur_)].pages;
        for (int pos = first; pos < pos_; ++pos) {
            if ((pos + 1) % ratio) continue;
            const size_t i = size_t(pos / ratio);
            const size_t address = packed_row(pages, ratio, i / 256) + i % 256;
            save(compressed, card->row_store[l] + address);
            save(keys, card->key_store[l] + address);
        }
    }
    ck(cudaSetDevice(dev), "picture proof restore device");
    window.close(), compressed.close(), keys.close();
    if (!window || !compressed || !keys) throw std::runtime_error("cannot save picture proof rows");
}

"""


def instrument(root):
    draft.instrument(root)
    replace = draft.replace
    # Keep the stock ADAPT=0 load plan to match the existing join8c proof.
    # Add only the four scratch slots and RAM backing needed by the moved arm.
    needle = "        r->cpu_tier=pool_load(*r,g,o.pack8);"
    replace(root, "src/ds41_engine_model.cu", needle, """        if (r->adapt.swaps) throw std::runtime_error("picture proof expects a fixed stock load plan");
        r->adapt = {4, 32, 0};
""" + needle)
    needle = "    if (r->adapt.swaps) adapt_load(*r);"
    replace(root, "src/ds41_engine_model.cu", needle, needle + """
    setenv("FNX_DS41_ADAPT", "1", 1);
    setenv("FNX_DS41_ADAPT_SWAPS", "4", 1);
    setenv("FNX_DS41_ADAPT_LEAD", "0", 1);""")
    replace(root, "src/ds41_tier.cu", "t.held = false;",
            "t.held = true;  // proof pins the stock placement until VPMOVE")
    shutil.copyfile(ROOT / "proof.hpp", root / "tools/picture_bulk_proof.hpp")
    replace(root, "tools/sfnx.cpp", '#include "card_vision_proof_score.hpp"\n',
            '#include "card_vision_proof_score.hpp"\n#include "picture_bulk_proof.hpp"\n')
    replace(root, "tools/sfnx.cpp", "    bool draft_proof_stop = false,", "    GenReq bulk_proof_decoy;\n    bool draft_proof_stop = false,")
    needle = '        if (cmd == "QUIT") { drain_pipe(); return false; }\n'
    replace(root, "tools/sfnx.cpp", needle, needle + COMMANDS)
    needle = '            s.read(r.ids, st, progress(i, r.seq, images), hints);\n'
    replace(root, "tools/sfnx.cpp", needle, needle + '''            if (images) std::fprintf(stderr, "PICTURE_BULK_PROMPT slot=%d ms=%.3f\\n", i, st.prompt_ms);
''')
    needle = 'inline bool vision_bulk()'
    replace(root, "src/ds41_vision.hpp", needle,
            'inline int bulk_proof_width = 0, bulk_proof_fault = 0, bulk_proof_other_lane = -1;\n'
            'inline bool bulk_proof_text_windows = false;\n' + needle)
    replace(root, "src/ds41_prefill.cu", "    const int width = rt.prompt_rows;",
            "    const int width = ds41::bulk_proof_text_windows ? MAXT : rt.prompt_rows;")
    needle = "    const size_t end = start + prompt_chunk(tokens.size() - start, picture ? MAXT : width);"
    replace(root, "src/ds41_vision.hpp", needle, '''    if (picture && bulk_proof_width)
        return vision_span_end(tokens, start, std::min(tokens.size(), start + size_t(bulk_proof_width)));
''' + needle)
    replace(root, "src/ds41_bulk.cu", "router_bias(chunk.picture)", "router_bias(chunk.picture && bulk_proof_fault != 1)")
    replace(root, "src/ds41_bulk.cu", "bl.engram >= 0 && !chunk.picture",
            "bl.engram >= 0 && (!chunk.picture || bulk_proof_fault == 2)")
    replace(root, "src/ds41_prefill.cu", "N, lanes_[size_t(cur_)].images)",
            "N, lanes_.at(size_t(ds41::bulk_proof_fault == 3 ? ds41::bulk_proof_other_lane : cur_)).images)")
    needle = "    r.go_on = bulk_go_on;"
    replace(root, "src/ds41_prefill.cu", needle, '''    if (picture && ds41::bulk_proof_fault == 2)
        r.engram = [&](int row0, int n, int table, float* ple) {
            const auto with_image_id = [&](int pos) {
                const int id = token(pos);
                return ds41::image_cell(id) ? ds41::IMAGE_ID : id;
            };
            ds41::engram_table(rt, m_.g, table, r.pos0 + row0, n, with_image_id, ple);
        };
''' + needle)
    needle = "        r.beside = beside;\n        return bulk_->read(r);"
    replace(root, "src/ds41_prefill.cu", needle, '''        int windows_beside = 0;
        if (picture && beside) r.beside = [&] {
            const bool worked = beside();
            windows_beside += int(worked);
            return worked;
        };
        else r.beside = beside;
        const int read = bulk_->read(r);
        if (picture) std::fprintf(stderr, "PICTURE_BULK_PROOF rows=%d beside=%d fault=%d\\n",
                                  read, windows_beside, ds41::bulk_proof_fault);
        return read;''')
    needle = "    std::vector<char> draft_proof_ring() const;"
    replace(root, "src/engine.hpp", needle, needle + "\n    void bulk_proof_rows(int first, const std::string& path) const;")
    needle = "struct Engine::LaneCopy {\n"
    replace(root, "src/ds41_prefill.cu", needle, STATE + needle)
    needle = '#include "engine_parts.hpp"\n'
    replace(root, "src/ds41_prefill.cu", needle, needle + "#include <type_traits>\n")


if __name__ == "__main__":
    instrument(Path(sys.argv[1]))
