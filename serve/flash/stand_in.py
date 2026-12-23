"""A small model with Flash's layout and random weights, to rehearse the kits where the real one does not fit: every block, tensor, type and
key of data/flash-layout, the real tokenizer and 512 experts, with narrow layers. It writes nonsense at full length.

    python3 serve/flash/stand_in.py GGUF_PY_DIR TEMPLATE.jinja OUT_DIR        (needs numpy; GGUF_PY_DIR is llama.cpp's gguf-py)"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

R = Path(__file__).resolve().parents[2]
TOK = R / "data/tokenizer-nano"   # Flash's tokens, merges and special ids are Nano's
SIZE = {5632: 64, 11264: 128, 22528: 256, 7168: 128, 1536: 32, 8192: 64, 1024: 128, 256: 16, 128: 16, 40: 2, 120: 6,
        2560: 128, 5120: 256, 15360: 768, 7680: 384, 28160: 1408}   # of a real dimension; the others (3, 4, 512 experts, the vocabulary) stay
# the indexer keeps its 8 heads and 2,048 positions: with 2 heads many positions score exactly 0, and which of them are kept depends on where they lie
KEYS = {"attention.head_count": 4, "attention.key_length": 16, "attention.value_length": 16, "attention.indexer.key_length": 16, "embedding_length": 64,
        "moe_latent_size": 32, "ssm.group_count": 2, "ssm.inner_size": 128, "ssm.time_step_rank": 2}
Q = gguf.GGMLQuantizationType


def data(rng, name, ne):
    """values that keep the numbers finite: norms of one, a decay below zero, streams that mix a little"""
    shape, part = tuple(reversed(ne)), name.split(".", 2)[-1]
    if "norm" in part and part.endswith("weight"): return np.ones(shape, np.float32)
    if part.endswith("norm.bias") or part == "ssm_dt.bias": return np.zeros(shape, np.float32)
    if part == "ssm_a.weight": return -rng.uniform(0.01, 0.3, shape).astype(np.float32)
    if part in ("hc_attn_mix.weight", "hc_ffn_mix.weight"): return (0.9 * np.eye(3) + 0.03 * rng.standard_normal((3, 3))).astype(np.float32)
    if part.startswith("hc_"): return np.full(shape, 0.4, np.float32)
    if part == "exp_probs_b.bias": return rng.standard_normal(shape).astype(np.float32)   # some experts are picked more than others
    return (rng.standard_normal(shape) / np.sqrt(ne[0])).astype(np.float32)


def write(layout, out, template, seed):
    rng, w = np.random.default_rng(seed), gguf.GGUFWriter(str(out), "nemochonk")
    for line in layout.read_text().splitlines():
        kind, name, *f = line.split(" ")
        if kind == "kv" and name.startswith("nemochonk."):
            key = name.removeprefix("nemochonk.")
            if f[0] == "ints": w.add_array(name, [SIZE.get(int(v), int(v)) for v in f[1:]])
            elif key == "expert_weights_norm": w.add_bool(name, f[1] == "1")   # a bool in the file, a number in the layout's text
            elif f[0] == "int": w.add_uint32(name, KEYS.get(key, int(f[1])))
            elif f[0] == "float": w.add_float32(name, float(f[1]))
            else: w.add_string(name, f[1])
        elif kind == "t":
            t = Q[f[0]]
            ne = [SIZE.get(int(d), int(d)) for d in f[1:]]
            while len(ne) > 1 and ne[-1] == 1: ne.pop()
            if t == Q.MXFP4:   # a block: an exponent, then 32 values of 4 bits
                b = rng.integers(0, 256, (*reversed(ne[1:]), ne[0] // 32, 17), dtype=np.uint8)
                b[..., 0] = 123 if ne[0] < 100 else 122
                w.add_tensor(name, b.reshape(*reversed(ne[1:]), -1), raw_dtype=t)
            else:
                x = data(rng, name, ne)
                w.add_tensor(name, x if t == Q.F32 else gguf.quants.quantize(x, t), raw_dtype=t)
    vocab = json.loads((TOK / "vocab.json").read_text())
    tokens = [None] * len(vocab)
    for t, i in vocab.items(): tokens[i] = t
    w.add_name("NemoChonk-Flash stand-in"), w.add_tokenizer_model("gpt2"), w.add_tokenizer_pre("tekken-num3"), w.add_token_list(tokens)
    w.add_token_merges([m for m in (TOK / "merges.txt").read_text().split("\n") if m and not m.startswith("#version")])
    w.add_token_types(json.loads((TOK / "token_type.json").read_text()))
    w.add_bos_token_id(1), w.add_eos_token_id(2), w.add_unk_token_id(0), w.add_pad_token_id(11), w.add_add_bos_token(True), w.add_add_eos_token(False)
    w.add_chat_template(template)
    w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
    print(out, out.stat().st_size // 10**6, "MB")


if __name__ == "__main__":
    out, template = Path(sys.argv[3]), Path(sys.argv[2]).read_text()
    out.mkdir(parents=True, exist_ok=True)
    write(R / "data/flash-layout/ggml-org-MXFP4.txt", out / "stand-in.gguf", template, 1)
    write(R / "data/flash-layout/ggml-org-mtp-MXFP4.txt", out / "mtp-stand-in.gguf", template, 2)
