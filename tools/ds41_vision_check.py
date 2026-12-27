"""Compare the pinned mtmd worker with DeepSeek's isolated CPU vision tower."""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image, ImageDraw

MODEL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/"
MMPROJ = "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/d84dcdef7b153330554f89c54070152486b12b8f/mmproj-F16.gguf"
WIDTH = 5120


def acquire(url, path, size=None):
    if path.is_file() and (size is None or path.stat().st_size == size):
        return
    partial = path.with_suffix(path.suffix + ".partial")
    with urlopen(url, timeout=120) as response, partial.open("wb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
    if size is not None and partial.stat().st_size != size:
        raise RuntimeError(f"wrong download size for {path.name}")
    partial.replace(path)


def read_range(url, start, size):
    end = start + size - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=120) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
            raise RuntimeError(f"range not honored for {url}: {start}–{end}")
        data = response.read(size + 1)
    if len(data) != size:
        raise RuntimeError(f"short range from {url}: {start}–{end}")
    return data


def vision_state(directory):
    path = directory / "vision-only.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    index = json.loads((directory / "model.safetensors.index.json").read_bytes())["weight_map"]
    shards = {}
    for name, shard in index.items():
        if name.startswith(("vision.", "aligner.")) or name in ("image_start", "image_end", "image_newline"):
            shards.setdefault(shard, set()).add(name)
    state = {}
    for shard, names in sorted(shards.items()):
        url = MODEL + shard
        size = struct.unpack("<Q", read_range(url, 0, 8))[0]
        if not 0 < size <= 16 * 1024 * 1024:
            raise RuntimeError(f"invalid safetensors header size for {shard}")
        header = json.loads(read_range(url, 8, size))
        groups = []
        for name in sorted(names, key=lambda key: header[key]["data_offsets"][0]):
            spec = header[name]
            start, end = spec["data_offsets"]
            if spec["dtype"] != "BF16" or not 0 <= start < end:
                raise RuntimeError(f"invalid vision tensor {name}")
            if groups and groups[-1][-1][2] == start:
                groups[-1].append((name, start, end))
            else:
                groups.append([(name, start, end)])
        for group in groups:
            start, end = group[0][1], group[-1][2]
            data = bytearray(read_range(url, 8 + size + start, end - start))
            for name, first, last in group:
                raw = memoryview(data)[first - start : last - start]
                state[name] = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(header[name]["shape"]).clone()
        print(f"reference weights: {shard}, {len(names)} tensors", flush=True)
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)
    return state


def fixtures(directory):
    def pattern(width, height):
        yy, xx = np.ogrid[:height, :width]
        palette = np.broadcast_arrays((xx * 3) % 255, (yy * 2) % 255, (xx + yy) % 255)
        return Image.fromarray(np.stack(palette, axis=-1).astype(np.uint8))

    screenshot = Image.new("RGB", (1920, 1080), "#202a36")
    draw = ImageDraw.Draw(screenshot)
    draw.rectangle((60, 50, 1860, 1030), fill="#161c24", outline="#6d7e91", width=2)
    for y in range(88, 1000, 17):
        draw.text((100 + (y % 5) * 18, y), f"{y // 17:02d}    const image = canvas.load(source);", fill="#a6ddbf")
    plan = Image.new("RGB", (3000, 2000), "#fcfaf0")
    draw = ImageDraw.Draw(plan)
    for y in range(180, 1750, 380):
        for x in range(180, 2700, 510):
            draw.rectangle((x, y, x + 480, y + 350), outline="#1e3045", width=5)
            draw.text((x + 15, y + 20), f"ROOM {x // 5} / 12.75 m", fill="#1e3045")
    flat = Image.new("RGB", (630, 476), "white")
    ImageDraw.Draw(flat).rectangle((27, 92, 245, 302), fill="#a21910")
    pair = Image.new("RGB", (1700, 730), "white")
    pair.paste(screenshot.resize((850, 478)), (0, 0))
    pair.paste(plan.resize((850, 567)), (850, 0))
    for name, image in (
        ("tiny", pattern(19, 15)),
        ("odd", pattern(803, 613)),
        ("tall", pattern(31, 2700)),
        ("wide", pattern(2700, 31)),
        ("screenshot", screenshot),
        ("flat", flat),
        ("plan", plan),
        ("side-by-side", pair),
    ):
        path = directory / f"{name}.png"
        image.save(path)
        yield path


def canvas(patches, h, w):
    return patches.reshape(h, w, 3, 14, 14).permute(2, 0, 3, 1, 4).reshape(3, h * 14, w * 14)


def worker_file_checks(process, directory):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    def encode(source, target):
        process.stdin.write(f"ENC {source} {target}\n")
        process.stdin.flush()
        return process.stdout.readline().strip()

    bomb = directory / "oversized.png"
    bomb.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16384, 16384, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")
    )
    target = directory / "oversized.sve"
    target.unlink(missing_ok=True)
    assert encode(bomb.name, target.name) == "ERR image dimensions exceed the decode limit"
    assert not target.exists()

    blocked = directory / "blocked.sve"
    blocked.mkdir(exist_ok=True)
    assert encode("tiny.png", blocked.name).startswith("ERR cannot rename ")
    assert blocked.is_dir() and not list(directory.glob(f"{blocked.name}.tmp.*"))


def worker_extreme_fit(worker, mmproj, directory, threads):
    # A small row budget makes the fitted short edge round to zero in both orientations.
    files = []
    for width, height in ((1, 50000), (50000, 1)):
        source = directory / f"fit-{width}x{height}.png"
        Image.new("RGB", (width, height), (255, 0, 0)).save(source)
        files.append((source, source.with_suffix(".sve")))
    wire = "".join(f"ENC {source.name} {out.name}\n" for source, out in files) + "QUIT\n"
    run = subprocess.run(
        [str(worker), "--mmproj", mmproj.name, "--threads", str(threads), "--max-tokens", "32",
         "--trace-pixels", "--flash-attn", "on"],
        cwd=directory, input=wire, stdout=subprocess.PIPE, text=True, timeout=90, check=True,
    )
    ready, *replies = run.stdout.splitlines()
    assert ready == f"READY {WIDTH}" and len(replies) == len(files), run.stdout
    for (source, out), reply in zip(files, replies):
        assert reply.startswith("OK "), (source.name, reply)
        rows = int(reply.split()[1])
        assert 4 <= rows <= 32 and out.stat().st_size == 20 + 4 * rows * WIDTH, source.name
        with out.with_suffix(".sve.pixels").open("rb") as pixels:
            w, h = struct.unpack("<ii", pixels.read(8))
            rgb = np.fromfile(pixels, "<f4").reshape(3, h, w)
        # Gray padding alone also fits the grid. Check that a red line survived the resize.
        assert np.any((rgb[0] > 0.9) & (rgb[1] < -0.9) & (rgb[2] < -0.9)), source.name
        print(f"{source.name}: one-pixel fit, {rows} rows", flush=True)


def compare(process, path, args, tower, aligner, state, reference=None):
    from image_processor import load_image  # imported from the pinned reference checkout

    output = path.with_suffix(".sve")
    process.stdin.write(f"ENC {path.name} {output.name}\n")
    process.stdin.flush()
    reply = process.stdout.readline().split()
    if not reply or reply[0] != "OK":
        raise RuntimeError(f"{path.name}: worker returned {reply}")
    patches, h, w, llm_h, llm_w = load_image({"data": path.read_bytes()}, args)
    n = llm_h * (llm_w + 1) + 2
    with output.with_suffix(".sve.pixels").open("rb") as source:
        nx, ny = struct.unpack("<ii", source.read(8))
        pixels = torch.from_numpy(np.fromfile(source, "<f4").reshape(3, ny, nx))
    if (nx, ny) != (w * 14, h * 14):
        raise AssertionError(f"{path.name}: worker canvas {nx}×{ny}, reference {w*14}×{h*14}")
    delta = (pixels.to(torch.bfloat16).float() - canvas(patches, h, w).float()).abs()
    pixel_mean, pixel_max = delta.mean().item(), delta.max().item()
    print(f"{path.name}: canvas {nx}×{ny}, {n} rows, pixel error mean {pixel_mean:.6f}, max {pixel_max:.6f}", flush=True)
    # One RGB sample step is 2/255 after normalization. Compare mean as well as peak.
    assert pixel_mean <= 0.003 and pixel_max <= 0.025, path.name

    # Feed identical FP32 pixels to both towers to isolate encoder differences.
    pixel_hash = hashlib.sha256(pixels.numpy().tobytes()).digest()
    if reference is None:
        worker_patches = pixels.reshape(3, h, 14, w, 14).permute(1, 3, 0, 2, 4).reshape(h * w, 3, 14, 14)
        with torch.inference_mode():
            vision = aligner(tower(worker_patches, h, w), h, w).reshape(llm_h, llm_w, WIDTH)
        newline = state["image_newline"].float().expand(llm_h, 1, WIDTH)
        expected = torch.cat(
            (state["image_start"].float()[None], torch.cat((vision, newline), dim=1).reshape(-1, WIDTH),
             state["image_end"].float()[None])
        )
    else:
        previous_hash, expected = reference
        assert pixel_hash == previous_hash, f"{path.name}: attention flag changed preprocessing"
    with output.open("rb") as source:
        assert struct.unpack("<5i", source.read(20)) == (0x31455653, n, n, 1, WIDTH), path.name
        actual = torch.from_numpy(np.fromfile(source, "<f4").reshape(n, WIDTH))
    assert reply[1:4] == [str(n), str(n), "1"], path.name
    if args.export_oracle and reference is None:
        oracle = path.with_suffix(".official.sve")
        with oracle.open("wb") as file:
            file.write(struct.pack("<5i", 0x31455653, n, n, 1, WIDTH))
            file.write(expected.numpy().astype("<f4").tobytes())
        oracle.with_suffix(".markers").write_text("\n".join(map(str, [0, *range(llm_w + 1, n - 1, llm_w + 1), n - 1])) + "\n")
    markers = [0, *range(llm_w + 1, n - 1, llm_w + 1), n - 1]
    assert torch.equal(expected[markers], actual[markers]), path.name
    relative = (actual - expected).norm(dim=1) / expected.norm(dim=1).clamp_min(1e-6)
    mean, worst = relative.mean().item(), relative.max().item()
    print(f"{path.name}: projected rows relative L2 mean {mean:.6f}, max {worst:.6f}", flush=True)
    assert mean <= 0.025 and worst <= 0.08, path.name
    return pixel_hash, expected


def compare_crop_pair(worker, mmproj, directory, threads):
    inputs = [directory / f"crop-{i}.png" for i in range(2)]
    for i, path in enumerate(inputs):
        image = Image.new("RGB", (504, 420), ("#f2d79f", "#13283f")[i])
        ImageDraw.Draw(image).rectangle((35 + 60 * i, 15, 135 + 60 * i, 90), fill="#e13389")
        image.save(path)

    command = [str(worker), "--mmproj", str(mmproj), "--threads", str(threads),
               "--batch-crops", "--flash-attn", "off"]
    wire = ("ENC crop-0.png single-0.sve\nENC crop-1.png single-1.sve\n"
            "PAIR crop-0.png pair-0.sve crop-1.png pair-1.sve\n"
            "PAIR crop-0.png wrong-0.sve screenshot.png wrong-1.sve\nQUIT\n")
    result = subprocess.run(command, cwd=directory, input=wire, text=True, stdout=subprocess.PIPE, timeout=240, check=True)
    ready, single0, single1, pair, rejected = result.stdout.splitlines()
    assert ready == f"READY {WIDTH}" and rejected == "SKIP incompatible crops", result.stdout
    counts = single0.split()[1], single1.split()[1]
    assert pair.split()[:3] == ["PAIR_OK", *counts], result.stdout
    for i, count in enumerate(map(int, counts)):
        single = np.fromfile(directory / f"single-{i}.sve", "<f4", offset=20).reshape(count, WIDTH)
        batched = np.fromfile(directory / f"pair-{i}.sve", "<f4", offset=20).reshape(count, WIDTH)
        relative = np.linalg.norm(single - batched, axis=1) / np.maximum(np.linalg.norm(single, axis=1), 1e-6)
        assert relative.mean() <= .025 and relative.max() <= .08, i
        assert np.array_equal(single[[0, -1]], batched[[0, -1]])
    print("PASS two same-grid crops and full-size crop refusal", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-fp32", action="store_true", help="also compare query-blocked attention on odd and full-size inputs")
    parser.add_argument("--export-oracle", action="store_true")
    options = parser.parse_args()
    directory = options.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("vision.py", "image_processor.py"):
        acquire(MODEL + "inference/" + name, directory / name)
    for name in ("config.json", "model.safetensors.index.json"):
        acquire(MODEL + name, directory / name)
    mmproj = directory / "mmproj-F16.gguf"
    acquire(MMPROJ, mmproj, 971004064)
    worker_extreme_fit(options.worker.resolve(), mmproj, directory, options.threads)
    sys.path.insert(0, str(directory))
    from vision import Aligner, ViT  # imported from the pinned reference checkout

    from types import SimpleNamespace

    config = json.loads((directory / "config.json").read_bytes())
    v = config["vision_config"]
    args = SimpleNamespace(
        export_oracle=options.export_oracle,
        dim=config["text_config"]["hidden_size"], vision_patch_size=v["patch_size"],
        vision_min_pixels=v["min_pixels"], vision_max_wh_ratio=v["max_wh_ratio"],
        vision_downsample_ratio=v["downsample_ratio"], vision_max_n_token=v["max_image_tokens"],
        vision_dim=v["hidden_size"], vision_n_heads=v["num_attention_heads"],
        vision_inter_dim=v["intermediate_size"], vision_n_layers=v["num_hidden_layers"],
        vision_rope_theta=v["rope_theta"],
    )
    torch.set_num_threads(options.threads)
    state = vision_state(directory)
    tower, aligner = ViT(args).eval(), Aligner(args).eval()
    tower.load_state_dict({key.removeprefix("vision."): value for key, value in state.items() if key.startswith("vision.")})
    aligner.load_state_dict(
        {key.removeprefix("aligner."): value for key, value in state.items() if key.startswith("aligner.")}
    )
    images = list(fixtures(directory))
    modes = ("on", "off") if options.check_fp32 else ("on",)
    fp32_fixtures = {"odd", "flat", "screenshot", "plan"}
    references = {}
    for mode in modes:
        print(f"flash attention {mode}", flush=True)
        with subprocess.Popen(
            [str(options.worker.resolve()), "--mmproj", mmproj.name, "--threads", str(options.threads),
             "--trace-pixels", "--flash-attn", mode, *(["--fused-attention"] if mode == "off" else [])],
            cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ) as process:
            try:
                assert process.stdout.readline().split() == ["READY", str(WIDTH)], "worker did not start"
                for path in images:
                    if mode == "on" or path.stem in fp32_fixtures:
                        reference = compare(process, path, args, tower, aligner, state, references.pop(path, None))
                        if mode == "on" and options.check_fp32 and path.stem in fp32_fixtures:
                            references[path] = reference
                if mode == "on":
                    worker_file_checks(process, directory)
                process.stdin.write("QUIT\n")
                process.stdin.flush()
                assert process.wait(timeout=10) == 0
            finally:
                if process.poll() is None:
                    process.kill()
    if options.check_fp32:
        compare_crop_pair(options.worker.resolve(), mmproj, directory, options.threads)


if __name__ == "__main__":
    main()
