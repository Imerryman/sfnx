"""Check the portable eight-card profiles without executables or model weights."""

import json
import re
from pathlib import Path

import pytest

from front.server import check_config, read_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ("sfnx-ds41-8card-q2-vision", "qwen8-swe"))
def test_served_profile_loads(name, tmp_path):
    config = read_config(ROOT / "serve" / f"{name}.json")
    # Exercise the real CLI spellings and environment consumers. check_config
    # validates the JSON keys and stage args, but cannot validate engine switches.
    cli = (ROOT / "tools/sfnx.cpp").read_text()
    switches = set(re.findall(r'\bk == "(--[\w-]+)"', cli))
    assert {arg for arg in config["args"] if arg.startswith("--")} <= switches

    sources = [
        path
        for directory in ("src", "tools", "front")
        for path in (ROOT / directory).rglob("*")
        if path.suffix in {".cpp", ".cu", ".cuh", ".hpp", ".h", ".py"}
        and path != Path(__file__).resolve()
    ]
    # CUDA_MODULE_LOADING is consumed by CUDA itself.
    known_env = {"CUDA_MODULE_LOADING"}
    for path in sources:
        known_env.update(re.findall(r"""["'](FNX_[A-Z0-9_]+)["']""", path.read_text()))
    assert set(config["env"]) | set(config.get("stage", {}).get("env", {})) <= known_env

    (tmp_path / "data").mkdir()
    (tmp_path / config["tokenizer"]).symlink_to(ROOT / config["tokenizer"], target_is_directory=True)
    paths = [config["exe"]]
    paths.extend(config.get("vision", {}).get(key) for key in ("exe", "cpu_exe", "mmproj", "model"))
    paths.append(config.get("stage", {}).get("exe"))
    for flag in ("--native", "--draft-vocab"):
        if flag in config["args"]:
            paths.append(config["args"][config["args"].index(flag) + 1])
    for name in set(paths) - {None}:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    if "--mtp" in config["args"]:
        (tmp_path / config["args"][config["args"].index("--mtp") + 1]).mkdir(parents=True)
    config["cwd"] = str(tmp_path)
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(config))
    check_config(profile)
