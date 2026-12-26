"""An opt-in GPU worker must use the engine card that reserved its memory."""

import pytest

from front.server import vision_env


def test_gpu_worker_uses_reserved_card():
    order = [5, 0, 4, 1, 6, 7, 2, 3]
    ids = [f"GPU-{i}" for i in order]
    cfg = {"vision": {"gpu": True}, "gpu": order, "gpu_uuids": True}
    env = {"CUDA_VISIBLE_DEVICES": ",".join(ids)}
    with pytest.raises(ValueError, match="VISION_RESERVE"):
        vision_env(cfg, env, deepseek=True)
    env["FNX_DS41_VISION_RESERVE_MIB"] = "2560"
    assert vision_env(cfg, env, deepseek=True)["CUDA_VISIBLE_DEVICES"] == ids[2]
    cfg["vision"]["cuda_device"] = order[2]
    assert vision_env(cfg, env, deepseek=True)["CUDA_VISIBLE_DEVICES"] == ids[2]
    cfg["vision"]["cuda_device"] = order[0]
    with pytest.raises(ValueError, match="logical card 2"):
        vision_env(cfg, env, deepseek=True)
