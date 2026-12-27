"""Verify PPO files and run synthetic observations through each actor on CPU."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "checkpoints"


def main():
    torch.set_num_threads(1)
    manifest = json.loads((FILES / "manifest.json").read_text())
    stages = json.loads((ROOT / "configs/stages.json").read_text())
    for name, stage in stages.items():
        start = stage["start"]
        end = stage["updates"] + (0 if name == "self_play" else start)
        for step in (start, end):
            file = f"model_{step}.pt"
            spec = manifest[file]
            path = FILES / file
            assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"], file
            data = torch.load(path, map_location="cpu", weights_only=True)
            assert data["iter"] == step and data["optimizer_state_dict"]["state"]
            w = data["model_state_dict"]
            mean = w["actor_obs_normalizer._mean"].reshape(1, -1)
            std = w["actor_obs_normalizer._std"].reshape(1, -1)
            assert mean.shape == std.shape == (1, spec["obs"])
            x = (torch.cat((mean, mean + std)) - mean) / (std + 1e-2)
            layers = sorted(int(k.split(".")[1]) for k in w
                            if k.startswith("actor.") and k.endswith(".weight"))
            for i in layers:
                x = F.linear(x, w[f"actor.{i}.weight"], w[f"actor.{i}.bias"])
                if i != layers[-1]:
                    x = F.elu(x)
            assert x.shape == (2, spec["actions"]) and spec["actions"] == 23
            assert torch.isfinite(x).all(), file
            print(name, file, spec["obs"], "->", x.size(1), "OK")


if __name__ == "__main__":
    main()
