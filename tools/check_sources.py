"""Check the archived launch paths without importing the simulator."""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    for p in ROOT.rglob("*.py"):
        compile(p.read_text(encoding="utf8"), str(p), "exec")
    for p in ROOT.rglob("*.json"):
        json.loads(p.read_text(encoding="utf8"))
    for p in ROOT.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if not link.startswith(("https://", "#")):
                assert (p.parent / link.split("#")[0]).exists(), (p, link)
    stages = json.loads((ROOT / "configs/stages.json").read_text())
    entries = {"course_8330": "train_receive20.py", "course_1003": "train_cooperative_rally.py",
               "self_play": "train.py"}
    for stage, spec in stages.items():
        folder = ROOT / "training" / stage
        source = (folder / entries.get(stage, "train_receive_stand.py")).read_text(encoding="utf8")
        options = {n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant)
                   and isinstance(n.value, str) and n.value.startswith("--")}
        options.update(("--device", "--headless"))
        for extra in ([[], ["--evaluate", "model_100.pt"]] if stage == "self_play" else [[]]):
            args = [sys.executable, "-X", "utf8", "tools/run_stage.py", stage,
                    "--checkpoint", f"model_{spec['start']}.pt", "--game", "game",
                    "--reference", "motion.npz", "--out", "dry-run-output", "--dry-run", *extra]
            result = subprocess.check_output(args, cwd=ROOT, encoding="utf8")
            unknown = set(re.findall(r" --[a-z0-9-]+", result.splitlines()[-1]))
            unknown = {s.strip() for s in unknown} - options
            assert not unknown, (stage, unknown)
            print(stage, "eval" if extra else "train", "OK")


if __name__ == "__main__":
    main()
