"""Launch a single archived experiment in an already configured Isaac Lab environment."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
POSE = CONFIG / "poses"
TRAIN = ROOT / "training"
STAGES = json.loads((CONFIG / "stages.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--game", type=Path, required=True, help="BadmintonLab-Game checkout")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted PPO training checkpoint")
    parser.add_argument("--reference", type=Path, help="Official Mid_receive clip for course_8330")
    parser.add_argument("--evaluate", type=Path, help="Evaluate a self-play checkpoint, keeping --checkpoint as base")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--dry-run", action="store_true", help="Print arguments without starting Isaac Lab")
    args = parser.parse_args()
    stage = args.stage
    spec = STAGES[stage]
    folder = TRAIN / stage
    game, ck, out = (p.resolve() for p in (args.game, args.checkpoint, args.out))
    if args.evaluate and stage != "self_play":
        parser.error("--evaluate is for self_play only")
    if out.exists() or out.name == "night10175":
        parser.error("Choose a fresh output path (night10175 selects a different legacy schedule)")
    paths = [folder, TRAIN / "common", game / "source/badmintonlab_game", game / "scripts/rsl_rl"]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    entry = folder / "train_receive_stand.py"
    required = [ck, paths[2]]
    flags = ["--headless", "--device", "cuda:0"]
    if stage != "self_play":
        flags += ["--seed", spec["seed"], "--courts", spec["courts"],
                  "--updates", spec["updates"], "--output", out]
    if stage == "course_8330":
        if not args.reference:
            parser.error("course_8330 requires --reference")
        entry = folder / "train_receive20.py"
        required.append(args.reference.resolve())
        flags += ["--reference", required[-1], "--mixed-rally", "--official-serve-layout",
                  "--receive-spawn-radius", 2, "--receive-target-jitter", 2,
                  "--receive-prefer-long-flight", "--multi-feed", "--continuous-residual",
                  "--recovery-seconds", 2, "--continue-mixed", "--legacy-approach-clock",
                  "--upper-clip", 16, "--leg-clip", 8, "--player-cfg", TRAIN / "common/player_cfg.py",
                  "--reward-config", CONFIG / "course_8330/reward-config.json", "--resume", ck]
    elif stage == "course_1003":
        entry = folder / "train_cooperative_rally.py"
        paths.insert(1, TRAIN / "course_8330")
        flags += ["--source", CONFIG / "course_8330", "--checkpoint", ck, "--resume-optimizer",
                  "--over-net-reward", 5, "--foot-movement-weight", .3,
                  "--root-movement-weight", .3, "--reference-pose-weight", .2]
    elif stage == "self_play":
        entry = folder / "train.py"
        env.update(BASE=str(POSE), BASE_CONFIG=str(CONFIG / "multi_shot.json"), CK=str(ck), OUT=str(out))
        if args.evaluate:
            entry = ROOT / "evaluation/self_play.py"
            required.append(args.evaluate.resolve())
            number = args.evaluate.stem.removeprefix("model_")
            if not number.isdecimal():
                parser.error("Use model_<iteration>.pt for --evaluate")
            env.update(MODEL=str(required[-1]), NUM=number)
    else:
        flags += ["--evaluation-seed", 2063, "--low-pose", POSE / "v3.npz",
                  "--pose-json", POSE / "ready8330-gap23.json", "--move-stage",
                  "--sidestep-velocity", "--sidestep-profile", "staged-step",
                  "--staged-lift-height", .015, "--staged-lift-reentry",
                  "--resume-checkpoint", ck, "--resume-optimizer"]
    env["PYTHONPATH"] = os.pathsep.join([*map(str, paths), *filter(None, [env.get("PYTHONPATH")])])
    command = list(map(str, [sys.executable, "-u", entry, *flags]))
    print("Working directory", game)
    print("Checkpoint", ck, "Output", out)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    for path in [entry, *required]:
        if not path.exists():
            parser.error(f"Missing input {path}")
    if ck.stem != f"model_{spec['start']}":
        parser.error("Checkpoint name differs from the archived starting iteration in stages.json")
    if stage != "course_8330":  # The 8330 script creates its own directory exclusively.
        out.mkdir(parents=True)
    if stage in ("multi_shot", "self_play") and not args.evaluate:
        end = spec["updates"] + (spec["start"] if stage == "multi_shot" else 0)
        (out / "target_iteration.txt").write_text(str(end))
    subprocess.run(command, env=env, cwd=game, check=True)


if __name__ == "__main__":
    main()
