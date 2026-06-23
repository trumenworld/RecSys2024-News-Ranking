import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from fuxictr import autotuner


ROOT = Path(__file__).resolve().parents[1]


def load_expid(config_dir):
    model_config = Path(config_dir) / "model_config.yaml"
    with model_config.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    if not config:
        raise RuntimeError(f"No experiments found in {model_config}")
    return next(iter(config.keys()))


def resolve_tuner_config(name, fast):
    folder = "ablation_fast" if fast else "ablation"
    prefix = "DIN_demo_ablate_fast" if fast else "DIN_demo_ablate"
    path = ROOT / "config" / folder / f"{prefix}_{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown ablation config: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Run one demo ablation through run_expid.py."
    )
    parser.add_argument(
        "name",
        choices=["no_user_profile", "no_time", "id_history_only", "no_text_tags"],
        help="Ablation experiment name.",
    )
    parser.add_argument("--gpu", default="0", help="GPU id, or -1 for CPU.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the 5-epoch full ablation config instead of the 2-epoch fast config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the resolved run_expid.py command.",
    )
    args = parser.parse_args()

    tuner_config = resolve_tuner_config(args.name, fast=not args.full)
    config_dir = autotuner.enumerate_params(str(tuner_config))
    expid = load_expid(config_dir)

    command = [
        sys.executable,
        "run_expid.py",
        "--config",
        str(Path(config_dir).as_posix()),
        "--expid",
        expid,
        "--gpu",
        str(args.gpu),
    ]

    print(" ".join(command))
    if args.dry_run:
        return
    completed = subprocess.run(command, cwd=ROOT)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
