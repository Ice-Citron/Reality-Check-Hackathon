"""Assemble a submission-ready Reality Check policy directory from starter/ + training-ideas/.

Copies:
  - reality-check-practice/starter/{rc_sdk,scripts}
  - training-ideas/submission/{manifest.json,policy/}
  - training-ideas/{configs,inference}

Usage:
    python3 training-ideas/scripts/build_submission_repo.py --out-dir /tmp/rc-submission
    python3 /tmp/rc-submission/scripts/selftest.py --weights /path/to/weights_bundle
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TRAINING_IDEAS = REPO_ROOT / "training-ideas"
STARTER = REPO_ROOT / "reality-check-practice" / "starter"


def build_submission_dir(out_dir: Path) -> Path:
    out_dir = out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Starter scaffolding (rc_sdk + selftest + sample_obs)
    shutil.copytree(STARTER / "rc_sdk", out_dir / "rc_sdk")
    shutil.copytree(STARTER / "scripts", out_dir / "scripts")

    # Submission wrapper + manifest + pipeline code
    shutil.copy2(TRAINING_IDEAS / "submission" / "manifest.json", out_dir / "manifest.json")
    shutil.copytree(TRAINING_IDEAS / "submission" / "policy", out_dir / "policy")
    shutil.copytree(TRAINING_IDEAS / "configs", out_dir / "configs")
    shutil.copytree(
        TRAINING_IDEAS / "inference",
        out_dir / "inference",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = build_submission_dir(args.out_dir)
    print(f"Submission directory assembled at: {out}")


if __name__ == "__main__":
    main()
