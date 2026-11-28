"""Assemble and upload Qwen VLM + pi0 + PaliGemma tokenizer weights to one public HF repo.

Matches the Reality Check offline `/weights` contract (contestants/SUBMIT.md):
  <repo_root>/
    README.md                 # model card + Gemma & Qwen license notices
    qwen/                     # Qwen2.5-VL-3B-Instruct (or fine-tuned planner)
    pi0/                      # lerobot/pi0_base (or fine-tuned pi0 checkpoint)
    paligemma_tokenizer/      # google/paligemma-3b-pt-224 tokenizer + Gemma LICENSE/NOTICE

Usage:
    python3 training-ideas/scripts/package_weights_hf.py \
        --repo-id Sahana16/rc-qwen-pi0-weights \
        --out-dir /vol/weights_bundle
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

MODEL_CARD = """---
license: gemma
tags:
  - robotics
  - lerobot
  - pi0
  - qwen2.5-vl
  - reality-check-hackathon
---

# Reality Check Dual-System Weights (Qwen2.5-VL + pi0)

Combined offline weights bundle for the Reality Check Hackathon (`RC_WEIGHTS_DIR=/weights`):

- `qwen/`: `{planner_source}` (Apache-2.0)
- `pi0/`: `{actor_source}` (derived from PaliGemma / Gemma)
- `paligemma_tokenizer/`: tokenizer and license/notice files from `{tokenizer_source}`

## License and Use Restrictions

The `pi0/` and `paligemma_tokenizer/` components incorporate Gemma / PaliGemma weights and
tokenizer assets governed by the Gemma Terms of Use (see `paligemma_tokenizer/LICENSE` and
`paligemma_tokenizer/NOTICE` where provided, and https://ai.google.dev/gemma/terms).
Gemma is provided under and subject to the Gemma Terms of Use found at
https://ai.google.dev/gemma/terms, including the Gemma Prohibited Use Policy.
"""

PALIGEMMA_ALLOW_PATTERNS = [
    "*tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "spiece.model",
    "vocab.*",
    "merges.txt",
    "LICENSE*",
    "NOTICE*",
    "README.md",
]

WEIGHT_IGNORE_PATTERNS = [
    "*.msgpack",
    "*.h5",
    "*.ot",
    ".cache/*",
    "*.zip",
    "*.tar*",
]


def _copy_or_download(
    source: str,
    dest: Path,
    *,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    token: str | None = None,
) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    src_path = Path(source)
    if src_path.is_dir():
        shutil.copytree(src_path, dest, dirs_exist_ok=True)
        return

    snapshot_download(
        repo_id=source,
        local_dir=str(dest),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        token=token,
    )


def _patch_pi0_preprocessor_offline(pi0_dir: Path, tokenizer_rel: str = "/weights/paligemma_tokenizer") -> bool:
    """Update tokenizer_name in policy_preprocessor.json so offline /weights loading needs no network."""
    prep_path = pi0_dir / "policy_preprocessor.json"
    if not prep_path.is_file():
        return False
    data = json.loads(prep_path.read_text(encoding="utf-8"))
    changed = False
    for step in data.get("steps", []):
        cfg = step.get("config") or {}
        if "tokenizer_name" in cfg:
            cfg["tokenizer_name"] = tokenizer_rel
            changed = True
    if changed:
        prep_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changed


def _strip_cache_dirs(root: Path) -> None:
    for cache_dir in list(root.rglob(".cache")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)


def package_and_upload(
    *,
    repo_id: str,
    out_dir: Path,
    planner_source: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    actor_source: str = "lerobot/pi0_base",
    tokenizer_source: str = "google/paligemma-3b-pt-224",
    upload: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    hf_token = token or os.environ.get("HF_TOKEN")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _copy_or_download(
        planner_source,
        out_dir / "qwen",
        ignore_patterns=WEIGHT_IGNORE_PATTERNS,
        token=hf_token,
    )
    _copy_or_download(
        actor_source,
        out_dir / "pi0",
        ignore_patterns=WEIGHT_IGNORE_PATTERNS,
        token=hf_token,
    )
    _copy_or_download(
        tokenizer_source,
        out_dir / "paligemma_tokenizer",
        allow_patterns=PALIGEMMA_ALLOW_PATTERNS,
        ignore_patterns=WEIGHT_IGNORE_PATTERNS,
        token=hf_token,
    )

    patched = _patch_pi0_preprocessor_offline(out_dir / "pi0")
    _strip_cache_dirs(out_dir)

    # Copy any LICENSE/NOTICE files to the repo root as well for visibility.
    for fname in ("LICENSE", "LICENSE.txt", "NOTICE", "NOTICE.txt"):
        src_lic = out_dir / "paligemma_tokenizer" / fname
        if src_lic.is_file():
            shutil.copy2(src_lic, out_dir / f"GEMMA_{fname}")

    (out_dir / "README.md").write_text(
        MODEL_CARD.format(
            planner_source=planner_source,
            actor_source=actor_source,
            tokenizer_source=tokenizer_source,
        ),
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "out_dir": str(out_dir),
        "repo_id": repo_id,
        "patched_preprocessor": patched,
        "subfolders": sorted(p.name for p in out_dir.iterdir()),
    }

    if upload:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(out_dir),
        )
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        result["repo_url"] = f"https://huggingface.co/{repo_id}"
        result["commit_sha"] = info.sha

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="Sahana16/rc-qwen-pi0-weights")
    parser.add_argument("--out-dir", type=Path, default=Path("/vol/weights_bundle"))
    parser.add_argument("--planner-source", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--actor-source", default="lerobot/pi0_base")
    parser.add_argument("--tokenizer-source", default="google/paligemma-3b-pt-224")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args()

    res = package_and_upload(
        repo_id=args.repo_id,
        out_dir=args.out_dir,
        planner_source=args.planner_source,
        actor_source=args.actor_source,
        tokenizer_source=args.tokenizer_source,
        upload=not args.no_upload,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
