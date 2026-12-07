#!/usr/bin/env python3
"""Build and verify the local Splash 1.7.7-frontier assembly for AtomicChat Qwen4-35B-A3B-Uncensored-MLX-AD-4bit + RadixArk DFlash2."""
from __future__ import annotations

import json
from pathlib import Path
import sys

LAB = Path("~/Models/real-agent-lab")
SPLASH_DIR = LAB / "runtime/splash-1.7.7-frontier"
sys.path.insert(0, str(SPLASH_DIR))

from install import assembly, local, models  # type: ignore

TARGET_DIR = LAB / "candidates/qwen4-atomic-mlx-ad-4bit"
DRAFT_DIR = LAB / "candidates/qwen4-radixark-dflash2"
MODELS_ROOT = LAB / "splash-models"
SELECTION_NAME = "qwen4-35b-a3b-uncensored-mlx-ad-4bit"

TARGET_REV = "eb5bbd49cd6fdd1474395e621c7ef3856ee22d3d"
DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"


def build_qwen4_assembly() -> Path:
    prepared_link = local.prepare_local_model(
        TARGET_DIR,
        draft=DRAFT_DIR,
        models_dir=MODELS_ROOT,
    )
    resolved = prepared_link.resolve()
    record = assembly.verify(resolved, full=True)
    if record.get("vision_format") != "safetensors":
        raise RuntimeError(
            f"Expected vision_format='safetensors', got {record.get('vision_format')!r} "
            f"(note={record.get('vision_unavailable')!r})"
        )
    if record.get("family") != "Qwen4-35B-A3B":
        raise RuntimeError(f"Unexpected family: {record.get('family')!r}")

    with models.installation_lock(MODELS_ROOT):
        sel_dir = MODELS_ROOT / ".selections"
        sel_dir.mkdir(parents=True, exist_ok=True)
        selection = sel_dir / SELECTION_NAME
        tmp = selection.with_name(selection.name + ".tmp")
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        tmp.symlink_to(resolved)
        tmp.replace(selection)

    receipt = {
        "resolved_assembly": str(resolved),
        "selection_link": str(MODELS_ROOT / ".selections" / SELECTION_NAME),
        "family": record["family"],
        "target_format": record["target_format"],
        "vision_format": record["vision_format"],
        "quantizable_weights": record.get("quantizable_weights"),
        "reasoning": record.get("reasoning"),
        "target_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit",
        "target_revision": TARGET_REV,
        "draft_repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "draft_revision": DRAFT_REV,
        "file_count": len(record["files"]),
    }
    print(json.dumps(receipt, indent=2))
    return resolved


if __name__ == "__main__":
    build_qwen4_assembly()
