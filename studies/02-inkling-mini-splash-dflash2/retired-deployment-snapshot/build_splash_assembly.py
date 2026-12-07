#!/usr/bin/env python3
"""Build a verified Splash 1.7.3 assembly for pinned AtomicChat Inkling 2 Mini Uncensored + DFlash2.

Uses Splash's own assembly builder and verification contract, with dual chat templates in
tokenizer_config.json:
  - "default": opens <|message_model|><|content_text|> directly when reasoning_effort is none/absent
    and enable_thinking is not explicitly true (matching local direct-answer behavior).
  - "tool_use": leaves message opening free so the model can invoke tools, think, or answer text.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
SPLASH_DIR = ROOT / "runtime/splash-1.7.3"
sys.path.insert(0, str(SPLASH_DIR))

from install import assembly, models  # type: ignore

TARGET = LAB / "candidates/inkling-mini-atomic-q4/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"
VISION = LAB / "candidates/inkling-mini-atomic-q4/mmproj-Inkling-2-Mini-Uncensored-F16.gguf"
DRAFT_DIR = ROOT / "draft/incoai--Inkling-2-Mini-DFlash2"
MODELS_ROOT = ROOT / "splash-models"
SOURCE_METADATA = MODELS_ROOT / ".metadata/f8cf6217fafa067ece711d0406e95fe77fc85bf759536f998f3c35548e79f304"


def make_templates(native_jinja: str) -> dict[str, str]:
    default_09 = "reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9"
    default_00 = "reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.0"
    if default_09 not in native_jinja:
        raise ValueError("Expected upstream default effort 0.9 in native chat_template.jinja")
    base = native_jinja.replace(default_09, default_00, 1)
    direct = (
        base.rstrip("\n")
        + "\n{%- if add_generation_prompt and not tools "
        + "and (enable_thinking is not defined or enable_thinking is none or not enable_thinking) "
        + "and (reasoning_effort | default('none', true)) in ['none', 0, 0.0] -%}\n"
        + "    {{- '<|message_model|><|content_text|>' -}}\n"
        + "{%- endif -%}\n"
    )
    return {"default": direct, "tool_use": base}


def build_assembly() -> Path:
    native_jinja = (SOURCE_METADATA / "tokenizer/chat_template.jinja").read_text()
    tok_cfg = json.loads((SOURCE_METADATA / "tokenizer/tokenizer_config.json").read_text())
    tok_cfg["chat_template"] = make_templates(native_jinja)
    tok_cfg_bytes = (json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    config_bytes = (SOURCE_METADATA / "config.json").read_bytes()
    tokenizer_bytes = (SOURCE_METADATA / "tokenizer/tokenizer.json").read_bytes()

    contents = {
        "config.json": config_bytes,
        "tokenizer/tokenizer.json": tokenizer_bytes,
        "tokenizer/tokenizer_config.json": tok_cfg_bytes,
    }
    meta_key = hashlib.sha256(
        json.dumps(
            {k: hashlib.sha256(v).hexdigest() for k, v in sorted(contents.items())},
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    meta_dir = MODELS_ROOT / ".metadata" / meta_key
    meta_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in contents.items():
        dst = meta_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.read_bytes() != data:
            dst.write_bytes(data)
    hashes = {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(contents.items())}
    (meta_dir / "files.json").write_text(json.dumps(hashes, indent=2) + "\n")

    files = {
        "config.json": meta_dir / "config.json",
        "target/" + TARGET.name: TARGET,
        "vision/mmproj.gguf": VISION,
        "draft/config.json": DRAFT_DIR / "config.json",
        "draft/model.safetensors": DRAFT_DIR / "model.safetensors",
        "tokenizer/config.json": meta_dir / "config.json",
        "tokenizer/tokenizer.json": meta_dir / "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json": meta_dir / "tokenizer/tokenizer_config.json",
    }
    file_records = {name: assembly.file_record(path) for name, path in sorted(files.items())}
    record = {
        "version": 1,
        "model": str(TARGET),
        "family": "Inkling-2-Mini",
        "target_format": "gguf",
        "vision_format": "gguf",
        "metadata": meta_key,
        "sources": {
            "target": {"repo": str(TARGET), "revision": None},
            "draft": {"repo": str(DRAFT_DIR), "revision": None},
        },
        "files": file_records,
    }

    with models.installation_lock(MODELS_ROOT):
        resolved = assembly.build(MODELS_ROOT, record, files)
        assembly.verify(resolved, full=True)
        selection = MODELS_ROOT / ".selections/inkling-mini-uncensored-direct"
        tmp = selection.with_name(selection.name + ".tmp")
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        tmp.symlink_to(resolved)
        tmp.replace(selection)
    return resolved


if __name__ == "__main__":
    resolved = build_assembly()
    print("VERIFIED_ASSEMBLY:", resolved)
    print("SELECTION:", MODELS_ROOT / ".selections/inkling-mini-uncensored-direct")
