#!/usr/bin/env python3
"""Controlled 4-way A/B benchmark on pinned AtomicChat Inkling 2 Mini Uncensored AD-Q4_K:
  1. llama-current:  llama.cpp + ngram + DSpark (-b 512 -ub 128 --cache-ram 512)
  2. llama-ub512:    llama.cpp + ngram + DSpark (-b 2048 -ub 512 --cache-ram 8192)
  3. splash-auto:    Splash 1.7.3 + Inco DFlash 2 (--verify-rows auto)
  4. splash-all:     Splash 1.7.3 + Inco DFlash 2 (--verify-rows all)

Logs per-request GPU utilization and thermal state so desktop contention is visible.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]

LLAMA_ROOT = LAB / "research/inkling-mini-metal"
LLAMA_BIN = LLAMA_ROOT / "runtime/dspark-metal/bin/llama-server"
LLAMA_DRAFT = LLAMA_ROOT / "runtime/draft/dspark-Inkling-2-Mini-Q8_0.gguf"
LLAMA_TEMPLATE = LLAMA_ROOT / "inkling-chat.jinja"
TARGET_GGUF = LAB / "candidates/inkling-mini-atomic-q4/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"
VISION_GGUF = TARGET_GGUF.with_name("mmproj-Inkling-2-Mini-Uncensored-F16.gguf")

SPLASH = ROOT / "runtime/splash-1.7.3"
SPLASH_PYTHON = SPLASH / "python/bin/python3"
SPLASH_ENGINE = SPLASH / "engine/splash"
SPLASH_ASSEMBLY = ROOT / "splash-models/.selections/inkling-mini-uncensored-direct"
MODEL_REPO = "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
API_ID = "inkling-mini-uncensored"
OUT_DIR = ROOT / "measurements/paired-ab"


def gpu_and_thermal() -> dict:
    gpu, rend, thermal = None, None, None
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True, timeout=5,
        )
        m1 = re.search(r'"Device Utilization %"=(\d+)', out)
        m2 = re.search(r'"Renderer Utilization %"=(\d+)', out)
        if m1:
            gpu = int(m1.group(1))
        if m2:
            rend = int(m2.group(1))
    except Exception:
        pass
    try:
        th = subprocess.check_output(
            ["swift", "-e", "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
            text=True, timeout=10,
        ).strip()
        thermal = int(th)
    except Exception:
        pass
    return {"gpu_pct": gpu, "rend_pct": rend, "thermal": thermal}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, key: str = "", timeout: int = 10):
    headers = {"Authorization": "Bearer " + key} if key else {}
    with urlopen(Request(url, headers=headers), timeout=timeout) as resp:
        return json.load(resp)


def ask_stream(endpoint: str, messages: list, max_tokens: int, *, key: str, reasoning_effort: str | None = None, cache_prompt: bool | None = None):
    body: dict = {
        "model": API_ID,
        "messages": messages,
        "temperature": 0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    req = Request(
        endpoint + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    t0 = time.monotonic()
    text, reasoning = "", ""
    first_any = None
    first_vis = None
    usage = {}
    timings = {}
    with urlopen(req, timeout=480) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if rc:
                    if first_any is None:
                        first_any = time.monotonic() - t0
                    reasoning += rc
                ct = delta.get("content") or ""
                if ct:
                    now = time.monotonic() - t0
                    if first_any is None:
                        first_any = now
                    if first_vis is None:
                        first_vis = now
                    text += ct
    wall = time.monotonic() - t0
    comp = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    if timings.get("predicted_per_second"):
        dec_tps = timings["predicted_per_second"]
    elif comp > 0 and first_any is not None and wall > first_any:
        dec_tps = comp / (wall - first_any)
    else:
        dec_tps = comp / wall if wall > 0 else 0.0
    return {
        "wall_s": round(wall, 3),
        "first_any_s": round(first_any, 3) if first_any is not None else None,
        "first_vis_s": round(first_vis, 3) if first_vis is not None else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": comp,
        "reasoning_chars": len(reasoning),
        "decode_tps": round(dec_tps, 2),
        "full_tps": round(comp / wall, 2) if wall > 0 else 0.0,
        "text_head": text[:80],
    }


def make_long_8k_doc(trial: int) -> tuple[str, str, str]:
    lines = [f"Record T{trial}-{i:04d}: region=sector-{i%17}, metric={(i*37+trial*13)%997}, owner=team-{i%11}, status=ok." for i in range(360)]
    doc = "\n".join(lines)
    exp_a = str((180 * 37 + trial * 13) % 997)
    exp_b = str((290 * 37 + trial * 13) % 997)
    return doc, exp_a, exp_b


def run_variant(name: str, kind: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    port = free_port()
    endpoint = f"http://127.0.0.1:{port}"
    api_key = f"ab-{name}-key"
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = env["NO_PROXY"]
    key_file = None

    if kind.startswith("splash"):
        verify_rows = "all" if kind == "splash-all" else "auto"
        env["SPLASH_API_KEY"] = api_key
        cwd = str(SPLASH)
        args = [
            str(SPLASH_PYTHON), "-m", "server.server",
            str(SPLASH_ASSEMBLY),
            "--model", MODEL_REPO,
            "--binary", str(SPLASH_ENGINE),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--served-model-name", API_ID,
            "--announce-served-name",
            "--max-context", "262144",
            "--max-concurrent-requests", "1",
            "--verify-rows", verify_rows,
            "--idle-release", "off",
            "--no-webui",
        ]
        ready_url = endpoint + "/ready"
        ready_ok = lambda d: d.get("status") == "ready"
    else:
        key_file = OUT_DIR / f".{name}.key"
        key_file.write_text(api_key + "\n")
        key_file.chmod(0o600)
        cwd = str(LAB)
        opts = [
            "-c", "262144", "-np", "1", "-ngl", "99", "-fa", "on",
            "--jinja", "--chat-template-file", str(LLAMA_TEMPLATE),
            "-md", str(LLAMA_DRAFT), "--spec-type", "ngram-simple,draft-dspark",
            "--spec-draft-n-max", "3", "-ngld", "99",
            "-b", "512", "-ub", "128", "--cache-ram", "512", "--reasoning", "auto",
        ]
        if kind == "llama-ub512":
            opts[opts.index("-b") + 1] = "2048"
            opts[opts.index("-ub") + 1] = "512"
            opts[opts.index("--cache-ram") + 1] = "8192"
        args = [
            str(LLAMA_BIN),
            "-m", str(TARGET_GGUF),
            "--mmproj", str(VISION_GGUF),
            "--alias", API_ID,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key-file", str(key_file),
            *opts,
        ]
        ready_url = endpoint + "/health"
        ready_ok = lambda d: d.get("status") == "ok"

    log_path = OUT_DIR / f"{name}.log"
    rec: dict = {"variant": name, "kind": kind, "before": gpu_and_thermal(), "trials": []}
    print(f"\n=== START {name} | before={rec['before']} ===", flush=True)
    with log_path.open("w") as log:
        t0 = time.monotonic()
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"exited early rc={proc.returncode}")
                try:
                    if ready_ok(http_json(ready_url, key=api_key, timeout=2)):
                        break
                except Exception:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("not ready in 180s")
            rec["ready_s"] = round(time.monotonic() - t0, 2)
            print(f"[{name}] ready in {rec['ready_s']}s", flush=True)

            # 1. Novel code (3 trials, 320 tokens)
            code_prompts = [
                "Write a self-contained Python async rate limiter using a token bucket with burst capacity, jitter-aware sleep, and type hints.",
                "Write a self-contained Python B-tree insertion and lookup implementation with clear docstrings and minimal helper methods.",
                "Write a self-contained Rust-style state machine parser in Python for incremental JSON streaming with explicit error states.",
            ]
            for i, p in enumerate(code_prompts, 1):
                st = gpu_and_thermal()
                r = ask_stream(endpoint, [{"role": "user", "content": p}], 320, key=api_key, cache_prompt=False if kind.startswith("llama") else None)
                r.update(workload="novel_code", trial=i, state=st)
                rec["trials"].append(r)
                print(f"[{name}] novel_code #{i}: dec={r['decode_tps']} wall={r['wall_s']}s comp={r['completion_tokens']} gpu={st['gpu_pct']}% th={st['thermal']}", flush=True)

            # 2. Reasoning low (3 trials, 384 tokens)
            reason_prompts = [
                "A train travels 180 km at 60 km/h and returns the same distance at 90 km/h. Compute the exact average speed for the round trip.",
                "How many 4-digit positive integers have strictly increasing digits from left to right? Show the combinatorial reasoning concisely and state the final integer.",
                "You have 8 identical-looking coins, one of which is heavier. What is the minimum number of weighings on a balance scale to guarantee finding it, and how?",
            ]
            for i, p in enumerate(reason_prompts, 1):
                st = gpu_and_thermal()
                r = ask_stream(endpoint, [{"role": "user", "content": p}], 384, key=api_key, reasoning_effort="low", cache_prompt=False if kind.startswith("llama") else None)
                r.update(workload="reasoning_low", trial=i, state=st)
                rec["trials"].append(r)
                print(f"[{name}] reasoning_low #{i}: dec={r['decode_tps']} wall={r['wall_s']}s rch={r['reasoning_chars']} comp={r['completion_tokens']} gpu={st['gpu_pct']}% th={st['thermal']}", flush=True)

            # 3. Extraction fresh + reused (3 trials)
            for i in range(1, 4):
                rows = [[f"part-{i}-{j:03d}", (j * 17 + 13) % 101] for j in range(120)]
                for tag, sl in (("fresh", rows[15:35]), ("reused", rows[45:65])):
                    st = gpu_and_thermal()
                    msgs = [
                        {"role": "system", "content": "Return only valid JSON. Preserve order and values."},
                        {"role": "user", "content": f"Batch {i}. Inventory rows as [part, quantity]:\n" + json.dumps(rows) + f"\nReturn the 20 complete rows from {sl[0][0]} through {sl[-1][0]} inclusive as a JSON array."},
                    ]
                    r = ask_stream(endpoint, msgs, 500, key=api_key)
                    r.update(workload=f"extract_{tag}", trial=i, state=st)
                    rec["trials"].append(r)
                    print(f"[{name}] extract_{tag} #{i}: dec={r['decode_tps']} fv={r['first_vis_s']}s wall={r['wall_s']}s gpu={st['gpu_pct']}% th={st['thermal']}", flush=True)

            # 4. 8K prompt cold prefill + cached follow-up (3 trials!)
            for i in range(1, 4):
                doc, exp_a, exp_b = make_long_8k_doc(i)
                for tag, q, exp in (
                    ("cold", f"What is the metric value of Record T{i}-0180? Reply with the integer only.", exp_a),
                    ("cached", f"What is the metric value of Record T{i}-0290? Reply with the integer only.", exp_b),
                ):
                    st = gpu_and_thermal()
                    msgs = [
                        {"role": "system", "content": "Answer from the log with the exact integer only."},
                        {"role": "user", "content": doc + "\n\nQuestion: " + q},
                    ]
                    r = ask_stream(endpoint, msgs, 32, key=api_key)
                    r.update(workload=f"long8k_{tag}", trial=i, ok=(exp in r["text_head"]), state=st)
                    rec["trials"].append(r)
                    print(f"[{name}] long8k_{tag} #{i}: ptok={r['prompt_tokens']} cached={r['cached_tokens']} fv={r['first_vis_s']}s wall={r['wall_s']}s ok={r['ok']} gpu={st['gpu_pct']}% th={st['thermal']}", flush=True)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"[{name}] ERROR: {rec['error']}", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if key_file and key_file.exists():
                key_file.unlink()
            rec["after"] = gpu_and_thermal()
            # Summarize per workload
            by_w: dict[str, list] = {}
            for t in rec["trials"]:
                by_w.setdefault(t["workload"], []).append(t)
            rec["summary"] = {
                w: {
                    "n": len(rows),
                    "dec_med": round(statistics.median(x["decode_tps"] for x in rows), 2),
                    "dec_min": round(min(x["decode_tps"] for x in rows), 2),
                    "wall_med": round(statistics.median(x["wall_s"] for x in rows), 2),
                    "wall_max": round(max(x["wall_s"] for x in rows), 2),
                    "fv_med": round(statistics.median(x["first_vis_s"] for x in rows if x["first_vis_s"] is not None), 2) if any(x["first_vis_s"] is not None for x in rows) else None,
                    "gpu_med": round(statistics.median(x["state"]["gpu_pct"] for x in rows if x["state"]["gpu_pct"] is not None), 1) if any(x["state"]["gpu_pct"] is not None for x in rows) else None,
                }
                for w, rows in by_w.items()
            }
            (OUT_DIR / f"{name}.json").write_text(json.dumps(rec, indent=2))
    return rec


def main():
    variants = sys.argv[1:] or ["llama-current", "splash-auto", "splash-all"]
    results = {}
    for name in variants:
        results[name] = run_variant(name, name)
    print("\n================ PAIRED SUMMARY ================", flush=True)
    for w in ("novel_code", "reasoning_low", "extract_fresh", "extract_reused", "long8k_cold", "long8k_cached"):
        print(f"\n--- {w} ---")
        for name, rec in results.items():
            s = rec.get("summary", {}).get(w)
            print(f"  {name:15s}: {s}")


if __name__ == "__main__":
    main()
