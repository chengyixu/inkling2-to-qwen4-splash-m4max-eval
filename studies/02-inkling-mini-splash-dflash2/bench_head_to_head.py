#!/usr/bin/env python3
"""Head-to-head controlled benchmark & qualification: llama.cpp+DSpark vs Splash 1.7.3+DFlash2.

Runs identical prompts, greedy sampling (temperature=0, seed=42), 262,144-token context,
vision enabled, and direct-answer / tool-use chat templates on the exact pinned
AtomicChat/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf checkpoint.

Records 3 trials per workload (cold vs cached separately), worst-case and median rates,
wall times, first visible token latency, exact correctness, and pre/post GPU utilization
and thermal state.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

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


def sample_host_state() -> dict:
    gpu_util = None
    rend_util = None
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=5,
        )
        m_dev = re.search(r'"Device Utilization %"=(\d+)', out)
        m_rnd = re.search(r'"Renderer Utilization %"=(\d+)', out)
        if m_dev:
            gpu_util = int(m_dev.group(1))
        if m_rnd:
            rend_util = int(m_rnd.group(1))
    except Exception:
        pass
    thermal = None
    try:
        th = subprocess.check_output(
            ["swift", "-e", "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
            text=True,
            timeout=10,
        ).strip()
        thermal = int(th)
    except Exception:
        pass
    return {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_device_util_pct": gpu_util,
        "gpu_renderer_util_pct": rend_util,
        "thermal_state_raw": thermal,
    }


def http_json(url: str, body: dict | None = None, *, key: str = "", timeout: int = 360):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def ask_stream(
    endpoint: str,
    messages: list,
    max_tokens: int,
    *,
    key: str = "",
    reasoning_effort: str | None = None,
    tools: list | None = None,
    cache_prompt: bool | None = None,
    timeout: int = 360,
):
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
    if tools is not None:
        body["tools"] = tools
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = Request(endpoint + "/v1/chat/completions", json.dumps(body).encode(), headers)
    start = time.monotonic()
    text = ""
    reasoning = ""
    first_any = None
    first_visible = None
    usage = {}
    timings = {}
    finish = None
    with urlopen(req, timeout=timeout) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                r_part = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_part = delta.get("content") or ""
                now = time.monotonic() - start
                if (r_part or c_part) and first_any is None:
                    first_any = now
                if c_part and first_visible is None:
                    first_visible = now
                reasoning += r_part
                text += c_part
                finish = choice.get("finish_reason") or finish
    elapsed = time.monotonic() - start
    comp = usage.get("completion_tokens", 0)
    decode_s = max(elapsed - (first_any or 0.0), 1e-6)
    return {
        "text": text,
        "reasoning": reasoning,
        "reasoning_chars": len(reasoning),
        "wall_s": elapsed,
        "first_any_s": first_any,
        "first_visible_s": first_visible,
        "usage": usage,
        "timings": timings,
        "approx_decode_tps": (comp / decode_s) if comp else 0.0,
        "full_request_output_tps": (comp / elapsed) if comp else 0.0,
        "finish": finish,
    }


def make_image_b64(color: str, fmt: str) -> tuple[str, str]:
    img = Image.new("RGB", (192, 192), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, 176, 176), fill=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return mime, base64.b64encode(buf.getvalue()).decode("ascii")


def parse_splash_done_lines(log_text: str) -> list[dict]:
    rows = []
    pat = re.compile(
        r"Done · request (\d+) · input ([\d,]+) · cached ([\d,]+) · output ([\d,]+)"
        r"(?: · tools [^·]+)? · TTFT ([\d.]+)s · ([\d.]+) tok/s · ([\d.]+) tok/cycle"
    )
    for line in log_text.splitlines():
        m = pat.search(line)
        if m:
            rows.append(
                {
                    "request": int(m.group(1)),
                    "input": int(m.group(2).replace(",", "")),
                    "cached": int(m.group(3).replace(",", "")),
                    "output": int(m.group(4).replace(",", "")),
                    "ttft_s": float(m.group(5)),
                    "server_decode_tps": float(m.group(6)),
                    "tok_per_cycle": float(m.group(7)),
                }
            )
    return rows


def summarize(trials: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for t in trials:
        k = f"{t['workload']}:{t.get('cache', 'all')}"
        grouped.setdefault(k, []).append(t)
    out = {}
    for k, items in grouped.items():
        walls = [x["wall_s"] for x in items]
        firsts = [x["first_visible_s"] if x["first_visible_s"] is not None else x["wall_s"] for x in items]
        dec_tps = [
            x.get("server_decode_tps")
            or (x.get("timings") or {}).get("predicted_per_second")
            or x["approx_decode_tps"]
            for x in items
        ]
        full_tps = [x["full_request_output_tps"] for x in items]
        comps = [x["usage"].get("completion_tokens", 0) for x in items]
        prompts = [x["usage"].get("prompt_tokens", 0) for x in items]
        corrects = [x["correct"] for x in items if "correct" in x]
        out[k] = {
            "n": len(items),
            "prompt_tokens_median": statistics.median(prompts),
            "completion_tokens_median": statistics.median(comps),
            "decode_tps_median": round(statistics.median(dec_tps), 2),
            "decode_tps_worst": round(min(dec_tps), 2),
            "full_tps_median": round(statistics.median(full_tps), 2),
            "full_tps_worst": round(min(full_tps), 2),
            "wall_s_median": round(statistics.median(walls), 2),
            "wall_s_worst": round(max(walls), 2),
            "first_vis_s_median": round(statistics.median(firsts), 2),
            "first_vis_s_worst": round(max(firsts), 2),
            "correct": f"{sum(1 for c in corrects if c)}/{len(corrects)}" if corrects else "n/a",
        }
    return out


def run_suite(
    name: str,
    backend: str,
    out_dir: Path,
    *,
    verify_rows: str = "auto",
    max_context: int = 262144,
    max_concurrent: int = 1,
    assembly: Path = SPLASH_ASSEMBLY,
    skip_long: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    api_key = "bench-local-h2h-key"
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = env["NO_PROXY"]

    key_file = None
    if backend == "splash":
        env["SPLASH_API_KEY"] = api_key
        cwd = str(SPLASH)
        args = [
            str(SPLASH_PYTHON), "-m", "server.server",
            str(assembly),
            "--model", MODEL_REPO,
            "--binary", str(SPLASH_ENGINE),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--served-model-name", API_ID,
            "--announce-served-name",
            "--max-context", str(max_context),
            "--max-concurrent-requests", str(max_concurrent),
            "--verify-rows", verify_rows,
            "--default-reasoning-effort", "none",
            "--idle-release", "off",
            "--no-webui",
        ]
        ready_path = "/ready"
        ready_check = lambda d: d.get("status") == "ready"
    elif backend == "llama":
        key_file = out_dir / f".{name}.key"
        key_file.write_text(api_key + "\n")
        key_file.chmod(0o600)
        cwd = str(LAB)
        args = [
            str(LLAMA_BIN),
            "-m", str(TARGET_GGUF),
            "--mmproj", str(VISION_GGUF),
            "--alias", API_ID,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key-file", str(key_file),
            "-c", str(max_context), "-np", "1", "-ngl", "99", "-fa", "on",
            "--jinja", "--chat-template-file", str(LLAMA_TEMPLATE),
            "-md", str(LLAMA_DRAFT), "--spec-type", "ngram-simple,draft-dspark",
            "--spec-draft-n-max", "3", "-ngld", "99",
            "-b", "512", "-ub", "128", "--cache-ram", "512", "--reasoning", "auto",
        ]
        ready_path = "/health"
        ready_check = lambda d: d.get("status") == "ok"
    else:
        raise ValueError(f"Unknown backend: {backend}")

    log_path = out_dir / f"{name}.log"
    out_path = out_dir / f"{name}.json"
    record: dict = {
        "variant": name,
        "backend": backend,
        "argv": args,
        "verify_rows": verify_rows if backend == "splash" else None,
        "max_context": max_context,
        "assembly": str(assembly.resolve()) if backend == "splash" else None,
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "host_before": sample_host_state(),
        "trials": [],
        "checks": {},
    }

    with log_path.open("w") as log:
        t0 = time.monotonic()
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"{backend} exited early with code {proc.returncode}")
                try:
                    if ready_check(http_json(endpoint + ready_path, timeout=2)):
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"{backend} failed to become ready in 240s")
            record["load_s"] = round(time.monotonic() - t0, 2)
            record["models"] = http_json(endpoint + "/v1/models", key=api_key, timeout=10)
            if backend == "splash":
                record["status_before"] = http_json(endpoint + "/status", key=api_key, timeout=10)
            print(f"[{name}] ready in {record['load_s']:.1f}s | host_before={record['host_before']}", flush=True)

            # 1. Extraction (3 fresh + 3 reused)
            for trial in range(3):
                rows = [[f"part-{trial}-{i:03d}", (i * 17 + 13) % 101] for i in range(120)]
                for warm in (False, True):
                    selected = rows[45:65] if warm else rows[15:35]
                    messages = [
                        {"role": "system", "content": "Return only valid JSON. Preserve order and values."},
                        {"role": "user", "content": f"Batch {trial}. Inventory rows as [part, quantity]:\n"
                         + json.dumps(rows)
                         + f"\nReturn the 20 complete rows from {selected[0][0]} through {selected[-1][0]} inclusive as a JSON array."},
                    ]
                    res = ask_stream(endpoint, messages, 900, key=api_key)
                    try:
                        correct = json.loads(res["text"].strip()) == selected
                    except ValueError:
                        correct = False
                    res.update(workload="extraction", trial=trial + 1, cache="reused" if warm else "fresh-prefix", correct=correct)
                    record["trials"].append(res)
                    print(f"[{name}] extract {res['cache']} #{trial+1}: ok={correct} wall={res['wall_s']:.2f}s fv={res['first_visible_s']} rch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} tps={res['approx_decode_tps']:.1f}", flush=True)

            # 2. Arithmetic (3 trials, uncached distinct inputs)
            for trial in range(3):
                first = 31 + trial
                expected = [i * i for i in range(first, first + 20)]
                res = ask_stream(
                    endpoint,
                    [{"role": "user", "content": f"Return only a JSON array of the squares of the integers from {first} to {first+19} inclusive, in ascending order."}],
                    450,
                    key=api_key,
                    cache_prompt=False if backend == "llama" else None,
                )
                try:
                    correct = json.loads(res["text"].strip()) == expected
                except ValueError:
                    correct = False
                res.update(workload="arithmetic", trial=trial + 1, cache="uncached", correct=correct)
                record["trials"].append(res)
                print(f"[{name}] arith #{trial+1}: ok={correct} wall={res['wall_s']:.2f}s fv={res['first_visible_s']} rch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} tps={res['approx_decode_tps']:.1f}", flush=True)

            # 3. Novel non-repetitive generation (3 trials, 400 tokens)
            novel_prompts = [
                "Write a 320-word technical explanation of how Metal tiled memory and unified memory interact with Mixture-of-Experts routing on Apple Silicon.",
                "Write a clean Python implementation of a lock-free ring buffer simulator with docstrings and edge-case notes, around 300 words.",
                "Explain three subtle failure modes of prefix KV caching in multi-turn agentic loops and how content-addressed block hashing avoids them, in around 300 words.",
            ]
            for trial, prompt in enumerate(novel_prompts, 1):
                res = ask_stream(endpoint, [{"role": "user", "content": prompt}], 400, key=api_key)
                res.update(workload="novel_gen", trial=trial, cache="uncached", correct=(len(res["text"].strip()) > 100))
                record["trials"].append(res)
                print(f"[{name}] novel_gen #{trial}: wall={res['wall_s']:.2f}s fv={res['first_visible_s']} rch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} tps={res['approx_decode_tps']:.1f}", flush=True)

            # 4. Functional checks: tool call + roundtrip
            tool = {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up an inventory item by numeric id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"item_id": {"type": "integer"}},
                        "required": ["item_id"],
                    },
                },
            }
            task = [{"role": "user", "content": "Look up item 417 using the lookup tool, then tell me its shelf code."}]
            m1 = http_json(
                endpoint + "/v1/chat/completions",
                {"model": API_ID, "messages": task, "tools": [tool], "temperature": 0, "max_tokens": 384},
                key=api_key,
            )["choices"][0]["message"]
            call = (m1.get("tool_calls") or [None])[0]
            tool_ok = bool(call and call["function"]["name"] == "lookup" and json.loads(call["function"]["arguments"]) == {"item_id": 417})
            m2 = None
            tool_roundtrip_ok = False
            if tool_ok:
                m2 = http_json(
                    endpoint + "/v1/chat/completions",
                    {
                        "model": API_ID,
                        "messages": task + [m1, {"role": "tool", "tool_call_id": call["id"], "content": "Shelf code: SABLE-719."}],
                        "tools": [tool],
                        "temperature": 0,
                        "max_tokens": 384,
                    },
                    key=api_key,
                )["choices"][0]["message"]
                tool_roundtrip_ok = "SABLE-719" in (m2.get("content") or "")
            record["checks"]["tool"] = {"call_ok": tool_ok, "roundtrip_ok": tool_roundtrip_ok, "call": call, "reply": m2}
            print(f"[{name}] tool: call_ok={tool_ok} roundtrip_ok={tool_roundtrip_ok}", flush=True)

            # 5. Vision checks: PNG and JPEG
            for fmt, color in (("PNG", "blue"), ("JPEG", "red")):
                mime, b64 = make_image_b64(color, fmt)
                v_reply = http_json(
                    endpoint + "/v1/chat/completions",
                    {
                        "model": API_ID,
                        "temperature": 0,
                        "max_tokens": 128,
                        "messages": [{
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                {"type": "text", "text": "Name the color of the large square with one word."},
                            ],
                        }],
                    },
                    key=api_key,
                )["choices"][0]["message"]
                v_ok = color in (v_reply.get("content") or "").lower()
                record["checks"][f"vision_{fmt.lower()}"] = {
                    "ok": v_ok,
                    "content": v_reply.get("content"),
                    "reasoning_chars": len(v_reply.get("reasoning_content") or ""),
                }
                print(f"[{name}] vision_{fmt.lower()}: ok={v_ok} content={v_reply.get('content')!r} rch={len(v_reply.get('reasoning_content') or '')}", flush=True)

            # 6. Reasoning effort none vs low vs high
            for eff in ("none", "low", "high"):
                r_resp = http_json(
                    endpoint + "/v1/chat/completions",
                    {
                        "model": API_ID,
                        "temperature": 0,
                        "max_tokens": 768,
                        "reasoning_effort": eff,
                        "messages": [{"role": "user", "content": "What is 17 times 23? Answer with the number only."}],
                    },
                    key=api_key,
                )
                rm = r_resp["choices"][0]["message"]
                r_ch = len(rm.get("reasoning_content") or "")
                ans_ok = "391" in (rm.get("content") or "")
                record["checks"][f"reasoning_{eff}"] = {
                    "ok": ans_ok,
                    "content": rm.get("content"),
                    "reasoning_chars": r_ch,
                    "usage": r_resp.get("usage"),
                }
                print(f"[{name}] reasoning_{eff}: ok={ans_ok} content={rm.get('content')!r} rch={r_ch}", flush=True)

            # 7. SQLite 3 queries
            sql_results = []
            with sqlite3.connect(":memory:", isolation_level=None) as db:
                db.execute("create table sales(team text, amount integer)")
                db.executemany("insert into sales values (?, ?)", [("oak", 7), ("pine", 11), ("oak", 19), ("elm", 3)])
                db.execute("pragma query_only=on")
                for threshold in (2, 10, 24):
                    q = f"SQLite table sales(team TEXT, amount INTEGER). Return team and its total amount for teams with totals greater than {threshold}, in descending total order. Output only the SELECT statement."
                    t_s = time.monotonic()
                    s_resp = http_json(
                        endpoint + "/v1/chat/completions",
                        {"model": API_ID, "temperature": 0, "max_tokens": 384, "messages": [{"role": "user", "content": q}]},
                        key=api_key,
                    )
                    sql_txt = (s_resp["choices"][0]["message"].get("content") or "").strip()
                    if sql_txt.startswith("```") and sql_txt.endswith("```"):
                        sql_txt = "\n".join(sql_txt.splitlines()[1:-1])
                    try:
                        got = db.execute(sql_txt).fetchmany(8)
                    except Exception as err:
                        got = str(err)
                    expected = [r for r in [("oak", 26), ("pine", 11), ("elm", 3)] if r[1] > threshold]
                    sql_results.append({
                        "threshold": threshold,
                        "correct": got == expected,
                        "sql": sql_txt,
                        "reasoning_chars": len(s_resp["choices"][0]["message"].get("reasoning_content") or ""),
                        "wall_s": round(time.monotonic() - t_s, 2),
                    })
            record["checks"]["sql"] = sql_results
            print(f"[{name}] sql: {[r['correct'] for r in sql_results]} rch={[r['reasoning_chars'] for r in sql_results]}", flush=True)

            # 8. Long prompt (~13.3K tokens — Pi scale), 3 cold + 3 cached follow-up trials
            if not skip_long:
                for trial in range(3):
                    salt = f"RUN-{trial + 1}-SALT-{(trial + 7) * 919}"
                    long_blocks = [
                        f"[{salt}] Section {i:03d}: Record alpha-{i:03d} stores metric value {(i * 37 + 11 + trial * 13) % 997} in cluster shard {i % 16} with checksum hex {(i + trial * 1000) * 2654435761 & 0xFFFFFFFF:08x} and status active.\n"
                        for i in range(380)
                    ]
                    long_doc = "".join(long_blocks)
                    for tag, idx in (("cold", 210), ("cached", 310)):
                        msgs = [
                            {"role": "system", "content": "You are a precise assistant reading a log document.\n\n" + long_doc},
                            {"role": "user", "content": f"What is the metric value for record alpha-{idx:03d}? Answer with the number only."},
                        ]
                        res = ask_stream(endpoint, msgs, 64, key=api_key, timeout=360)
                        expected_num = str((idx * 37 + 11 + trial * 13) % 997)
                        correct = expected_num in res["text"]
                        res.update(workload="long_13k", trial=trial + 1, cache=tag, correct=correct)
                        record["trials"].append(res)
                        print(
                            f"[{name}] long_13k {tag} #{trial+1}: ptok={res['usage'].get('prompt_tokens')} "
                            f"cached={res['usage'].get('prompt_tokens_details')} wall={res['wall_s']:.2f}s "
                            f"fv={res['first_visible_s']} ok={correct} ans={res['text'].strip()!r}",
                            flush=True,
                        )

            if backend == "splash":
                record["status_after"] = http_json(endpoint + "/status", key=api_key, timeout=10)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, HTTPError):
                record["error_body"] = exc.read().decode("utf-8", errors="replace")
            print(f"[{name}] ERROR: {record['error']}", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if key_file and key_file.exists():
                key_file.unlink()
            record["host_after"] = sample_host_state()
            log_text = log_path.read_text()
            if backend == "splash":
                done_rows = parse_splash_done_lines(log_text)
                record["splash_done_rows"] = done_rows
                # Attach server_decode_tps to the matching trial records (first 12 + last 6)
                # Requests 1..12 are extraction(6), arith(3), novel(3); requests 13..22 are checks; 23..28 are long_13k
                if len(done_rows) >= 12:
                    for i in range(12):
                        record["trials"][i]["server_decode_tps"] = done_rows[i]["server_decode_tps"]
                        record["trials"][i]["tok_per_cycle"] = done_rows[i]["tok_per_cycle"]
                        record["trials"][i]["server_ttft_s"] = done_rows[i]["ttft_s"]
                if not skip_long and len(done_rows) >= len(record["trials"]):
                    tail = done_rows[-6:]
                    for i, row in enumerate(tail):
                        idx = 12 + i
                        if idx < len(record["trials"]):
                            record["trials"][idx]["server_decode_tps"] = row["server_decode_tps"]
                            record["trials"][idx]["tok_per_cycle"] = row["tok_per_cycle"]
                            record["trials"][idx]["server_ttft_s"] = row["ttft_s"]
            record["summary"] = summarize(record["trials"])
            out_path.write_text(json.dumps(record, indent=2))
            print(f"\n=== {name} SUMMARY ===", flush=True)
            print(json.dumps(record["summary"], indent=2), flush=True)
            print(f"host_after={record['host_after']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backend", required=True, choices=["splash", "llama"])
    p.add_argument("--verify-rows", default="auto", choices=["auto", "all"])
    p.add_argument("--max-context", type=int, default=262144)
    p.add_argument("--max-concurrent", type=int, default=1)
    p.add_argument("--skip-long", action="store_true")
    a = p.parse_args()
    run_suite(
        a.name,
        a.backend,
        ROOT / "measurements/head-to-head",
        verify_rows=a.verify_rows,
        max_context=a.max_context,
        max_concurrent=a.max_concurrent,
        skip_long=a.skip_long,
    )
