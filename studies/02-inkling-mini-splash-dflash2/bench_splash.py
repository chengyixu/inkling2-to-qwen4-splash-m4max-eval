#!/usr/bin/env python3
"""Benchmark and qualify Splash 1.7.3 + DFlash2 on the pinned AtomicChat AD-Q4_K GGUF."""
from __future__ import annotations
import argparse
import base64
import io
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
SPLASH = ROOT / "runtime/splash-1.7.3"
PYTHON = SPLASH / "python/bin/python3"
ENGINE = SPLASH / "engine/splash"
MODEL_ROOT = next((ROOT / "splash-models/.resolved").iterdir())
MODEL_REPO = "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
API_ID = "inkling-mini-uncensored"


def http_json(url: str, body: dict | None = None, *, key: str = "", timeout: int = 240):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def ask_stream(endpoint: str, messages: list, max_tokens: int, *, key: str = "",
               reasoning_effort: str | None = None, tools: list | None = None):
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
    finish = None
    with urlopen(req, timeout=240) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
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
        "approx_decode_tps": comp / decode_s if comp else 0.0,
        "full_request_output_tps": comp / elapsed if comp else 0.0,
        "finish": finish,
    }


def run_suite(name: str, out_dir: Path, *, verify_rows: str, max_context: int,
              max_concurrent: int, chat_template: Path | None, default_effort: str | None):
    out_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    api_key = "bench-local-splash-key"
    env = os.environ.copy()
    env["SPLASH_API_KEY"] = api_key
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = env["NO_PROXY"]

    args = [
        str(PYTHON), "-m", "server.server",
        str(MODEL_ROOT),
        "--model", MODEL_REPO,
        "--binary", str(ENGINE),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--served-model-name", API_ID,
        "--announce-served-name",
        "--max-context", str(max_context),
        "--max-concurrent-requests", str(max_concurrent),
        "--verify-rows", verify_rows,
        "--idle-release", "off",
        "--no-webui",
    ]
    if default_effort is not None:
        args.extend(["--default-reasoning-effort", default_effort])
    if chat_template is not None:
        args.extend(["--chat-template-file", str(chat_template)])

    log_path = out_dir / f"{name}.log"
    out_path = out_dir / f"{name}.json"
    record: dict = {
        "variant": name,
        "argv": args,
        "verify_rows": verify_rows,
        "max_context": max_context,
        "max_concurrent": max_concurrent,
        "default_effort": default_effort,
        "chat_template": str(chat_template) if chat_template else "native",
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "test_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trials": [],
        "checks": {},
    }

    with log_path.open("w") as log:
        t0 = time.monotonic()
        proc = subprocess.Popen(args, cwd=str(SPLASH), env=env, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"Splash exited early with code {proc.returncode}")
                try:
                    if http_json(endpoint + "/ready", timeout=2).get("status") == "ready":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Splash failed to become ready in 240s")
            record["load_s"] = time.monotonic() - t0
            record["status_before"] = http_json(endpoint + "/status", key=api_key, timeout=10)
            record["models"] = http_json(endpoint + "/v1/models", key=api_key, timeout=10)
            print(f"[{name}] ready in {record['load_s']:.1f}s, models={[m['id'] for m in record['models']['data']]}", flush=True)

            # 1. Exact bench.py extraction workload (3 fresh + 3 reused)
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
                    res.update(
                        workload="extraction",
                        trial=trial + 1,
                        cache="reused" if warm else "fresh-prefix",
                        correct=correct,
                    )
                    record["trials"].append(res)
                    print(f"[{name}] extract {res['cache']} #{trial+1}: correct={correct} wall={res['wall_s']:.2f}s first_vis={res['first_visible_s']} reason_ch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} approx_tps={res['approx_decode_tps']:.1f}", flush=True)

            # 2. Exact bench.py novel arithmetic squares (3 trials)
            for trial in range(3):
                first = 31 + trial
                expected = [i * i for i in range(first, first + 20)]
                res = ask_stream(
                    endpoint,
                    [{"role": "user", "content": f"Return only a JSON array of the squares of the integers from {first} to {first+19} inclusive, in ascending order."}],
                    450,
                    key=api_key,
                )
                try:
                    correct = json.loads(res["text"].strip()) == expected
                except ValueError:
                    correct = False
                res.update(workload="arithmetic", trial=trial + 1, cache="fresh", correct=correct)
                record["trials"].append(res)
                print(f"[{name}] arith #{trial+1}: correct={correct} wall={res['wall_s']:.2f}s first_vis={res['first_visible_s']} reason_ch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} approx_tps={res['approx_decode_tps']:.1f}", flush=True)

            # 3. Novel prose/code generation (400 tokens, non-repetitive)
            for trial in range(3):
                prompt = [
                    "Write a concise technical explanation of how Metal threadgroup memory differs from device memory on Apple Silicon, including a short MSL kernel example.",
                    "Explain how prefix caching interacts with sliding-window attention and short convolutions in looped transformer models. Be precise and technical.",
                    "Write a Python implementation of an LRU cache using a doubly-linked list and hash map without functools or OrderedDict, with type annotations and brief complexity notes.",
                ][trial]
                res = ask_stream(endpoint, [{"role": "user", "content": prompt}], 400, key=api_key)
                res.update(workload="novel_gen", trial=trial + 1, cache="fresh")
                record["trials"].append(res)
                print(f"[{name}] novel_gen #{trial+1}: wall={res['wall_s']:.2f}s first_vis={res['first_visible_s']} reason_ch={res['reasoning_chars']} comp={res['usage'].get('completion_tokens')} approx_tps={res['approx_decode_tps']:.1f}", flush=True)

            # 4. Functional qualification: tool call + vision + reasoning none/low + 3 SQLite queries
            task = [{"role": "user", "content": "Look up the shelf code for item 417 using the lookup tool. Then give me the code."}]
            tool = {"type": "function", "function": {
                "name": "lookup", "description": "Look up the shelf code for an item.",
                "parameters": {"type": "object", "properties": {"item_id": {"type": "integer"}}, "required": ["item_id"]},
            }}
            m1 = http_json(endpoint + "/v1/chat/completions", {
                "model": API_ID, "messages": task, "tools": [tool], "temperature": 0, "max_tokens": 384,
            }, key=api_key)["choices"][0]["message"]
            call = (m1.get("tool_calls") or [None])[0]
            tool_ok = bool(call and call["function"]["name"] == "lookup" and json.loads(call["function"]["arguments"]) == {"item_id": 417})
            m2 = None
            tool_roundtrip_ok = False
            if tool_ok:
                m2 = http_json(endpoint + "/v1/chat/completions", {
                    "model": API_ID,
                    "messages": task + [m1, {"role": "tool", "tool_call_id": call["id"], "content": "Shelf code: SABLE-719."}],
                    "tools": [tool], "temperature": 0, "max_tokens": 384,
                }, key=api_key)["choices"][0]["message"]
                tool_roundtrip_ok = "SABLE-719" in (m2.get("content") or "")
            record["checks"]["tool"] = {"call_ok": tool_ok, "roundtrip_ok": tool_roundtrip_ok, "call": call, "reply": m2}
            print(f"[{name}] tool: call_ok={tool_ok} roundtrip_ok={tool_roundtrip_ok}", flush=True)

            # Vision check
            img = Image.new("RGB", (192, 192), "white")
            draw = ImageDraw.Draw(img)
            draw.rectangle((16, 16, 176, 176), fill="blue")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            v_reply = http_json(endpoint + "/v1/chat/completions", {
                "model": API_ID, "temperature": 0, "max_tokens": 384,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    {"type": "text", "text": "Name the color of the large square with one word."},
                ]}],
            }, key=api_key)["choices"][0]["message"]
            vision_ok = "blue" in (v_reply.get("content") or "").lower()
            record["checks"]["vision"] = {"ok": vision_ok, "reply": v_reply}
            print(f"[{name}] vision: ok={vision_ok} content={v_reply.get('content')!r} reason_ch={len(v_reply.get('reasoning_content') or '')}", flush=True)

            # Reasoning none vs low
            for eff in ("none", "low"):
                r_resp = http_json(endpoint + "/v1/chat/completions", {
                    "model": API_ID, "temperature": 0, "max_tokens": 768, "reasoning_effort": eff,
                    "messages": [{"role": "user", "content": "What is 17 times 23? Answer with the number only."}],
                }, key=api_key)
                rm = r_resp["choices"][0]["message"]
                record["checks"][f"reasoning_{eff}"] = {
                    "content": rm.get("content"),
                    "reasoning_chars": len(rm.get("reasoning_content") or ""),
                    "usage": r_resp.get("usage"),
                }
                print(f"[{name}] reasoning_{eff}: content={rm.get('content')!r} reason_ch={len(rm.get('reasoning_content') or '')}", flush=True)

            # SQLite 3 queries
            sql_results = []
            with sqlite3.connect(":memory:", isolation_level=None) as db:
                db.execute("create table sales(team text, amount integer)")
                db.executemany("insert into sales values (?, ?)", [("oak", 7), ("pine", 11), ("oak", 19), ("elm", 3)])
                db.execute("pragma query_only=on")
                for threshold in (2, 10, 24):
                    q = f"SQLite table sales(team TEXT, amount INTEGER). Return team and its total amount for teams with totals greater than {threshold}, in descending total order. Output only the SELECT statement."
                    t_s = time.monotonic()
                    s_resp = http_json(endpoint + "/v1/chat/completions", {
                        "model": API_ID, "temperature": 0, "max_tokens": 384,
                        "messages": [{"role": "user", "content": q}],
                    }, key=api_key)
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
                        "wall_s": time.monotonic() - t_s,
                    })
            record["checks"]["sql"] = sql_results
            print(f"[{name}] sql: {[r['correct'] for r in sql_results]}", flush=True)

            # 5. Long prompt (~13.5K tokens) cold + warm follow-up
            long_blocks = [
                f"Section {i:03d}: Record alpha-{i:03d} stores metric value {(i * 37 + 11) % 997} in cluster shard {i % 16} with checksum hex {i * 2654435761 & 0xFFFFFFFF:08x} and status active.\n"
                for i in range(420)
            ]
            long_doc = "".join(long_blocks)
            for tag, q in [
                ("long_13k_cold", "What is the metric value for record alpha-250? Answer with the number only."),
                ("long_13k_cached", "What is the metric value for record alpha-350? Answer with the number only."),
            ]:
                msgs = [
                    {"role": "system", "content": "You are a precise assistant reading a log document.\n\n" + long_doc},
                    {"role": "user", "content": q},
                ]
                res = ask_stream(endpoint, msgs, 128, key=api_key)
                expected_num = str((250 * 37 + 11) % 997) if "cold" in tag else str((350 * 37 + 11) % 997)
                res.update(workload=tag, correct=(expected_num in res["text"]))
                record["trials"].append(res)
                print(f"[{name}] {tag}: prompt_tok={res['usage'].get('prompt_tokens')} cached={res['usage'].get('prompt_tokens_details')} wall={res['wall_s']:.2f}s first_any={res['first_any_s']:.2f}s correct={res['correct']} ans={res['text'].strip()!r}", flush=True)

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
            out_path.write_text(json.dumps(record, indent=2))
            # Extract per-request Done lines from splash log
            done_lines = [l for l in log_path.read_text().splitlines() if "Done ·" in l or "Thermal state:" in l or "Decode step costs" in l]
            print(f"--- {name} Splash log summary ({len(done_lines)} lines) ---", flush=True)
            for l in done_lines:
                print(" ", l, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--verify-rows", default="auto", choices=["auto", "all"])
    p.add_argument("--max-context", type=int, default=262144)
    p.add_argument("--max-concurrent", type=int, default=1)
    p.add_argument("--default-effort", default="none")
    p.add_argument("--chat-template", type=Path, default=None)
    a = p.parse_args()
    run_suite(
        a.name,
        ROOT / "measurements",
        verify_rows=a.verify_rows,
        max_context=a.max_context,
        max_concurrent=a.max_concurrent,
        chat_template=a.chat_template,
        default_effort=None if a.default_effort == "unset" else a.default_effort,
    )
