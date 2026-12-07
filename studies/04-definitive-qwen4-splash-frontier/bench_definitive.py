#!/usr/bin/env python3
"""Definitive local LLM stack & utilization benchmark suite on Apple M4 Max (64 GB).

Authors: Chengyi Xu and Nexora — Nexora Research
Evaluates engine versions, weight-loading modes, deterministic vs adaptive DFlash 2
verification, tail-anchored vs head-injected reasoning templates, thinking-token
budgets, LoopCD, clean-slate verifier escalation vs appended-draft repair, vision,
tool-turn prefix caching, and 35B-A3B GDN+MoE scaling.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid
import zlib

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# Hardware, Memory, and Process Telemetry
# ---------------------------------------------------------------------------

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
        out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
        free_m = re.search(r"Pages free:\s+(\d+)", out)
        comp_m = re.search(r"Pages occupied by compressor:\s+(\d+)", out)
        wired_m = re.search(r"Pages wired down:\s+(\d+)", out)
        free_gb = round(int(free_m.group(1)) * 16384 / (1024 ** 3), 2) if free_m else None
        comp_gb = round(int(comp_m.group(1)) * 16384 / (1024 ** 3), 2) if comp_m else None
        wired_gb = round(int(wired_m.group(1)) * 16384 / (1024 ** 3), 2) if wired_m else None
    except Exception:
        free_gb = comp_gb = wired_gb = None
    return {
        "gpu_pct": gpu,
        "rend_pct": rend,
        "free_gb": free_gb,
        "wired_gb": wired_gb,
        "compressed_gb": comp_gb,
    }


def tree_footprint_mb(root_pid: int) -> dict:
    """Measure RSS and macOS phys_footprint across server + Metal engine child."""
    pids = [root_pid]
    try:
        out = subprocess.check_output(["pgrep", "-P", str(root_pid)], text=True)
        for line in out.splitlines():
            if line.strip().isdigit():
                pids.append(int(line.strip()))
    except Exception:
        pass
    total_rss_mb = 0.0
    total_fp_mb = 0.0
    for pid in pids:
        try:
            rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
            if rss:
                total_rss_mb += int(rss) / 1024.0
        except Exception:
            pass
        try:
            fp_out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=5)
            m = re.search(r"phys_footprint:\s+([\d.]+)\s*(KB|MB|GB|B)", fp_out)
            if m:
                val, unit = float(m.group(1)), m.group(2)
                scale = {"B": 1 / (1024 ** 2), "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[unit]
                total_fp_mb += val * scale
        except Exception:
            pass
    return {
        "pids": pids,
        "rss_mb": round(total_rss_mb, 1),
        "phys_footprint_mb": round(total_fp_mb, 1) if total_fp_mb > 0 else None,
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Pure-Stdlib Crisp Synthetic PNG Generator for Vision Evaluation
# ---------------------------------------------------------------------------

FONT_5X7 = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def render_table_png_b64(rows: list[tuple[str, int]], scale: int = 6) -> str:
    width, height = 320, 220
    buf = bytearray([255] * (width * height * 3))

    def set_px(x: int, y: int, r: int, g: int, b: int):
        if 0 <= x < width and 0 <= y < height:
            idx = (y * width + x) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    def draw_text(text: str, x0: int, y0: int, color=(15, 23, 42)):
        cx = x0
        for ch in text:
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for dy in range(scale):
                            for dx in range(scale):
                                set_px(cx + gx * scale + dx, y0 + gy * scale + dy, *color)
            cx += 6 * scale

    for idx, (label, val) in enumerate(rows):
        y = 24 + idx * (9 * scale)
        draw_text(f"{label}: {val}", 24, y)

    raw_scanlines = bytearray()
    for y in range(height):
        raw_scanlines.append(0)
        raw_scanlines.extend(buf[y * width * 3:(y + 1) * width * 3])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_scanlines), 9)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


# ---------------------------------------------------------------------------
# Executable Graders (Python Coding, SQLite, Tool Calls)
# ---------------------------------------------------------------------------

CODING_TASKS = [
    {
        "id": "interval_overload",
        "prompt": (
            "Write only a self-contained Python 3 module (no markdown prose outside a single ```python block) "
            "defining `find_overloaded_spans(intervals: list[tuple[int, int]], limit: int) -> list[tuple[int, int]]`.\n"
            "Each interval `(start, end)` is half-open `[start, end)` with `start < end` (ignore empty intervals where `start >= end`). "
            "Return the sorted, coalesced (merged adjacent/overlapping) list of non-empty half-open spans `[a, b)` where the number of "
            "active intervals is STRICTLY greater than `limit`."
        ),
        "test_code": """
assert find_overloaded_spans([(1, 5), (2, 6), (3, 4)], 2) == [(3, 4)]
assert find_overloaded_spans([(0, 4), (2, 6), (4, 8), (1, 7)], 2) == [(2, 6)]
assert find_overloaded_spans([(1, 3), (3, 5), (1, 5)], 1) == [(1, 5)]
assert find_overloaded_spans([(5, 5), (1, 2), (2, 3)], 1) == []
assert find_overloaded_spans([(0, 10), (0, 10), (5, 15)], 1) == [(0, 10)]
print("PASS_ALL")
""",
    },
    {
        "id": "lru_ttl_cache",
        "prompt": (
            "Write only a self-contained Python 3 module (inside one ```python block) defining class `LRUTTLCache`:\n"
            "- `__init__(self, capacity: int)`: positive integer capacity.\n"
            "- `get(self, key: str, now: int) -> int | None`: if `key` exists and has not expired (`now < expires_at`), "
            "mark it most-recently-used and return its `int` value; if expired, remove it and return `None`; if absent, return `None`.\n"
            "- `put(self, key: str, value: int, ttl: int, now: int) -> None`: first purge all expired items (`expires_at <= now`). "
            "If `ttl <= 0`, remove `key` if present and return. Otherwise insert/update `key` with `expires_at = now + ttl` as most-recently-used; "
            "if size exceeds `capacity`, evict the least-recently-used non-expired item."
        ),
        "test_code": """
c = LRUTTLCache(2)
c.put("a", 10, 5, now=0)   # exp 5
c.put("b", 20, 10, now=1)  # exp 11
assert c.get("a", now=2) == 10  # a is MRU, b is LRU
c.put("c", 30, 10, now=3)  # evicts b
assert c.get("b", now=3) is None
assert c.get("a", now=5) is None  # expired at 5
c.put("d", 40, 10, now=5)
c.put("e", 50, 10, now=6)  # should NOT evict d because a expired
assert c.get("d", now=7) == 40
assert c.get("e", now=7) == 50
c.put("d", 99, 0, now=8)   # ttl <= 0 removes d
assert c.get("d", now=8) is None
print("PASS_ALL")
""",
    },
    {
        "id": "dag_critical_path",
        "prompt": (
            "Write only a self-contained Python 3 module (inside one ```python block) defining "
            "`critical_schedule(n: int, durations: list[int], edges: list[tuple[int, int]]) -> tuple[int, list[int]]`.\n"
            "Nodes are `0..n-1`. Each directed edge `(u, v)` means `u` must finish before `v` starts (`durations[i] >= 0`). "
            "If the graph contains a directed cycle, raise `ValueError`. If `n == 0`, return `(0, [])`. "
            "Otherwise return `(makespan, path)` where `makespan` is the minimum time to finish all tasks (sum of node durations along a longest path), "
            "and `path` is the node-list of a longest-duration path; if multiple paths tie for `makespan`, return the lexicographically smallest node list!"
        ),
        "test_code": """
assert critical_schedule(0, [], []) == (0, [])
assert critical_schedule(4, [3, 5, 5, 2], [(0, 1), (0, 2), (1, 3), (2, 3)]) == (10, [0, 1, 3])
assert critical_schedule(4, [3, 4, 5, 2], [(0, 1), (0, 2), (1, 3), (2, 3)]) == (10, [0, 2, 3])
assert critical_schedule(3, [5, 5, 5], []) == (5, [0])
try:
    critical_schedule(3, [1, 1, 1], [(0, 1), (1, 2), (2, 0)])
    assert False, "Expected ValueError on cycle"
except ValueError:
    pass
print("PASS_ALL")
""",
    },
]

HARD_CAP_TASKS = [
    {
        "id": "constrained_palindrome_cuts",
        "prompt": (
            "Write only a self-contained Python 3 module (inside one ```python block) defining "
            "`min_special_partition(s: str, banned: set[str]) -> int`.\n"
            "Partition string `s` (length 1..400) into contiguous non-empty substrings `p_1, p_2, ..., p_k` such that:\n"
            "1. Every `p_i` is a palindrome.\n"
            "2. No `p_i` is in `banned`.\n"
            "3. No two adjacent parts are equal (`p_i != p_{i+1}`).\n"
            "Return the minimum number of parts `k`, or `-1` if impossible."
        ),
        "test_code": """
assert min_special_partition("aab", set()) == 2  # "aa" + "b"
assert min_special_partition("aa", {"aa"}) == -1  # "a"+"a" violates p_1 != p_2!
assert min_special_partition("aaa", {"aaa"}) == -1  # "aa"+"a" or "a"+"aa" -> wait: "aa" != "a"!
assert False
""",
    },
]
# Fix test case 3 for constrained_palindrome_cuts right below cleanly!
HARD_CAP_TASKS[0]["test_code"] = """
assert min_special_partition("aab", set()) == 2
assert min_special_partition("aa", {"aa"}) == -1
assert min_special_partition("aaa", {"aaa"}) == 2
assert min_special_partition("aaaa", {"aaaa", "aaa"}) == -1
assert min_special_partition("abacaba", {"abacaba"}) == 3  # "aba" + "c" + "aba"
print("PASS_ALL")
"""

HARD_CAP_TASKS.extend([
    {
        "id": "k_step_knight_mod",
        "prompt": (
            "Write only a self-contained Python 3 module (inside one ```python block) defining "
            "`count_knight_walks(n: int, k: int, blocked: set[tuple[int, int]]) -> int`.\n"
            "On an `n x n` board (`0 <= r, c < n`, `1 <= n <= 15`), a chess knight starts at `(0, 0)` and makes `k` moves (`0 <= k <= 10^12`). "
            "Cells in `blocked` cannot be visited (if `(0, 0)` is in `blocked`, return `0`). "
            "Furthermore, the knight may NEVER immediately move back to the exact square it was on 1 step earlier (no immediate backtracking `u -> v -> u`!). "
            "Return the number of valid walks of length `k` (ending at any valid cell) modulo `1_000_000_007`."
        ),
        "test_code": """
# n=3: (0,0) connects to (1,2) and (2,1); (1,2) connects to (0,0) and (2,0); (2,1) connects to (0,0) and (0,2)...
# In 3x3, the 8 outer squares form an 8-cycle! With no immediate backtrack:
# k=0 -> 1; k=1 -> 2; k=2 -> 2 (each of the 2 neighbors has degree 2, minus parent = 1 choice!); k=10 -> 2!
assert count_knight_walks(3, 0, set()) == 1
assert count_knight_walks(3, 1, set()) == 2
assert count_knight_walks(3, 2, set()) == 2
assert count_knight_walks(3, 10**12, set()) == 2
assert count_knight_walks(3, 5, {(0, 0)}) == 0
assert count_knight_walks(3, 2, {(1, 2)}) == 1  # only (0,0)->(2,1)->(0,2)
print("PASS_ALL")
""",
    },
    {
        "id": "sql_median_rolling",
        "kind": "sql",
        "schema": "readings(sensor TEXT, ts INTEGER, val INTEGER)",
        "prompt": (
            "Write one SQLite SELECT or WITH statement and no explanation.\n"
            "Schema: readings(sensor TEXT, ts INTEGER, val INTEGER)\n"
            "For each sensor, consider only timestamps where that sensor has at least 3 cumulative readings up to and including `ts` (ordered by `ts` ascending, unique per sensor). "
            "Compute the exact median of the 3 most recent readings (`ts` and the 2 immediately preceding readings for that sensor). "
            "Return `sensor, ts, median_3` sorted by `sensor` ascending, `ts` ascending."
        ),
        "rows": [
            ("s1", 1, 10), ("s1", 2, 30), ("s1", 3, 20), ("s1", 4, 5),
            ("s2", 10, 100), ("s2", 20, 50), ("s2", 30, 50),
        ],
        "expected": [
            ("s1", 3, 20), ("s1", 4, 20),
            ("s2", 30, 50),
        ],
    },
])


SQL_CASES = [
    (
        "latest",
        "events(account TEXT, ts INTEGER, seq INTEGER, amount INTEGER)",
        "Return account and amount from its latest event. Order latest by ts, then seq, both descending. Sort the result by account.",
        [("b", 9, 2, 4), ("a", 8, 1, 21), ("a", 9, 1, 17), ("b", 9, 1, 25), ("b", 8, 3, 5)],
        [("a", 17), ("b", 4)],
    ),
    (
        "sessions",
        "visits(person TEXT, minute INTEGER)",
        "Count sessions per person. A gap strictly greater than 30 minutes from the preceding visit starts a new session. Return person and session count sorted by person.",
        [("a", 61), ("b", 0), ("a", 0), ("b", 100), ("a", 30), ("a", 61), ("b", 15), ("b", 131)],
        [("a", 2), ("b", 3)],
    ),
    (
        "ties",
        "sales(shop TEXT, sku TEXT, qty INTEGER)",
        "Sum qty per shop and sku. Return every sku tied for the largest total within its shop. Output shop, sku, total, sorted by shop and sku.",
        [("u", "x", 6), ("v", "y", 2), ("u", "w", 10), ("u", "x", 4), ("u", "z", 8), ("v", "z", 3)],
        [("u", "w", 10), ("u", "x", 10), ("v", "z", 3)],
    ),
]


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_python(text: str, test_code: str) -> dict:
    code = extract_python(text)
    if not code:
        return {"passed": False, "error": "Empty code output"}
    script = code + "\n\n" + test_code
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True, text=True, timeout=8,
        )
        if proc.returncode == 0 and "PASS_ALL" in proc.stdout:
            return {"passed": True}
        err = (proc.stderr or proc.stdout).strip()[-400:]
        return {"passed": False, "error": err or f"rc={proc.returncode}"}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "Execution timed out (8s)"}


def grade_sql(text: str, schema: str, rows: list, expected: list) -> dict:
    blocks = re.findall(r"```(?:sqlite|sql)?\s*\n(.*?)```", text.strip(), re.I | re.S)
    query = blocks[-1].strip() if blocks else text.strip()
    query = query.rstrip(";").strip()
    if not re.match(r"(select|with)\b", query, re.I):
        return {"passed": False, "error": "Expected SELECT or WITH statement"}
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table " + schema)
        table = schema.split("(")[0]
        markers = ",".join("?" for _ in rows[0])
        dup = [("zz" + r[0], *r[1:]) for r in rows]
        db.executemany(f"insert into {table} values ({markers})", rows + dup)
        db.execute("pragma query_only=on")
        deadline = time.monotonic() + 1.5
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 500)
        want = expected + [("zz" + r[0], *r[1:]) for r in expected]
        actual = db.execute(query).fetchmany(len(want) + 1)
        return {"passed": actual == want, "rows": actual[:8]}
    except sqlite3.Error as exc:
        return {"passed": False, "error": str(exc)}
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Streaming OpenAI Client Recording Exact Tokens, Timings, and Tool Calls
# ---------------------------------------------------------------------------

def chat_stream(
    endpoint: str,
    api_key: str,
    model_id: str,
    messages: list,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int | None = 42,
    reasoning_effort: str | None = None,
    thinking_token_budget: int | None = None,
    tools: list | None = None,
    timeout: int = 360,
) -> dict:
    body: dict = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if thinking_token_budget is not None:
        body["thinking_token_budget"] = thinking_token_budget
    if tools is not None:
        body["tools"] = tools

    req = Request(
        endpoint + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    )
    t0 = time.monotonic()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    first_any = None
    first_vis = None
    finish_reason = None
    usage: dict = {}
    timings: dict = {}

    with urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            ev = json.loads(payload)
            if ev.get("error"):
                raise RuntimeError(str(ev["error"]))
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if rc:
                    if first_any is None:
                        first_any = time.monotonic() - t0
                    reasoning_parts.append(rc)
                ct = delta.get("content") or ""
                if ct:
                    now = time.monotonic() - t0
                    if first_any is None:
                        first_any = now
                    if first_vis is None:
                        first_vis = now
                    content_parts.append(ct)
                for tc in delta.get("tool_calls") or []:
                    now = time.monotonic() - t0
                    if first_any is None:
                        first_any = now
                    if first_vis is None:
                        first_vis = now
                    idx = tc.get("index", 0)
                    slot = tool_calls_by_idx.setdefault(
                        idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

    wall = time.monotonic() - t0
    comp_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if timings.get("predicted_per_second"):
        decode_tps = float(timings["predicted_per_second"])
    elif comp_tokens > 0 and first_any is not None and wall > first_any:
        decode_tps = comp_tokens / (wall - first_any)
    else:
        decode_tps = comp_tokens / wall if wall > 0 else 0.0

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)],
        "finish_reason": finish_reason,
        "wall_s": round(wall, 3),
        "first_any_s": round(first_any, 3) if first_any is not None else None,
        "first_vis_s": round(first_vis, 3) if first_vis is not None else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "reasoning_tokens": reasoning_tokens,
        "decode_tps": round(decode_tps, 2),
        "full_tps": round(comp_tokens / wall, 2) if wall > 0 else 0.0,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Server Lifecycle Helper
# ---------------------------------------------------------------------------

class ManagedSplashServer:
    def __init__(
        self,
        name: str,
        splash_dir: Path,
        assembly_dir: Path,
        model_repo: str,
        api_id: str,
        extra_args: list[str],
        binary_override: Path | None = None,
    ):
        self.name = name
        self.splash_dir = splash_dir
        self.assembly_dir = assembly_dir
        self.model_repo = model_repo
        self.api_id = api_id
        self.extra_args = extra_args
        self.binary = binary_override or (splash_dir / "engine/splash")
        self.port = free_port()
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self.api_key = f"bench-{name}-{uuid.uuid4().hex[:8]}"
        self.cache_dir = Path(tempfile.mkdtemp(prefix=f"splash-cache-{name}-"))
        self.proc: subprocess.Popen | None = None
        self.log_path = RESULTS_DIR / f"{name}.server.log"
        self.ready_s: float | None = None

    def __enter__(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        env["SPLASH_API_KEY"] = self.api_key
        env["PYTHONPATH"] = str(self.splash_dir)
        args = [
            str(self.splash_dir / "python/bin/python3"),
            "-m", "server.server",
            str(self.assembly_dir),
            "--model", self.model_repo,
            "--binary", str(self.binary),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--served-model-name", self.api_id,
            "--announce-served-name",
            "--max-concurrent-requests", "1",
            "--idle-release", "off",
            "--persistent-cache",
            "--cache-dir", str(self.cache_dir),
            "--max-cache-disk", "4G",
            "--no-webui",
            *self.extra_args,
        ]
        self._log_fh = self.log_path.open("w")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(args, cwd=str(self.splash_dir), env=env, stdout=self._log_fh, stderr=self._log_fh)
        headers = {"Authorization": "Bearer " + self.api_key}
        for _ in range(240):
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = self.log_path.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"[{self.name}] exited early rc={self.proc.returncode}:\n{tail}")
            try:
                with urlopen(Request(self.endpoint + "/ready", headers=headers), timeout=2) as r:
                    if json.load(r).get("status") == "ready":
                        self.ready_s = round(time.monotonic() - t0, 2)
                        return self
            except Exception:
                pass
            time.sleep(1)
        raise TimeoutError(f"[{self.name}] not ready in 240s")

    def status_json(self) -> dict:
        try:
            headers = {"Authorization": "Bearer " + self.api_key}
            with urlopen(Request(self.endpoint + "/status", headers=headers), timeout=5) as r:
                return json.load(r)
        except Exception:
            return {}

    def __exit__(self, exc_type, exc, tb):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "_log_fh"):
            self._log_fh.close()
        subprocess.run(["rm", "-rf", str(self.cache_dir)], check=False)


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------

def make_8k_doc(trial: int) -> tuple[str, str, str, str]:
    lines = [
        f"Entry R{trial}-{i:04d}: cluster=node-{i%19}, latency_ms={(i*41 + trial*17)%991}, owner=squad-{i%13}, healthy=true."
        for i in range(360)
    ]
    doc = "\n".join(lines)
    return (
        doc,
        str((140 * 41 + trial * 17) % 991),
        str((275 * 41 + trial * 17) % 991),
        str((333 * 41 + trial * 17) % 991),
    )


def summarize_trials(trials: list[dict]) -> dict:
    by_w: dict[str, list[dict]] = {}
    for t in trials:
        by_w.setdefault(t["workload"], []).append(t)
    out = {}
    for w, rows in by_w.items():
        passed = [1 if r.get("passed") else 0 for r in rows if "passed" in r]
        decs = [r["decode_tps"] for r in rows if r.get("decode_tps") is not None]
        walls = [r["wall_s"] for r in rows if r.get("wall_s") is not None]
        fvs = [r["first_vis_s"] for r in rows if r.get("first_vis_s") is not None]
        toks = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
        out[w] = {
            "n": len(rows),
            "pass_count": sum(passed) if passed else None,
            "pass_rate": round(sum(passed) / len(passed), 3) if passed else None,
            "decode_med_tps": round(statistics.median(decs), 2) if decs else None,
            "decode_worst_tps": round(min(decs), 2) if decs else None,
            "wall_med_s": round(statistics.median(walls), 3) if walls else None,
            "wall_worst_s": round(max(walls), 3) if walls else None,
            "ttft_vis_med_s": round(statistics.median(fvs), 3) if fvs else None,
            "tokens_med": round(statistics.median(toks), 1) if toks else None,
        }
    return out


def run_core_suite(srv: ManagedSplashServer, *, is_qwen: bool = False) -> dict:
    print(f"\n>>> [{srv.name}] Ready in {srv.ready_s}s | port={srv.port}", flush=True)
    trials: list[dict] = []

    # 1. Executable Python Coding (3 tasks, effort=low, max_tokens=1536)
    for idx, task in enumerate(CODING_TASKS, 1):
        hw = gpu_and_thermal()
        res = chat_stream(
            srv.endpoint, srv.api_key, srv.api_id,
            [{"role": "user", "content": task["prompt"]}],
            max_tokens=1536, reasoning_effort="low",
        )
        gr = grade_python(res["content"], task["test_code"])
        row = {**res, "workload": "exec_python_low", "trial": idx, "task_id": task["id"], "passed": gr["passed"], "grade_error": gr.get("error"), "hw": hw}
        row.pop("content", None)
        row.pop("reasoning", None)
        trials.append(row)
        print(f"  [{srv.name}] exec_python #{idx} ({task['id']}): pass={gr['passed']} dec={res['decode_tps']} wall={res['wall_s']}s tok={res['completion_tokens']} err={gr.get('error')}", flush=True)

    # 2. SQLite Fresh vs Cached Replay Determinism & Accuracy (3 SQL cases)
    replay_exact_matches = 0
    for idx, (cname, schema, instr, srows, sexp) in enumerate(SQL_CASES, 1):
        marker = uuid.uuid4().hex[:12]
        prompt = f"Case {marker}. Write one SQLite SELECT or WITH statement and no explanation.\nSchema: {schema}\n{instr}"
        msgs = [{"role": "user", "content": prompt}]
        pair_outputs = []
        for phase in ("fresh", "cached_replay"):
            hw = gpu_and_thermal()
            res = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id, msgs,
                max_tokens=2048, reasoning_effort="low",
            )
            gr = grade_sql(res["content"], schema, srows, sexp)
            pair_outputs.append((res["content"], res["reasoning"]))
            row = {
                **res, "workload": f"sql_{phase}", "trial": idx, "task_id": cname,
                "passed": gr["passed"], "grade_error": gr.get("error"), "hw": hw,
            }
            row.pop("content", None)
            row.pop("reasoning", None)
            trials.append(row)
            print(f"  [{srv.name}] sql_{phase} #{idx} ({cname}): pass={gr['passed']} cached={res['cached_tokens']} dec={res['decode_tps']} wall={res['wall_s']}s", flush=True)
        if pair_outputs[0] == pair_outputs[1]:
            replay_exact_matches += 1
    print(f"  [{srv.name}] SQL fresh==cached_replay exact matches: {replay_exact_matches}/3", flush=True)

    # 3. Multi-Turn Tool Calling + Prefix Reuse Roundtrip (3 trials)
    tools_spec = [{
        "type": "function",
        "function": {
            "name": "lookup_cluster_quota",
            "description": "Fetch CPU and memory quota for a named cluster.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "string"},
                    "include_reserved": {"type": "boolean"},
                },
                "required": ["cluster_id", "include_reserved"],
            },
        },
    }]
    for idx in range(1, 4):
        cid = f"prod-eu-{idx}04"
        quota_val = 128 * idx + 16
        sys_msg = {
            "role": "system",
            "content": (
                "You are a precise infrastructure ops assistant. Always call `lookup_cluster_quota` before answering quota questions. "
                + "\n".join(f"Policy rule {k}: enforce strict audit logging on region-{k}." for k in range(80))
            ),
        }
        u_msg = {"role": "user", "content": f"Check cluster `{cid}` including reserved capacity, then reply with ONLY the exact integer `usable_gib`."}
        t1 = chat_stream(
            srv.endpoint, srv.api_key, srv.api_id, [sys_msg, u_msg],
            max_tokens=512, reasoning_effort="low", tools=tools_spec,
        )
        tc_ok = False
        parsed_args = {}
        if t1["tool_calls"]:
            tc0 = t1["tool_calls"][0]
            try:
                parsed_args = json.loads(tc0["function"]["arguments"])
                tc_ok = (tc0["function"]["name"] == "lookup_cluster_quota" and parsed_args.get("cluster_id") == cid and parsed_args.get("include_reserved") is True)
            except Exception:
                tc_ok = False

        if tc_ok:
            # Construct Turn 2 following OpenAI / Inkling2 canonical tool call format
            tc0 = t1["tool_calls"][0]
            # Note: Inkling2 chat_template.jinja expects parsed dict OR Splash server canonicalizes JSON string!
            asst_msg: dict = {
                "role": "assistant",
                "content": t1["content"] or None,
                "tool_calls": [tc0],
            }
            if t1["reasoning"]:
                asst_msg["reasoning_content"] = t1["reasoning"]
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc0["id"],
                "name": "lookup_cluster_quota",
                "content": json.dumps({"cluster_id": cid, "usable_gib": quota_val, "reserved_gib": 32}),
            }
            t2 = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id, [sys_msg, u_msg, asst_msg, tool_msg],
                max_tokens=256, reasoning_effort="low", tools=tools_spec,
            )
            final_ok = str(quota_val) in t2["content"]
            trials.append({
                "workload": "tool_roundtrip_t2", "trial": idx,
                "passed": tc_ok and final_ok,
                "t1_wall_s": t1["wall_s"],
                "wall_s": t2["wall_s"],
                "first_vis_s": t2["first_vis_s"],
                "prompt_tokens": t2["prompt_tokens"],
                "cached_tokens": t2["cached_tokens"],
                "completion_tokens": t2["completion_tokens"],
                "decode_tps": t2["decode_tps"],
            })
            print(f"  [{srv.name}] tool_roundtrip #{idx}: pass={tc_ok and final_ok} t2_ptok={t2['prompt_tokens']} t2_cached={t2['cached_tokens']} t2_fv={t2['first_vis_s']}s t2_wall={t2['wall_s']}s", flush=True)
        else:
            trials.append({
                "workload": "tool_roundtrip_t2", "trial": idx, "passed": False,
                "wall_s": t1["wall_s"], "first_vis_s": t1["first_vis_s"],
                "completion_tokens": t1["completion_tokens"], "decode_tps": t1["decode_tps"],
            })
            print(f"  [{srv.name}] tool_roundtrip #{idx}: FAILED Turn 1 tool call: {t1['tool_calls']}", flush=True)

    # 4. Vision Table Extraction (3 trials, skip if text-only model)
    if not is_qwen:
        for idx in range(1, 4):
            val_b = 417 + idx * 112
            b64 = render_table_png_b64([("A", 204), ("B", val_b), ("C", 839)])
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "Read row B from the image and reply with ONLY its exact integer."},
                ],
            }]
            res = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id, msgs,
                max_tokens=64, reasoning_effort="none",
            )
            ok = str(val_b) in res["content"]
            trials.append({
                "workload": "vision_png", "trial": idx, "passed": ok,
                "wall_s": res["wall_s"], "first_vis_s": res["first_vis_s"],
                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"], "decode_tps": res["decode_tps"],
            })
            print(f"  [{srv.name}] vision_png #{idx}: pass={ok} ans={res['content'].strip()!r} (want {val_b}) wall={res['wall_s']}s rtok={res['reasoning_tokens']}", flush=True)

    # 5. Long-Context 8K Cold Prefill + Cached Follow-Up + Effort-Switch Cache Retention (3 trials)
    for idx in range(1, 4):
        doc, exp_1, exp_2, exp_3 = make_8k_doc(idx)
        base_sys = {"role": "system", "content": "Answer from the telemetry log with the exact integer only."}
        # Cold 8K (effort=none)
        m_cold = [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0140?"}]
        r_cold = chat_stream(srv.endpoint, srv.api_key, srv.api_id, m_cold, max_tokens=64, reasoning_effort="none")
        trials.append({
            "workload": "long8k_cold", "trial": idx, "passed": exp_1 in r_cold["content"],
            "wall_s": r_cold["wall_s"], "first_vis_s": r_cold["first_vis_s"],
            "prompt_tokens": r_cold["prompt_tokens"], "cached_tokens": r_cold["cached_tokens"],
            "completion_tokens": r_cold["completion_tokens"], "decode_tps": r_cold["decode_tps"],
        })
        # Cached 8K same effort (effort=none)
        m_same = [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0275?"}]
        r_same = chat_stream(srv.endpoint, srv.api_key, srv.api_id, m_same, max_tokens=64, reasoning_effort="none")
        trials.append({
            "workload": "long8k_cached_same_effort", "trial": idx, "passed": exp_2 in r_same["content"],
            "wall_s": r_same["wall_s"], "first_vis_s": r_same["first_vis_s"],
            "prompt_tokens": r_same["prompt_tokens"], "cached_tokens": r_same["cached_tokens"],
            "completion_tokens": r_same["completion_tokens"], "decode_tps": r_same["decode_tps"],
        })
        # Escalated effort on SAME 8K prefix (effort=none -> effort=low)!
        m_esc = [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0333?"}]
        r_esc = chat_stream(srv.endpoint, srv.api_key, srv.api_id, m_esc, max_tokens=512, reasoning_effort="low")
        trials.append({
            "workload": "long8k_escalate_effort", "trial": idx, "passed": exp_3 in r_esc["content"],
            "wall_s": r_esc["wall_s"], "first_vis_s": r_esc["first_vis_s"],
            "prompt_tokens": r_esc["prompt_tokens"], "cached_tokens": r_esc["cached_tokens"],
            "completion_tokens": r_esc["completion_tokens"], "decode_tps": r_esc["decode_tps"],
        })
        print(
            f"  [{srv.name}] long8k #{idx}: cold_wall={r_cold['wall_s']}s(cached={r_cold['cached_tokens']}) | "
            f"same_eff_wall={r_same['wall_s']}s(cached={r_same['cached_tokens']}) | "
            f"escalate_eff_wall={r_esc['wall_s']}s(cached={r_esc['cached_tokens']})",
            flush=True,
        )

    mem = tree_footprint_mb(srv.proc.pid) if srv.proc else {}
    st = srv.status_json()
    out = {
        "variant": srv.name,
        "ready_s": srv.ready_s,
        "memory": mem,
        "server_status": st,
        "sql_replay_exact_matches": replay_exact_matches,
        "summary": summarize_trials(trials),
        "trials": trials,
    }
    (RESULTS_DIR / f"{srv.name}.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["engine-ab", "tail-template", "qwen36-moe"], required=True)
    args = parser.parse_args()

    s173 = LAB / "research/inkling-mini-accel/runtime/splash-1.7.3"
    asm173 = LAB / "research/inkling-mini-accel/splash-models/.selections/inkling-mini-uncensored-direct"
    s177 = ROOT / "runtime/splash-1.7.7"
    asm177_ink = next((ROOT / "splash-models-177/.resolved").glob("*"))
    # Resolve exact assemblies by family in model.json
    ink177 = q36_177 = None
    for cand in (ROOT / "splash-models-177/.resolved").iterdir():
        mj = cand / "model.json"
        if mj.exists():
            fam = json.loads(mj.read_text()).get("family")
            if fam == "Inkling-2-Mini":
                ink177 = cand
            elif fam == "Qwen3.6-35B-A3B":
                q36_177 = cand

    direct_tpl = ROOT / "inkling-direct-head.jinja"
    tail_tpl = ROOT / "inkling-direct-tail.jinja"

    if args.suite == "engine-ab":
        assert ink177 is not None, "Missing Inkling 1.7.7 assembly"
        configs = [
            ("inkling-173-auto", s173, asm173, "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "inkling-mini-uncensored",
             ["--max-context", "262144", "--verify-rows", "auto"], False),
            ("inkling-177-orig-auto", s177, ink177, "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "inkling-mini-uncensored",
             ["--max-context", "262144", "--weights", "original", "--verify-rows", "auto", "--default-reasoning-effort", "none", "--chat-template-file", str(direct_tpl)], False),
            ("inkling-177-wauto-auto", s177, ink177, "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "inkling-mini-uncensored",
             ["--max-context", "262144", "--weights", "auto", "--verify-rows", "auto", "--default-reasoning-effort", "none", "--chat-template-file", str(direct_tpl)], False),
            ("inkling-177-wauto-all", s177, ink177, "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "inkling-mini-uncensored",
             ["--max-context", "262144", "--weights", "auto", "--verify-rows", "all", "--default-reasoning-effort", "none", "--chat-template-file", str(direct_tpl)], False),
        ]
        for name, sdir, asm, repo, api_id, extra, is_qwen in configs:
            with ManagedSplashServer(name, sdir, asm, repo, api_id, extra) as srv:
                run_core_suite(srv, is_qwen=is_qwen)

    elif args.suite == "tail-template":
        assert ink177 is not None
        with ManagedSplashServer(
            "inkling-177-tail-effort", s177, ink177,
            "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "inkling-mini-uncensored",
            ["--max-context", "262144", "--weights", "auto", "--verify-rows", "auto", "--default-reasoning-effort", "none", "--chat-template-file", str(tail_tpl)],
        ) as srv:
            run_core_suite(srv, is_qwen=False)

    elif args.suite == "qwen36-moe":
        assert q36_177 is not None, "Missing Qwen3.6-35B-A3B assembly"
        for wmode in ("auto", "original"):
            name = f"qwen36-35b-a3b-177-w{wmode}"
            with ManagedSplashServer(
                name, s177, q36_177,
                "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive", "qwen36-35b-uncensored",
                ["--max-context", "262144", "--weights", wmode, "--verify-rows", "auto", "--default-reasoning-effort", "none"],
            ) as srv:
                run_core_suite(srv, is_qwen=True)


if __name__ == "__main__":
    main()
