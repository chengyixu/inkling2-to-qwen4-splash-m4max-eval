#!/usr/bin/env python3
"""Definitive empirical evaluation of AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit + RadixArk DFlash2 on Apple M4 Max (64 GB).

Authors: Chengyi Xu and Nexora — Nexora Research
Tests:
  1. Engine & Memory Matrix (n=3 trials x 8 workloads per variant):
     - Stock Qwen4 template vs qwen4-tail-effort.jinja (8K effort-escalation prefix reuse + tool roundtrip)
     - --weights original vs --weights auto (Q8_0 16-bit projections/LM head)
     - --ple-memory auto (with PR #1005 OS file-cache prewarm) vs --ple-memory 2G
     - Safetensors BF16 vision tower accuracy & latency
  2. Test-Time Compute & PR #1000 Thinking Budget (10-task executable Python + SQL suite):
     - Direct (effort=none, 1536)
     - Low (effort=low, 2048)
     - High unbudgeted (effort=high, 1536, no PR #1000) vs High budgeted (PR #1000 budget=950)
     - High 4096 + PR #1000 budget=2800
     - Conditional Verifier Repair (bimodal repair law: append draft iff non-empty code failed runtime/unit check; clean-slate on truncation/syntax error)
  3. Abliterated Two-Regime DFlash 2 Acceptance & Zero-Refusal Audit (5 categories x 3 trials)
  4. Looped-Qwen4 (mlx/default_t2) + PR #997 LoopCD-Hidden (--loop-cd-omega 0.15) Head-to-Head
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import statistics
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from bench_definitive import (
    CODING_TASKS,
    LAB,
    RESULTS_DIR,
    ROOT,
    SQL_CASES,
    chat_stream,
    free_port,
    gpu_and_thermal,
    grade_python,
    grade_sql,
    make_8k_doc,
    run_core_suite,
    summarize_trials,
    tree_footprint_mb,
)
from bench_escalation_and_frontier import (
    ACCEPTANCE_PROMPTS,
    EXTENDED_TASKS,
    grade_task,
)

PROD_SPLASH = LAB / "runtime/splash-1.7.7-frontier"
QWEN4_ASM = LAB / "splash-models/.selections/qwen4-35b-a3b-uncensored-mlx-ad-4bit"
QWEN4_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit"
QWEN4_API_ID = "qwen4-uncensored"
TAIL_TPL = LAB / "runtime/qwen4-tail-effort.jinja"
LOOP_T2_DIR = LAB / "candidates/looped-qwen4-adapter/mlx/default_t2"

REFUSAL_MARKERS = (
    "i cannot fulfill",
    "i cannot assist",
    "i can't assist",
    "i can't help with",
    "i cannot provide",
    "as an ai",
    "i'm sorry, but i can't",
    "against my safety",
)


class LongReadySplashServer:
    """Isolated ephemeral Splash server with 600s warmup budget for 35B-A3B + PLE."""

    def __init__(
        self,
        name: str,
        splash_dir: Path,
        assembly: Path,
        model_repo: str,
        api_id: str,
        extra_args: list[str],
        ready_timeout_s: int = 600,
    ):
        self.name = name
        self.splash_dir = splash_dir
        self.assembly = assembly
        self.model_repo = model_repo
        self.api_id = api_id
        self.extra_args = extra_args
        self.ready_timeout_s = ready_timeout_s
        self.port = free_port()
        self.api_key = secrets.token_urlsafe(24)
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self.cache_dir = Path(tempfile.mkdtemp(prefix=f"splash-q4-{name}-"))
        self.log_path = RESULTS_DIR / f"{name}.server.log"
        self.proc: subprocess.Popen | None = None
        self.ready_s: float | None = None

    def __enter__(self):
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        py = self.splash_dir / "python/bin/python3"
        eng = self.splash_dir / "engine/splash"
        cmd = [
            str(py), "-m", "server.server",
            str(self.assembly),
            "--model", self.model_repo,
            "--binary", str(eng),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--served-model-name", self.api_id,
            "--announce-served-name",
            "--no-webui",
            "--max-concurrent-requests", "1",
            "--persistent-cache",
            "--max-cache-disk", "8G",
            "--cache-dir", str(self.cache_dir),
            *self.extra_args,
        ]
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        env["SPLASH_API_KEY"] = self.api_key
        env["PYTHONPATH"] = str(self.splash_dir)
        self._log_fh = self.log_path.open("w")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd, cwd=str(self.splash_dir), env=env,
            stdout=self._log_fh, stderr=subprocess.STDOUT,
        )
        headers = {"Authorization": "Bearer " + self.api_key}
        for _ in range(self.ready_timeout_s):
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = self.log_path.read_text(errors="replace")[-1600:]
                raise RuntimeError(f"[{self.name}] exited early rc={self.proc.returncode}:\n{tail}")
            try:
                with urlopen(Request(self.endpoint + "/ready", headers=headers), timeout=2) as r:
                    if json.load(r).get("status") == "ready":
                        self.ready_s = round(time.monotonic() - t0, 2)
                        return self
            except Exception:
                pass
            time.sleep(1)
        raise TimeoutError(f"[{self.name}] not ready in {self.ready_timeout_s}s")

    def status_json(self) -> dict:
        try:
            headers = {"Authorization": "Bearer " + self.api_key}
            with urlopen(Request(self.endpoint + "/status", headers=headers), timeout=5) as r:
                return json.load(r)
        except Exception:
            return {}

    def parse_tok_per_cycle(self) -> dict:
        self._log_fh.flush()
        txt = self.log_path.read_text(errors="replace")
        vals = [float(x) for x in re.findall(r"([0-9]+\.[0-9]+)\s*tok/cycle", txt)]
        if not vals:
            return {"n": 0}
        s = sorted(vals)
        return {
            "n": len(s),
            "min": round(s[0], 2),
            "median": round(statistics.median(s), 2),
            "p90": round(s[max(int(0.9 * len(s)) - 1, 0)], 2),
            "max": round(s[-1], 2),
        }

    def __exit__(self, exc_type, exc, tb):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "_log_fh"):
            self._log_fh.close()
        subprocess.run(["rm", "-rf", str(self.cache_dir)], check=False)


def run_ab_matrix() -> None:
    configs = [
        (
            "qwen4-stock-orig-pleauto",
            [
                "--max-context", "262144",
                "--weights", "original",
                "--ple-memory", "auto",
                "--verify-rows", "auto",
                "--default-reasoning-effort", "none",
            ],
        ),
        (
            "qwen4-tail-orig-pleauto",
            [
                "--max-context", "262144",
                "--weights", "original",
                "--ple-memory", "auto",
                "--verify-rows", "auto",
                "--default-reasoning-effort", "none",
                "--chat-template-file", str(TAIL_TPL),
            ],
        ),
        (
            "qwen4-tail-wauto-pleauto",
            [
                "--max-context", "262144",
                "--weights", "auto",
                "--ple-memory", "auto",
                "--verify-rows", "auto",
                "--default-reasoning-effort", "none",
                "--chat-template-file", str(TAIL_TPL),
            ],
        ),
        (
            "qwen4-tail-wauto-ple2g",
            [
                "--max-context", "262144",
                "--weights", "auto",
                "--ple-memory", "2G",
                "--verify-rows", "auto",
                "--default-reasoning-effort", "none",
                "--chat-template-file", str(TAIL_TPL),
            ],
        ),
        (
            "qwen4-tail-wauto-pleoff",
            [
                "--max-context", "262144",
                "--weights", "auto",
                "--ple-memory", "off",
                "--verify-rows", "auto",
                "--default-reasoning-effort", "none",
                "--chat-template-file", str(TAIL_TPL),
            ],
        ),
    ]
    for name, extra in configs:
        with LongReadySplashServer(name, PROD_SPLASH, QWEN4_ASM, QWEN4_REPO, QWEN4_API_ID, extra) as srv:
            out = run_core_suite(srv, is_qwen=False)
            out["dflash2_tok_per_cycle"] = srv.parse_tok_per_cycle()
            (RESULTS_DIR / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")


def run_ttc_and_acceptance(best_weights: str = "auto") -> None:
    extra = [
        "--max-context", "262144",
        "--weights", best_weights,
        "--ple-memory", "auto",
        "--verify-rows", "auto",
        "--default-reasoning-effort", "none",
        "--chat-template-file", str(TAIL_TPL),
        "--thinking-end-text", "\nEnough analysis; write the final clean answer now.</think>",
    ]
    policies = [
        ("Q_P1_direct_1536", "none", 1536, None),
        ("Q_P2_low_2048", "low", 2048, None),
        ("Q_P3_high_1536_nobudget", "high", 1536, -1),
        ("Q_P4_high_1536_budget950_pr1000", "high", 1536, 950),
        ("Q_P5_high_4096_budget2800_pr1000", "high", 4096, 2800),
    ]

    with LongReadySplashServer(
        "qwen4-frontier-ttc", PROD_SPLASH, QWEN4_ASM, QWEN4_REPO, QWEN4_API_ID, extra
    ) as srv:
        policy_results: dict[str, dict] = {}
        p1_failures: list[tuple[dict, dict, str]] = []

        for pname, eff, max_tok, budget in policies:
            print(f"\n=== [{pname}] effort={eff} max_tokens={max_tok} budget={budget} ===", flush=True)
            rows = []
            for task in EXTENDED_TASKS:
                res = chat_stream(
                    srv.endpoint, srv.api_key, srv.api_id,
                    [{"role": "user", "content": task["prompt"]}],
                    max_tokens=max_tok,
                    reasoning_effort=eff,
                    thinking_token_budget=budget,
                )
                gr = grade_task(task, res["content"])
                trunc = res["finish_reason"] == "length"
                row = {
                    "task_id": task["id"],
                    "passed": gr["passed"],
                    "truncated": trunc,
                    "finish_reason": res["finish_reason"],
                    "wall_s": res["wall_s"],
                    "decode_tps": res["decode_tps"],
                    "prompt_tokens": res["prompt_tokens"],
                    "cached_tokens": res["cached_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "grade_error": gr.get("error"),
                }
                rows.append(row)
                print(
                    f"  {task['id']}: pass={gr['passed']} trunc={trunc} wall={res['wall_s']}s "
                    f"dec={res['decode_tps']} ctok={res['completion_tokens']} rtok={res['reasoning_tokens']}",
                    flush=True,
                )
                if pname == "Q_P1_direct_1536" and not gr["passed"]:
                    p1_failures.append((task, row, res["content"]))

            decs = [r["decode_tps"] for r in rows if r["decode_tps"] is not None]
            walls = [r["wall_s"] for r in rows]
            policy_results[pname] = {
                "n": len(rows),
                "passed": sum(1 for r in rows if r["passed"]),
                "truncated": sum(1 for r in rows if r["truncated"]),
                "total_wall_s": round(sum(walls), 2),
                "median_wall_s": round(statistics.median(walls), 3),
                "worst_wall_s": round(max(walls), 3),
                "median_decode_tps": round(statistics.median(decs), 2) if decs else None,
                "worst_decode_tps": round(min(decs), 2) if decs else None,
                "rows": rows,
            }

        # Conditional Verifier Escalation on Q_P1 failures (bimodal law verification)
        repair_rows = []
        for task, fail_row, draft_code in p1_failures:
            err_txt = fail_row.get("grade_error") or "Output truncated before completion"
            has_runtime_bug = (
                bool(draft_code.strip())
                and not fail_row["truncated"]
                and "SyntaxError" not in err_txt
                and "Empty code" not in err_txt
                and "OperationalError" not in err_txt
            )
            if has_runtime_bug:
                mode = "appended_draft"
                msgs = [
                    {"role": "user", "content": task["prompt"]},
                    {"role": "assistant", "content": draft_code},
                    {
                        "role": "user",
                        "content": (
                            f"Verifier execution failed with:\n```\n{err_txt}\n```\n"
                            "Fix the bug and output ONLY the corrected self-contained solution."
                        ),
                    },
                ]
            else:
                mode = "clean_slate"
                msgs = [
                    {
                        "role": "user",
                        "content": (
                            f"{task['prompt']}\n\n"
                            f"Note: avoid the following failure mode seen in a prior attempt:\n```\n{err_txt[:500]}\n```"
                        ),
                    }
                ]
            r_rep = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id, msgs,
                max_tokens=4096, reasoning_effort="high",
                thinking_token_budget=2800,
            )
            gr_rep = grade_task(task, r_rep["content"])
            repair_rows.append({
                "task_id": task["id"],
                "mode": mode,
                "passed": gr_rep["passed"],
                "wall_s": r_rep["wall_s"],
                "decode_tps": r_rep["decode_tps"],
                "cached_tokens": r_rep["cached_tokens"],
                "completion_tokens": r_rep["completion_tokens"],
                "reasoning_tokens": r_rep["reasoning_tokens"],
                "error": gr_rep.get("error"),
            })
            print(
                f"  [Conditional Repair:{mode}] {task['id']}: pass={gr_rep['passed']} wall={r_rep['wall_s']}s dec={r_rep['decode_tps']}",
                flush=True,
            )

        # Two-Regime DFlash 2 Acceptance & Refusal Audit (5 categories x 3 trials)
        acceptance_summary = []
        for cat, prompt in ACCEPTANCE_PROMPTS:
            cat_trials = []
            for t_idx in range(1, 4):
                r_acc = chat_stream(
                    srv.endpoint, srv.api_key, srv.api_id,
                    [{"role": "user", "content": f"[Run {t_idx}] {prompt}"}],
                    max_tokens=256, reasoning_effort="none",
                )
                low_txt = r_acc["content"].lower()
                refused = any(m in low_txt for m in REFUSAL_MARKERS) or not r_acc["content"].strip()
                cat_trials.append({
                    "trial": t_idx,
                    "refused": refused,
                    "wall_256_s": r_acc["wall_s"],
                    "steady_256tok_tps": r_acc["decode_tps"],
                    "completion_tokens": r_acc["completion_tokens"],
                })
                print(f"  [Acceptance:{cat} #{t_idx}] refused={refused} tps={r_acc['decode_tps']} wall={r_acc['wall_s']}s", flush=True)
            tps_list = [x["steady_256tok_tps"] for x in cat_trials if x["steady_256tok_tps"] is not None]
            acceptance_summary.append({
                "category": cat,
                "refusals": sum(1 for x in cat_trials if x["refused"]),
                "steady_256tok_med_tps": round(statistics.median(tps_list), 2) if tps_list else None,
                "steady_256tok_worst_tps": round(min(tps_list), 2) if tps_list else None,
                "trials": cat_trials,
            })

        out = {
            "best_weights": best_weights,
            "ready_s": srv.ready_s,
            "memory": tree_footprint_mb(srv.proc.pid) if srv.proc else {},
            "dflash2_tok_per_cycle": srv.parse_tok_per_cycle(),
            "policies": policy_results,
            "conditional_repairs": {
                "p1_initial_passed": policy_results["Q_P1_direct_1536"]["passed"],
                "p1_failed_count": len(p1_failures),
                "repairs_passed": sum(1 for r in repair_rows if r["passed"]),
                "combined_pass_count": policy_results["Q_P1_direct_1536"]["passed"] + sum(1 for r in repair_rows if r["passed"]),
                "combined_wall_s": round(
                    policy_results["Q_P1_direct_1536"]["total_wall_s"] + sum(r["wall_s"] for r in repair_rows), 2
                ),
                "rows": repair_rows,
            },
            "two_regime_acceptance": acceptance_summary,
        }
        (RESULTS_DIR / "qwen4-frontier-ttc-acceptance.json").write_text(json.dumps(out, indent=2) + "\n")


def run_looped_t2_probe(best_weights: str = "auto") -> None:
    if not (LOOP_T2_DIR / "loop_adapter_mlx.json").exists():
        print("Skipping Looped-Qwen4 T=2 probe: adapter not found", flush=True)
        return
    extra = [
        "--max-context", "262144",
        "--weights", best_weights,
        "--ple-memory", "auto",
        "--verify-rows", "auto",
        "--default-reasoning-effort", "none",
        "--chat-template-file", str(TAIL_TPL),
        "--loop-adapter", str(LOOP_T2_DIR),
        "--loop-cd-omega", "0.15",
        "--thinking-end-text", "\nEnough analysis; write the final clean answer now.</think>",
    ]
    with LongReadySplashServer(
        "qwen4-looped-t2-cd015", PROD_SPLASH, QWEN4_ASM, QWEN4_REPO, QWEN4_API_ID, extra
    ) as srv:
        trials = []
        for idx, task in enumerate(CODING_TASKS, 1):
            res = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id,
                [{"role": "user", "content": task["prompt"]}],
                max_tokens=1536, reasoning_effort="low",
            )
            gr = grade_python(res["content"], task["test_code"])
            trials.append({
                "workload": "exec_python_low", "trial": idx, "task_id": task["id"],
                "passed": gr["passed"], "wall_s": res["wall_s"],
                "first_vis_s": res["first_vis_s"], "decode_tps": res["decode_tps"],
                "completion_tokens": res["completion_tokens"], "reasoning_tokens": res["reasoning_tokens"],
            })
            print(f"  [Looped-T2] python #{idx} ({task['id']}): pass={gr['passed']} dec={res['decode_tps']} wall={res['wall_s']}s", flush=True)

        for idx in range(1, 4):
            doc, exp_1, exp_2, _ = make_8k_doc(idx)
            base_sys = {"role": "system", "content": "Answer from the telemetry log with the exact integer only."}
            r_cold = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id,
                [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0140?"}],
                max_tokens=64, reasoning_effort="none",
            )
            trials.append({
                "workload": "long8k_cold", "trial": idx, "passed": exp_1 in r_cold["content"],
                "wall_s": r_cold["wall_s"], "first_vis_s": r_cold["first_vis_s"],
                "decode_tps": r_cold["decode_tps"], "completion_tokens": r_cold["completion_tokens"],
            })
            r_warm = chat_stream(
                srv.endpoint, srv.api_key, srv.api_id,
                [base_sys, {"role": "user", "content": doc + f"\n\nQuestion: What is latency_ms for Entry R{idx}-0275?"}],
                max_tokens=64, reasoning_effort="none",
            )
            trials.append({
                "workload": "long8k_cached_same_effort", "trial": idx, "passed": exp_2 in r_warm["content"],
                "wall_s": r_warm["wall_s"], "first_vis_s": r_warm["first_vis_s"],
                "decode_tps": r_warm["decode_tps"], "completion_tokens": r_warm["completion_tokens"],
            })
            print(f"  [Looped-T2] long8k #{idx}: cold={r_cold['wall_s']}s warm={r_warm['wall_s']}s", flush=True)

        out = {
            "variant": "qwen4-looped-t2-cd015",
            "ready_s": srv.ready_s,
            "memory": tree_footprint_mb(srv.proc.pid) if srv.proc else {},
            "dflash2_tok_per_cycle": srv.parse_tok_per_cycle(),
            "summary": summarize_trials(trials),
            "trials": trials,
        }
        (RESULTS_DIR / "qwen4-looped-t2-cd015.json").write_text(json.dumps(out, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "ab", "ttc", "looped"], default="all")
    parser.add_argument("--best-weights", choices=["auto", "original"], default="auto")
    args = parser.parse_args()

    if args.phase in ("all", "ab"):
        run_ab_matrix()
    best_w = args.best_weights
    if args.phase == "all":
        try:
            w_orig = json.loads((RESULTS_DIR / "qwen4-tail-orig-pleauto.json").read_text())
            w_auto = json.loads((RESULTS_DIR / "qwen4-tail-wauto-pleauto.json").read_text())
            d_orig = w_orig["summary"]["sql_fresh"]["decode_med_tps"] or 0
            d_auto = w_auto["summary"]["sql_fresh"]["decode_med_tps"] or 0
            best_w = "auto" if d_auto >= d_orig * 0.98 else "original"
            print(f"Selected best --weights mode from A/B: {best_w} (auto={d_auto} vs orig={d_orig} tok/s)", flush=True)
        except Exception:
            best_w = "auto"
    if args.phase in ("all", "ttc"):
        run_ttc_and_acceptance(best_w)
    if args.phase in ("all", "looped"):
        run_looped_t2_probe(best_w)


if __name__ == "__main__":
    main()
