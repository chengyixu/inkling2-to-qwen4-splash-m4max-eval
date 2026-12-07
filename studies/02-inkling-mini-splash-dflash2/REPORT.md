# Local Inference Acceleration for Inkling 2 Mini Uncensored on Apple Silicon (M4 Max)

**Authors:** Chengyi Xu and Nexora  
**Organization:** Nexora Research  
**Date:** 2026-11-26  
**Target Host:** Apple M4 Max (40-core GPU, Apple GPU family 9, 64 GB unified memory, macOS 26 / Darwin 27.3.0)

## Summary

We evaluated four next-generation Apple Silicon inference stacks against the previous production deployment (`llama.cpp` Metal + n-gram + DSpark Q8_0) for the pinned **`AtomicChat/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf`** checkpoint and F16 vision projector at a 262,144-token context window:

1. **TensorFold 1.3.5** (`tensorfold-native`) — disqualified: `modelopt-nvfp4` only for `inkling2_loop` (no GGUF), no DFlash 2 support, and fails JPEG loading without a pinned `libjpeg-turbo 3.1.4.1`; its published 16× headline targets M5 matrix-tensor units (~20.9 tok/s on M4 Pro).
2. **`mlx-dspark` 0.21.3** — disqualified: MLX/NVFP4 only (no GGUF) and no vision projector support for Inkling 2 Mini.
3. **Strata (`strata-inkling 0.1.67`)** — disqualified: loads the pinned GGUF (29.1 GiB allocated, 15.5–15.7 tok/s decode, ~193 tok/s prefill), but rejects the GGUF vision projector (`Invalid .strata magic`), uses DSpark rather than DFlash 2, and ships as a worker binary without a standalone OpenAI HTTP server.
4. **Inco Splash 1.7.3 + `incoai/Inkling-2-Mini-DFlash2`** — **selected and deployed**: natively runs the exact pinned GGUF target + F16 vision projector + DFlash 2 draft head at 262K context with dynamic paged INT8 KV cache (~18 GB active footprint, ~1.5 GB after automatic idle release), persistent SSD prefix cache, and 100% functional parity (direct-answer default, `reasoning_effort` `none`/`low`/`high`/`max`, tool calling + roundtrip, PNG/JPEG vision, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and local/auto/cloud Magpie routing).

In back-to-back paired A/B benchmarking under matched GPU/thermal conditions (`paired-ab/`, 3 trials per workload), **Splash 1.7.3 + DFlash 2 (`--verify-rows auto`)** outperformed the previous `llama.cpp` + n-gram + DSpark deployment across every measured workload:

- **Novel code generation (320 tok):** **2.27× faster decode** (46.44 vs 20.43 tok/s median; worst-case 36.74 vs 19.12 tok/s) and **2.31× shorter wall time** (7.05s vs 16.26s median).
- **Low-effort reasoning (`reasoning_effort: low`):** **3.01× faster decode** (46.09 vs 15.33 tok/s median; worst-case 37.58 vs 14.39 tok/s) and **3.06× shorter wall time** (7.80s vs 23.87s median).
- **Fresh 1.6K structured extraction:** **1.83× shorter wall time** (9.38s vs 17.18s median) and **2.53× faster TTFT** (5.33s vs 13.48s).
- **Cached 1.6K structured extraction:** **1.40× faster decode** (83.13 vs 59.50 tok/s median), **1.58× shorter wall time** (3.36s vs 5.30s), and **5.18× faster TTFT** (0.17s vs 0.88s).
- **Cold 8K needle recall:** **2.94× shorter wall time** (40.63s vs 119.58s median).
- **Cached 8K needle recall:** **10.3× shorter wall time** (0.19s vs 1.96s median) and **12.6× faster TTFT** (0.14s vs 1.76s).
- **Cold 16K prefill (head-to-head):** **95.3–101.3s** median (worst 99.1–110.1s) on Splash vs **277.4s** previously observed on `llama.cpp` (**2.5–2.9× faster**), with cached 16K TTFT at **0.27–0.30s**.
- **Persistent SSD prefix cache across restarts:** A 4,437-token prompt dropped from **8.247s** cold to **0.186s** after a full daemon `stop`/`start` (`4,416` tokens restored from `disk`, **44.3× faster**), and **4.672s** including full weight restoration after idle memory release (`18 GB → 1.5 GB`).

## Engine Compatibility Matrix

| Engine | Pinned GGUF (`AD-Q4_K`) | F16 GGUF Vision | Speculative Head | 262K Context | OpenAI/Anthropic Server | Persistent SSD Cache | Decision |
|---|---|---|---|---|---|---|---|
| `llama.cpp` Metal (baseline) | Yes | Yes | n-gram + DSpark Q8_0 | Yes | OpenAI only | No (RAM only, lost on idle unload) | Replaced |
| `llama.cpp` `-b 2048 -ub 512` | Yes | Yes | n-gram + DSpark Q8_0 | Yes | OpenAI only | No | Rejected (regressed to 0.83–1.01 tok/s, draft startup error) |
| TensorFold 1.3.5 | No (`modelopt-nvfp4` only) | JPEG broken w/o `libjpeg-turbo 3.1.4.1` | None (no DFlash 2) | — | — | No | Disqualified |
| `mlx-dspark` 0.21.3 | No (MLX/NVFP4 only) | No vision tower | DFlash 2 / DSpark | — | — | No | Disqualified |
| Strata `0.1.67` | Yes (15.5–15.7 tok/s) | No (`Invalid .strata magic`) | DSpark | Yes (29.1 GiB) | Worker binary only | No | Disqualified |
| **Inco Splash 1.7.3 + DFlash 2** | **Yes** | **Yes (PNG + JPEG)** | **DFlash 2 (`incoai/Inkling-2-Mini-DFlash2`)** | **Yes (paged INT8 KV)** | **OpenAI + Responses + Anthropic** | **Yes (`--persistent-cache`, 8 GiB)** | **Deployed** |

## Controlled Paired A/B Measurements

Script: [`bench_paired_ab.py`](bench_paired_ab.py) · Raw data: [`measurements/paired-ab/`](measurements/paired-ab/).  
All variants served the exact pinned `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf` + `mmproj-Inkling-2-Mini-Uncensored-F16.gguf` at 262,144 context (`n = 3` trials per workload; reporting median and worst-case across trials).

### Throughput and Wall Time

| Workload | Metric | `llama-current` (`-b 512 -ub 128`) | `splash-auto` (`--verify-rows auto`) | `splash-all` (`--verify-rows all`) | `splash-auto` vs `llama-current` |
|---|---|---:|---:|---:|---:|
| **Novel code** (320 tok) | Decode med / worst (tok/s) | 20.43 / 19.12 | **46.44 / 36.74** | 43.12 / 38.50 | **2.27×** (1.92× worst) |
| | Wall med / worst (s) | 16.26 / 17.25 | **7.05 / 8.86** | 7.55 / 8.43 | **2.31× faster** |
| | First visible med (s) | 0.68 | **0.18** | 0.14 | **3.78× faster** |
| **Reasoning low** (`effort=low`) | Decode med / worst (tok/s) | 15.33 / 14.39 | **46.09 / 37.58** | 39.32 / 38.78 | **3.01×** (2.61× worst) |
| | Wall med / worst (s) | 23.87 / 27.24 | **7.80 / 10.43** | 9.88 / 10.14 | **3.06× faster** |
| | First visible med (s) | 18.18 | **6.46** | 6.70 | **2.81× faster** |
| **Extract fresh** (~1.6K prompt, 263 tok) | Decode med / worst (tok/s) | 63.33 / 59.06 | **64.77 / 64.65** | 56.95 / 54.22 | **1.02×** (1.09× worst) |
| | Wall med / worst (s) | 17.18 / 18.34 | **9.38 / 9.67** | 10.37 / 11.31 | **1.83× faster** |
| | First visible med (s) | 13.48 | **5.33** | 5.76 | **2.53× faster** |
| **Extract reused** (~1.6K cached, 263 tok) | Decode med / worst (tok/s) | 59.50 / 50.22 | **83.13 / 69.55** | 61.07 / 57.61 | **1.40×** (1.38× worst) |
| | Wall med / worst (s) | 5.30 / 6.10 | **3.36 / 3.98** | 4.46 / 4.71 | **1.58× faster** |
| | First visible med (s) | 0.88 | **0.17** | 0.16 | **5.18× faster** |
| **Long 8K cold** (needle recall) | Wall med / worst (s) | 119.58 / 132.33 | **40.63 / 42.86** | 35.33 / 38.29 | **2.94× faster** |
| | First visible med (s) | 119.40 | **40.47** | 35.20 | **2.95× faster** |
| **Long 8K cached** (needle recall) | Wall med / worst (s) | 1.96 / 1.98 | **0.19 / 0.22** | 0.20 / 0.27 | **10.3× faster** |
| | First visible med (s) | 1.76 | **0.14** | 0.13 | **12.6× faster** |
| | Decode med / worst (tok/s) | 10.34 / 9.97 | **32.12 / 28.03** | 30.34 / 21.62 | **3.11×** |

### Variant Selection Notes

- **`llama-ub512` (`-b 2048 -ub 512 --cache-ram 8192`)** failed to complete within the monitor timeout: startup logged `decode: invalid Inkling2 draft block size or output count`, prompt processing stalled to `1.31–3.52 tok/s`, and generation regressed to `0.83–1.01 tok/s` ([`llama-ub512.log`](measurements/paired-ab/llama-ub512.log)).
- **`splash-auto` vs `splash-all`**: `--verify-rows auto` beat `--verify-rows all` on every decode-heavy workload (novel code 46.44 vs 43.12 tok/s, reasoning 46.09 vs 39.32 tok/s, cached extraction 83.13 vs 61.07 tok/s) and loaded in 5.09s vs 16.18s. Its documented caveat is that greedy/seeded sampling can vary across runs because the verified block width adapts to measured step costs; for interactive local agent serving this trade-off is strongly favorable.
- **Background GPU contention**: During the paired run, host GPU utilization was elevated (`thermal=1`, 68–99% device utilization). On a quieter host during live verification, Splash reached **136–157 tok/s** on short reasoning replies and **58–79 tok/s** on tool-calling/chat bursts (`deployment-state/uncensored.log`).

## Production Integration & Engineering Findings

Two production integration bugs were discovered and fixed during end-to-end verification:

1. **LaunchAgent `stop && start` unload race (`stack_controller.py`):** Splash closes TCP port `7871` immediately on `SIGTERM` while tearing down Metal resources. The previous `stop_all()` returned as soon as the port closed, causing an immediate `start` to see `launchctl print` still returning 0, skip `bootstrap`, and time out after 90s. Fixed `stop_all()` to wait until both `loaded(label)` is false and the port is closed, with a unit regression test (`test_stop_waits_for_launchd_unload_after_port_closes`).
2. **Cloud Magpie SSH relay `Host` header validation (`deployment_profiles.py`):** Splash enforces strict HTTP `Host` header validation against DNS rebinding. Cloud Magpie reaches `127.0.0.1:7871` through the Contabo Docker bridge (`172.29.42.1:22112` via `local.klik-models.inkling-relay`), causing HTTP 403 until `--allowed-host 172.29.42.1` was added. Arbitrary spoofed `Host` headers remain blocked with HTTP 403.

## Live Production Verification

Recorded in [`measurements/live-verification.json`](measurements/live-verification.json) (2026-11-25T20:11:05Z, 40/40 unit tests passing):

- **Security:** Unauthenticated `/v1/models` rejected (`401`); spoofed `Host: evil.example.com` rejected (`403`); `SPLASH_API_KEY` absent from `ps -ef` and LaunchAgent plist.
- **Direct OpenAI / Responses / Anthropic APIs:** `/v1/models` exposes `inkling-mini-uncensored` (`262144` context, `vision: true`); direct chat returns direct answers with 0 reasoning tokens by default; `reasoning_effort` verified for `none` (0 reasoning chars), `low` (143 chars), and `high` (135 chars); tool call + tool result roundtrip passed; PNG and JPEG vision passed with 0 reasoning tokens; `/v1/responses` and `/v1/messages` both returned HTTP 200 with exact outputs.
- **Memory & persistent SSD cache:** Active `phys_footprint` **18 GB** → idle-released (`--idle-release 5m`, 300s) **1,541 MB** → restored + 4,437-token prompt served from `disk` cache (`4,416` cached tokens, `lost_state: false`) in **4.672s** (and **0.186s** when warm across a daemon restart).
- **Magpie routing:** `inkling-local/inkling-mini-uncensored` (**0.092s**), `auto/inkling-mini-uncensored` (**0.959s**), and `cloud/inkling-local/inkling-mini-uncensored` (**0.771s**) all verified end-to-end.

## Caveats

- Paired A/B benchmarks ran with intermittent host GPU load (`thermal=1`); while all variants shared the same test window, absolute peak rates on an idle M4 Max can be higher than paired medians.
- Near-limit 262K recall and sustained 262K prefill remain unmeasured.
- Splash's `--verify-rows auto` chooses adaptive DFlash 2 verification widths per step, so greedy outputs are not guaranteed bit-identical across runs.
