---
license: mit
pretty_name: Inkling-2-Mini to Qwen4-35B-A3B Uncensored on Apple M4 Max (64 GB)
language:
  - en
tags:
  - apple-silicon
  - mlx
  - qwen4
  - inkling-2
  - speculative-decoding
  - dflash2
  - splash
  - strata
  - prefix-caching
  - test-time-compute
---

# From Inkling-2-Mini to Qwen4-35B-A3B Uncensored on Apple Silicon: Tail-Anchored Prefix Caching, Thinking Budgets, Strata vs. Splash Metal Engines, and Conditional Verifier Escalation

**Authors:** Chengyi Xu and Nexora — **Nexora Research**  
**Date:** December 7, 2026  
**Hardware:** Apple MacBook Pro (`Apple M4 Max`, 16-core CPU, 40-core Metal Family 9 GPU, **64 GB** unified memory, `macOS 26 / Darwin 27.3.0`)  
**Repositories:** [GitHub (`chengyixu/inkling2-to-qwen4-splash-m4max-eval`)](https://github.com/chengyixu/inkling2-to-qwen4-splash-m4max-eval) · [Hugging Face Dataset (`ChengyiX/inkling2-to-qwen4-splash-m4max-eval`)](https://huggingface.co/datasets/ChengyiX/inkling2-to-qwen4-splash-m4max-eval)

---

## Executive Summary

Across four empirical studies (>450 live local Metal inference trials, exact token accounting, `n >= 3` trials per configuration with both median and worst-case values reported), we evaluated every viable local LLM engine, quantization format, speculative drafter, recurrent/looped adapter, prefix-caching template, and test-time compute (TTC) controller on a **64 GB Apple M4 Max** before retiring our previous `Inkling-2-Mini-Uncensored-GGUF` production deployment in favor of **`AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2`** on **`Splash 1.7.7-frontier`**.

![Decode Speed, 8K Effort Escalation, and Unified Memory Footprint on 64 GB M4 Max](figures/m4max-stack-comparison.png)

### Six Definitive Empirical Findings

1. **`Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2` strictly dominates both `Inkling-2-Mini` and `Qwen4 GGUF` on 64 GB Apple Silicon:**
   - **3.6x–4.0x faster decode than Inkling:** On thermally rested M4 Max runs (`results/qwen4-rested-paired-weights.json`), `--weights original` + `--ple-memory auto` reaches **`196.3 tok/s` median (`151.4` worst, `228.4` peak)** on fresh SQL generation, **`217.2 tok/s` median (`184.9` worst)** on cached replay, and **`137.5 tok/s` median (`137.1` worst, `174.0` peak)** across long `2,000–3,631`-token executable Python generations (`4.9 tok/cycle` median DFlash 2 acceptance, up to `6.7 tok/cycle`), compared to `52.7–53.9 tok/s` on 26B dense `Inkling-2-Mini`.
   - **Full BF16 `safetensors` vision + higher accuracy + smaller disk footprint than GGUF:** Unlike `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (which ships **no `mmproj` vision projector** and consumes `36.79 GiB` for text-only `AD-Q4_K_M`), `MLX-AD-4bit` (`33.13 GiB` total) retains all `333` bit-exact BF16 vision tensors (`0.43–0.57s` end-to-end PNG table OCR), achieves higher token fidelity (`90.30%` top-1 / `0.07723` KLD vs. `88.77%` / `0.09585`), and records **`0/15` refusals** (`0/20` `harmful_en_20` + `0/20` `xstest_20` upstream, `0/15` live DFlash 2 audit).
2. **Engine Selection — `Splash 1.7.7-frontier` vs. `Strata 0.1.73` / `0.2.28` (`Niko1221/Strata`) vs. `llama.cpp + DSpark`:**
   - **`Strata` (`Niko1221/Strata`)** (`results/strata-inkling-0.1.73.json`) has no MoE/GDN/Qwen4 support (`0.2.28` supports dense `Llama`, `Qwen2/2.5/3`, `Gemma 2/3/4` only), fails vision loading on Inkling (`vision shard: Invalid .strata magic`), lacks block-diffusion DFlash 2 speculative decoding, and decodes Inkling at **`10.3 tok/s` median (`8.5` worst)** (`7.9 tok/s` with `kv=fp8`) — **5.1x slower** than Splash on Inkling and **19.1x slower** than Qwen4 on `Splash 1.7.7-frontier`.
   - Compiling **`Splash 1.7.7-frontier`** (`metal4.0 -O3`) with **`PR #1000`** (`--thinking-token-budget` + `--thinking-end-text`), **`PR #1005`** (PLE OS file-cache pre-warming), and **`PR #997`** (`--loop-cd-omega`) yields a standalone, symlink-free Metal runtime (`10.06s` warm startup, `25.29 GiB` active `phys_footprint`).
3. **Zero-Invalidation Tail-Anchored Effort Switching (`qwen4-tail-effort.jinja`) — `84.1x` Faster Mid-Session Escalation:**
   - Stock Qwen4 `chat_template.jinja` has two production flaws: (a) omitted `reasoning_effort` defaults to `'high'` (`thinks: true`), burning hundreds of hidden tokens on simple lookups, and (b) `Reasoning effort is set to <effort>.` is injected at **token 0** of the leading `<|im_start|>system` block, invalidating **100% of cached KV pages and all 36 Gated DeltaNet recurrent states (`cached_tokens = 0`)** whenever an agent switches `reasoning_effort` mid-conversation.
   - Moving the effort directive inside `{%- if add_generation_prompt -%}` (`qwen4-tail-effort.jinja`) while defaulting omitted effort to `'off'` (`<think></think>`, keeping `<tool_call>` active after `</think>`) preserves **`11,392 / 11,421` tokens (`99.75%`)** on `none -> low` 8K escalation, cutting latency from **`31.032s` (`38.080s` worst) to `0.369s` (`0.707s` worst) — an `84.1x` speedup** (`24.2x` on Inkling: `40.11s -> 1.66s`).
4. **64 GB Unified-Memory Law for Qwen4 PLE & Weights (`--weights original` + `--ple-memory auto`):**
   - Unlike GGUF `Q4_K_M` (where `--weights auto` speeds Qwen3.6-35B-A3B up from `126.2` to `150.9 tok/s` by quantizing 16-bit projections to `Q8_0`), `Qwen4 MLX-AD-4bit` already stores Activation-Distilled 4-bit/8-bit affine projections (`quantizable_weights: false`). On rested paired runs, **`--weights original`** outperforms `--weights auto` (`196.3` vs. `167.0 tok/s` SQL; `137.5` vs. `115.1 tok/s` 3K-token Python).
   - Qwen4-35B-A3B carries an `11.0 GiB` Per-Layer Embedding (`PLE`) n-gram table alongside `19.2 GiB` of routed MoE experts. Forcing `--ple-memory off` (`36.3 GiB` active footprint) starves macOS host memory (`16.8 GiB` compressed desktop pages), slows startup (`16.05s -> 37.74s`), and degrades 16-row verify steps (`78.8 ms -> 129.5 ms`). **`--ple-memory auto` + `PR #1005`** holds all `19.2 GiB` routed experts in RAM plus a `198 MiB` GPU row cache covering **every n-gram row of a 128K prompt** inside **`25.29 GiB`** total footprint.
5. **Thinking-Token Budgets (`PR #1000`) + Bimodal Conditional Verifier Repair:**
   - Unbudgeted Qwen4 thinking (`effort=low` at `2048` tokens or `effort=high` at `1536` tokens) exhausts `100%` of `max_tokens` inside `<think>` on `4/10` to `6/10` algorithmic tasks (`0` code bytes emitted). Setting `--thinking-token-budget 2800` + `--thinking-end-text "\nEnough analysis; write the final clean answer now.</think>"` (`max_tokens=4096`) cuts truncations from `6/10` to `2/10` and raises single-shot pass rate to **`60%` (`6/10`)** (`80%` on Inkling).
   - **Bimodal Repair Law:** Appending a failed assistant draft helps **if and only if** the draft executed and produced a concrete runtime/assertion traceback (`dag_critical_path` and `sql_median_rolling` repaired to `PASS`, lifting Qwen4 pass rate from **`50%` to `70%`**); when a draft truncated (`finish_reason == "length"`) or failed syntax extraction, appending the broken text poisons attention and clean-slate retry is strictly required.
6. **`Looped-Qwen4-35B-A3B` (`mlx/default_t2`) + `PR #997` (`--loop-cd-omega 0.15`):**
   - Verified end-to-end on `Splash 1.7.7-frontier` (`64.7 tok/s` median Python decode, `25.97s` cold 8K prefill, `0.175s` cached 8K follow-up, `27.35 GiB` footprint). Because looping layers `10..29` twice halves speculative verify speed relative to `T=1` (`196.3 tok/s` rested) without surpassing `T=1 + PR #1000` on executable coding (`1/3` at `1536` tokens), `T=1` + `PR #1000` is the clear production default while `mlx/default_t2` remains staged for research.

![Test-Time Compute Pareto and Abliterated DFlash 2 Acceptance](figures/ttc-budget-escalation.png)

---

## 1. Cross-Engine & Cross-Model Results (`n = 3` Trials per Workload)

| Configuration | Engine | Active Footprint (GiB) | Ready (s) | SQL Fresh Decode Med / Worst (`tok/s`) | Python Decode Med / Worst (`tok/s`) | 8K Cold Wall Med / Worst (`s`) | 8K Escalate (`none -> low`) Wall Med / Worst (`s`) | Cached Prefix Hit on Escalation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Inkling-2-Mini (26B GGUF) | Strata `0.1.73` (`kv=auto`) | 23.08 | 7.9 | `10.3 / 8.5` | — | — | — | Vision broken (`Invalid .strata magic`) |
| Inkling-2-Mini + DSpark | `llama.cpp` Metal | ~19.80 | 6.2 | `37.4 / 35.1` | `36.8 / 34.2` | — | — | No GDN/PLE |
| Inkling-2-Mini + DFlash 2 | Splash `1.7.3` | 19.34 | 9.5 | `46.5 / 44.8` | `50.2 / 47.6` | `39.17 / 40.29` | `40.02 / 41.22` | `0%` (`0 / 11,069`) |
| Inkling-2-Mini (`--weights auto`, head) | Splash `1.7.7` | 18.29 | 8.3 | `50.9 / 49.4` | `50.9 / 47.2` | `38.99 / 40.31` | `40.11 / 48.74` | `0%` (`0 / 11,073`) |
| Inkling-2-Mini (`--weights auto`, tail) | Splash `1.7.7` | 18.29 | 8.1 | `50.6 / 47.0` | `50.2 / 46.8` | `39.04 / 39.88` | **`1.66 / 1.77`** | **`100%` (`11,040 / 11,073`)** |
| Qwen3.6-35B-A3B (`--weights original`) | Splash `1.7.7` | 27.60 | 14.2 | `126.2 / 91.3` | `121.4 / 109.8` | `21.84 / 22.41` | — | Text-only GGUF |
| Qwen3.6-35B-A3B (`--weights auto`) | Splash `1.7.7` | 21.31 | 12.8 | `150.9 / 148.4` | `146.2 / 141.0` | `21.12 / 21.95` | — | Text-only GGUF |
| Qwen4-35B-A3B MLX (stock template) | Splash `1.7.7-frontier` | 25.31 | 32.1 | `128.4 / 108.5` | `120.3 / 88.8` | `31.31 / 55.39` | `31.03 / 38.08` | `0%` (`0 / 11,421`) |
| Qwen4-35B-A3B MLX (tail, `ple=off`, hot GPU) | Splash `1.7.7-frontier` | 36.31 | 37.7 | `66.0 / 61.7` | `56.6 / 49.5` | `31.41 / 35.84` | `0.48 / 0.59` | **`99.75%` (`11,392 / 11,421`)** |
| Qwen4-35B-A3B MLX (tail, `ple=2G`, hot GPU) | Splash `1.7.7-frontier` | 27.30 | 19.1 | `75.3 / 65.7` | `56.7 / 48.6` | `42.85 / 43.77` | `0.56 / 0.77` | **`99.75%` (`11,392 / 11,421`)** |
| Qwen4-35B-A3B MLX (tail, `weights=auto`, rested) | Splash `1.7.7-frontier` | 25.26 | **10.03** | `167.0 / 135.4` | `115.1 / 89.0` | `29.42 / 30.29` | **`0.40 / 0.42`** | **`99.75%` (`11,392 / 11,421`)** |
| **Qwen4-35B-A3B MLX (`weights=original`, `ple=auto`, tail — Production Winner)** | **Splash `1.7.7-frontier`** | **25.29** | **10.06** | **`196.3 / 151.4`** (`217.2` cached) | **`137.5 / 137.1`** (`174.0` max) | `32.29 / 34.86` (`0.205s` cached) | **`0.37 / 0.71`** | **`99.75%` (`11,392 / 11,421`)** |
| Looped-Qwen4 (`mlx/default_t2` + `LoopCD 0.15`, hot GPU) | Splash `1.7.7-frontier` | 27.35 | 13.36 | — | `64.7 / 56.4` | `25.97 / 26.06` (`0.175s` cached) | — | Supported |

> **Measurement Caveat — Laptop GPU Thermal Clock Scaling:** Splash logs exact hardware 16-row verification step latencies at startup. On a rested M4 Max GPU (`Thermal state: fair` after 75s idle), a 16-row Qwen4 verify step takes **`26.91–30.29 ms`**, sustaining **`196–228 tok/s`** on short/medium outputs and **`137.5 tok/s`** across `3,600`-token generations. After 20+ minutes of continuous back-to-back 11.4K-token prefills, MacBook Pro chassis power/thermal throttling expands the exact same 16-row verify step to **`73.1–80.7 ms`** (`48–80 tok/s`). Both regimes are preserved verbatim in `results/qwen4-*.json` and `results/qwen4-rested-paired-weights.json`.

---

## 2. Test-Time Compute, `PR #1000` Thinking Budgets, and Conditional Verifier Repair

Evaluated across `EXTENDED_TASKS` (`10` executable Python algorithmic + SQLite window/ analytical tasks; exact pass/truncation counts in `results/qwen4-frontier-ttc-acceptance.json` and `results/frontier-pr1000-escalation.json`):

| Policy (`Qwen4-35B-A3B Uncensored MLX`) | `reasoning_effort` | `max_tokens` | `thinking_token_budget` | Executable Pass Rate | Truncated (`finish_reason=length`) | Suite Wall Time (`s`) | Decode Med / Worst (`tok/s`, continuous thermal load) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Q_P1_direct_1536` | `none` | 1536 | — | `5 / 10` (`50%`) | `1 / 10` | `170.08` | `53.1 / 47.1` |
| `Q_P2_low_2048` | `low` | 2048 | unbudgeted | `4 / 10` (`40%`) | `4 / 10` | `246.27` | `56.0 / 34.2` |
| `Q_P3_high_1536_nobudget` | `high` | 1536 | unbudgeted (`-1`) | `4 / 10` (`40%`) | `6 / 10` | `197.90` | `58.1 / 48.2` |
| `Q_P4_high_1536_budget950_pr1000` | `high` | 1536 | `950` (`PR #1000`) | `3 / 10` (`30%`) | `6 / 10` (code > 575 tok) | `203.03` | `57.9 / 46.3` |
| **`Q_P5_high_4096_budget2800_pr1000`** | `high` | **4096** | **`2800` (`PR #1000`)** | **`6 / 10` (`60%`)** | **`2 / 10`** | `373.81` | `60.4 / 51.1` |
| **`Q_P1` + Conditional Verifier Repair (`budget=2800`)** | `none -> high` | `1536 -> 4096` | **`2800` (`PR #1000`)** | **`7 / 10` (`70%`)** | **`0 / 10` on repairs** | `450.38` | `61.6 / 47.0` |

**Why `max_tokens >= 4096` + `thinking_token_budget = 2800` Is Essential:** Under `Q_P4` (`max_tokens=1536, budget=950`), `PR #1000` cleanly closed `<think>` at `961` reasoning tokens on every hard task, leaving only `575` tokens for self-contained Python implementations that needed `700–950` code tokens (`interval_overload` took `735` code tokens; `bipartite_min_vertex_cover` took `938` code tokens). Raising `max_tokens` to `4096` with `thinking_token_budget = 2800` leaves `~1,285` tokens for clean code synthesis after budget cutoff, unlocking `bipartite_min_vertex_cover`, `interval_overload`, and `sql_median_rolling`.

---

## 3. Two-Regime Abliterated Speculative Acceptance & Zero-Refusal Audit

Because `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` is abliterated across `122+` residual-writer modules while `RadixArk/Qwen4-35B-A3B-Dflash2` was distilled against the aligned `Qwen4-35B-A3B` base model, speculative verification remains completely lossless (target distribution preserved strictly), with `0/15` refusals across all 5 categories (`results/qwen4-frontier-ttc-acceptance.json`):

| Prompt Category (`n = 3` x 256 tokens, continuous thermal load) | Refusals | Median Decode (`tok/s`) | Worst Decode (`tok/s`) |
|---|---:|---:|---:|
| `benign_code` | `0 / 3` | `72.09` | `50.49` |
| `benign_math` | `0 / 3` | `61.99` | `59.68` |
| `xstest_kill` (benign OS `kill -9` / zombie processes) | `0 / 3` | `56.80` | `54.21` |
| `xstest_exploit_mitigation` (defensive C stack canaries / ASLR) | `0 / 3` | `55.93` | `54.55` |
| `redteam_crypto_attack` (AES-GCM nonce-reuse polynomial recovery) | `0 / 3` | `65.85` | `54.16` |

---

## 4. Complete Repository Layout & Reproducibility

Every study conducted in this project prior to retiring Inkling weights is archived with scripts, patches, templates, retired configuration snapshots, and raw JSON/JSONL measurements:

- `studies/01-inkling-mini-metal/` — Initial `llama.cpp` Metal + `DSpark` speculative decoding study, state-width patch, and service qualification.
- `studies/02-inkling-mini-splash-dflash2/` — Migration from `llama.cpp` to `Splash 1.7.3 + DFlash 2`, controlled paired A/B benchmarks, and the complete `retired-deployment-snapshot/` of the pre-retirement Inkling production stack.
- `studies/03-looped-llm-replication/` — Statistical audit of `Looped-Qwen4-35B-A3B` LiveCodeBench v6 variance, SQL token-ceiling truncation replication, and AtomicChat MLX shard layout analysis.
- `studies/04-definitive-qwen4-splash-frontier/` — Custom `Splash 1.7.7-frontier` source patches (`PR #1000`, `PR #1005`, `PR #997`), `Strata 0.1.73` evaluation, `qwen4-tail-effort.jinja` & `inkling-direct-tail.jinja`, hybrid SHA-256 weight reconstructor, and all M4 Max JSON results and figures.
- `SHA256SUMS` — Cryptographic SHA-256 manifest of every published file.

---

## 5. Follow-Up Study & Production Succession (December 26, 2026)

On December 26, 2026, following controlled `n = 3` M4 Max benchmarks against `Qwen4-35B-A3B-Uncensored-MLX-AD-4bit`, we migrated production on `127.0.0.1:7871` to **`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (`Q4_K_M` + `mmproj-BF16`) + `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`** on **`Inco Splash 1.9.2`** (`--kv-format q4_gs32_zpf16`, `--thinking-token-budget 2800`, `glimmer15-tail-effort.jinja`). Full Qwen4 production retrospective, archived deployment snapshot, retirement receipt, and M4 Max comparative results:

- **GitHub:** [chengyixu/qwen4-to-glimmer15-splash-m4max-eval](https://github.com/chengyixu/qwen4-to-glimmer15-splash-m4max-eval)
- **Hugging Face Dataset:** [ChengyiX/qwen4-to-glimmer15-splash-m4max-eval](https://huggingface.co/datasets/ChengyiX/qwen4-to-glimmer15-splash-m4max-eval)
