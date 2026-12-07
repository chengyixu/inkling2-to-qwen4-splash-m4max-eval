# Accelerating Inkling 2 Mini Uncensored on an M4 Max

Chengyi Xu and Nexora · Nexora Research · 2026-11-22

## Target and comparison

The target for every trial is AtomicChat's baked `Inkling-2-Mini-Uncensored-AD-Q4_K.gguf`, revision `8da1bfa3bfd1a7c5f2533f4b758f2400047d980c`, 16,525,559,776 bytes. The card documents the language-model edit, the separate vision projector and a 1.5 percentage-point MMLU drop in the publisher's adapter test. These trials compare engine configurations serving the same edited weights. [Pinned model card](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF/blob/8da1bfa3bfd1a7c5f2533f4b758f2400047d980c/README.md)

| Technique | Evidence and decision |
| --- | --- |
| Metal offload, flash attention and prompt reuse | Start with the upstream macOS ARM64 `b12608` build. Replay a multi-turn prefix and time the first visible answer token. This measures a different cost from steady-state generation. [Release](https://github.com/ggml-org/llama.cpp/releases/tag/b12608) |
| DSpark | A 402 MB Q8 draft proposes tokens in blocks. The target verifies them. The released draft borrows target embeddings and the output head, so an edit to those tensors can change acceptance. Compare three- and five-token drafts against ordinary decoding on the same engine. [Draft details](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/ae9327c5fbc7333116ba32eee78bb5d2bbefae4f/dspark/README.md) · [Upstream implementation](https://github.com/ggml-org/llama.cpp/pull/32218) |
| N-gram speculation | Propose repeated text from the current sequence with no auxiliary weights. Try both structured copying and a novel calculation. Speedup depends on repetition. [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/b12608/docs/speculative.md) |
| MLX kernel fusion | An independent M4 Max 40-core, 64 GB run reported roughly 40 tok/s with fused decode, versus 34–35 without it. That run used stock MLX 4-bit Inkling. Applying it here requires converting and validating the edited checkpoint. [Hardware, trials and recipe](https://github.com/sybil-solutions/local-ai-registry/pull/461) |
| Other community speed figures | A 93 tok/s result used Xolotl and an RTX 4090. A separate M5 Pro Mac mini report measured about 30 tok/s at 512 prompt tokens and 17.4 at 128K on stock IQ4_NL. Both illustrate hardware and context dependence. [Xolotl checkpoint](https://huggingface.co/IndrasMirror/Inkling-2-Mini-XQ-Uncensored) · [M5 Pro dataset](https://huggingface.co/datasets/pratikgx/inkling-2-mini-m5-pro-mac-mini-bench) |

## Results on the M4 Max, 40-core GPU, 64 GB

The deployed configuration combines prompt lookup and a three-token DSpark draft. On the **same engine build and 8,192-token slot**, median cached extraction wall time fell from 14.69 s with speculation disabled to 5.84 s with both techniques. All six extractions in each configuration returned the exact expected rows. Across three uncached arithmetic prompts, median time fell from 5.27 s to 3.85 s and both configurations produced the exact expected array once. Both missed the requested stopping point on the other two prompts. Each workload and configuration has three trials. [Control](measurements/direct/dspark-control.json) · [Combined](measurements/direct/hybrid.json)

| 8K trial configuration | Decode tok/s, median, fresh extraction | Decode tok/s, median, cached extraction | Decode tok/s, median, arithmetic |
|---|---:|---:|---:|
| Upstream b12608, ordinary decoding | 20.3 | 20.4 | 22.6 |
| Upstream b12608, n-gram lookup | 86.1 | 84.9 | 18.3 |
| DSpark build, ordinary decoding | 21.2 | 21.5 | 21.5 |
| DSpark build, three proposed tokens | 37.1 | 39.7 | 24.2 |
| DSpark build, five proposed tokens | 38.4 | 40.9 | 20.8 |
| DSpark build, prompt lookup plus three proposed tokens | 82.9 | 83.8 | 31.8 |

The final authenticated service was remeasured with a 262,144-token slot, vision enabled, a 128-token microbatch, and the startup fix described below. Fresh and reused extraction requests had roughly 1,629 input tokens and 263 generated tokens. The arithmetic requests had 38 input tokens. These are short-context measurements on a desktop under variable load. The two controlled 8K runs above provide the direct speed comparison. [Final raw receipts](measurements/final-262k/deployed.json)

| Deployed workload | Median decode tok/s | Slowest decode tok/s | Median / slowest wall time | Median first visible token | Correct |
|---|---:|---:|---:|---:|---:|
| Fresh extraction | 136.1 | 129.0 | 7.74 / 10.01 s | 6.04 s | 3/3 |
| Reused-prefix extraction | 127.9 | 119.4 | 2.59 / 2.81 s | 0.54 s | 3/3 |
| Arithmetic, cache disabled | 46.4 | 37.3 | 3.19 / 3.79 s | 0.47 s | 1/3 |

**Implementation findings.** The stock chat template defaulted to effort `0.9` even when the server received `none`. On the first extraction it spent 23.51 s before visible text. Changing only the numeric default still allowed a long thinking block and produced a truncated answer. The deployed template opens the text block directly on default/no-effort requests without tools. It leaves model-selected tool calls and positive reasoning efforts available. The second fix corrects dummy state sizing in the engine's warm-up and probe paths. The original probe supplied 2,304 floats to a batch expecting 6,912. The patched version uses the batch's own state width. [Template](inkling-chat.jinja) · [Source patch](dspark-state-width.patch)

**Serving checks.** The patched build completed all three SQL fixtures by producing queries with the expected results. Native and Magpie checks covered an actual tool call, consumption of its result and an image. Positive reasoning returned a separate thinking field and the correct answer. Magpie's Responses and Anthropic Messages endpoints both returned the expected marker. The full 262K buffer was configured, while near-limit usefulness remains unmeasured. The old Hauhau weights remain offline for rollback. [Service qualification](measurements/final-262k/normal.json) · [Gateway qualification](measurements/final-262k/gateway.json)

**Pi end to end.** The actual Pi CLI returned each of three requested markers exactly. Its assembled prompt was about 13.3K tokens even in an ephemeral no-tools run. A first cold attempt exceeded a 48 s deadline and was cancelled during prefill. The next request reused part of that prefix and took 59.73 s including CLI startup, with 54.81 s spent processing the remaining 4,554 tokens. The subsequent two CLI processes processed four new prompt tokens each and finished in 3.05 s and 3.35 s. Fresh long-prompt processing remains the main interactive cost. [Pi receipts](measurements/final-262k/pi.json)

## Local method

`bench.py` verifies artifact digests before loading. Each configuration gets a fresh server process, one Metal slot, greedy sampling and the same context allocation. The extraction test uses three independently named inventories with identical questions across configurations. Each fresh-prefix request is followed by a second question over that inventory. The arithmetic test uses three prompts with prompt caching disabled. The harness compares the entire parsed JSON value against a computed answer. All requests use the server's own token accounting. Logs and results retain the binary version, effective command, load time, wall time, first visible token latency, usage, decode timings, and output. Process startup can benefit from the macOS filesystem cache. Repeat the chosen settings with the vision projector and the desired serving context before extrapolating to the normal entry point.
