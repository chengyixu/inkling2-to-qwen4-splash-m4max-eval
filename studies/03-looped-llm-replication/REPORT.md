# Looped Qwen4 and Inkling on a 64 GB M4 Max

Chengyi Xu and Nexora · Nexora Research · December 6, 2026

Stock Qwen4 with its own speculative drafter is the strongest candidate to compare with our deployed Inkling. Independent replications and a recount of 720 published generations weaken the case for making three-pass Qwen4 the default, particularly for coding within our 4,096-token output budget.

## What survived replication

Jason Titus’s adapter repeats Qwen4 layers 12–27. The 24 MB of extra weights mix information across passes. Three passes increase effective depth from 40 to 72 layer applications. Inco Splash 1.7.7 supports the adapter with the RadixArk Qwen4 drafter, which reads intermediate states from the final visit to the relevant layers. Splash assigns each adapter its own prefix-cache identity. Switching loop depths between turns can therefore require processing the shared conversation again. [Released implementation](https://github.com/incoai/splash/blob/1.7.7/docs/models.md#loop-adapters)

| LiveCodeBench v6, 60 problems | Stock | Three passes | How to read it |
|---|---:|---:|---|
| Adapter author, one H100 run | 29/60 | 40/60 | 14 problems gained and 3 lost. A single-pass adapter control scored 24/60. |
| Independent rerun, three runs | 36, 34, 40 | 34, 35, 39 | Same 60 problems each time. Whole-suite elapsed time was 262–276 s for stock and 529–539 s for three passes. |
| Separate A100 reproduction, four seeds | 138/240 | 145/240 | 25 paired wins and 18 losses. The reported paired p-value was 0.36. An additional greedy run scored 40/60 versus 34/60. |

Across eight suites the author reported 561/681 versus 585/681. Both models scored 161/164 on HumanEvalFix, including three problems gained and three lost. The author’s launch script and scorecard also specify different long output limits, 32,768 and 28,672 respectively. Hardware, numerics, stochastic decoding and problem selection all qualify the comparisons. The A100 report describes a different FP8 execution path and indexer cache from the H100. [Author scorecard](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md) · [Launcher](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/scripts/runpod_qwen4_35b_smart.py#L342-L351) · [Three-run replication](https://github.com/bojieli/looped-qwen-controlled/blob/e28a3d73fcaf0c5c0a94f09ac56cdfb02c8aecfc/article/article.md) · [A100 reproduction](https://github.com/jasontitus/loopedqwen/issues/7)

### Which correct answers finished within 4,096 tokens?

We read the independent team’s 18 public JSONL files. We counted a response when the recorded grader passed it, generation stopped normally and total generated token IDs, including thinking, were at most 4,096. Each problem appears in three runs per model. The same recorded answers supply both columns for each model. A new request specifying a shorter budget or a different reasoning effort can generate a different answer. [Pinned raw traces](https://github.com/bojieli/looped-qwen-controlled/tree/e28a3d73fcaf0c5c0a94f09ac56cdfb02c8aecfc/runs/q4_recheck) · [Recount code](count_stops.py) · [Counts and problem IDs](replication-4096.json)

| Suite | Attempts per model | Stock correct at full budget | Three passes correct at full budget | Stock correct by 4,096 | Three passes correct by 4,096 |
|---|---:|---:|---:|---:|---:|
| LiveCodeBench v6 | 180 | 110 | 108 | **76** | **70** |
| AIME 2024 | 90 | 82 | 81 | 48 | 51 |
| AIME 2025 | 90 | 80 | 82 | 41 | 42 |

![Correctly solved LiveCodeBench problems in three paired reruns at the original budget and within 4,096 output tokens](livecodebench-reruns.png)

On coding, changing the output allowance affected the result more than changing depth. At full budget the stock runs averaged 36.7/60. Within 4,096 tokens they averaged 25.3/60. The three-pass averages were 36.0 and 23.3. On the released short-output HumanEval+ Direct protocol, the author found just one additional solution, 127/164 versus 128/164, within a 1,536-token maximum. [Recount](replication-4096.json) · [Author scorecard](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md)

### Does extra depth repay its latency?

In Splash’s short-prompt MLX 4-bit M5 Max tests, stock decoded at about 230 tok/s, two passes at 178 and three at 137. At those rates a three-pass reply needs about **40% fewer output tokens** to tie stock on decode time for one attempt. The author’s H100 coding run saved 5.3% of tokens on average. These separate experiments explain the size of the trade-off. They cannot predict our M4 Max wall time. A different possibility is that extra depth solves a problem on the first attempt and saves an entire retry. That requires an end-to-end task grader. [Splash benchmark](https://github.com/incoai/splash/blob/1.7.7/docs/models.md#loop-adapters) · [Author’s token counts](https://github.com/jasontitus/loopedqwen/blob/2ac91104ec0111e3b2aa83e70d04c7cb790f2b05/runs/qwen4_35b_v41/SCORECARD_QWEN4_35B.md)

Two real examples show both directions. On CmdBench’s matched Lava Lamp build, stock and three-pass NVFP4 Qwen4 both passed all eight checks. Stock took 10 min 41 s, versus 20 min 47 s with the loop. Each arm ran once. On Sushi’s ten selected coding problems on M5 Ultra, stock solved 6 in 17.6 minutes, two passes solved 10 in 22.5 minutes and three passes solved 9 in 31.8 minutes. That run allowed 131,072 output tokens and used MTP. It supports testing two passes on difficult code when the user can afford more time. [Stock agent receipt](https://cmdbench.com/runs/232f3821-ec1c-490c-a3d4-51bb503f48da/run.json) · [Three-pass agent receipt](https://cmdbench.com/runs/c0714a18-a9ff-4f76-b54b-4d9817ccf9f2/run.json) · [Apple per-problem measurements](https://github.com/beamivalice/sushi/blob/655481038a70aec72f615a515558d7bf48e89a98/blog/qwen4-35b-loop.md)

## What our own Inkling did

The existing report’s workload named `long8k` actually processed **10,129 prompt tokens** per request. Median first visible token latency was 40.47 s fresh and 0.14 s on the cached follow-up. All three novelty-code speed runs generated exactly 320 tokens and retained only the first 80 characters. Their reported 46.44 tok/s median is a decode measurement. We cannot recover a code pass rate from those records. [Original timings](../inkling-mini-accel/measurements/paired-ab/splash-auto.json) · [Original harness](../inkling-mini-accel/bench_paired_ab.py)

We ran executable SQL questions on the actual `inkling-mini-uncensored` service using the M4 Max, 64 GB, macOS 27.3, Splash 1.7.3, AtomicChat AD-Q4_K and DFlash 2. Loop depth stayed at Inkling’s trained three passes. We varied the **output reasoning effort**. Three distinct questions covered latest row per group with ties, sessions separated by time gaps, and all products tied for the largest total. SQLite executed each answer in memory and we compared the ordered rows with expected values. [Pinned deployment](../../DEPLOYMENT.md) · [Probe and fixtures](sql_probe.py)

In the 12-request pilot, direct answers passed 1/3 on the first attempt and 1/3 on immediate replay. Low-effort answers passed 3/3 on the first attempt and 2/3 on replay. Each count covers the same three questions once. The pilot included the effort label in its prompt marker, which could influence the answer. [Pilot receipts](inkling-sql.jsonl)

In the main series we ran three rounds per question and effort, counterbalancing effort order and using neutral, unique prefix markers. Every first request in the main series had zero cached tokens. Every immediate replay reused 64–96. All 36 main-series requests stopped normally with a 4,096-token limit. The models were already loaded during this series. Prompts were 86–104 tokens. This is a narrow SQL test with repeated fixtures. [Main receipts](inkling-sql-matched.jsonl) · [Pilot receipts](inkling-sql.jsonl)

| Effort and prefix | Correct | Wall seconds, median / slowest | First visible seconds, median | Decode tok/s, median / slowest | Output tokens, median |
|---|---:|---:|---:|---:|---:|
| Direct, fresh | 6/9 | 0.83 / 0.99 | 0.20 | 143.5 / 102.8 | 80 |
| Low, fresh | 8/9 | 2.91 / 8.64 | 2.69 | 130.8 / 117.5 | 383 |
| Direct, cached replay | 6/9 | 0.69 / 0.80 | 0.06 | 144.6 / 109.5 | 80 |
| Low, cached replay | 6/9 | 2.93 / 5.81 | 2.60 | 125.4 / 111.7 | 397 |

All three direct attempts at session counting counted visits instead. Low effort solved that question on all three fresh requests. All three low-effort replays produced a query that nested `LAG()` inside another window function, which SQLite rejects. Temperature was zero and Splash used adaptive verification. The fresh/replay outputs differed. These observations cannot isolate the cause. The first pilot request took 49.2 s, with 48.9 s before visible text. The receipt does not identify what caused that delay. [Responses and engine timings](inkling-sql-matched.jsonl) · [Pilot](inkling-sql.jsonl)

We gave each failed direct first attempt the same concrete counterexample and requested a low-effort repair. One of three repairs passed both the original and a new fixture with different groups and boundaries. The other two failed SQLite execution. Summing the separately timed requests gives **7/9 correct in 46.45 s** for direct plus one feedback retry, versus **8/9 in 35.51 s** for low effort from the start. This excludes grader overhead. Execution feedback caught the errors reliably. Automatic retries had limited value on this particular failure. [Retry protocol](retry_sql.py) · [Retry receipts](inkling-sql-retries.jsonl)

## Which techniques fit together

| Technique | What it changes | Decision for this Mac |
|---|---|---|
| Native Inkling loops | Inkling’s trained middle block runs three times per token. On Thinking Machines’ separate variable-depth research weights, three to five passes added 50% more layer visits. DeepSWE moved 47.4→48.2 and BrowseComp 65.7→71.0. | Keep shipping Inkling at three passes. Variable depth is most interesting on tasks with several dependent lookups. [Controlled results](https://thinkingmachines.ai/model-card/tml-d24-varloop-research/) |
| Qwen4 loop adapter | Introduces trained cross-pass mixing to a different architecture. Each pass has its own KV and recurrent state. Three passes use about 1.8× the state per token. | Evaluate the official 4-bit base and its own drafter first. If testing extra depth, include two passes and run entire conversations at one depth to retain cached prefixes. [Splash](https://github.com/incoai/splash/blob/1.7.7/docs/models.md#loop-adapters) |
| LoopCD | Uses an earlier pass to change the final token decision. An experimental Splash Inkling implementation raised GSM8K from 82/100 to 90/100 at a 768-token cap, and 93 to 95 at 1,536. The improvement came from fewer unfinished answers. | Most relevant when truncation is a measured failure. Qwen4 loop adapters in released Splash 1.7.7 require strength zero. Nanoattention demonstrates draft-on/off parity under a fixed LoopCD setting on stock Inkling. [Inkling experiment](https://github.com/incoai/splash/pull/851) · [Qwen4 implementation](https://github.com/incoai/splash/pull/997) · [nanoattention](https://github.com/justrach/nanoattention/releases/tag/v0.3.2) |
| DFlash 2 and prefix caching | The model-specific drafter proposes tokens and the target verifies them. Prefix reuse skips repeated input processing. The Qwen4 draft’s own greedy acceptance length varied from 4.93 tokens per verification on HumanEval to 3.01 on chat. | Keep both in speed comparisons, record actual reuse and acceptance, and use the drafter trained for each family. Token parity tests must use the same target, loop depth and decoding rule. [Draft card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| Inkblot | Edits Inkling’s loop controls. On the author’s small slice, three-pass stock and Inkblot scored 32/64 and 44/64 on DeepScaleR. A fourth Inkblot pass yielded 45/64. Terminal-Bench 4.1 completed 0/10 both before and after the edit against a forced four-pass stock control. | A separate three-pass math candidate. Its adapter, our AtomicChat checkpoint, and a Qwen4 loop adapter each have different training targets. [Inkblot results](https://github.com/eelbaz/Recursive-Self-Improving-Loopers) |

## Can Splash recognize our preferred Qwen checkpoint?

We downloaded the GGUF metadata for AtomicChat’s `AD-Q4_K_M` and F16 projector at revision `cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681`. On this Mac we ran `model-check` from an isolated Splash 1.7.7 release whose archive matched the publisher’s SHA-256. It recognized the 912-tensor text layout as `Qwen4-35B-A3B` in all four combinations of projector configuration on/off and RadixArk draft configuration present/absent. The projector header had 334 tensors. The check covered the text tensor layout and the derived vision and draft configurations. Full tensor contents, adapter behavior on these edited weights, image decoding, speed and output quality require a model load. [Local engine results](atomic-qwen4-layout.json) · [Pinned AtomicChat files](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/cad1f6be6a0dfaf5fa1fbdd47b2f7a18dd547681) · [Splash release](https://github.com/incoai/splash/releases/tag/1.7.7)

## Decision and unresolved questions

The first comparison that could justify changing the default is **AtomicChat Inkling versus one-pass Qwen4 on the same Mac**, measured at the same 4,096-token budget. Use verifiable code repairs, tool calls with a checked downstream result, and image questions. Match effective reasoning effort explicitly, record worst time as well as median, and count verified completions by a fixed wall-clock deadline. Test a two- or three-pass Qwen against the same one-pass base only where it repeatedly fixes failures that survive the faster configuration. A separate larger-budget arm would answer whether an optional deep mode earns its extra time.

The local measurements here cover Inkling. The Qwen quality counts come from external FP8 runs. Accuracy and latency on the local AtomicChat Qwen4 quant, vision accuracy with its projector, and useful recall near our configured 262,144-token context still require direct inference. The new research directory is within the non-Git `real-agent-lab` workspace. Pinned upstream revisions and model/runtime versions are linked above.
