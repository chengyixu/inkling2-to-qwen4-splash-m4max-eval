# Local Inkling 2 Mini Uncensored

Updated 2026-11-29. The Desktop launcher, Magpie, and Pi expose a single local model on this Mac. Select **Inkling 2 Mini Uncensored · Local** in Pi. The local route is `inkling-local/inkling-mini-uncensored` (and `auto/inkling-mini-uncensored`). Existing Pi sessions may need `/reload` to see the updated catalog. There is no cloud route: the server binds loopback only and no SSH relay exposes it.

```sh
~/Desktop/local-llm.command start
~/Desktop/local-llm.command status
~/Desktop/local-llm.command stop
```

Inco **Splash 1.7.3** with **DFlash 2** speculative decoding starts at login via LaunchAgent `local.klik-models.uncensored` and binds `127.0.0.1:7871` with environment-passed Bearer authentication (`SPLASH_API_KEY` read from `deployment-state/api-key`, never in process arguments or the plist). Splash rejects arbitrary `Host` headers (HTTP 403) against DNS rebinding; no `--allowed-host` names are configured.

Splash keeps Inkling's Metal weights resident for 10 minutes after the last request, then releases them. An active model can use 18–31 GB of unified memory; idle release returns that memory and cuts the sustained memory pressure and fan noise. The persistent SSD prefix cache still holds up to 8 GiB under `deployment-state/splash-prefix-cache`, so a later request restores prefix state from disk.

The local Splash 1.7.3 `server/supervision.py` allows up to 30 minutes for model loading and Metal warmup at process startup. The longer window lets a slow start complete under heavy Mac load. It applies on the next process launch and leaves request deadlines and memory protection in effect.

The Desktop `start` command starts or verifies the service, `status` reports live readiness, and `stop` unloads the LaunchAgent and waits until both `launchd` unload and port release complete.

## Weights and runtime

| Component | Pin |
|---|---|
| Model | `AtomicChat/Inkling-2-Mini-Uncensored-GGUF` at `8da1bfa3bfd1a7c5f2533f4b758f2400047d980c`, baked `AD-Q4_K`, 16,525,559,776 bytes, SHA-256 `36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f` |
| Vision | AtomicChat F16 projector from the same revision, 639,348,448 bytes, SHA-256 `5a72e0b6e2bef13c3f455f4edb85df0c752b92ff76ab46af879eae088163efe6` |
| Draft | `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors`), 989,975,616 bytes, SHA-256 `217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee` |
| Engine | Inco **Splash 1.7.3** (`splash-1.7.3-arm64-macos26.tar.gz`, Metal engine binary SHA-256 `06c55c7c3b2a615712825e5cc641161b3ad82e66b86217e03c160318b1d08f9b`) under `research/inkling-mini-accel/runtime/splash-1.7.3` |
| Assembly | Local Splash descriptor at `research/inkling-mini-accel/splash-models/.selections/inkling-mini-uncensored-direct/model.json` (SHA-256 `9796cbfe7e34bc2afe921c5b489aa9dcfb2d6c452eafd967b01bd9d05fac919b`), built by `research/inkling-mini-accel/build_splash_assembly.py` |

`deployment_profiles.py` defines the launch command. One request lane is configured for a 262,144-token context window with dynamic paged symmetric INT8 KV cache, `--verify-rows auto` adaptive DFlash 2 block verification, `--idle-release 10m`, and `--persistent-cache --max-cache-disk 8G`. Magpie advertises a 4,096-token default output limit. Splash exposes OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` on the same authenticated port.

The assembly chat template selects the direct-answer channel when `reasoning_effort` is absent or `none`, keeps tool selection open for tool-enabled requests, and enables the thinking channel for positive `reasoning_effort` (`low`, `medium`, `high`, `max`).

## Verification and prior deployment

- [Splash + DFlash 2 acceleration report](research/inkling-mini-accel/REPORT.md)
- [Controlled paired A/B measurements](research/inkling-mini-accel/measurements/paired-ab/)
- [Live production verification](research/inkling-mini-accel/measurements/live-verification.json)
- [Prior Metal llama.cpp + DSpark study](research/inkling-mini-metal/REPORT.md)

The previous `llama.cpp` + DSpark runtime (`research/inkling-mini-metal`) and HauhauCS archive (`archive/hauhaucs-to-inkling-20261122/`) remain on disk as reference baselines; only the Splash LaunchAgent runs in production. Near-limit 262K recall and sustained 262K prefill remain unmeasured.
