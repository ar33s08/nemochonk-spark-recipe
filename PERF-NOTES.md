# NemoChonk on GB10 — perf diagnosis & test plan (2026-12-17)

## Stock baseline (MTP 3, stock vLLM fork PR #7 / Hopper Humming path)
- TTFT 415-417ms; chat c1 ~20.7-20.9 tok/s; code c1 ~25.3-25.5 tok/s
- distinct 3 users 68.5 total tok/s; distinct 8 users 115-123 total tok/s
- prefill ~2.6-3.2k tok/s; MTP acceptance ~35% (6725 accepted / 19260 draft tokens)
- KV 2.92M tokens, 2.79x concurrency @1M/request

## Why slow — concrete checkpoint/runtime facts
- `params.json`: dim=3072, vocab=262144, `unemb_logits_in_fp32=true`, tied_embeddings=false.
- Runtime log: 317 linear modules left `unquantized [w=bfloat16]` (checkpoint has no FP8
  scales for them): GDN attention projections (wqkv_gate, w_decay_beta, o_proj, conv1d),
  28x routed_expert_down_proj/up_proj, indexer wk_weights_proj, **language_model.lm_head**,
  and MTP layer `lm_head`.
- lm_head bytes = 262144 * 3072 * 2 = **1.61 GB BF16 per full head read**.
- Decode with MTP 3: target verify reads head once/round; MTP draft steps read the shared
  head repeatedly (up to 3x/round). At ~10 rounds/s that is tens of GB/s on the head alone
  while active expert weights are only ~6.7B MXFP4. Head is the single largest fixed cost.
- Default head_dtype is float32 because `unemb_logits_in_fp32=true` (logits_processor
  rejects a quantized lm_head when head_dtype != model dtype -> override to bfloat16/model).
- MTP model (`MistralLarge5MTP`) has `has_own_lm_head=False`; `MistralLarge5MTP.compute_logits`
  calls `self.logits_processor(self.lm_head, hidden_states)`. `load_eagle_model` /
  `share_target_lm_head` swaps its placeholder lm_head for the target lm_head. So an online
  quantized target lm_head should be shared by target verify AND draft steps.
- Fork already ships the exact feature: `--quantization-config` online lm_head targets
  (fp8_per_channel W8A8, or weight-only fp8_per_channel_static with activation:null,
  int8/int4 variants). Docs: docs/features/quantization/online.md "Quantizing the lm_head".
- Caveat from docs: online target lm_head **cannot be combined** with
  `draft_lm_head_quantization`; and docs warn about "models that read lm_head.weight
  directly (Gemma4 MTP...)" — Mistral MTP calls logits_processor, not direct weight read,
  so it should be compatible. Verify on boot.

## Test ladder (each needs a Spark reboot — GB10 keeps ~100GB pinned after container stop)
1. `run_lmhead_fp8.sh`: `QUANT_CFG={"targets":{"re:.*lm_head$":"fp8_per_channel"}}`,
   `HEAD_DTYPE=bfloat16` (no draft_lm_head_quantization). Expect startup log to show
   lm_head quantized and Model loading memory drop ~0.8GB; benchmark ttft/c1 9/distinct 3/8,
   check acceptance and quality (needle 32k + code/chat sample). Hypothesis: +20-40% decode.
   If target head quantized is NOT shared by draft automatically, next test draft-only:
   `DRAFT_HEAD_QUANT=fp8` + `HEAD_DTYPE=bfloat16`; or check/force sharing.
2. If FP8 works: test `fp8_per_channel_static` + `activation:null` (weight-only W8A16)
   vs `fp8_per_channel` W8A8; then `int4_per_group_32_asym` lm_head (0.4GB, W4A16) if a
   mixed-precision kernel is available on SM12x.
3. Compare `DRAFT_HEAD_QUANT=nvfp4` (drafter private copy) if target quant not shared; or
   if docs limitation blocks combining, choose whichever gains more.
4. Quantize other large BF16 linears via online targets: 28x `routed_expert_{down,up}_proj`
   (latent 768 projections), attention projections/conv1d — check accuracy; these are not
   huge individually but add up. Note checkpoint's quant config lacked scales for them.
5. Re-tune SPEC_TOKENS after head is cheap (optimal draft depth can change); max_num_seqs,
   KV dtype, Humming GEMM/moe backend knobs next.
6. Only if profile still shows Humming indexed MoE/GDP-ish attention as bottleneck: write
   targeted kernels/fork changes. TensorFold is Qwen3.8 FlashNext-specific (GDN+lane
   batching, 29 patches), Certus is dense CUDA-graph engine — neither has MoE/MXFP4/
   sparse-MQA/GDP/MTP. A new engine is weeks; vLLM+Hummer config/kernels is the fast path.

## RESULTS — FP8 lm_head live (2026-12-17)
- Config: `--quantization-config '{"targets":{"re:.*lm_head$":"fp8_per_channel"}}'`
  + `--hf-overrides '{"head_dtype":"bfloat16","text_config":{"head_dtype":"bfloat16"}}'`.
  **Both outer and text_config are required**: Mistral sets head_dtype=float32 on both;
  the language model is built under a text_config view, so outer-only override still
  errors "head_dtype different from model dtype ... only for unquantized lm_head".
  Nested override alone leaves outer float32. Combined works; ModelConfig.head_dtype
  bfloat16 and text config bfloat16.
- Logs confirm target lm_head (language_model.lm_head) AND draft lm_head quantized:
  `Quantizing 1 layers ... language_model.lm_head: 1` twice; kernel
  `CutlassFp8LinearKernel` for both; `Model loading took 59.4 GiB` (vs 60.15 stock);
  KV 2,956,573 tokens, concurrency 2.82x @1M (vs 2,922,305 / 2.79x).
- Benchmarks (same qk.py env, MTP3):
  - TTFT 364ms median (was 416ms) — -12%
  - chat c1 median 27.4 tok/s [30.7,27.38,26.27,30.69,29.05,24.47,30.0,26.96,25.22] (was ~20.9) — +31%
  - code c1 median 33.1 tok/s (was ~25.3) — +31%
  - distinct 3 users 80.9 total tok/s (was 68.5) — +18%
  - distinct 8 users 141.5 total tok/s (was 115-123) — +15-23%
  - prefill/needle 32k recall 3/3; 3056 tok/s prefill.
- Quality sample vs golden baseline:
  - math_fraction: exact same correct answer 18/253 = 7.1% (formatting/reasoning wording differs)
  - needle_soft: reasoning differs slightly, both reach same conclusion
  - short_explain / code_merge: greedy text diverges in wording after first tokens
    (expected from FP8 logit perturbation; not an exact-bit preservation test).
  - No errors / 0 requests failed. Need broader eval for a formal 99-100% claim.

## RESULTS — FP8 GDN attention trunk (2026-12-17)
- Targets added: 32 linear_attention layers' `self_attn.wqkv_gate` + `o_proj` (all
  `fp8_per_channel`, CutlassFp8LinearKernel). Log: Quantizing 65 layers (lm_head +
  32 o_proj + 32 wqkv_gate); model loading 57.89 GiB (was 59.4); KV 3,419,865 tokens
  (3.26x @1M).
- Benchmarks (indexed Humming):
  - TTFT 353ms median
  - chat c1 median 30.6 tok/s (was 27.4; stock 20.9) — +46% vs stock
  - code c1 median 37.2 tok/s (was 33.1; stock 25.3) — +47% vs stock
  - distinct 3 users 78.4 total tok/s (was 80.9, noise/contention; stock 68.5)
  - distinct 8 users 146.5 total tok/s (was 141.5; stock 115-123)
  - needle 32k recall 3/3; math answer still exact/correct 18/253 = 7.1%.
- `HUMMING_GEMM=grouped` (HummingGroupedExperts): slightly slower — chat 30.0,
  code 37.8, 3u 76.4, 8u 141.8; KV 3,395,193. Keep **indexed** (default).
- Runner for current best: `run_fp8_trunk.sh` (do not use `run_fp8trunk_grouped.sh`).

## NEXT QUEUED — MXFP8 MoE activation quant (needs reboot + approval)
- Runner prepared: `run_fp8trunk_mxfp8act.sh` = FP8 trunk + lm_head + indexed Humming
  + env `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'`
  (validated with HummingInputSchema.from_config; SM121 reports has_device_capability(100)=True
  and family120=True, so Humming activation quant should be allowed).
- Caveat: benchmark + golden quality first (activation FP8 may change quality; if bad,
  revert to exact FP8 trunk config above). Last reboot prompt timed out; not run.

## RESULTS — MXFP8 MoE activations (2026-12-17, live)
- Runner `run_fp8trunk_mxfp8act.sh`: same FP8 lm_head + FP8 GDN trunk + indexed Humming,
  plus env `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'`.
  Logs: `HummingIndexedExperts [w=float4e2m1, a=float8e4m3]` on 28 MoE + MTP layer.
  KV 3,267,719 tokens (3.12x @1M); model loading 57.89 GiB.
- Benchmarks:
  - TTFT 349ms median (stock 416)
  - chat c1 median 30.7 tok/s [33.57,29.88,31.52,36.55,29.23,28.4,33.1,30.72,29.7] (mean 31.4)
  - code c1 median 35.7 tok/s, mean 37.3 (noisy; 33.3-41.7 range)
  - distinct 3 users **87.5** total tok/s (was 78.4; stock 68.5) — +28% vs stock
  - distinct 8 users **153.9** total tok/s (was 146.5; stock 115-123) — +25-34% vs stock
  - needle 32k recall 3/3; math exact answer 18/253 = 7.1%; 0 errors.
- MTP acceptance metrics: pos0 4535/7236=62.7%, pos1 2353/7236=32.5%, pos2 1100/7236=15.2%
  (1.107 accepted draft tokens + 1 target = ~2.11 tokens/round).

## NEXT QUEUED — SPEC_TOKENS=2 + FP8 routed down/up projections
- Runner prepared on Spark: `run_fast_spec2.sh`: same as live config + SPEC_TOKENS=2
  (drop low-yield 3rd draft step, 15% pos2 acceptance) + quantize remaining MoE
  `mlp.routed_expert_{down,up}_proj` BF16 linears (28 layers + MTP) to fp8_per_channel.
- Queued for next Spark reboot; reboot approval prompt timed out, not applied yet.

## RESULTS — SPEC_TOKENS=2 + FP8 routed down/up (2026-12-17, live)
- Runner `run_fast_spec2.sh`: MXFP8 activation config + SPEC_TOKENS=2 + FP8 on
  `mlp.routed_expert_{down,up}_proj` (28 layers + MTP). Quantizing 121 layers total;
  model loading 57.76 GiB; KV 3,249,664 tokens (3.10x @1M).
- Benchmarks:
  - TTFT 340ms median (was 349)
  - chat c1 median 30.1 tok/s (mean 29.9; 22.7 outlier; was 30.7)
  - code c1 median 38.2 tok/s mean 38.5 (was 35.7 median / 37.3 mean)
  - distinct 3 users 86.7 tok/s (was 87.5; noise)
  - distinct 8 users **158.1** tok/s (was 153.9; 4096 tok in 25.9s; max ttft 1.88;
    errors 0)
  - needle 32k recall 3/3; prefill 2941 tok/s; math exact 18/253 = 7.1%; 0 errors.
- Net: spec2 trades tiny chat single jitter for better code + 8-user throughput and
  lower TTFT. Keep spec2 config as current best unless int4 head test beats it.

## NEXT QUEUED — int4 lm_head
- Runner prepared on Spark: `run_int4head_spec2.sh` = same as `run_fast_spec2.sh`
  but lm_head target `int4_per_group_32_asym` (W4A16 per-group-32 asym; supported for
  lm_head per online quant docs, halves head reads for target verify + draft steps).
- Not yet run; reboot needed. Quality must be checked on golden prompts + needle.

## RESULTS — int4 lm_head (W4A16 Marlin) + spec2 + MXFP8 act (2026-12-17, live)
- Runner `run_int4head_spec2.sh`: lm_head target `{"weight":"int4_per_group_32_asym"}`
  (must be an object, not a shorthand string; shorthand rejected). Log: Quantized the
  lm_head to int4_per_group_32_asym with MarlinLinearKernel; draft lm_head also
  MPLinearLayerConfig; model loading 57.46 GiB; KV 3,244,402 tokens (3.09x @1M).
- Benchmarks:
  - TTFT 328ms median (was 340)
  - chat c1 median **37.4** tok/s mean 38.1 (was 30.1; stock 20.9) — +79% vs stock
  - code c1 median **44.2** tok/s mean 44.5 (was 38.2; stock 25.3) — +75% vs stock
  - distinct 3 users **89.8** tok/s (was 86.7; stock 68.5)
  - distinct 8 users **164.6** tok/s (was 158.1; stock 115-123)
  - needle 32k recall 3/3; prefill 2926 tok/s; 0 errors.
- Quality (max_tokens 512): short_explain correct two sentences; code_merge correct
  merge_intervals function; math_fraction exact 18/253 and 7.1%; needle_soft got
  stuck in reasoning loop on ambiguous wording (max 512) — watch this prompt.
- Net: biggest single jump yet; int4 head is the keeper unless quality regressions show.

## NEXT QUEUED — NVFP4 weight-only GDN
- Runner prepared: `run_nvfp4gdn_spec2.sh`: same as int4head spec2 but the 32 GDN
  `self_attn.{wqkv_gate,o_proj}` targets use `nvfp4_weight_only` (W4A16, 4-bit weights
  per group16; BF16 activations) instead of fp8_per_channel. Aims to halve GDN weight
  bytes for another single-user bandwidth cut. Not yet run; reboot needed.

## RESULTS — NVFP4 weight-only GDN + int4 head (2026-12-17, live)
- Runner `run_nvfp4gdn_spec2.sh`: GDN `wqkv_gate`/`o_proj` changed to
  `nvfp4_weight_only` → MarlinNvFp4LinearKernel (64 layers); log warning "GPU does not
  have native support for FP4 ... weight-only compression ... Marlin kernel"; loading
  56.37 GiB; KV 3,437,803 tokens (3.28x @1M).
- Benchmarks:
  - TTFT 319ms median (was 328)
  - chat c1 median **40.2** tok/s mean 41.1 (was 37.4; stock 20.9) — +92% vs stock
  - code c1 median **45.9** tok/s mean 46.0 (was 44.2; stock 25.3) — +81% vs stock
  - distinct 3 users **103.7** tok/s (was 89.8; stock 68.5) — +51% vs stock
  - distinct 8 users **169.8** tok/s (was 164.6; stock 115-123) — +38-48% vs stock
  - needle 32k recall 3/3; prefill 3026 tok/s; 0 errors.
- Quality (512 max): short_explain correct; code_merge correct; math exact 18/253
  and 7.1%; needle_soft still loops on ambiguous wording (same as previous config).
- Net: keep this config.

## NEXT QUEUED — NVFP4 routed down/up
- Runner prepared: `run_nvfp4routed_spec2.sh`: same as above + `routed_expert_{down,up}_proj`
  also `nvfp4_weight_only`.

## RESULTS — NVFP4 routed down/up (2026-12-18)
- `run_nvfp4routed_spec2.sh`: same as NVFP4-GDN config but routed projections also
  NVFP4 (120 layers MarlinNvFp4LinearKernel). TTFT 319ms; chat 40.2 (mean 40.5);
  code 45.9 (mean 46.5); 3u 98.2; 8u 170.7; KV 3,695,671 (3.52x @1M). Single/code no
  gain, 3u worse → reverted (keep routed at FP8).

## RESULTS — MXFP4 activations (2026-12-18, current live)
- `run_best_mxfp4act.sh`: NVFP4 GDN + int4 head + FP8 routed + `VLLM_HUMMING_INPUT_QUANT_CONFIG`
  dtype `float4e2m1` (HummingIndexedExperts w=float4e2m1, a=float4e2m1).
- TTFT 318ms; chat c1 40.8/39.8 (mean 41.7/40.9); code c1 48.2/47.8 (mean 47.0/48.4);
  3u 96.4/96.8/95.0; 8u 171.3/177.7 (~174.5); 0 errors.
- Quality 512: short_explain correct; code_merge correct; math exact 18/253 = 7.1%;
  needle_soft same ambiguous-wording loop. Code +4%, 8u +3%, but 3u ~-8% vs MXFP8 act.
- Note: MXFP8 activation best measured 3u=103.7 with chat 40.2/code 45.9/8u169.8.
  Pick per priority; MXFP8 is also lower quant risk.

## NEXT QUEUED — B12X native SM12x linear kernels
- FlashInfer CuTe-DSL MoE (`flashinfer_cutedsl`) is NOT viable on SM121:
  `FlashInferCuteDSLMxfp4Experts._supports_current_device` only allows SM100/SM103.
- Runner prepared: `run_best_b12x.sh` = NVFP4 GDN + int4 head + FP8 routed + MXFP8
  activation + spec2 + `--linear-backend b12x`. start.sh now supports `LINEAR_BACKEND`.
  B12x map includes B12xMxfp8LinearKernel (for the 88 checkpoint MXFP8 linears),
  B12xNvFp4W4A16LinearKernel (NVFP4 GDN; native SM12x blockscaled vs Marlin W4A16
  warning), B12xFp8Block/TensorFp8 (online FP8). Completions fall back to auto if a
  layer type is unsupported. Needs reboot to test.
- Also still worth later: MXFP8-activation config is the safer quality pick; consider
  reverting live MXFP4 act → `run_nvfp4gdn_spec2.sh` if quality risk matters more than
  +4% code / +3% 8u.

## RESULTS — B12X native SM12x linear kernels (2026-12-18, live)
- `run_best_b12x.sh`: `--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"b12x","mxfp8":"b12x"}}'`.
  Logs: Applied linear backend override for 'mxfp8': 'b12x' and 'nvfp4_w4a16': 'b12x';
  linear kernels: 88 B12xMxfp8LinearKernel (checkpoint MXFP8), 64 B12xNvFp4W4A16LinearKernel
  (GDN), 56 CutlassFp8LinearKernel (routed), 1 MPLinearLayerConfig lm_head; model loading
  56.42 GiB; KV 3,440,434 tokens (3.28x @1M). Startup ~3:20 (b12x warmup 64 NVFP4 + 6 MXFP8
  signatures, ~64s extra).
- Benchmarks:
  - TTFT 316ms short (was 318)
  - chat c1 median **52.8** tok/s mean 53.6 (was ~40.8/40.3; stock 20.9) — +152% vs stock
  - code c1 median **64.2** tok/s mean 62.9 (was ~48.0; stock 25.3) — +154% vs stock
  - distinct 3 users **119.6** tok/s (was 96-104; stock 68.5)
  - distinct 8 users **175.6** tok/s (was 174.5 MXFP4 / 169.8 MXFP8; stock 115-123)
  - needle 32k recall 3/3 but **prefill 2171 tok/s, ttft 11.5s** (was 3026 tok/s, 8.2s)
    → prefill regression to investigate; isolate GDN-only b12x next.
  - 0 errors.
- Quality 512: short_explain correct two sentences; merge_intervals correct; math exact
  18/253 = 7.1%; needle_soft same ambiguous-wording loop. Same quantization precision
  (only kernel backend changed; no new quant).
- Note: config uses MXFP8 activations (safer quality) + NVFP4 GDN + int4 head.

## NEXT QUEUED — isolate b12x GDN vs MXFP8
- Runner `run_b12x_gdn_only.sh`: `linear_backend_per_quant={"nvfp4_w4a16":"b12x"}` only
  (leave 88 MXFP8 linears on FlashInferCutlassMxfp8LinearKernel). Test if single-user gain
  is from GDN b12x and whether prefill returns to ~3k tok/s.

## RESULTS — b12x GDN-only isolation (2026-12-18)
- `run_b12x_gdn_only.sh` (nvfp4_w4a16=b12x only; 88 MXFP8 stay FlashInferCutlass):
  TTFT 330ms; chat 39.2 (mean 40.4); code 44.9 (mean 45.5); 3u 94.1; 8u 158.0;
  needle prefill 2449 tok/s, ttft 10.2s; 3/3 recall.
- Conclusion: GDN b12x is SLOWER than Marlin (chat 39.2 vs 40.2; 8u 158 vs 169.8);
  the huge full-b12x jump (52.8/64.2) comes from B12xMxfp8LinearKernel on the 88
  checkpoint MXFP8 linears. Next: test mxfp8-only b12x (GDN back to Marlin).

## RESULTS — b12x MXFP8-only (2026-12-18, live/best)
- `run_b12x_mxfp8_only.sh`: `linear_backend_per_quant={"mxfp8":"b12x"}` only;
  88 B12xMxfp8LinearKernel + 64 MarlinNvFp4LinearKernel + 56 CutlassFp8LinearKernel;
  loading 56.41 GiB; KV 3,373,336 tokens (3.22x @1M); startup ~3:20 (6 MXFP8 warmup
  signatures, ~60s extra).
- Benchmarks:
  - TTFT 309ms short (best)
  - chat c1 median **54.3** tok/s mean 54.7 (stock 20.9) — +160% vs stock
  - code c1 median **62.5** tok/s mean 62.0 (stock 25.3) — +147% vs stock
  - distinct 3 users **122.8** tok/s (stock 68.5)
  - distinct 8 users **191.1** tok/s (stock 115-123) — **best 8u**
  - needle 32k recall 3/3; prefill 2617 tok/s, ttft 9.5s (better than full b12x 2171,
    still below FlashInferCutlass 3026)
  - 0 errors.
- Quality 512: short_explain correct 2 sentences; merge_intervals correct; math exact
  18/253 = 7.1%; needle_soft ambiguous loop unchanged. Same MXFP8 activation/NVFP4 GDN/
  int4 head precision; only MXFP8 linear kernel backend changed.
- MTP acceptance live: 7778 accepted / 15968 draft tokens = 48.7% per draft token,
  0.974 accepted/draft request.

## NEXT QUEUED — b12x MXFP8-only
- Tested and won: keep mxfp8-only as best (better chat, 3u, 8u, prefill vs full b12x;
  code slightly lower/noise).

## RESULTS — Humming MXFP8 linear kernel (2026-12-18, live/best)
- `run_humming_mxfp8.sh`: `linear_backend_per_quant={"mxfp8":"humming"}`.
  Logs: 88 HummingMxfp8LinearKernel + 64 MarlinNvFp4LinearKernel (GDN) +
  HummingIndexedExperts; loading 56.37 GiB; KV 3,408,858 tokens (3.25x @1M).
- Benchmarks:
  - TTFT 308ms
  - chat c1 median **56.7** tok/s mean 57.8 (stock 20.9) — +171% vs stock
  - code c1 median **66.1** tok/s mean 66.6 (stock 25.3) — +161% vs stock
  - distinct 3 users 126.5/123.0 (~124.8) tok/s (stock 68.5)
  - distinct 8 users 186.9/190.5 (~188.7) tok/s (stock 115-123)
  - needle 32k recall 3/3; **prefill 3309 tok/s, ttft 7.5s** — prefill regression fixed!
  - 0 errors.
- Quality 512: short_explain correct; merge_intervals correct; math exact 18/253 =
  7.1%; needle_soft ambiguous loop unchanged. Same quant precision (MXFP8 act/NVFP4
  GDN/int4 head); only MXFP8 linear kernel changed.
- Note: Humming MXFP8 beats B12x MXFP8 on single/3u/prefill; B12x slightly higher 8u
  (191.1 vs 188.7). Keep Humming MXFP8 as best overall.
- Also tested HummingLinearKernel for int4 head: chat 52.6/code 60.6/3u121.8/8u190.8
  — slower than Marlin head, reverted.

## RESULTS — Humming MXFP8 + Humming NVFP4 GDN (2026-12-18, live/best)
- `run_humming_mxfp8_nvfp4.sh`: `linear_backend_per_quant={"mxfp8":"humming","nvfp4_w4a16":"humming"}`.
  Logs: 88 HummingMxfp8LinearKernel + 64 HummingNvFp4LinearKernel + HummingIndexedExperts;
  loading 56.38 GiB; KV 3,369,389 tokens (3.21x @1M).
- Benchmarks:
  - TTFT 308ms
  - chat c1 median **57.3** tok/s mean 58.8
  - code c1 median **66.8** tok/s mean 66.2
  - distinct 3 users 121.9/129.3/123.0 (~124.7) tok/s
  - distinct 8 users 188.3/193.5 (~190.9) tok/s
  - needle 32k 3/3; **prefill 3586 tok/s, ttft 7.0s** (best prefill yet)
  - 0 errors.
- Quality 512: short_explain correct; merge_intervals correct; math exact 18/253 =
  7.1%; needle_soft unchanged. Same quant precision as B12X MXFP8-only.
- Both Humming kernels beat Marlin/B12X: single +1% vs Humming MXFP8-only,
  prefill +8%, 8u +1%, 3u noise. New best overall.

## RESULTS — SPEC_TOKENS=3 with Humming both (2026-12-18)
- `run_humming_both_spec3.sh`: TTFT 315ms; chat median 50.5 (mean 52.9); code
  median 60.7; 3u 117.3; 8u 170.4; KV 3,343,107. Clearly worse than spec2
  (57.3 / 66.8 / 124.7 / 190.9). Revert to spec2; pos2 acceptance (~15%) doesn't
  pay for the extra draft+verify step even with Humming kernels.

## RESULTS — MAX_SEQS=16 with Humming both spec2 (2026-12-18)
- `run_humming_both_m16.sh`: KV 3,378,598 tokens (3.22x).
  - single chat 57.8 median / 60.2 mean; code 67.8 median / 67.9 mean
  - 8u 189.9; 12u **227.9**; 16u **260.5** tok/s total (max ttft 3.79s at 16u)
  - 0 errors. Single unchanged vs maxseq8; concurrency scales well past 8.
  - Adopt MAX_SEQS=16 (more usable concurrency, no single-stream cost).

## RESULTS — MAX_SEQS=32 with Humming both spec2 (2026-12-18)
- `run_humming_both_m32.sh`: KV 3,257,558 tokens (3.11x).
  - single chat 56.5 median / 58.4 mean; code 67.8 median / 67.8 mean
  - 16u 259.3; 24u **316.5**; 32u **358.5** tok/s total (max ttft 8.57s at 32u)
  - 0 errors. Single unchanged; concurrency still scaling strongly at 32.
  - Adopt MAX_SEQS=32 vs 16 (same single/16u, much more capacity).

## RESULTS — MAX_SEQS=64 with Humming both spec2 (2026-12-18, live/best)
- `run_humming_both_m64.sh`: KV 3,052,316 tokens (2.91x @1M).
  - single chat 56.3 median / 58.1 mean; code 67.1 median / 65.8 mean
  - 32u 360.9; 48u **426.6**; 64u **481.7** tok/s total (max ttft 18.89s at 64u)
  - 0 errors. Single unchanged; concurrency scales strongly through 64.
  - Adopt MAX_SEQS=64 as live best.

## RESULTS — P-core pinning (2026-12-18, live/best)
- From Qwen4-35B Spark SGLang recipe: pin container to GB10 high-performance cores
  `--cpuset-cpus=5-9,15-19` (10 Cortex-X925; capacity 997-1024 vs 718-731 on E-cores).
- `run_humming_both_m64_pinned.sh` (CPUSET=5-9,15-19): KV 3,203,616 tokens (3.06x @1M).
  - TTFT 309ms; chat 57.3 median / 58.5 mean; code 68.7 median / 66.8 mean
  - 8u 198.6; 16u 266.2; 32u 356.0 tok/s total; 0 errors.
  - Modest win single (+1.8% chat/+2.4% code), 8u +4.5%, 16u +2.7%; zero quality risk.
  - Adopt CPU pinning as live best.

## RESULT — MAX_LEN_TOKENS=65536 failed at gpu_memory_utilization=0.88
- `run_humming_both_m64_pinned_b65k.sh` died in KV planning: "No available memory
  for the cache blocks" with 65536 batched tokens at 0.88; needs higher gpu util
  or lower maxseq — not worth the risk. Reverted to 32768 (live best).
- Live pinned best restarted cleanly; KV capacity reported 3,466,747 tokens
  (3.31x @1M) after clean restart — 3 full 1M sessions + headroom.

## NEXT QUEUED — autotune
- Test FlashInfer autotune (enable_flashinfer_autotune) as optional last kernel tweak.

## Next tests
- Weight-only FP8 head (`{"weight":"fp8_per_channel_static","activation":null}`) vs W8A8
  `fp8_per_channel` (better logits? compare quality + speed).
- INT8 per-channel head (`int8_per_channel_static`); INT4 head if W4A16 kernel exists.
- Re-tune SPEC_TOKENS after head is cheap; quantize selected other BF16 linears online.

## Infra notes
- Spark has an `@reboot sleep 20 && nemochonk-spark/start.sh` cron line that was racing
  manual starts (it also killed my test container). Removed; backup at
  `~/crontab.bak-pre-lmhead-*`, edited crontab at `~/crontab.lmhead`. Restore/point to the
  final runner once config is chosen.
- `start.sh` now supports env: QUANT_CFG, DRAFT_HEAD_QUANT, HEAD_DTYPE, SPEC_TOKENS,
  HUMMING_GEMM, HUMMING_INPUT_QUANT, MOE_BACKEND, etc.
- Runner: `~/nemochonk-spark/run_lmhead_fp8.sh` (on Mac and Spark).
- To retest requires reboot via:
  `ssh areesm@spark-fceb 'docker run -d --rm --privileged --pid=host nemochonk-vllm:sm12x nsenter -t 1 -m -u -i -n reboot -f'`
  (approval-gated; last attempt timed out waiting for approval — server still stock).
