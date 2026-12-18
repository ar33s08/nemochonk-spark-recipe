# NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview) on ONE DGX Spark (GB10 / SM121)

Updated 2026-12-18. Host: spark-fceb. Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

## CURRENT BEST (2026-12-18)

Runner: `run_best_mxfp4act.sh` (live) — 318 ms TTFT, chat ~40.3, code ~48, 3u ~96, 8u ~174.5 tok/s.
Safer-quality pick: `run_nvfp4gdn_spec2.sh` (MXFP8 activation) — 319 ms TTFT, chat 40.2,
code 45.9, 3u 103.7, 8u 169.8 tok/s.

- Image: `nemochonk-vllm:sm12x` = Mistral vLLM fork commit `16916ca8d` + PR #7 SM12x patch.
- Flags: `--load-format mistral --config-format mistral --tokenizer-mode mistral`,
  `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`,
  `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`,
  `--override-generation-config '{"min_p":0.005,"temperature":1.0,"top_p":1.0}'`,
  `--max-model-len 1048576 --max-num-seqs 8 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.88`.
- Head: `--hf-overrides '{"head_dtype":"bfloat16","text_config":{"head_dtype":"bfloat16"}}'`.
- Online quant targets: GDN `self_attn.{wqkv_gate,o_proj}` (32 layers) → `nvfp4_weight_only`;
  `mlp.routed_expert_{down,up}_proj` (28 + MTP) → `fp8_per_channel`; `lm_head` →
  `{"weight":"int4_per_group_32_asym"}` (object form required).
- Activation quant: `VLLM_HUMMING_INPUT_QUANT_CONFIG` with `$(cat ...)`:
  MXFP8: `{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}`;
  MXFP4: same with `float4e2m1`.
- MoE: Humming indexed (`w=float4e2m1`), KV 3.44M tokens = 3.28× @1M (MXFP8 variant).
- Persisted caches: `/home/areesm/.cache/huggingface`, `.cache/flashinfer`, `.triton`, `.cache/humming`.
- GB10 pins ~100 GB when vLLM container stops — every config change needs a host reboot before relaunch.
- `@reboot` cron currently absent during tuning; install final runner at the end.

## Historical baseline (2026-12-17, stock)

- TTFT short 415 ms; chat 20.6; code 25.3; 3u 68.5; 8u 122.9; KV 2.92M (2.79× @1M).
- Variants tested: grouped Humming slower; MTP5 & spec0 slower than MTP3 stock baseline;
  llama.cpp GGUF max 2k context unusable; Certus/TensorFold no MoE/MXFP4 support.
- Detailed results in `PERF-NOTES.md`.
