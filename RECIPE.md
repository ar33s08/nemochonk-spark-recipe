# NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview) on ONE DGX Spark (GB10 / SM121)

Updated 2026-12-18. Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
See `README.md` for install steps (human and AI-agent friendly) and `PERF-NOTES.md`
for the full experiment history.

## HUMMING RECIPE (measured)

Runner: `run_humming_both_m64_pinned.sh` — **57.5 chat / 65.6 code tok/s (1 user);
123.1 / 194.1 / 260.1 / 363.0 / 430.2 / 480.5 tok/s total at 3 / 8 / 16 / 32 / 48 / 64 users;
305 ms short TTFT; 3,676 tok/s cold 32k prefill; KV 3.47M tokens (3.31× @1M); 0 errors.**

- Image: `nemochonk-vllm:sm12x` = Mistral vLLM fork commit `16916ca8d` + PR #7 SM12x patch.
- Flags: `--load-format mistral --config-format mistral --tokenizer-mode mistral`,
  `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`,
  `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice`,
  `--override-generation-config '{"min_p":0.005,"temperature":1.0,"top_p":1.0}'`,
  `--max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.88`.
- Docker: `--cpuset-cpus 5-9,15-19` (GB10 P-cores).
- Head: `--hf-overrides '{"head_dtype":"bfloat16","text_config":{"head_dtype":"bfloat16"}}'`.
- Kernels: `--kernel-config '{"linear_backend_per_quant":{"mxfp8":"humming","nvfp4_w4a16":"humming"}}'`.
- Online quant targets: GDN `self_attn.{wqkv_gate,o_proj}` (32 layers) → `nvfp4_weight_only`;
  `mlp.routed_expert_{down,up}_proj` (28 + MTP) → `fp8_per_channel`; `lm_head` →
  `{"weight":"int4_per_group_32_asym"}` (object form required).
- Activation quant: `VLLM_HUMMING_INPUT_QUANT_CONFIG` =
  `{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}`.
- MoE: Humming indexed (`w=float4e2m1`), `fp8_ds_mla` KV cache, 1M context per request.
- GB10 can pin memory after a stopped vLLM container; reboot before relaunching a
  different config. `start.sh` mounts `$HOME/.cache/huggingface` and auto-detects the model snapshot.

## Stock baseline (for comparison)

- TTFT short 415–417 ms; chat 20.9; code 25.3; 3u 68.5; 8u 115–123 tok/s;
  KV 2.92M tokens (2.79× @1M); max_num_seqs=8; MTP3; Humming indexed experts.
- Intermediate tuning runs and rejected experiments are in `PERF-NOTES.md`.

## Attribution and licenses

The Mistral fork and vLLM are Apache-2.0 licensed. The SM12x patch is derived
from [Mistral PR #7](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7)
by Gaetan Lepage. See `NOTICE` and `LICENSE`. Model weights are governed by
`MODEL_LICENSE.md`; no weights are included.
