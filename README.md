# NemoChonk Nano 95B-A7B on one DGX Spark (GB10 / SM121)

Private recipe repo for serving `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a single
DGX Spark with 1M context, MTP speculative decoding, and online quantization tuning.

## Current best

Runner: `run_humming_both_m64_pinned.sh` (live 2026-12-18) — **Humming MXFP8 + Humming NVFP4 GDN, MAX_SEQS=64, P-core pinned**

| Stage | TTFT | Chat 1u | Code 1u | 3 users | 8 users |
|---|---|---|---|---|---|
| Stock | 416 ms | 20.9 | 25.3 | 68.5 | 115–123 |
| +FP8 lm_head + GDN | 353 ms | 30.6 | 37.2 | 78.4 | 146.5 |
| +MXFP8 MoE activations | 349 ms | 30.7 | ~36–37 | 87.5 | 153.9 |
| +MTP spec2 + FP8 routed | 340 ms | 30.1 | 38.2 | 86.7 | 158.1 |
| +int4 lm_head (W4A16 Marlin) | 328 ms | 37.4 | 44.2 | 89.8 | 164.6 |
| +NVFP4 GDN (MXFP8 act) | 319 ms | 40.2 | 45.9 | 103.7 | 169.8 |
| +MXFP4 MoE activations | 318 ms | ~40.3 | ~48.0 | ~96 | ~174.5 |
| +B12X MXFP8 + B12X GDN | 316 ms | 52.8 | 64.2 | 119.6 | 175.6 |
| +B12X MXFP8 only | 309 ms | 54.3 | 62.5 | 122.8 | 191.1 |
| +Humming MXFP8 | 308 ms | 56.7 | 66.1 | 124.8 | 188.7 |
| **+Humming NVFP4 GDN (live)** | **308 ms** | **57.3** | **66.8** | **124.7** | **190.9** |

`run_humming_both_m64.sh` keeps the same quantization precision (int4 head,
MXFP8 activations) and uses Humming kernels for the 88 MXFP8 linears and the
64 NVFP4 GDN projections; routed FP8 stays on Cutlass. MAX_SEQS=64 scales
concurrency: 32u 360.9, 48u 426.6, 64u 481.7 tok/s total. 32k needle prefill
3586 tok/s (ttft 7.0s).

## Best config (recipe)

- Image: `nemochonk-vllm:sm12x` (vLLM fork at commit `16916ca8d` + PR #7 SM12x patch).
- `--load-format mistral --config-format mistral --tokenizer-mode mistral`
- `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`
- `--max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.88`
- Docker `--cpuset-cpus 5-9,15-19` (GB10 P-cores; capacity 997-1024 vs 718-731 on E-cores).
- `--hf-overrides '{"head_dtype":"bfloat16","text_config":{"head_dtype":"bfloat16"}}'`
- `--kernel-config '{"linear_backend_per_quant":{"mxfp8":"humming","nvfp4_w4a16":"humming"}}'` (Humming native kernels for the 88 MXFP8 linears and 64 NVFP4 GDN projections; routed FP8 stays Cutlass).
- `--quantization-config` targets:
  - 32 attention layers' `self_attn.{wqkv_gate,o_proj}` → `nvfp4_weight_only`
  - `mlp.routed_expert_{down,up}_proj` (28 + MTP) → `fp8_per_channel`
  - `lm_head` → `{"weight":"int4_per_group_32_asym"}` (must be an object, not a shorthand string)
- `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'`
  (MXFP4 variant replaces `float8e4m3` with `float4e2m1`).
- MoE: Humming indexed (`w=float4e2m1`), KV 3.44M tokens = 3.28× @1M (MXFP8 variant).

## Files

- `start.sh` — base serve script (env knobs for quant config, humming activation, spec tokens, etc.).
- `run_*.sh` — individual experiment runners (history of configs, all on this repo).
- `qk.py` — benchmark kit (TTFT, single-user chat/code, concurrent throughput, prefill, needle).
- `capture_quality.py`, `capture_quality_512.py` — quality gate prompts (math/code/explain/needle).
- `golden*.json` — golden generations per config.
- `PERF-NOTES.md` — full experiments log, metrics, failures, and next ideas.

## Notes

- GB10 pins ~100 GB when the vLLM container stops; changing config requires a host reboot
  (privileged nsenter reboot) before relaunching.
- Keep 1M context: KV cache remains 3.1–3.5× concurrent 1M requests in tested configs.
- Quality gate before keeping a recipe: short explain, `merge_intervals` code, exact
  fraction math (`18/253 = 7.1%`), and 32k needle recall 3/3.
