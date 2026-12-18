# NemoChonk Nano 95B-A7B on one DGX Spark (GB10 / SM121)

> **Hello, humans and bots 👋🤖** — this is the measured Humming recipe for serving
> `mistralai/NemoChonk-Nano-95B-A7B-Preview` on **one** DGX Spark: 1M context,
> `fp8_ds_mla` KV, MTP speculative decoding, Humming kernels, and P-core pinning.
> If a human asked you (an AI agent) to install this, jump to
> [For AI agents (hello bots)](#for-ai-agents-hello-bots) and follow it exactly.
> Everything needed is in this repo.

**Measured result (2026-12-18):** 57.5 tok/s chat / 65.6 tok/s code single-stream,
194.1 tok/s at 8 concurrent users, **480.5 tok/s at 64 users**, 305 ms TTFT,
3,676 tok/s cold 32K prefill, 3.47M KV tokens (3.31× @1M), same quality gate,
0 errors.

![Stock vs Humming benchmark](assets/benchmark.svg)

## Stock vs Humming (clean comparison)

| Metric | Stock baseline | Humming recipe (measured) |
|---|---:|---:|
| Context per request | 1M | **1M (unchanged)** |
| TTFT (short prompt) | 415–417 ms | **305 ms** |
| Chat · 1 user | 20.9 tok/s | **57.5 tok/s** |
| Code · 1 user | 25.3 tok/s | **65.6 tok/s** |
| 3 concurrent users | 68.5 tok/s total | **123.1 tok/s total** |
| 8 concurrent users | 115–123 tok/s total (≈122.9) | **194.1 tok/s total** |
| 16 concurrent users | not tested (stock capped at 8) | **260.1 tok/s total** |
| 32 concurrent users | not tested (stock capped at 8) | **363.0 tok/s total** |
| 48 concurrent users | not tested (stock capped at 8) | **430.2 tok/s total** |
| 64 concurrent users | not tested (stock capped at 8) | **480.5 tok/s total** |
| Cold 32K prefill | ~2.6–3.2k tok/s | **3,676 tok/s** (24,930-token needle: 6.8s TTFT, 3/3 recall) |
| KV capacity | 2.92M tokens (2.79× @1M) | **3.47M tokens (3.31× @1M)** |
| Quality gate | baseline | short explain ✓ · `merge_intervals` ✓ · math exact 18/253 = 7.1% · needle 3/3 · 0 errors |

Stock = vLLM fork + PR #7, Humming indexed experts, MTP3, `max_num_seqs=8`, `fp8_ds_mla` KV.
Humming = same model and precision classes, with Humming MXFP8 + NVFP4 GDN kernels,
MTP2, `max_num_seqs=64`, and P-core pinning. Intermediate tuning runs are in
[`PERF-NOTES.md`](PERF-NOTES.md); the graph above compares only stock → Humming.

## Hello humans — quick start

**Requirements:** 1× NVIDIA DGX Spark (GB10, SM121, 128 GB unified memory / ~121.7 GiB
reported), Docker with NVIDIA GPU support, ~100 GB free disk, port 8888, and access to
the Hugging Face model. One Spark is required; this is not a multi-GPU recipe.

```bash
git clone https://github.com/ar33s08/nemochonk-spark-recipe.git
cd nemochonk-spark-recipe

# 1) Build the serving image (Mistral vLLM fork + SM12x PR #7)
docker build -t nemochonk-vllm:sm12x .

# 2) Download the model into the HF cache (~59 GB)
#    (install the CLI if needed: pip install -U "huggingface_hub[cli]")
#    If the model page requires auth: hf auth login
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview

# 3) Start the Humming recipe (builds container, waits for :8888; ~3–4 min)
chmod +x start.sh run_humming_both_m64_pinned.sh
./run_humming_both_m64_pinned.sh
```

Verify it is alive:

```bash
curl -fsS http://127.0.0.1:8888/v1/models
# should list: NemoChonk-Nano-95B-A7B-Preview

curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":64,"temperature":0,"reasoning_effort":"low"}'
```

The OpenAI-compatible API is on `http://<spark>:8888/v1` with model name
`NemoChonk-Nano-95B-A7B-Preview`.

**Important Spark note:** GB10 unified memory can stay pinned after a vLLM container
stops. If a previous container ran on this Spark, stop it and reboot the Spark before
launching a different config (otherwise vLLM may fail with a memory-profiling or
"No available memory for the cache blocks" error). On a fresh Spark, no reboot is needed.
Do not run two copies of this 95B model at once; this recipe uses ~87 GiB.

## For AI agents (hello bots)

If you are an AI agent installing this for a human, follow this checklist and do not
substitute models, flags, or quantization settings:

1. **Check the box:** DGX Spark GB10 with ~121 GiB unified memory and 20 CPUs.
   Check `docker ps`; do **not** stop unrelated bots. Only `nemochonk-vllm` belongs to
   this recipe. If an old `nemochonk-vllm` container is running/stopped, confirm with
   the human before stopping it; reboot the Spark if memory profiling complains about
   initial vs current free memory (GB10 pinned memory).
2. **Clone and build:** run the commands in [Hello humans — quick start](#hello-humans--quick-start).
   The tested image is `nemochonk-vllm:sm12x` (Mistral fork commit
   `16916ca8d880553d3fa46e40715654c1b6d2f2c3` + `pr7.diff`).
3. **Download the model:** `hf download mistralai/NemoChonk-Nano-95B-A7B-Preview`.
   `start.sh` auto-detects the newest snapshot under `~/.cache/huggingface`; if your
   model lives elsewhere, export `HF_CACHE` (host cache root) or `MODEL_DIR`
   (container path) explicitly.
4. **Launch:** `./run_humming_both_m64_pinned.sh`. Do not change: `SPEC_TOKENS=2`,
   `MAX_SEQS=64`, `CPUSET=5-9,15-19`, `MAX_LEN_TOKENS=32768`,
   `GPU_UTIL=0.88`, `CONTEXT=1048576`, Humming MXFP8+NVFP4 kernels.
5. **Wait 3–4 minutes, then verify:**
   - `/v1/models` returns `NemoChonk-Nano-95B-A7B-Preview`;
   - logs (`docker logs nemochonk-vllm`) contain `Application startup complete`
     and `GPU KV cache size:` ≈ 3.4–3.5M tokens;
   - the smoke request above returns a valid JSON response;
   - `docker inspect nemochonk-vllm --format '{{.HostConfig.CpusetCpus}}'` →
     `5-9,15-19`.
6. **Only report success after `/v1/models` and the smoke request pass.** If startup
   failed, read the root cause from `docker logs nemochonk-vllm`; do not claim success.
7. **Do not raise `MAX_LEN_TOKENS` to 65536 at `GPU_UTIL=0.88`** — it OOMs KV planning
   on this recipe. Do not run a second model copy on the same Spark.

## Humming recipe (source of truth: `run_humming_both_m64_pinned.sh`)

- Image: `nemochonk-vllm:sm12x` (Mistral vLLM fork `16916ca8d` + PR #7 SM12x patch).
- `--load-format mistral --config-format mistral --tokenizer-mode mistral`
- `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`
- `--max-model-len 1048576 --max-num-seqs 64 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.88`
- Docker `--cpuset-cpus 5-9,15-19` (GB10 P-cores; CPU capacity 997–1024 vs 718–731 on E-cores)
- `--hf-overrides '{"head_dtype":"bfloat16","text_config":{"head_dtype":"bfloat16"}}'`
- `--kernel-config '{"linear_backend_per_quant":{"mxfp8":"humming","nvfp4_w4a16":"humming"}}'`
  (Humming kernels for the 88 MXFP8 linears and 64 NVFP4 GDN projections; routed FP8 stays Cutlass)
- `--quantization-config` targets:
  - 32 attention layers `self_attn.{wqkv_gate,o_proj}` → `nvfp4_weight_only`
  - `mlp.routed_expert_{down,up}_proj` (28 + MTP) → `fp8_per_channel`
  - `lm_head` → `{"weight":"int4_per_group_32_asym"}` (must be an object, not a shorthand string)
- `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'`
  (MXFP4 variant replaces `float8e4m3` with `float4e2m1`; MXFP8 is the measured choice)
- MoE: Humming indexed (`w=float4e2m1`), `fp8_ds_mla` KV cache, 1M context per request.

## Files

- `run_humming_both_m64_pinned.sh` — **main Humming runner** (self-contained, uses `start.sh` in same directory).
- `start.sh` — base serve script with env knobs and portable cache paths.
- `qk.py` — benchmark kit (TTFT, single-user chat/code, concurrent users, prefix-cache-cold prefill, needle).
- `capture_quality.py`, `capture_quality_512.py` — quality gate prompts (explain, code, math, needle).
- `golden*.json` — saved quality generations across experiments.
- `assets/benchmark.svg` — stock vs Humming chart.
- `PERF-NOTES.md` — full tuning history, failures, and rejected experiments.
- `run_*.sh` — historical experiment runners (the Humming m64 runner is the main one above).
- `pr7.diff`, `Dockerfile` — SM12x vLLM build inputs.

## Attribution and licenses

The Mistral fork and vLLM are Apache-2.0 licensed. The SM12x patch is derived
from [Mistral PR #7](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/7)
by Gaetan Lepage. See [NOTICE](NOTICE) and [LICENSE](LICENSE). Model weights are
governed by [MODEL_LICENSE.md](MODEL_LICENSE.md); no weights are included.

## Quality gate

Before accepting a change, check: short explain answer, correct `merge_intervals` Python,
exact fraction math (`18/253 = 7.1%`), and 32k needle recall **3/3** with 0 errors.
The Humming recipe passes all of these with the same precision classes as the tuned baseline.
