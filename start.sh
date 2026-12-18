#!/usr/bin/env bash
# NemoChonk Nano 95B-A7B (Mistral 5 Nano preview) on ONE DGX Spark (GB10, SM121)
# vLLM fork: mistral/Mistral5-NemoChonk-Preview + PR #7 (SM12x via Hopper/Humming paths)
set -euo pipefail

IMAGE="${IMAGE:-nemochonk-vllm:sm12x}"
NAME="${NAME:-nemochonk-vllm}"
PORT="${PORT:-8888}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
HUM_CACHE="${HUM_CACHE:-$HOME/.cache/humming}"
FI_CACHE="${FI_CACHE:-$HOME/.cache/flashinfer}"
TRITON_CACHE="${TRITON_CACHE:-$HOME/.triton}"
MODEL_DIR="${MODEL_DIR:-}"
if [[ -z "$MODEL_DIR" ]]; then
  SNAPSHOTS="$HF_CACHE/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
  SNAP="$(find "$SNAPSHOTS" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1 || true)"
  if [[ -n "$SNAP" ]]; then
    MODEL_DIR="/root/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/$(basename "$SNAP")"
  else
    MODEL_DIR="/root/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
  fi
fi
CONTEXT="${CONTEXT:-1048576}"
CPUSET="${CPUSET:-}"
MAX_SEQS="${MAX_SEQS:-8}"
GPU_UTIL="${GPU_UTIL:-0.88}"
MAX_LEN_TOKENS="${MAX_LEN_TOKENS:-32768}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
HUMMING_GEMM="${HUMMING_GEMM:-}"
HUMMING_INPUT_QUANT="${HUMMING_INPUT_QUANT:-}"
MOE_BACKEND="${MOE_BACKEND:-}"
QUANT_CFG="${QUANT_CFG:-}"
DRAFT_HEAD_QUANT="${DRAFT_HEAD_QUANT:-}"
HEAD_DTYPE="${HEAD_DTYPE:-}"
LINEAR_BACKEND="${LINEAR_BACKEND:-}"
LINEAR_BACKEND_PER_QUANT="${LINEAR_BACKEND_PER_QUANT:-}"
KERNEL_CONFIG_JSON="${KERNEL_CONFIG_JSON:-}"
LOG="${LOG:-$HOME/nemochonk-serve.log}"
SERVED_NAME="${SERVED_NAME:-NemoChonk-Nano-95B-A7B-Preview}"
# Mistral's recommended sampling defaults (avoids endless generations on clients that omit them).
GEN_CFG="${GEN_CFG:-}"
if [[ -z "$GEN_CFG" ]]; then
  GEN_CFG='{"min_p": 0.005, "temperature": 1.0, "top_p": 1.0}'
fi

mkdir -p "$HUM_CACHE" "$FI_CACHE" "$TRITON_CACHE"

docker rm -f "$NAME" >/dev/null 2>&1 || true

exec > >(tee -a "$LOG") 2>&1
echo "=== $(date -Is) starting $NAME on :$PORT ctx=$CONTEXT max_seqs=$MAX_SEQS gpu_util=$GPU_UTIL spec=$SPEC_TOKENS humming_gemm=$HUMMING_GEMM moe_backend=$MOE_BACKEND"

SPEC_ARGS=()
if [[ "$SPEC_TOKENS" != "0" ]]; then
  SPEC_EXTRA=""
  if [[ -n "$DRAFT_HEAD_QUANT" ]]; then
    SPEC_EXTRA=", \"draft_lm_head_quantization\": \"${DRAFT_HEAD_QUANT}\""
  fi
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}${SPEC_EXTRA}}")
fi

ENV_ARGS=(-e VLLM_USE_V1=1 -e HF_HUB_OFFLINE=1)
if [[ -n "$HUMMING_GEMM" ]]; then
  ENV_ARGS+=(-e "VLLM_HUMMING_MOE_GEMM_TYPE=${HUMMING_GEMM}")
fi
if [[ -n "$HUMMING_INPUT_QUANT" ]]; then
  if [[ "$HUMMING_INPUT_QUANT" == \{* ]]; then
    HIQ_CFG="$HUMMING_INPUT_QUANT"
  else
    HIQ_CFG="{\"dtype\":\"${HUMMING_INPUT_QUANT}\"}"
  fi
  ENV_ARGS+=(-e "VLLM_HUMMING_INPUT_QUANT_CONFIG=${HIQ_CFG}")
fi

EXTRA_ARGS=()
if [[ -n "$MOE_BACKEND" ]]; then
  EXTRA_ARGS+=(--moe-backend "$MOE_BACKEND")
fi
if [[ -n "$QUANT_CFG" ]]; then
  EXTRA_ARGS+=(--quantization-config "$QUANT_CFG")
fi
if [[ -n "$HEAD_DTYPE" ]]; then
  EXTRA_ARGS+=(--hf-overrides "{\"head_dtype\": \"${HEAD_DTYPE}\", \"text_config\": {\"head_dtype\": \"${HEAD_DTYPE}\"}}")
fi
if [[ -n "$LINEAR_BACKEND" ]]; then
  EXTRA_ARGS+=(--linear-backend "$LINEAR_BACKEND")
fi
if [[ -n "$KERNEL_CONFIG_JSON" ]]; then
  EXTRA_ARGS+=(--kernel-config "$KERNEL_CONFIG_JSON")
fi

DOCKER_EXTRA=()
if [[ -n "$CPUSET" ]]; then
  DOCKER_EXTRA+=(--cpuset-cpus "$CPUSET")
fi

docker run -d --name "$NAME" \
  --gpus all --ipc=host \
  "${DOCKER_EXTRA[@]}" \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  -v "${HUM_CACHE}:/root/.humming" \
  -v "${FI_CACHE}:/root/.cache/flashinfer" \
  -v "${TRITON_CACHE}:/root/.triton" \
  "${ENV_ARGS[@]}" \
  "$IMAGE" \
  vllm serve "$MODEL_DIR" \
    --served-model-name "$SERVED_NAME" \
    --tokenizer-mode mistral \
    --config-format mistral \
    --load-format mistral \
    "${SPEC_ARGS[@]}" \
    --reasoning-parser mistral \
    --tool-call-parser mistral \
    --enable-auto-tool-choice \
    --override-generation-config "$GEN_CFG" \
    --max-model-len "$CONTEXT" \
    --max-num-seqs "$MAX_SEQS" \
    --max-num-batched-tokens "$MAX_LEN_TOKENS" \
    --gpu-memory-utilization "$GPU_UTIL" \
    "${EXTRA_ARGS[@]}" \
    --host 0.0.0.0 --port 8000

echo "=== waiting for server..."
for i in $(seq 1 240); do
  if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "=== UP after $((i*2))s"
    curl -s --max-time 5 "http://127.0.0.1:${PORT}/v1/models"; echo
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "=== container died; last logs:"; docker logs --tail 60 "$NAME" || true; exit 1
  fi
  sleep 2
done
echo "=== timed out waiting for server"; docker logs --tail 80 "$NAME" || true; exit 1
