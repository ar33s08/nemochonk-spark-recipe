#!/usr/bin/env bash
# Highest-leverage test: quantize the 262k-vocab BF16 lm_head online to FP8 (W8A8
# per-channel) and drop the fp32 head dtype (unemb_logits_in_fp32). MTP drafter
# shares the target lm_head, so this should cut head traffic for target verify
# AND the 3 draft steps per spec round.
export QUANT_CFG='{"targets":{"re:.*lm_head$":"fp8_per_channel"}}'
export HEAD_DTYPE="bfloat16"
exec /home/areesm/nemochonk-spark/start.sh
