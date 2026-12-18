#!/usr/bin/env bash
# Test: SPEC_TOKENS=2 (pos2 acceptance is only ~15%, so cutting the 3rd draft
# step should cut draft head reads) + FP8 on remaining MoE routed down/up BF16
# projections. Keeps FP8 trunk + lm_head + MXFP8 Humming activations.
export QUANT_CFG='{"targets":{"re:^language_model\\.model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.(wqkv_gate|o_proj)$":"fp8_per_channel","re:.*mlp\\.routed_expert_(down|up)_proj$":"fp8_per_channel","re:.*lm_head$":"fp8_per_channel"}}'
export HEAD_DTYPE="bfloat16"
export HUMMING_INPUT_QUANT='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'
export SPEC_TOKENS="2"
exec /home/areesm/nemochonk-spark/start.sh
