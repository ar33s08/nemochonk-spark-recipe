#!/usr/bin/env bash
# Test: force native B12X SM12x linear kernels (FP8/MXFP8/NVFP4 W4A16) instead of
# auto (Marlin NVFP4 + FlashInferCutlass MXFP8). Base = NVFP4 GDN + int4 head +
# FP8 routed + MXFP8 activations + spec2 (best quality config).
export QUANT_CFG='{"targets":{"re:^language_model\\.model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.(wqkv_gate|o_proj)$":"nvfp4_weight_only","re:.*mlp\\.routed_expert_(down|up)_proj$":"fp8_per_channel","re:.*lm_head$":{"weight":"int4_per_group_32_asym"}}}'
export HEAD_DTYPE="bfloat16"
export HUMMING_INPUT_QUANT='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'
export KERNEL_CONFIG_JSON='{"linear_backend_per_quant":{"nvfp4_w4a16":"b12x","mxfp8":"b12x"}}'
export SPEC_TOKENS="2"
exec /home/areesm/nemochonk-spark/start.sh
