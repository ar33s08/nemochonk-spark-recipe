#!/usr/bin/env bash
# Test: keep B12X MXFP8 linears + Marlin NVFP4 GDN, but try HummingLinearKernel
# for the int4 lm_head mixed-precision layers (mixed_precision override).
# HummingLinearKernel supports zero points + bf16 activations; if it beats Marlin
# on the int4 head (0.4GB read per verify/draft step) that cuts head cost.
export QUANT_CFG='{"targets":{"re:^language_model\\.model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.(wqkv_gate|o_proj)$":"nvfp4_weight_only","re:.*mlp\\.routed_expert_(down|up)_proj$":"fp8_per_channel","re:.*lm_head$":{"weight":"int4_per_group_32_asym"}}}'
export HEAD_DTYPE="bfloat16"
export HUMMING_INPUT_QUANT='{"dtype":"float8e4m3","scale_dtype":"float8e8m0","group_size":32,"quant_mode":"dynamic_group"}'
export KERNEL_CONFIG_JSON='{"linear_backend_per_quant":{"mxfp8":"b12x","mixed_precision":"humming"}}'
export SPEC_TOKENS="2"
exec /home/areesm/nemochonk-spark/start.sh
