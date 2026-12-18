#!/usr/bin/env bash
# Test: grouped_contiguous Humming MoE GEMM instead of indexed (same math + quant).
export QUANT_CFG='{"targets":{"re:^language_model\\.model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.(wqkv_gate|o_proj)$":"fp8_per_channel","re:.*lm_head$":"fp8_per_channel"}}'
export HEAD_DTYPE="bfloat16"
export HUMMING_GEMM="grouped"
exec /home/areesm/nemochonk-spark/start.sh
