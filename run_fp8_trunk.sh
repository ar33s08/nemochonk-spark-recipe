#!/usr/bin/env bash
# FP8 lm_head + FP8 on the 32 GDN (linear_attention) layers' BF16 wqkv_gate/o_proj.
# Those 32 layers are ~123MB BF16 per layer (~3.9GB read per token); quantizing them
# to FP8_DYNAMIC (Cutlass per-channel W8A8) is the next big bandwidth cut.
export QUANT_CFG='{"targets":{"re:^language_model\\.model\\.layers\\.(0|1|2|4|5|6|8|9|10|11|13|14|15|16|18|19|20|21|23|24|25|26|28|29|30|31|33|34|35|37|38|39)\\.self_attn\\.(wqkv_gate|o_proj)$":"fp8_per_channel","re:.*lm_head$":"fp8_per_channel"}}'
export HEAD_DTYPE="bfloat16"
exec /home/areesm/nemochonk-spark/start.sh
