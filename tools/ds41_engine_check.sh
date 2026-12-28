#!/bin/bash
# Inside an allocated GPU window. The range mode uses only two physical cards.
set -euo pipefail
base=${DS41_MODELS:-${MODELS:-models}}
export FNX_DS41_ENGRAM="${FNX_DS41_ENGRAM-$base/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf,$base/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf}"
export FNX_DS41_COLD=${FNX_DS41_COLD:-copy}
exec bin/fnx_run "$base/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf" "$@"
