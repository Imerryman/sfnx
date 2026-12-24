#!/bin/bash
# Real read-only file set; pass --stage/--devices for the allocated window.
set -euo pipefail
base=/mnt/qwen-test/maya-models-2026-12-15
exec bin/ds41_load_test --main "$base/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf" --engram \
 "$base/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf" \
 "$base/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf" "$@"
