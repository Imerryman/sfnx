# DeepSeek V4.1 Flash 1214 Q4_K_XL on 4+2 cards as it served 52.98 tok/s on 2026-12-21, before the settings of docs/ds41-speed.md. A value given to
# hold.sh wins; eight cards: FNX_STAGES (docs/ds41-gpu-test-plan.md)
B=$PREFIX M=$MODELS
export MODEL=${MODEL:-$M/DeepSeek-1214-UD-Q4_K_XL/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00001-of-00009.gguf}   # hold.sh ... MODEL=FILE: another quantization
E=$M/Engram-Q6_K-1214/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S
setd() { [[ -n ${!1+x} ]] || export "$1=$2"; }   # a value given to hold.sh wins
export LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_MODULE_LOADING=EAGER
setd FNX_STAGES 0-3:0-27,4-5:27-40; setd FNX_STAGE_SLOTS 2; setd FNX_GRAPH_SLOTS 4
setd FNX_MAX_CTX 4096; setd FNX_LANES 6
setd FNX_CPU_POOL 1; setd FNX_DS41_COLD pool; setd FNX_CPU_POOL_NODES 0,1; setd FNX_DS41_BACKING ring
setd FNX_TIER_ADMIT 0; setd FNX_TIER_INFLIGHT 0
setd FNX_DS41_ENGRAM $E-00004-of-00005.gguf,$E-00005-of-00005.gguf
setd FNX_EXPERT_ROUTES $B/data/expert-routes-ds41.bin
setd FNX_DSPARK $M/DeepSeek-1214-DSpark/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf; setd FNX_DSPARK_DEVICE 0
setd FNX_BATCH_DRAFTS block; setd FNX_BLOCK_CONF 0.7
setd FNX_DS41_ENGRAM_READERS 8; setd FNX_DS41_CPU_PACK8 1; setd FNX_DS41_INDEX_PREFIX 1
setd FNX_DS41_PROMPT_ROWS 32; setd FNX_DS41_PROMPT_PIPELINE 1
# lab decode
setd FNX_BDECODE_K 5; setd FNX_BDECODE_LK 15; setd FNX_BDECODE_TEMP 0; setd FNX_BDECODE_SEED 42; setd FNX_BDECODE_EOS 0; setd FNX_PIPE_GROUPS 1
