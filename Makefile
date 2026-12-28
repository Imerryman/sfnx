# fnx build: CUDA 12.9, sm_70, gcc-14 (prod's V100s; ARCH=86 for RTX 3090s, other arches below)
#   make            the engine and the picture encoder (bin/sfnx, bin/sfnx-vision; llama.cpp's libraries first if missing)
#                   for Qwen4-35B-A3B; FNX_MODEL=fnx for Qwen3.8-Flash-Next, FNX_MODEL=27b for Qwen3.8-27B;
#                   FNX_MODEL=nano for Mistral 5 Nano (bin/sfnx, bin/sfnx-vision, bin/fnx_run and its contract's
#                   programs; the Qwen layers' programs are refused); FNX_MODEL=ds41 for DeepSeek-V4.1-Flash at
#                   FNX_NCARD=4, 6 or 8 (4+4 on Volta)
#   make install    the systemd unit (serve/sfnx.service.in for this checkout and user, port 8080), enabled at boot;
#                   CONFIG=path runs that config instead of serve/sfnx.json (it may live outside the checkout)
#   make test-bin   the test programs (bin/fnx_run, bin/batch_test, bin/cache_test, bin/sample_test, bin/gguf_test,
#                   bin/topk_test, bin/qsa_split_test, bin/sfnx_input_test, bin/batch_plan_test, bin/stage_test,
#                   bin/pf_ring_plan_test, bin/rope_test, bin/modules_test, bin/pass_watch_test, bin/card_check_test)
#   make ref        llama.cpp's reference tools (ref/fnx_ref, ref/fnx_logref, ref/img_logref, ref/mmid_bench)
#   make trace      the CUPTI kernel tracer for `tools/lab.sh trace` and the *_trace.sh scripts
#   LLAMA=path      llama.cpp at a37cc46 somewhere other than ./llama.cpp
#   LLAMA_REF=path  the llama.cpp the references and the picture encoder link: LLAMA, ./llama.cpp-qwen4 for 35b,
#                   ./llama.cpp-nano for nano
#   ARCH=86         the cards' compute capability: 70 (V100, prod, the default), 86 (RTX 3090), or 80, 89, 90, 100, 120
#                   (build, never run)
#   CUDA=path       the CUDA toolkit, /usr/local/cuda by default: nvcc, CUPTI and llama.cpp's build all come from it
.DEFAULT_GOAL := build
.PHONY: build install test-bin ref trace
CUDA ?= /usr/local/cuda
NVCC := $(CUDA)/bin/nvcc
# 70 is prod's. 86 has run on RTX 3090s at a tester's (CUDA 12.9 there: with 12.8 and driver 595 the engine hung in
# cudaGraphInstantiate); its numbers are theirs (docs/verification.md). 80, 89, 90, 100 and 120 compile (every object,
# nvcc 12.9) and have never run; what a card must be beyond its arch the engine checks when it starts
# (docs/config.md, Other GPUs). 75 is refused here: the prompt path's recurrent kernel takes ~73 KB of shared memory a
# block (GCH_REC_SMEM, src/gdn_prompt.cuh) and Turing gives 64.
# build/arch holds the arch the objects in build/ were made for, as build/ncard holds the count, and build/cuda the nvcc
# and its version
ARCH ?= 70
# stripped, as " 86" from the environment would split the flags and never match its stamp; then one word, as $(filter)
# matches word by word and "86 90" would pass it
override ARCH := $(strip $(ARCH))
$(if $(word 2,$(ARCH)),$(error ARCH: one value, not '$(ARCH)'))
$(if $(filter 75,$(ARCH)),$(error ARCH: 75 (Turing) gives a block 64 KB of shared memory, and the prompt path's recurrent kernel takes ~73 KB))
$(if $(filter 70 80 86 89 90 100 120,$(ARCH)),,$(error ARCH: 70 (V100), 86 (RTX 3090), or 80, 89, 90, 100, 120 (build, never run); not '$(ARCH)'))
ref: ref/fnx_ref ref/fnx_logref ref/img_logref ref/mmid_bench bin/ks_check bin/xs_check
trace: tools/trace/libcupti_trace.so
CUPTI := $(CUDA)/extras/CUPTI
tools/trace/libcupti_trace.so: tools/trace/cupti_trace.cpp
	g++-14 -O2 -std=c++17 -shared -fPIC -I$(CUPTI)/include -I$(CUDA)/include -o $@ $< \
	    -L$(CUPTI)/lib64 -Wl,-rpath,$(CUPTI)/lib64 -lcupti -lpthread
# no built-in rules: with them make remakes an included build/kernels_p0.d by `%: %.o` from build/kernels_p0.d.o, which
# the kernels_p% rule then compiles with FNX_KPART=0.d ("floating constant in preprocessor expression")
MAKEFLAGS += --no-builtin-rules
.SUFFIXES:
build: bin/sfnx bin/sfnx-vision
test-bin: bin/fnx_run bin/batch_test bin/cache_test bin/sample_test bin/gguf_test bin/topk_test bin/qsa_split_test bin/sfnx_input_test bin/batch_plan_test \
          bin/stage_test bin/pf_ring_plan_test bin/rope_test bin/card_check_test bin/ple_test bin/ff_split_test bin/split_plan bin/kv_layout_test bin/lane_tables_test bin/graph_capture_test \
          bin/xfer_bench bin/sum_direct_test bin/lost_word_test bin/first_launch_test
CONFIG ?= serve/sfnx.json
# The config is checked as the front end checks it before loading anything (front.check_config), so a config it would
# refuse stops the install rather than a boot; what needs the model (the context against its trained length) the engine
# refuses when it starts. Its path is made absolute but a link is kept a link (repointing it then
# switches configs at the next restart), and it may hold only what sed and systemd's ExecStart take as is. The unit is
# written whole to build/ first and moved into place only once nothing in it is left unfilled.
install: build
	cfg=$$(realpath -s "$(CONFIG)") && [ -f "$$cfg" ] || { echo "install: no config $(CONFIG)" >&2; exit 1; }; \
	for p in "$$cfg" "$(CURDIR)"; do case "$$p" in *[!A-Za-z0-9._/+-]*) \
	    echo "install: $$p has characters a unit's ExecStart cannot hold as is (letters, digits, . _ / + - only)" >&2; exit 1;; esac; done; \
	.venv/bin/python -m front.check_config "$$cfg" && \
	sed -e "s|@ROOT@|$(CURDIR)|g" -e "s|@CONFIG@|$$cfg|" -e "s|@USER@|$$(id -un)|" -e "s|@GROUP@|$$(id -gn)|" \
	    serve/sfnx.service.in > build/sfnx.service && \
	if grep -n '@[A-Z]*@' build/sfnx.service; then echo "install: build/sfnx.service has unfilled fields" >&2; exit 1; fi && \
	sudo install -m 644 build/sfnx.service /etc/systemd/system/sfnx.service
	sudo systemctl daemon-reload
	sudo systemctl enable sfnx
	@echo "install: the unit runs $(CONFIG); a running sfnx keeps its old config until sudo systemctl restart sfnx"

# llama.cpp at a37cc46 (its ggml headers; its libraries for the picture encoder): a checkout in llama.cpp/, or LLAMA=path
LLAMA ?= $(CURDIR)/llama.cpp
GG := $(LLAMA)/ggml
# the llama.cpp the reference tools (ref/) and the picture encoder link: they load the model itself, and the 35B's GGUF
# (fused tensors, the "qwen4" pre-tokenizer) needs one with its support (ggml-org/llama.cpp#33626; a274a3948 here): a
# checkout in llama.cpp-qwen4/, or LLAMA_REF=path. The engine's kernels keep the ggml headers above for every model
# Nano's ("nemochonk", ggml-org/llama.cpp#35028, its draft block in the GGUF #35052) is 3ea58b12 or later, in llama.cpp-nano/
LLAMA_REF ?= $(if $(filter 35b,$(FNX_MODEL)),$(CURDIR)/llama.cpp-qwen4,$(if $(filter nano,$(FNX_MODEL)),$(CURDIR)/llama.cpp-nano,$(LLAMA)))
NVFLAGS := -DFNX_DIR='"$(CURDIR)"' -O3 --use_fast_math -std=c++17 -arch=sm_$(ARCH) -ccbin g++-14 -Wno-deprecated-gpu-targets -I$(GG)/src/ggml-cuda -I$(GG)/src -I$(GG)/include --expt-relaxed-constexpr
# the cards every layer is split across (src/model.hpp): 3 (prod), or 2, 4, 6 or 8 (make FNX_NCARD=4 ...; the counts
# the model's shapes divide by, src/card_split.hpp; above three untested on hardware). build/ncard holds the count the
# objects in build/ were made for; a different count rewrites it, which rebuilds them all. It is written while make
# reads this file, so any make in this checkout restamps it to its count, -n and `make ref` too
FNX_NCARD ?= 3
# stripped and one word, as ARCH is
override FNX_NCARD := $(strip $(FNX_NCARD))
$(if $(word 2,$(FNX_NCARD)),$(error FNX_NCARD: one value, not '$(FNX_NCARD)'))
$(if $(filter 2 3 4 6 8,$(FNX_NCARD)),,$(error FNX_NCARD: 2, 3, 4, 6 or 8 (src/card_split.hpp; at most 8 for CUDA's peers a card), not '$(FNX_NCARD)'))
NVFLAGS += -DFNX_NCARD=$(FNX_NCARD) -DFNX_ARCH=$(ARCH)
# The experts' FF split is chosen at load (src/ff_split.hpp; FNX_FF_BLOCKS=a,b,.. or auto in the environment). The build
# sets its default and its widest slice (src/card_split.hpp): FNX_FF_BLOCKS=7,7,3,3 the default split (unset: even),
# FNX_FF_AUTO=1 auto the default instead, FNX_FF_MAX_BLOCKS=n the widest slice a card may take (unset: 12, clamped)
FNX_FF_BLOCKS ?=
override FNX_FF_BLOCKS := $(strip $(FNX_FF_BLOCKS))
FNX_FF_AUTO ?=
override FNX_FF_AUTO := $(strip $(FNX_FF_AUTO))
$(if $(filter-out 1,$(FNX_FF_AUTO)),$(error FNX_FF_AUTO: 1 or unset, not '$(FNX_FF_AUTO)'))
$(if $(and $(FNX_FF_AUTO),$(FNX_FF_BLOCKS)),$(error FNX_FF_AUTO=1 and FNX_FF_BLOCKS=$(FNX_FF_BLOCKS): one default split))
FNX_FF_MAX_BLOCKS ?=
override FNX_FF_MAX_BLOCKS := $(strip $(FNX_FF_MAX_BLOCKS))
# nvcc splits option values on commas: escape them (\\, as the recipe shell leaves nvcc \,; the g++ lines below take plain commas)
comma := ,
SPLIT_DEFS = $(if $(FNX_FF_MAX_BLOCKS),-DFNX_FF_MAX_BLOCKS=$(FNX_FF_MAX_BLOCKS)) $(if $(FNX_FF_AUTO),-DFNX_FF_AUTO=1)
NVFLAGS += $(if $(FNX_FF_BLOCKS),-DFNX_FF_BLOCKS=$(subst $(comma),\\$(comma),$(FNX_FF_BLOCKS))) $(SPLIT_DEFS)
# FNX_STREAM_WEIGHTS=1: the wide weight reads marked as read once (src/weight_load.cuh), unset: as any other read
FNX_STREAM_WEIGHTS ?=
override FNX_STREAM_WEIGHTS := $(strip $(FNX_STREAM_WEIGHTS))
$(if $(filter-out 1,$(FNX_STREAM_WEIGHTS)),$(error FNX_STREAM_WEIGHTS: 1 or unset, not '$(FNX_STREAM_WEIGHTS)'))
NVFLAGS += $(if $(FNX_STREAM_WEIGHTS),-DFNX_STREAM_WEIGHTS=1)
# the CPU tests' flags: the count, the split's settings and the model
CPU_DEFS = -DFNX_NCARD=$(FNX_NCARD) $(if $(FNX_FF_BLOCKS),-DFNX_FF_BLOCKS=$(FNX_FF_BLOCKS)) $(SPLIT_DEFS) $(MODEL_DEFS)
# the model (src/model.hpp): 35b (Qwen4-35B-A3B, prod: Flash-Next's architecture at smaller shapes, the same
# engine), fnx (Qwen3.8-Flash-Next: serve/sfnx-fnx.json and its variants) or 27b (Qwen3.8-27B: src/s27_*,
# bin/s27_run). build/model holds it as build/ncard holds the count; the 27B is built for two, three or four cards
# (src/s27_attn.cuh: every card reads as many KV heads), other counts refused. nano (Mistral 5 Nano: src/nano_*,
# the goals below). ds41 (DeepSeek-V4.1-Flash: src/ds41_*, the goals below) on four cards (one stage, node0's) or six
# (4+2), or the opt-in eight V100 build (4+4, two peer groups)
FNX_MODEL ?= 35b
override FNX_MODEL := $(strip $(FNX_MODEL))
$(if $(filter fnx 35b 27b nano ds41,$(FNX_MODEL)),,$(error FNX_MODEL: fnx, 35b, 27b, nano or ds41, not '$(FNX_MODEL)'))
$(if $(and $(filter 27b,$(FNX_MODEL)),$(filter-out 2 3 4,$(FNX_NCARD))),$(error FNX_MODEL=27b: two, three or four cards (its K/V heads are placed for those), not FNX_NCARD=$(FNX_NCARD)))
$(if $(and $(filter ds41,$(FNX_MODEL)),$(filter-out 4 6 8,$(FNX_NCARD))),$(error FNX_MODEL=ds41: four cards (one stage, node0's) or six (4+2) or eight (4+4), not FNX_NCARD=$(FNX_NCARD)))
$(if $(and $(filter ds41,$(FNX_MODEL)),$(filter 8,$(FNX_NCARD)),$(filter-out 70,$(ARCH))),$(error FNX_MODEL=ds41: 4+4 requires ARCH=70))
FNX_27B := $(if $(filter 27b,$(FNX_MODEL)),1,0)
FNX_35B := $(if $(filter 35b,$(FNX_MODEL)),1,0)
FNX_NANO := $(if $(filter nano,$(FNX_MODEL)),1,0)
FNX_DS41 := $(if $(filter ds41,$(FNX_MODEL)),1,0)
MODEL_DEFS := -DFNX_27B=$(FNX_27B) -DFNX_35B=$(FNX_35B) -DFNX_NANO=$(FNX_NANO) -DFNX_DS41=$(FNX_DS41)
NVFLAGS += $(MODEL_DEFS)
# the 27B's own programs (make FNX_MODEL=27b), and the lab, which holds Flash-Next or the 35B (the 27B loads plain); refused
# before the stamps below, which a refused make must leave as they were
S27_BIN := bin/s27_run bin/s27_probe bin/s27_ring_test bin/s27_bw_probe
FNX_BIN := lab bin/fnx_lab bin/fnx_hold build/libfnx_lab.so
$(if $(and $(filter 0,$(FNX_27B)),$(filter $(S27_BIN),$(MAKECMDGOALS))),$(error $(filter $(S27_BIN),$(MAKECMDGOALS)): make FNX_MODEL=27b))
$(if $(and $(filter 1,$(FNX_27B)),$(filter $(FNX_BIN),$(MAKECMDGOALS))),$(error $(filter $(FNX_BIN),$(MAKECMDGOALS)): Flash-Next's and the 35B's, not FNX_MODEL=27b's))
# what a Nano build makes: its contract's programs, the engine process, the picture encoder and fnx_run, the
# model-free CPU tests and the reference tools; every other goal (the lab, the Qwen layers' tests) is refused by
# name, and the bare make makes the contract's programs, the engine and the encoder
NANO_BIN := bin/nano_probe bin/nano_contract_test bin/nano_top_test
NANO_GOALS := nano $(NANO_BIN) bin/sfnx bin/sfnx-vision bin/fnx_run bin/gguf_test bin/sfnx_input_test bin/rope_test ref/fnx_logref ref/fnx_ref
# ds41 (WP3): the CPU expert pool's programs are model-free; a Nano build makes them too (window 0 runs Nano's experts on
# the pool)
NANO_GOALS += bin/cpu_pool_test bin/cpu_pool_bench
# ds41 (WP5): the pipeline stages' CPU checks (src/pipe.hpp, src/pipe_sched.hpp, the prompt ring per stage) and their GPU
# check without a model (tools/pipe_gpu_test.cu: the hand-off and a stage's ring on two cards)
NANO_GOALS += bin/pipe_sched_test bin/pf_ring_plan_test bin/pipe_gpu_test
NANO_GOALS += bin/kv_layout_test bin/lane_tables_test bin/graph_capture_test bin/sfnx_server_test
# ds41 (WP6): the expert tier's CPU test, model-free as the pool's, and its kernels' test on a card (no model file)
NANO_GOALS += bin/tier_test bin/tier_kern_test card-tests
$(if $(and $(filter 0,$(FNX_NANO)),$(filter $(NANO_BIN),$(MAKECMDGOALS))),$(error $(filter $(NANO_BIN),$(MAKECMDGOALS)): make FNX_MODEL=nano))
$(if $(and $(filter 1,$(FNX_NANO)),$(filter-out $(NANO_GOALS) build/%,$(MAKECMDGOALS))),$(error FNX_MODEL=nano builds $(NANO_GOALS), not $(filter-out $(NANO_GOALS) build/%,$(MAKECMDGOALS))))
ifeq ($(FNX_NANO),1)
.DEFAULT_GOAL := nano
endif
.PHONY: nano
nano: $(NANO_BIN) bin/sfnx bin/sfnx-vision bin/fnx_run
# ds41's contract, Engine and model-free checks; the Qwen lab is refused.
DS41_BIN := bin/ds41_probe bin/ds41_contract_test bin/ds41_load_test bin/ds41_engram_check
DS41_GOALS := ds41 $(DS41_BIN) bin/gguf_test bin/sfnx_input_test bin/rope_test
DS41_GOALS += bin/kv_layout_test bin/lane_tables_test bin/graph_capture_test bin/sfnx_server_test
# ds41 WP8 attention goals begin
DS41_BIN += bin/ds41_top_test bin/ds41_attn_test
DS41_GOALS += bin/ds41_top_test bin/ds41_attn_test
# ds41 WP8 attention goals end
# ---- ds41 WP7 (kernels I): their unit test on one card, against the CPU reference (src/ds41_ref.hpp) and at the FF
# slices of ds41::plan's cards for the build's count (tools/ds41_kern_test.cu)
DS41_BIN += bin/ds41_kern_test
DS41_GOALS += bin/ds41_kern_test
bin/ds41_kern_test: build/tool_ds41_kern_test.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# the experts in two planes against the 17-byte blocks, bit for bit, and both ways' speed (one card, no model file)
DS41_BIN += bin/ds41_mxs_test
DS41_GOALS += bin/ds41_mxs_test
bin/ds41_mxs_test: build/tool_ds41_mxs_test.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# the experts in UD-Q2_K_XL's i-quants against sums on the host, and their speed beside MXFP4's (one card, no model file)
DS41_BIN += bin/ds41_iq_test
DS41_GOALS += bin/ds41_iq_test
build/tool_ds41_iq_test.o: NVFLAGS += -Xcompiler -fopenmp
bin/ds41_iq_test: build/tool_ds41_iq_test.o build/ds41_iq_kernels.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -l:libgomp.a -ldl -lpthread
DS41_VTQ_OBJ := build/ds41_vtq_kernels.o build/ds41_vtq_dense.o
# VTQ T2.5 against host dots, and window timings beside MXFP4 and i-quants.
DS41_BIN += bin/ds41_vtq_test
DS41_GOALS += bin/ds41_vtq_test
bin/ds41_vtq_test: build/tool_ds41_vtq_test.o $(DS41_VTQ_OBJ) build/ds41_iq_kernels.o build/ds41_bulk_kernels.o build/ds41_attn.o build/ds41_kernels.o build/ds41_model.o build/gguf.o build/numa_arena.o build/cpu_pool.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas -lpthread
# a stage's boundaries, sums and router by its cards together against each card's own, bit for bit, and the times (two or four cards of one socket; no model file)
DS41_BIN += bin/ds41_share_test
DS41_GOALS += bin/ds41_share_test
bin/ds41_share_test: build/tool_ds41_share_test.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# the indexer's scores and picks by a stage's cards together against one card's own, and the times (two or four cards of one socket; no model file)
DS41_BIN += bin/ds41_pick_share_test
DS41_GOALS += bin/ds41_pick_share_test
bin/ds41_pick_share_test: build/tool_ds41_pick_share_test.o build/ds41_attn.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# a layer's merged small kernels and the shared Engram projection against what they stand for, bit for bit, and the times (no model file)
DS41_BIN += bin/ds41_merge_test
DS41_GOALS += bin/ds41_merge_test
bin/ds41_merge_test: build/tool_ds41_merge_test.o build/ds41_attn.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^

# the kernels behind src/ds41_tries.hpp against the ones they stand in for: every byte, and times by turns (one card, no model file). Each has its kernels' source inside
DS41_BIN += bin/ds41_tries_attn_test bin/ds41_tries_bulk_test
DS41_GOALS += bin/ds41_tries_attn_test bin/ds41_tries_bulk_test
bin/ds41_tries_bulk_test: build/tool_ds41_tries_bulk_test.o build/ds41_attn.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcublas -lcuda

# the CPU pool's answer on its way to a stage's cards, in two parts and in one (two or four cards of one socket; no model file)
DS41_BIN += bin/ds41_answer_test
DS41_GOALS += bin/ds41_answer_test
bin/ds41_answer_test: build/tool_ds41_answer_test.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^

# what a kernel costs for coming after others (prints; no model file)
DS41_GOALS += bin/ds41_code_test
bin/ds41_code_test: build/tool_ds41_code_test.o build/ds41_attn.o build/ds41_kernels.o build/ds41_model.o build/gguf.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/ds41_contract_test: src/ds41_vision.hpp tools/sfnx_images.hpp src/vtq_units.hpp tools/ds41_vtq_units_test.hpp tools/ds41_vtq_layout_test.hpp $(wildcard data/ds41-layout/official-VTQ-T2P5-*) $(if $(VTQ_REF),$(VTQ_REF)/vtq.h)
bin/ds41_contract_test: src/ds41_window_option.hpp tools/score_args.hpp   # (which of these settings run together; what a scoring run is asked for: checks without a card)
bin/ds41_contract_test: tools/ds41_request_diff.hpp src/cpu_mailbox.hpp   # (what ds41_share_test compares by)
bin/ds41_contract_test: src/ds41_tries.hpp src/ds41_sets.hpp src/ds41_expert_form.hpp src/iq_units.hpp src/numa_arena.hpp
# the bulk read's kernels against sums on the host, the CPU arena's experts among them (one card, no model file)
DS41_BIN += bin/ds41_bulk_test
DS41_GOALS += bin/ds41_bulk_test
build/tool_ds41_bulk_test.o: NVFLAGS += -Xcompiler -fopenmp
bin/ds41_bulk_test: build/tool_ds41_bulk_test.o build/ds41_bulk_kernels.o $(DS41_VTQ_OBJ) build/ds41_attn.o build/ds41_kernels.o build/ds41_model.o build/gguf.o build/numa_arena.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -Xcompiler -fopenmp -o $@ $^ -lgomp -lcublas -lcuda -lpthread
# ds41 WP6b: model-free bounds on the device publisher/wait.
bin/ds41_pool_bounds_test: build/tool_ds41_pool_bounds_test.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# The CPU-pool heat gate and its record graph on one card, without a model.
DS41_BIN += bin/ds41_admission_graph_test bin/ds41_migration_test bin/ds41_migration_gpu_test
DS41_GOALS += bin/ds41_admission_graph_test bin/ds41_migration_test bin/ds41_migration_gpu_test
DS41_BIN += bin/ds41_adapt_test
DS41_GOALS += bin/ds41_adapt_test
DS41_GOALS += bin/ds41_visits_test
bin/ds41_admission_graph_test: build/tool_ds41_admission_graph_test.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# ---- ds41 WP7 end
# ds41 WP9: shared dense projections and sampler, independent of the model load.
DS41_GOALS += bin/ds41_dense_test bin/ds41_ring_test bin/topk_test
DS41_GOALS += bin/ds41_ref bin/ds41_ref_test bin/cpu_pool_test bin/cpu_pool_order_test bin/cpu_pool_bench
DS41_GOALS += bin/fnx_run bin/sfnx bin/sample_test bin/block_source_test bin/ds41_session_test
DS41_GOALS += bin/iq_units_test bin/cpu_iq_test bin/cpu_vtq_test
$(if $(and $(filter 0,$(FNX_DS41)),$(filter bin/ds41_dense_test bin/ds41_ring_test,$(MAKECMDGOALS))),$(error ds41 engine checks: make FNX_MODEL=ds41))
bin/ds41_ring_test: build/tool_ds41_ring_test.o build/peer_probe.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# ---- ds41 WP11 (DSpark): its draft forward on one card against the CPU reference (src/ds41_ref.hpp's dspark::, run
# with OpenMP for the real weights' reference passes) (tools/ds41_dspark_test.cu)
DS41_BIN += bin/ds41_dspark_test
DS41_GOALS += bin/ds41_meet_test   # what the cards tell each other in the drafter's chain, on the CPU
DS41_GOALS += bin/ds41_dspark_test bin/ds41_ref bin/ds41_ref_test   # the CPU reference is model-free: a ds41 build may make it too
build/tool_ds41_dspark_test.o: NVFLAGS += -Xcompiler -fopenmp
bin/ds41_dspark_test: build/tool_ds41_dspark_test.o build/ds41_dspark.o build/ds41_block.o build/ds41_kernels.o build/ds41_attn.o build/peer_probe.o build/gguf.o $(addprefix build/kernels_p,$(addsuffix .o,0 1 2 3 4 5 6 7 8))
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -Xcompiler -fopenmp -o $@ $^ -lgomp -lpthread
# ---- ds41 WP11 end
DS41_GOALS += bin/pipe_sched_test bin/pf_ring_plan_test   # ds41 (WP5): the pipeline stages' scheduling, model-free
# ds41 (WP6): the expert tier's CPU test
DS41_GOALS += bin/tier_test bin/tier_kern_test bin/ds41_pool_bounds_test bin/batch_plan_test card-tests
$(if $(and $(filter 0,$(FNX_DS41)),$(filter $(DS41_BIN),$(MAKECMDGOALS))),$(error $(filter $(DS41_BIN),$(MAKECMDGOALS)): make FNX_MODEL=ds41))
$(if $(and $(filter 1,$(FNX_DS41)),$(filter-out $(DS41_GOALS) build/%,$(MAKECMDGOALS))),$(error FNX_MODEL=ds41 builds $(DS41_GOALS), not $(filter-out $(DS41_GOALS) build/%,$(MAKECMDGOALS))))
ifeq ($(FNX_DS41),1)
.DEFAULT_GOAL := ds41
endif
.PHONY: ds41
ds41: $(DS41_BIN) bin/sfnx bin/fnx_run
# the model's test programs that need a card: CI has none and only compiles them, serve/ds41/card_tests.sh runs them
.PHONY: card-tests
ifeq ($(FNX_DS41),1)
card-tests: $(patsubst %,bin/ds41_%_test,dense mxs iq attn kern bulk top pool_bounds admission_graph migration_gpu ring dspark merge answer pick_share share tries_attn tries_bulk) bin/topk_test
else ifeq ($(FNX_NANO),1)
card-tests: bin/nano_top_test bin/tier_kern_test bin/pipe_gpu_test
else ifeq ($(FNX_27B),1)
card-tests: bin/s27_ring_test bin/topk_test
else
card-tests: bin/topk_test bin/kv_page_test bin/qsa_split_test bin/sum_direct_test bin/pipe2_gpu_test
endif
# the stamps, written with make's own $(file) (4.2 and later), not a shell, so no setting's text runs as one; and only
# when their text changes, as a rewritten stamp rebuilds everything. stamp(file,text)
stamp = $(if $(and $(findstring x$(2)x,x$(file <$(1))x),$(findstring x$(file <$(1))x,x$(2)x)),,$(file >$(1),$(2)))
$(shell mkdir -p build)
$(call stamp,build/ncard,$(FNX_NCARD) $(FNX_FF_BLOCKS)$(if $(FNX_FF_AUTO), auto)$(if $(FNX_FF_MAX_BLOCKS), max=$(FNX_FF_MAX_BLOCKS))$(if $(FNX_STREAM_WEIGHTS), stream))
$(call stamp,build/arch,$(ARCH))
$(call stamp,build/model,$(FNX_MODEL))
# nvcc's last version line, "none" when there is none: the CPU tests still build, anything CUDA fails at its first nvcc.
# (Running it takes CUDA's path through a shell, as every recipe here does)
NVCC_VERSION := $(shell "$(NVCC)" --version 2>/dev/null | tail -1)
NVCC_ID := $(NVCC) $(or $(NVCC_VERSION),none)
$(if $(NVCC_VERSION),,$(if $(wildcard $(NVCC)),$(warning nvcc at $(NVCC) gave no version: anything CUDA will fail),\
    $(warning no nvcc at $(NVCC) (CUDA=$(CUDA)): only the CPU tests can build)))
$(call stamp,build/cuda,$(NVCC_ID))
STAMPS := build/ncard build/arch build/cuda build/model



bin/gguf_test: tools/gguf_test.cpp src/gguf.cpp src/gguf.hpp src/hc_gguf.hpp src/rope_gguf.hpp src/ple_io.cpp src/ple_io.hpp src/env.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -pthread $(MODEL_DEFS) -o $@ tools/gguf_test.cpp src/gguf.cpp src/ple_io.cpp
bin/ple_test: tools/ple_test.cpp tools/ref_tokens.hpp src/ple_io.cpp src/ple_io.hpp src/env.hpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread $(MODEL_DEFS) -o $@ tools/ple_test.cpp src/ple_io.cpp src/gguf.cpp
bin/stage_test: tools/stage_test.cpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 $(MODEL_DEFS) -o $@ tools/stage_test.cpp src/gguf.cpp -lpthread
# Nano's loader contract on the CPU: a real file (nano_probe) and the downloaded files' layouts, whole and broken (nano_contract_test)
NANO_SRC := src/nano_model.cpp src/nano_model.hpp src/gguf_layout.hpp src/gguf.cpp src/gguf.hpp build/model
bin/nano_probe: tools/nano_probe.cpp $(NANO_SRC) build/ncard
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -o $@ tools/nano_probe.cpp src/nano_model.cpp src/gguf.cpp
bin/nano_contract_test: tools/nano_contract_test.cpp src/nano_layout.hpp $(NANO_SRC) $(wildcard data/nano-layout/*.txt)
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_DIR='"$(CURDIR)"' -o $@ tools/nano_contract_test.cpp src/nano_model.cpp src/gguf.cpp
# DeepSeek-V4.1-Flash's loader contract on the CPU: the real files (ds41_probe: their headers, the plan for the build's
# cards) and their layouts, whole and broken (ds41_contract_test; it also holds src/model.hpp's ds41 names and
# card_split.hpp's tables to the build)
DS41_SRC := src/ds41_model.cpp src/ds41_model.hpp src/ds41_vtq_format.hpp src/vtq_units.hpp src/ds41_lanes.hpp src/ds41_four_plus_four.hpp src/gguf_layout.hpp src/gguf.cpp src/gguf.hpp src/numa_arena.hpp src/iq_units.hpp src/xs_units.hpp src/quant_host.hpp src/ds41_engram_fp8.hpp build/model build/ncard
bin/ds41_probe: tools/ds41_probe.cpp $(DS41_SRC)
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -o $@ tools/ds41_probe.cpp src/ds41_model.cpp src/gguf.cpp
# ds41 WP9a: CUDA is linked only by the stage loader; contract tools remain CPU-only.
bin/ds41_load_test: tools/ds41_load_test.cpp $(DS41_SRC) src/numa_arena.cpp src/numa_arena.hpp src/quant_host.hpp src/ds41_attn.hpp src/ds41_cold_alloc.hpp src/env.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -Wextra -pthread $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -DFNX_DS41_LOADER -I$(CUDA)/include -o $@ tools/ds41_load_test.cpp src/ds41_model.cpp src/gguf.cpp src/numa_arena.cpp -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart
DS41_ENGRAM_SRC := src/ds41_engram_fp8.cpp
bin/ds41_contract_test: tools/ds41_contract_test.cpp tools/turns.hpp src/model.hpp src/card_split.hpp src/ple_io.hpp src/env.hpp src/pipe.hpp src/pipe_sched.hpp src/ds41_engram_readers.hpp src/ds41_routed_tiles.hpp src/ds41_index_warp.hpp src/ds41_index_prefix.hpp src/ds41_score_grid.hpp src/ds41_attn_tree.hpp src/ds41_prefill_plan.hpp src/ds41_bulk_plan.hpp src/ds41_host_cpus.hpp src/ds41_busy.hpp src/ds41_prompt_pipeline.hpp src/ds41_route_report.hpp src/ds41_server_pair.hpp src/ds41_admit_overlap.hpp src/ds41_pool_option.hpp src/quant_host.hpp src/xs_units.hpp $(DS41_SRC) $(wildcard data/ds41-layout/*.txt) src/ds41_crew.hpp src/ds41_bulk_flow.hpp src/ds41_draft_cards.hpp
bin/ds41_contract_test: $(DS41_ENGRAM_SRC) tools/ds41_engram_fp8_test.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -DFNX_DIR='"$(CURDIR)"' $(if $(VTQ_REF),-DFNX_VTQ_REFERENCE -I$(VTQ_REF)) -o $@ tools/ds41_contract_test.cpp src/ds41_engram_fp8.cpp src/ds41_model.cpp src/gguf.cpp
bin/ds41_engram_check: tools/ds41_engram_check.cpp $(DS41_SRC) $(DS41_ENGRAM_SRC)
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -o $@ tools/ds41_engram_check.cpp src/ds41_engram_fp8.cpp src/ds41_model.cpp src/gguf.cpp

# The comparison between the cards in the drafter's chain, the kernel's own text run without a card
bin/ds41_meet_test: tools/ds41_meet_test.cpp src/ds41_meet.cuh src/ds41_draft_cards.hpp src/ds41_words.cuh src/ds41_model.hpp src/env.hpp build/model build/ncard
	mkdir -p bin build && sed -n '/^struct Patience {/,/^};/p' src/ds41_words.cuh > build/ds41_patience.inc && test -s build/ds41_patience.inc
	g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -DFNX_NCARD=$(FNX_NCARD) -I$(CUDA)/include -Ibuild -o $@ tools/ds41_meet_test.cpp
# Model-free expert migration. CI runs the CPU reference and only builds the CUDA copy/order check.
bin/ds41_migration_test: tools/ds41_migration_test.cpp src/ds41_migration.hpp $(DS41_SRC) build/expert_tier.o build/numa_arena.o
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread $(CPU_DEFS) -DFNX_DIR='"$(CURDIR)"' -o $@ $(filter %.cpp %.o,$^)
# Swaps while windows run (src/ds41_adapt.*), model-free and on the CPU.
build/ds41_adapt.o: src/ds41_adapt.cpp src/ds41_adapt.hpp $(STAMPS)
	@mkdir -p build
	g++-14 $(CPU_POOL_FLAGS) $(CPU_DEFS) -fPIC -MD -MF build/ds41_adapt.d -c -o $@ src/ds41_adapt.cpp
bin/ds41_adapt_test: tools/ds41_adapt_test.cpp src/ds41_adapt.hpp $(DS41_SRC) build/ds41_adapt.o build/expert_tier.o build/numa_arena.o $(wildcard data/ds41-layout/*.txt)
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) $(CPU_DEFS) -DFNX_DIR='"$(CURDIR)"' -o $@ $(filter %.cpp %.o,$^)
# prompts read one behind the other: who has a stage's cards when (src/ds41_visits.hpp), on the CPU alone
bin/ds41_visits_test: tools/ds41_visits_test.cpp src/ds41_visits.hpp src/ds41_crew.hpp tools/serve_reads.hpp src/env.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -Wextra -pthread -o $@ tools/ds41_visits_test.cpp
build/tool_ds41_migration_gpu_test.o: tools/ds41_migration_test.cpp src/ds41_migration.hpp src/ds41_migration_cuda.cuh $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -x cu -DFNX_DS41_MIGRATION_GPU -MD -MF build/tool_ds41_migration_gpu_test.d -c -o $@ $<
bin/ds41_migration_gpu_test: build/tool_ds41_migration_gpu_test.o build/ds41_model.o build/gguf.o build/expert_tier.o build/numa_arena.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lpthread
bin/sfnx_input_test: tools/sfnx_input_test.cpp tools/sfnx_input.hpp src/env.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread -o $@ tools/sfnx_input_test.cpp
# the batched drafts' row plan, on the CPU alone
bin/batch_plan_test: tools/batch_plan_test.cpp src/batch_drafts.hpp src/batch_plan.hpp src/session_stops.hpp tools/serve_pages.hpp tools/serve_clone.hpp tools/serve_sched.hpp src/env.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -o $@ tools/batch_plan_test.cpp
# the prompt path's ring plan against the two- and three-card sequences, and every supported count's sum, on the CPU
bin/pf_ring_plan_test: tools/pf_ring_plan_test.cpp src/pf_ring_plan.hpp src/pipe.hpp src/card_split.hpp src/model.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/pf_ring_plan_test.cpp
# ---- ds41 (WP5): the pipeline stages' table and their windows' scheduling (tickets, lane groups, slots, tag and commit
# order) on the CPU alone
bin/pipe_sched_test: tools/serve_sched.hpp tools/pipe_sched_test.cpp src/pipe.hpp src/pipe_sched.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/pipe_sched_test.cpp
test-bin: bin/pipe_sched_test
# the stages' hand-off and a stage's ring on real cards without a model (make FNX_MODEL=nano; NCARD cards, pair3's two)
bin/pipe_gpu_test: build/tool_pipe_gpu_test.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# ---- end ds41 (WP5)
# ---- ds41 (WP5b): two processes (src/pipe.hpp FNX_LAYERS): the last stage's process (Flash-Next's engine, a build of
# its own card count), the channel between the processes on the CPU (two processes, no cards), and the hand-off and
# channel between two processes on real cards without a model (pair3's two: one card each)
bin/pipe_chan_test: tools/pipe_chan_test.cpp src/pass_watch.hpp src/prompt_passes.hpp src/pipe_chan.hpp src/pipe_remote.hpp src/pipe.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/pipe_chan_test.cpp -lpthread

# Real served control flow with instrumented Engine/Session operations; no CUDA headers or model (the row plan it includes asks which: not the 27B).
bin/sfnx_server_test: tools/sfnx_server_test.cpp tools/sfnx.cpp tools/sfnx_server_fake.hpp tools/sfnx_input.hpp tools/serve_sched.hpp tools/serve_reads.hpp src/ds41_lanes.hpp src/batch_plan.hpp src/env.hpp src/pipe_chan.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -DFNX_27B=0 -DFNX_DS41=0 -pthread -o $@ tools/sfnx_server_test.cpp
bin/pipe_state_test: tools/pipe_state_test.cpp src/seq_state.cpp src/engine.hpp src/pipe_state.hpp src/pipe_chan.hpp src/pipe_remote.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include $(CPU_DEFS) -pthread -o $@ tools/pipe_state_test.cpp src/seq_state.cpp
# a lone lane's reply with windows ahead (FNX_AHEAD): the real session over an engine made of two small tables
bin/session_ahead_test: tools/session_ahead_test.cpp src/session.cpp src/seq_state.cpp src/session.hpp src/engine.hpp src/env.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include $(CPU_DEFS) -pthread -o $@ tools/session_ahead_test.cpp src/session.cpp src/seq_state.cpp
test-bin: bin/sfnx_server_test bin/pipe_state_test bin/session_ahead_test
bin/batch_together_test: tools/batch_together_test.cpp src/batch.cpp src/session.cpp src/seq_state.cpp src/batch.hpp src/batch_plan.hpp src/session.hpp src/engine.hpp src/env.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include $(CPU_DEFS) -pthread -o $@ tools/batch_together_test.cpp src/batch.cpp src/session.cpp src/seq_state.cpp
test-bin: bin/batch_together_test

bin/pipe2_gpu_test: build/tool_pipe2_gpu_test.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
test-bin: bin/pipe_chan_test
ifeq ($(FNX_27B)$(FNX_NANO)$(FNX_DS41),000)
test-bin: bin/sfnx_stage
endif
# ---- end ds41 (WP5b)
# YaRN's band, angles and magnitude against ggml's, on the CPU alone
bin/rope_test: tools/rope_test.cpp src/rope.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -o $@ tools/rope_test.cpp
# a prompt is refused while a card has not loaded its kernels ahead (src/modules.hpp), on the CPU alone
bin/pass_watch_test: tools/pass_watch_test.cpp src/pass_watch.hpp src/ple_io.cpp src/ple_io.hpp src/env.hpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -pthread $(MODEL_DEFS) -o $@ tools/pass_watch_test.cpp src/ple_io.cpp src/gguf.cpp
test-bin: bin/pass_watch_test
bin/modules_test: tools/modules_test.cpp src/modules.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -o $@ tools/modules_test.cpp
test-bin: bin/modules_test
# the start-up card checks against real cards' numbers and sysfs text, on the CPU alone
bin/card_check_test: tools/card_check_test.cpp src/card_check.hpp src/peer_probe.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/card_check_test.cpp
# the FF split's rule (src/ff_split.hpp) against the V100 box's numbers, and the split a GGUF would get on given cards
# (bin/split_plan MODEL.gguf FREE_MIB,...: the budget src/ff_split_gguf.hpp reads, no CUDA), on the CPU alone
bin/ff_split_test: tools/ff_split_test.cpp src/gguf.cpp src/ff_split_gguf.hpp src/kv_capacity.hpp src/pipe.hpp src/ff_split.hpp src/card_split.hpp src/model.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/ff_split_test.cpp src/gguf.cpp
bin/split_plan: tools/split_plan.cpp src/ff_split.hpp src/ff_split_gguf.hpp src/kv_capacity.hpp src/pipe.hpp src/card_split.hpp src/model.hpp src/gguf.cpp src/gguf.hpp src/ple_io.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/split_plan.cpp src/gguf.cpp
bin/kv_capacity: tools/kv_capacity.cpp src/kv_capacity.hpp src/kernels.hpp src/model.hpp src/card_split.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include $(CPU_DEFS) -o $@ tools/kv_capacity.cpp
# an 8-bit activation block's sum, held to fp16's range
bin/q8_sum_test: tools/q8_sum_test.cpp src/q8_sum.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include -o $@ tools/q8_sum_test.cpp
test-bin: bin/q8_sum_test
# the reader of a divergence base (fnx_run kld): the unquantized model's probabilities as llama.cpp writes them
bin/kld_base_test: tools/kld_base_test.cpp tools/kld_base.hpp
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -o $@ tools/kld_base_test.cpp
test-bin: bin/kld_base_test
bin/kv_layout_test: tools/kv_layout_test.cpp src/kv_capacity.hpp src/kernels.hpp src/model.hpp src/card_split.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include $(CPU_DEFS) -o $@ tools/kv_layout_test.cpp
# the tables a batched window's graph finds its lanes by, for every model that runs in stages: no address in them without room behind it
bin/lane_tables_test: tools/lane_tables_test.cpp src/lane_tables.hpp src/row_table.hpp src/model.hpp src/card_split.hpp src/gguf.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(CPU_DEFS) -o $@ tools/lane_tables_test.cpp
# a window's graph on every card, recorded over a stand-in for CUDA that fails at each of its calls in turn
bin/graph_capture_test: tools/graph_capture_test.cpp src/graph_capture.hpp build/ncard build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -I$(CUDA)/include -pthread -o $@ tools/graph_capture_test.cpp
# ---- ds41 (WP3): the CPU expert pool on the CPU alone (g++, no CUDA): src/cpu_pool.*, src/numa_arena.*. Its kernels are
# Broadwell's AVX2 tier; fp-contract off keeps every product and sum where src/cpu_mx_ref.hpp states them (the test holds
# the kernels to it bit for bit). The test's dequant reference is ggml's MXFP4 to_float, compiled from $(LLAMA)'s
# ggml-quants.c. bin/cpu_pool_bench loads both sockets' memory bandwidth: a test window's, never beside prod
CPU_POOL_DEP := src/cpu_pool.cpp src/cpu_pool.hpp src/cpu_mx.inc src/cpu_mx_ref.hpp src/cpu_mailbox.hpp src/numa_arena.cpp \
                src/numa_arena.hpp src/iq_units.hpp src/xs_units.hpp src/iq_tabs.hpp src/cpu_iq.inc src/vtq_units.hpp src/cpu_vtq.inc src/env.hpp
CPU_POOL_FLAGS := -O2 -std=c++17 -Wall -mavx2 -mfma -mf16c -ffp-contract=off -pthread -I$(GG)/include -I$(GG)/src
build/ggml_quants_ref.o: $(GG)/src/ggml-quants.c
	@mkdir -p build
	gcc-14 -O2 -std=c11 -c -o $@ $< -I$(GG)/include -I$(GG)/src -I$(GG)/src/ggml-cpu
# the pool's threads stopped at chosen points (src/cpu_pool.cpp is in it); --sum: the two parts' sum alone
bin/cpu_pool_order_test: tools/cpu_pool_order_test.cpp tools/cpu_pool_extra_case.hpp tools/cpu_pool_test.cpp $(CPU_POOL_DEP) src/cpu_iq_ref.hpp build/ggml_quants_ref.o src/ds41_tier_report.hpp src/ds41_phase_report.hpp src/ds41_migration.hpp src/ds41_model.hpp src/tier_dev.hpp src/ds41_cold_alloc.hpp src/ds41_guess.hpp
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) $(MODEL_DEFS) -o $@ tools/cpu_pool_order_test.cpp src/numa_arena.cpp build/ggml_quants_ref.o
bin/cpu_pool_test: tools/cpu_pool_test.cpp $(CPU_POOL_DEP) src/cpu_iq_ref.hpp build/ggml_quants_ref.o src/ds41_tier_report.hpp src/ds41_phase_report.hpp src/ds41_migration.hpp src/ds41_model.hpp src/tier_dev.hpp src/ds41_cold_alloc.hpp src/ds41_guess.hpp
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) $(MODEL_DEFS) -o $@ tools/cpu_pool_test.cpp src/cpu_pool.cpp src/numa_arena.cpp build/ggml_quants_ref.o
# the i-quant experts' layout (src/iq_units.hpp) against ggml's own decoders, on the CPU alone; with a model file its experts too
bin/iq_units_test: tools/iq_units_test.cpp src/iq_units.hpp src/xs_units.hpp src/numa_arena.cpp src/numa_arena.hpp src/gguf.cpp src/gguf.hpp build/ggml_quants_ref.o build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall -Wextra -mfma -mf16c -ffp-contract=off -pthread $(MODEL_DEFS) -I$(GG)/include -I$(GG)/src -o $@ tools/iq_units_test.cpp src/gguf.cpp src/numa_arena.cpp build/ggml_quants_ref.o -lm
# the pool's i-quant kernels (src/cpu_iq.inc) against their scalar statement (src/cpu_iq_ref.hpp), and with --speed against MXFP4's
bin/cpu_iq_test: tools/cpu_iq_test.cpp src/cpu_iq.inc src/cpu_iq_ref.hpp src/iq_tabs.hpp src/cpu_mx.inc src/cpu_mx_ref.hpp src/cpu_mailbox.hpp src/numa_arena.hpp src/iq_units.hpp src/xs_units.hpp
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) -o $@ tools/cpu_iq_test.cpp
bin/cpu_vtq_test: tools/cpu_vtq_test.cpp $(CPU_POOL_DEP) src/cpu_vtq_ref.hpp src/cpu_iq_ref.hpp src/tier_dev.hpp data/ds41-layout/official-VTQ-T2P5-samples.bin
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) -o $@ tools/cpu_vtq_test.cpp src/cpu_pool.cpp src/numa_arena.cpp
bin/cpu_pool_bench: tools/cpu_pool_bench.cpp $(CPU_POOL_DEP)
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) -o $@ tools/cpu_pool_bench.cpp src/cpu_pool.cpp src/numa_arena.cpp
# ---- end ds41 (WP3)
# ---- ds41 (WP6): the expert tier. Its policy (src/expert_tier.*: placement by route share per byte, heat admission) and
# the cards' side of the mailbox (src/tier_dev.hpp, the kernels' own functions), tested on the CPU with the pool and
# DeepSeek's start (data/expert-routes-ds41.bin); Nano's engine links them with the pool (src/nano_tier.cu, FNX_CPU_POOL=1)
TIER_DEP := src/expert_tier.cpp src/expert_tier.hpp src/tier_dev.hpp src/env.hpp
bin/tier_test: tools/tier_test.cpp tools/ref_tokens.hpp $(TIER_DEP) $(CPU_POOL_DEP) data/expert-routes-ds41.bin
	mkdir -p bin && g++-14 $(CPU_POOL_FLAGS) -DFNX_DIR='"$(CURDIR)"' -o $@ tools/tier_test.cpp src/expert_tier.cpp src/cpu_pool.cpp src/numa_arena.cpp
# the engine's objects of the pool and the policy: g++ with the pool's own flags (its AVX2 kernels, no contraction)
build/cpu_pool.o: src/cpu_pool.cpp $(CPU_POOL_DEP) $(STAMPS)
	@mkdir -p build
	g++-14 $(CPU_POOL_FLAGS) -fPIC -MD -MF build/cpu_pool.d -c -o $@ src/cpu_pool.cpp
build/numa_arena.o: src/numa_arena.cpp src/numa_arena.hpp src/vtq_units.hpp $(STAMPS)
	@mkdir -p build
	g++-14 $(CPU_POOL_FLAGS) -fPIC -MD -MF build/numa_arena.d -c -o $@ src/numa_arena.cpp
build/expert_tier.o: $(TIER_DEP) $(STAMPS)
	@mkdir -p build
	g++-14 -O2 -std=c++17 -Wall -fPIC -MD -MF build/expert_tier.d -c -o $@ src/expert_tier.cpp
# the calls' kernels (src/tier_kernels.cuh) on a card against the real pool and service: a test window's, no model file
bin/tier_kern_test: build/tool_tier_kern_test.o build/cpu_pool.o build/numa_arena.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lpthread
# ---- end ds41 (WP6)

# one object per source in build/ (headers tracked by nvcc's own dependency files), so a change recompiles only the
# objects it touches; every engine program and the lab's library link the same objects (position independent).
# kernels.cu compiles as KPARTS objects in parallel (make -j), each with its share of the launchers (FNX_KPART)
KPARTS := 0 1 2 3 4 5 6 7 8
KERN_OBJ := $(foreach p,$(KPARTS),build/kernels_p$(p).o)
bin/ds41_dense_test: build/tool_ds41_dense_test.o build/ds41_kernels.o build/ds41_model.o build/gguf.o $(KERN_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
# the 27B's Engine (engine.hpp's interface) is its own: s27_engine.cu and its prompt path, Nano's nano_engine.cu and
# nano_prefill.cu with its kernels; everything else links shared
ENG_MODEL := $(if $(filter 1,$(FNX_27B)),s27_,$(if $(filter 1,$(FNX_NANO)),nano_,$(if $(filter 1,$(FNX_DS41)),ds41_,)))
ENG_EXTRA := $(if $(filter 1,$(FNX_NANO)),build/nano_kernels.o build/nano_model.o,) $(if $(filter 1,$(FNX_DS41)),build/ds41_kernels.o build/ds41_attn.o build/ds41_dspark.o build/ds41_block.o build/ds41_model_loader.o build/numa_arena.o build/ds41_bulk.o build/ds41_bulk_kernels.o,)
# ds41 WP6b: the DeepSeek pool adapter and its shared CPU policy/pool.
ENG_EXTRA += $(if $(filter 1,$(FNX_DS41)),build/ds41_tier.o build/ds41_adapt.o build/cpu_pool.o build/expert_tier.o,)
# Its routed experts in i-quants (docs/ds41-q2.md)
ENG_EXTRA += $(if $(filter 1,$(FNX_DS41)),build/ds41_iq_kernels.o $(DS41_VTQ_OBJ),)
ENG_EXTRA += $(if $(filter 1,$(FNX_DS41)),build/ds41_engram_fp8.o,)
# ds41 (WP6): Nano's engine with its CPU expert tier (src/nano_tier.cu; off unless FNX_CPU_POOL=1) and the pool it drives
ENG_EXTRA += $(if $(filter 1,$(FNX_NANO)),build/nano_tier.o build/cpu_pool.o build/numa_arena.o build/expert_tier.o,)
ENG_OBJ := build/gguf.o $(if $(filter 1,$(FNX_DS41)),build/ds41_engine_model.o,build/model.o) build/ple_io.o build/store.o $(KERN_OBJ) build/moe_mma.o build/$(ENG_MODEL)engine.o build/engine_common.o build/peer_probe.o build/$(ENG_MODEL)prefill.o build/session.o build/batch.o $(ENG_EXTRA)
ENG_OBJ += build/seq_state.o build/modules.o
# a program with modules.o hears of every kernel that its source files name to CUDA's runtime (src/modules.hpp, program_kernels)
HEARS_KERNELS := -Xlinker --wrap=__cudaRegisterFunction
ENG_OBJ += $(if $(ENG_MODEL),,build/sum_direct.o build/hc_share.o)   # FNX_RING_DIRECT and FNX_HC_SHARE, engine.cu's windows
ENG_OBJ += build/engine_stages.o   # ds41 (WP5): the pipeline stages' windows (a model without stages compiles its stubs)
PIC := -Xcompiler -fPIC
build/ds41_model_loader.o: src/ds41_model.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -DFNX_DS41_LOADER -MD -MF build/ds41_model_loader.d -c -o $@ $<
build/kernels_p%.o: src/kernels.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -DFNX_KPART=$* -MD -MF build/kernels_p$*.d -c -o $@ $<
build/%.o: src/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<
build/%.o: src/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/$*.d -c -o $@ $<
build/tool_%.o: tools/%.cpp $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<
build/tool_%.o: tools/%.cu $(STAMPS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $(PIC) -MD -MF build/tool_$*.d -c -o $@ $<
-include $(wildcard build/*.d)

bin/load_probe: build/tool_load_probe.o build/gguf.o build/model.o build/ple_io.o build/store.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^ -lcuda
bin/s27_run: build/tool_s27_run.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcublas -lcuda -lpthread
bin/s27_bw_probe: build/tool_s27_bw_probe.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/kbench bin/s27_probe bin/s27_ring_test bin/moe_mma_bench bin/topk_test bin/kv_page_test bin/lost_word_test: bin/%: build/tool_%.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/hc_share_bench: build/tool_hc_share_bench.o build/hc_share.o build/sum_direct.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/qsa_split_test: build/tool_qsa_split_test.o build/modules.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcuda
# what a first launch waits for, and every module of the engine loaded ahead (src/modules.hpp), on one or two cards
bin/first_launch_test: build/tool_first_launch_test.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcublas -lcuda -lpthread
# the sums straight to every card (src/sum_direct.cu) on the cards: values, their range, a card that never comes
bin/xfer_bench bin/sum_direct_test: bin/%: build/tool_%.o build/sum_direct.o $(KERN_OBJ) build/moe_mma.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -o $@ $^
bin/sfnx: build/tool_sfnx.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcublas -lcuda -lpthread
# ds41 (WP5b): the last stage's process of two (tools/sfnx_stage.cpp; Flash-Next's engine)
bin/sfnx_stage: build/tool_sfnx_stage.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcublas -lcuda -lpthread
bin/fnx_run bin/sample_test bin/cache_test bin/lanes_test bin/batch_test bin/nano_top_test: bin/%: build/tool_%.o $(ENG_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -o $@ $^ -lcublas -lcuda -lpthread

# the lab (tools/fnx_lab.cpp): bin/fnx_lab keeps the model loaded and runs fnx_run's commands from build/libfnx_lab.so,
# which holds the engine and is reloaded after a rebuild; both use the shared CUDA runtime, and the lab exports the
# model's code (gguf, model) to the library
LAB_OBJ := $(KERN_OBJ) build/moe_mma.o build/engine.o build/engine_common.o build/peer_probe.o build/prefill.o build/session.o build/batch.o build/pic/tool_fnx_run.o
LAB_OBJ += build/engine_stages.o   # ds41 (WP5)
LAB_OBJ += build/sum_direct.o build/hc_share.o build/modules.o
LAB_OBJ += build/seq_state.o       # shared host state accounting/destruction must resolve inside the lab too
build/pic/tool_fnx_run.o: tools/fnx_run.cpp $(STAMPS)
	@mkdir -p build/pic
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -DFNX_LAB_LIB -MD -MF build/pic/tool_fnx_run.d -c -o $@ $<
-include $(wildcard build/pic/*.d)
build/libfnx_lab.so: $(LAB_OBJ)
	$(NVCC) $(NVFLAGS) $(HEARS_KERNELS) -shared -cudart shared -o $@.new $^ -lcublas -lcuda && mv -f $@.new $@
bin/fnx_lab: build/tool_fnx_lab.o build/gguf.o build/model.o build/ple_io.o build/store.o build/libfnx_lab.so
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -cudart shared -Xlinker -export-dynamic -o $@ build/tool_fnx_lab.o build/gguf.o build/model.o build/ple_io.o build/store.o -ldl -lcuda
.PHONY: lab
# bin/fnx_hold: the lab's holder (the weights in shared memory, src/store.hpp; tools/lab.sh starts it)
bin/fnx_hold: build/tool_fnx_hold.o build/gguf.o build/model.o build/ple_io.o build/store.o
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -cudart shared -o $@ $^ -lcuda
lab: bin/fnx_lab bin/fnx_hold build/libfnx_lab.so
# the loader sources' hash, built into the holder and the worker: the holder refuses a worker built from other ones
# (tools/lab_proto.hpp). A new hash names a new stamp file, which rebuilds both objects. A count other than 3 joins the
# hash (a two-card worker refuses a three-card holder); three cards' hash is the sources' alone, so prod's holder
# stamp follows only the loader's code
LOADER_SRC := src/model.cpp src/model.hpp src/ple_io.cpp src/ple_io.hpp src/card_split.hpp src/ff_split.hpp src/ff_split_gguf.hpp src/kv_capacity.hpp src/pipe_chan.hpp src/pipe_state.hpp src/gguf.cpp src/gguf.hpp src/store.cpp src/store.hpp tools/lab_proto.hpp
$(if $(filter-out $(wildcard $(LOADER_SRC)),$(LOADER_SRC)),$(error loader sources missing: $(filter-out $(wildcard $(LOADER_SRC)),$(LOADER_SRC))))
LOADER_REV := $(shell { cat $(LOADER_SRC); [ $(FNX_NCARD) = 3 ] || echo ncard $(FNX_NCARD); } | sha1sum | cut -c1-16)
build/loader_rev.$(LOADER_REV):
	@mkdir -p build && touch $@
build/tool_fnx_hold.o build/tool_fnx_lab.o: build/loader_rev.$(LOADER_REV)
build/tool_fnx_hold.o build/tool_fnx_lab.o: NVFLAGS += -DFNX_LOADER_REV='"$(LOADER_REV)"'

# the image encoder (vision/): llama.cpp's mtmd, built there with CUDA for ARCH
LU := $(LLAMA_REF)
# llama.cpp's libraries are built once (the rule below has no prerequisites), so ones built for another arch or with
# another nvcc stop here, not at the first picture ("no kernel image") or as kernels the driver compiles from PTX at
# load. The arch is the cubins' in libggml-cuda.so itself; nvcc is the one CMake found when it configured, by its path
# (links followed, so another install at the same version shows) and its version (so a toolkit swapped under the same
# path shows); a configure not followed by a build does not. Each input missing
# says so by name rather than as a mismatch. A second worktree's llama.cpp is the main checkout's: one arch and
# toolkit a box. The encoder is rebuilt with the engine's arch (build/arch)
.PHONY: llama-check
llama-check: $(LU)/build/bin/libmtmd.so
	@lib=$(LU)/build/bin/libggml-cuda.so; dump=$(CUDA)/bin/cuobjdump; \
	[ -x "$$dump" ] || { echo "llama-check: no cuobjdump at $$dump: CUDA=$(CUDA) is not a CUDA toolkit" >&2; exit 1; }; \
	[ -f "$$lib" ] || { echo "llama-check: no $$lib: llama.cpp in $(LU)/build was built without CUDA (GGML_CUDA=ON)" >&2; exit 1; }; \
	elf=$$("$$dump" --list-elf "$$lib") || { echo "llama-check: $$dump --list-elf $$lib failed" >&2; exit 1; }; \
	got=$$(printf '%s\n' "$$elf" | sed -n 's/.*\.\(sm_[0-9a-z]*\)\.cubin$$/\1/p' | sort -u | tr '\n' ' '); \
	[ "$$got" = "sm_$(ARCH) " ] || { echo "llama-check: $$lib holds kernels for '$$got', this build is for sm_$(ARCH): reconfigure llama.cpp with -DCMAKE_CUDA_ARCHITECTURES=$(ARCH) and rebuild it (cmake --build $(LU)/build --target mtmd llama)" >&2; exit 1; }; \
	set -- $(LU)/build/CMakeFiles/*/CMakeCUDACompiler.cmake; \
	[ -f "$$1" ] || { echo "llama-check: no $(LU)/build/CMakeFiles/*/CMakeCUDACompiler.cmake: CMake never configured CUDA there" >&2; exit 1; }; \
	[ $$# = 1 ] || { echo "llama-check: $$# CMake versions configured $(LU)/build ($$*): which nvcc built it is unknown; move it aside and make builds it again" >&2; exit 1; }; \
	was=$$(sed -n 's/^set(CMAKE_CUDA_COMPILER_VERSION "\(.*\)")$$/\1/p' "$$1"); \
	[ -n "$$was" ] || { echo "llama-check: no CMAKE_CUDA_COMPILER_VERSION in $$1" >&2; exit 1; }; \
	[ -x "$(NVCC)" ] || { echo "llama-check: no nvcc at $(NVCC)" >&2; exit 1; }; \
	cc=$$(sed -n 's/^set(CMAKE_CUDA_COMPILER "\(.*\)")$$/\1/p' "$$1"); \
	[ -n "$$cc" ] || { echo "llama-check: no CMAKE_CUDA_COMPILER in $$1" >&2; exit 1; }; \
	ccr=$$(realpath -m "$$cc") && [ -n "$$ccr" ] || { echo "llama-check: realpath -m $$cc failed" >&2; exit 1; }; \
	nvr=$$(realpath "$(NVCC)") && [ -n "$$nvr" ] || { echo "llama-check: realpath $(NVCC) failed" >&2; exit 1; }; \
	[ "$$ccr" = "$$nvr" ] || { echo "llama-check: llama.cpp in $(LU)/build was configured with $$cc ($$ccr), this build's nvcc is $(NVCC) ($$nvr). CMake keeps the compiler it first found: move $(LU)/build aside and make builds it again with $(NVCC)" >&2; exit 1; }; \
	ver=$$("$(NVCC)" --version) || { echo "llama-check: $(NVCC) --version failed" >&2; exit 1; }; \
	now=$$(printf '%s\n' "$$ver" | sed -n 's/.*, V\([0-9.]*\)$$/\1/p'); \
	[ -n "$$now" ] || { echo "llama-check: no version in $(NVCC) --version: '$$ver'" >&2; exit 1; }; \
	[ "$$was" = "$$now" ] || { echo "llama-check: llama.cpp in $(LU)/build was configured with nvcc $$was ($$1), this build's $(NVCC) is $$now. CMake keeps the compiler it first found: move $(LU)/build aside and make builds it again with $(NVCC)" >&2; exit 1; }
bin/sfnx-vision: vision/sfnx_vision.cpp vision/*.h $(LU)/build/bin/libmtmd.so build/arch build/model | llama-check
	mkdir -p bin && g++-14 -O2 -std=c++17 -I$(LU)/include -I$(LU)/ggml/include -I$(LU)/tools/mtmd -o $@ vision/sfnx_vision.cpp \
	    -L$(LU)/build/bin -lmtmd -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$(LU)/build/bin -lpthread

# the llama.cpp reference tools (ref/): logits and tensor dumps the exactness checks compare against
LLFLAGS = -O2 -std=c++17 -I$(LU)/include -I$(LU)/ggml/include -L$(LU)/build/bin -Wl,-rpath,$(LU)/build/bin
ref/fnx_ref ref/fnx_logref: ref/%: ref/%.cpp ref/logref_yarn.hpp src/env.hpp $(LU)/build/bin/libmtmd.so build/model | llama-check
	g++-14 $(LLFLAGS) -o $@ $< -lllama -lggml -lggml-base
ref/img_logref: ref/img_logref.cpp ref/logref_yarn.hpp src/env.hpp $(LU)/build/bin/libmtmd.so build/model | llama-check
	g++-14 $(LLFLAGS) -I$(LU)/tools/mtmd -o $@ $< -lmtmd -lllama -lggml -lggml-base
ref/mmid_bench: ref/mmid_bench.cpp $(LU)/build/bin/libmtmd.so | llama-check
	g++-14 $(LLFLAGS) -o $@ $< -lggml -lggml-base -lggml-cuda
# ggml's own dequantization is the reference: the CPU library of the llama.cpp in $(LU), so it is built with the
# reference tools (make ref), not test-bin
bin/ks_check: tools/ks_check.cpp src/quant_host.hpp src/gguf.cpp src/gguf.hpp $(LU)/build/bin/libmtmd.so build/model | llama-check
	mkdir -p bin && g++-14 -O2 -std=c++17 $(MODEL_DEFS) -I$(LU)/ggml/include -o $@ tools/ks_check.cpp src/gguf.cpp \
	    -L$(LU)/build/bin -Wl,-rpath,$(LU)/build/bin -lggml-base
# the UD-IQ4_XS decoders (src/xs_units.hpp) against ggml's: XS_GGML=dir of a libggml-base (a CPU-only build will do:
# cmake -S $(LU) -B dir -DGGML_CUDA=OFF && cmake --build dir --target ggml-base) instead of $(LU)'s
XS_GGML ?= $(LU)/build/bin
bin/xs_check: tools/xs_check.cpp src/quant_host.hpp src/xs_units.hpp src/gguf.cpp src/gguf.hpp build/model
	mkdir -p bin && g++-14 -O2 -std=c++17 -Wall $(MODEL_DEFS) -I$(LU)/ggml/include -I$(LU)/ggml/src -o $@ tools/xs_check.cpp src/gguf.cpp \
	    -L$(XS_GGML) -Wl,-rpath,$(XS_GGML) -lggml-base

# llama.cpp's libraries, built in its own tree with CUDA for ARCH
$(LU)/build/bin/libmtmd.so:
	test -e $(LU)/.git || { echo "clone llama.cpp into $(LU) first (a37cc46; a274a3948 or later for FNX_MODEL=35b; 3ea58b12 or later for FNX_MODEL=nano), or make LLAMA=path / LLAMA_REF=path" >&2; exit 1; }
	cmake -S $(LU) -B $(LU)/build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(ARCH) -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
	    -DCMAKE_CUDA_COMPILER=$(NVCC)
	cmake --build $(LU)/build --target mtmd llama

# ds41 CPU reference: independent of FNX_MODEL and all CUDA objects.
DS41_REF_FLAGS = -O3 -std=c++17 -Wall -Wextra -Wno-misleading-indentation -ffp-contract=off -I$(GG)/include -I$(GG)/src
bin/ds41_ref_test: tools/ds41_ref_test.cpp src/ds41_ref.hpp
	mkdir -p bin
	g++-14 $(DS41_REF_FLAGS) -fopenmp -march=haswell -o $@ $< -L$(LLAMA)/build/bin -Wl,-rpath,$(LLAMA)/build/bin -lggml-cpu -lggml-base -pthread
bin/ds41_ref: tools/ds41_ref.cpp src/ds41_ref.hpp
	mkdir -p bin
	g++-14 $(DS41_REF_FLAGS) -fopenmp -march=haswell -o $@ $< -L$(LLAMA)/build/bin -Wl,-rpath,$(LLAMA)/build/bin -lggml-base -pthread

# ds41 WP8 attention rules begin
DS41_ATTN_FLAGS = $(filter-out --use_fast_math,$(NVFLAGS)) --fmad=false -Xcompiler=-Wall,-Wextra
# Keep the model grids outside fast-math for the engine object as well as the tests.
build/ds41_attn.o: src/ds41_attn.cu src/ds41_attn.hpp src/ds41_index_warp.hpp src/ds41_index_prefix.hpp src/ds41_attn_tree.hpp $(STAMPS)
	mkdir -p build
	$(NVCC) $(DS41_ATTN_FLAGS) $(PIC) -MD -MF build/ds41_attn.d -c -o $@ $<
bin/ds41_top_test bin/ds41_attn_test: bin/%: tools/%.cu tools/ds41_attn_test_util.hpp src/ds41_attn.hpp src/ds41_ref.hpp build/ds41_attn.o $(STAMPS)
	mkdir -p bin
	$(NVCC) $(DS41_ATTN_FLAGS) -o $@ $< build/ds41_attn.o
bin/ds41_tries_attn_test: tools/ds41_tries_attn_test.cu tools/ds41_tries_test.hpp $(wildcard src/ds41_attn*) src/ds41_small.cuh src/ds41_pick.cuh src/ds41_pick_share.cuh src/ds41_tries.hpp $(STAMPS)
	mkdir -p bin
	$(NVCC) $(DS41_ATTN_FLAGS) -o $@ $<
# ds41 WP8 attention rules end

# ---- ds41 WP11b
bin/block_source_test: tools/block_source_test.cpp src/block_source.hpp
	mkdir -p bin
	g++-14 -O2 -std=c++17 -Wall -Wextra -o $@ $<
# The real Session and BatchDecoder with a deterministic Engine, using CUDA headers for types only.
bin/ds41_session_test: tools/ds41_session_test.cpp tools/lanes_decode_report.hpp tools/serve_sched.hpp src/session.cpp src/batch.cpp $(wildcard src/*.hpp) $(STAMPS)
	mkdir -p bin
	g++-14 -O1 -std=c++17 -Wall -Wextra -pthread $(CPU_DEFS) -I$(CUDA)/include -o $@ $(filter %.cpp,$^)
# ---- end ds41 WP11b
