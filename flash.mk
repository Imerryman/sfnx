# Mistral 5 Flash, until the engine's kernels take its sizes: what can be built and checked without them. Kept apart from the Makefile, whose
# models are the ones that run.
#   make -f flash.mk                 bin/flash_contract_test and bin/flash_probe (g++-14 alone)
#   make -f flash.mk math            bin/flash_math_test: GGML=a llama.cpp at 3ea58b12, GGML_LIB=the folder of its built ggml libraries
#   make -f flash.mk headers         the shared headers and the loader compiled for Flash by nvcc; nothing links, there is no engine
#   make -f flash.mk kernels         Nano's kernels at Flash's sizes: fails until they are ported, and says where (docs/flash.md, step 6)
#   make -f flash.mk ref             bin/flash_ref, llama.cpp's reference values: GGML and GGML_LIB as for math, its libllama-common there too
#   FNX_NCARD=6 or 8 (default 6), or 4 for the five-block model; BLOCKS=5 for that model; CUDA=the toolkit; LLAMA=llama.cpp's ggml headers as the
#   Makefile takes them
CUDA ?= /usr/local/cuda
FNX_NCARD ?= 6
BLOCKS ?= 52
LLAMA ?= $(CURDIR)/llama.cpp
$(if $(filter 4 6 8,$(FNX_NCARD)),,$(error FNX_NCARD: Flash is planned for 6 or 8 cards, its test model for 4, not '$(FNX_NCARD)'))
$(if $(filter bin/sfnx bin/fnx_run install,$(MAKECMDGOALS)),$(error flash.mk: there is no engine for Flash yet (docs/flash.md)))
DEFS := -DFNX_27B=0 -DFNX_35B=0 -DFNX_NANO=1 -DFNX_DS41=0 -DFNX_FLASH=1 -DFNX_FLASH_BLOCKS=$(BLOCKS) -DFNX_NCARD=$(FNX_NCARD) -DFNX_ARCH=70 -DFNX_DIR='"$(CURDIR)"'
CPU := g++-14 -O2 -std=c++17 -Wall $(DEFS)
NV := $(CUDA)/bin/nvcc $(DEFS) -O3 --use_fast_math -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr \
      -I$(LLAMA)/ggml/src/ggml-cuda -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/include
O := build/flash
HDR := $(wildcard src/*.hpp) flash.mk
.PHONY: checks math headers kernels ref
.DEFAULT_GOAL := checks
checks: bin/flash_contract_test bin/flash_probe
math: bin/flash_math_test
headers: $(O)/model.o
kernels: $(O)/nano_kernels.o
ref: bin/flash_ref
bin/flash_contract_test: tools/flash_contract_test.cpp src/nano_model.cpp src/gguf.cpp $(HDR) $(wildcard data/flash-layout/*.txt)
	@mkdir -p bin
	$(CPU) -o $@ tools/flash_contract_test.cpp src/nano_model.cpp $(wildcard src/gguf_layout.cpp) src/gguf.cpp
bin/flash_probe: tools/nano_probe.cpp src/nano_model.cpp src/gguf.cpp $(HDR)
	@mkdir -p bin
	$(CPU) -o $@ tools/nano_probe.cpp src/nano_model.cpp $(wildcard src/gguf_layout.cpp) src/gguf.cpp
bin/flash_math_test: tools/flash_math_test.cpp $(HDR)
	@mkdir -p bin
	$(CPU) -I$(GGML)/ggml/include -o $@ tools/flash_math_test.cpp -L$(GGML_LIB) -Wl,-rpath,$(GGML_LIB) -lggml-cpu -lggml-base -lpthread
bin/flash_ref: tools/flash_ref.cpp flash.mk
	@mkdir -p bin
	g++-14 -O2 -std=c++17 -Wall -DGGML_LIB='"$(GGML_LIB)"' -I$(GGML)/include -I$(GGML)/common -I$(GGML)/ggml/include -I$(GGML)/vendor -o $@ $< \
	    -L$(GGML_LIB) -Wl,-rpath,$(GGML_LIB) \
	    -lllama-common -lllama -lggml -lggml-base
$(O)/%.o: src/%.cpp $(HDR)
	@mkdir -p $(O)
	$(NV) -c -o $@ $<
$(O)/%.o: src/%.cu $(HDR) $(wildcard src/*.cuh)
	@mkdir -p $(O)
	$(NV) -c -o $@ $<
