# Mistral 5 Flash, until the engine's kernels take its sizes: what can be built and checked without them. Kept apart from the Makefile, whose
# models are the ones that run.
#   make -f flash.mk                 bin/flash_contract_test and bin/flash_probe (g++-14 alone)
#   make -f flash.mk math            bin/flash_math_test: GGML=a llama.cpp at 3ea58b12, GGML_LIB=the folder of its built ggml libraries
#   make -f flash.mk headers         the shared headers and the loader compiled for Flash by nvcc; nothing links, there is no engine
#   FNX_NCARD=6 or 8 (default 6); CUDA=the toolkit; LLAMA=llama.cpp's ggml headers as the Makefile takes them
CUDA ?= /usr/local/cuda
FNX_NCARD ?= 6
LLAMA ?= $(CURDIR)/llama.cpp
$(if $(filter 6 8,$(FNX_NCARD)),,$(error FNX_NCARD: Flash is planned for 6 or 8 cards, not '$(FNX_NCARD)'))
$(if $(filter bin/sfnx bin/fnx_run install,$(MAKECMDGOALS)),$(error flash.mk: there is no engine for Flash yet (docs/flash.md)))
DEFS := -DFNX_27B=0 -DFNX_35B=0 -DFNX_NANO=1 -DFNX_DS41=0 -DFNX_FLASH=1 -DFNX_NCARD=$(FNX_NCARD) -DFNX_ARCH=70 -DFNX_DIR='"$(CURDIR)"'
CPU := g++-14 -O2 -std=c++17 -Wall $(DEFS)
NV := $(CUDA)/bin/nvcc $(DEFS) -O3 --use_fast_math -std=c++17 -arch=sm_70 -ccbin g++-14 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr \
      -I$(LLAMA)/ggml/src/ggml-cuda -I$(LLAMA)/ggml/src -I$(LLAMA)/ggml/include
O := build/flash
HDR := $(wildcard src/*.hpp) flash.mk
.PHONY: checks math headers
.DEFAULT_GOAL := checks
checks: bin/flash_contract_test bin/flash_probe
math: bin/flash_math_test
headers: $(O)/model.o
bin/flash_contract_test: tools/flash_contract_test.cpp src/nano_model.cpp src/gguf.cpp $(HDR) $(wildcard data/flash-layout/*.txt)
	@mkdir -p bin
	$(CPU) -o $@ tools/flash_contract_test.cpp src/nano_model.cpp $(wildcard src/gguf_layout.cpp) src/gguf.cpp
bin/flash_probe: tools/nano_probe.cpp src/nano_model.cpp src/gguf.cpp $(HDR)
	@mkdir -p bin
	$(CPU) -o $@ tools/nano_probe.cpp src/nano_model.cpp $(wildcard src/gguf_layout.cpp) src/gguf.cpp
bin/flash_math_test: tools/flash_math_test.cpp $(HDR)
	@mkdir -p bin
	$(CPU) -I$(GGML)/ggml/include -o $@ tools/flash_math_test.cpp -L$(GGML_LIB) -Wl,-rpath,$(GGML_LIB) -lggml-cpu -lggml-base -lpthread
$(O)/%.o: src/%.cpp $(HDR)
	@mkdir -p $(O)
	$(NV) -c -o $@ $<
