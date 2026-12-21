# Standalone CPU compile/link. The top-level Makefile manages the legacy lab tracer.
CXX = g++-14
CUDA ?= /usr/local/cuda
CUDA_TARGET ?= $(CUDA)/targets/x86_64-linux
CUPTI_INCLUDE ?= $(CUDA_TARGET)/include
CUPTI_LIB ?= $(CUDA_TARGET)/lib/libcupti.so.12
OUT ?= libcupti_capture.so
SOURCE_SHA ?= unsealed

.PHONY: capture
capture:
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -shared -pthread \
	    -I$(CUPTI_INCLUDE) -I$(CUDA_TARGET)/include -DSFNX_TRACE_SOURCE='"$(SOURCE_SHA)"' \
	    -Wl,-z,defs,-z,nodelete -Wl,--disable-new-dtags,-rpath,'$$ORIGIN' -o $(OUT) cupti_capture.cpp $(CUPTI_LIB)
