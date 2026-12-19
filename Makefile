CXX ?= c++
CXXFLAGS ?= -O2
.PHONY: check
check:
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -Werror -pedantic -Isrc tests/reference.cpp -o build/reference
	./build/reference
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -Werror -pedantic -Isrc src/main.cpp -o build/batchk
	test "$$(echo '4 2 3 2 1 1 1 1 -2 5 1 1 2 -3' | build/batchk)" = "$$(printf '1 3\n0 2\n2 2')"
	! echo '1 2 1 1 1' | build/batchk
	PYTHONPATH=src python3 tests/test_replay.py
	$(CXX) $(CXXFLAGS) -std=c++17 -Wall -Wextra -Werror -pthread -Isrc tests/runtime.cpp -o build/runtime_test
	./build/runtime_test

CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH ?= sm_89
CXX_CMD = $(CXX) $(CXXFLAGS) -std=c++17 -pthread -Isrc -Ibuild
build/cuda_engine.o: src/cuda_engine.cu src/cuda_engine.hpp src/runtime.hpp src/topk.hpp
	@mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Isrc -c $< -o $@
build/cuda_test: tests/cuda.cpp build/cuda_engine.o
	$(NVCC) -O2 -std=c++17 -Isrc -Xcompiler=-pthread $^ -o $@

.PHONY: serving
serving: build/server build/client build/cuda_test
build/search.grpc.pb.cc build/search.pb.cc &: src/search.proto
	@mkdir -p build
	protoc -Isrc --cpp_out=build --grpc_out=build --plugin=protoc-gen-grpc=$$(command -v grpc_cpp_plugin) $<
RPC_FLAGS = $(shell pkg-config --cflags grpc++ protobuf)
RPC_LIBS = $(shell pkg-config --libs grpc++ protobuf)
RPC_OBJS = build/search.pb.o build/search.grpc.pb.o
build/%.o: build/%.cc
	$(CXX_CMD) $(RPC_FLAGS) -c $< -o $@
build/server: src/server.cpp $(RPC_OBJS) build/cuda_engine.o
	$(CXX_CMD) $(RPC_FLAGS) $^ $(RPC_LIBS) -L$(CUDA_HOME)/lib64 -lcudart -o $@
build/client: src/client.cpp $(RPC_OBJS)
	$(CXX_CMD) $(RPC_FLAGS) $^ $(RPC_LIBS) -o $@
