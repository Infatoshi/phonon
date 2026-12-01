# phonon_cuda: pure C++17 + CUDA (sm_86) build. No Python anywhere in the build or runtime.
NVCC      ?= /usr/local/cuda-13.3/bin/nvcc
CXX       ?= g++
ARCH      ?= -arch=sm_86
BUILD     ?= build
NVFLAGS   := -O3 -std=c++17 $(ARCH) -lineinfo --expt-relaxed-constexpr -Xcompiler -Wall,-Wno-unused-function -Isrc
CXXFLAGS  := -O2 -std=c++17 -Wall -Wno-unused-function -Isrc -I/usr/local/cuda-13.3/include
LDLIBS    := -lcublas -lcudart -lpthread

# Engine objects every binary links (module fragments in mk/*.mk append to these).
ENGINE_CU  :=
ENGINE_CPP :=
TESTS      :=

include $(wildcard mk/*.mk)

ENGINE_OBJS := $(patsubst src/%.cu,$(BUILD)/%.o,$(ENGINE_CU)) $(patsubst src/%.cpp,$(BUILD)/%.o,$(ENGINE_CPP))

.PHONY: all clean tests
all: $(BUILD)/phonon_cuda tests

$(BUILD)/%.o: src/%.cu $(wildcard src/*.hpp src/*.cuh)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cpp $(wildcard src/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/tests/%.o: tests/%.cpp $(wildcard src/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/tests/%.o: tests/%.cu $(wildcard src/*.hpp src/*.cuh)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/phonon_cuda: $(BUILD)/server_main.o $(ENGINE_OBJS)
	$(NVCC) $(ARCH) -o $@ $^ $(LDLIBS)

tests: $(TESTS)

clean:
	rm -rf $(BUILD)
