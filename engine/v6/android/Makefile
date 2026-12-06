# phonon_android: NDK cross-compile (run on a Linux NDK host via build.sh). Pure C++17 + Vulkan compute + NEON.
NDK ?= /data/android/sdk/ndk/27.2.12479018
TC := $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin
CXX := $(TC)/aarch64-linux-android34-clang++
GLSLC := $(NDK)/shader-tools/linux-x86_64/glslc
OUT ?= out
CXXFLAGS := -O3 -std=c++17 -march=armv8.6-a+dotprod+i8mm+fp16 -static-libstdc++ -Wall -Wno-unused-function -ffp-contract=off
LDLIBS := -lvulkan -llog -lm -pthread
GLSLFLAGS := --target-env=vulkan1.3 -O -Ishaders

SRCS := $(wildcard src/*.cpp)
HDRS := $(wildcard src/*.hpp src/*.h src/*.inc)
SHDEPS := $(wildcard shaders/*.glsl) src/shared.h

# name : source : defines
VARIANTS := \
  lin_4_1:lin:-DNR=4,-DMT=1 lin_2_8:lin:-DNR=2,-DMT=8 lin_1_18:lin:-DNR=1,-DMT=18 lin_dq:lin:-DNR=4,-DMT=8,-DDQ \
  lin_2_16:lin:-DNR=2,-DMT=16 lin_4_8:lin:-DNR=4,-DMT=8 lin_2_4:lin:-DNR=2,-DMT=4 lin_4_4:lin:-DNR=4,-DMT=4 \
  dq_1_8:lin:-DNR=1,-DMT=8,-DDQ dq_2_4:lin:-DNR=2,-DMT=4,-DDQ dq_2_8:lin:-DNR=2,-DMT=8,-DDQ \
  dq_4_4:lin:-DNR=4,-DMT=4,-DDQ dq_4_2:lin:-DNR=4,-DMT=2,-DDQ \
  moe_1:moe:-DMT=1 moe_4:moe:-DMT=4 moe_18:moe:-DMT=18 moe_dq:moe:-DMT=18,-DDQ \
  attn_res:rows:-DK_ATTN_RES rmsnorm:rows:-DK_RMSNORM ctrl_down:rows:-DK_CTRL_DOWN ctrl_out:rows:-DK_CTRL_OUT \
  layernorm:rows:-DK_LAYERNORM \
  sconv:misc:-DK_SCONV qk_post:misc:-DK_QK_POST attn:misc:-DK_ATTN argmax1:misc:-DK_ARGMAX1 \
  argmax2:misc:-DK_ARGMAX2 copy:misc:-DK_COPY tower_attn:misc:-DK_TOWER_ATTN \
  gemm:gemm: \
  kb_read:kbench:-DK_READ kb_naive:kbench:-DK_NAIVE \
  kb_gemv_r2:kbench:-DK_GEMV_R,-DNRV=2 kb_gemv_r4:kbench:-DK_GEMV_R,-DNRV=4 kb_gemv_r8:kbench:-DK_GEMV_R,-DNRV=8 \
  kb_gemv_v4_2:kbench:-DK_GEMV_V4,-DNRV=2 kb_gemv_v4_4:kbench:-DK_GEMV_V4,-DNRV=4

SPV := $(foreach v,$(VARIANTS),$(OUT)/$(word 1,$(subst :, ,$(v))).spv)

all: $(OUT)/phonon_android $(SPV)

$(OUT)/phonon_android: $(SRCS) $(HDRS) | $(OUT)
	$(CXX) $(CXXFLAGS) -Isrc $(SRCS) -o $@ $(LDLIBS)

define SPV_RULE
$(OUT)/$(word 1,$(subst :, ,$(1))).spv: shaders/$(word 2,$(subst :, ,$(1))).glsl $(SHDEPS) | $(OUT)
	$(GLSLC) $(GLSLFLAGS) -fshader-stage=compute $(subst $(comma), ,$(word 3,$(subst :, ,$(1)))) $$< -o $$@
endef
comma := ,
$(foreach v,$(VARIANTS),$(eval $(call SPV_RULE,$(v))))

vkinfo: $(OUT)/vkinfo
$(OUT)/vkinfo: tools/vkinfo.cpp | $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@ -lvulkan

$(OUT):
	mkdir -p $(OUT)

clean:
	rm -rf $(OUT)
.PHONY: all clean vkinfo
