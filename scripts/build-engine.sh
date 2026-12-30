#!/bin/bash
# Build the native refiner engine `pe` from engine/ and llama.cpp at the pinned
# upstream commit plus third_party/llama.cpp/phonon-engine.patch, and the Metal
# Parakeet helper `pa` from engine/asr, for the app's minimum macOS. Output:
# target/engine/{pe,mk.metal,df.metal,pa,asr/pa.metal,asr/melfb.npy}, which
# package-bar.sh bundles. Needs git, cmake and ninja.
#
# Source layout: host code stays in engine/ (pe.mm, gguf.cpp) and engine/asr/
# (pa.mm); every GPU kernel lives under kernels/, one folder per backend:
#   kernels/metal/refiner/  mk.metal (the refiner megakernel), df.metal (the DFlash2 drafter)
#   kernels/metal/asr/      pa.metal (Parakeet encoder + TDT decode), melfb.npy (its GPU log-mel filterbank)
#   kernels/cuda/<arch>/    llama.cpp b12132 patches for the tuned Windows/Linux CUDA builds
#   (measured roofline tables per platform live in Infatoshi/phonon-research, kernels/roofline/)
# The built and installed layout above does not follow it: pe and pa still find their
# shaders next to themselves (PE_DIR, PA_DIR), as before.
#
# On a Mac whose Xcode linker is older than its Command Line Tools SDK, run it
# with DEVELOPER_DIR=/Library/Developer/CommandLineTools.
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd "$script_dir/.." && pwd)
llama_commit=39febd2adb947b70da35e95f9351b3bf58ad170a
llama_dir="$project_dir/target/llama.cpp-${llama_commit:0:7}"
out_dir="$project_dir/target/engine"
jobs=${PHONON_BUILD_JOBS:-4}
min_macos=$(/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' "$project_dir/macos/Resources/Info.plist")
# Without this the toolchain stamps the build machine's macOS as the minimum,
# and dyld then refuses the engine on every older Mac.
export MACOSX_DEPLOYMENT_TARGET=$min_macos

# Command Line Tools 27.0 ship a MacOSX27 SDK whose stubs their own ld-1267
# cannot read ("unknown architecture arm64e.x1"): without an SDKROOT, use the
# newest installed SDK that links Foundation.
if [[ -z ${SDKROOT:-} ]] &&
	! printf 'int main(void){return 0;}' | clang -x c - -o /dev/null -framework Foundation 2>/dev/null; then
	sdks=()
	for sdk in "$(xcode-select -p)"/SDKs/MacOSX[0-9]*.sdk /Library/Developer/CommandLineTools/SDKs/MacOSX[0-9]*.sdk; do
		[[ -d $sdk ]] && sdks+=("$sdk")
	done
	for sdk in $(printf '%s\n' ${sdks[@]+"${sdks[@]}"} | sort -rV); do
		if printf 'int main(void){return 0;}' | SDKROOT=$sdk clang -x c - -o /dev/null -framework Foundation 2>/dev/null; then
			export SDKROOT=$sdk
			printf 'default SDK does not link; using %s\n' "$sdk"
			break
		fi
	done
fi

patch_stamp="$llama_commit:$(shasum -a 256 "$project_dir/third_party/llama.cpp/phonon-engine.patch" | awk '{print $1}')"
if [[ ! -f "$llama_dir/.phonon-patched" ]] || [[ "$(cat "$llama_dir/.phonon-patched")" != "$patch_stamp" ]]; then
	rm -rf "$llama_dir"
	mkdir -p "$llama_dir"
	git -C "$llama_dir" init -q
	git -C "$llama_dir" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$llama_commit"
	git -C "$llama_dir" checkout -q FETCH_HEAD
	git -C "$llama_dir" apply "$project_dir/third_party/llama.cpp/phonon-engine.patch"
	printf '%s\n' "$patch_stamp" > "$llama_dir/.phonon-patched"
fi

# Assertion messages carry source paths; keep the builder's home directory out
# of the shipped binary.
prefix_map="-ffile-prefix-map=$llama_dir=llama.cpp -ffile-prefix-map=$project_dir=phonon"
# Compile only the Metal libraries LFM3 uses up front (others compile lazily if requested).
# llama.cpp only enables C and CXX in CMake, so .m files compile with CMAKE_C_FLAGS.
metal_eager_libs='-DGGML_METAL_EAGER_LIBS=\"fa_aux,fa_f16,fa_vec_f16,mul_mv,mul_mv_mma,mul_mm,softmax,norm,unary,binbcast,reduce,rope,ssm,misc\"'
cmake -S "$llama_dir" -B "$llama_dir/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
	-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_METAL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
	-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
	-DCMAKE_C_FLAGS="$prefix_map $metal_eager_libs" -DCMAKE_CXX_FLAGS="$prefix_map" \
	-DCMAKE_OSX_DEPLOYMENT_TARGET="$min_macos" >/dev/null
ninja -C "$llama_dir/build" -j"$jobs" llama llama-common >/dev/null

build="$llama_dir/build"
mkdir -p "$out_dir"
# shellcheck disable=SC2086 # prefix_map is two flags
clang++ -std=c++17 -O2 -mcpu=apple-m1 -fobjc-arc $prefix_map \
	-I"$llama_dir/include" -I"$llama_dir/ggml/include" -I"$llama_dir/common" -I"$llama_dir/src" \
	"$project_dir/engine/pe.mm" "$project_dir/engine/gguf.cpp" -o "$out_dir/pe.new" \
	"$build/common/libllama-common.a" "$build/common/libllama-common-base.a" "$build/src/libllama.a" \
	"$build/ggml/src/libggml.a" "$build/ggml/src/ggml-metal/libggml-metal.a" \
	"$build/ggml/src/ggml-blas/libggml-blas.a" "$build/ggml/src/libggml-cpu.a" "$build/ggml/src/libggml-base.a" \
	-framework Metal -framework Foundation -framework Accelerate -framework MetalKit
mv "$out_dir/pe.new" "$out_dir/pe"
cp "$project_dir/kernels/metal/refiner/mk.metal" "$project_dir/kernels/metal/refiner/df.metal" "$project_dir/kernels/metal/refiner/dflash2_vocab_48k.bin" "$out_dir/"
printf '%s (minimum macOS %s)\n' "$out_dir/pe" \
	"$(otool -l "$out_dir/pe" | awk '/LC_BUILD_VERSION/ {found = 1} found && $1 == "minos" {print $2; exit}')"

# Metal Parakeet `pa` (engine/asr, shaders in kernels/metal/asr): the ASR sidecar's encoder + TDT decode on the
# GPU. Like pe it compiles its shader source (pa.metal) at startup; melfb.npy is get_logmel's slaney filterbank (128 x 257) for its GPU log-mel.
# It reads the pinned Parakeet snapshot's model.safetensors directly (no converted weights). Metal and Foundation
# only, no llama.cpp. Output: target/engine/pa and target/engine/asr/{pa.metal,melfb.npy}.
mkdir -p "$out_dir/asr"
# shellcheck disable=SC2086 # prefix_map is two flags
clang++ -std=c++17 -O2 -mcpu=apple-m1 -fobjc-arc $prefix_map "$project_dir/engine/asr/pa.mm" -o "$out_dir/pa.new" \
	-framework Metal -framework Foundation -framework Accelerate
mv "$out_dir/pa.new" "$out_dir/pa"
cp "$project_dir/kernels/metal/asr/pa.metal" "$project_dir/kernels/metal/asr/melfb.npy" "$out_dir/asr/"
printf '%s (minimum macOS %s)\n' "$out_dir/pa" \
	"$(otool -l "$out_dir/pa" | awk '/LC_BUILD_VERSION/ {found = 1} found && $1 == "minos" {print $2; exit}')"
