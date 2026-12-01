#!/bin/zsh
# phonon_ios: build, deploy, run and clean up the standalone Phonon v6 engine runner (sh.phonon.ios.v6engine)
# on a plugged-in iPhone. Never touches any other app on the device.
#
#   ./run_ios.sh pack      split the Mac model bundle into dense + packed experts (pack_experts)
#   ./run_ios.sh build     xcodegen + xcodebuild (Release, arm64)
#   ./run_ios.sh install   install the app
#   ./run_ios.sh push      copy the model + test WAVs + jobs.tsv into the app's Documents
#   ./run_ios.sh run [SLOTS] [lru|lfu] [app args]
#                          launch (--pager SLOTS --policy P --bench 3, plus e.g. --split 4 --nocache 1 --clips 1),
#                          wait for the app to exit, pull bench_results.txt to build/results/bench_<tag>.txt
#   ./run_ios.sh clean     uninstall the app (removes its container, i.e. the ~10 GB of model data)
#   ./run_ios.sh all       pack build install push run
set -euo pipefail
HERE=${0:A:h}
DEV=${PHONON_IOS_DEVICE:-00008150-000D256802D2401C}
BID=sh.phonon.ios.v6engine
SRC_MODEL="$HOME/Library/Application Support/Phonon/models/phonon_v6_e80_q4_g64"
MODEL="$HOME/Library/Application Support/Phonon/models/phonon_v6_e80_q4_g64_paged"
CORPUS="$HOME/Library/Application Support/Phonon/Corpus"
CLIPS=(bar_1796049547055_9204 bar_1795984283463_11676)
OUT="$HERE/build/results"
cd "$HERE"

stage_pack() {
  mkdir -p build "$MODEL"
  clang++ -O2 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra pack_experts.mm -framework Foundation -o build/pack_experts
  for f in audio_tower.safetensors projector.safetensors config.json audio_tower_config.json tokenizer.json; do
    ln -f "$SRC_MODEL/$f" "$MODEL/$f"
  done
  build/pack_experts "$SRC_MODEL" "$MODEL"
}

stage_build() {
  mkdir -p build/shaders
  for f in shared.h v6.metal audio.metal; do cp ../metal/$f build/shaders/$f.txt; done
  xcodegen generate --quiet
  xcodebuild -project PhononV6Engine.xcodeproj -scheme PhononV6Engine -configuration Release \
    -destination "platform=iOS,id=$DEV" -derivedDataPath build/dd -allowProvisioningUpdates build > build/build.log 2>&1 \
    || { grep -E "error|warning:" build/build.log | head -n 40; exit 1; }
  grep -E "warning:" build/build.log | sort -u | head -n 20 || true
  echo "built build/dd/Build/Products/Release-iphoneos/PhononV6Engine.app"
}

stage_install() {
  xcrun devicectl device install app --device "$DEV" build/dd/Build/Products/Release-iphoneos/PhononV6Engine.app
}

stage_push() {
  local stage=build/push
  rm -rf $stage && mkdir -p $stage/model
  for f in "$MODEL"/*; do ln -f "$f" $stage/model/; done
  : > $stage/jobs.tsv
  for c in $CLIPS; do
    ln -f "$CORPUS/$c/audio.wav" $stage/$c.wav
    local draft=$(plutil -extract raw_transcript raw -o - "$CORPUS/$c/metadata.json")
    printf '%s\t%s\t%s\n' $c $c.wav "$draft" >> $stage/jobs.tsv
  done
  local srcs=(--source $stage/model --source $stage/jobs.tsv)
  for c in $CLIPS; do srcs+=(--source $stage/$c.wav); done
  time xcrun devicectl device copy to --device "$DEV" --domain-type appDataContainer --domain-identifier $BID \
    $srcs --destination Documents --timeout 3600
}

pull() {
  mkdir -p "$OUT"
  xcrun devicectl device copy from --device "$DEV" --domain-type appDataContainer --domain-identifier $BID \
    --source Documents/bench_results.txt --destination "$OUT/bench_results.txt" -q >/dev/null 2>&1 || return 1
}

stage_run() {  # run SLOTS POLICY [extra app args: --bench N --split N --nocache 0|1 --clips N]
  local slots=${1:-1000} policy=${2:-lfu}
  shift 2 2>/dev/null || shift $#
  local tag="p${slots}_${policy}${*// /}"
  tag=${tag//-/}
  rm -f "$OUT/bench_results.txt"
  mkdir -p "$OUT"
  local t0=$SECONDS
  # --console: devicectl returns when the app exits
  xcrun devicectl device process launch --device "$DEV" --terminate-existing --console $BID \
    --pager $slots --policy $policy --bench 3 "$@" > "$OUT/console_$tag.log" 2>&1 || true
  pull || { echo "no results file"; return 1; }
  cp "$OUT/bench_results.txt" "$OUT/bench_$tag.txt"
  grep -q PHONON_IOS_DONE "$OUT/bench_$tag.txt" || { echo "run did not finish: $OUT/bench_$tag.txt"; return 1; }
  echo "done in $((SECONDS - t0)) s -> $OUT/bench_$tag.txt"
}

stage_clean() {
  xcrun devicectl device uninstall app --device "$DEV" $BID
}

case ${1:-all} in
  pack) stage_pack ;;
  build) stage_build ;;
  install) stage_install ;;
  push) stage_push ;;
  run) shift; stage_run "$@" ;;
  clean) stage_clean ;;
  all) stage_pack; stage_build; stage_install; stage_push; stage_run 1000 lfu ;;
  *) echo "usage: $0 pack|build|install|push|run [slots]|clean|all"; exit 2 ;;
esac
