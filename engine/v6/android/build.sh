#!/usr/bin/env bash
# phonon_android: sync sources to a Linux NDK build host (CPU only), cross-compile with the NDK, compile shaders, push to the device.
#   ./build.sh            build phonon_android + shaders, push to /data/local/tmp/phonon_v6_q4/bin
#   ./build.sh vkinfo     build and run the device probe
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
HOST=${PHONON_ANDROID_BUILD_HOST:-linux-build-host}
B=/tmp/phonon_android_build
ADB="adb -s 127.0.0.1:15555"
DEV=/data/local/tmp/phonon_v6_q4/bin
rsync -a --delete --exclude out "$HERE/" "$HOST:$B/src_tree/"
ssh "$HOST" "cd $B/src_tree && make -j16 ${1:-all} OUT=$B/out" >&2
mkdir -p "$HERE/out"
rsync -a "$HOST:$B/out/" "$HERE/out/"
$ADB shell mkdir -p $DEV
if [ "${1:-all}" = vkinfo ]; then
  $ADB push -q "$HERE/out/vkinfo" $DEV/ && $ADB shell $DEV/vkinfo
  exit 0
fi
$ADB push -q "$HERE/out/phonon_android" $DEV/
$ADB push -q "$HERE"/out/*.spv $DEV/
