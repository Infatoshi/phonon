#!/usr/bin/env bash
# Dev smoke test (not runtime): exercise the live server's endpoints with one Elliot clip.
set -euo pipefail
H=${1:-localhost:8765}
W=/data/phonon/serve/testdata/elliot/bar_1795984283463_11676.wav
D="Right, but why is it taking so long to transcribe? Didn't we optimize it for performance? Or did we not do that yet?"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
echo "--- prewarm"
curl -s -X POST "$H/v1/prewarm" -H 'content-type: application/json' -d '{"vocab":["Phonon","anvil"],"screen":"","mode":"default"}'; echo
printf '{"wav_b64":"%s","vocab":["Phonon","anvil"]}' "$(base64 -w0 "$W")" > "$T/a.json"
echo "--- dictate wav_b64"
curl -s -X POST "$H/v1/dictate" -H 'content-type: application/json' --data-binary @"$T/a.json"; echo
printf '{"wav_b64":"%s","vocab":["Phonon","anvil"],"draft_text":"%s"}' "$(base64 -w0 "$W")" "$D" > "$T/b.json"
echo "--- dictate wav_b64 + draft"
curl -s -X POST "$H/v1/dictate" -H 'content-type: application/json' --data-binary @"$T/b.json"; echo
echo "--- dictate multipart"
curl -s -X POST "$H/v1/dictate" -F "file=@$W" -F "vocab=Phonon,anvil"; echo
echo "--- dictate pcm16_b64"
tail -c +45 "$W" > "$T/raw.pcm"
printf '{"pcm16_b64":"%s","sample_rate":16000}' "$(base64 -w0 "$T/raw.pcm")" > "$T/c.json"
curl -s -X POST "$H/v1/dictate" -H 'content-type: application/json' --data-binary @"$T/c.json"; echo
echo "--- bad request"
curl -s -X POST "$H/v1/dictate" -H 'content-type: application/json' -d '{"mode":"loud"}'; echo
