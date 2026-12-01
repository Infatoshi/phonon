"""Dev tooling only: bytes of decoder weights grouped by role, from the safetensors header (no tensor data read).
Prints per-group totals so the decode-step DRAM floor can be computed for a given topk.
  python3 ref/step_bytes.py MODEL_DIR
"""
import collections
import json
import re
import struct
import sys

p = sys.argv[1] + "/decoder_e80_q4_g64.safetensors"
f = open(p, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
hdr.pop("__metadata__", None)
grp = collections.Counter()
cnt = collections.Counter()
for k, v in hdr.items():
    b = v["data_offsets"][1] - v["data_offsets"][0]
    key = re.sub(r"\d+", "#", k)
    grp[key] += b
    cnt[key] += 1
for k, b in sorted(grp.items(), key=lambda x: -x[1])[:40]:
    print(f"{b / 1e6:10.1f} MB  x{cnt[k]:4d}  {k}")
print("total", sum(grp.values()) / 1e9, "GB")
