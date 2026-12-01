# phonon_ios on iPhone 17 Pro: end-to-end receipts

Date: 2026-11-30. Device: iPhone 17 Pro (iPhone18,1), Apple A19 Pro GPU, iOS 27.2.1, plugged in over USB.
App: `sh.phonon.ios.v6engine` with `com.apple.developer.kernel.increased-memory-limit`. At launch it reported 6,137 MiB
from `os_proc_available_memory`, recommendedMaxWorkingSet 8,192 MiB and maxBufferLength 6,144 MiB.
Model: Phonon v6 E=80 Q4_g64, repacked by `pack_experts`: dense decoder 956 MB, plus 1,920 experts at 4,489,216 B
each (8.62 GB), audio tower 635 MB and projector 40 MB. The stack is pure Objective-C++17 and Metal compiled at
runtime from the `.txt` resources (no Python, MLX, PyTorch or Triton).

Raw receipts (one JSON object per run, including the token ids) are in `receipts/`. Memory figures are MiB
(bytes / 1,048,576), the same unit as the 6,140 jetsam figure.

## Parity

All 96 iPhone runs pass. That covers 2 clips × (AR + spec with the Parakeet draft) × 4 iterations × 4 pager
configs, plus 32 I/O-sweep runs. Every clip produced exactly one token-id sequence across AR, speculative,
every iteration and every config (`same_ids` 1 throughout). Both texts are word-for-word identical to the Mac
`phonon_metal` resident engine (M4 Max, EXACT=True there too):

- bar_1796049547055_9204 (1.70 s): "Testing, testing, can you hear me?"
- bar_1795984283463_11676 (7.90 s): "Right, but why is it taking so long to transcribe? Didn't we optimize it for performance or did we not do that yet?"

Drafts are the Parakeet `raw_transcript` from each clip's corpus metadata. On the 1.70 s clip spec accepts 8 of 9
tokens in 1 verify pass; on the 7.90 s clip it accepts 27 of 30 in 3 passes.

## Best config: 1,000 slots, LFU eviction

Warm medians of 3 runs (after 1 cold run), 4,281 MiB expert cache (52% of all experts):

| 1.70 s clip | AR | spec |
|---|---|---|
| total ms | 810 | 442 |
| enc ms | 33 | 35 |
| prefill ms | 273 | 282 |
| dec ms | 502 | 126 |
| step ms | 55.8 | 125.6 |
| tok/s | 17.9 | 71.7 |
| hit % | 100 | 100 |
| pread ms | 0 | 0 |

| 7.90 s clip | AR | spec |
|---|---|---|
| total ms | 4,063 | 2,638 |
| enc ms | 91 | 116 |
| prefill ms | 1,641 | 1,656 |
| dec ms | 2,343 | 863 |
| step ms | 78.1 | 287.6 |
| tok/s | 12.8 | 34.8 |
| hit % | 93.8 | 91.1 |
| pread ms | 1,206 | 1,048 |

Warm spread across the 3 runs of total ms: 7.90 s AR 3,910 to 4,198; 7.90 s spec 2,613 to 2,643; 1.70 s AR 807 to
816; 1.70 s spec 434 to 446. Step ms is per decode pass (spec passes verify up to 17 rows). tok/s is new tokens
over decode ms.

Memory (from `TASK_VM_INFO`): the `ledger_phys_footprint_peak` for the whole process was 5,180.6 MiB, which is
under the 5,200 target and 5.43 GB in decimal units. The lowest `os_proc_available_memory` was 1,209 MiB, so at
least that much headroom to jetsam remained the whole time. There were no jetsam kills or crashes.

Cold first request (empty cache, 1.70 s clip AR): 4,412 ms total. That breaks down as 177 ms enc, 3,538 ms prefill
and 697 ms decode, with a 73.1% hit rate and 1,126 misses read in 2,793 ms at 1.81 GB/s; the worst single visit
stalled 128.6 ms. Model load (mmap + shaders + cache allocation) took 0.08 s with a warm shader cache and 1.16 s
on the very first launch.

## Pager configs compared (7.90 s clip, warm median total ms)

| config | AR | spec | peak MiB |
|---|---|---|---|
| 660 LRU | 7,721 | 7,403 | 3,479 |
| 660 LFU | 6,181 | 4,374 | 3,725 |
| 1000 LRU | 4,916 | 3,947 | 5,181 |
| 1000 LFU | 4,063 | 2,638 | 5,181 |

| config | AR hit % | spec hit % |
|---|---|---|
| 660 LRU | 79.1 | 56.7 |
| 660 LFU | 84.0 | 76.3 |
| 1000 LRU | 88.7 | 79.6 |
| 1000 LFU | 93.8 | 91.1 |

At 1,000 slots the 1.70 s clip runs at 100% hits when warm under either policy (AR about 803 to 810 ms, spec about
428 to 442 ms). At 660 slots it takes 1,855 ms AR and 1,457 ms spec under LRU, and 1,271 ms and 866 ms under LFU.
The 660 LFU peak being 246 MiB above 660 LRU was measured but not explained; the same 3,724 figure showed up in
the page-cache I/O run.

## Storage read rate

Uncached `pread` (F_NOCACHE, page-aligned 4.49 MB blocks, all misses of a visit in flight via `dispatch_apply`)
holds at 1.72 to 1.82 GB/s. Splitting each expert into 1, 4 or 8 parallel reads changes nothing
(`receipts/iphone_io_split*`: 1.72, 1.72, 1.73 GB/s). With the page cache enabled, re-read experts come back at
14.8 GB/s; that's where the earlier bench's 16 GB/s came from. Cold expert reads cost about 2.6 ms each, and with
the GPU at about 0.9 to 1.5 s per request, misses are the whole gap to the Mac.

## Mac reference (M4 Max, resident weights, warm median of 3)

| clip, mode | total ms | dec ms | step ms |
|---|---|---|---|
| 1.70 s AR | 301 | 189 | 21.0 |
| 1.70 s spec | 146 | 36 | 35.6 |
| 7.90 s AR | 867 | 667 | 22.2 |
| 7.90 s spec | 338 | 139 | 46.3 |

## How the pager works

- `metal/pager.{hpp,mm}`: `ExpertPager` allocates N slots of 4,489,216 B in Metal shared buffers (128 slots
  per buffer) and keeps a table of each slot's GPU address (bound at buffer 7). LRU or LFU eviction never evicts a
  slot the current visit uses.
- `metal/decoder.mm`: with `pager_slots > 0` the decoder loads `dense_e80_q4_g64.safetensors` and, after each
  visit's `route` kernel, calls `Enc::sync()` (commit and wait). The host reads the routed expert counts from
  shared memory, preads the misses straight into their slots (unified memory, no staging copy) and writes
  `I[I_SLOT + e]`. Encoding then continues in a new command buffer. That's 48 syncs per forward.
- `moe_qmm` gains one branch: when `paged`, the base pointer is `Tab[I[I_SLOT + e]].p` instead of the weight buffer.
  The arithmetic is unchanged, so output is bit-identical. With paging off (the default), the Mac engine is unchanged:
  same transcripts, EXACT=True.
- Mac: `phonon_metal --model <paged dir> --pager 1000 --pager-policy lfu` runs the same path on the Mac.

## Reproduce

```sh
cd ~/dev/phonon/engine/v6/ios
./run_ios.sh pack      # Mac: write the paged bundle next to the source model (about 25 s)
./run_ios.sh build     # xcodegen + xcodebuild, 0 warnings
./run_ios.sh install
./run_ios.sh push      # about 10.2 GB into the app's Documents, 4 min 31 s over USB
./run_ios.sh run 1000 lfu   # about 40 to 60 s; receipts land in build/results/
./run_ios.sh clean     # uninstall (removes the container and its model data)
```

iOS 27 traps apps that don't adopt the UIScene lifecycle, so the runner uses a scene delegate (`app_main.mm`).
The phone must be unlocked during `run`.

## Next levers (not done)

1. Prefetch: the core layers run 3 passes per token, so preloading the next visit's likely experts (the previous
   pass's routing at the same layer) while the GPU runs attention would hide part of the 1.0 to 1.2 s of reads.
2. Prefill dominates the 7.90 s clip (1.6 s for 103 audio rows touching most experts). Expert-major prefill
   (load each expert once, run all its rows) is the structural fix.
3. Release the audio tower after encode, or pin hot experts from an offline routing histogram, to free room
   for more slots.

## Cleanup

`sh.phonon.ios.v6engine` was uninstalled after these receipts were pulled and verified, which removed its
~10.2 GB container. Afterwards `devicectl device info apps` listed only `sh.phonon.ios` (never touched) and
`sh.phonon.kbench` (not part of this task) among the phonon bundle IDs.
