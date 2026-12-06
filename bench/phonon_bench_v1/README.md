# PhononBench v1 Evaluation Harness

Transparent, reproducible evaluation harness for Phonon (Parakeet + Light v2c, Frontier v7) and external dictation baselines across `easy`, `medium`, and `hard` tiers and Phonon's three configuration presets.

## Tiers & Manifest Integrity

Every benchmark manifest is a JSONL of `BenchClip` entries (`raw_clips.jsonl` plus optional grafted `session_context`):

- **Tiers**: `easy`, `medium`, `hard`.
- **Duration buckets**: `<=10s`, `10-20s`, `20-35s`, `>35s`.
- **Frozen SHA-256 verification**: `schema.write_manifest_checksum()` writes `<manifest>.sha256`, and `--verify-checksum` / `--expected-sha256` fails fast on any byte drift.
- **Zero-TTS & zero-leak assertions**: `schema.validate_clips()` rejects any clip carrying TTS markers (`provenance.is_tts`, `tts_engine`, TTS source names), training-split overlap (`train_overlap`, `in_train_split`, `split=train*`, `leak_audit_passed=False`), or personal/PII data. Nonspeech clips must have empty `intended_text`; speech clips must have non-empty `intended_text`.

## Configuration Matrix

| Config | Writing Mode | Screen / Cursor | Vocabulary |
|---|---|---|---|
| `C0_cold` | `minimal` | None | None |
| `C1_routed` | App-category routed | None | None |
| `C2_context` | `minimal` or `routed` (`--c2-mode`) | Full `On screen` + `Before cursor` | Shuffled `vocab_positive + vocab_distractors` |

App-category routing in `C1_routed` (and `C2_context --c2-mode routed`):

- `personal_messaging` / `chat` -> `casual`
- `email` / `work_chat` -> `formal`
- `code` / `ai_prompt` -> `prompt`
- `docs_notes` / `long_form` / `technical` / `medical` / `other` -> `minimal`

Prompt builders maintain exact parity with:

- Light v2c: `sidecar/refiner_prompt.py` (`system_prompt`, `user_turn`, `join_rule`, 350-word screen cap, 40-word before-cursor cap).
- Frontier v7: `/scratch/phonon_frontier/train/prompts.py` (`build_sys_prompt_v7`).

Under `C2_context`, `vocab_positive + vocab_distractors` are canonically deduplicated and shuffled using a SHA-256 seed derived solely from `clip.id`, so list position never leaks whether a term is positive or a distractor.

## Metrics Suite

### Deterministic Zero-Cost Metrics (`metrics.py`)

- `intended_wer_pct`: pooled case- and punctuation-sensitive WER vs `intended_text` (speech clips).
- `intended_cer_pct`: pooled case- and punctuation-sensitive CER vs `intended_text` (speech clips).
- `no_punct_wer_pct`: pooled normalized lowercase punctuation-stripped WER (speech clips).
- `entity_cs_recall_pct`: exact case-sensitive recall of `vocab_positive` terms that appear in `intended_text`.
- `distractor_false_insert_pct`: percentage of clips carrying absent `vocab_distractors` where any absent distractor was falsely hallucinated in the prediction.
- `cursor_join_casing_acc_pct`: first-word casing accuracy when `before_cursor` and `expected_join_case` (`lower` or `upper`) are present, honoring `sidecar/refiner_prompt.py` exceptions (`I`/`I'm`, acronyms/inner-caps like `API`/`GitHub`, proper nouns in `intended_text`/`vocab_positive`).
- `nonspeech_empty_pct`: percentage of `is_nonspeech` clips outputting empty trimmed text `""`.
- `filler_leak_pct`: percentage of speech clips leaking `um`/`uh`/`er`/`ah` absent from `intended_text`.
- `truncation_drop_pct`: percentage of speech clips with normalized word ratio `< 0.72` vs `intended_text`.

All metrics are broken down by `overall`, `tier`, `domain`, `duration_bucket`, and `phenomena_tags`. Paired significance testing uses `compare_runs(base, cand)` (paired bootstrap CIs and two-sided p-values).

### Cached AMEND Judging (`amend_scorer.py`)

- Official `VoiceArenaAI/AMEND` (`amend-va==0.2.2`), defaulting to `anthropic/claude-opus-5.5`, `effort=max`, `workers=16`, `mode=sync`, `retries=3`.
- Persistent content-addressed JSONL cache keyed by `(clip_id, sha256(pred), model, effort)` under `--amend-cache-dir` so iterative hill-climbing never re-pays for identical predictions.
- `is_nonspeech` clips bypass the judge completely and score deterministically (`0` edits when empty, `len(pred.strip())` edits when non-empty).
- Logs exact `judge_calls`, `cache_hits`, `nonspeech_skipped`, and `fail` counts (`--strict-amend-fail-zero` enforces `fail=0`).

## Zero-Benchmaxxing Discipline

1. Freeze the manifest SHA-256 before running any candidate and always pass `--verify-checksum`.
2. Never tune prompts, vocab lists, or thresholds on individual clips; evaluate across the full `C0_cold` / `C1_routed` / `C2_context` matrix.
3. Inspect `distractor_false_insert_pct`, `nonspeech_empty_pct`, and the top-10 worst raw failures per tier alongside WER/AMEND on every run.
4. Keep `fail=0` on every reported AMEND number.

## CLI Usage

Build exact inference request JSONLs (with 25s pause chunking metadata):

```bash
PYTHONPATH=. uv run --with jiwer \
  python -m bench.phonon_bench_v1.runner \
  --manifest bench/phonon_bench_v1/data/manifest.jsonl \
  --verify-checksum \
  --config C2_context --c2-mode minimal \
  --build-requests --chunk-s 25 \
  --out-dir bench/phonon_bench_v1/runs/c2_requests
```

Score pre-decoded predictions and compare against a baseline with paired bootstrap deltas:

```bash
PYTHONPATH=. uv run --with jiwer \
  python -m bench.phonon_bench_v1.runner \
  --manifest bench/phonon_bench_v1/data/manifest.jsonl \
  --verify-checksum \
  --config C2_context \
  --label frontier_v7_c2 \
  --preds-jsonl runs/frontier_v7_c2/preds.jsonl \
  --baseline-label light_v2c_c2 \
  --baseline-preds-jsonl runs/light_v2c_c2/preds.jsonl \
  --out-dir runs/frontier_v7_c2/eval
```

Add cached AMEND judging on the deterministic 120-clip stratified subset (or `all`):

```bash
PYTHONPATH=. uv run --with jiwer --with amend-va==0.2.2 \
  python -m bench.phonon_bench_v1.runner \
  --manifest bench/phonon_bench_v1/data/manifest.jsonl \
  --config C2_context \
  --preds-jsonl runs/frontier_v7_c2/preds.jsonl \
  --run-amend --amend-subset stratified_120 --strict-amend-fail-zero \
  --amend-cache-dir bench/phonon_bench_v1/.amend_cache \
  --out-dir runs/frontier_v7_c2/eval
```

Run the unit test suite:

```bash
PYTHONPATH=. uv run --with pytest --with jiwer \
  pytest bench/phonon_bench_v1/test_harness.py
```
