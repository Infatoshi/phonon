"""Schema, validation, frozen manifest checksums, and provenance guards for PhononBench v1."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

Tier = Literal["easy", "medium", "hard"]
VALID_TIERS: frozenset[str] = frozenset({"easy", "medium", "hard"})
VALID_JOIN_CASES: frozenset[str] = frozenset({"", "lower", "upper", "either", "any"})

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_FORBIDDEN_TTS_TOKENS: tuple[str, ...] = (
    "tts",
    "kokoro",
    "elevenlabs",
    "openai_tts",
    "macos_say",
    "apple_say",
    "piper",
    "xtts",
    "cartesia",
    "azure_tts",
    "google_tts",
    "polly",
    "bark_tts",
    "synth_speech",
    "synthetic_speech",
)

_FORBIDDEN_TRAIN_SPLITS: frozenset[str] = frozenset(
    {
        "train",
        "training",
        "train_clean",
        "train_other",
        "train-clean-100",
        "train-clean-360",
        "train-other-500",
        "sft",
        "rl_train",
    }
)


class SchemaValidationError(ValueError):
    """Raised when a benchmark clip or manifest violates schema or provenance invariants."""


class ManifestChecksumError(ValueError):
    """Raised when a frozen benchmark manifest fails SHA-256 verification."""


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise SchemaValidationError(f"expected string, got {type(value).__name__}: {value!r}")
    return value


def _as_str_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SchemaValidationError(f"{field_name} must be a list[str]")
    return list(value)


@dataclass
class SessionContext:
    """Grafted realistic workspace/session context attached to a PhononBench v1 clip."""

    app_category: str = ""
    app_name: str = ""
    window_title: str = ""
    on_screen: str = ""
    before_cursor: str = ""
    expected_join_case: str = ""
    vocab_positive: list[str] = field(default_factory=list)
    vocab_distractors: list[str] = field(default_factory=list)
    repo_files: list[str] = field(default_factory=list)
    variable_names: list[str] = field(default_factory=list)
    daytona_env_id: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SessionContext":
        if not isinstance(data, Mapping):
            raise SchemaValidationError(
                f"session_context must be a mapping, got {type(data).__name__}"
            )
        expected_join_case = _as_str(data.get("expected_join_case"), "").strip().lower()
        if expected_join_case not in VALID_JOIN_CASES:
            raise SchemaValidationError(
                f"invalid expected_join_case={expected_join_case!r}; expected one of {sorted(VALID_JOIN_CASES)}"
            )
        return cls(
            app_category=_as_str(data.get("app_category"), "").strip(),
            app_name=_as_str(data.get("app_name"), ""),
            window_title=_as_str(data.get("window_title"), ""),
            on_screen=_as_str(data.get("on_screen"), ""),
            before_cursor=_as_str(data.get("before_cursor"), ""),
            expected_join_case=expected_join_case,
            vocab_positive=_as_str_list(data.get("vocab_positive"), "vocab_positive"),
            vocab_distractors=_as_str_list(data.get("vocab_distractors"), "vocab_distractors"),
            repo_files=_as_str_list(data.get("repo_files"), "repo_files"),
            variable_names=_as_str_list(data.get("variable_names"), "variable_names"),
            daytona_env_id=_as_str(data.get("daytona_env_id") or data.get("env_id"), ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchClip:
    """Single audio clip entry in PhononBench v1 (raw_clips.jsonl + optional session_context)."""

    id: str
    tier: Tier
    domain: str
    source: str
    source_id: str
    wav_path: str
    wav_sha256: str
    duration_s: float
    spoken_text: str
    intended_text: str
    is_nonspeech: bool
    phenomena_tags: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    session_context: SessionContext | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BenchClip":
        if not isinstance(data, Mapping):
            raise SchemaValidationError(f"clip entry must be a mapping, got {type(data).__name__}")
        required = (
            "id",
            "tier",
            "domain",
            "source",
            "source_id",
            "wav_path",
            "wav_sha256",
            "duration_s",
            "spoken_text",
            "intended_text",
            "is_nonspeech",
            "phenomena_tags",
            "provenance",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise SchemaValidationError(f"clip missing required fields: {missing}")

        tier_raw = _as_str(data["tier"]).strip().lower()
        if tier_raw not in VALID_TIERS:
            raise SchemaValidationError(
                f"clip {data.get('id')!r}: invalid tier {tier_raw!r}; expected easy|medium|hard"
            )

        dur_raw = data["duration_s"]
        if isinstance(dur_raw, bool) or not isinstance(dur_raw, (int, float)):
            raise SchemaValidationError(
                f"clip {data.get('id')!r}: duration_s must be numeric, got {type(dur_raw).__name__}"
            )
        duration_s = float(dur_raw)

        is_nonspeech = data["is_nonspeech"]
        if not isinstance(is_nonspeech, bool):
            raise SchemaValidationError(
                f"clip {data.get('id')!r}: is_nonspeech must be bool, got {type(is_nonspeech).__name__}"
            )

        prov = data["provenance"]
        if not isinstance(prov, Mapping):
            raise SchemaValidationError(
                f"clip {data.get('id')!r}: provenance must be a dict, got {type(prov).__name__}"
            )

        ctx_raw = data.get("session_context")
        ctx = SessionContext.from_dict(ctx_raw) if ctx_raw is not None else None

        return cls(
            id=_as_str(data["id"]).strip(),
            tier=tier_raw,  # type: ignore[arg-type]
            domain=_as_str(data["domain"]).strip(),
            source=_as_str(data["source"]).strip(),
            source_id=_as_str(data["source_id"]).strip(),
            wav_path=_as_str(data["wav_path"]).strip(),
            wav_sha256=_as_str(data["wav_sha256"]).strip().lower(),
            duration_s=duration_s,
            spoken_text=_as_str(data["spoken_text"]),
            intended_text=_as_str(data["intended_text"]),
            is_nonspeech=is_nonspeech,
            phenomena_tags=_as_str_list(data["phenomena_tags"], "phenomena_tags"),
            provenance=dict(prov),
            session_context=ctx,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "tier": self.tier,
            "domain": self.domain,
            "source": self.source,
            "source_id": self.source_id,
            "wav_path": self.wav_path,
            "wav_sha256": self.wav_sha256,
            "duration_s": self.duration_s,
            "spoken_text": self.spoken_text,
            "intended_text": self.intended_text,
            "is_nonspeech": self.is_nonspeech,
            "phenomena_tags": list(self.phenomena_tags),
            "provenance": dict(self.provenance),
        }
        if self.session_context is not None:
            out["session_context"] = self.session_context.to_dict()
        return out


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_checksum_file(checksum_path: Path) -> str:
    raw = checksum_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ManifestChecksumError(f"empty checksum file: {checksum_path}")
    if raw.startswith("{"):
        parsed = json.loads(raw)
        digest = parsed.get("sha256") or parsed.get("manifest_sha256")
        if not isinstance(digest, str) or not _SHA256_RE.match(digest.strip()):
            raise ManifestChecksumError(f"invalid JSON checksum file: {checksum_path}")
        return digest.strip().lower()
    token = raw.splitlines()[0].strip().split()[0]
    if not _SHA256_RE.match(token):
        raise ManifestChecksumError(f"invalid SHA-256 digest {token!r} in {checksum_path}")
    return token.lower()


def write_manifest_checksum(manifest_path: str | Path, checksum_path: str | Path | None = None) -> str:
    """Compute and persist a frozen SHA-256 checksum sidecar for a manifest."""
    mpath = Path(manifest_path)
    cpath = Path(checksum_path) if checksum_path is not None else Path(f"{mpath}.sha256")
    digest = compute_file_sha256(mpath)
    cpath.write_text(f"{digest}  {mpath.name}\n", encoding="utf-8")
    return digest


def verify_manifest_checksum(
    manifest_path: str | Path,
    *,
    expected_sha256: str | None = None,
    checksum_path: str | Path | None = None,
) -> str:
    """Verify frozen manifest SHA-256 against an explicit digest or sidecar file."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise ManifestChecksumError(f"manifest file does not exist: {mpath}")
    actual = compute_file_sha256(mpath)

    expected: str | None = None
    if expected_sha256 is not None:
        cleaned = expected_sha256.strip().lower()
        if not _SHA256_RE.match(cleaned):
            raise ManifestChecksumError(f"invalid expected_sha256: {expected_sha256!r}")
        expected = cleaned
    else:
        cpath = Path(checksum_path) if checksum_path is not None else Path(f"{mpath}.sha256")
        if not cpath.is_file():
            raise ManifestChecksumError(
                f"checksum verification requested but checksum file not found: {cpath}"
            )
        expected = _parse_checksum_file(cpath)

    if actual != expected:
        raise ManifestChecksumError(
            f"manifest SHA-256 mismatch for {mpath}: expected {expected}, got {actual}"
        )
    return actual


def _has_tts_marker(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in _FORBIDDEN_TTS_TOKENS)


def assert_zero_tts_and_zero_leak(
    clip: BenchClip,
    *,
    forbidden_ids: set[str] | frozenset[str] | None = None,
    forbidden_wav_sha256s: set[str] | frozenset[str] | None = None,
) -> None:
    """Enforce PhononBench v1 zero-TTS and zero-train-leakage provenance invariants."""
    prov = clip.provenance

    # Zero-TTS assertions (human speech only; nonspeech may be real environmental/noise or silence).
    if prov.get("is_tts") is True or prov.get("tts") is True:
        raise SchemaValidationError(f"clip {clip.id!r}: TTS audio forbidden (provenance.is_tts/tts=True)")
    if prov.get("tts_engine"):
        raise SchemaValidationError(
            f"clip {clip.id!r}: TTS audio forbidden (provenance.tts_engine={prov.get('tts_engine')!r})"
        )
    if not clip.is_nonspeech and (prov.get("synthetic_audio") is True or prov.get("real_human") is False):
        raise SchemaValidationError(
            f"clip {clip.id!r}: non-human/synthetic speech forbidden in provenance"
        )
    audio_origin = str(prov.get("audio_origin", "")).strip().lower()
    if audio_origin in {"tts", "synthetic_tts", "synthetic_speech"}:
        raise SchemaValidationError(
            f"clip {clip.id!r}: forbidden audio_origin={audio_origin!r}"
        )
    if _has_tts_marker(clip.source) or _has_tts_marker(clip.source_id):
        raise SchemaValidationError(
            f"clip {clip.id!r}: TTS source marker detected in source={clip.source!r} source_id={clip.source_id!r}"
        )

    # Zero-leak & zero-personal-data assertions.
    if prov.get("train_overlap") is True or prov.get("in_train_split") is True:
        raise SchemaValidationError(f"clip {clip.id!r}: training-set overlap detected in provenance")
    if prov.get("leak_audit_passed") is False:
        raise SchemaValidationError(f"clip {clip.id!r}: provenance.leak_audit_passed is False")
    split = str(prov.get("split", "")).strip().lower()
    if split in _FORBIDDEN_TRAIN_SPLITS:
        raise SchemaValidationError(
            f"clip {clip.id!r}: training split {split!r} is forbidden in benchmark manifest"
        )
    if prov.get("personal_data") is True or prov.get("personal") is True or prov.get("contains_pii") is True:
        raise SchemaValidationError(f"clip {clip.id!r}: personal/PII data forbidden in benchmark")

    if forbidden_ids and (clip.id in forbidden_ids or clip.source_id in forbidden_ids):
        raise SchemaValidationError(f"clip {clip.id!r}: id/source_id matches forbidden training set")
    if forbidden_wav_sha256s and clip.wav_sha256 in forbidden_wav_sha256s:
        raise SchemaValidationError(
            f"clip {clip.id!r}: wav_sha256 {clip.wav_sha256} matches forbidden training audio"
        )


def validate_clip(
    clip: BenchClip,
    *,
    verify_wav_file: bool = False,
    strict_provenance: bool = True,
    forbidden_ids: set[str] | frozenset[str] | None = None,
    forbidden_wav_sha256s: set[str] | frozenset[str] | None = None,
) -> None:
    """Validate a single BenchClip."""
    if not clip.id:
        raise SchemaValidationError("clip.id must be non-empty")
    if clip.tier not in VALID_TIERS:
        raise SchemaValidationError(f"clip {clip.id!r}: invalid tier {clip.tier!r}")
    if not clip.domain:
        raise SchemaValidationError(f"clip {clip.id!r}: domain must be non-empty")
    if not clip.source:
        raise SchemaValidationError(f"clip {clip.id!r}: source must be non-empty")
    if not clip.source_id:
        raise SchemaValidationError(f"clip {clip.id!r}: source_id must be non-empty")
    if not clip.wav_path:
        raise SchemaValidationError(f"clip {clip.id!r}: wav_path must be non-empty")
    if not _SHA256_RE.match(clip.wav_sha256):
        raise SchemaValidationError(
            f"clip {clip.id!r}: wav_sha256 must be a 64-char hex digest, got {clip.wav_sha256!r}"
        )
    if not math.isfinite(clip.duration_s) or clip.duration_s <= 0.0:
        raise SchemaValidationError(
            f"clip {clip.id!r}: duration_s must be finite and > 0, got {clip.duration_s!r}"
        )
    if clip.is_nonspeech:
        if clip.intended_text.strip() != "":
            raise SchemaValidationError(
                f"clip {clip.id!r}: nonspeech clip must have empty intended_text, got {clip.intended_text!r}"
            )
    else:
        if clip.intended_text.strip() == "":
            raise SchemaValidationError(f"clip {clip.id!r}: speech clip must have non-empty intended_text")

    if clip.session_context is not None:
        if clip.session_context.expected_join_case not in VALID_JOIN_CASES:
            raise SchemaValidationError(
                f"clip {clip.id!r}: invalid expected_join_case {clip.session_context.expected_join_case!r}"
            )

    if strict_provenance:
        assert_zero_tts_and_zero_leak(
            clip,
            forbidden_ids=forbidden_ids,
            forbidden_wav_sha256s=forbidden_wav_sha256s,
        )

    if verify_wav_file:
        wpath = Path(clip.wav_path)
        if not wpath.is_file():
            raise SchemaValidationError(f"clip {clip.id!r}: wav_path does not exist: {wpath}")
        actual = compute_file_sha256(wpath)
        if actual != clip.wav_sha256.lower():
            raise SchemaValidationError(
                f"clip {clip.id!r}: wav SHA-256 mismatch: expected {clip.wav_sha256}, got {actual}"
            )


def validate_clips(
    clips: Sequence[BenchClip],
    *,
    verify_wav_files: bool = False,
    strict_provenance: bool = True,
    forbidden_ids: set[str] | frozenset[str] | None = None,
    forbidden_wav_sha256s: set[str] | frozenset[str] | None = None,
) -> None:
    """Validate an entire manifest sequence including unique clip IDs."""
    seen_ids: set[str] = set()
    for clip in clips:
        if clip.id in seen_ids:
            raise SchemaValidationError(f"duplicate clip id in manifest: {clip.id!r}")
        seen_ids.add(clip.id)
        validate_clip(
            clip,
            verify_wav_file=verify_wav_files,
            strict_provenance=strict_provenance,
            forbidden_ids=forbidden_ids,
            forbidden_wav_sha256s=forbidden_wav_sha256s,
        )


def load_manifest(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    checksum_path: str | Path | None = None,
    verify_checksum: bool = False,
    verify_wav_files: bool = False,
    strict_provenance: bool = True,
    forbidden_ids: set[str] | frozenset[str] | None = None,
    forbidden_wav_sha256s: set[str] | frozenset[str] | None = None,
) -> list[BenchClip]:
    """Load and validate a PhononBench v1 JSONL manifest."""
    mpath = Path(path)
    if verify_checksum or expected_sha256 is not None or checksum_path is not None:
        verify_manifest_checksum(
            mpath,
            expected_sha256=expected_sha256,
            checksum_path=checksum_path,
        )

    clips: list[BenchClip] = []
    with mpath.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(f"{mpath}:{lineno}: invalid JSON: {exc}") from exc
            try:
                clips.append(BenchClip.from_dict(obj))
            except SchemaValidationError as exc:
                raise SchemaValidationError(f"{mpath}:{lineno}: {exc}") from exc

    validate_clips(
        clips,
        verify_wav_files=verify_wav_files,
        strict_provenance=strict_provenance,
        forbidden_ids=forbidden_ids,
        forbidden_wav_sha256s=forbidden_wav_sha256s,
    )
    return clips


def save_manifest(clips: Iterable[BenchClip], path: str | Path) -> Path:
    """Write BenchClip items to a JSONL manifest file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for clip in clips:
            fh.write(json.dumps(clip.to_dict(), ensure_ascii=False) + "\n")
    return out_path
