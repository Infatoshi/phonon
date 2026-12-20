#!/usr/bin/env python3
"""Pin an uploaded Infatoshi/phonon-refiner-1.7b Hugging Face commit across all 4 platforms.

Updates:
- sidecar/model_pins.json (revision + exact byte sizes and sha256s of every file in --model-dir)
- crates/phonon-llm/src/paths.rs
- crates/phonon-win/src/manifest.rs
- ios/App/RefinerModel.swift
- ios/UnitTests/RefinerModelTests.swift
- android/app/src/main/java/ai/phonon/keyboard/Models.kt
- android/app/src/androidTest/java/ai/phonon/keyboard/RefinerBenchTest.kt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPO_ID = "Infatoshi/phonon-refiner-1.7b"
GGUF_NAME = "phonon-refiner-1.7b-Q4_K_S-e4.gguf"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt_rust_int(n: int) -> str:
    s = f"{n:_}"
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="40-hex Hugging Face commit hash")
    parser.add_argument("--model-dir", required=True, help="Local directory uploaded to Hugging Face")
    args = parser.parse_args()

    rev = args.revision.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise SystemExit(f"Invalid 40-hex commit hash: {rev!r}")

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    root = Path(__file__).resolve().parents[1]
    pins_path = root / "sidecar" / "model_pins.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    entry = pins["models"][REPO_ID]
    old_rev = entry["revision"]
    old_gguf_sha = entry["files"][GGUF_NAME]["sha256"]

    new_files: dict[str, dict[str, int | str]] = {}
    for fname in sorted(entry["files"].keys()):
        fpath = model_dir / fname
        if not fpath.is_file():
            raise SystemExit(f"Missing required model file in {model_dir}: {fname}")
        new_files[fname] = {
            "size": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }

    gguf_bytes = int(new_files[GGUF_NAME]["size"])
    gguf_sha = str(new_files[GGUF_NAME]["sha256"])

    entry["revision"] = rev
    entry["files"] = new_files
    pins_path.write_text(json.dumps(pins, indent=1) + "\n", encoding="utf-8")

    targets = [
        root / "crates" / "phonon-llm" / "src" / "paths.rs",
        root / "crates" / "phonon-win" / "src" / "manifest.rs",
        root / "ios" / "App" / "RefinerModel.swift",
        root / "ios" / "UnitTests" / "RefinerModelTests.swift",
        root / "android" / "app" / "src" / "main" / "java" / "ai" / "phonon" / "keyboard" / "Models.kt",
        root
        / "android"
        / "app"
        / "src"
        / "androidTest"
        / "java"
        / "ai"
        / "phonon"
        / "keyboard"
        / "RefinerBenchTest.kt",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        text = text.replace(old_rev, rev)
        text = text.replace(f"phonon-refiner-1.7b-{old_rev[:7]}", f"phonon-refiner-1.7b-{rev[:7]}")
        text = text.replace(f"@{old_rev[:7]}", f"@{rev[:7]}")
        text = text.replace(old_gguf_sha, gguf_sha)
        text = re.sub(r"988_453_\d{3}(L?)", f"{fmt_rust_int(gguf_bytes)}\\1", text)
        path.write_text(text, encoding="utf-8")

    print(f"Pinned {REPO_ID}@{rev} (GGUF {gguf_bytes} B, sha256 {gguf_sha[:12]}...) across 7 files.")


if __name__ == "__main__":
    main()
