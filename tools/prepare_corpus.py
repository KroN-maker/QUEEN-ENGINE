#!/usr/bin/env python3
"""Prepare a small, auditable UTF-8 text corpus for QUEEN experiments.

This tool is intentionally conservative: it removes blank lines and exact
duplicate lines (after whitespace/case normalization), but never rewrites the
retained text. It is not a semantic deduplicator or a data-license checker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_for_dedup(line: str) -> str:
    return " ".join(line.split()).casefold()


def prepare(source: Path, output: Path, manifest: Path) -> dict[str, object]:
    raw = source.read_bytes()
    if b"\x00" in raw:
        raise ValueError("input contains NUL bytes; expected plain UTF-8 text")
    text = raw.decode("utf-8", errors="strict")

    kept: list[str] = []
    seen: set[str] = set()
    duplicates = 0
    blank = 0
    for line in text.splitlines():
        key = normalize_for_dedup(line)
        if not key:
            blank += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(line.rstrip())

    if not kept:
        raise ValueError("no non-empty text lines remain after cleaning")

    cleaned = ("\n".join(kept) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(cleaned)

    report: dict[str, object] = {
        "format": "QUEEN_CORPUS_MANIFEST_V1",
        "source_name": source.name,
        "source_sha256": sha256(raw),
        "output_name": output.name,
        "output_sha256": sha256(cleaned),
        "encoding": "UTF-8",
        "source_bytes": len(raw),
        "output_bytes": len(cleaned),
        "source_lines": len(text.splitlines()),
        "retained_lines": len(kept),
        "removed_blank_lines": blank,
        "removed_duplicate_lines": duplicates,
        "deduplication": "exact after whitespace collapse and Unicode casefold",
        "license_reviewed": False,
    }
    manifest.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="source UTF-8 text file")
    parser.add_argument("output", type=Path, help="cleaned UTF-8 output file")
    parser.add_argument("manifest", type=Path, help="JSON provenance manifest")
    args = parser.parse_args()
    try:
        report = prepare(args.input, args.output, args.manifest)
    except (OSError, UnicodeError, ValueError) as error:
        print(f"QUEEN corpus preparation failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
