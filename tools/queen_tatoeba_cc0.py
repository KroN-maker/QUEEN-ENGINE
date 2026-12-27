#!/usr/bin/env python3
"""Download-free parser for the official Tatoeba CC0 export archive.

The workflow downloads the archive from downloads.tatoeba.org. This script
extracts only English (eng) and Russian (rus) sentence rows and writes plain
UTF-8 paragraph files plus an auditable CC0 source manifest.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from pathlib import Path

SOURCE_URL = "https://downloads.tatoeba.org/exports/sentences_CC0.tar.bz2"
LICENSE = "CC0-1.0"
LANGUAGES = {"eng": "english", "rus": "russian"}


def clean_sentence(value: str) -> str:
    value = unicodedata.normalize("NFC", value).strip()
    value = re.sub(r"[\t\r\n ]+", " ", value)
    if not value:
        return ""
    if any(unicodedata.category(ch) == "Cc" for ch in value):
        return ""
    if len(value.encode("utf-8")) > 16_384:
        return ""
    return value


def extract(archive_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        code: (output_dir / f"{name}.txt").open("w", encoding="utf-8", newline="\n")
        for code, name in LANGUAGES.items()
    }
    seen = {code: set() for code in LANGUAGES}
    counts = {code: 0 for code in LANGUAGES}
    duplicates = {code: 0 for code in LANGUAGES}
    member_name = None
    try:
        with tarfile.open(archive_path, mode="r:bz2") as archive:
            members = [m for m in archive.getmembers()
                       if m.isfile() and Path(m.name).name == "sentences_CC0.csv"]
            if len(members) != 1:
                raise RuntimeError(
                    "Expected exactly one sentences_CC0.csv inside the official archive"
                )
            member = members[0]
            member_name = member.name
            raw = archive.extractfile(member)
            if raw is None:
                raise RuntimeError("Could not read sentences_CC0.csv from archive")
            text_stream = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")
            reader = csv.reader(text_stream, delimiter="\t", quotechar='"')
            for row_number, row in enumerate(reader, 1):
                if len(row) < 3:
                    raise RuntimeError(f"Malformed Tatoeba TSV row {row_number}: expected 3 columns")
                sentence_id, language, text = row[0], row[1], "\t".join(row[2:])
                if language not in LANGUAGES:
                    continue
                sentence = clean_sentence(text)
                if not sentence:
                    continue
                digest = hashlib.sha256(sentence.encode("utf-8")).digest()
                if digest in seen[language]:
                    duplicates[language] += 1
                    continue
                seen[language].add(digest)
                outputs[language].write(sentence + "\n\n")
                counts[language] += 1
    finally:
        for stream in outputs.values():
            stream.close()

    if any(counts[code] == 0 for code in LANGUAGES):
        raise RuntimeError(f"Missing language rows in CC0 export: {counts}")

    sources = []
    for code, name in LANGUAGES.items():
        relative = f"{name}.txt"
        sources.append({
            "path": relative,
            "license": LICENSE,
            "attribution": "Tatoeba contributors; CC0 1.0 dedication. Source export: " + SOURCE_URL,
            "source_url": "https://tatoeba.org/en/downloads",
        })
    manifest = {
        "version": 1,
        "validation_fraction": 0.1,
        "split_seed": "queen-tatoeba-cc0-v1",
        "sources": sources,
    }
    (output_dir / "sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "source_url": SOURCE_URL,
        "source_license": LICENSE,
        "archive_member": member_name,
        "languages": {
            code: {
                "language_name": LANGUAGES[code],
                "unique_sentences": counts[code],
                "duplicates_removed": duplicates[code],
                "output_bytes": (output_dir / f"{LANGUAGES[code]}.txt").stat().st_size,
            }
            for code in LANGUAGES
        },
        "note": "Only rows from Tatoeba's sentences_CC0 export were used; no CC BY rows were included.",
    }
    (output_dir / "tatoeba-extraction-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.archive, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
