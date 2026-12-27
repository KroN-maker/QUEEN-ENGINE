#!/usr/bin/env python3
"""Build an auditable, deterministic, document-level QUEEN training corpus.

The input is a JSON source manifest. Every source must declare an approved
license and a path relative to the manifest. Input files are streamed twice:
first for validation/deduplication and then for writing the deterministic split.
Only one bounded document body is held in memory at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterator

FORMAT = "QUEEN_KNOWLEDGE_CORPUS_V1"
APPROVED_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Public-Domain",
}
_ATTRIBUTION_LICENSES = {"CC-BY-4.0", "CC-BY-SA-4.0"}
_ALLOWED_CONTROLS = {"\n", "\r", "\t"}


class PipelineError(ValueError):
    """A source or manifest failed a deliberate corpus-quality check."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _safe_relative_source(root: Path, raw_path: Any) -> tuple[str, Path]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise PipelineError("each source requires a non-empty relative path")
    candidate = Path(raw_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PipelineError(f"source path must be relative and cannot contain '..': {raw_path}")
    resolved = (root / candidate).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise PipelineError(f"source path resolves outside the manifest directory: {raw_path}")
    if not resolved.is_file():
        raise PipelineError(f"source is not a regular file: {raw_path}")
    return candidate.as_posix(), resolved


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = path.resolve(strict=True)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise PipelineError(f"cannot read UTF-8 JSON source manifest: {error}") from error
    if not isinstance(data, dict) or data.get("version") != 1:
        raise PipelineError("manifest must be a JSON object with version: 1")

    fraction = data.get("validation_fraction", 0.1)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 < fraction < 0.5:
        raise PipelineError("validation_fraction must be a number greater than 0 and less than 0.5")
    seed = data.get("split_seed", "queen-knowledge-v1")
    if not isinstance(seed, str) or not seed:
        raise PipelineError("split_seed must be a non-empty string")

    raw_sources = data.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise PipelineError("manifest.sources must be a non-empty array")

    root = manifest_path.parent.resolve()
    sources: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for item in raw_sources:
        if not isinstance(item, dict):
            raise PipelineError("every source entry must be a JSON object")
        relative, resolved = _safe_relative_source(root, item.get("path"))
        if relative in seen_paths:
            raise PipelineError(f"duplicate source path in manifest: {relative}")
        seen_paths.add(relative)

        license_id = item.get("license")
        if not isinstance(license_id, str) or license_id not in APPROVED_LICENSES:
            allowed = ", ".join(sorted(APPROVED_LICENSES))
            raise PipelineError(f"source {relative} has an unapproved or missing license; allowed: {allowed}")
        attribution = item.get("attribution", "")
        source_url = item.get("source_url", "")
        if not isinstance(attribution, str) or not isinstance(source_url, str):
            raise PipelineError(f"source metadata fields must be strings: {relative}")
        if license_id in _ATTRIBUTION_LICENSES and (not attribution.strip() or not source_url.strip()):
            raise PipelineError(f"{license_id} requires non-empty attribution and source_url: {relative}")
        if source_url and not re.match(r"^https://", source_url):
            raise PipelineError(f"source_url must use HTTPS when supplied: {relative}")

        sources.append({
            "path": relative,
            "resolved_path": resolved,
            "license": license_id,
            "attribution": attribution.strip(),
            "source_url": source_url.strip(),
        })

    # Stable ordering independent of the order in which a manifest was edited.
    sources.sort(key=lambda source: source["path"])
    return {
        "validation_fraction": float(fraction),
        "split_seed": seed,
        "manifest_path": str(manifest_path),
        "root": root,
    }, sources


def _iter_documents(path: Path, max_document_bytes: int) -> Iterator[str]:
    """Yield normalized non-empty paragraphs while reading the source linewise."""
    lines: list[str] = []
    current_bytes = 0
    try:
        stream = path.open("rb")
    except OSError:
        raise
    with stream:
        for raw_line in stream:
            try:
                line = raw_line.decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise PipelineError(f"invalid UTF-8 in {path} at byte offset {error.start}") from error
            for character in line:
                if character == "\x00":
                    raise PipelineError(f"NUL byte found in source: {path}")
                if unicodedata.category(character) == "Cc" and character not in _ALLOWED_CONTROLS:
                    raise PipelineError(f"unsupported control character U+{ord(character):04X} in {path}")

            content_line = line.rstrip("\r\n")
            if not content_line.strip():
                if lines:
                    document = unicodedata.normalize("NFC", "\n".join(lines)).strip()
                    encoded_size = len(document.encode("utf-8"))
                    if encoded_size > max_document_bytes:
                        raise PipelineError(f"document exceeds {max_document_bytes} bytes in {path}")
                    if document:
                        yield document
                    lines = []
                    current_bytes = 0
                continue

            lines.append(content_line)
            current_bytes += len(raw_line)
            if current_bytes > max_document_bytes:
                raise PipelineError(f"document exceeds {max_document_bytes} bytes in {path}")

    if lines:
        document = unicodedata.normalize("NFC", "\n".join(lines)).strip()
        encoded_size = len(document.encode("utf-8"))
        if encoded_size > max_document_bytes:
            raise PipelineError(f"document exceeds {max_document_bytes} bytes in {path}")
        if document:
            yield document


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_sha256(path: Path) -> str:
    return _file_sha256(path)


def _document_split(digests: list[str], seed: str, fraction: float) -> set[str]:
    if len(digests) < 2:
        raise PipelineError("at least two unique non-empty documents are required for a document-level split")
    count = max(1, int(round(len(digests) * fraction)))
    count = min(count, len(digests) - 1)
    ranked = sorted(
        digests,
        key=lambda digest: hashlib.sha256((seed + "\0" + digest).encode("utf-8")).digest(),
    )
    return set(ranked[:count])


def prepare(manifest_path: Path, output_dir: Path, max_document_mib: int = 8) -> dict[str, Any]:
    if max_document_mib < 1 or max_document_mib > 128:
        raise PipelineError("max_document_mib must be between 1 and 128")
    config, sources = _load_manifest(manifest_path)
    max_document_bytes = max_document_mib * 1024 * 1024

    source_reports: list[dict[str, Any]] = []
    unique_hashes: list[str] = []
    seen_hashes: set[str] = set()
    duplicate_documents = 0

    # Pass one: validate every source, record provenance, and discover unique docs.
    for source in sources:
        source_path: Path = source["resolved_path"]
        source_hash = _source_sha256(source_path)
        source_doc_count = 0
        source_duplicate_count = 0
        for document in _iter_documents(source_path, max_document_bytes):
            source_doc_count += 1
            document_hash = sha256_bytes(document.encode("utf-8"))
            if document_hash in seen_hashes:
                duplicate_documents += 1
                source_duplicate_count += 1
                continue
            seen_hashes.add(document_hash)
            unique_hashes.append(document_hash)

        source_reports.append({
            "path": source["path"],
            "license": source["license"],
            "attribution": source["attribution"],
            "source_url": source["source_url"],
            "source_sha256": source_hash,
            "source_bytes": source_path.stat().st_size,
            "documents_seen": source_doc_count,
            "duplicate_documents": source_duplicate_count,
        })

    if not unique_hashes:
        raise PipelineError("no non-empty documents were found")
    validation_hashes = _document_split(unique_hashes, config["split_seed"], config["validation_fraction"])

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.txt"
    validation_path = output_dir / "validation.txt"
    report_path = output_dir / "report.json"
    index_path = output_dir / "documents.jsonl"

    output_hashes = {"train": hashlib.sha256(), "validation": hashlib.sha256()}
    output_bytes = {"train": 0, "validation": 0}
    split_counts = {"train": 0, "validation": 0}
    word_counts = {"train": 0, "validation": 0}
    written_hashes: set[str] = set()

    staged_paths: list[tuple[Path, Path]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="queen-corpus-", dir=output_dir) as temporary_dir:
            temp_root = Path(temporary_dir)
            temp_train = temp_root / "train.txt"
            temp_validation = temp_root / "validation.txt"
            temp_index = temp_root / "documents.jsonl"

            with temp_train.open("wb") as train_stream, temp_validation.open("wb") as validation_stream, temp_index.open("w", encoding="utf-8", newline="\n") as index_stream:
                # Pass two: stream retained document bodies into their fixed partitions.
                for source in sources:
                    for document in _iter_documents(source["resolved_path"], max_document_bytes):
                        document_bytes = document.encode("utf-8")
                        digest = sha256_bytes(document_bytes)
                        if digest in written_hashes:
                            continue
                        written_hashes.add(digest)
                        partition = "validation" if digest in validation_hashes else "train"
                        payload = document_bytes + b"\n\n"
                        target = validation_stream if partition == "validation" else train_stream
                        target.write(payload)
                        output_hashes[partition].update(payload)
                        output_bytes[partition] += len(payload)
                        split_counts[partition] += 1
                        word_counts[partition] += len(re.findall(r"\w+", document, flags=re.UNICODE))
                        index_stream.write(json.dumps({
                            "document_sha256": digest,
                            "source": source["path"],
                            "partition": partition,
                            "utf8_bytes": len(document_bytes),
                        }, ensure_ascii=False, sort_keys=True) + "\n")

            if split_counts["train"] == 0 or split_counts["validation"] == 0:
                raise PipelineError("both train and validation partitions must contain at least one document")

            source_fingerprint_payload = json.dumps(source_reports, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            report: dict[str, Any] = {
                "format": FORMAT,
                "manifest_version": 1,
                "split_method": "deterministic document-level SHA-256 ranking",
                "split_seed": config["split_seed"],
                "requested_validation_fraction": config["validation_fraction"],
                "actual_validation_fraction": split_counts["validation"] / len(unique_hashes),
                "deduplication": "exact duplicate documents after UTF-8 validation and Unicode NFC normalization",
                "near_duplicate_detection": False,
                "normalization": "Unicode NFC; paragraph boundaries preserved; line endings normalized to LF",
                "invalid_utf8_policy": "reject source",
                "control_character_policy": "reject controls except tab and line endings",
                "max_document_bytes": max_document_bytes,
                "source_count": len(source_reports),
                "unique_documents": len(unique_hashes),
                "duplicate_documents_removed": duplicate_documents,
                "train_documents": split_counts["train"],
                "validation_documents": split_counts["validation"],
                "train_bytes": output_bytes["train"],
                "validation_bytes": output_bytes["validation"],
                "train_word_count": word_counts["train"],
                "validation_word_count": word_counts["validation"],
                "train_sha256": output_hashes["train"].hexdigest(),
                "validation_sha256": output_hashes["validation"].hexdigest(),
                "documents_index": index_path.name,
                "documents_index_sha256": _file_sha256(temp_index),
                "source_fingerprint_sha256": sha256_bytes(source_fingerprint_payload),
                "sources": source_reports,
                "license_policy": "only explicitly declared CC0-1.0, CC-BY-4.0, CC-BY-SA-4.0, or Public-Domain sources are accepted; attribution/source URL required for CC-BY licenses",
            }
            temp_report = temp_root / "report.json"
            temp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # Stage all artifacts first, then publish only after every check succeeds.
            for source_temp, target in (
                (temp_train, train_path),
                (temp_validation, validation_path),
                (temp_index, index_path),
                (temp_report, report_path),
            ):
                staged = output_dir / f".{target.name}.staged"
                shutil.copyfile(source_temp, staged)
                staged_paths.append((staged, target))
            for staged, target in staged_paths:
                os.replace(staged, target)
            staged_paths.clear()
    finally:
        for staged, _ in staged_paths:
            try:
                staged.unlink(missing_ok=True)
            except OSError:
                pass

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path, help="UTF-8 JSON source/license manifest")
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for train/validation outputs and reports")
    parser.add_argument("--max-document-mib", type=int, default=8, help="maximum in-memory size of one document (1-128 MiB)")
    args = parser.parse_args(argv)
    try:
        report = prepare(args.manifest, args.output_dir, args.max_document_mib)
    except (OSError, UnicodeError, PipelineError, json.JSONDecodeError) as error:
        print(f"QUEEN Knowledge Pipeline failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
