from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from queen_knowledge_pipeline import PipelineError, prepare  # noqa: E402


class QueenKnowledgePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "raw").mkdir()
        self.output = self.root / "prepared"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_manifest(self, sources: list[dict], **extra) -> Path:
        manifest = {"version": 1, "validation_fraction": 0.25,
                    "split_seed": "unit-test-seed", "sources": sources}
        manifest.update(extra)
        path = self.root / "sources.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        return path

    def valid_sources(self) -> list[dict]:
        (self.root / "raw/a.txt").write_text(
            "Alpha document with enough text.\n\nBeta document with another fact.\n",
            encoding="utf-8")
        (self.root / "raw/b.txt").write_text(
            "Gamma document includes useful context.\n\nDelta document ends the set.\n",
            encoding="utf-8")
        return [
            {"path": "raw/a.txt", "license": "CC0-1.0"},
            {"path": "raw/b.txt", "license": "Public-Domain"},
        ]

    def test_builds_reproducible_document_level_split(self) -> None:
        manifest = self.write_manifest(self.valid_sources())
        first = prepare(manifest, self.output)
        train = (self.output / "train.txt").read_bytes()
        validation = (self.output / "validation.txt").read_bytes()
        index = [json.loads(line) for line in (self.output / "documents.jsonl").read_text(encoding="utf-8").splitlines()]

        self.assertEqual(first["unique_documents"], 4)
        self.assertEqual(first["train_documents"] + first["validation_documents"], 4)
        self.assertGreater(first["train_documents"], 0)
        self.assertGreater(first["validation_documents"], 0)
        self.assertEqual(len({entry["document_sha256"] for entry in index}), 4)
        self.assertFalse(set(entry["document_sha256"] for entry in index if entry["partition"] == "train") &
                         set(entry["document_sha256"] for entry in index if entry["partition"] == "validation"))

        second = prepare(manifest, self.output)
        self.assertEqual(first["train_sha256"], second["train_sha256"])
        self.assertEqual(first["validation_sha256"], second["validation_sha256"])
        self.assertEqual(hashlib.sha256(train).hexdigest(), first["train_sha256"])
        self.assertEqual(hashlib.sha256(validation).hexdigest(), first["validation_sha256"])

    def test_exact_duplicate_documents_removed_after_nfc(self) -> None:
        (self.root / "raw/a.txt").write_text(
            "Café is a word.\n\nSecond unique document.\n", encoding="utf-8")
        (self.root / "raw/b.txt").write_text(
            "Cafe\u0301 is a word.\n\nThird unique document.\n", encoding="utf-8")
        manifest = self.write_manifest([
            {"path": "raw/a.txt", "license": "CC0-1.0"},
            {"path": "raw/b.txt", "license": "CC0-1.0"},
        ])
        report = prepare(manifest, self.output)
        self.assertEqual(report["unique_documents"], 3)
        self.assertEqual(report["duplicate_documents_removed"], 1)

    def test_rejects_unknown_or_missing_license(self) -> None:
        (self.root / "raw/a.txt").write_text("First document.\n\nSecond document.", encoding="utf-8")
        manifest = self.write_manifest([{"path": "raw/a.txt", "license": "UNKNOWN"}])
        with self.assertRaisesRegex(PipelineError, "unapproved or missing license"):
            prepare(manifest, self.output)

    def test_requires_attribution_for_cc_by(self) -> None:
        (self.root / "raw/a.txt").write_text("First document.\n\nSecond document.", encoding="utf-8")
        manifest = self.write_manifest([{
            "path": "raw/a.txt", "license": "CC-BY-4.0",
            "attribution": "Author only",
        }])
        with self.assertRaisesRegex(PipelineError, "requires non-empty attribution and source_url"):
            prepare(manifest, self.output)

    def test_rejects_invalid_utf8_and_nul(self) -> None:
        bad = self.root / "raw/bad.txt"
        bad.write_bytes(b"valid line\n\xff\n")
        manifest = self.write_manifest([{"path": "raw/bad.txt", "license": "CC0-1.0"}])
        with self.assertRaisesRegex(PipelineError, "invalid UTF-8"):
            prepare(manifest, self.output)
        bad.write_bytes(b"first\x00part\n\nsecond\n")
        with self.assertRaisesRegex(PipelineError, "NUL byte"):
            prepare(manifest, self.output)

    def test_rejects_paths_escaping_manifest_directory(self) -> None:
        outside = self.root.parent / "outside-queen.txt"
        outside.write_text("First document.\n\nSecond document.", encoding="utf-8")
        try:
            manifest = self.write_manifest([{"path": "../outside-queen.txt", "license": "CC0-1.0"}])
            with self.assertRaisesRegex(PipelineError, "cannot contain"):
                prepare(manifest, self.output)
        finally:
            outside.unlink(missing_ok=True)

    def test_requires_two_unique_documents(self) -> None:
        (self.root / "raw/only.txt").write_text("Only one document.\n", encoding="utf-8")
        manifest = self.write_manifest([{"path": "raw/only.txt", "license": "CC0-1.0"}])
        with self.assertRaisesRegex(PipelineError, "at least two unique"):
            prepare(manifest, self.output)


if __name__ == "__main__":
    unittest.main()
