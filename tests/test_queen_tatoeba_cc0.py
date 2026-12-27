from __future__ import annotations

import csv
import tarfile
import tempfile
import unittest
from pathlib import Path

from tools.queen_tatoeba_cc0 import extract


class TatoebaCC0ExtractionTests(unittest.TestCase):
    def test_extracts_only_russian_and_english_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "sentences_CC0.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(["1", "eng", "Hello there."])
                writer.writerow(["2", "rus", "Привет!"])
                writer.writerow(["3", "fra", "Bonjour!"])
                writer.writerow(["4", "eng", "Hello there."])
                writer.writerow(["5", "rus", "До свидания."])
            archive_path = root / "fixture.tar.bz2"
            with tarfile.open(archive_path, "w:bz2") as archive:
                archive.add(source, arcname="sentences_CC0.csv")

            output = root / "out"
            report = extract(archive_path, output)

            self.assertEqual(report["languages"]["eng"]["unique_sentences"], 1)
            self.assertEqual(report["languages"]["rus"]["unique_sentences"], 2)
            self.assertEqual(report["languages"]["eng"]["duplicates_removed"], 1)
            self.assertNotIn("Bonjour", (output / "english.txt").read_text(encoding="utf-8"))
            self.assertIn("Привет!", (output / "russian.txt").read_text(encoding="utf-8"))
            self.assertEqual(report["source_license"], "CC0-1.0")


if __name__ == "__main__":
    unittest.main()
