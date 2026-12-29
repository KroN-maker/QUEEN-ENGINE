from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "queen_bpe_pipeline.py"
SPEC = importlib.util.spec_from_file_location("queen_bpe_pipeline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BPE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BPE)


def decode(tokens, merges):
    pieces = [bytes([index]) for index in range(256)]
    for left, right in merges:
        pieces.append(pieces[left] + pieces[right])
    return b"".join(pieces[token] for token in tokens)


class QueenBpePipelineTests(unittest.TestCase):
    def test_russian_english_bpe_round_trip(self):
        corpus = ("hello hello world\nПривет привет мир\n" * 20).encode("utf-8")
        merges = BPE.train_bpe(corpus)
        self.assertGreater(len(merges), 0)
        sample = "Hello, мир! Привет, QUEEN.".encode("utf-8")
        tokens = []
        for match in BPE.SEGMENT_RE.finditer(sample):
            tokens.extend(BPE.encode_segment(match.group(), merges))
        self.assertEqual(decode(tokens, merges), sample)
        self.assertTrue(all(0 <= token < 256 + len(merges) for token in tokens))

    def test_pipeline_writes_versioned_token_streams(self):
        corpus = (("Привет, hello! Это тест BPE.\n" * 30) +
                  ("Русский и English text.\n" * 30)).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "corpus.txt"
            source.write_bytes(corpus)
            train_out = root / "train.qtk"
            validation_out = root / "validation.qtk"
            tokenizer_out = root / "tokenizer.bpe"
            manifest_out = root / "manifest.json"
            train_data, validation_data = BPE.split_single(corpus)
            merges = BPE.train_bpe(train_data)
            BPE.save_tokenizer(tokenizer_out, merges)
            train_count = BPE.encode_file(train_data, train_out, merges)
            validation_count = BPE.encode_file(validation_data, validation_out, merges)

            self.assertEqual(tokenizer_out.read_bytes()[:8], BPE.BPE_MAGIC)
            self.assertEqual(struct.unpack("<8sII", tokenizer_out.read_bytes()[:16]),
                             (BPE.BPE_MAGIC, 8192, len(merges)))
            for path, expected_count in ((train_out, train_count),
                                         (validation_out, validation_count)):
                raw = path.read_bytes()
                magic, target, active, count = struct.unpack("<8sIIQ", raw[:24])
                self.assertEqual(magic, BPE.TOK_MAGIC)
                self.assertEqual(target, 8192)
                self.assertEqual(active, 256 + len(merges))
                self.assertEqual(count, expected_count)
                self.assertEqual(len(raw), 24 + count * 4)
                ids = struct.unpack(f"<{count}I", raw[24:])
                self.assertTrue(all(token < active for token in ids))

    def test_16k_tokenizer_capacity_is_supported(self):
        corpus = (("Привет hello 16k tokenizer.\\n" * 80) +
                  ("QUEEN learns Russian and English.\\n" * 80)).encode("utf-8")
        merges = BPE.train_bpe(corpus, target_vocab=16384)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queen_16k.bpe"
            BPE.save_tokenizer(path, merges, target_vocab=16384)
            magic, target, count = struct.unpack("<8sII", path.read_bytes()[:16])
            self.assertEqual(magic, BPE.BPE_MAGIC)
            self.assertEqual(target, 16384)
            self.assertLessEqual(count, 16384 - 256)

    def test_16k_tokenizer_capacity_is_supported(self):
        corpus = (("Привет hello 16k tokenizer.\\n" * 80) +
                  ("QUEEN learns Russian and English.\\n" * 80)).encode("utf-8")
        merges = BPE.train_bpe(corpus, target_vocab=16384)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queen_16k.bpe"
            BPE.save_tokenizer(path, merges, target_vocab=16384)
            magic, target, count = struct.unpack("<8sII", path.read_bytes()[:16])
            self.assertEqual(magic, BPE.BPE_MAGIC)
            self.assertEqual(target, 16384)
            self.assertLessEqual(count, 16384 - 256)


if __name__ == "__main__":
    unittest.main()
