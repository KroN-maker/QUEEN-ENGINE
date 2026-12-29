#!/usr/bin/env python3
"""Train QUEEN's in-repository byte-fallback BPE and write uint32 token streams.

No third-party packages are required. The tokenizer starts with all 256 byte
values, so Russian, English, punctuation, and unseen UTF-8 bytes remain lossless.
"""
from __future__ import annotations

import argparse
import collections
import heapq
import json
import re
import struct
from pathlib import Path
from typing import Iterable

TARGET_VOCAB = 8192
SUPPORTED_VOCABS = (8192, 16384)
SUPPORTED_VOCABS = (8192, 16384)
BASE_VOCAB = 256
BPE_MAGIC = b"QNBPE01\0"
TOK_MAGIC = b"QNTOK01\0"
SEGMENT_RE = re.compile(rb"\s+|\S+")


def apply_pair(sequence: list[int], pair: tuple[int, int], merged: int) -> list[int]:
    output: list[int] = []
    index = 0
    left, right = pair
    while index < len(sequence):
        if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
            output.append(merged)
            index += 2
        else:
            output.append(sequence[index])
            index += 1
    return output


def train_bpe(data: bytes, target_vocab: int = TARGET_VOCAB) -> list[tuple[int, int]]:
    if target_vocab not in SUPPORTED_VOCABS:
        raise ValueError(f"QUEEN BPE supports vocabulary sizes {SUPPORTED_VOCABS}")
    if not data:
        raise ValueError("training corpus is empty")
    if b"\0" in data:
        raise ValueError("training corpus contains NUL bytes")
    data.decode("utf-8", errors="strict")

    counts = collections.Counter(SEGMENT_RE.findall(data))
    sequences = [list(word) for word in counts]
    frequencies = [counts[word] for word in counts]

    pair_counts: dict[tuple[int, int], int] = {}
    pair_words: dict[tuple[int, int], set[int]] = collections.defaultdict(set)
    versions: dict[tuple[int, int], int] = collections.defaultdict(int)
    heap: list[tuple[int, int, int, int]] = []

    def update_pair(pair: tuple[int, int], delta: int, word_id: int,
                    local_count: int) -> None:
        current = pair_counts.get(pair, 0) + delta
        if current > 0:
            pair_counts[pair] = current
        else:
            pair_counts.pop(pair, None)
        if local_count > 0:
            pair_words[pair].add(word_id)
        else:
            members = pair_words.get(pair)
            if members is not None:
                members.discard(word_id)
                if not members:
                    pair_words.pop(pair, None)
        versions[pair] += 1
        if current > 0:
            heapq.heappush(heap, (-current, pair[0], pair[1], versions[pair]))

    for word_id, sequence in enumerate(sequences):
        local = collections.Counter(zip(sequence, sequence[1:]))
        for pair, occurrences in local.items():
            pair_counts[pair] = pair_counts.get(pair, 0) + frequencies[word_id] * occurrences
            pair_words[pair].add(word_id)
    for pair, count in pair_counts.items():
        versions[pair] += 1
        heapq.heappush(heap, (-count, pair[0], pair[1], versions[pair]))

    merges: list[tuple[int, int]] = []
    merge_limit = target_vocab - BASE_VOCAB
    while len(merges) < merge_limit:
        selected: tuple[int, int] | None = None
        while heap:
            negative_count, left, right, version = heapq.heappop(heap)
            pair = (left, right)
            if versions.get(pair) == version and pair_counts.get(pair) == -negative_count:
                selected = pair
                break
        if selected is None or pair_counts.get(selected, 0) < 2:
            break

        affected = list(pair_words.get(selected, ()))
        merged_token = BASE_VOCAB + len(merges)
        for word_id in affected:
            old_sequence = sequences[word_id]
            old_pairs = collections.Counter(zip(old_sequence, old_sequence[1:]))
            new_sequence = apply_pair(old_sequence, selected, merged_token)
            new_pairs = collections.Counter(zip(new_sequence, new_sequence[1:]))
            sequences[word_id] = new_sequence

            for pair in old_pairs.keys() | new_pairs.keys():
                delta_local = new_pairs.get(pair, 0) - old_pairs.get(pair, 0)
                if delta_local:
                    update_pair(
                        pair,
                        delta_local * frequencies[word_id],
                        word_id,
                        new_pairs.get(pair, 0),
                    )

        merges.append(selected)

    return merges


def encode_segment(segment: bytes,
                   merges: list[tuple[int, int]]) -> list[int]:
    if not segment:
        return []
    rank_by_pair = {pair: rank for rank, pair in enumerate(merges)}
    tokens = list(segment)
    previous = [index - 1 for index in range(len(tokens))]
    following = [index + 1 if index + 1 < len(tokens) else -1
                 for index in range(len(tokens))]
    alive = [True] * len(tokens)
    pending: list[tuple[int, int]] = []

    def add_candidate(left_index: int) -> None:
        if left_index < 0 or not alive[left_index]:
            return
        right_index = following[left_index]
        if right_index < 0:
            return
        rank = rank_by_pair.get((tokens[left_index], tokens[right_index]))
        if rank is not None:
            heapq.heappush(pending, (rank, left_index))

    for index in range(len(tokens) - 1):
        add_candidate(index)

    while pending:
        rank, left_index = heapq.heappop(pending)
        if not alive[left_index]:
            continue
        right_index = following[left_index]
        if right_index < 0 or not alive[right_index]:
            continue
        if (tokens[left_index], tokens[right_index]) != merges[rank]:
            continue
        tokens[left_index] = BASE_VOCAB + rank
        alive[right_index] = False
        next_index = following[right_index]
        following[left_index] = next_index
        if next_index >= 0:
            previous[next_index] = left_index
        add_candidate(previous[left_index])
        add_candidate(left_index)

    output: list[int] = []
    current = 0
    while current >= 0:
        if alive[current]:
            output.append(tokens[current])
        current = following[current]
    return output



def load_tokenizer(path: Path) -> list[tuple[int, int]]:
    raw = path.read_bytes()
    if len(raw) < 16:
        raise ValueError(f"BPE tokenizer file is truncated: {path}")
    magic, target, count = struct.unpack("<8sII", raw[:16])
    if magic != BPE_MAGIC or target not in SUPPORTED_VOCABS or len(raw) != 16 + count * 8:
        raise ValueError(f"BPE tokenizer file has an invalid header: {path}")
    merges = [struct.unpack_from("<II", raw, 16 + index * 8)
              for index in range(count)]
    for rank, (left, right) in enumerate(merges):
        new_token = BASE_VOCAB + rank
        if left >= new_token or right >= new_token:
            raise ValueError("BPE tokenizer merge references a token not created yet")
    return merges

def save_tokenizer(path: Path, merges: list[tuple[int, int]],
                   target_vocab: int = TARGET_VOCAB) -> None:
    if target_vocab not in SUPPORTED_VOCABS or len(merges) > target_vocab - BASE_VOCAB:
        raise ValueError("BPE merge count exceeds the selected vocabulary size")
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sII", BPE_MAGIC, target_vocab, len(merges)))
        for left, right in merges:
            stream.write(struct.pack("<II", left, right))


def encode_file(source: bytes, output_path: Path,
                merges: list[tuple[int, int]],
                target_vocab: int = TARGET_VOCAB) -> int:
    count = 0
    buffer: list[int] = []
    with output_path.open("wb+") as stream:
        stream.write(struct.pack("<8sIIQ", TOK_MAGIC, target_vocab,
                                 BASE_VOCAB + len(merges), 0))
        for match in SEGMENT_RE.finditer(source):
            buffer.extend(encode_segment(match.group(), merges))
            if len(buffer) >= 65536:
                stream.write(struct.pack(f"<{len(buffer)}I", *buffer))
                count += len(buffer)
                buffer.clear()
        if buffer:
            stream.write(struct.pack(f"<{len(buffer)}I", *buffer))
            count += len(buffer)
        stream.seek(0)
        stream.write(struct.pack("<8sIIQ", TOK_MAGIC, target_vocab,
                                 BASE_VOCAB + len(merges), count))
    return count


def split_single(data: bytes) -> tuple[bytes, bytes]:
    if len(data) < 40:
        raise ValueError("single corpus must contain at least 40 UTF-8 bytes")
    target = int(len(data) * 0.9)
    split_at = data.rfind(b"\n", 0, target)
    if split_at < len(data) * 0.5:
        split_at = data.find(b"\n", target)
    if split_at < 0 or split_at >= len(data) - 2:
        split_at = target
    else:
        split_at += 1
    return data[:split_at], data[split_at:]


def read_utf8(path: Path) -> bytes:
    data = path.read_bytes()
    if not data or b"\0" in data:
        raise ValueError(f"corpus is empty or contains NUL bytes: {path}")
    data.decode("utf-8", errors="strict")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--single", type=Path, help="one UTF-8 corpus; last 10%% is held out")
    source.add_argument("--train", type=Path, help="training UTF-8 corpus")
    parser.add_argument("--validation", type=Path, help="separate validation UTF-8 corpus")
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--validation-out", type=Path, required=True)
    parser.add_argument("--tokenizer-out", type=Path, required=True)
    parser.add_argument("--tokenizer-in", type=Path, help="reuse a previously trained tokenizer without changing token IDs")
    parser.add_argument("--vocab-size", type=int, choices=SUPPORTED_VOCABS, help="target vocabulary size (default: 8192)")
    parser.add_argument("--vocab-size", type=int, choices=SUPPORTED_VOCABS, help="target vocabulary size (default: 8192)")
    parser.add_argument("--manifest-out", type=Path)
    args = parser.parse_args()

    if args.single is not None:
        if args.validation is not None:
            parser.error("--validation cannot be used with --single")
        train_data, validation_data = split_single(read_utf8(args.single))
    else:
        if args.validation is None:
            parser.error("--validation is required with --train")
        train_data = read_utf8(args.train)
        validation_data = read_utf8(args.validation)

    if args.tokenizer_in:
        raw_header = args.tokenizer_in.read_bytes()[:16]
        if len(raw_header) != 16:
            raise ValueError("BPE tokenizer file has an invalid header")
        _, target_vocab, _ = struct.unpack("<8sII", raw_header)
        if target_vocab not in SUPPORTED_VOCABS or (args.vocab_size is not None and args.vocab_size != target_vocab):
            raise ValueError("requested vocabulary size does not match the reused tokenizer")
        merges = load_tokenizer(args.tokenizer_in)
    else:
        target_vocab = args.vocab_size or TARGET_VOCAB
        merges = train_bpe(train_data, target_vocab)
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)
    args.train_out.parent.mkdir(parents=True, exist_ok=True)
    args.validation_out.parent.mkdir(parents=True, exist_ok=True)
    if not args.tokenizer_in:
        save_tokenizer(args.tokenizer_out, merges, target_vocab)
    else:
        args.tokenizer_out.write_bytes(args.tokenizer_in.read_bytes())
    train_tokens = encode_file(train_data, args.train_out, merges, target_vocab)
    validation_tokens = encode_file(validation_data, args.validation_out, merges, target_vocab)

    summary = {
        "target_vocabulary_size": target_vocab,
        "active_vocabulary_size": BASE_VOCAB + len(merges),
        "learned_merges": len(merges),
        "train_bytes": len(train_data),
        "validation_bytes": len(validation_data),
        "train_tokens": train_tokens,
        "validation_tokens": validation_tokens,
        "tokenizer_file": str(args.tokenizer_out),
        "train_token_file": str(args.train_out),
        "validation_token_file": str(args.validation_out),
        "byte_fallback": True,
        "languages": ["Russian", "English"],
    }
    encoded = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
