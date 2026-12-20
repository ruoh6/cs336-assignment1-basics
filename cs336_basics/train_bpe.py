from __future__ import annotations

import argparse
import os
import pickle
from collections import Counter
from heapq import heapify, heappop, heappush
from multiprocessing import Pool
from pathlib import Path
from typing import BinaryIO

import regex as re
from tqdm import tqdm

PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """Split a file at occurrences of a special token near the requested boundaries."""
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"
    assert desired_num_chunks >= 1

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if desired_num_chunks == 1 or file_size == 0:
        return [0, file_size]

    chunk_size = file_size // desired_num_chunks
    if chunk_size == 0:
        return [0, file_size]
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1, len(boundaries) - 1):
        initial_position = boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Consecutive boundaries can collapse if a chunk contains no special token.
    return sorted(set(boundaries))


def pretokenize_chunk(chunk: str, special_tokens: list[str]) -> dict[tuple[int, ...], int]:
    """Count pre-token frequencies in a chunk, excluding special tokens."""
    word_frequencies: dict[tuple[int, ...], int] = {}

    if special_tokens:
        ordered_specials = sorted(special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(token) for token in ordered_specials) + ")"
        pieces = re.split(pattern, chunk)
        special_set = set(special_tokens)
    else:
        pieces = [chunk]
        special_set = set()

    for piece in pieces:
        if not piece or piece in special_set:
            continue
        for match in re.finditer(PRE_TOKEN_REGEX, piece):
            word_bytes = tuple(match.group().encode("utf-8"))
            word_frequencies[word_bytes] = word_frequencies.get(word_bytes, 0) + 1

    return word_frequencies


def _pretokenize_file_chunk(args: tuple[str, int, int, list[str]]) -> dict[tuple[int, ...], int]:
    input_path, start, end, special_tokens = args
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8")
    return pretokenize_chunk(chunk, special_tokens)


class _HeapItem:
    """Heap entry ordered by highest count, then lexicographically greatest byte pair."""

    __slots__ = ("count", "first_bytes", "second_bytes", "first_id", "second_id")

    def __init__(self, count: int, first_bytes: bytes, second_bytes: bytes, first_id: int, second_id: int):
        self.count = count
        self.first_bytes = first_bytes
        self.second_bytes = second_bytes
        self.first_id = first_id
        self.second_id = second_id

    def __lt__(self, other: _HeapItem) -> bool:
        if self.count != other.count:
            return self.count > other.count
        if self.first_bytes != other.first_bytes:
            return self.first_bytes > other.first_bytes
        if self.second_bytes != other.second_bytes:
            return self.second_bytes > other.second_bytes
        return (self.first_id, self.second_id) < (other.first_id, other.second_id)


def train_bpe_tokenizer(
    word_frequencies: dict[tuple[int, ...], int],
    vocab_size: int,
    special_tokens: list[str],
    *,
    show_progress: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Learn BPE merges while incrementally maintaining pair counts and an inverted index."""
    vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
    for offset, token in enumerate(special_tokens):
        vocab[256 + offset] = token.encode("utf-8")

    num_merges = vocab_size - len(vocab)
    if num_merges < 0:
        raise ValueError(f"vocab_size={vocab_size} is smaller than the initial vocabulary size {len(vocab)}")

    merges: list[tuple[bytes, bytes]] = []
    if num_merges == 0:
        return vocab, merges

    # Only words with at least two symbols can participate in a merge.
    words: list[tuple[int, ...]] = []
    frequencies: list[int] = []
    word_to_id: dict[tuple[int, ...], int] = {}
    for word, frequency in word_frequencies.items():
        if frequency <= 0 or len(word) < 2:
            continue
        word_tuple = tuple(word)
        if word_tuple in word_to_id:
            frequencies[word_to_id[word_tuple]] += frequency
            continue
        word_to_id[word_tuple] = len(words)
        words.append(word_tuple)
        frequencies.append(frequency)

    pair_counts: dict[tuple[int, int], int] = {}
    pair_to_words: dict[tuple[int, int], set[int]] = {}
    for word_id, (word, frequency) in enumerate(zip(words, frequencies)):
        for pair, occurrences in Counter(zip(word, word[1:])).items():
            pair_counts[pair] = pair_counts.get(pair, 0) + occurrences * frequency
            pair_to_words.setdefault(pair, set()).add(word_id)

    heap = [
        _HeapItem(count, vocab[first], vocab[second], first, second)
        for (first, second), count in pair_counts.items()
    ]
    heapify(heap)

    next_id = len(vocab)
    progress = tqdm(range(num_merges), desc="Training BPE", unit="merge", disable=not show_progress)
    for _ in progress:
        while heap:
            item = heappop(heap)
            best_pair = (item.first_id, item.second_id)
            if pair_counts.get(best_pair) == item.count:
                break
        else:
            break

        first, second = best_pair
        vocab[next_id] = vocab[first] + vocab[second]
        merges.append((vocab[first], vocab[second]))

        affected_ids = tuple(pair_to_words[best_pair])
        merged_words: dict[tuple[int, ...], list[int]] = {}
        touched_pairs: set[tuple[int, int]] = set()

        # Remove old contributions of every word containing the selected pair.
        for word_id in affected_ids:
            old_word = words[word_id]
            frequency = frequencies[word_id]
            old_word_pairs = Counter(zip(old_word, old_word[1:]))
            for pair, occurrences in old_word_pairs.items():
                remaining = pair_counts[pair] - occurrences * frequency
                if remaining:
                    pair_counts[pair] = remaining
                    touched_pairs.add(pair)
                else:
                    del pair_counts[pair]

                containing_words = pair_to_words[pair]
                containing_words.discard(word_id)
                if not containing_words:
                    del pair_to_words[pair]

            del word_to_id[old_word]
            words[word_id] = ()
            frequencies[word_id] = 0

            new_word: list[int] = []
            index = 0
            while index < len(old_word):
                if index + 1 < len(old_word) and (old_word[index], old_word[index + 1]) == best_pair:
                    new_word.append(next_id)
                    index += 2
                else:
                    new_word.append(old_word[index])
                    index += 1

            new_word_tuple = tuple(new_word)
            existing = merged_words.get(new_word_tuple)
            if existing is None:
                merged_words[new_word_tuple] = [frequency, word_id]
            else:
                existing[0] += frequency

        # Reinsert each resulting word once so colliding forms aggregate their frequencies.
        for new_word, (frequency, word_id) in merged_words.items():
            words[word_id] = new_word
            frequencies[word_id] = frequency
            word_to_id[new_word] = word_id

            for pair, occurrences in Counter(zip(new_word, new_word[1:])).items():
                pair_counts[pair] = pair_counts.get(pair, 0) + occurrences * frequency
                pair_to_words.setdefault(pair, set()).add(word_id)
                touched_pairs.add(pair)

        for pair in touched_pairs:
            count = pair_counts.get(pair)
            if count is not None:
                first, second = pair
                heappush(heap, _HeapItem(count, vocab[first], vocab[second], first, second))

        next_id += 1

    return vocab, merges


def train_bpe(
    input_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_workers: int | None = None,
    num_chunks: int | None = None,
    show_progress: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Pre-tokenize a training file in parallel and train a byte-level BPE tokenizer."""
    input_path = os.fspath(input_path)
    workers = max(1, num_workers or os.cpu_count() or 1)
    file_size = os.path.getsize(input_path)

    if num_chunks is None:
        target_chunk_bytes = 8 * 1024 * 1024
        chunks_by_size = max(1, (file_size + target_chunk_bytes - 1) // target_chunk_bytes)
        num_chunks = max(1, min(workers * 16, chunks_by_size))

    with open(input_path, "rb") as f:
        split_token = next((token.encode("utf-8") for token in special_tokens if token), b"<|endoftext|>")
        boundaries = find_chunk_boundaries(f, num_chunks, split_token)

    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if end > start
    ]

    word_frequencies: dict[tuple[int, ...], int] = {}
    if len(tasks) <= 1 or workers == 1:
        results = map(_pretokenize_file_chunk, tasks)
        with tqdm(total=len(tasks), desc="Pretokenizing", unit="chunk", disable=not show_progress) as pbar:
            for result in results:
                for word, frequency in result.items():
                    word_frequencies[word] = word_frequencies.get(word, 0) + frequency
                pbar.update(1)
    else:
        with Pool(processes=min(workers, len(tasks))) as pool:
            results = pool.imap(_pretokenize_file_chunk, tasks, chunksize=1)
            with tqdm(total=len(tasks), desc="Pretokenizing", unit="chunk", disable=not show_progress) as pbar:
                for result in results:
                    for word, frequency in result.items():
                        word_frequencies[word] = word_frequencies.get(word, 0) + frequency
                    pbar.update(1)

    return train_bpe_tokenizer(word_frequencies, vocab_size, special_tokens, show_progress=show_progress)


# Kept as an alias for callers of the earlier prototype.
train_bpe_tokenizer_1 = train_bpe_tokenizer


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer on a text file.")
    parser.add_argument("--workdir", type=Path, default=repo_root, help="Base directory for default paths")
    parser.add_argument("--input", type=Path, default=None, help="Input text file (default: <workdir>/data/TinyStoriesV2-GPT4-train.txt)")
    parser.add_argument("--vocab-size", type=int, default=10_000, help="Target vocabulary size")
    parser.add_argument("--special-tokens", nargs="+", default=["<|endoftext|>"], help="Special tokens")
    parser.add_argument("--vocab-out", type=Path, default=None, help="Output vocab pickle (default: <workdir>/vocab.pkl)")
    parser.add_argument("--merges-out", type=Path, default=None, help="Output merges pickle (default: <workdir>/merges.pkl)")
    parser.add_argument("--num-workers", type=int, default=None, help="Pre-tokenization worker processes")
    args = parser.parse_args()

    input_path = args.input or args.workdir / "data" / "TinyStoriesV2-GPT4-train.txt"
    vocab_out = args.vocab_out or args.workdir / "vocab.pkl"
    merges_out = args.merges_out or args.workdir / "merges.pkl"
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")

    vocab, merges = train_bpe(
        input_path,
        args.vocab_size,
        args.special_tokens,
        num_workers=args.num_workers,
        show_progress=True,
    )

    vocab_out.parent.mkdir(parents=True, exist_ok=True)
    merges_out.parent.mkdir(parents=True, exist_ok=True)
    with open(vocab_out, "wb") as f:
        pickle.dump(vocab, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(merges_out, "wb") as f:
        pickle.dump(merges, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved vocabulary ({len(vocab):,} tokens) to {vocab_out}")
    print(f"Saved {len(merges):,} merges to {merges_out}")


if __name__ == "__main__":
    main()
