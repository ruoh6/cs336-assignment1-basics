import os
import regex as re
from typing import BinaryIO
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool
from tqdm import tqdm
import pickle

PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pretokenize_chunk(chunk: str, special_tokens: list[str]):
    word_frequencies = {}

    if special_tokens:
        pattern = r"(" + "|".join(re.escape(token) for token in special_tokens) + r")"
        pieces = re.split(pattern, chunk)
    else:
        pieces = [chunk]
    # filter out empty strings from the pieces
    pieces = [token for token in pieces if token]

    # Pretokenize: split corpus into "words" using regex
    for piece in pieces:
        if piece in special_tokens:
            continue

        for match in re.finditer(PRE_TOKEN_REGEX, piece):
            word = match.group()
            word_bytes = tuple(word.encode("utf-8"))
            word_frequencies[word_bytes] = word_frequencies.get(word_bytes, 0) + 1

    return word_frequencies


def pretokenize_chunk_wrapper(args):
    chunk, special_tokens = args
    return pretokenize_chunk(chunk, special_tokens)


def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):

    num_processes = os.cpu_count()
    ## Usage
    with open(input_path, "rb") as f:
        num_chunks = num_processes * 4
        print(num_processes)
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

        word_frequencies = {}
        results = []
        chunks = []
        # Get pieces of the file between the boundaries and pretokenize them
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunks.append(f.read(end - start).decode("utf-8", errors="ignore"))
            # chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # pieces = chunk.split("<|endoftext|>")

        # with ProcessPoolExecutor(max_workers=num_processes) as executor:
        #     args = [(chunk, special_tokens) for chunk in chunks]
        #     results = list(executor.map(pretokenize_chunk_wrapper, args))
        with Pool(num_processes) as pool:
            args = [(chunk, special_tokens) for chunk in chunks]
            results = list(
                tqdm(
                    pool.imap(pretokenize_chunk_wrapper, args, chunksize=1),
                    total=len(chunks),
                    desc="Pretokenizing chunks",
                )
            )
            # for piece in pieces:
            #      # word_frequencies = pretokenize_chunk(piece)
            #      for match in re.finditer(PRE_TOKEN_REGEX, piece):
            #          word = match.group()
            #          word_bytes = tuple(word.encode("utf-8"))
            #          word_frequencies[word_bytes] = word_frequencies.get(word_bytes, 0) + 1

        for result in results:
            for word_bytes, freq in result.items():
                word_frequencies[word_bytes] = word_frequencies.get(word_bytes, 0) + freq

        vocab, merges = train_bpe_tokenizer(word_frequencies, vocab_size, special_tokens)

    # print(vocab)
    return vocab, merges


def train_bpe_tokenizer(word_frequencies, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    # Initialize vocabulary with all byte values
    vocab = {idx: bytes([idx]) for idx in range(256)}

    # Add special tokens to vocabulary
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode("utf-8")

    merges = []
    num_merges = vocab_size - len(vocab)

    for _ in range(num_merges):
        # Count all adjacent pairs across all words
        pair_frequencies = {}
        for word, freq in word_frequencies.items():
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_frequencies[pair] = pair_frequencies.get(pair, 0) + freq

        if not pair_frequencies:
            break

        # Find the most frequent pair (tie-break lexicographically)
        best_pair = max(pair_frequencies.keys(), key=lambda p: (pair_frequencies[p], vocab[p[0]], vocab[p[1]]))

        # Create new token
        new_id = len(vocab)
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        # Apply merge to all words
        new_word_frequencies = {}
        for word, freq in word_frequencies.items():
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    new_word.append(new_id)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word_frequencies[tuple(new_word)] = freq
        word_frequencies = new_word_frequencies

    print("comparing radio:", len(word_frequencies) / len(vocab))
    return vocab, merges


def get_pair(word: tuple[int, ...]) -> list[tuple[int, int]]:
    return [(word[i], word[i + 1]) for i in range(len(word) - 1)]


def merge_word(word: tuple[int, ...], pair: tuple[int, int], new_id) -> tuple[int, ...]:
    new_word = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            new_word.append(new_id)
            i += 2
        else:
            new_word.append(word[i])
            i += 1

    return tuple[int, ...](new_word)


def train_bpe_tokenizer_1(word_frequencies, vocab_size: int, special_tokens: list[str]):

    # Initialize vocabulary with all byte values
    vocab = {idx: bytes([idx]) for idx in range(256)}

    # Add special tokens to vocabulary
    for i, token in enumerate(special_tokens):
        vocab[256 + i] = token.encode("utf-8")

    merges = []
    num_merges = vocab_size - len(vocab)

    pair_frequencies = {}
    for word, freq in word_frequencies.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_frequencies[pair] = pair_frequencies.get(pair, 0) + freq

    for _ in range(num_merges):
        # Count all adjacent pairs across all words
        if not pair_frequencies:
            break

        # Find the most frequent pair (tie-break lexicographically)
        best_pair = max(pair_frequencies.keys(), key=lambda p: (pair_frequencies[p], vocab[p[0]], vocab[p[1]]))

        # Create new token
        new_id = len(vocab)
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        new_word_frequencies: dict[tuple[int, ...], int] = {}

        for word, frequency in word_frequencies.items():
            if best_pair not in get_pair(word):
                new_word_frequencies[word] = frequency

            else:
                for pair in get_pair(word):
                    pair_frequencies[pair] -= frequency

                    if pair_frequencies[pair] == 0:
                        del pair_frequencies[pair]

            new_word = merge_word(word, best_pair, new_id)
            new_word_frequencies[new_word] = frequency

            for pair in get_pair(new_word):
                pair_frequencies[pair] = pair_frequencies.get(pair, 0) + frequency

        word_frequencies = new_word_frequencies

        ##########
        # Apply merge to all words
        # new_word_frequencies = {}
        # for word, freq in word_frequencies.items():
        #     new_word = []
        #     i = 0
        #     while i < len(word):
        #         if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
        #             new_word.append(new_id)
        #             i += 2
        #         else:
        #             new_word.append(word[i])
        #             i += 1
        #     new_word_frequencies[tuple(new_word)] = freq
        # word_frequencies = new_word_frequencies

    print("comparing radio:", len(word_frequencies) / len(vocab))
    return vocab, merges

if __name__ == "__main__":
    workdir = "/home/hwl/cs336/assignment1-basics"
    # input_path = f"{workdir}/data/TinyStoriesV2-GPT4-train.txt"
    input_path = f"{workdir}/data/TinyStoriesV2-GPT4-valid.txt"
    # input_path = f"{workdir}/tests/fixtures/corpus.en"
    vocab_size = 1000
    special_tokens = ["<|endoftext|>"]

    print(input_path)
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
    # serialization = Serialization(vocab=vocab, merges=merges)

    with open(f"{workdir}/vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    with open(f"{workdir}/merges.pkl", "wb") as f:
        pickle.dump(merges, f)

    with open(f"{workdir}/vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
        print(vocab)