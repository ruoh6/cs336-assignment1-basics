import pickle
import regex as re
from collections.abc import Iterable, Iterator

PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        self.vocab = vocab.copy()
        self.merges = merges.copy()

        # Build reverse vocabulary for encoding (bytes -> token_id)
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

        self.special_tokens = special_tokens if special_tokens else []

        # Add special tokens to vocab if not already present
        for special_token in self.special_tokens:
            special_tokens_bytes = special_token.encode("utf-8")
            if special_tokens_bytes not in self.inverse_vocab:
                new_id = len(self.vocab)
                self.vocab[new_id] = special_tokens_bytes
                self.inverse_vocab[special_tokens_bytes] = new_id

        # Maps (token1, token2) -> (priority, merged_id)
        self.merge_priority = {}
        for priority, (token1, token2) in enumerate(self.merges):
            merged = token1 + token2
            if merged in self.inverse_vocab:
                token1_id = self.inverse_vocab[token1]
                token2_id = self.inverse_vocab[token2]
                merged_id = self.inverse_vocab[merged]
                self.merge_priority[(token1_id, token2_id)] = (priority, merged_id)

        self._byte_token_ids = [self.inverse_vocab[bytes([b])] for b in range(256)]
        # Pre-token strings repeat heavily; cache their final BPE encoding across calls.
        self._encoded_pretoken_cache: dict[str, tuple[int, ...]] = {}


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)


    def _apply_merge(self, token_sequence):
        if len(token_sequence) < 2:
            return token_sequence

        sequence = list(token_sequence)
        merge_priority = self.merge_priority
        while len(sequence) >= 2:
            best_pair = None
            best_priority = float("inf")

            for i in range(len(sequence) - 1):
                pair = (sequence[i], sequence[i + 1])
                merge_info = merge_priority.get(pair)
                if merge_info is not None and merge_info[0] < best_priority:
                    best_priority = merge_info[0]
                    best_pair = pair

            if best_pair is None:
                break

            _, merged_id = merge_priority[best_pair]
            first, second = best_pair
            merged_sequence = []
            i = 0
            while i < len(sequence):
                if i + 1 < len(sequence) and sequence[i] == first and sequence[i + 1] == second:
                    merged_sequence.append(merged_id)
                    i += 2
                else:
                    merged_sequence.append(sequence[i])
                    i += 1
            sequence = merged_sequence

        return sequence


    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        # Special token splitting
        if self.special_tokens:
            pattern = (
                r"(" + "|".join(re.escape(token) for token in sorted(self.special_tokens, key=len, reverse=True)) + r")"
            )
            text_split = re.split(pattern, text)
        else:
            text_split = [text]

        token_sequence = []
        # Pre-tokenization
        for chunk in text_split:
            if chunk in self.special_tokens:
                special_token_bytes = chunk.encode("utf-8")
                token_sequence.append(self.inverse_vocab[special_token_bytes])

            else:
                # Byte encoding
                cache = self._encoded_pretoken_cache
                for match in re.finditer(PRE_TOKEN_REGEX, chunk):
                    token = match.group()
                    encoded = cache.get(token)
                    if encoded is None:
                        byte_token_ids = [self._byte_token_ids[b] for b in token.encode("utf-8")]
                        encoded = tuple(self._apply_merge(byte_token_ids))
                        cache[token] = encoded
                    token_sequence.extend(encoded)

        return token_sequence


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            safe_split_pos = -1

            # Check special tokens
            if self.special_tokens:
                for special_token in self.special_tokens:
                    pos = buffer.rfind(special_token)
                    if pos > safe_split_pos:
                        safe_split_pos = pos + len(special_token)

            # Look for white space safe split position
            for i in range(len(buffer) - 1, -1, -1):
                if buffer[i].isspace():
                    safe_split_pos = max(safe_split_pos, i + 1)
                    break

            # Find safte split position and have enough buffer, process it
            if safe_split_pos > 0 and len(buffer) > 1000:
                text_to_process = buffer[:safe_split_pos]
                buffer = buffer[safe_split_pos:]

                for token_id in self.encode(text_to_process):
                    yield token_id

        # Process remaining buffer
        if buffer:
            for token_id in self.encode(buffer):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        byte_sequence = b"".join(self.vocab[token_id] for token_id in ids)
        return byte_sequence.decode("utf-8", errors="replace")


if __name__ == "__main__":
    workdir = "/home/hwl/cs336/assignment1-basics"
    vocab_path = f"{workdir}/vocab.pkl"
    merges_path = f"{workdir}/merges.pkl"
    special_tokens = ["<|endoftext|>"]

    tokenizer_instance = Tokenizer.from_files(vocab_path, merges_path, special_tokens)
    result = tokenizer_instance.encode("This is a test string to encode.")
    print("encode_result:", result)
    decode_result = tokenizer_instance.decode(result)
    print("decode_result:", decode_result)
