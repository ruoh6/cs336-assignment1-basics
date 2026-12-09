import pickle
import regex as re
from collections.abc import Iterable, Iterator

PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class tokenizer:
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


    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)


    def _apply_merge(self, token_sequence):
        if len(token_sequence) < 1:
            return token_sequence

        while True:
            best_pair = None
            best_priority = float("inf")
            best_pos = -1

            for i in range(len(token_sequence) - 1):
                pair = (token_sequence[i], token_sequence[i + 1])
                if pair in self.merge_priority:
                    priority, _ = self.merge_priority[pair]
                    if priority < best_priority:
                        best_priority = priority
                        best_pair = pair
                        best_pos = i

            if best_pair is None:
                break

            # Apply merge
            _, merge_id = self.merge_priority[best_pair]
            #print("merge_id:", merge_id)
            token_sequence = token_sequence[:best_pos] + [merge_id] + token_sequence[best_pos + 2 :]

        return token_sequence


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
                for match in re.finditer(PRE_TOKEN_REGEX, chunk):
                    token = match.group()
                    tokens = token.encode("utf-8")
                    byte_token_ids = [self.inverse_vocab[bytes([b])] for b in tokens]

                    # BPE merging
                    merge_id = self._apply_merge(byte_token_ids)
                    token_sequence.extend(merge_id)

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

    tokenizer_instance = tokenizer.from_files(vocab_path, merges_path, special_tokens)
    result = tokenizer_instance.encode("This is a test string to encode.")
    print("encode_result:", result)
    decode_result = tokenizer_instance.decode(result)
    print("decode_result:", decode_result)
