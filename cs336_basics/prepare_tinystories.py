from __future__ import annotations

import argparse
import os
import pickle
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.train_bpe import find_chunk_boundaries, train_bpe


DEFAULT_REPO_ID = "roneneldan/TinyStories"
DEFAULT_REVISION = "main"
TRAIN_FILENAME = "TinyStoriesV2-GPT4-train.txt"
VALID_FILENAME = "TinyStoriesV2-GPT4-valid.txt"
DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>"]
READ_BLOCK_SIZE = 8 * 1024 * 1024


def _format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num_bytes} B"


def _is_official_huggingface_endpoint(endpoint: str) -> bool:
    hostname = (urllib.parse.urlsplit(endpoint).hostname or "").lower()
    return hostname == "huggingface.co" or hostname.endswith(".huggingface.co")


def download_from_huggingface(
    filename: str,
    destination: Path,
    *,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    endpoint: str | None = None,
    token: str | None = None,
    force: bool = False,
) -> Path:
    """Download one dataset file from the Hugging Face Hub with HTTP range resume."""
    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size > 0 and not force:
        print(f"[download] Reusing {destination} ({_format_size(destination.stat().st_size)})")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    parsed_endpoint = urllib.parse.urlsplit(endpoint)
    if parsed_endpoint.scheme not in {"http", "https"} or not parsed_endpoint.netloc:
        raise ValueError(f"Hugging Face endpoint must be an http(s) URL, got: {endpoint!r}")
    repo_path = urllib.parse.quote(repo_id, safe="/")
    revision_path = urllib.parse.quote(revision, safe="")
    filename_path = urllib.parse.quote(filename, safe="/")
    url = f"{endpoint}/datasets/{repo_path}/resolve/{revision_path}/{filename_path}?download=true"

    # Only forward ambient official credentials automatically to Hugging Face itself.
    # Third-party mirrors do not need a token for public datasets such as TinyStories.
    if token is None and _is_official_huggingface_endpoint(endpoint):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    partial_path = destination.with_name(f"{destination.name}.part")
    if force:
        partial_path.unlink(missing_ok=True)
    existing_bytes = partial_path.stat().st_size if partial_path.is_file() else 0

    headers = {
        "User-Agent": "cs336-prepare-tinystories/1.0",
        "Accept-Encoding": "identity",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if existing_bytes:
        headers["Range"] = f"bytes={existing_bytes}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_bytes:
            content_range = exc.headers.get("Content-Range", "")
            total_text = content_range.rsplit("/", 1)[-1].strip()
            if total_text.isdigit() and int(total_text) == existing_bytes:
                os.replace(partial_path, destination)
                print(f"[download] Completed existing download: {destination}")
                return destination
            partial_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to connect to Hugging Face at {endpoint}: {exc.reason}") from exc

    with response:
        status = getattr(response, "status", response.getcode())
        content_range = response.headers.get("Content-Range")
        content_length = response.headers.get("Content-Length")

        if status == 206 and existing_bytes and content_range:
            # Example Content-Range: bytes 100-999/1000
            range_part, total_part = content_range.split(" ", 1)[1].split("/", 1)
            range_start = int(range_part.split("-", 1)[0])
            if range_start != existing_bytes:
                raise RuntimeError(f"Server resumed at byte {range_start}, expected {existing_bytes}")
            total_bytes: int | None = int(total_part) if total_part.isdigit() else None
            mode = "ab"
            initial_bytes = existing_bytes
        else:
            # A 200 means the server ignored Range; restart the partial file cleanly.
            total_bytes = int(content_length) if content_length and content_length.isdigit() else None
            mode = "wb"
            initial_bytes = 0

        action = "Resuming" if mode == "ab" else "Downloading"
        print(f"[download] {action} {filename} from {repo_id}@{revision}")
        with (
            open(partial_path, mode) as output_file,
            tqdm(
                total=total_bytes,
                initial=initial_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=filename,
            ) as progress,
        ):
            while True:
                block = response.read(READ_BLOCK_SIZE)
                if not block:
                    break
                output_file.write(block)
                progress.update(len(block))

    final_size = partial_path.stat().st_size
    if total_bytes is not None and final_size != total_bytes:
        raise RuntimeError(
            f"Incomplete download for {filename}: got {final_size} bytes, expected {total_bytes}. Rerun to resume."
        )
    os.replace(partial_path, destination)
    print(f"[download] Saved {destination} ({_format_size(final_size)})")
    return destination


def _save_pickle_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.chmod(temporary_name, 0o644)
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _load_pickle(path: Path) -> object:
    with open(path, "rb") as f:
        return pickle.load(f)


def ensure_bpe_tokenizer(
    train_path: Path,
    vocab_path: Path,
    merges_path: Path,
    *,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int,
    force: bool = False,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train BPE on the training split only and serialize vocab/merge pickles."""
    if vocab_path.is_file() and merges_path.is_file() and not force:
        try:
            vocab = _load_pickle(vocab_path)
            merges = _load_pickle(merges_path)
            values = set(vocab.values()) if isinstance(vocab, dict) else set()
            specials_present = all(token.encode("utf-8") in values for token in special_tokens)
            if isinstance(vocab, dict) and isinstance(merges, list) and len(vocab) == vocab_size and specials_present:
                print(f"[bpe] Reusing {vocab_path} and {merges_path}")
                return vocab, merges
            print("[bpe] Existing tokenizer artifacts do not match the requested vocabulary; retraining")
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
            print("[bpe] Existing tokenizer artifacts are unreadable; retraining")

    print(f"[bpe] Training vocabulary of {vocab_size:,} tokens on {train_path.name}")
    vocab, merges = train_bpe(
        train_path,
        vocab_size,
        special_tokens,
        num_workers=num_workers,
        show_progress=True,
    )
    _save_pickle_atomic(vocab_path, vocab)
    _save_pickle_atomic(merges_path, merges)
    print(f"[bpe] Saved {len(vocab):,} vocab entries to {vocab_path}")
    print(f"[bpe] Saved {len(merges):,} merges to {merges_path}")
    return vocab, merges


_WORKER_TOKENIZER: Tokenizer | None = None


def _init_tokenizer_worker(vocab_path: str, merges_path: str, special_tokens: list[str]) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = Tokenizer.from_files(vocab_path, merges_path, special_tokens=special_tokens)


def _tokenize_range(task: tuple[str, int, int, str]) -> np.ndarray:
    input_path, start, end, dtype_str = task
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("Tokenizer worker was not initialized")
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    token_ids = _WORKER_TOKENIZER.encode(text)
    return np.asarray(token_ids, dtype=np.dtype(dtype_str))


def encode_text_file_to_npy(
    input_path: Path,
    output_path: Path,
    vocab_path: Path,
    merges_path: Path,
    *,
    vocab: dict[int, bytes],
    special_tokens: list[str],
    num_workers: int = 1,
    chunk_size_bytes: int = READ_BLOCK_SIZE,
    force: bool = False,
) -> tuple[int, np.dtype]:
    """Encode a UTF-8 text file into a flat 1-D token ID .npy array without holding all tokens in RAM."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if output_path.is_file() and output_path.stat().st_size > 0 and not force:
        existing = np.load(output_path, mmap_mode="r")
        if existing.ndim == 1 and existing.size > 0:
            print(
                f"[tokenize] Reusing {output_path}: {existing.size:,} tokens, "
                f"dtype={existing.dtype}"
            )
            return existing.size, existing.dtype

    file_size = input_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Cannot tokenize empty file: {input_path}")

    dtype = np.dtype(np.uint16 if len(vocab) <= 65_536 else np.uint32)
    workers = max(1, num_workers)
    target_chunks = max(1, (file_size + chunk_size_bytes - 1) // chunk_size_bytes)
    split_token = special_tokens[0].encode("utf-8") if special_tokens else None

    if target_chunks == 1 or split_token is None:
        boundaries = [0, file_size]
    else:
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, target_chunks, split_token)

    tasks = [
        (str(input_path), start, end, dtype.str)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if end > start
    ]
    if not tasks:
        raise RuntimeError(f"No chunks were produced for {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_fd, raw_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".raw.tmp", dir=output_path.parent)
    os.close(raw_fd)
    output_tmp: str | None = None
    total_tokens = 0

    print(
        f"[tokenize] Encoding {input_path.name} ({_format_size(file_size)}) "
        f"in {len(tasks)} chunk(s) with {min(workers, len(tasks))} worker(s)"
    )
    try:
        with (
            open(raw_name, "wb") as raw_file,
            tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Tokenizing {input_path.name}",
            ) as progress,
        ):
            if len(tasks) == 1 or workers == 1:
                tokenizer = Tokenizer.from_files(str(vocab_path), str(merges_path), special_tokens=special_tokens)
                for start, end in ((task[1], task[2]) for task in tasks):
                    with open(input_path, "rb") as f:
                        f.seek(start)
                        text = f.read(end - start).decode("utf-8")
                    array = np.asarray(tokenizer.encode(text), dtype=dtype)
                    raw_file.write(memoryview(array).cast("B"))
                    total_tokens += array.size
                    progress.update(end - start)
            else:
                with Pool(
                    processes=min(workers, len(tasks)),
                    initializer=_init_tokenizer_worker,
                    initargs=(str(vocab_path), str(merges_path), special_tokens),
                ) as pool:
                    for task, array in zip(tasks, pool.imap(_tokenize_range, tasks, chunksize=1)):
                        raw_file.write(memoryview(array).cast("B"))
                        total_tokens += array.size
                        progress.update(task[2] - task[1])

        if total_tokens == 0:
            raise RuntimeError(f"Tokenization of {input_path} produced no tokens")

        output_fd, output_tmp = tempfile.mkstemp(
            prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
        )
        os.close(output_fd)
        with open(output_tmp, "wb") as final_file, open(raw_name, "rb") as raw_file:
            header = {"descr": dtype.str, "fortran_order": False, "shape": (total_tokens,)}
            np.lib.format.write_array_header_1_0(final_file, header)
            shutil.copyfileobj(raw_file, final_file, length=READ_BLOCK_SIZE)
            final_file.flush()
            os.fsync(final_file.fileno())
        os.chmod(output_tmp, 0o644)
        os.replace(output_tmp, output_path)
        output_tmp = None
    finally:
        Path(raw_name).unlink(missing_ok=True)
        if output_tmp is not None:
            Path(output_tmp).unlink(missing_ok=True)

    print(
        f"[tokenize] Saved {total_tokens:,} tokens ({dtype.name}, {_format_size(total_tokens * dtype.itemsize)}) "
        f"to {output_path}"
    )
    return total_tokens, dtype


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Download TinyStories, train byte-level BPE, and tokenize train/valid splits into .npy files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repository")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Dataset revision, branch, or commit")
    parser.add_argument(
        "--hf-endpoint",
        default=os.environ.get("HF_ENDPOINT") or "https://huggingface.co",
        metavar="URL",
        help="Hugging Face endpoint or mirror, e.g. https://hf-mirror.com",
    )
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data", help="Directory for raw text files")
    parser.add_argument("--vocab-path", type=Path, default=repo_root / "vocab.pkl", help="Output vocabulary pickle")
    parser.add_argument("--merges-path", type=Path, default=repo_root / "merges.pkl", help="Output merges pickle")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "tokenized_data",
        help="Directory for tokenized .npy files",
    )
    parser.add_argument("--train-output", type=Path, default=None, help="Override tokenized train output path")
    parser.add_argument("--valid-output", type=Path, default=None, help="Override tokenized valid output path")
    parser.add_argument("--vocab-size", type=int, default=10_000, help="BPE target vocabulary size")
    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=DEFAULT_SPECIAL_TOKENS.copy(),
        help="Special tokens excluded from BPE merges",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Worker processes for pre-tokenization and tokenization",
    )
    parser.add_argument(
        "--tokenize-chunk-mb",
        type=float,
        default=8.0,
        help="Target uncompressed text size of each tokenization chunk in MiB",
    )
    parser.add_argument("--force-download", action="store_true", help="Download raw files again")
    parser.add_argument("--force-bpe", action="store_true", help="Retrain BPE even if artifacts exist")
    parser.add_argument("--force-tokenize", action="store_true", help="Re-encode .npy files even if they exist")
    parser.add_argument("--force", action="store_true", help="Force all three stages to run again")
    parser.add_argument("--skip-download", action="store_true", help="Use files already present in --data-dir")
    parser.add_argument("--skip-bpe", action="store_true", help="Reuse existing vocab/merges artifacts")
    parser.add_argument("--skip-tokenization", action="store_true", help="Stop after creating vocab/merges")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be at least 1")
    if args.tokenize_chunk_mb <= 0:
        raise SystemExit("--tokenize-chunk-mb must be positive")

    train_text = args.data_dir / TRAIN_FILENAME
    valid_text = args.data_dir / VALID_FILENAME
    train_output = args.train_output or args.output_dir / "TinyStoriesV2-GPT4-train.npy"
    valid_output = args.valid_output or args.output_dir / "TinyStoriesV2-GPT4-valid.npy"

    if args.skip_download:
        missing = [str(path) for path in (train_text, valid_text) if not path.is_file()]
        if missing:
            raise SystemExit(f"Missing raw input file(s): {', '.join(missing)}")
        print("[download] Skipped; using existing local files")
    else:
        for filename, destination in ((TRAIN_FILENAME, train_text), (VALID_FILENAME, valid_text)):
            download_from_huggingface(
                filename,
                destination,
                repo_id=args.repo_id,
                revision=args.revision,
                endpoint=args.hf_endpoint,
                force=args.force or args.force_download,
            )

    if args.skip_bpe:
        vocab = _load_pickle(args.vocab_path)
        merges = _load_pickle(args.merges_path)
        print(f"[bpe] Skipped; loaded existing artifacts ({len(vocab):,} tokens, {len(merges):,} merges)")
    else:
        vocab, merges = ensure_bpe_tokenizer(
            train_text,
            args.vocab_path,
            args.merges_path,
            vocab_size=args.vocab_size,
            special_tokens=args.special_tokens,
            num_workers=args.num_workers,
            force=args.force or args.force_bpe,
        )

    if args.skip_tokenization:
        return

    chunk_size_bytes = max(1, int(args.tokenize_chunk_mb * 1024 * 1024))
    force_tokenize = args.force or args.force_tokenize
    train_tokens, _ = encode_text_file_to_npy(
        train_text,
        train_output,
        args.vocab_path,
        args.merges_path,
        vocab=vocab,
        special_tokens=args.special_tokens,
        num_workers=args.num_workers,
        chunk_size_bytes=chunk_size_bytes,
        force=force_tokenize,
    )
    valid_tokens, _ = encode_text_file_to_npy(
        valid_text,
        valid_output,
        args.vocab_path,
        args.merges_path,
        vocab=vocab,
        special_tokens=args.special_tokens,
        num_workers=args.num_workers,
        chunk_size_bytes=chunk_size_bytes,
        force=force_tokenize,
    )
    print(f"[done] train={train_tokens:,} tokens -> {train_output}")
    print(f"[done] valid={valid_tokens:,} tokens -> {valid_output}")


if __name__ == "__main__":
    main()
