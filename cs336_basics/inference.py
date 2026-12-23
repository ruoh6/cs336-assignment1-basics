from pathlib import Path

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import transformer_lm

REPO_ROOT = Path(__file__).resolve().parent.parent

# Model config - match training
MODEL_CONFIG = {
    "d_model": 512,
    "num_heads": 16,
    "d_ff": 1344,
    "num_layers": 4,
    "rope_theta": 10000.0,
    "vocab_size": 10000,
    "context_length": 256,
}


def find_checkpoint() -> Path:
    checkpoint_dir = REPO_ROOT / "checkpoints"
    for name in ("checkpoint_final.pt", "checkpoint_best.pt"):
        path = checkpoint_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")


def main():
    device = "cpu"  # Somehow mps is hanging

    tokenizer = Tokenizer.from_files(
        vocab_filepath=str(REPO_ROOT / "results" / "TinyStoriesV2-GPT4-train_vocab.pkl"),
        merges_filepath=str(REPO_ROOT / "results" / "TinyStoriesV2-GPT4-train_merges.pkl"),
        special_tokens=["<|endoftext|>"],
    )
    eos_token_id = tokenizer.inverse_vocab[b"<|endoftext|>"]

    model = transformer_lm(**MODEL_CONFIG, device=device, dtype=torch.float32)

    checkpoint_path = find_checkpoint()
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except RuntimeError as e:
        raise RuntimeError(
            f"Failed to read checkpoint {checkpoint_path}: the file is corrupted or truncated. "
            "Retrain or restore a complete checkpoint, then rerun inference."
        ) from e
    # Strip "_orig_mod." prefix from keys (from torch.compile)
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state_dict)
    model.eval()

    print(f"Loaded model with {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Device: {device}")
    print("-" * 50)

    prompt = "your name"
    input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)

    # Generate with different settings
    for temp, top_p in [(0.7, 0.9), (1.0, 1.0), (0.0, 1.0)]:
        print(f"\n=== Temperature: {temp}, Top-p: {top_p} ===")

        output_ids = model.generate(
            input_ids,
            max_new_tokens=256,
            temperature=temp,
            top_p=top_p,
            eos_token_id=eos_token_id,
        )

        generated_text = tokenizer.decode(output_ids[0].tolist())
        print(generated_text)
        print(f"\nTokens generated: {output_ids.shape[1]}")


if __name__ == "__main__":
    main()