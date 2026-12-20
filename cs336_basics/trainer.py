from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from cs336_basics.config import Config, flatten_config
from cs336_basics.training import (
    AdamW,
    clip_gradients,
    cosin_lr_schedule,
    cross_entropy,
    get_batch,
)
from cs336_basics.transformer import transformer_lm


def resolve_device(requested: str) -> str:
    """Resolve 'auto' and reject accelerators unavailable in this PyTorch build."""
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device auto or --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available; use --device auto or --device cpu")
    return str(device)


def resolve_dtype(requested: str, device: str) -> torch.dtype:
    """Use float32 for automatic mode so training works consistently on CPU and accelerators."""
    if requested == "auto":
        return torch.float32
    dtypes = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    if requested not in dtypes:
        raise ValueError(f"Unsupported dtype {requested!r}; choose from auto, float32, bfloat16, float16")
    if device == "cpu" and requested in {"bfloat16", "float16"}:
        print(f"[warning] {requested} on CPU can be slower or unsupported for some kernels; float32 is recommended")
    return dtypes[requested]


class Trainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = resolve_device(config.train.device)
        self.dtype = resolve_dtype(config.train.dtype, self.device)

        torch.manual_seed(config.train.seed)
        np.random.seed(config.train.seed)
        random.seed(config.train.seed)

        if self.device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")

        self.train_data = np.load(config.data.train_data_path, mmap_mode="r")
        self.val_data = np.load(config.data.val_data_path, mmap_mode="r")
        if self.train_data.ndim != 1 or self.val_data.ndim != 1:
            raise ValueError("Tokenized train and validation datasets must be one-dimensional .npy arrays")
        self._validate_config()
        print(f"Train data: {len(self.train_data):,} tokens ({config.data.train_data_path})")
        print(f"Validation data: {len(self.val_data):,} tokens ({config.data.val_data_path})")

        self.raw_model = transformer_lm(
            vocab_size=config.model.vocab_size,
            context_length=config.model.context_length,
            d_model=config.model.d_model,
            num_layers=config.model.num_layers,
            num_heads=config.model.num_head,
            d_ff=config.model.d_ff,
            rope_theta=config.model.theta,
            device=self.device,
            dtype=self.dtype,
        )
        self.model: torch.nn.Module = self.raw_model
        if config.train.compile:
            self.model = torch.compile(self.raw_model)

        num_params = sum(parameter.numel() for parameter in self.raw_model.parameters())
        print(
            f"Model: {num_params:,} parameters | device={self.device} | dtype={self.dtype} | "
            f"compile={config.train.compile}"
        )

        self.optimizer = AdamW(
            params=self.raw_model.parameters(),
            lr=config.optimizer.max_lr,
            betas=(config.optimizer.beta1, config.optimizer.beta2),
            eps=config.optimizer.eps,
            weight_decay=config.optimizer.weight_decay,
        )
        self.checkpoint_dir = Path(config.train.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.wandb_run = None
        self.iter_num = 0  # Number of completed optimizer updates.
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _validate_config(self) -> None:
        model = self.config.model
        data = self.config.data
        train = self.config.train
        optimizer = self.config.optimizer

        checks = {
            "d_model > 0": model.d_model > 0,
            "num_head > 0": model.num_head > 0,
            "d_model divisible by num_head": model.d_model % model.num_head == 0,
            "d_ff > 0": model.d_ff > 0,
            "num_layers > 0": model.num_layers > 0,
            "vocab_size > 0": model.vocab_size > 0,
            "context_length > 0": model.context_length > 0,
            "batch_size > 0": data.batch_size > 0,
            "max_iters > 0": train.max_iters > 0,
            "warmup_iters >= 0": train.warmup_iters >= 0,
            "gradient_accumulation_steps > 0": train.gradient_accumulation_steps > 0,
            "log_interval > 0": train.log_interval > 0,
            "eval_iters >= 0": train.eval_iters >= 0,
            "checkpoint_interval >= 0": train.checkpoint_interval >= 0,
            "max_lr > 0": optimizer.max_lr > 0,
            "min_lr >= 0": optimizer.min_lr >= 0,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"Invalid configuration: {', '.join(failed)}")
        if train.warmup_iters == train.max_iters and train.warmup_iters > 0:
            raise ValueError("warmup_iters must differ from max_iters so the cosine cycle has positive length")
        if len(self.train_data) <= model.context_length:
            raise ValueError("Training data must contain more tokens than context_length")
        if len(self.val_data) <= model.context_length:
            raise ValueError("Validation data must contain more tokens than context_length")

    def get_lr(self) -> float:
        return cosin_lr_schedule(
            self.iter_num,
            max_learning_rate=self.config.optimizer.max_lr,
            min_learning_rate=self.config.optimizer.min_lr,
            warmup_iters=self.config.train.warmup_iters,
            cosine_cycle_iters=self.config.train.max_iters,
        )

    def set_lr(self, lr: float) -> None:
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def _checkpoint_payload(self) -> dict[str, object]:
        return {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "iteration": self.iter_num,
            "best_val_loss": self.best_val_loss,
            "patience_counter": self.patience_counter,
            "config": flatten_config(self.config),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        if path is None:
            destination = self.checkpoint_dir / f"checkpoint_{self.iter_num}.pt"
        else:
            destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        try:
            torch.save(self._checkpoint_payload(), temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"[checkpoint] Saved iteration {self.iter_num} to {destination}")
        return destination

    def load(self, path: str | os.PathLike[str]) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.iter_num = int(checkpoint["iteration"])
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        self.patience_counter = int(checkpoint.get("patience_counter", 0))
        rng_state = checkpoint.get("rng_state")
        if rng_state is not None:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if rng_state.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        print(
            f"[checkpoint] Resumed {path} at iteration {self.iter_num} "
            f"(best_val_loss={self.best_val_loss:.4f})"
        )

    def _log_wandb(self, values: dict[str, float], step: int) -> None:
        if self.wandb_run is not None:
            self.wandb_run.log(values, step=step)

    def _train_step(self) -> tuple[float, float, float]:
        self.model.train()
        lr = self.get_lr()
        self.set_lr(lr)
        self.optimizer.zero_grad(set_to_none=True)

        accumulation_steps = self.config.train.gradient_accumulation_steps
        total_loss = 0.0
        for _ in range(accumulation_steps):
            inputs, targets = get_batch(
                self.train_data,
                batch_size=self.config.data.batch_size,
                context_length=self.config.model.context_length,
                device=self.device,
            )
            logits = self.model(inputs)
            loss = cross_entropy(logits, targets)
            (loss / accumulation_steps).backward()
            total_loss += float(loss.detach().float().item())

        grad_norm = clip_gradients(self.raw_model.parameters(), self.config.optimizer.grad_clip)
        self.optimizer.step()
        return total_loss / accumulation_steps, float(grad_norm.item()), lr

    @torch.no_grad()
    def estimate_loss(self) -> dict[str, float]:
        """Evaluate on fixed random batches so validation numbers are comparable across checks."""
        if self.config.train.eval_iters <= 0:
            return {}

        self.model.eval()
        rng_state = np.random.get_state()
        np.random.seed(self.config.train.eval_seed)
        losses: dict[str, float] = {}
        try:
            for split, data in (("train", self.train_data), ("val", self.val_data)):
                total_loss = 0.0
                for _ in range(self.config.train.eval_iters):
                    inputs, targets = get_batch(
                        data,
                        batch_size=self.config.data.batch_size,
                        context_length=self.config.model.context_length,
                        device=self.device,
                    )
                    logits = self.model(inputs)
                    loss = cross_entropy(logits, targets)
                    total_loss += float(loss.detach().float().item())
                losses[split] = total_loss / self.config.train.eval_iters
        finally:
            np.random.set_state(rng_state)
            self.model.train()
        return losses

    def train(self) -> None:
        train_config = self.config.train
        if self.iter_num >= train_config.max_iters:
            print(f"Already reached iteration {self.iter_num} >= max_iters={train_config.max_iters}")
            return

        tokens_per_step = (
            self.config.data.batch_size
            * train_config.gradient_accumulation_steps
            * self.config.model.context_length
        )
        print(
            f"Starting training at iteration {self.iter_num} | target={train_config.max_iters} | "
            f"tokens/update={tokens_per_step:,} | device={self.device} | dtype={self.dtype}"
        )

        run_start = time.perf_counter()
        last_log_time = run_start
        tokens_since_log = 0
        stopped_early = False

        while self.iter_num < train_config.max_iters:
            loss, grad_norm, lr = self._train_step()
            self.iter_num += 1
            tokens_since_log += tokens_per_step

            should_log = (
                self.iter_num == 1
                or self.iter_num % train_config.log_interval == 0
                or self.iter_num == train_config.max_iters
            )
            if should_log:
                now = time.perf_counter()
                log_elapsed = max(now - last_log_time, 1e-9)
                tokens_per_second = tokens_since_log / log_elapsed
                print(
                    f"iter {self.iter_num:>7,}/{train_config.max_iters:,} | loss {loss:.4f} | "
                    f"lr {lr:.3e} | grad_norm {grad_norm:.3f} | {tokens_per_second:,.0f} tok/s | "
                    f"elapsed {now - run_start:.1f}s"
                )
                self._log_wandb(
                    {
                        "train/loss": loss,
                        "train/lr": lr,
                        "train/grad_norm": grad_norm,
                        "train/tokens_per_second": tokens_per_second,
                    },
                    step=self.iter_num,
                )
                tokens_since_log = 0
                last_log_time = now

            should_evaluate = (
                train_config.eval_interval > 0
                and train_config.eval_iters > 0
                and (
                    self.iter_num % train_config.eval_interval == 0
                    or self.iter_num == train_config.max_iters
                )
            )
            if should_evaluate:
                losses = self.estimate_loss()
                val_loss = losses["val"]
                print(
                    f"[eval] iter {self.iter_num:,} | train_loss {losses['train']:.4f} | "
                    f"val_loss {val_loss:.4f}"
                )
                self._log_wandb(
                    {"eval/train_loss": losses["train"], "eval/val_loss": val_loss},
                    step=self.iter_num,
                )

                if train_config.early_stopping_patience > 0 and self.iter_num >= train_config.warmup_iters:
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.patience_counter = 0
                        self.save(self.checkpoint_dir / "checkpoint_best.pt")
                    else:
                        self.patience_counter += 1
                        print(
                            f"[early-stop] No improvement for {self.patience_counter}/"
                            f"{train_config.early_stopping_patience} evaluations"
                        )
                        if self.patience_counter >= train_config.early_stopping_patience:
                            print(
                                f"[early-stop] Stopping at iteration {self.iter_num}; "
                                f"best_val_loss={self.best_val_loss:.4f}"
                            )
                            stopped_early = True

            if (
                train_config.checkpoint_interval > 0
                and self.iter_num % train_config.checkpoint_interval == 0
                and self.iter_num < train_config.max_iters
            ):
                self.save()

            if stopped_early:
                break

        self.save(self.checkpoint_dir / "checkpoint_final.pt")
        total_elapsed = time.perf_counter() - run_start
        print(
            f"Training complete: {self.iter_num:,} iterations in {total_elapsed:.1f}s "
            f"({'early stopped' if stopped_early else 'finished'})"
        )
