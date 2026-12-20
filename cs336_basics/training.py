from __future__ import annotations

import os
import typing
import torch
import math
import numpy as np
from collections.abc import Callable, Iterable
from jaxtyping import Float, Int
from einops import rearrange, reduce
from torch import Tensor

def cross_entropy(inputs: Float[Tensor, " batch_size vocab_size"],
                  targets: Int[Tensor, " batch_size"]):
    # 1. find max logits for every token
    # 2. compute LogSumExp
    
    logits_flat: Float[Tensor, "batch_seq_flat vocab_size"] = rearrange(inputs, "... vocab_size -> (...) vocab_size").float()
    targets_flat = rearrange(targets, "... -> (...)")

    max_logits: Float[Tensor, "batch_seq_flat 1"] = reduce(
        logits_flat, "batch_seq_flat vocab_size -> batch_seq_flat 1", "max"
    )
    logits_shifted = logits_flat - max_logits
    log_sum_exp: Float[Tensor, "batch_seq_flat 1"] = torch.log(torch.exp(logits_shifted).sum(dim=-1, keepdim=True))

    log_probs: Float[Tensor, "batch_seq_flat vocab_size"] = logits_shifted - log_sum_exp

    batch_seq_size = logits_flat.shape[0]
    targets_log_probs = log_probs[
        torch.arange(batch_seq_size, device=logits_flat.device), targets_flat
    ]

    loss = -targets_log_probs.mean()

    return loss

class SGC(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t+1)*grad
                state["t"] = t + 1

        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr = 1e-3, betas=(0.9, 0.999),
                 eps = 1e-8, weight_decay = 0.01):
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 value: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 value: {betas[1]}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid epsilon value: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay 
        }
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad.data
                state = self.state[p]

                # Initialize state
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                m = state["m"]
                v = state["v"]
                state["t"] = state.get("t", 0) + 1
                t = state["t"]

                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                alpha_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t)

                p.data.addcdiv_(m, v.sqrt() + eps, value=-alpha_t)
                p.data.add_(p.data, alpha=-lr * weight_decay)

        return loss

def cosin_lr_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate
    elif it <= cosine_cycle_iters:
        return min_learning_rate + 0.5 * (
            1 + math.cos((it - warmup_iters) * math.pi / (cosine_cycle_iters - warmup_iters))
            ) * (max_learning_rate - min_learning_rate)
    return min_learning_rate 

def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 1e-6
    grads = [p.grad for p in parameters if p.grad is not None]

    if len(grads) == 0:
        return torch.tensor(0.0)

    total_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in grads]), 2)

    if total_norm > max_l2_norm:
        for g in grads:
            g.detach().mul_(max_l2_norm / (total_norm + eps))

    return total_norm

def save_checkpoint(model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    iteration: int,
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration}, out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint["iteration"]

def get_batch(x: np.ndarray,
              batch_size: int,
              context_length: int,
              device: torch.device | str):
    if len(x) <= context_length:
        raise ValueError(f"Dataset has {len(x)} tokens, must be longer than context_length={context_length}")
    max_start_index = len(x) - context_length
    start_indices = np.random.randint(0, max_start_index, size=batch_size)

    inputs = np.stack([x[i : i + context_length] for i in start_indices])
    inputs = torch.tensor(inputs, dtype=torch.long, device=device)

    targets = np.stack([x[i + 1 : i + context_length + 1] for i in start_indices])
    targets = torch.tensor(targets, dtype=torch.long, device=device)

    return inputs, targets
