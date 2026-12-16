import torch
from jaxtyping import Float, Int
from einops import rearrange, reduce
from torch import Tensor

def cross_entropy(inputs: Float[Tensor, " batch_size vocab_size"],
                  targets: Int[Tensor, " batch_size"]):
    # 1. find max logits for every token
    # 2. compute LogSumExp
    
    logits_flat: Float[Tensor, "batch_seq_flat vocab_size"] = rearrange(inputs, "... vocab_size -> (...) vocab_size")
    targets_flat: Float[Tensor, "batch_seq_flat"] = rearrange(targets, "... -> (...)")

    max_logits: Float[Tensor, "batch_seq_flat 1"] = reduce(
        logits_flat, "batch_seq_flat vocab_size -> batch_seq_flat 1", "max"
    )
    logits_shifted = logits_flat - max_logits
    log_sum_exp: Float[Tensor, "batch_seq_flat 1"] = torch.log(torch.exp(logits_shifted).sum(dim=-1, keepdim=True))

    log_probs: Float[Tensor, "batch_seq_flat vocab_size"] = logits_shifted - log_sum_exp

    batch_seq_size = logits_flat.shape[0]
    targets_log_probs: Float[Tensor, "batch_seq_flat"] = log_probs[torch.arange(batch_seq_size), targets_flat]

    loss = -targets_log_probs.mean()

    return loss