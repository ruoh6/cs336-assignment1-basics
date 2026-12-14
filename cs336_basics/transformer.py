import torch
import torch.nn as nn
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

class Linear(nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.weight: Float[Tensor, "out_features in_features"] = nn.Parameter(
            torch.empty((out_features, in_features),device=device, dtype=dtype)
        )
        torch.nn.init.trunc_normal_(self.weight)

    def forward(self, x: torch.Tensor):
        # TODO: use einops
        return x @ self.weight.T

class Embedding(nn.Module):
    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
        ):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # TODO: use einops
        # 1. construct a one-hot matrix
        # 2. one-hot matrxi multiple weight
        # 3. return Tensor x D
        return torch.eye(self.weight.shape[0])[token_ids] @ self.weight

class RMSNorm(nn.Module):
    def __init__(self,
                 d_model: int,
                 eps: float = 1e-5,
                 device: torch.device | None=None,
                 dtype: torch.dtype | None=None
        ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model,device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # For each row data:
        # 1. compute a sum square row data
        # 2. devided by d_model
        # 3. pluse a eps and extract the square root, get rms value
        # 4. each data devided by rms value
        in_dtype = x.dtype
        x = x.to(torch.float32)
        result = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

        return result.to(in_dtype)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self,
                 d_model: int,
                 d_ff: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
        ):
        super().__init__()
        self.w1 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w2 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w3 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # silu
        gate = self.w1(x)
        gates = silu(gate)

        # glu
        value = self.w3(x)
        hidden = gates * value
        result = self.w2(hidden)
        return result

def get_cos_sin_cache(theta_base: float, d_k: int, max_seq_len: int, 
                      device) -> tuple[Float[Tensor, "max_seq_len d_k // 2"], Float[Tensor, "max_seq_len d_k // 2"]]:
    j = torch.arange(0, d_k // 2, device=device)
    in_freqs = theta_base ** (-2 * j / d_k)
    thetas = torch.outer(
        torch.arange(max_seq_len, device=device),
        in_freqs
    )
    return thetas.cos(), thetas.sin()


class RoPE(nn.Module):
    def __init__(self,
                 theta: float,
                 d_k: int,
                 max_seq_len: int,
                 device: torch.device | None = None
        ):
        super().__init__()
        # TODO: cos cache and sin cache will have two dimension(max_seq_len x d_k/2)
        cos, sin = get_cos_sin_cache(theta_base=theta, d_k=d_k, max_seq_len=max_seq_len, device=device)
        self.register_buffer("cos", cos, False)
        self.register_buffer("sin", sin, False)


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype

        cos = self.cos[token_positions]
        sin = self.sin[token_positions]

        # TODO: use einops
        even = x[..., 0::2]
        odd = x[..., 1::2]

        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos

        merged = torch.stack([rotated_even, rotated_odd], dim=-1)
        merged = merged.reshape(x.shape)
        return merged.to(in_dtype)


def softmax(x: Tensor, dim: int):
    x = x - x.max(dim=dim, keepdim=True).values
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)

if __name__ == "__main__":
    linear = Linear(in_features=2, out_features=3)
    linear.weight.data = torch.tensor([[1.0, 2.0],
                                    [3.0, 4.0],
                                    [5.0, 6.0]])
    x = torch.tensor([[1.0, 1.0],
                    [2.0, 0.0]])
    y = linear(x)
    print(y)

    embedding = Embedding(5,5)
    input = torch.tensor([1,3,0])
    print(embedding.weight)
    output = embedding(input)
    print(output)

    # rmsnorm 
    print("rmsnorm test")
    B, S, D = 2, 3, 4
    x = torch.arange(B * S * D).reshape(B, S, D).float()
    print(x)
    rms = RMSNorm(D)
    result = rms(x)
    print(result)

    # swiglu
    swiglu = SwiGLU(d_model=4,d_ff=8)
    print(swiglu.w1.shape)

