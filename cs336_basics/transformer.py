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