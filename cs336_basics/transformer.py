import torch
import torch.nn as nn
from einops import rearrange,einsum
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
        torch.nn.init.trunc_normal_(self.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)

    def forward(self, x: torch.Tensor):
        return einsum(self.weight, x, "out_features in_features, ... in_features -> ... out_features")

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
        nn.init.trunc_normal_(self.weight, mean=0.0, std=0.02, a=-0.04, b=0.04)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # TODO: use einops
        # 1. construct a one-hot matrix
        # 2. one-hot matrxi multiple weight
        # 3. return Tensor x D
        return self.weight[token_ids]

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
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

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
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype

        cos = self.cos[token_positions]  # (T, d_k/2) 或 (B, T, d_k/2)
        sin = self.sin[token_positions]

        if cos.dim() == 2:
            cos = cos[None, None, :, :]  # (1, 1, T, d_k/2)
            sin = sin[None, None, :, :]
        elif cos.dim() == 3:
            cos = cos[:, None, :, :]     # (B, 1, T, d_k/2)
            sin = sin[:, None, :, :]

        even = x[..., 0::2]  # (B, H, T, d_k/2)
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


def scaled_dot_product_attention(Q: Tensor, K: Tensor,
                                 V: Tensor, mask: Tensor | None=None):
    # 1. dot product to get scores
    scores = einsum(Q, K, "... q d_k, ... k d_k -> ... q k")

    # 2. scale the scores
    d_k = Q.shape[-1]
    scaled_scores = scores / (d_k ** 0.5)

    # if use mask
    if mask is not None:
        scaled_scores = scaled_scores.masked_fill(~mask, -float("inf"))

    # 3. normalization
    weight = softmax(scaled_scores, dim=-1)

    # 4. sum
    output = einsum(weight, V, "... q k, ... k d_v -> ... q d_v")
    return output 

class multihead_self_attention(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 theta: float = 10000.0,
                 max_seq_len: int = 2048,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
        ):
        super().__init__()
        self.d_k = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        self.rope = RoPE(theta=theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)).to(device)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: Tensor, token_position: Tensor | None=None):
        seq_len = x.size(-2)
        Q = self.q_proj(x) 
        K = self.k_proj(x) 
        V = self.v_proj(x) 

        # ... seq_len x d_k -> ... nums_heads seq_len d_k
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)

        if token_position is not None:
            # apply the RoPE to Q and K
            Q = self.rope(Q,token_position)
            K = self.rope(K,token_position)

        mask = self.causal_mask[:seq_len, :seq_len]
        attn = scaled_dot_product_attention(Q, K, V, mask)
        # ... nums_heads seq_len d_k -> ... seq_len d_k
        concat_attn = rearrange(attn, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)")

        output = self.output_proj(concat_attn)
        return output


class transformer_block(nn.Module):
    def __init__(self, d_model: int,
                 num_heads: int,
                 d_ff: int,
                 max_seq_len: int,
                 theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
        ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.attn = multihead_self_attention(d_model, num_heads, 
                                             theta, max_seq_len, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)
        
    def forward(self, x: Float[Tensor, " batch sequence_length d_model"],
                token_position: Tensor | None = None):
        x_orig = x.clone()
        # 1. normalization
        x_ln1 = self.ln1(x)
        # 2. multihead self attn
        x_attn = self.attn(x_ln1, token_position=token_position)
        # 3. residual connection
        x_res_conn = x_attn + x_orig

        x_orig = x_res_conn.clone()
        # 4. normalization
        x_ln2 = self.ln2(x_res_conn)
        # 5. position wise feed forward
        x_ffn = self.ffn(x_ln2)
        # 6. final residual connection
        output = x_ffn + x_orig
        return output
    

class transformer_lm(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 context_length: int,
                 d_model: int, 
                 num_layers: int,
                 num_heads: int,
                 d_ff: int,
                 rope_theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
        ):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                transformer_block(d_model, num_heads, d_ff,
                                  max_seq_len=context_length, theta=rope_theta, device=device, dtype=dtype)
                for _ in range(num_layers)
            ]
        )

        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: Tensor):
        # construct token_positions
        batch_shape = x.shape[:-1]
        seq_len = x.shape[-1]
        token_positions = torch.arange(seq_len, device=x.device)

        for _ in range(len(batch_shape)):
            token_positions = token_positions.unsqueeze(0)
        token_positions = token_positions.expand(*batch_shape, seq_len)

        # embedding
        x = self.token_embeddings(x)

        # apply transformer blocks
        for layer in self.layers:
            x = layer(x, token_position=token_positions)

        # normalization
        x = self.ln_final(x)

        # linear
        logits = self.lm_head(x)

        return logits 

    def _sample_top_p(self, probs: Tensor, top_p: float) -> Tensor:
        """Sample one token per batch row from nucleus (top-p) filtered distribution."""
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Keep tokens whose cumulative probability before them is <= top_p,
        # always keeping the most likely token.
        remove_mask = (cumulative_probs - sorted_probs) > top_p
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        sampled_indices = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_indices.gather(-1, sampled_indices).squeeze(-1)

    @torch.inference_mode()
    def generate(self,
                input_ids: Tensor,
                max_new_tokens: int,
                temperature: float = 1.0,
                top_p: float = 1.0,
                eos_token_id: int | None = None
        ):
        for _ in range(max_new_tokens):
            # Truncate to context length if needed (sliding window)
            context_length = self.layers[0].attn.causal_mask.shape[0]
            if input_ids.shape[1] > context_length:
                input_ids_cond = input_ids[:, -context_length:]
            else:
                input_ids_cond = input_ids

            logits: Float[Tensor, "batch seq_len vocab_size"] = self.forward(input_ids_cond)

            # Logits for the next last position, can we use einops here?
            next_token_logits: Float[Tensor, "batch vocab_size"] = logits[:, -1, :]

            if temperature == 0:  # Greedy
                next_tokens = next_token_logits.argmax(dim=-1)
            else:
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature

                probs: Float[Tensor, "batch vocab_size"] = torch.softmax(next_token_logits, dim=-1)

                if top_p < 1.0:
                    next_tokens = self._sample_top_p(probs, top_p)
                else:
                    next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

            input_ids = torch.cat([input_ids, next_tokens.unsqueeze(-1)], dim=-1)

            if eos_token_id is not None and (next_tokens == eos_token_id).all():
                break

        return input_ids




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

