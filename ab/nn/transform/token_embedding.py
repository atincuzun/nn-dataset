"""Variable-length token IDs -> dense, fixed-width token embeddings.

Unlike ``BagOfBytes`` (a sparse byte-frequency count vector padded with zeros),
this transform uses an explicit token-embedding table and pools the embeddings
of all non-padding tokens into one dense vector.  The feature width is
configurable (e.g. 257 for standard NN-dataset models, 2048 for the RandNN
gates), and the embedding table is fixed and deterministic so the transform is
independent of the downstream network architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Token IDs -> mean-pooled dense token embeddings of width ``embed_dim``.

    Token ID 0 is reserved for padding and maps to the zero vector. Token IDs
    1..num_tokens-1 (default 1..256 for the UTF-8-byte-encoded prompts) use
    deterministic unit-norm embeddings. The pooled vector is L2-normalised by
    default so feature scale does not depend on prompt length or feature width.
    """

    def __init__(
        self,
        embed_dim: int = 257,
        *,
        vocab: int | None = None,
        num_tokens: int = 257,
        seed: int = 0,
        normalize: bool = True,
        pooling: str = "mean",
    ):
        super().__init__()
        if vocab is not None:
            embed_dim = int(vocab)
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        if num_tokens <= 1:
            raise ValueError("num_tokens must be greater than 1")
        if pooling not in ("mean", "sum"):
            raise ValueError("pooling must be 'mean' or 'sum'")
        self.embed_dim = int(embed_dim)
        self.num_tokens = int(num_tokens)
        self.seed = int(seed)
        self.normalize = bool(normalize)
        self.pooling = pooling
        self.feature_shape = (self.embed_dim,)

        table = torch.zeros(self.num_tokens, self.embed_dim, dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.seed)
        weights = torch.randn(self.num_tokens - 1, self.embed_dim, generator=generator, dtype=torch.float32)
        weights = weights / weights.norm(dim=1, keepdim=True).clamp_min(1e-12)
        table[1:] = weights

        self.embedding = nn.Embedding(self.num_tokens, self.embed_dim, padding_idx=0)
        with torch.no_grad():
            self.embedding.weight.copy_(table)
        self.embedding.weight.requires_grad_(False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(ids):
            ids = torch.as_tensor(ids)
        flat = ids.reshape(-1).to(dtype=torch.long)
        valid = flat[(flat > 0) & (flat < self.num_tokens)]
        if valid.numel() == 0:
            return torch.zeros(self.embed_dim, dtype=self.embedding.weight.dtype)
        embedded = self.embedding(valid)
        pooled = embedded.sum(dim=0) if self.pooling == "sum" else embedded.mean(dim=0)
        if self.normalize:
            pooled = pooled / pooled.norm().clamp_min(1e-12)
        return pooled

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return self.forward(ids)


def token_embedding(embed_dim: int = 257, **kwargs) -> TokenEmbedding:
    """Convenience factory mirroring ``bag_of_bytes(vocab=...)``."""
    return TokenEmbedding(embed_dim=embed_dim, **kwargs)


# Resolved by name from ab.nn.util.Loader.load_dataset (get_obj(..., 'transform')).
transform = TokenEmbedding()
