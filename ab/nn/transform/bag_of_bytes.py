"""Fixed-width float features for token-id datasets.

The byte-vocabulary bag is deterministic and carries no parameters, so a
network that receives these features does not need to embed the input itself.
Prompts stay in their encoded form in the dataset; this transform is what a
model sees when a loader is asked for feature inputs.
"""

import torch


class BagOfBytes:
    """Token ids -> counts over the byte vocabulary, excluding padding."""

    def __init__(self, vocab: int = 257, dtype: torch.dtype = torch.float32):
        self.vocab = int(vocab)
        self.dtype = dtype
        self.feature_shape = (self.vocab,)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).long()
        counts = torch.zeros(self.vocab, dtype=self.dtype)
        valid = flat[(flat > 0) & (flat < self.vocab)]
        if valid.numel():
            counts.scatter_add_(0, valid, torch.ones_like(valid, dtype=self.dtype))
        return counts


def bag_of_bytes(vocab: int = 257):
    """Convenience factory for loader(transform_fn=..., task=...)."""
    return BagOfBytes(vocab=vocab)


# Resolved by name from ab.nn.util.Loader.load_dataset (get_obj(..., 'transform')).
transform = BagOfBytes()
