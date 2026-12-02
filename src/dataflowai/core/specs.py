"""Model specifications. KV size is *derived* from the model, never chosen independently."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_params: float
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2

    @property
    def kv_bytes_per_token(self) -> int:
        # K and V, per layer, per KV head.
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.dtype_bytes

    @property
    def weight_bytes(self) -> int:
        return int(self.n_params * self.dtype_bytes)

    @property
    def attn_dim(self) -> int:
        return self.n_heads * self.head_dim


LLAMA_3_8B = ModelSpec("llama-3-8b", 8.03e9, n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128)
LLAMA_3_70B = ModelSpec("llama-3-70b", 70.6e9, n_layers=80, n_heads=64, n_kv_heads=8, head_dim=128)

MODELS: dict[str, ModelSpec] = {m.name: m for m in (LLAMA_3_8B, LLAMA_3_70B)}
