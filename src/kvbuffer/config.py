from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelProfile:
    name: str
    vocab_size: int
    n_layers: int
    n_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    v_head_dim: int
    dtype: str = "float16"
    n_kv_heads: int | None = None
    hidden_size: int | None = None
    max_position_embeddings: int | None = None
    index_topk: int | None = None
    index_topk_freq: int | None = None
    revision: str | None = None

    @property
    def kv_width(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kv_width"] = self.kv_width
        return data


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    seq_len: int
    topk: int
    decode_steps: int
    buffer_size: int
    seed: int = 20260623
    history_steps: int = 0
    first_query_position: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulatorCosts:
    hit_cost: float = 1.0
    ddr_load_cost: float = 25.0
    eviction_cost: float = 2.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def deepseek_v3_mla_profile() -> ModelProfile:
    return ModelProfile(
        name="deepseek-v3-mla",
        vocab_size=129_280,
        n_layers=61,
        n_heads=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=128,
        dtype="float16",
    )


def glm52_dsa_profile() -> ModelProfile:
    return ModelProfile(
        name="zai-org/GLM-5.2",
        revision="f6142f127a14b58dc602592e996cd7d8ff139351",
        vocab_size=154_880,
        n_layers=78,
        n_heads=64,
        n_kv_heads=64,
        hidden_size=6144,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=256,
        max_position_embeddings=1_048_576,
        index_topk=2048,
        index_topk_freq=4,
        dtype="bfloat16",
    )


PRESETS: dict[str, DatasetPreset] = {
    "tiny": DatasetPreset(
        name="tiny",
        seq_len=4096,
        topk=128,
        decode_steps=64,
        buffer_size=512,
    ),
    "full": DatasetPreset(
        name="full",
        seq_len=131_072,
        topk=2048,
        decode_steps=512,
        buffer_size=8192,
    ),
    "glm52-128k": DatasetPreset(
        name="glm52-128k",
        seq_len=131_072,
        topk=2048,
        decode_steps=4096,
        history_steps=10,
        first_query_position=126_976,
        buffer_size=8192,
        seed=20260717,
    ),
}


def get_preset(name: str) -> DatasetPreset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        names = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown preset {name!r}; available presets: {names}") from exc
