from dataclasses import FrozenInstanceError

import pytest

from kvbuffer.config import (
    DatasetPreset,
    ModelProfile,
    SimulatorCosts,
    deepseek_v3_mla_profile,
    get_preset,
)


def test_deepseek_profile_uses_public_v3_like_defaults():
    profile = deepseek_v3_mla_profile()

    assert profile.name == "deepseek-v3-mla"
    assert profile.vocab_size == 129_280
    assert profile.n_layers == 61
    assert profile.n_heads == 128
    assert profile.kv_lora_rank == 512
    assert profile.qk_rope_head_dim == 64
    assert profile.v_head_dim == 128
    assert profile.kv_width == 576
    assert profile.dtype == "float16"


def test_model_profile_to_dict_includes_kv_width():
    profile = deepseek_v3_mla_profile()

    assert profile.to_dict()["kv_width"] == 576


def test_config_dataclasses_are_frozen():
    profile = deepseek_v3_mla_profile()
    preset = get_preset("tiny")
    costs = SimulatorCosts()

    with pytest.raises(FrozenInstanceError):
        profile.name = "changed"
    with pytest.raises(FrozenInstanceError):
        preset.seq_len = 1
    with pytest.raises(FrozenInstanceError):
        costs.hit_cost = 0.0


def test_dataset_presets_include_tiny_and_full():
    tiny = get_preset("tiny")
    full = get_preset("full")

    assert isinstance(tiny, DatasetPreset)
    assert tiny.seq_len == 4096
    assert tiny.topk == 128
    assert tiny.decode_steps == 64
    assert tiny.buffer_size == 512
    assert full.seq_len == 131_072
    assert full.topk == 2048
    assert full.decode_steps == 512
    assert full.buffer_size == 8192


def test_get_preset_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset("large-but-not-defined")


def test_simulator_cost_defaults_are_positive():
    costs = SimulatorCosts()

    assert costs.hit_cost > 0
    assert costs.ddr_load_cost > costs.hit_cost
    assert costs.eviction_cost >= 0
