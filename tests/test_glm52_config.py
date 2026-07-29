from kvbuffer.config import glm52_dsa_profile, get_preset


def test_glm52_profile_matches_pinned_official_config():
    profile = glm52_dsa_profile()

    assert profile.name == "zai-org/GLM-5.2"
    assert profile.revision == "f6142f127a14b58dc602592e996cd7d8ff139351"
    assert profile.vocab_size == 154_880
    assert profile.n_layers == 78
    assert profile.n_heads == 64
    assert profile.n_kv_heads == 64
    assert profile.hidden_size == 6144
    assert profile.kv_lora_rank == 512
    assert profile.qk_rope_head_dim == 64
    assert profile.v_head_dim == 256
    assert profile.kv_width == 576
    assert profile.index_topk == 2048
    assert profile.index_topk_freq == 4
    assert profile.max_position_embeddings == 1_048_576
    assert profile.dtype == "bfloat16"


def test_glm52_128k_preset_has_history_and_consecutive_queries():
    preset = get_preset("glm52-128k")

    assert preset.seq_len == 131_072
    assert preset.topk == 2048
    assert preset.decode_steps == 4096
    assert preset.history_steps == 10
    assert preset.first_query_position == 126_976
    assert preset.buffer_size == 8192
