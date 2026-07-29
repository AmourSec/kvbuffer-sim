import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from kvbuffer.config import deepseek_v3_mla_profile, get_preset
from kvbuffer.dataset import DatasetReader, generate_dataset


def test_generate_dataset_creates_manifest_declared_files(tmp_path):
    output = tmp_path / "tiny"
    preset = get_preset("tiny")
    profile = deepseek_v3_mla_profile()

    generate_dataset(output, preset=preset, profile=profile)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["manifest"] == "manifest.json"
    for relative_path in manifest["files"].values():
        assert (output / relative_path).exists()

    tokens = np.load(output / "tokens.npy", allow_pickle=False)
    token_index = np.load(output / "token_index.npy", allow_pickle=False)

    assert tokens.shape == (preset.seq_len,)
    assert token_index.shape == (preset.seq_len,)
    assert manifest["preset"]["topk"] == preset.topk
    assert manifest["model"]["kv_width"] == profile.kv_width


def test_generate_dataset_can_use_source_text_file(tmp_path):
    output = tmp_path / "tiny"
    source_text = tmp_path / "earnest.txt"
    source_text.write_text(
        """
ALGERNON. Did you hear what I was playing, Lane?

LANE. I didn’t think it polite to listen, sir.
""",
        encoding="utf-8",
    )

    generate_dataset(
        output,
        preset=get_preset("tiny"),
        profile=deepseek_v3_mla_profile(),
        source_text=source_text,
        source_kind="play",
    )

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["kind"] == "play"
    assert manifest["source"]["path"].endswith("earnest.txt")
    lines = (output / "text.jsonl").read_text(encoding="utf-8").splitlines()
    assert '"role": "ALGERNON"' in lines[0]
    assert "Did you hear what I was playing" in lines[0]


def test_dataset_reader_returns_token_metadata_kv_and_requests(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    with DatasetReader(output) as reader:
        assert reader.schema_version == 1
        assert reader.logical_dtype == "float16"
        assert set(reader.requests.files) == {
            "positions",
            "weights",
            "query_positions",
        }
        assert isinstance(reader.token_id(0), int)
        record = reader.token_record(0)
        assert record["position"] == 0
        assert "piece" not in record
        assert record["role"] in {"system", "user", "assistant"}
        assert reader.kv(0).shape == (reader.model_profile.kv_width,)
        assert reader.request_positions(0).shape == (reader.preset.topk,)


def test_dataset_reader_keeps_legacy_v1_manifests_readable(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("history_steps", "first_query_position"):
        manifest["preset"].pop(name)
    for name in (
        "n_kv_heads",
        "hidden_size",
        "max_position_embeddings",
        "index_topk",
        "index_topk_freq",
        "revision",
    ):
        manifest["model"].pop(name)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with DatasetReader(output) as reader:
        assert reader.schema_version == 1
        assert reader.preset.history_steps == 0
        assert reader.preset.first_query_position is None
        assert reader.model_profile.revision is None
        assert reader.token_id(0) == int(reader.tokens[0])


@pytest.mark.parametrize("unsafe_path", ["/tmp/tokens.npy", "../tokens.npy"])
def test_v1_reader_rejects_unsafe_manifest_paths(tmp_path, unsafe_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["tokens"] = unsafe_path
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="safe canonical relative path"):
        DatasetReader(output)


def test_v1_reader_rejects_file_symlink(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    token_path = output / "tokens.npy"
    external = tmp_path / "external-tokens.npy"
    shutil.copy2(token_path, external)
    token_path.unlink()
    token_path.symlink_to(external)

    with pytest.raises(ValueError, match="symlink"):
        DatasetReader(output)


def test_v1_reader_rejects_parent_symlink(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    external = tmp_path / "external"
    external.mkdir()
    shutil.copy2(output / "tokens.npy", external / "tokens.npy")
    (output / "linked").symlink_to(external, target_is_directory=True)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["tokens"] = "linked/tokens.npy"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="symlink"):
        DatasetReader(output)


def test_v1_reader_rejects_junction_component(tmp_path, monkeypatch):
    import kvbuffer.dataset as dataset_module

    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    junction_path = output / "tokens.npy"
    monkeypatch.setattr(
        dataset_module,
        "_path_is_junction",
        lambda path: Path(path) == junction_path,
    )

    with pytest.raises(ValueError, match="junction"):
        DatasetReader(output)


def test_dataset_reader_rejects_out_of_range_position(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    reader = DatasetReader(output)

    with pytest.raises(IndexError, match="position out of range"):
        reader.token_id(reader.preset.seq_len)


def test_dataset_reader_rejects_invalid_tokens_shape(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    np.save(output / "tokens.npy", np.zeros((2, 2), dtype=np.uint32))

    with pytest.raises(ValueError, match="tokens shape"):
        DatasetReader(output)


def test_dataset_reader_rejects_invalid_tokens_dtype(tmp_path):
    output = tmp_path / "tiny"
    preset = get_preset("tiny")
    generate_dataset(output, preset=preset, profile=deepseek_v3_mla_profile())
    np.save(output / "tokens.npy", np.zeros((preset.seq_len,), dtype=np.float32))

    with pytest.raises(ValueError, match="tokens dtype"):
        DatasetReader(output)


def test_dataset_reader_rejects_requests_missing_keys(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    np.savez_compressed(output / "requests.npz", positions=np.zeros((1, 1), dtype=np.int32))

    with pytest.raises(ValueError, match="requests.npz missing keys"):
        DatasetReader(output)


def test_dataset_reader_rejects_invalid_request_positions_dtype(tmp_path):
    output = tmp_path / "tiny"
    preset = get_preset("tiny")
    generate_dataset(output, preset=preset, profile=deepseek_v3_mla_profile())
    np.savez_compressed(
        output / "requests.npz",
        positions=np.zeros((preset.decode_steps, preset.topk), dtype=np.int64),
        weights=np.zeros((preset.decode_steps, preset.topk), dtype=np.float32),
        query_positions=np.zeros((preset.decode_steps,), dtype=np.int32),
    )

    with pytest.raises(ValueError, match="positions dtype"):
        DatasetReader(output)


def test_dataset_reader_rejects_trailing_kv_cache_bytes(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    with (output / "kv_cache.dat").open("ab") as handle:
        handle.write(b"extra")

    with pytest.raises(ValueError, match="kv_cache size"):
        DatasetReader(output)


def test_dataset_reader_rejects_request_positions_out_of_range(tmp_path):
    output = tmp_path / "tiny"
    preset = get_preset("tiny")
    generate_dataset(output, preset=preset, profile=deepseek_v3_mla_profile())
    with np.load(output / "requests.npz", allow_pickle=False) as requests:
        positions = np.array(requests["positions"], copy=True)
        weights = np.array(requests["weights"], copy=True)
        query_positions = np.array(requests["query_positions"], copy=True)
    positions[0, 0] = preset.seq_len
    np.savez_compressed(
        output / "requests.npz",
        positions=positions,
        weights=weights,
        query_positions=query_positions,
    )

    with pytest.raises(ValueError, match="request positions range"):
        DatasetReader(output)


def test_dataset_reader_rejects_query_positions_out_of_range(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())
    with np.load(output / "requests.npz", allow_pickle=False) as requests:
        positions = np.array(requests["positions"], copy=True)
        weights = np.array(requests["weights"], copy=True)
        query_positions = np.array(requests["query_positions"], copy=True)
    query_positions[0] = -1
    np.savez_compressed(
        output / "requests.npz",
        positions=positions,
        weights=weights,
        query_positions=query_positions,
    )

    with pytest.raises(ValueError, match="query positions range"):
        DatasetReader(output)


def test_dataset_reader_context_manager_closes_resources(tmp_path):
    output = tmp_path / "tiny"
    generate_dataset(output, preset=get_preset("tiny"), profile=deepseek_v3_mla_profile())

    with DatasetReader(output) as reader:
        assert isinstance(reader.token_id(0), int)
        assert reader.requests["positions"].shape == (reader.preset.decode_steps, reader.preset.topk)

    assert reader.requests is None
    assert reader.kv_cache is None
    with pytest.raises(RuntimeError, match="closed"):
        reader.token_id(0)
    with pytest.raises(RuntimeError, match="closed"):
        reader.token_record(0)
    with pytest.raises(RuntimeError, match="closed"):
        reader.kv(0)
    with pytest.raises(RuntimeError, match="closed"):
        reader.request_positions(0)
