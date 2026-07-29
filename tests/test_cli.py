import json
import subprocess
import sys


def test_generate_inspect_and_simulate_cli_flow(tmp_path):
    dataset = tmp_path / "tiny"

    generate = subprocess.run(
        [
            sys.executable,
            "scripts/generate_dataset.py",
            "--preset",
            "tiny",
            "--output",
            str(dataset),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    generated = json.loads(generate.stdout)
    assert generated["preset"] == "tiny"
    assert generated["manifest"].endswith("manifest.json")
    assert (dataset / "manifest.json").exists()

    inspect = subprocess.run(
        [
            sys.executable,
            "scripts/inspect_token.py",
            "--dataset",
            str(dataset),
            "--position",
            "12",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    inspected = json.loads(inspect.stdout)
    assert inspected["position"] == 12
    assert "token_id" in inspected
    assert inspected["kv_shape"] == [576]

    simulate = subprocess.run(
        [
            sys.executable,
            "scripts/run_simulation.py",
            "--dataset",
            str(dataset),
            "--policy",
            "lru",
            "--buffer-size",
            "512",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    metrics = json.loads(simulate.stdout)
    assert metrics["total_requests"] == 8192
    assert 0.0 <= metrics["hit_rate"] <= 1.0

    simulate_backend = subprocess.run(
        [
            sys.executable,
            "scripts/run_simulation.py",
            "--dataset",
            str(dataset),
            "--policy",
            "lru",
            "--buffer-size",
            "512",
            "--backend",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    backend_metrics = json.loads(simulate_backend.stdout)
    assert backend_metrics["backend"] == "cpu"
    assert backend_metrics["total_requests"] == 8192
    assert 0.0 <= backend_metrics["hit_rate"] <= 1.0


def test_generate_dataset_cli_accepts_source_text(tmp_path):
    dataset = tmp_path / "tiny"
    source_text = tmp_path / "dialogue.txt"
    source_text.write_text(
        "ALGERNON. Did you hear what I was playing, Lane?\n\n"
        "LANE. I didn’t think it polite to listen, sir.\n",
        encoding="utf-8",
    )

    generate = subprocess.run(
        [
            sys.executable,
            "scripts/generate_dataset.py",
            "--preset",
            "tiny",
            "--output",
            str(dataset),
            "--source-text",
            str(source_text),
            "--source-kind",
            "play",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    generated = json.loads(generate.stdout)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    assert generated["source_kind"] == "play"
    assert manifest["source"]["path"].endswith("dialogue.txt")
