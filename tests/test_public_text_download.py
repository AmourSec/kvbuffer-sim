import json
import subprocess
import sys
from pathlib import Path

from scripts.download_public_text import PUBLIC_TEXT_SOURCES


def test_public_text_sources_include_dialogue_heavy_default():
    earnest = PUBLIC_TEXT_SOURCES["earnest"]

    assert earnest["title"] == "The Importance of Being Earnest"
    assert earnest["source_kind"] == "play"
    assert earnest["url"].startswith("https://www.gutenberg.org/files/844/")


def test_download_public_text_lists_sources_without_network():
    result = subprocess.run(
        [sys.executable, "scripts/download_public_text.py", "--list"],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert "earnest" in payload
    assert payload["earnest"]["source_kind"] == "play"


def test_build_public_text_dataset_shell_script_invokes_download_and_generation():
    script = Path("scripts/build_public_text_dataset.sh")

    assert script.exists()
    content = script.read_text(encoding="utf-8")
    assert "python scripts/download_public_text.py" in content
    assert "python scripts/generate_dataset.py" in content
    assert "--source-text" in content
    assert "--source-kind" in content
