from pathlib import Path
import shutil

import pytest

import kvbuffer.atomic_directory as atomic_directory
from kvbuffer.atomic_directory import (
    DirectoryRecoveryError,
    activate_staged_directory,
    prepare_output,
)


def _write_directory(path: Path, filename: str, content: str) -> None:
    path.mkdir()
    (path / filename).write_text(content, encoding="utf-8")


def test_force_present_rejects_replaced_target_without_deleting_it(tmp_path):
    output = tmp_path / "output"
    _write_directory(output, "original.txt", "original")
    state = prepare_output(output, force=True)
    staged = tmp_path / "staged"
    _write_directory(staged, "new.txt", "staged")

    shutil.rmtree(output)
    _write_directory(output, "concurrent.txt", "keep me")

    with pytest.raises(FileExistsError, match="changed during build"):
        activate_staged_directory(staged, output, state)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert (staged / "new.txt").read_text(encoding="utf-8") == "staged"
    assert not list(tmp_path.glob(".output.backup-*"))


def test_force_absent_rejects_created_target_without_deleting_it(tmp_path):
    output = tmp_path / "output"
    state = prepare_output(output, force=True)
    staged = tmp_path / "staged"
    _write_directory(staged, "new.txt", "staged")

    _write_directory(output, "concurrent.txt", "keep me")

    with pytest.raises(FileExistsError, match="changed during build"):
        activate_staged_directory(staged, output, state)

    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert (staged / "new.txt").read_text(encoding="utf-8") == "staged"
    assert not list(tmp_path.glob(".output.backup-*"))


def test_atomic_no_replace_preserves_existing_destination(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    _write_directory(source, "source.txt", "source")
    _write_directory(destination, "destination.txt", "destination")

    with pytest.raises(FileExistsError):
        atomic_directory._rename_no_replace(source, destination)

    assert (source / "source.txt").read_text(encoding="utf-8") == "source"
    assert (
        destination / "destination.txt"
    ).read_text(encoding="utf-8") == "destination"


def test_activation_preserves_target_created_at_final_rename(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "output"
    _write_directory(output, "original.txt", "original")
    state = prepare_output(output, force=True)
    staged = tmp_path / "staged"
    _write_directory(staged, "new.txt", "staged")
    concurrent_identity = None

    def create_concurrent_target_then_fail(source, destination):
        nonlocal concurrent_identity
        assert Path(source) == staged
        assert Path(destination) == output
        output.mkdir()
        (output / "concurrent.txt").write_text("keep me", encoding="utf-8")
        concurrent_identity = atomic_directory.path_identity(output)
        raise FileExistsError("injected no-replace collision")

    monkeypatch.setattr(
        atomic_directory,
        "_rename_no_replace",
        create_concurrent_target_then_fail,
        raising=False,
    )

    with pytest.raises(DirectoryRecoveryError, match="recovery failed"):
        activate_staged_directory(staged, output, state)

    assert atomic_directory.path_identity(output) == concurrent_identity
    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert (staged / "new.txt").read_text(encoding="utf-8") == "staged"
    backups = list(tmp_path.glob(".output.backup-*"))
    assert len(backups) == 1
    assert (
        backups[0] / "original" / "original.txt"
    ).read_text(encoding="utf-8") == "original"


def test_restore_no_replace_collision_preserves_all_recovery_paths(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "output"
    _write_directory(output, "original.txt", "original")
    state = prepare_output(output, force=True)
    staged = tmp_path / "staged"
    _write_directory(staged, "new.txt", "staged")
    real_rename_no_replace = atomic_directory._rename_no_replace
    concurrent_identity = None

    def fail_activation(source, destination):
        nonlocal concurrent_identity
        if Path(source) == staged and Path(destination) == output:
            raise OSError("injected activation failure")
        if (
            Path(source).name == "original"
            and Path(destination) == output
        ):
            output.mkdir()
            concurrent_identity = atomic_directory.path_identity(output)
        return real_rename_no_replace(source, destination)

    monkeypatch.setattr(
        atomic_directory,
        "_rename_no_replace",
        fail_activation,
    )

    with pytest.raises(DirectoryRecoveryError, match="recovery failed"):
        activate_staged_directory(staged, output, state)

    assert atomic_directory.path_identity(output) == concurrent_identity
    assert list(output.iterdir()) == []
    assert (staged / "new.txt").read_text(encoding="utf-8") == "staged"
    backups = list(tmp_path.glob(".output.backup-*"))
    assert len(backups) == 1
    assert (
        backups[0] / "original" / "original.txt"
    ).read_text(encoding="utf-8") == "original"


def test_force_absent_target_created_between_activation_checks_is_preserved(
    tmp_path,
    monkeypatch,
):
    output = tmp_path / "output"
    state = prepare_output(output, force=True)
    staged = tmp_path / "staged"
    _write_directory(staged, "new.txt", "staged")
    real_lexists = atomic_directory.os.path.lexists
    activation_checks = 0
    concurrent_identity = None

    def create_target_after_first_activation_check(path):
        nonlocal activation_checks, concurrent_identity
        if Path(path) != output:
            return real_lexists(path)
        activation_checks += 1
        result = real_lexists(path)
        if activation_checks == 1:
            assert result is False
            output.mkdir()
            (output / "concurrent.txt").write_text(
                "keep me",
                encoding="utf-8",
            )
            concurrent_identity = atomic_directory.path_identity(output)
        return result

    monkeypatch.setattr(
        atomic_directory.os.path,
        "lexists",
        create_target_after_first_activation_check,
    )

    with pytest.raises(FileExistsError, match="recreated during activation"):
        activate_staged_directory(staged, output, state)

    assert atomic_directory.path_identity(output) == concurrent_identity
    assert (output / "concurrent.txt").read_text(encoding="utf-8") == "keep me"
    assert (staged / "new.txt").read_text(encoding="utf-8") == "staged"
    assert not list(tmp_path.glob(".output.backup-*"))
