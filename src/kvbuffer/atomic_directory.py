from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import shutil
import sys
import tempfile

from kvbuffer.dataset_integrity import path_is_junction as _path_is_junction


class DirectoryActivationCommittedError(RuntimeError):
    """The new directory is active, but the old backup could not be removed."""


class DirectoryRecoveryError(RuntimeError):
    """Activation and restoration both failed; recovery artifacts are preserved."""


class DirectoryActivationConflictError(FileExistsError):
    """A target appeared during activation; the staged directory is preserved."""


@dataclass(frozen=True)
class OutputState:
    force: bool
    initial_state: str
    identity: tuple[int, int] | None
    reservation_owned: bool


def remove_owned_path(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if _path_is_junction(path):
        path.rmdir()
        return
    shutil.rmtree(path)


def new_owned_directory(parent: Path, prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))


def path_identity(path: Path) -> tuple[int, int]:
    stat = os.stat(path, follow_symlinks=False)
    return stat.st_dev, stat.st_ino


def _rename_no_replace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)

    if sys.platform == "darwin":
        rename = libc.renamex_np
        rename.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        rename = libc.renameat2
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(
            -100,
            source_bytes,
            -100,
            destination_bytes,
            0x00000001,
        )
    else:
        raise OSError(
            errno.ENOTSUP,
            "atomic no-replace directory rename is unavailable",
            str(destination),
        )

    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(
            error_number,
            os.strerror(error_number),
            str(destination),
        )
    raise OSError(
        error_number,
        os.strerror(error_number),
        str(destination),
    )


def directory_is_empty(path: Path) -> bool:
    with os.scandir(path) as entries:
        return next(entries, None) is None


def is_real_directory(path: Path) -> bool:
    return (
        not path.is_symlink()
        and not _path_is_junction(path)
        and path.is_dir()
    )


def prepare_output(output: Path, force: bool) -> OutputState:
    if force:
        output_exists = os.path.lexists(output)
        if output_exists:
            if not is_real_directory(output):
                raise FileExistsError(
                    f"output path exists and is not a directory: {output}"
                )
            initial_state = "force-present"
            identity = path_identity(output)
        else:
            initial_state = "force-absent"
            identity = None
        return OutputState(
            force=True,
            initial_state=initial_state,
            identity=identity,
            reservation_owned=False,
        )

    if not os.path.lexists(output):
        try:
            output.mkdir()
        except FileExistsError as error:
            raise FileExistsError(
                f"output changed during build preparation: {output}"
            ) from error
        return OutputState(
            force=False,
            initial_state="absent-reserved",
            identity=path_identity(output),
            reservation_owned=True,
        )

    if not is_real_directory(output):
        raise FileExistsError(
            f"output path exists and is not a directory: {output}"
        )
    identity = path_identity(output)
    if not directory_is_empty(output):
        raise FileExistsError(
            f"refusing to replace non-empty output directory: {output}"
        )
    return OutputState(
        force=False,
        initial_state="empty",
        identity=identity,
        reservation_owned=False,
    )


def release_output_reservation(output: Path, state: OutputState) -> None:
    if not state.reservation_owned or not os.path.lexists(output):
        return
    try:
        if (
            is_real_directory(output)
            and path_identity(output) == state.identity
            and directory_is_empty(output)
        ):
            output.rmdir()
    except OSError:
        return


def _raise_recovery_error(
    temp: Path,
    output: Path,
    holder: Path,
    original: Path,
    restore_error: BaseException,
) -> None:
    raise DirectoryRecoveryError(
        "directory activation recovery failed; "
        f"staged directory preserved at {temp}; "
        f"original backup preserved at {original}; "
        f"backup holder preserved at {holder}; "
        f"requested output was {output}"
    ) from restore_error


def _restore_original(
    temp: Path,
    output: Path,
    holder: Path,
    original: Path,
) -> None:
    try:
        _rename_no_replace(original, output)
    except Exception as restore_error:
        _raise_recovery_error(
            temp,
            output,
            holder,
            original,
            restore_error,
        )
    remove_owned_path(holder)


def _moved_target_matches_state(original: Path, state: OutputState) -> bool:
    if state.initial_state == "force-absent":
        return False
    if not is_real_directory(original):
        return False
    if path_identity(original) != state.identity:
        return False
    if state.force:
        return True
    return directory_is_empty(original)


def activate_staged_directory(
    temp: Path,
    output: Path,
    state: OutputState,
) -> None:
    holder: Path | None = None
    original: Path | None = None
    original_moved = False

    if os.path.lexists(output):
        holder = new_owned_directory(
            output.parent,
            f".{output.name}.backup-",
        )
        original = holder / "original"
        if os.path.lexists(original):
            raise RuntimeError(f"owned backup destination unexpectedly exists: {original}")
        try:
            os.replace(output, original)
        except Exception:
            remove_owned_path(holder)
            raise
        original_moved = True
    elif state.initial_state != "force-absent":
        raise FileExistsError(
            "output changed during build: "
            f"expected {state.initial_state} target at {output}"
        )

    if original_moved:
        assert original is not None
        assert holder is not None
        try:
            original_unchanged = _moved_target_matches_state(original, state)
        except Exception as verification_error:
            _restore_original(temp, output, holder, original)
            raise FileExistsError(
                "output verification failed during build; "
                f"restored target at {output}"
            ) from verification_error
        if not original_unchanged:
            _restore_original(temp, output, holder, original)
            raise FileExistsError(
                f"output changed during build; restored target at {output}"
            )

    if os.path.lexists(output):
        if not original_moved:
            raise DirectoryActivationConflictError(
                f"output was recreated during activation: {output}"
            )
        assert original is not None
        assert holder is not None
        _raise_recovery_error(
            temp,
            output,
            holder,
            original,
            FileExistsError(
                f"output was recreated during activation: {output}"
            ),
        )

    try:
        _rename_no_replace(temp, output)
    except Exception as activation_error:
        if original_moved:
            assert holder is not None
            assert original is not None
            _restore_original(temp, output, holder, original)
        raise activation_error

    if not original_moved:
        return

    assert holder is not None
    assert original is not None
    try:
        remove_owned_path(holder)
    except Exception as cleanup_error:
        raise DirectoryActivationCommittedError(
            "new directory active at "
            f"{output}; residual backup preserved at {original}; "
            f"backup holder preserved at {holder}"
        ) from cleanup_error
