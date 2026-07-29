from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from kvbuffer.dataset import DatasetReader
from kvbuffer.overlap_trace import OverlapTargets, OverlapTrace
from kvbuffer.validation import analyze_overlap_trace, assert_valid_overlap_report


def _trace_from_reader(reader: DatasetReader) -> OverlapTrace:
    assert reader.requests is not None
    request = reader.requests
    return OverlapTrace(
        positions=np.array(request["positions"], copy=True),
        scores=np.array(request["scores"], copy=True),
        reuse_age=np.array(request["reuse_age"], copy=True),
        query_positions=np.array(request["query_positions"], copy=True),
        history_positions=np.array(request["history_positions"], copy=True),
        history_query_positions=np.array(request["history_query_positions"], copy=True),
    )


def _analysis_report(stored: dict[str, Any], analyzed: dict[str, Any]) -> None:
    for key, value in analyzed.items():
        if stored.get(key) != value:
            raise ValueError(f"persisted overlap report differs from analysis at {key}")


def validate(dataset: Path) -> dict[str, Any]:
    with DatasetReader(dataset) as reader:
        trace = _trace_from_reader(reader)
        targets = OverlapTargets.from_ratios(
            reader.preset.topk,
            tuple(reader.manifest["trace"]["target_ratios"]),
        )
        analyzed = analyze_overlap_trace(trace, targets, seq_len=reader.preset.seq_len)
        assert_valid_overlap_report(analyzed)
        report_path = dataset / reader.manifest["files"]["overlap_report"]
        stored = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            raise ValueError("persisted overlap report must be an object")
        _analysis_report(stored, analyzed)
        if stored != reader.manifest["overlap_summary"]:
            raise ValueError("persisted overlap report differs from manifest summary")
        return stored


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _absolute_lexical(path: Path) -> Path:
    return Path(os.path.abspath(path))


def _validate_report_output_path(dataset: Path, output: Path | None) -> Path | None:
    if output is None:
        return None

    default_report = dataset / "overlap_report.json"
    lexical_dataset = _absolute_lexical(dataset)
    lexical_output = _absolute_lexical(output)
    lexical_default = _absolute_lexical(default_report)
    resolved_dataset = dataset.resolve(strict=True)
    resolved_output = output.resolve(strict=False)
    resolved_default = default_report.resolve(strict=False)

    if lexical_output == lexical_default or resolved_output == resolved_default:
        return None
    if (
        _is_relative_to(lexical_output, lexical_dataset)
        or _is_relative_to(resolved_output, resolved_dataset)
    ):
        raise ValueError("--report-output must be outside the dataset directory")
    return output


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a GLM-5.2 overlap dataset")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-output", type=Path)
    args = parser.parse_args()
    try:
        report_output = _validate_report_output_path(
            args.dataset,
            args.report_output,
        )
        report = validate(args.dataset)
        if report_output is not None:
            _atomic_write_text(
                report_output,
                json.dumps(report, indent=2, ensure_ascii=False),
            )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2

    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
