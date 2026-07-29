from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from kvbuffer.tokenizer import EncodedToken


def _as_object_array(value: Any, name: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} has an invalid shape") from exc


def _normalize_input_ids(value: Any) -> tuple[list[Any], bool]:
    array = _as_object_array(value, "input_ids")
    if array.ndim == 1:
        return array.tolist(), False
    if array.ndim == 2:
        if array.shape[0] != 1:
            raise ValueError("input_ids must contain a single sample")
        return array[0].tolist(), True
    raise ValueError("input_ids must have shape (n,) or (1, n)")


def _normalize_offsets(value: Any) -> tuple[list[Any], bool]:
    array = _as_object_array(value, "offset_mapping")
    if array.size == 0 and array.ndim == 1:
        return [], False
    if array.size == 0 and array.ndim == 2 and array.shape[0] == 1:
        return [], True
    if array.ndim == 2 and array.shape[1] == 2:
        return array.tolist(), False
    if array.ndim == 2:
        raise ValueError("each offset_mapping entry must be an integer pair")
    if array.ndim == 3 and array.shape[0] == 1 and array.shape[2] == 2:
        return array[0].tolist(), True
    if array.ndim == 3 and array.shape[0] != 1:
        raise ValueError("offset_mapping must contain a single sample")
    raise ValueError("offset_mapping must have shape (n, 2) or (1, n, 2)")


def _require_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must contain integers")
    return int(value)


class HfTokenizerAdapter:
    def __init__(self, tokenizer: Any, model_id: str, revision: str) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("GLM-5.2 tokenizer must be a fast tokenizer")
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.vocab_size = int(tokenizer.vocab_size)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        revision: str,
        *,
        use_fast: bool = True,
    ) -> "HfTokenizerAdapter":
        try:
            from transformers import AutoTokenizer
        except ModuleNotFoundError as exc:
            raise RuntimeError('install the "glm52" optional dependency') from exc
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            use_fast=use_fast,
        )
        adapter = cls(tokenizer, model_id=model_id, revision=revision)
        from kvbuffer.config import glm52_dsa_profile

        profile = glm52_dsa_profile()
        if model_id == profile.name and revision == profile.revision:
            adapter.vocab_size = profile.vocab_size
        return adapter

    def encode_with_offsets(self, text: str) -> list[EncodedToken]:
        result = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids, ids_batched = _normalize_input_ids(result["input_ids"])
        offsets, offsets_batched = _normalize_offsets(result["offset_mapping"])
        if ids_batched != offsets_batched:
            raise ValueError(
                "input_ids and offset_mapping must both be flat or single-batch"
            )
        if len(input_ids) != len(offsets):
            raise ValueError(
                "input_ids and offset_mapping must have the same number of tokens"
            )

        encoded: list[EncodedToken] = []
        previous_end = 0
        for index, (raw_token_id, raw_offset) in enumerate(
            zip(input_ids, offsets, strict=True)
        ):
            if not isinstance(raw_offset, list) or len(raw_offset) != 2:
                raise ValueError("each offset_mapping entry must be an integer pair")
            start = _require_integer(raw_offset[0], "offset_mapping")
            end = _require_integer(raw_offset[1], "offset_mapping")
            if not 0 <= start < end <= len(text):
                raise ValueError(
                    f"offset_mapping[{index}] must satisfy "
                    f"0 <= start < end <= {len(text)}"
                )
            if start < previous_end:
                raise ValueError("offset_mapping must be monotonic and non-overlapping")
            token_id = _require_integer(raw_token_id, "input_ids")
            encoded.append(
                EncodedToken(
                    token_id=token_id,
                    piece=text[start:end],
                    start=start,
                    end=end,
                )
            )
            previous_end = end
        return encoded

    def save_pretrained(self, output: str | Path) -> None:
        Path(output).mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(output)
