from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re


TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z_0-9]*"
    r"|\d+\.\d+"
    r"|\d+"
    r"|[\u4e00-\u9fff]"
    r"|\s+"
    r"|[^\s]",
    re.UNICODE,
)


@dataclass(frozen=True)
class EncodedToken:
    token_id: int
    piece: str
    start: int
    end: int


class LocalTokenizer:
    def __init__(self, vocab_size: int, seed: int = 20260623) -> None:
        if vocab_size <= 16:
            raise ValueError("vocab_size must be greater than 16")
        self.vocab_size = vocab_size
        self.seed = seed

    def encode(self, text: str) -> list[int]:
        return [item.token_id for item in self.encode_with_offsets(text)]

    def encode_with_offsets(self, text: str) -> list[EncodedToken]:
        tokens: list[EncodedToken] = []
        for match in TOKEN_PATTERN.finditer(text):
            piece = match.group(0)
            token_id = self.token_id(piece)
            tokens.append(
                EncodedToken(
                    token_id=token_id,
                    piece=piece,
                    start=match.start(),
                    end=match.end(),
                )
            )
        return tokens

    def token_id(self, piece: str) -> int:
        payload = f"{self.seed}:{piece}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        value = int.from_bytes(digest, byteorder="little", signed=False)
        return value % self.vocab_size

    def decode_debug(self, tokens: list[EncodedToken]) -> str:
        return "".join(item.piece for item in tokens)
