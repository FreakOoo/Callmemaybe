"""Turn the model vocabulary file into usable token strings."""

import json
from typing import Optional


def _byte_decoder() -> dict[str, int]:
    """Invert the GPT-2 byte -> printable unicode mapping."""
    keep = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = keep[:]
    shift = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            chars.append(256 + shift)
            shift += 1
    return {chr(c): b for b, c in zip(keep, chars)}


def load_token_texts(vocab_path: str) -> list[Optional[str]]:
    """Return, for every token id, the real text it stands for.

    Tokens whose bytes are not valid UTF-8 on their own (half of a
    multi-byte character) are returned as None and never allowed.
    """
    with open(vocab_path, encoding="utf-8") as handle:
        vocab: dict[str, int] = json.load(handle)
    decoder = _byte_decoder()
    texts: list[Optional[str]] = [None] * (max(vocab.values()) + 1)
    for token, token_id in vocab.items():
        try:
            raw = bytes(decoder[ch] for ch in token)
            texts[token_id] = raw.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            texts[token_id] = None
    return texts
