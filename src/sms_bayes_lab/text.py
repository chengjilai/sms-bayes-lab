from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Very small, deterministic tokenizer.

    - Lowercases
    - Keeps only alphanumerics as tokens
    """
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def bag_of_words(tokens: Iterable[str]) -> Counter[str]:
    return Counter(tokens)
