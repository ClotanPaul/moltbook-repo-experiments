"""Text overlap: how much of a sample's text is copied into another text (mechanical, no interpretation)."""
from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD.findall((text or "").lower())


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    w = words(text)
    if len(w) < n:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def containment(source: str, target: str, n: int = 5) -> float:
    """Fraction of `source`'s word n-grams that appear in `target` (1.0 = fully reposted)."""
    s = shingles(source, n)
    if not s:
        return 0.0
    return len(s & shingles(target, n)) / len(s)
