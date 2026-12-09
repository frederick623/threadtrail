"""Text utilities: quote validation, quoted/forwarded region detection, ticket refs, and a stdlib hashing embedder."""

from __future__ import annotations

import hashlib
import math
import re

from .models import Attribution

_QUOTE_CHARS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_WS_RE = re.compile(r"\s+")

_FORWARD_HEADER_RE = re.compile(
    r"^\s*(-{2,}\s*forwarded message\s*-{2,}|begin forwarded message:|-{2,}\s*message transf\u00e9r\u00e9\s*-{2,})\s*$",
    re.IGNORECASE,
)
_REPLY_HEADER_RE = re.compile(
    r"^\s*(-{2,}\s*original message\s*-{2,}|on .{3,200} wrote:|_{10,})\s*$",
    re.IGNORECASE,
)

DEFAULT_TICKET_PATTERN = r"\b[A-Z][A-Z0-9]{1,9}-\d+\b"


def normalize_for_match(text: str) -> str:
    """Lowercase, unify typographic quotes/dashes, strip quote markers, and collapse whitespace."""
    lines = [re.sub(r"^\s*(>\s*)+", "", line) for line in (text or "").splitlines()]
    return _WS_RE.sub(" ", " ".join(lines).translate(_QUOTE_CHARS)).strip().lower()


def split_quoted(text: str) -> tuple[str, str, str]:
    """Split a body into (own text, quoted-reply text, forwarded text)."""
    own: list[str] = []
    quoted: list[str] = []
    forwarded: list[str] = []
    mode = "own"
    for line in (text or "").splitlines():
        if mode == "own":
            if _FORWARD_HEADER_RE.match(line):
                mode = "forwarded"
                continue
            if _REPLY_HEADER_RE.match(line):
                mode = "quoted"
                continue
        if mode == "own" and line.lstrip().startswith(">"):
            quoted.append(line)
        elif mode == "forwarded":
            forwarded.append(line)
        elif mode == "quoted":
            quoted.append(line)
        else:
            own.append(line)
    return "\n".join(own), "\n".join(quoted), "\n".join(forwarded)


def locate_quote(quote: str, text: str) -> str | None:
    """The verbatim span of `text` that `quote` cites, tolerating only whitespace and typographic differences."""
    if not quote or not quote.strip():
        return None
    if quote in text:
        return quote
    pattern = r"\s+".join(re.escape(token) for token in quote.translate(_QUOTE_CHARS).split())
    match = re.search(pattern, text.translate(_QUOTE_CHARS))  # one-to-one translation keeps offsets aligned
    return text[match.start() : match.end()] if match else None


def quote_in_text(quote: str, text: str) -> bool:
    return bool(quote and quote.strip()) and quote in text


def detect_attribution(quote: str, text: str) -> Attribution | None:
    """Where does the quote live? None if it is not in the text at all."""
    if not quote_in_text(quote, text):
        return None
    own, quoted, forwarded = split_quoted(text)
    if quote_in_text(quote, own):
        return Attribution.ORIGINAL
    if quote_in_text(quote, forwarded):
        return Attribution.FORWARDED
    if quote_in_text(quote, quoted):
        return Attribution.QUOTED
    return Attribution.ORIGINAL


def find_ticket_refs(text: str, pattern: str = DEFAULT_TICKET_PATTERN) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for match in re.findall(pattern, text or ""):
        seen.setdefault(match.upper(), None)
    return tuple(seen)


def contains_phrase(haystack_normalized: str, phrase: str) -> bool:
    p = normalize_for_match(phrase)
    return bool(p) and re.search(rf"(?<!\w){re.escape(p)}(?!\w)", haystack_normalized) is not None


def cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 1e-9 and nb > 1e-9 else 0.0


class HashingEmbedder:
    """Dependency-free feature-hashing embedder (words, bigrams, char 3-grams). Good enough for candidate recall."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._word_re = re.compile(r"[\w\-]+", re.UNICODE)

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._word_re.findall(normalize_for_match(text))
        feats: list[tuple[str, float]] = []
        for i, tok in enumerate(tokens):
            feats.append((f"w:{tok}", 2.0 if any(c.isdigit() for c in tok) else 1.5))
            if i + 1 < len(tokens):
                feats.append((f"b:{tok}_{tokens[i + 1]}", 1.0))
            padded = f"<{tok}>"
            feats.extend((f"c:{padded[j:j + 3]}", 0.4) for j in range(max(len(padded) - 2, 0)))
        for feat, weight in feats:
            h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "little")
            vec[h % self.dim] += weight if (h >> 40) & 1 == 0 else -weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 1e-9 else vec

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        return [self._one(t) for t in texts]
