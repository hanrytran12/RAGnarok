from __future__ import annotations

import re

_SCIENTIFIC_TOKEN_RE = re.compile(r"[^\W_]+(?:[-.@][^\W_]+)*", re.UNICODE)


def scientific_tokenize(text: str) -> list[str]:
    """Tokenize scientific English and Vietnamese text preserving hyphens, versions, and @metrics."""
    if not text:
        return []
    return [tok.lower() for tok in _SCIENTIFIC_TOKEN_RE.findall(text)]
