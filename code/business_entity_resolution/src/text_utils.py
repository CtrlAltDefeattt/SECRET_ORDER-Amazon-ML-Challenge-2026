"""Small, language-agnostic text helpers for business record matching.

Only normalization of supplied fields is performed.  In particular, this
module does not consult a gazetteer, geocoder, or external business database.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd


_ASCII_NON_WORD = re.compile(r"[^a-z0-9]+")


def normalize_text(value: Any) -> str:
    """Return a stable, blank-safe representation of a supplied text field.

    Accents are folded (``Café`` -> ``cafe``), case and punctuation are
    standardized, and original word and digit order is retained.  Unicode
    letters from non-Latin scripts are retained rather than discarded.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        try:
            if bool(pd.isna(value)):
                return ""
        except (TypeError, ValueError):
            pass

    raw = str(value).casefold().replace("&", " and ")
    raw = raw.replace("'", "").replace("\u2019", "")
    if raw.isascii():
        return _ASCII_NON_WORD.sub(" ", raw).strip()
    folded = unicodedata.normalize("NFKD", raw)
    result: list[str] = []
    latin_base = False
    for char in folded:
        category = unicodedata.category(char)
        if category[0] in {"L", "N"}:
            result.append(char)
            latin_base = unicodedata.name(char, "").startswith("LATIN")
        elif category[0] == "M" and not latin_base:
            # Marks can be essential letters in Indic and other scripts.
            result.append(char)
        elif category[0] == "M":
            continue  # Fold accents on Latin letters.
        else:
            result.append(" ")
            latin_base = False
    return " ".join("".join(result).split())


def tokens(value: Any) -> list[str]:
    """Return normalized word and number tokens, in their original order."""
    normalized = normalize_text(value)
    return normalized.split() if normalized else []


def normalize_country(value: Any) -> str:
    """Normalize country labels without assuming a fixed set of countries."""
    return normalize_text(value).replace(" ", "")

