"""Utility functions for sanitizing, normalizing, and splitting raw clinical trial intervention strings.

Handles stripping odd Unicode characters, replacing trademark and copyright symbols,
filtering sentinel values, and splitting combination therapies into constituent drugs.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Sequence

# Dash and quote replacement translation tables
_DASH_TRANSLATION = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_QUOTE_TRANSLATION = {
    **dict.fromkeys(map(ord, "\u2018\u2019\u201a\u2032"), "'"),
    **dict.fromkeys(map(ord, "\u201c\u201d\u201e\u2033"), '"'),
}

# Symbols to strip or remove: Copyright, Registered, Trademark, Service Mark, Soundmark
_BAD_SYMBOLS_PATTERN = re.compile(r"[\u00a9\u00ae\u2122\u2120\u2117©®™℠℗]")

# Sentinel string values indicating missing or invalid intervention names
_SENTINEL_VALUES = frozenset({"nan", "null", "none", "blank", "n/a", "na", "."})

# Common dosage units following a slash that should not trigger drug combination splitting
_DOSAGE_UNIT_SLASH_PATTERN = re.compile(
    r"/(?:kg|ml|l|mg|mcg|ug|g|m2|m\^2|day|week|dose|hr|hour|min|minute|cycle|infusion|eye)\b",
    re.IGNORECASE,
)

# Combination delimiters: 'and', 'AND', '&', '+', and '/'
_COMBINATION_SPLIT_PATTERN = re.compile(
    r"(?:\s+\b(?:and|AND)\b\s+|\s*[&+]+\s*|\s*/\s*)",
)


def _is_word_internal_apostrophe(chars: Sequence[str], index: int) -> bool:
    """True for an apostrophe between two letters or digits, as in "Crohn's" or "5'-aza"."""
    return (
        0 < index < len(chars) - 1
        and chars[index - 1].isalnum()
        and chars[index + 1].isalnum()
    )


def remove_unbalanced_delimiters(rawText: str) -> str:
    """Deletes brackets and quotes that have no partner: a stray ')' or ']' with no opener, a '(' or '['
    that is never closed, and a '"' or "'" left unpaired.

    Balanced pairs such as "Ribavirin (RBV)" are kept. An apostrophe inside a word ("Crohn's") is not a quote.
    Each deleted character becomes a space, so "Actemra]" gives "Actemra" and "Drug(A" gives "Drug A".

    Inputs:
        rawText: Intervention string, usually already passed through clean_bad_symbols.
    Outputs:
        The string without unbalanced delimiters, whitespace collapsed and edge punctuation trimmed.
    """
    if not rawText:
        return ""
    chars = list(rawText)
    unbalancedIndexes: set[int] = set()

    for opener, closer in (("(", ")"), ("[", "]")):
        openIndexes: list[int] = []
        for index, ch in enumerate(chars):
            if ch == opener:
                openIndexes.append(index)
            elif ch == closer:
                if openIndexes:
                    openIndexes.pop()
                else:
                    unbalancedIndexes.add(index)  # closer with no opener
        unbalancedIndexes.update(openIndexes)  # opener never closed

    for quote in ('"', "'"):
        quoteIndexes = [
            index for index, ch in enumerate(chars)
            if ch == quote and not (quote == "'" and _is_word_internal_apostrophe(chars, index))
        ]
        if len(quoteIndexes) % 2 == 1:
            unbalancedIndexes.add(quoteIndexes[-1])  # quotes pair up in order, so the last one is the odd one out

    if not unbalancedIndexes:
        return rawText
    kept = "".join(" " if index in unbalancedIndexes else ch for index, ch in enumerate(chars))
    return re.sub(r"\s+", " ", kept).strip().strip(" \t\"'`;:,.")


def clean_bad_symbols(rawText: str) -> str:
    """Removes bad symbols, normalizes Unicode characters, and standardizes punctuation.

    Inputs:
        rawText: Raw intervention string from clinical trial records.
    Outputs:
        Cleaned string with Unicode normalized, bad symbols stripped, and whitespace collapsed.
    """
    if not rawText:
        return ""
    withoutBadSymbols = _BAD_SYMBOLS_PATTERN.sub("", str(rawText))
    normalizedText = unicodedata.normalize("NFKC", withoutBadSymbols)
    standardizedPunctuation = normalizedText.translate(_DASH_TRANSLATION).translate(_QUOTE_TRANSLATION)
    withoutControlChars = "".join(
        " " if unicodedata.category(ch).startswith("C") else ch
        for ch in standardizedPunctuation
    )
    collapsedWhitespace = re.sub(r"\s+", " ", withoutControlChars).strip()
    return remove_unbalanced_delimiters(collapsedWhitespace.strip(" \t\"'`;:,."))


def is_sentinel_or_empty(rawText: Optional[str]) -> bool:
    """Determines whether an intervention string is empty, whitespace-only, or a sentinel null token.

    Inputs:
        rawText: Intervention string to evaluate.
    Outputs:
        True if the text is empty or a sentinel value; False otherwise.
    """
    if rawText is None:
        return True
    cleaned = str(rawText).strip().lower()
    if not cleaned or cleaned in _SENTINEL_VALUES:
        return True
    return False


def _is_safe_slash_split(rawText: str) -> bool:
    """Checks whether slashes in the text represent drug combinations rather than dosage units.

    Inputs:
        rawText: Text containing slashes.
    Outputs:
        True if slashes appear to divide drug names; False if they are dosage unit denominators.
    """
    if "/" not in rawText:
        return True
    return not bool(_DOSAGE_UNIT_SLASH_PATTERN.search(rawText))


def split_intervention_combinations(rawText: str) -> list[str]:
    """Splits combination intervention strings into distinct individual intervention names.

    Inputs:
        rawText: Cleaned intervention string potentially containing multiple drugs.
    Outputs:
        List of trimmed individual intervention strings.
    """
    cleanedText = clean_bad_symbols(rawText)
    if is_sentinel_or_empty(cleanedText):
        return []

    if _is_safe_slash_split(cleanedText):
        splitParts = _COMBINATION_SPLIT_PATTERN.split(cleanedText)
    else:
        # Fall back to splitting on 'and', '&', and '+' while preserving dosage unit slashes
        subPattern = re.compile(r"(?:\s+\b(?:and|AND)\b\s+|\s*[&+]\s+)")
        splitParts = subPattern.split(cleanedText)

    validComponents: list[str] = []
    for part in splitParts:
        # splitting can cut a bracket pair in half, e.g. "Drug (A + B)" -> "Drug (A", "B)"
        strippedPart = remove_unbalanced_delimiters(part.strip(" \t\"'`;:,.+-/"))
        if not is_sentinel_or_empty(strippedPart):
            validComponents.append(strippedPart)

    return validComponents if validComponents else [cleanedText]


def prepare_interventions(
    rawInterventions: Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Sanitizes raw trial intervention tuples and expands combination strings into individual items.

    Inputs:
        rawInterventions: Sequence of (rawName, interventionType) tuples from trial extraction.
    Outputs:
        Deduplicated list of sanitized (cleanedName, interventionType) tuples.
    """
    seenNames: set[str] = set()
    sanitizedInterventions: list[tuple[str, str]] = []

    for rawName, itype in rawInterventions:
        if is_sentinel_or_empty(rawName):
            continue
        splitDrugNames = split_intervention_combinations(rawName)
        for drugName in splitDrugNames:
            dedupeKey = drugName.lower()
            if dedupeKey not in seenNames:
                seenNames.add(dedupeKey)
                sanitizedInterventions.append((drugName, itype))

    return sanitizedInterventions
