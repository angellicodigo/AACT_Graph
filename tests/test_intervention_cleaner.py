"""Tests for intervention text cleaning, bad symbol removal, and combination splitting."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from intervention_cleaner import (
    clean_bad_symbols,
    is_sentinel_or_empty,
    prepare_interventions,
    split_intervention_combinations,
)


def test_clean_bad_symbols_removes_trademarks_and_copyrights() -> None:
    """Removes copyright, registered, trademark, and service mark symbols."""
    assert clean_bad_symbols("Keytruda®") == "Keytruda"
    assert clean_bad_symbols("Tylenol™") == "Tylenol"
    assert clean_bad_symbols("Compound©") == "Compound"
    assert clean_bad_symbols("Drug℠") == "Drug"


def test_clean_bad_symbols_normalizes_odd_unicode_and_quotes() -> None:
    """Standardizes full-width letters, non-breaking spaces, curly quotes, and fancy dashes."""
    # Full-width letters and non-breaking space
    assert clean_bad_symbols("ＡＳＰＩＲＩＮ\u00a081mg") == "ASPIRIN 81mg"
    # Curly quotes and em-dash
    assert clean_bad_symbols("Aspirin — 50mg") == "Aspirin - 50mg"
    assert clean_bad_symbols("“Aspirin”") == "Aspirin"
    # Zero-width spaces and trailing punctuation
    assert clean_bad_symbols("\u200bMetformin\ufeff.;") == "Metformin"


def test_is_sentinel_or_empty() -> None:
    """Detects missing, whitespace-only, or sentinel string tokens."""
    assert is_sentinel_or_empty(None) is True
    assert is_sentinel_or_empty("") is True
    assert is_sentinel_or_empty("   ") is True
    assert is_sentinel_or_empty("nan") is True
    assert is_sentinel_or_empty("NULL") is True
    assert is_sentinel_or_empty("none") is True
    assert is_sentinel_or_empty("N/A") is True
    assert is_sentinel_or_empty("Aspirin") is False


def test_split_combinations_with_and() -> None:
    """Splits combination interventions joined by 'and' or 'AND'."""
    assert split_intervention_combinations("Aspirin and Omeprazole") == ["Aspirin", "Omeprazole"]
    assert split_intervention_combinations("Nivolumab AND Ipilimumab") == ["Nivolumab", "Ipilimumab"]


def test_split_combinations_with_ampersand_and_plus() -> None:
    """Splits combination interventions joined by '&' and '+'."""
    assert split_intervention_combinations("Paclitaxel + Carboplatin") == ["Paclitaxel", "Carboplatin"]
    assert split_intervention_combinations("Drug A & Drug B") == ["Drug A", "Drug B"]
    assert split_intervention_combinations("DrugA+DrugB") == ["DrugA", "DrugB"]


def test_split_combinations_with_slash() -> None:
    """Splits drug combination slashes but preserves dosage unit denominators."""
    # Drug combination slash
    assert split_intervention_combinations("Artemether / Lumefantrine") == ["Artemether", "Lumefantrine"]
    assert split_intervention_combinations("Piperacillin/Tazobactam") == ["Piperacillin", "Tazobactam"]

    # Dosage denominator slash (should NOT split mg/kg)
    assert split_intervention_combinations("Pembrolizumab 2 mg/kg") == ["Pembrolizumab 2 mg/kg"]
    assert split_intervention_combinations("Fluorouracil 400 mg/m2") == ["Fluorouracil 400 mg/m2"]


def test_prepare_interventions_pipeline() -> None:
    """Sanitizes raw tuples, expands combinations, and deduplicates within trial."""
    raw = [
        ("Keytruda® 100 mg", "DRUG"),
        ("Paclitaxel + Carboplatin", "DRUG"),
        ("nan", "DRUG"),
        ("null", "OTHER"),
        ("Keytruda 100 mg", "DRUG"),  # duplicate after cleaning
    ]
    prepared = prepare_interventions(raw)
    assert prepared == [
        ("Keytruda 100 mg", "DRUG"),
        ("Paclitaxel", "DRUG"),
        ("Carboplatin", "DRUG"),
    ]
