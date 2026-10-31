"""RxNav REST API client for resolving drug strings to RxCUIs and candidate metadata."""

import argparse
import re
from typing import Iterable, Optional
from loguru import logger
import requests


def clean_drug_string(raw_name: str) -> str:
    """Cleans trademark symbols, dosage artifacts, and noise to improve RxNorm matching."""
    stripped_symbols = re.sub(r"[\u00ae\u2122\u00a9\ufffd]", "", raw_name)
    stripped_dosage = re.sub(r"(?i)\b(high|low|standard)\s+dose\s+of\s+", "", stripped_symbols)
    stripped_frequency = re.sub(
        r"(?i),?\s*(once|twice|thrice|daily|bid|tid|weekly|oral|subcutaneous).*",
        "",
        stripped_dosage,
    )
    return re.sub(r"\s+", " ", stripped_frequency).strip()


def getApproximateMatch(
    term: str,
    session: Optional[requests.Session] = None,
    maxEntries: int = 20,
    max_entries: Optional[int] = None,
) -> Optional[dict[str, Optional[str]]]:
    """Queries RxNav approximateTerm API and returns candidate metadata (rxcui, rxaui, score, rank, name, source).

    Uses the top candidate (highest score) and logs all alternative candidate entries.
    Throws ValueError if maxEntries is not between 1 and 100.
    """
    effective_max = max_entries if max_entries is not None else maxEntries
    if effective_max < 1 or effective_max > 100:
        raise ValueError(f"maxEntries must be between 1 and 100, got {effective_max}")

    client = session if session is not None else requests
    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    try:
        response = client.get(url, params={"term": term, "maxEntries": effective_max}, timeout=5)
        if response.status_code != 200:
            return None
        candidates = response.json().get("approximateGroup", {}).get("candidate", [])
        if not candidates:
            return None

        c = candidates[0]
        name = c.get("name") or next((x.get("name") for x in candidates if x.get("name")), term)

        # Log all alternative candidate entries when more than one candidate is returned
        if len(candidates) > 1:
            logger.info(
                f"RxNav approximateTerm '{term}': selected top candidate RxCUI {c.get('rxcui')} "
                f"({name}, score={c.get('score')}). Logging {len(candidates) - 1} alternative candidate(s):"
            )
            for idx, other in enumerate(candidates[1:], start=2):
                other_name = other.get("name") or "<unspecified>"
                logger.info(
                    f"  Alternative #{idx} for '{term}': RxCUI={other.get('rxcui')}, "
                    f"name={other_name!r}, score={other.get('score')}, rank={other.get('rank')}, source={other.get('source')}"
                )

        return {
            "rxcui": c.get("rxcui"),
            "rxaui": c.get("rxaui"),
            "score": c.get("score"),
            "rank": c.get("rank"),
            "name": name,
            "source": c.get("source"),
        }
    except requests.RequestException:
        return None


# Alias for empathetic naming
getApproximate = getApproximateMatch


def resolve_single_drug(
    raw_name: str,
    session: Optional[requests.Session] = None,
    maxEntries: int = 20,
) -> Optional[dict[str, Optional[str]]]:
    """Resolves a raw drug name string to candidate metadata dict via RxNav."""
    clean_name = clean_drug_string(raw_name)
    search_terms = tuple(term for term in (clean_name, raw_name.strip()) if term)

    for term in search_terms:
        match_data = getApproximateMatch(term, session=session, maxEntries=maxEntries)
        if match_data and match_data.get("rxcui"):
            return match_data

    return None


def batch_resolve_rxnorm(
    drug_names: Iterable[str],
    session: Optional[requests.Session] = None,
    maxEntries: int = 20,
) -> dict[str, Optional[dict[str, Optional[str]]]]:
    """Resolves distinct drug strings sequentially to RxNorm entities."""
    unique_names = sorted({name.strip() for name in drug_names if name.strip()})
    resolutionByDrugName: dict[str, Optional[dict[str, Optional[str]]]] = {}

    for name in unique_names:
        resolutionByDrugName[name] = resolve_single_drug(name, session=session, maxEntries=maxEntries)

    return resolutionByDrugName


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test getApproximateMatch()")
    parser.add_argument(
        "term",
        type=str,
        help="Drug term to search (e.g. python rxnav.py 'aspirin')",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=20,
        help="Maximum candidates to request (1-100, default: 20)",
    )

    args = parser.parse_args()

    result = getApproximateMatch(args.term, maxEntries=args.max_entries)
    if result:
        print(f"Term: '{args.term}' -> RxCUI: {result['rxcui']} ({result['name']}) Score: {result['score']}")
    else:
        print(f"Term: '{args.term}' -> No match found")
