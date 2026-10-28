"""RxNav REST API client for resolving drug strings to RxCUIs and candidate metadata."""

import argparse
import re
from typing import Iterable, Optional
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
) -> Optional[dict[str, Optional[str]]]:
    """Queries RxNav approximateTerm API and returns candidate metadata (rxcui, rxaui, score, rank, name, source)."""
    client = session if session is not None else requests
    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    try:
        response = client.get(url, params={"term": term, "maxEntries": 1}, timeout=5)
        if response.status_code != 200:
            return None
        candidates = response.json().get("approximateGroup", {}).get("candidate", [])
        if not candidates:
            return None

        c = candidates[0]
        name = c.get("name") or next((x.get("name") for x in candidates if x.get("name")), term)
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


def resolve_single_drug(
    raw_name: str,
    session: Optional[requests.Session] = None,
) -> Optional[dict[str, Optional[str]]]:
    """Resolves a raw drug name string to candidate metadata dict via RxNav."""
    clean_name = clean_drug_string(raw_name)
    search_terms = tuple(term for term in (clean_name, raw_name.strip()) if term)

    for term in search_terms:
        match_data = getApproximateMatch(term, session=session)
        if match_data and match_data.get("rxcui"):
            return match_data

    return None


def batch_resolve_rxnorm(
    drug_names: Iterable[str],
    session: Optional[requests.Session] = None,
) -> dict[str, Optional[dict[str, Optional[str]]]]:
    """Resolves distinct drug strings sequentially to RxNorm entities."""
    unique_names = sorted({name.strip() for name in drug_names if name.strip()})
    resolutionByDrugName: dict[str, Optional[dict[str, Optional[str]]]] = {}

    for name in unique_names:
        resolutionByDrugName[name] = resolve_single_drug(name, session=session)

    return resolutionByDrugName


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test getApproximateMatch()")
    parser.add_argument(
        "term",
        type=str,
        help="Drug term to search (e.g. python rxnav.py 'aspirin')",
    )

    args = parser.parse_args()

    result = getApproximateMatch(args.term)
    if result:
        print(f"Term: '{args.term}' -> RxCUI: {result['rxcui']} ({result['name']}) Score: {result['score']}")
    else:
        print(f"Term: '{args.term}' -> No match found")
