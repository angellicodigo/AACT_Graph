"""RxNav REST API client for resolving drug strings to RxCUIs and candidate metadata."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any, Iterable, Optional
from loguru import logger
import requests
from requests.adapters import HTTPAdapter

session = requests.Session()
session.trust_env = False 
max_connections = 10
adapter = HTTPAdapter(
    pool_connections=max_connections,
    pool_maxsize=max_connections
)
session.mount("https://", adapter)
session.mount("http://", adapter)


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
    maxEntries: int = 20,
    max_entries: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """Queries RxNav approximateTerm API and returns candidate metadata and all candidate results.

    Uses the top candidate (highest score) and preserves all candidate entries.
    Throws ValueError if maxEntries is not between 1 and 100.
    """
    effective_max = max_entries if max_entries is not None else maxEntries
    if effective_max < 1 or effective_max > 100:
        raise ValueError(f"maxEntries must be between 1 and 100, got {effective_max}")

    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    try:
        response = session.get(url, params={"term": term, "maxEntries": effective_max}, timeout=5)
        if response.status_code != 200:
            return None
        candidates = response.json().get("approximateGroup", {}).get("candidate", [])
        if not candidates:
            return None

        c = candidates[0]
        name = c.get("name") or next((x.get("name") for x in candidates if x.get("name")), term)

        parsed_candidates: list[dict[str, Optional[str]]] = [
            {
                "rxcui": cand.get("rxcui"),
                "rxaui": cand.get("rxaui"),
                "score": cand.get("score"),
                "rank": cand.get("rank"),
                "name": cand.get("name") or term,
                "source": cand.get("source"),
            }
            for cand in candidates
        ]

        logger.debug(
            f"RxNav approximateTerm '{term}': {len(parsed_candidates)} candidate(s) retrieved; top RxCUI={c.get('rxcui')}"
        )

        return {
            "rxcui": c.get("rxcui"),
            "rxaui": c.get("rxaui"),
            "score": c.get("score"),
            "rank": c.get("rank"),
            "name": name,
            "source": c.get("source"),
            "candidates": parsed_candidates,
        }
    except requests.RequestException:
        return None


def resolve_single_drug(
    raw_name: str,
    maxEntries: int = 10,
    max_entries: Optional[int] = None,
) -> Optional[dict[str, Any]]:
    """Resolves a raw drug name string to candidate metadata dict via RxNav."""
    effective_max = max_entries if max_entries is not None else maxEntries
    clean_name = clean_drug_string(raw_name)
    search_terms = tuple(term for term in (clean_name, raw_name.strip()) if term)

    for term in search_terms:
        match_data = getApproximateMatch(term, maxEntries=effective_max)
        if match_data and match_data.get("rxcui"):
            return match_data

    return None


def batch_resolve_rxnorm(
    drug_names: Iterable[str],
    maxEntries: int = 10,
    max_entries: Optional[int] = None,
    num_workers: int = 10,
) -> dict[str, Optional[dict[str, Any]]]:
    """Resolves distinct drug strings concurrently to RxNorm entities using ThreadPoolExecutor."""
    effective_max = max_entries if max_entries is not None else maxEntries
    unique_names = sorted({name.strip() for name in drug_names if name.strip()})
    if not unique_names:
        return {}

    resolutionByDrugName: dict[str, Optional[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futureByDrugName = {
            executor.submit(
                resolve_single_drug, name, maxEntries=effective_max
            ): name
            for name in unique_names
        }
        for future in as_completed(futureByDrugName):
            name = futureByDrugName[future]
            resolutionByDrugName[name] = future.result()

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
        help="Maximum candidates to request (1-100)",
    )

    args = parser.parse_args()

    result = getApproximateMatch(args.term, maxEntries=args.max_entries)
    if result:
        print(f"Term: '{args.term}' -> RxCUI: {result['rxcui']} ({result['name']}) Score: {result['score']}")
        candidates = result.get("candidates", [])
        print(f"Total candidates ({len(candidates)}):")
        for idx, cand in enumerate(candidates, start=1):
            print(f"  #{idx} RxCUI: {cand['rxcui']} ({cand['name']}) Score: {cand['score']} Rank: {cand['rank']}")
    else:
        print(f"Term: '{args.term}' -> No match found")
