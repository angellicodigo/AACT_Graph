"""RxNav REST API client for resolving drug strings to RxCUIs and candidate metadata."""

import argparse
from typing import Any, Iterable, Mapping, Optional, Sequence, Set, overload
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


def _fetch_approximate_match(
    term: str,
    max_entries: int,
) -> Optional[dict[str, Any]]:
    """Performs HTTP GET to RxNav approximateTerm API for a single term."""
    clean_term = term.strip()
    if not clean_term:
        return None

    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    try:
        response = session.get(url, params={"term": clean_term, "maxEntries": max_entries}, timeout=5)
        if response.status_code != 200:
            return None
        candidates = response.json().get("approximateGroup", {}).get("candidate", [])
        if not candidates:
            return None

        top_candidate = candidates[0]
        name = top_candidate.get("name") or next((x.get("name") for x in candidates if x.get("name")), clean_term)

        parsed_candidates: list[dict[str, Optional[str]]] = [
            {
                "rxcui": cand.get("rxcui"),
                "rxaui": cand.get("rxaui"),
                "score": cand.get("score"),
                "rank": cand.get("rank"),
                "name": cand.get("name") or clean_term,
                "source": cand.get("source"),
            }
            for cand in candidates
        ]

        logger.debug(
            f"RxNav approximateTerm '{clean_term}': {len(parsed_candidates)} candidate(s) retrieved; top RxCUI={top_candidate.get('rxcui')}"
        )

        return {
            "rxcui": top_candidate.get("rxcui"),
            "rxaui": top_candidate.get("rxaui"),
            "score": top_candidate.get("score"),
            "rank": top_candidate.get("rank"),
            "name": name,
            "source": top_candidate.get("source"),
            "candidates": parsed_candidates,
        }
    except requests.RequestException:
        return None


@overload
def getApproximateMatch(
    terms: str,
    maxEntries: int = ...,
    max_entries: Optional[int] = ...,
) -> Optional[dict[str, Any]]: ...


@overload
def getApproximateMatch(
    terms: Iterable[str],
    maxEntries: int = ...,
    max_entries: Optional[int] = ...,
) -> dict[str, Optional[dict[str, Any]]]: ...


def getApproximateMatch(
    terms: str | Iterable[str],
    maxEntries: int = 20,
    max_entries: Optional[int] = None,
) -> Optional[dict[str, Any]] | dict[str, Optional[dict[str, Any]]]:
    """Queries RxNav approximateTerm API for a single term or an iterable of terms.

    - When passed a single string term: returns candidate metadata dict or None.
    - When passed an iterable of terms: returns dict[term, candidate_metadata_or_none].
    """
    effective_max = max_entries if max_entries is not None else maxEntries
    if effective_max < 1 or effective_max > 100:
        raise ValueError(f"maxEntries must be between 1 and 100, got {effective_max}")

    if isinstance(terms, str):
        return _fetch_approximate_match(terms, effective_max)

    matchByTerm: dict[str, Optional[dict[str, Any]]] = {}
    for term in terms:
        if term not in matchByTerm:
            matchByTerm[term] = _fetch_approximate_match(term, effective_max)
    return matchByTerm


def extract_matching_classes(
    rawClassInfoList: Sequence[Mapping[str, Any]],
    allowedTypesUpper: Set[str],
) -> list[dict[str, str]]:
    """Filters and formats raw RxClass items matching the allowed class types."""
    classes: list[dict[str, str]] = []
    seenClassKeys: set[tuple[str, str, str]] = set()

    for item in rawClassInfoList:
        concept = item.get("rxclassMinConceptItem", {})
        classType = str(concept.get("classType", "")).strip().upper()
        if classType not in allowedTypesUpper:
            continue

        classId = str(concept.get("classId", "")).strip()
        className = str(concept.get("className", "")).strip()
        rela = str(item.get("rela", "")).strip()

        key = (classType, classId, rela)
        if key in seenClassKeys:
            continue
        seenClassKeys.add(key)

        classes.append({
            "classType": classType,
            "classId": classId,
            "className": className,
            "rela": rela,
        })

    return classes


def getRxClassesByRxcui(
    rxcui: str,
    relaSource: str = "MEDRT",
    allowedClassTypes: Sequence[str] = ("DISEASE", "MOA", "PE"),
) -> list[dict[str, str]]:
    """Fetches drug classes for a given RxCUI from the RxClass API filtered by classType."""
    clean_rxcui = str(rxcui).strip()
    if not clean_rxcui:
        return []

    url = "https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json"
    allowedTypesUpper = {ct.strip().upper() for ct in allowedClassTypes}

    try:
        response = session.get(
            url,
            params={"rxcui": clean_rxcui, "relaSource": relaSource},
            timeout=10,
        )
        if response.status_code != 200:
            return []

        infoList = response.json().get("rxclassDrugInfoList", {}).get("rxclassDrugInfo", [])
        return extract_matching_classes(infoList, allowedTypesUpper)
    except requests.RequestException:
        return []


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
