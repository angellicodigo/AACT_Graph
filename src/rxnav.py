"""RxNav REST API client for resolving drug strings to RxCUIs and candidate metadata."""

import argparse
import re
import time
import unicodedata
from typing import Any, Iterable, Mapping, Optional, Sequence, Set, overload
from loguru import logger
import requests
from requests.adapters import HTTPAdapter

session = requests.Session()
session.trust_env = True 
max_connections = 10
adapter = HTTPAdapter(
    pool_connections=max_connections,
    pool_maxsize=max_connections
)
session.mount("https://", adapter)
session.mount("http://", adapter)


MAX_TERM_CHARS = 200
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_QUOTES = {**dict.fromkeys(map(ord, "\u2018\u2019\u201a\u2032"), "'"),
           **dict.fromkeys(map(ord, "\u201c\u201d\u201e\u2033"), '"')}


def normalize_lookup_term(term: str) -> str:
    """Cleans a raw intervention string for RxNav lookup only (the raw string is kept elsewhere).

    Unicode NFKC (full-width, superscripts, ligatures, non-breaking spaces), curly quotes and
    fancy dashes to ASCII, control characters removed, whitespace collapsed, wrapping quotes and
    trailing punctuation stripped, and length capped. Case is left alone: RxNav matching is
    case-insensitive; callers lowercase when they need a dedupe key.
    """
    s = unicodedata.normalize("NFKC", str(term))
    s = s.translate(_DASHES).translate(_QUOTES)
    s = "".join(" " if unicodedata.category(ch).startswith("C") else ch for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip(" \t\"'`;:,.")
    if len(s) > MAX_TERM_CHARS:
        s = s[:MAX_TERM_CHARS].rsplit(" ", 1)[0]
    return s


_match_cache: dict[tuple[str, int], Optional[dict[str, Any]]] = {}


def _fetch_approximate_match(
    term: str,
    max_entries: int,
) -> Optional[dict[str, Any]]:
    """Performs HTTP GET to RxNav approximateTerm API for a single term (cached, retried)."""
    clean_term = normalize_lookup_term(term)
    if not clean_term:
        return None
    cacheKey = (clean_term.lower(), max_entries)
    if cacheKey in _match_cache:
        return _match_cache[cacheKey]
    result = _request_approximate_match(clean_term, max_entries)
    if result is not _FAILED:
        _match_cache[cacheKey] = result  # only cache real answers, never transient failures
        return result
    return None


_FAILED: Any = object()


def _request_approximate_match(clean_term: str, max_entries: int) -> Any:

    url = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
    try:
        response = None
        for attempt in range(3):
            response = session.get(url, params={"term": clean_term, "maxEntries": max_entries}, timeout=10)
            if response.status_code == 200 or (response.status_code < 500 and response.status_code != 429):
                break
            time.sleep(1.5 * (attempt + 1))
        if response is None or response.status_code != 200:
            return _FAILED if (response is None or response.status_code >= 429) else None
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
    except (requests.RequestException, ValueError):
        return _FAILED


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
