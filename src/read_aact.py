"""Base reader and sampling utilities for AACT database flat files."""

from pathlib import Path
import random
from typing import Any, Iterable, Optional, Sequence
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Base AACT Table Readers
# ---------------------------------------------------------------------------

def read_aact_df(
    file_path: Path,
    ncts: Optional[str | Iterable[str]] = None,
    usecols: Optional[Sequence[str]] = None,
    chunksize: Optional[int] = 50000,
) -> pd.DataFrame:
    """Reads an AACT pipe-delimited file, optionally filtered by NCTs in chunks for memory efficiency."""
    if not file_path.is_file():
        raise FileNotFoundError(f"AACT file not found: {file_path}")

    cols = list(set(usecols) | {"nct_id"}) if (usecols and ncts is not None) else usecols

    if ncts is None:
        try:
            return pd.read_csv(
                file_path,
                sep="|",
                dtype=str,
                engine="pyarrow",
                usecols=cols,
            )
        except Exception:
            return pd.read_csv(
                file_path,
                sep="|",
                dtype=str,
                engine="c",
                usecols=cols,
            )

    target_ncts = {ncts} if isinstance(ncts, str) else set(ncts)
    if chunksize is not None and chunksize > 0:
        chunks = []
        try:
            reader = pd.read_csv(
                file_path,
                sep="|",
                dtype=str,
                usecols=cols,
                chunksize=chunksize,
            )
            for chunk in reader:
                matched = chunk[chunk["nct_id"].isin(target_ncts)]
                if not matched.empty:
                    chunks.append(matched)
            return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=cols)
        except Exception:
            pass

    try:
        df = pd.read_csv(
            file_path,
            sep="|",
            dtype=str,
            engine="pyarrow",
            usecols=cols,
        )
    except Exception:
        df = pd.read_csv(
            file_path,
            sep="|",
            dtype=str,
            engine="c",
            usecols=cols,
        )

    return df[df["nct_id"].isin(target_ncts)]


def get_aact_rows(
    file_path: Path,
    nct_id: str,
    usecols: Optional[Sequence[str]] = None,
) -> list[dict[str, Any]]:
    """Returns matching rows for an NCT ID as dict records."""
    if not file_path.is_file():
        return []
    df = read_aact_df(file_path, ncts=nct_id, usecols=usecols)
    return df.to_dict(orient="records")


def get_aact_first_row(
    file_path: Path,
    nct_id: str,
    usecols: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Returns the first matching row for an NCT ID as a dict, or empty dict if not found."""
    rows = get_aact_rows(file_path, nct_id, usecols=usecols)
    return rows[0] if rows else {}


# ---------------------------------------------------------------------------
# 2. Database Trial Sampling
# ---------------------------------------------------------------------------

def sample_trials(
    n: Optional[int],
    study_types: tuple[str, ...],
    statuses: Optional[tuple[str, ...]],
    studies_file: Path,
    rng: random.Random,
    has_results: bool = False,
) -> list[str]:
    """Scans studies.txt using pandas and returns matching NCT IDs.

    If n is None, returns all eligible trials. Otherwise, samples n trials.
    If has_results is True, only trials with posted results are considered.
    """
    usecols = ["nct_id", "study_type", "overall_status"]
    if has_results:
        usecols.append("results_first_posted_date")

    df = read_aact_df(
        studies_file,
        usecols=usecols,
    )

    allowed_types = {s.strip().upper() for s in study_types}
    mask = df["study_type"].str.upper().isin(allowed_types)

    if statuses is not None:
        allowed_statuses = {s.strip().upper() for s in statuses}
        mask &= df["overall_status"].str.upper().isin(allowed_statuses)

    if has_results:
        posted = df["results_first_posted_date"].fillna("").str.strip()
        mask &= ~posted.isin(["", "None", "nan", "<NA>"])

    eligible_ncts = df.loc[mask, "nct_id"].dropna().tolist()

    if n is None:
        return eligible_ncts

    if len(eligible_ncts) < n:
        raise ValueError(f"Requested {n} trials, but only {len(eligible_ncts)} match criteria.")

    return rng.sample(eligible_ncts, n)
