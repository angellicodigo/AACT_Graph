"""Table extraction helpers for AACT flat files using pandas."""

from pathlib import Path
import random
from typing import Any, Iterable, Optional, Sequence, Set
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Base AACT Table Readers
# ---------------------------------------------------------------------------

def read_aact_df(
    file_path: Path,
    ncts: Optional[str | Iterable[str]] = None,
    usecols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Reads an AACT pipe-delimited file with pyarrow, optionally filtered by NCTs."""
    if not file_path.is_file():
        raise FileNotFoundError(f"AACT file not found: {file_path}")

    cols = list(set(usecols) | {"nct_id"}) if (usecols and ncts is not None) else usecols

    df = pd.read_csv(
        file_path,
        sep="|",
        dtype=str,
        engine="pyarrow",
        usecols=cols,
    )

    if ncts is None:
        return df

    target_ncts = {ncts} if isinstance(ncts, str) else set(ncts)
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
# 2. Graph Pipeline Extractors (Used by generate_graph.py)
# ---------------------------------------------------------------------------

def sample_trials(
    n: Optional[int],
    study_types: tuple[str, ...],
    statuses: Optional[tuple[str, ...]],
    studies_file: Path,
    rng: random.Random,
) -> list[str]:
    """Scans studies.txt using pandas and returns matching NCT IDs.

    If n is None, returns all eligible trials. Otherwise, samples n trials.
    """
    df = read_aact_df(
        studies_file,
        usecols=["nct_id", "study_type", "overall_status"],
    )

    allowed_types = {s.strip().upper() for s in study_types}
    mask = df["study_type"].str.upper().isin(allowed_types)

    if statuses is not None:
        allowed_statuses = {s.strip().upper() for s in statuses}
        mask &= df["overall_status"].str.upper().isin(allowed_statuses)

    eligible_ncts = df.loc[mask, "nct_id"].dropna().tolist()

    if n is None:
        return eligible_ncts

    if len(eligible_ncts) < n:
        raise ValueError(f"Requested {n} trials, but only {len(eligible_ncts)} match criteria.")

    return rng.sample(eligible_ncts, n)


def get_trial_interventions(
    ncts: list[str],
    interventions_file: Path,
) -> list[tuple[str, str, str]]:
    """Extracts (nct_id, raw_name, intervention_type) for specified NCTs from interventions.txt."""
    df = read_aact_df(
        interventions_file,
        ncts=ncts,
        usecols=["nct_id", "name", "intervention_type"],
    ).dropna(subset=["name"])

    return [
        (
            str(row.nct_id),
            str(row.name).strip(),
            str(row.intervention_type).strip().upper() if pd.notna(row.intervention_type) else "",
        )
        for row in df.itertuples(index=False)
    ]


def extract_mesh_conditions(
    ncts: Set[str],
    browse_file: Path,
    mesh_type: str = "mesh-list",
) -> list[tuple[str, str]]:
    """Extracts standardized MeSH conditions from browse_conditions.txt."""
    df = read_aact_df(browse_file, ncts=ncts, usecols=["nct_id", "mesh_term", "mesh_type"])
    matched = df[df["mesh_type"] == mesh_type].dropna(subset=["mesh_term"])
    return [
        (str(row.nct_id), str(row.mesh_term).strip())
        for row in matched.itertuples(index=False)
        if str(row.mesh_term).strip()
    ]


def extract_raw_conditions(
    ncts: Set[str],
    raw_file: Optional[Path],
) -> list[tuple[str, str]]:
    """Extracts verbatim raw conditions from conditions.txt."""
    if not raw_file or not raw_file.is_file():
        return []
    df = read_aact_df(raw_file, ncts=ncts, usecols=["nct_id", "name"]).dropna(subset=["name"])
    return [
        (str(row.nct_id), str(row.name).strip())
        for row in df.itertuples(index=False)
        if str(row.name).strip()
    ]


def merge_active_conditions(
    mesh_conditions: list[tuple[str, str]],
    raw_conditions: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Merges MeSH conditions with raw condition fallback for trials lacking MeSH."""
    found_mesh_ncts = {nct for nct, _ in mesh_conditions}
    active_conditions = list(mesh_conditions)
    for nct, term in raw_conditions:
        if nct not in found_mesh_ncts:
            active_conditions.append((nct, term))
    return active_conditions


def get_trial_conditions(
    ncts: Set[str],
    browse_conditions_file: Path,
    raw_conditions_file: Optional[Path] = None,
    mesh_type: str = "mesh-list",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Extracts conditions for trials, returning (active_conditions, mesh_conditions, raw_conditions).

    - mesh_conditions: Standardized MeSH terms from browse_conditions.txt.
    - raw_conditions: Verbatim conditions from conditions.txt.
    - active_conditions: MeSH terms if available; otherwise falls back to raw conditions.
    """
    mesh_conditions = extract_mesh_conditions(ncts, browse_conditions_file, mesh_type=mesh_type)
    raw_conditions = extract_raw_conditions(ncts, raw_conditions_file)
    active_conditions = merge_active_conditions(mesh_conditions, raw_conditions)
    return active_conditions, mesh_conditions, raw_conditions
