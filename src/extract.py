"""Data extraction helpers for AACT flat files using pandas."""

from pathlib import Path
import random
from typing import Optional, Set
import pandas as pd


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
    if not studies_file.is_file():
        raise FileNotFoundError(f"Studies file not found at: {studies_file}")

    df = pd.read_csv(
        studies_file,
        sep="|",
        usecols=["nct_id", "study_type", "overall_status"],
        dtype=str,
        engine="pyarrow",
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
    if not interventions_file.is_file():
        raise FileNotFoundError(f"Interventions file not found at: {interventions_file}")

    df = pd.read_csv(
        interventions_file,
        sep="|",
        usecols=["nct_id", "name", "intervention_type"],
        dtype=str,
        engine="pyarrow",
    )

    matched = df[df["nct_id"].isin(ncts)].dropna(subset=["name"])

    return [
        (
            str(row.nct_id),
            str(row.name).strip(),
            str(row.intervention_type).strip().upper() if pd.notna(row.intervention_type) else "",
        )
        for row in matched.itertuples(index=False)
    ]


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
    if not browse_conditions_file.is_file():
        raise FileNotFoundError(f"Browse conditions file not found at: {browse_conditions_file}")

    # 1. Primary: MeSH conditions
    df_browse = pd.read_csv(
        browse_conditions_file,
        sep="|",
        usecols=["nct_id", "mesh_term", "mesh_type"],
        dtype=str,
        engine="pyarrow",
    )

    matched_mesh = df_browse[
        (df_browse["nct_id"].isin(ncts)) & (df_browse["mesh_type"] == mesh_type)
    ].dropna(subset=["mesh_term"])

    mesh_conditions: list[tuple[str, str]] = [
        (str(row.nct_id), str(row.mesh_term).strip())
        for row in matched_mesh.itertuples(index=False)
        if str(row.mesh_term).strip()
    ]

    # 2. Raw conditions from conditions.txt
    raw_conditions: list[tuple[str, str]] = []
    if raw_conditions_file and raw_conditions_file.is_file():
        df_raw = pd.read_csv(
            raw_conditions_file,
            sep="|",
            usecols=["nct_id", "name"],
            dtype=str,
            engine="pyarrow",
        )
        matched_raw = df_raw[df_raw["nct_id"].isin(ncts)].dropna(subset=["name"])
        raw_conditions = [
            (str(row.nct_id), str(row.name).strip())
            for row in matched_raw.itertuples(index=False)
            if str(row.name).strip()
        ]

    # 3. Active graph conditions: MeSH preferred; fallback to raw conditions if MeSH not found
    found_mesh_ncts = {nct for nct, _ in mesh_conditions}
    active_conditions: list[tuple[str, str]] = list(mesh_conditions)

    for nct, term in raw_conditions:
        if nct not in found_mesh_ncts:
            active_conditions.append((nct, term))

    return active_conditions, mesh_conditions, raw_conditions
