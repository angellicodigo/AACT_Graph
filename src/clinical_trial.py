"""Clinical trial payload extraction and batch hydration for AACT data."""

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
import pandas as pd
from extract import read_aact_df


# ---------------------------------------------------------------------------
# 1. Normalization & Base Record Initialization
# ---------------------------------------------------------------------------

def normalize_nct_ids(nct_ids: str | Iterable[str]) -> list[str]:
    """Normalizes a single NCT string or iterable of NCTs into a deduplicated, sorted list."""
    if isinstance(nct_ids, str):
        target = [nct_ids.strip()]
    else:
        target = [n.strip() for n in nct_ids if isinstance(n, str) and n.strip()]
    return sorted(set(target))


def init_base_records(
    dir_path: Path,
    ncts: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Initializes base trial records and status from studies.txt."""
    study_cols = [
        "nct_id",
        "brief_title",
        "official_title",
        "overall_status",
        "study_type",
        "phase",
        "enrollment",
        "enrollment_type",
        "start_date",
        "last_update_posted_date",
        "results_first_posted_date",
    ]
    df_studies = read_aact_df(dir_path / "studies.txt", ncts=ncts, usecols=study_cols)

    trialsByNct: dict[str, dict[str, Any]] = {}
    for row in df_studies.itertuples(index=False):
        nct = str(row.nct_id)
        trialsByNct[nct] = {
            "nctId": nct,
            "briefTitle": str(row.brief_title) if pd.notna(row.brief_title) else None,
            "officialTitle": str(row.official_title) if pd.notna(row.official_title) else None,
            "status": {
                "overallStatus": str(row.overall_status) if pd.notna(row.overall_status) else None,
                "startDate": str(row.start_date) if pd.notna(row.start_date) else None,
                "lastUpdatedPostDate": str(row.last_update_posted_date) if pd.notna(row.last_update_posted_date) else None,
            },
            "description": {"briefSummary": None, "detailedDescription": None},
            "conditions": [],
            "design": {
                "studyType": str(row.study_type) if pd.notna(row.study_type) else None,
                "phases": [str(row.phase)] if pd.notna(row.phase) else [],
                "allocation": None,
                "interventionModel": None,
                "interventionModelDescription": None,
                "primaryPurpose": None,
                "observationalModel": None,
                "timePerspective": None,
                "maskingInfo": {},
                "enrollmentInfo": {
                    "count": str(row.enrollment) if pd.notna(row.enrollment) else None,
                    "type": str(row.enrollment_type) if pd.notna(row.enrollment_type) else None,
                },
            },
            "eligibility": {
                "sex": None,
                "minimumAge": None,
                "maximumAge": None,
                "healthyVolunteers": None,
                "eligibilityCriteria": None,
                "stdAges": [],
                "studyPopulation": None,
                "samplingMethod": None,
            },
            "interventions": [],
            "armGroups": [],
            "_has_results": pd.notna(row.results_first_posted_date),
        }
    return trialsByNct


# ---------------------------------------------------------------------------
# 2. Module Hydration Helpers
# ---------------------------------------------------------------------------

def get_descriptions(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """gets brief and detailed summaries into trialsByNct."""
    brief_file = dir_path / "brief_summaries.txt"
    if brief_file.is_file():
        df_brief = read_aact_df(brief_file, ncts=ncts, usecols=["nct_id", "description"])
        for row in df_brief.itertuples(index=False):
            if row.nct_id in trialsByNct and pd.notna(row.description):
                trialsByNct[row.nct_id]["description"]["briefSummary"] = str(row.description)

    detailed_file = dir_path / "detailed_descriptions.txt"
    if detailed_file.is_file():
        df_detail = read_aact_df(detailed_file, ncts=ncts, usecols=["nct_id", "description"])
        for row in df_detail.itertuples(index=False):
            if row.nct_id in trialsByNct and pd.notna(row.description):
                trialsByNct[row.nct_id]["description"]["detailedDescription"] = str(row.description)


def parse_masking_info(row: Any) -> dict[str, str]:
    """Extracts non-null masking attributes from a designs.txt row."""
    masking_keys = (
        "masking",
        "masking_description",
        "subject_masked",
        "caregiver_masked",
        "investigator_masked",
        "outcomes_assessor_masked",
    )
    return {
        k: str(getattr(row, k))
        for k in masking_keys
        if pd.notna(getattr(row, k, None))
    }


def get_designs(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """gets study design details from designs.txt into trialsByNct."""
    design_file = dir_path / "designs.txt"
    if not design_file.is_file():
        return

    design_cols = [
        "nct_id",
        "allocation",
        "intervention_model",
        "intervention_model_description",
        "primary_purpose",
        "observational_model",
        "time_perspective",
        "masking",
        "masking_description",
        "subject_masked",
        "caregiver_masked",
        "investigator_masked",
        "outcomes_assessor_masked",
    ]
    df_designs = read_aact_df(design_file, ncts=ncts, usecols=design_cols)
    for row in df_designs.itertuples(index=False):
        if row.nct_id in trialsByNct:
            rec_design = trialsByNct[row.nct_id]["design"]
            if pd.notna(row.allocation): rec_design["allocation"] = str(row.allocation)
            if pd.notna(row.intervention_model): rec_design["interventionModel"] = str(row.intervention_model)
            if pd.notna(row.intervention_model_description): rec_design["interventionModelDescription"] = str(row.intervention_model_description)
            if pd.notna(row.primary_purpose): rec_design["primaryPurpose"] = str(row.primary_purpose)
            if pd.notna(row.observational_model): rec_design["observationalModel"] = str(row.observational_model)
            if pd.notna(row.time_perspective): rec_design["timePerspective"] = str(row.time_perspective)

            masking_info = parse_masking_info(row)
            if masking_info:
                rec_design["maskingInfo"] = masking_info


def parse_standard_ages(row: Any) -> list[str]:
    """Builds standard age groups (CHILD, ADULT, OLDER_ADULT) from boolean flags."""
    age_flags = (
        ("CHILD", getattr(row, "child", None)),
        ("ADULT", getattr(row, "adult", None)),
        ("OLDER_ADULT", getattr(row, "older_adult", None)),
    )
    return [label for label, flag in age_flags if flag in ("t", "true", "True", "1")]


def get_eligibilities(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
    include_criteria: bool = True,
) -> None:
    """Get eligibility criteria and patient population from eligibilities.txt."""
    elig_file = dir_path / "eligibilities.txt"
    if not elig_file.is_file():
        return

    elig_cols = [
        "nct_id",
        "gender",
        "minimum_age",
        "maximum_age",
        "healthy_volunteers",
        "criteria",
        "population",
        "sampling_method",
        "gender_based",
        "gender_description",
        "child",
        "adult",
        "older_adult",
    ]
    df_elig = read_aact_df(elig_file, ncts=ncts, usecols=elig_cols)
    for row in df_elig.itertuples(index=False):
        if row.nct_id in trialsByNct:
            rec_elig = trialsByNct[row.nct_id]["eligibility"]
            if pd.notna(row.gender): rec_elig["sex"] = str(row.gender)
            if pd.notna(row.minimum_age): rec_elig["minimumAge"] = str(row.minimum_age)
            if pd.notna(row.maximum_age): rec_elig["maximumAge"] = str(row.maximum_age)
            if pd.notna(row.healthy_volunteers): rec_elig["healthyVolunteers"] = str(row.healthy_volunteers)
            if include_criteria and pd.notna(row.criteria): rec_elig["eligibilityCriteria"] = str(row.criteria)
            if pd.notna(row.population): rec_elig["studyPopulation"] = str(row.population)
            if pd.notna(row.sampling_method): rec_elig["samplingMethod"] = str(row.sampling_method)
            if hasattr(row, "gender_based") and pd.notna(row.gender_based): rec_elig["genderBased"] = str(row.gender_based)
            if hasattr(row, "gender_description") and pd.notna(row.gender_description): rec_elig["genderDescription"] = str(row.gender_description)
            rec_elig["stdAges"] = parse_standard_ages(row)


def get_conditions(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """Get conditions list from conditions.txt into trialsByNct."""
    cond_file = dir_path / "conditions.txt"
    if not cond_file.is_file():
        return

    df_conds = read_aact_df(cond_file, ncts=ncts, usecols=["nct_id", "name"])
    for row in df_conds.dropna(subset=["name"]).itertuples(index=False):
        if row.nct_id in trialsByNct:
            trialsByNct[row.nct_id]["conditions"].append(str(row.name).strip())


def get_interventions(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], str]:
    """Get interventions and other names into trialsByNct, returning intNameByKey lookup."""
    otherNamesByKey: dict[tuple[str, str], list[str]] = {}
    ion_file = dir_path / "intervention_other_names.txt"
    if ion_file.is_file():
        df_ion = read_aact_df(ion_file, ncts=ncts, usecols=["nct_id", "intervention_id", "name"])
        for row in df_ion.dropna(subset=["name"]).itertuples(index=False):
            if pd.notna(row.intervention_id):
                key = (str(row.nct_id), str(row.intervention_id))
                otherNamesByKey.setdefault(key, []).append(str(row.name).strip())

    intNameByKey: dict[tuple[str, str], str] = {}
    ints_file = dir_path / "interventions.txt"
    if ints_file.is_file():
        df_ints = read_aact_df(
            ints_file,
            ncts=ncts,
            usecols=["id", "nct_id", "intervention_type", "name", "description"],
        )
        for row in df_ints.dropna(subset=["name"]).itertuples(index=False):
            nct = str(row.nct_id)
            iid = str(row.id) if pd.notna(row.id) else ""
            name = str(row.name).strip()
            if iid:
                intNameByKey[(nct, iid)] = name
            if nct in trialsByNct:
                other_names = otherNamesByKey.get((nct, iid), [])
                trialsByNct[nct]["interventions"].append({
                    "type": str(row.intervention_type).strip() if pd.notna(row.intervention_type) else None,
                    "name": name,
                    "description": str(row.description).strip() if pd.notna(row.description) else None,
                    "otherNames": other_names,
                })
    return intNameByKey


def get_arm_groups(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
    intNameByKey: Mapping[tuple[str, str], str],
) -> None:
    """Get design groups/arms and links intervention names into trialsByNct."""
    armIntsByKey: dict[tuple[str, str], list[str]] = {}
    dgi_file = dir_path / "design_group_interventions.txt"
    if dgi_file.is_file():
        df_dgi = read_aact_df(
            dgi_file,
            ncts=ncts,
            usecols=["nct_id", "design_group_id", "intervention_id"],
        )
        for row in df_dgi.itertuples(index=False):
            nct = str(row.nct_id)
            gid = str(row.design_group_id) if pd.notna(row.design_group_id) else ""
            iid = str(row.intervention_id) if pd.notna(row.intervention_id) else ""
            iname = intNameByKey.get((nct, iid))
            if iname:
                armIntsByKey.setdefault((nct, gid), []).append(iname)

    dg_file = dir_path / "design_groups.txt"
    if dg_file.is_file():
        df_dg = read_aact_df(
            dg_file,
            ncts=ncts,
            usecols=["id", "nct_id", "group_type", "title", "description"],
        )
        for row in df_dg.itertuples(index=False):
            nct = str(row.nct_id)
            gid = str(row.id) if pd.notna(row.id) else ""
            if nct in trialsByNct:
                trialsByNct[nct]["armGroups"].append({
                    "label": str(row.title).strip() if pd.notna(row.title) else None,
                    "type": str(row.group_type).strip() if pd.notna(row.group_type) else None,
                    "description": str(row.description).strip() if pd.notna(row.description) else None,
                    "interventionNames": armIntsByKey.get((nct, gid), []),
                })


# ---------------------------------------------------------------------------
# 3. Main Orchestrator
# ---------------------------------------------------------------------------

def extract_clinical_info(
    nct_ids: str | Iterable[str],
    data_dir: Path | str,
    include_criteria: bool = True,
) -> dict[str, dict[str, Any]]:
    """Get clinical trials into structured payloads matching ClinicalTrials.gov schema.

    Supports passing a single NCT ID string (e.g. 'NCT00016653') or an iterable of NCT IDs.
    Returns dict[nct_id, trial_dict].
    """
    dir_path = Path(data_dir)
    unique_ncts = normalize_nct_ids(nct_ids)
    if not unique_ncts:
        return {}

    trialsByNct = init_base_records(dir_path, unique_ncts)
    get_descriptions(dir_path, unique_ncts, trialsByNct)
    get_designs(dir_path, unique_ncts, trialsByNct)
    get_eligibilities(dir_path, unique_ncts, trialsByNct, include_criteria=include_criteria)
    get_conditions(dir_path, unique_ncts, trialsByNct)
    intNameByKey = get_interventions(dir_path, unique_ncts, trialsByNct)
    get_arm_groups(dir_path, unique_ncts, trialsByNct, intNameByKey)

    return trialsByNct


# Alias matching fetch_trials naming convention
fetch_trials = extract_clinical_info
