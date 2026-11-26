"""Clinical trial data extraction, condition/intervention parsing, and payload hydration."""

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Set
import pandas as pd
try:
    from read_aact import read_aact_df
except ModuleNotFoundError:
    from src.read_aact import read_aact_df


# ---------------------------------------------------------------------------
# 1. Normalization & Utility Helpers
# ---------------------------------------------------------------------------

def clean_str(val: Any) -> Optional[str]:
    """Returns stripped string or None if null, empty, or a sentinel string."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("", "None", "nan", "<NA>", "null"):
        return None
    return s


def normalize_nct_ids(nct_ids: str | Iterable[str]) -> list[str]:
    """Normalizes a single NCT string or iterable of NCTs into a deduplicated, sorted list."""
    if isinstance(nct_ids, str):
        target = [nct_ids.strip()]
    else:
        target = [n.strip() for n in nct_ids if isinstance(n, str) and n.strip()]
    return sorted(set(target))


# ---------------------------------------------------------------------------
# 2. Graph Pipeline Extractors (Conditions & Interventions)
# ---------------------------------------------------------------------------

def get_trial_interventions(
    ncts: Sequence[str],
    interventions_file: Path,
) -> list[tuple[str, str, str]]:
    """Extracts (nct_id, raw_name, intervention_type) for specified NCTs from interventions.txt."""
    df = read_aact_df(
        interventions_file,
        ncts=ncts,
        usecols=["nct_id", "name", "intervention_type"],
    )

    results: list[tuple[str, str, str]] = []
    for row in df.itertuples(index=False):
        name = clean_str(row.name)
        if not name:
            continue
        itype = clean_str(row.intervention_type) or ""
        results.append((str(row.nct_id), name, itype.upper()))
    return results


def extract_mesh_conditions(
    ncts: Iterable[str],
    browse_file: Path,
    mesh_type: str = "mesh-list",
) -> list[tuple[str, str]]:
    """Extracts standardized MeSH conditions from browse_conditions.txt."""
    if not browse_file.is_file():
        return []
    df = read_aact_df(browse_file, ncts=ncts, usecols=["nct_id", "mesh_term", "mesh_type"])
    matched = df[df["mesh_type"] == mesh_type]
    results: list[tuple[str, str]] = []
    for row in matched.itertuples(index=False):
        term = clean_str(row.mesh_term)
        if term:
            results.append((str(row.nct_id), term))
    return results


def extract_raw_conditions(
    ncts: Iterable[str],
    raw_file: Optional[Path],
) -> list[tuple[str, str]]:
    """Extracts verbatim raw conditions from conditions.txt."""
    if not raw_file or not raw_file.is_file():
        return []
    df = read_aact_df(raw_file, ncts=ncts, usecols=["nct_id", "name"])
    results: list[tuple[str, str]] = []
    for row in df.itertuples(index=False):
        term = clean_str(row.name)
        if term:
            results.append((str(row.nct_id), term))
    return results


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
    ncts: Iterable[str],
    browse_conditions_file: Path,
    raw_conditions_file: Optional[Path] = None,
    mesh_type: str = "mesh-list",
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Extracts conditions for trials, returning (active_conditions, mesh_conditions, raw_conditions).

    - mesh_conditions: Standardized MeSH terms from browse_conditions.txt.
    - raw_conditions: Verbatim conditions from conditions.txt.
    - active_conditions: MeSH terms if available; otherwise falls back to raw conditions.
    """
    target_ncts = set(ncts)
    mesh_conditions = extract_mesh_conditions(target_ncts, browse_conditions_file, mesh_type=mesh_type)
    raw_conditions = extract_raw_conditions(target_ncts, raw_conditions_file)
    active_conditions = merge_active_conditions(mesh_conditions, raw_conditions)
    return active_conditions, mesh_conditions, raw_conditions


# ---------------------------------------------------------------------------
# 3. Payload Hydration Builders
# ---------------------------------------------------------------------------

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
        phase_str = clean_str(row.phase)
        trialsByNct[nct] = {
            "nctId": nct,
            "briefTitle": clean_str(row.brief_title),
            "officialTitle": clean_str(row.official_title),
            "status": {
                "overallStatus": clean_str(row.overall_status),
                "startDate": clean_str(row.start_date),
                "lastUpdatedPostDate": clean_str(row.last_update_posted_date),
            },
            "description": {"briefSummary": None, "detailedDescription": None},
            "conditions": [],
            "design": {
                "studyType": clean_str(row.study_type),
                "phases": [phase_str] if phase_str else [],
                "allocation": None,
                "interventionModel": None,
                "interventionModelDescription": None,
                "primaryPurpose": None,
                "observationalModel": None,
                "timePerspective": None,
                "maskingInfo": {},
                "enrollmentInfo": {
                    "count": clean_str(row.enrollment),
                    "type": clean_str(row.enrollment_type),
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
            "_has_results": clean_str(row.results_first_posted_date) is not None,
        }
    return trialsByNct


def get_descriptions(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """Gets brief and detailed summaries into trialsByNct."""
    brief_file = dir_path / "brief_summaries.txt"
    if brief_file.is_file():
        df_brief = read_aact_df(brief_file, ncts=ncts, usecols=["nct_id", "description"])
        for row in df_brief.itertuples(index=False):
            desc = clean_str(row.description)
            if row.nct_id in trialsByNct and desc is not None:
                trialsByNct[row.nct_id]["description"]["briefSummary"] = desc

    detailed_file = dir_path / "detailed_descriptions.txt"
    if detailed_file.is_file():
        df_detail = read_aact_df(detailed_file, ncts=ncts, usecols=["nct_id", "description"])
        for row in df_detail.itertuples(index=False):
            desc = clean_str(row.description)
            if row.nct_id in trialsByNct and desc is not None:
                trialsByNct[row.nct_id]["description"]["detailedDescription"] = desc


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
    masking: dict[str, str] = {}
    for k in masking_keys:
        val = clean_str(getattr(row, k, None))
        if val is not None:
            masking[k] = val
    return masking


def get_designs(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """Gets study design details from designs.txt into trialsByNct."""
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
            alloc = clean_str(row.allocation)
            if alloc: rec_design["allocation"] = alloc
            model = clean_str(row.intervention_model)
            if model: rec_design["interventionModel"] = model
            model_desc = clean_str(row.intervention_model_description)
            if model_desc: rec_design["interventionModelDescription"] = model_desc
            purpose = clean_str(row.primary_purpose)
            if purpose: rec_design["primaryPurpose"] = purpose
            obs = clean_str(row.observational_model)
            if obs: rec_design["observationalModel"] = obs
            tp = clean_str(row.time_perspective)
            if tp: rec_design["timePerspective"] = tp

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
    return [label for label, flag in age_flags if str(flag).lower() in ("t", "true", "1")]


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
            gender = clean_str(row.gender)
            if gender: rec_elig["sex"] = gender
            min_age = clean_str(row.minimum_age)
            if min_age: rec_elig["minimumAge"] = min_age
            max_age = clean_str(row.maximum_age)
            if max_age: rec_elig["maximumAge"] = max_age
            healthy = clean_str(row.healthy_volunteers)
            if healthy: rec_elig["healthyVolunteers"] = healthy
            if include_criteria:
                crit = clean_str(row.criteria)
                if crit: rec_elig["eligibilityCriteria"] = crit
            pop = clean_str(row.population)
            if pop: rec_elig["studyPopulation"] = pop
            samp = clean_str(row.sampling_method)
            if samp: rec_elig["samplingMethod"] = samp
            if hasattr(row, "gender_based"):
                gb = clean_str(row.gender_based)
                if gb: rec_elig["genderBased"] = gb
            if hasattr(row, "gender_description"):
                gd = clean_str(row.gender_description)
                if gd: rec_elig["genderDescription"] = gd
            rec_elig["stdAges"] = parse_standard_ages(row)


def get_conditions(
    dir_path: Path,
    ncts: Sequence[str],
    trialsByNct: dict[str, dict[str, Any]],
) -> None:
    """Populates conditions list in trialsByNct using conditions.txt."""
    cond_file = dir_path / "conditions.txt"
    for nct, term in extract_raw_conditions(ncts, cond_file):
        if nct in trialsByNct:
            trialsByNct[nct]["conditions"].append(term)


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
        for row in df_ion.itertuples(index=False):
            name = clean_str(row.name)
            iid = clean_str(row.intervention_id)
            if name and iid:
                key = (str(row.nct_id), iid)
                otherNamesByKey.setdefault(key, []).append(name)

    intNameByKey: dict[tuple[str, str], str] = {}
    ints_file = dir_path / "interventions.txt"
    if ints_file.is_file():
        df_ints = read_aact_df(
            ints_file,
            ncts=ncts,
            usecols=["id", "nct_id", "intervention_type", "name", "description"],
        )
        for row in df_ints.itertuples(index=False):
            nct = str(row.nct_id)
            iid = clean_str(row.id) or ""
            name = clean_str(row.name)
            if not name:
                continue
            if iid:
                intNameByKey[(nct, iid)] = name
            if nct in trialsByNct:
                other_names = otherNamesByKey.get((nct, iid), [])
                trialsByNct[nct]["interventions"].append({
                    "type": clean_str(row.intervention_type),
                    "name": name,
                    "description": clean_str(row.description),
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
            gid = clean_str(row.design_group_id) or ""
            iid = clean_str(row.intervention_id) or ""
            iname = intNameByKey.get((nct, iid))
            if iname and gid:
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
            gid = clean_str(row.id) or ""
            if nct in trialsByNct:
                trialsByNct[nct]["armGroups"].append({
                    "label": clean_str(row.title),
                    "type": clean_str(row.group_type),
                    "description": clean_str(row.description),
                    "interventionNames": armIntsByKey.get((nct, gid), []),
                })


# ---------------------------------------------------------------------------
# 4. Main Orchestrator
# ---------------------------------------------------------------------------

def extract_clinical_info(
    nct_ids: str | Iterable[str],
    data_dir: Path | str,
    include_criteria: bool = True,
    include_descriptions: bool = True,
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
    if include_descriptions:
        get_descriptions(dir_path, unique_ncts, trialsByNct)
    get_designs(dir_path, unique_ncts, trialsByNct)
    get_eligibilities(dir_path, unique_ncts, trialsByNct, include_criteria=include_criteria)
    get_conditions(dir_path, unique_ncts, trialsByNct)
    intNameByKey = get_interventions(dir_path, unique_ncts, trialsByNct)
    get_arm_groups(dir_path, unique_ncts, trialsByNct, intNameByKey)

    return trialsByNct


# Alias matching fetch_trials naming convention
fetch_trials = extract_clinical_info
