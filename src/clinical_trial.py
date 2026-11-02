"""Clinical trial payload extraction and module builders for AACT data."""

from pathlib import Path
from typing import Any, Optional
import pandas as pd

try:
    from extract import get_aact_first_row, get_aact_rows
except ImportError:
    from src.extract import get_aact_first_row, get_aact_rows


def build_status_module(study: dict[str, Any]) -> dict[str, Any]:
    """Constructs the status module from studies.txt."""
    return {
        "overallStatus": study.get("overall_status"),
        "startDate": study.get("start_date"),
        "lastUpdatedPostDate": study.get("last_update_posted_date"),
    }


def build_description_module(dir_path: Path, nct_id: str) -> dict[str, Any]:
    """Constructs the description module from brief and detailed summaries."""
    brief_summary = get_aact_first_row(
        dir_path / "brief_summaries.txt",
        nct_id,
        usecols=["nct_id", "description"],
    )
    detailed_desc = get_aact_first_row(
        dir_path / "detailed_descriptions.txt",
        nct_id,
        usecols=["nct_id", "description"],
    )
    return {
        "briefSummary": brief_summary.get("description"),
        "detailedDescription": detailed_desc.get("description"),
    }


def build_design_module(study: dict[str, Any], design: dict[str, Any]) -> dict[str, Any]:
    """Constructs the design module from studies.txt and designs.txt."""
    masking_keys = (
        "masking",
        "masking_description",
        "subject_masked",
        "caregiver_masked",
        "investigator_masked",
        "outcomes_assessor_masked",
    )
    masking_info = {k: design[k] for k in masking_keys if pd.notna(design.get(k))}

    return {
        "studyType": study.get("study_type"),
        "phases": [study["phase"]] if pd.notna(study.get("phase")) else [],
        "allocation": design.get("allocation"),
        "interventionModel": design.get("intervention_model"),
        "interventionModelDescription": design.get("intervention_model_description"),
        "primaryPurpose": design.get("primary_purpose"),
        "observationalModel": design.get("observational_model"),
        "timePerspective": design.get("time_perspective"),
        "maskingInfo": masking_info,
        "enrollmentInfo": {
            "count": study.get("enrollment"),
            "type": study.get("enrollment_type"),
        },
    }


def build_eligibility_module(eligibility: dict[str, Any]) -> dict[str, Any]:
    """Constructs the eligibility module from eligibilities.txt."""
    age_flag_map = (
        ("CHILD", eligibility.get("child")),
        ("ADULT", eligibility.get("adult")),
        ("OLDER_ADULT", eligibility.get("older_adult")),
    )
    std_ages = [label for label, flag in age_flag_map if flag in ("t", "true", "True", "1")]

    return {
        "eligibilityCriteria": eligibility.get("criteria"),
        "healthyVolunteers": eligibility.get("healthy_volunteers"),
        "sex": eligibility.get("gender"),
        "genderBased": eligibility.get("gender_based"),
        "genderDescription": eligibility.get("gender_description"),
        "minimumAge": eligibility.get("minimum_age"),
        "maximumAge": eligibility.get("maximum_age"),
        "stdAges": std_ages,
        "studyPopulation": eligibility.get("population"),
        "samplingMethod": eligibility.get("sampling_method"),
    }


def build_interventions_module(
    dir_path: Path,
    nct_id: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Constructs the interventions list and an intervention-name-by-id lookup."""
    otherNamesByInterventionId: dict[str, list[str]] = {}
    for r in get_aact_rows(
        dir_path / "intervention_other_names.txt",
        nct_id,
        usecols=["nct_id", "intervention_id", "name"],
    ):
        iid = r.get("intervention_id")
        name = r.get("name")
        if pd.notna(iid) and pd.notna(name):
            otherNamesByInterventionId.setdefault(iid, []).append(name.strip())

    interventions_rows = get_aact_rows(
        dir_path / "interventions.txt",
        nct_id,
        usecols=["id", "nct_id", "intervention_type", "name", "description"],
    )
    interventions = [
        {
            "type": r.get("intervention_type"),
            "name": r.get("name"),
            "description": r.get("description"),
            "otherNames": otherNamesByInterventionId.get(r.get("id", ""), []),
        }
        for r in interventions_rows
    ]

    interventionNameById = {
        r["id"]: r.get("name")
        for r in interventions_rows
        if pd.notna(r.get("id"))
    }
    return interventions, interventionNameById


def build_arm_groups_module(
    dir_path: Path,
    nct_id: str,
    interventionNameById: dict[str, str],
) -> list[dict[str, Any]]:
    """Constructs arm groups mapped to their intervention names."""
    interventionNamesByGroupId: dict[str, list[str]] = {}
    for r in get_aact_rows(
        dir_path / "design_group_interventions.txt",
        nct_id,
        usecols=["nct_id", "design_group_id", "intervention_id"],
    ):
        gid = r.get("design_group_id")
        iid = r.get("intervention_id")
        if gid and iid and iid in interventionNameById:
            interventionNamesByGroupId.setdefault(gid, []).append(interventionNameById[iid])

    arm_groups_rows = get_aact_rows(
        dir_path / "design_groups.txt",
        nct_id,
        usecols=["id", "nct_id", "group_type", "title", "description"],
    )
    return [
        {
            "label": r.get("title"),
            "type": r.get("group_type"),
            "description": r.get("description"),
            "interventionNames": interventionNamesByGroupId.get(r.get("id", ""), []),
        }
        for r in arm_groups_rows
    ]


def extract_clinical_info(nct_id: str, data_dir: Path | str) -> dict[str, Any]:
    """Extracts a structured clinical study payload for a single NCT ID from AACT flat files."""
    dir_path = Path(data_dir)

    study_cols = [
        "nct_id",
        "brief_title",
        "official_title",
        "overall_status",
        "start_date",
        "last_update_posted_date",
        "study_type",
        "phase",
        "enrollment",
        "enrollment_type",
    ]
    study = get_aact_first_row(dir_path / "studies.txt", nct_id, usecols=study_cols)
    if not study:
        return {}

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
    design = get_aact_first_row(dir_path / "designs.txt", nct_id, usecols=design_cols)

    eligibility_cols = [
        "nct_id",
        "criteria",
        "healthy_volunteers",
        "gender",
        "gender_based",
        "gender_description",
        "minimum_age",
        "maximum_age",
        "population",
        "sampling_method",
        "child",
        "adult",
        "older_adult",
    ]
    eligibility = get_aact_first_row(dir_path / "eligibilities.txt", nct_id, usecols=eligibility_cols)

    conditions_rows = get_aact_rows(dir_path / "conditions.txt", nct_id, usecols=["name"])
    conditions = [r["name"].strip() for r in conditions_rows if pd.notna(r.get("name"))]

    interventions, interventionNameById = build_interventions_module(dir_path, nct_id)
    arm_groups = build_arm_groups_module(dir_path, nct_id, interventionNameById)

    return {
        "nctId": study.get("nct_id"),
        "briefTitle": study.get("brief_title"),
        "officialTitle": study.get("official_title"),
        "status": build_status_module(study),
        "description": build_description_module(dir_path, nct_id),
        "conditions": conditions,
        "design": build_design_module(study, design),
        "eligibility": build_eligibility_module(eligibility),
        "interventions": interventions,
        "armGroups": arm_groups,
    }
