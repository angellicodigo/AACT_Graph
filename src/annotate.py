"""Offline Gemma-based Jev decision pipeline for clinical trial intervention annotation.

Matches clinical trial drug interventions to RxNorm RxCUIs via candidate selection
and scores relevant RxClasses (DISEASE, MOA, PE) with calibrated binary Jev decisions.
Outputs annotations.json for knowledge graph construction.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Optional, Sequence

from dotenv import find_dotenv, load_dotenv

# Ensure vLLM and PyTorch distributed backends bind to local IPv4 loopback
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")

# Add repository root and src directory to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from clinical_trial import extract_clinical_info, get_trial_interventions
from intervention_cleaner import prepare_interventions
from jev import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_ENTRIES,
    MAX_OPTIONS,
    DecisionOption,
    DecisionResult,
    JevRequest,
    average_option_distributions,
    build_candidate_selection_request,
    build_conversation,
    build_decision_prompt,
    build_single_class_verification_request,
    clean_token_text,
    decide_jev,
    decide_jev_batch,
    decide_single_pass_batch,
    extract_letter_prob_by_token,
    filter_top_candidates,
    finalize_class_scores,
    format_option_line,
    initialize_gemma_engine,
    is_valid_match,
    map_prob_by_option,
    normalize_class_probabilities,
    normalize_probabilities,
    resolve_model_path,
    score_output,
    trivial_class_scores,
)
from read_aact import sample_trials
from rxnav import getApproximateMatch, getRxClassesByRxcui

CANDIDATE_DRUG_TYPES = frozenset(
    {"DRUG", "BIOLOGICAL", "DIETARY SUPPLEMENT", "GENETIC", "OTHER"}
)


def format_trial_context(
    nct: str,
    trialRecord: Mapping[str, Any],
) -> str:
    """Builds a succinct clinical context narrative string for a trial protocol.

    Inputs:
        nct: Clinical trial NCT identifier.
        trialRecord: Dictionary of hydrated trial metadata fields from AACT.
    Outputs:
        Formatted clinical context narrative string.
    """
    briefTitle = trialRecord.get("briefTitle") or trialRecord.get("officialTitle") or "Unspecified Title"
    conditions = trialRecord.get("conditions", [])
    condStr = ", ".join(conditions) if conditions else "None specified"
    summary = trialRecord.get("description", {}).get("briefSummary") or ""

    return (
        f"Title: {briefTitle}\n"
        f"Conditions: {condStr}\n"
        f"Summary: {summary}"
    )


# Stored as matchProbability when the RxCUI was chosen by exact name match instead of by Jev
EXACT_MATCH_PROBABILITY = -1.0


def find_exact_name_match(
    rawName: str, rawCandidates: Sequence[Mapping[str, Any]]
) -> Optional[Mapping[str, Any]]:
    """Returns the RxNav candidate whose name equals the raw intervention string (case-insensitive), or None.

    Every candidate RxNav returned is compared, not only the ones Jev would see. When several RxCUIs share
    that name, the one with the highest RxNav score wins.
    """
    target = rawName.strip().lower()
    if not target:
        return None
    best: Optional[Mapping[str, Any]] = None
    bestScore = -1.0
    for cand in rawCandidates:
        name = str(cand.get("name") or "").strip().lower()
        if name != target or not str(cand.get("rxcui") or "").strip():
            continue
        try:
            score = float(cand.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        if score > bestScore:
            best, bestScore = cand, score
    return best


def resolve_trial_interventions(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    drugs: Sequence[tuple[str, str]],
    maxEntries: int = DEFAULT_MAX_ENTRIES,
    maxCandidates: int = DEFAULT_MAX_CANDIDATES,
    classCache: Optional[dict[str, list[dict[str, str]]]] = None,
) -> list[dict[str, Any]]:
    """Resolves all interventions in a trial via candidate selection and binary class scoring.

    Inputs:
        llm: Initialized vLLM engine instance.
        samplingParams: Sampling parameters configured for single-token top-20 logprob readout.
        trialContext: Formatted clinical context narrative of the trial.
        drugs: Sequence of (rawInterventionName, interventionType) tuples.
        maxEntries: Maximum entries requested from RxNav approximateTerm API (defaults to 100).
        maxCandidates: Maximum top candidates presented to Jev for selection (defaults to 25).
        classCache: Optional in-memory cache mapping RxCUI strings to MED-RT class records.
    Outputs:
        List of resolved intervention dictionaries containing verified RxCUIs and scored RxClasses.
    """
    classCache = classCache if classCache is not None else {}
    uniqueDrugs = list(dict.fromkeys(drugs))
    if not uniqueDrugs:
        return []

    # --- Call 1: Candidate Selection across top-25 names with terminal None option --------
    candidatesByDrug: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    candidateByNameByDrug: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    selectionRequests: list[JevRequest] = []
    selectionRequestDrugs: list[tuple[str, str]] = []

    exactMatchByDrug: dict[tuple[str, str], Mapping[str, Any]] = {}

    for drug in uniqueDrugs:
        rawName, _ = drug
        matchResult = getApproximateMatch(rawName, maxEntries=maxEntries)
        rawCandidates = matchResult.get("candidates", []) if matchResult else []
        # An RxNav name identical to the raw string (ignoring case) is used directly, without asking Jev
        exactCandidate = find_exact_name_match(rawName, rawCandidates)
        if exactCandidate is not None:
            exactMatchByDrug[drug] = exactCandidate
            continue
        topCandidates = filter_top_candidates(rawCandidates, maxCount=maxCandidates)
        if not topCandidates:
            continue

        candidatesByDrug[drug] = topCandidates
        candidateByNameByDrug[drug] = {str(c.get("name")): c for c in topCandidates}
        req = build_candidate_selection_request(trialContext, rawName, topCandidates)
        selectionRequests.append(req)
        selectionRequestDrugs.append(drug)

    matchedCandidateByDrug: dict[tuple[str, str], Mapping[str, Any]] = {}
    matchProbabilityByDrug: dict[tuple[str, str], float] = {}  # Jev's probability for the option it chose
    for drug, exactCandidate in exactMatchByDrug.items():
        matchedCandidateByDrug[drug] = exactCandidate
        matchProbabilityByDrug[drug] = EXACT_MATCH_PROBABILITY
    if selectionRequests:
        selectionResults = decide_jev_batch(llm, samplingParams, selectionRequests)
        for drug, result in zip(selectionRequestDrugs, selectionResults):
            # If Jev chose "None", the intervention has no valid match and is skipped
            if result.predictedOption == "None":
                continue
            chosenCandidate = candidateByNameByDrug[drug].get(result.predictedOption)
            if chosenCandidate is not None:
                matchedCandidateByDrug[drug] = chosenCandidate
                matchProbabilityByDrug[drug] = float(result.probByOption.get(result.predictedOption, 0.0))

    # --- Call 2: Binary Class Scoring (evaluating each class independently) ----------------
    classRequests: list[JevRequest] = []
    classRequestKeys: list[tuple[tuple[str, str], dict[str, str]]] = []
    classesByDrug: dict[tuple[str, str], list[dict[str, str]]] = {}

    for drug, cand in matchedCandidateByDrug.items():
        rxcui = str(cand["rxcui"])
        if rxcui not in classCache:
            classCache[rxcui] = getRxClassesByRxcui(rxcui, relaSource="MEDRT")
        classes = classCache[rxcui]
        classesByDrug[drug] = classes

        if len(classes) > 1:
            # Evaluate each class independently via binary yes/no questions
            drugName = str(cand.get("name") or drug[0])
            for clsInfo in classes:
                classRequests.append(
                    build_single_class_verification_request(trialContext, drugName, rxcui, clsInfo)
                )
                classRequestKeys.append((drug, clsInfo))

    rawScoresByDrug: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if classRequests:
        binaryResults = decide_single_pass_batch(llm, samplingParams, classRequests)
        for (drug, clsInfo), result in zip(classRequestKeys, binaryResults):
            probYes = result.probByOption.get("yes", 0.0)
            rawScoresByDrug.setdefault(drug, []).append({**dict(clsInfo), "score": probYes})

    # Normalize class scores per drug so that all scores sum to 1.0
    normalizedScoresByDrug: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for drug in matchedCandidateByDrug:
        classes = classesByDrug.get(drug, [])
        if not classes:
            normalizedScoresByDrug[drug] = []
        elif len(classes) == 1:
            normalizedScoresByDrug[drug] = [{**dict(classes[0]), "score": 1.0}]
        else:
            rawScored = rawScoresByDrug.get(drug, [])
            normalizedScoresByDrug[drug] = normalize_class_probabilities(rawScored)

    # Assemble resolved intervention records
    resolutions: list[dict[str, Any]] = []
    for drug in uniqueDrugs:
        cand = matchedCandidateByDrug.get(drug)
        if cand is None:
            continue
        rawName, itype = drug
        resolutions.append({
            "rawName": rawName,
            "interventionType": itype,
            "rxcui": str(cand["rxcui"]),
            "matchedName": str(cand.get("name") or rawName),
            "score": str(cand.get("score") or "0"),  # RxNav's string-similarity score, not Jev's confidence
            "matchProbability": round(matchProbabilityByDrug.get(drug, 0.0), 6),  # Jev's probability for this match
            "classes": normalizedScoresByDrug.get(drug, []),
        })
    return resolutions


def resolve_single_intervention(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    rawName: str,
    itype: str,
    maxEntries: int = DEFAULT_MAX_ENTRIES,
    maxCandidates: int = DEFAULT_MAX_CANDIDATES,
) -> Optional[dict[str, Any]]:
    """Resolves a single clinical trial intervention string to a verified RxCUI and scored RxClasses.

    Inputs:
        llm: Initialized vLLM engine instance.
        samplingParams: Sampling parameters configured for single-token readout.
        trialContext: Formatted clinical context narrative of the trial.
        rawName: Raw intervention name.
        itype: Intervention category type.
        maxEntries: Maximum entries requested from RxNav.
        maxCandidates: Maximum candidates evaluated by Jev selection.
    Outputs:
        Resolved intervention dictionary if successfully matched; None otherwise.
    """
    resolved = resolve_trial_interventions(
        llm, samplingParams, trialContext, [(rawName, itype)], maxEntries, maxCandidates
    )
    return resolved[0] if resolved else None


def save_checkpoint(
    annotationsByNct: Mapping[str, Any],
    outputPath: Path,
) -> None:
    """Safely saves in-progress trial annotations to disk using atomic rename.

    Inputs:
        annotationsByNct: Mapping of trial NCT IDs to their resolved annotation dictionaries.
        outputPath: Filesystem destination path for the output JSON file.
    Outputs:
        None (writes file to disk atomically).
    """
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outputPath.with_suffix(".tmp")
    with open(tmpPath, "w", encoding="utf-8") as f:
        json.dump(annotationsByNct, f, indent=2)
    tmpPath.replace(outputPath)


def resolve_data_directory() -> Path:
    """Finds and resolves the local directory containing raw AACT clinical trial exports.

    Inputs:
        None (reads environment or checks default repository locations).
    Outputs:
        Path pointing to the verified raw AACT data directory.
    """
    load_dotenv(find_dotenv())
    envDataDir = os.getenv("AACT_DATA_DIR", "").strip()
    if envDataDir and Path(envDataDir).expanduser().resolve().is_dir():
        return Path(envDataDir).expanduser().resolve()

    candidateDirs = [
        d for d in (REPO_ROOT / "data" / "raw").iterdir()
        if d.is_dir() and (d / "studies.txt").is_file()
    ] if (REPO_ROOT / "data" / "raw").is_dir() else []

    if candidateDirs:
        return candidateDirs[0]
    return REPO_ROOT / "data" / "raw" / "20261024_export_ctgov"


def annotate_trials(
    n: Optional[int] = None,
    study_types: tuple[str, ...] = ("INTERVENTIONAL",),
    statuses: Optional[tuple[str, ...]] = ("COMPLETED",),
    random_seed: Optional[int] = None,
    max_entries: int = DEFAULT_MAX_ENTRIES,
    hasResults: bool = False,
    output_path: Path | str = "annotations.json",
    checkpoint_interval: int = 10,
    llm: Optional[Any] = None,
    samplingParams: Optional[Any] = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> dict[str, Any]:
    """Orchestrates sampling, intervention cleaning, candidate selection, and RxClass scoring across trials.

    Inputs:
        n: Number of trials to sample (None samples all eligible trials).
        study_types: Tuple of allowed study type strings (e.g. 'INTERVENTIONAL').
        statuses: Tuple of allowed overall study status strings.
        random_seed: Optional integer seed for reproducible trial sampling.
        max_entries: Maximum entries queried from RxNav per intervention.
        hasResults: Whether to restrict selection to trials with summary results.
        output_path: Destination filesystem path for annotations.json.
        checkpoint_interval: Number of processed trials between checkpoint saves.
        llm: Optional pre-initialized vLLM engine instance.
        samplingParams: Optional pre-configured vLLM SamplingParams instance.
        max_candidates: Maximum top candidates presented to Jev for selection.
    Outputs:
        Dictionary mapping NCT IDs to their finalized intervention annotations.
    """
    dataDir = resolve_data_directory()
    outputPath = Path(output_path).resolve()
    if outputPath.is_dir() or str(output_path).endswith(("/", "\\")):
        outputPath = outputPath / "annotations.json"
    seed = random_seed if random_seed is not None else int(os.getenv("RANDOM_SEED", 42))
    rng = random.Random(seed)

    if llm is None or samplingParams is None:
        modelPath = resolve_model_path()
        print(f"Loading Gemma model from: {modelPath}", flush=True)
        llm, samplingParams = initialize_gemma_engine(modelPath)

    studiesFile = dataDir / "studies.txt"
    print(f"Sampling eligible trials from: {studiesFile}", flush=True)
    selectedNcts = sample_trials(
        n=n,
        study_types=study_types,
        statuses=statuses,
        studies_file=studiesFile,
        rng=rng,
        has_results=hasResults,
    )
    print(f"Selected {len(selectedNcts)} trials. Hydrating clinical info from {dataDir}...", flush=True)

    trialRecordsByNct = extract_clinical_info(selectedNcts, dataDir)
    print(f"Hydrated clinical records for {len(trialRecordsByNct)} trials.", flush=True)

    interventionsFile = dataDir / "interventions.txt"
    print(f"Extracting drug interventions from: {interventionsFile}", flush=True)
    allInterventions = get_trial_interventions(selectedNcts, interventionsFile)
    rawTrialDrugs = [
        (nct, rawName, itype)
        for nct, rawName, itype in allInterventions
        if not itype or itype in CANDIDATE_DRUG_TYPES
    ]

    # Clean bad symbols, filter sentinels, and split combination therapies per trial
    drugsByNct: dict[str, list[tuple[str, str]]] = {}
    for nct, rawName, itype in rawTrialDrugs:
        sanitizedPairs = prepare_interventions([(rawName, itype)])
        for cleanName, cleanType in sanitizedPairs:
            drugsByNct.setdefault(nct, []).append((cleanName, cleanType))

    totalDrugs = sum(len(v) for v in drugsByNct.values())
    print(f"Prepared {totalDrugs} sanitized interventions across {len(drugsByNct)} trials.", flush=True)

    annotationsByNct: dict[str, Any] = {}
    if outputPath.is_file():
        try:
            with open(outputPath, "r", encoding="utf-8") as f:
                annotationsByNct = json.load(f)
            annotatedCount = sum(1 for d in annotationsByNct.values() if d.get("interventions"))
            print(f"Loaded existing checkpoint: {annotatedCount} annotated ({len(annotationsByNct)} processed).", flush=True)
        except Exception:
            annotationsByNct = {}

    totalTrials = len(selectedNcts)
    processedSinceCheckpoint = 0
    classCache: dict[str, list[dict[str, str]]] = {}
    print(f"Starting trial annotation loop ({totalTrials} trials to evaluate)...", flush=True)

    for idx, nct in enumerate(selectedNcts, start=1):
        if nct in annotationsByNct:
            continue

        trialRecord = trialRecordsByNct.get(nct, {})
        trialContext = format_trial_context(nct, trialRecord)
        drugs = drugsByNct.get(nct, [])

        matchedInterventions = resolve_trial_interventions(
            llm=llm,
            samplingParams=samplingParams,
            trialContext=trialContext,
            drugs=drugs,
            maxEntries=max_entries,
            maxCandidates=max_candidates,
            classCache=classCache,
        )

        annotationsByNct[nct] = {
            "interventions": matchedInterventions,
        }

        processedSinceCheckpoint += 1
        if processedSinceCheckpoint >= checkpoint_interval:
            save_checkpoint(annotationsByNct, outputPath)
            processedSinceCheckpoint = 0
            annotatedCount = sum(1 for d in annotationsByNct.values() if d.get("interventions"))
            print(
                f"[{idx}/{totalTrials}] Saved checkpoint: {annotatedCount} trials annotated "
                f"({len(annotationsByNct)} processed).",
                flush=True,
            )

    save_checkpoint(annotationsByNct, outputPath)
    annotatedCount = sum(1 for d in annotationsByNct.values() if d.get("interventions"))
    print(
        f"Annotation complete! Successfully annotated {annotatedCount} trials "
        f"({len(annotationsByNct)} processed) to: {outputPath}",
        flush=True,
    )
    return annotationsByNct


def main() -> None:
    """Parses command line arguments and initiates the trial annotation workflow.

    Inputs:
        None (reads arguments from sys.argv).
    Outputs:
        None (runs annotation process and writes output JSON).
    """
    parser = argparse.ArgumentParser(description="Annotate AACT trials using offline Gemma Jev engine.")
    parser.add_argument("-n", type=int, default=None, help="Number of trials to sample (default: all)")
    parser.add_argument("--study_types", nargs="+", default=["INTERVENTIONAL"], help="Allowed study types")
    parser.add_argument("--statuses", nargs="+", default=["COMPLETED"], help="Allowed overall statuses")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--max_entries", type=int, default=DEFAULT_MAX_ENTRIES, help="Max RxNav approximateTerm entries (1-100)")
    parser.add_argument("--max_candidates", type=int, default=DEFAULT_MAX_CANDIDATES, help="Max candidate concepts Jev evaluates (default: 25)")
    parser.add_argument("--has_results", action="store_true", help="Only trials with posted summary results")
    parser.add_argument("--output", type=str, default="annotations.json", help="Output JSON path")
    parser.add_argument("--checkpoint_interval", type=int, default=10, help="Save interval in trials")

    args = parser.parse_args()

    annotate_trials(
        n=args.n,
        study_types=tuple(args.study_types),
        statuses=tuple(args.statuses) if args.statuses else None,
        random_seed=args.seed,
        max_entries=args.max_entries,
        hasResults=args.has_results,
        max_candidates=args.max_candidates,
        output_path=args.output,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()
