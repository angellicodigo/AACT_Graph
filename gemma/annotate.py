"""Offline Gemma-based Jev decision engine for clinical trial intervention annotation.

Matches clinical trial drug interventions to RxNorm RxCUIs via binary verification
and scores relevant RxClasses (DISEASE, MoA, PE) with calibrated Jev probabilities.
Outputs annotations.json for graph construction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Optional, Sequence, Set
from dotenv import find_dotenv, load_dotenv

# Ensure vLLM and PyTorch distributed backends bind to local IPv4 loopback.
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")

# Add repository root and src directory to sys.path so src imports succeed
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from read_aact import sample_trials
from clinical_trial import extract_clinical_info, get_trial_interventions
from rxnav import getApproximateMatch, getRxClassesByRxcui

try:
    from vllm import LLM, SamplingParams
    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False


CANDIDATE_DRUG_TYPES = frozenset(
    {"DRUG", "BIOLOGICAL", "DIETARY SUPPLEMENT", "GENETIC", "OTHER"}
)


@dataclass(frozen=True)
class DecisionOption:
    label: str
    description: str


@dataclass(frozen=True)
class DecisionResult:
    predictedOption: str
    probByOption: Mapping[str, float]
    validMass: float
    isConfident: bool


def resolve_model_path() -> str:
    """Resolves Gemma model directory from GEMMA_PATH environment variable."""
    load_dotenv(find_dotenv())
    modelPath = os.getenv("GEMMA_PATH")
    if not modelPath:
        raise ValueError("GEMMA_PATH environment variable not found in .env or system environment.")
    if not os.path.isdir(modelPath):
        raise FileNotFoundError(f"Model directory specified by GEMMA_PATH does not exist: {modelPath}")
    return modelPath


def initialize_gemma_engine(modelPath: str) -> tuple[Any, Any]:
    """Initializes offline vLLM engine and single-token sampling parameters."""
    if not HAS_VLLM:
        raise RuntimeError("vllm is not installed or available in this environment.")
    engine = LLM(
        model=modelPath,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
    )
    samplingParams = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        top_p=1.0,
        logprobs=20,
    )
    return engine, samplingParams


def clean_token_text(rawToken: str) -> str:
    return rawToken.strip().lstrip("\u2581").strip().rstrip(").:").upper()


def format_option_line(index: int, option: DecisionOption) -> str:
    letter = chr(ord("A") + index)
    return f"({letter}) {option.label}: {option.description}"


def build_decision_prompt(context: str, question: str, options: Sequence[DecisionOption]) -> str:
    optionsText = "\n".join(format_option_line(i, opt) for i, opt in enumerate(options))
    return (
        f"<note>\n{context}\n</note>\n\n"
        f"{question}\n"
        f"Options:\n{optionsText}\n"
        f"Answer with a single letter."
    )


def format_chat_prompt(tokenizer: Any, userMessage: str, assistantPrefill: str = "Answer: (") -> str:
    messages = [
        {"role": "user", "content": userMessage},
        {"role": "assistant", "content": assistantPrefill},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        continue_final_message=True,
        add_generation_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
    )


def extract_letter_prob_by_token(
    logprobByTokenId: Mapping[int, Any],
    validLetters: Set[str],
) -> Mapping[str, float]:
    probByLetter: dict[str, float] = {}
    for logprobObj in logprobByTokenId.values():
        decodedToken = getattr(logprobObj, "decoded_token", "")
        cleanedLetter = clean_token_text(decodedToken)
        if cleanedLetter in validLetters and len(cleanedLetter) == 1:
            tokenProb = math.exp(logprobObj.logprob)
            probByLetter[cleanedLetter] = probByLetter.get(cleanedLetter, 0.0) + tokenProb
    return probByLetter


def normalize_probabilities(probByKey: Mapping[str, float], totalMass: float) -> Mapping[str, float]:
    if totalMass <= 0.0:
        return {k: 0.0 for k in probByKey}
    return {k: v / totalMass for k, v in probByKey.items()}


def map_prob_by_option(
    probByLetter: Mapping[str, float],
    letterByOption: Mapping[str, str],
) -> Mapping[str, float]:
    return {
        option: probByLetter.get(letter, 0.0)
        for option, letter in letterByOption.items()
    }


def average_option_distributions(
    forwardProbByOption: Mapping[str, float],
    reverseProbByOption: Mapping[str, float],
) -> Mapping[str, float]:
    return {
        option: (forwardProbByOption.get(option, 0.0) + reverseProbByOption.get(option, 0.0)) / 2.0
        for option in forwardProbByOption
    }


def evaluate_single_pass(
    llm: Any,
    samplingParams: Any,
    formattedPrompt: str,
    letterByOption: Mapping[str, str],
) -> tuple[Mapping[str, float], float]:
    outputs = llm.generate([formattedPrompt], samplingParams, use_tqdm=False)
    logprobByTokenId = outputs[0].outputs[0].logprobs[0]
    validLetters = set(letterByOption.values())

    rawProbByLetter = extract_letter_prob_by_token(logprobByTokenId, validLetters)
    validMass = sum(rawProbByLetter.values())
    normalizedProbByLetter = normalize_probabilities(rawProbByLetter, validMass)
    probByOption = map_prob_by_option(normalizedProbByLetter, letterByOption)

    return probByOption, validMass


def decide_jev(
    llm: Any,
    samplingParams: Any,
    context: str,
    question: str,
    options: Sequence[DecisionOption],
) -> DecisionResult:
    """Executes a two-pass order-debiased Jev decision."""
    tokenizer = llm.get_tokenizer()
    reversedOptions = list(reversed(options))

    letterByOptionForward = {
        opt.label: chr(ord("A") + i) for i, opt in enumerate(options)
    }
    letterByOptionReverse = {
        opt.label: chr(ord("A") + i) for i, opt in enumerate(reversedOptions)
    }

    forwardPromptText = build_decision_prompt(context, question, options)
    reversePromptText = build_decision_prompt(context, question, reversedOptions)

    forwardFormattedPrompt = format_chat_prompt(tokenizer, forwardPromptText)
    reverseFormattedPrompt = format_chat_prompt(tokenizer, reversePromptText)

    forwardProbByOption, forwardMass = evaluate_single_pass(
        llm, samplingParams, forwardFormattedPrompt, letterByOptionForward
    )
    reverseProbByOption, reverseMass = evaluate_single_pass(
        llm, samplingParams, reverseFormattedPrompt, letterByOptionReverse
    )

    averagedProbByOption = average_option_distributions(forwardProbByOption, reverseProbByOption)
    avgMass = (forwardMass + reverseMass) / 2.0
    winningOption = max(averagedProbByOption.items(), key=lambda kv: kv[1])[0]

    return DecisionResult(
        predictedOption=winningOption,
        probByOption=averagedProbByOption,
        validMass=avgMass,
        isConfident=avgMass >= 0.5,
    )


def format_trial_context(
    nct: str,
    trialRecord: Mapping[str, Any],
) -> str:
    """Builds a succinct clinical context string for a trial."""
    briefTitle = trialRecord.get("briefTitle") or trialRecord.get("officialTitle") or "Unspecified Title"
    statusInfo = trialRecord.get("status", {})
    overallStatus = statusInfo.get("overallStatus") or "Unspecified"
    conditions = trialRecord.get("conditions", [])
    condStr = ", ".join(conditions) if conditions else "None specified"
    summary = trialRecord.get("description", {}).get("briefSummary") or ""
    if len(summary) > 500:
        summary = summary[:500] + "..."

    return (
        f"Trial ID: {nct}\n"
        f"Title: {briefTitle}\n"
        f"Status: {overallStatus}\n"
        f"Conditions: {condStr}\n"
        f"Summary: {summary}"
    )


def verify_drug_candidate(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    rawIntervention: str,
    candidateName: str,
    candidateRxcui: str,
) -> tuple[bool, float]:
    """Asks Jev whether a candidate RxNorm concept accurately matches the intervention."""
    question = (
        f'Trial Intervention: "{rawIntervention}"\n'
        f'Candidate RxNorm Concept: "{candidateName}" (RxCUI: {candidateRxcui})\n\n'
        f'Is this candidate an accurate, valid drug match for the trial intervention?'
    )
    options = [
        DecisionOption("yes", "valid drug match"),
        DecisionOption("no", "not a match / wrong entity"),
    ]

    result = decide_jev(llm, samplingParams, trialContext, question, options)
    probYes = result.probByOption.get("yes", 0.0)
    isValid = (result.predictedOption == "yes") and (probYes >= 0.5)
    return isValid, probYes


def score_rxclasses_with_jev(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    drugName: str,
    rxcui: str,
    classes: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Evaluates MED-RT classes with Jev, returning normalized probabilities summing to 1.0."""
    if not classes:
        return []

    # If only 1 class exists, probability mass is 1.0
    if len(classes) == 1:
        single = dict(classes[0])
        single["score"] = 1.0
        return [single]

    # Jev multiple choice supports up to 10 options cleanly
    candidateClasses = list(classes)[:10]
    options = [
        DecisionOption(
            label=f"C{idx}",
            description=f"[{c['classType']}] {c['rela']} -> {c['className']}",
        )
        for idx, c in enumerate(candidateClasses)
    ]

    question = (
        f'Drug: "{drugName}" (RxCUI: {rxcui})\n'
        f'Which of the following biological mechanism(s), physiological effect(s), '
        f'or disease indication(s) is this clinical trial primarily investigating or targeting?'
    )

    result = decide_jev(llm, samplingParams, trialContext, question, options)

    # Attach calibrated probabilities
    rawScores = [result.probByOption.get(f"C{idx}", 0.0) for idx in range(len(candidateClasses))]
    totalScore = sum(rawScores)
    if totalScore <= 0.0:
        evenScore = round(1.0 / len(candidateClasses), 4)
        normalizedScores = [evenScore] * len(candidateClasses)
    else:
        normalizedScores = [round(s / totalScore, 4) for s in rawScores]

    # Ensure exact sum to 1.0
    diff = round(1.0 - sum(normalizedScores), 4)
    if normalizedScores:
        normalizedScores[0] = round(normalizedScores[0] + diff, 4)

    scoredClasses: list[dict[str, Any]] = []
    for clsDict, score in zip(candidateClasses, normalizedScores):
        if score > 0.0:
            entry = dict(clsDict)
            entry["score"] = score
            scoredClasses.append(entry)

    # Sort descending by score
    scoredClasses.sort(key=lambda x: x["score"], reverse=True)
    return scoredClasses


def resolve_single_intervention(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    rawName: str,
    itype: str,
    maxEntries: int,
) -> Optional[dict[str, Any]]:
    """Resolves a raw intervention string to verified RxCUI and scored RxClasses."""
    matchResult = getApproximateMatch(rawName, maxEntries=maxEntries)
    if not matchResult or not matchResult.get("candidates"):
        return None

    candidates = matchResult["candidates"]
    # Sort candidates by RxNav score descending
    sortedCandidates = sorted(
        candidates,
        key=lambda c: float(c.get("score") or 0.0),
        reverse=True,
    )

    matchedCandidate: Optional[Mapping[str, Any]] = None
    for cand in sortedCandidates:
        candRxcui = cand.get("rxcui")
        candName = cand.get("name")
        if not candRxcui or not candName:
            continue

        isValid, _ = verify_drug_candidate(
            llm=llm,
            samplingParams=samplingParams,
            trialContext=trialContext,
            rawIntervention=rawName,
            candidateName=candName,
            candidateRxcui=candRxcui,
        )
        if isValid:
            matchedCandidate = cand
            break

    if not matchedCandidate:
        return None

    rxcui = str(matchedCandidate["rxcui"])
    canonicalName = str(matchedCandidate.get("name") or rawName)
    rxnavScore = str(matchedCandidate.get("score") or "0")

    # Fetch classes from MED-RT (DISEASE, MOA, PE)
    rawClasses = getRxClassesByRxcui(rxcui, relaSource="MEDRT")
    scoredClasses = score_rxclasses_with_jev(
        llm=llm,
        samplingParams=samplingParams,
        trialContext=trialContext,
        drugName=canonicalName,
        rxcui=rxcui,
        classes=rawClasses,
    )

    return {
        "rawName": rawName,
        "interventionType": itype,
        "rxcui": rxcui,
        "matchedName": canonicalName,
        "score": rxnavScore,
        "classes": scoredClasses,
    }


def save_checkpoint(
    annotationsByNct: Mapping[str, Any],
    outputPath: Path,
) -> None:
    """Safely saves annotations to output JSON file."""
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = outputPath.with_suffix(".tmp")
    with open(tmpPath, "w", encoding="utf-8") as f:
        json.dump(annotationsByNct, f, indent=2)
    tmpPath.replace(outputPath)


def resolve_data_directory() -> Path:
    """Finds the AACT data directory from .env or workspace default."""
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
    max_entries: int = 100,
    hasResults: bool = False,
    output_path: Path | str = "annotations.json",
    checkpoint_interval: int = 10,
    llm: Optional[Any] = None,
    samplingParams: Optional[Any] = None,
) -> dict[str, Any]:
    """Runs Jev drug resolution and RxClass scoring across clinical trials."""
    dataDir = resolve_data_directory()
    outputPath = Path(output_path).resolve()
    if outputPath.is_dir() or str(output_path).endswith(("/", "\\")):
        outputPath = outputPath / "annotations.json"
    seed = random_seed if random_seed is not None else int(os.getenv("RANDOM_SEED", 42))
    rng = random.Random(seed)

    # 1. Initialize Gemma engine if not passed
    if llm is None or samplingParams is None:
        modelPath = resolve_model_path()
        print(f"Loading Gemma model from: {modelPath}", flush=True)
        llm, samplingParams = initialize_gemma_engine(modelPath)

    # 2. Sample eligible trials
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

    # 3. Hydrate trial clinical info for context
    trialRecordsByNct = extract_clinical_info(selectedNcts, dataDir)
    print(f"Hydrated clinical records for {len(trialRecordsByNct)} trials.", flush=True)

    # 4. Extract drug interventions
    interventionsFile = dataDir / "interventions.txt"
    print(f"Extracting drug interventions from: {interventionsFile}", flush=True)
    allInterventions = get_trial_interventions(selectedNcts, interventionsFile)
    trialDrugs = [
        (nct, rawName, itype)
        for nct, rawName, itype in allInterventions
        if not itype or itype in CANDIDATE_DRUG_TYPES
    ]

    drugsByNct: dict[str, list[tuple[str, str]]] = {}
    for nct, rawName, itype in trialDrugs:
        drugsByNct.setdefault(nct, []).append((rawName, itype))
    print(f"Found {len(trialDrugs)} candidate interventions across {len(drugsByNct)} trials.", flush=True)

    # Load existing checkpoint if present
    annotationsByNct: dict[str, Any] = {}
    if outputPath.is_file():
        try:
            with open(outputPath, "r", encoding="utf-8") as f:
                annotationsByNct = json.load(f)
            annotatedCount = sum(1 for d in annotationsByNct.values() if d.get("interventions"))
            print(f"Loaded existing checkpoint: {annotatedCount} annotated ({len(annotationsByNct)} processed).", flush=True)
        except Exception:
            annotationsByNct = {}

    # 5. Process trials with Jev
    totalTrials = len(selectedNcts)
    processedSinceCheckpoint = 0
    print(f"Starting trial annotation loop ({totalTrials} trials to evaluate)...", flush=True)

    for idx, nct in enumerate(selectedNcts, start=1):
        if nct in annotationsByNct:
            continue

        trialRecord = trialRecordsByNct.get(nct, {})
        trialContext = format_trial_context(nct, trialRecord)
        drugs = drugsByNct.get(nct, [])

        matchedInterventions: list[dict[str, Any]] = []
        for rawName, itype in drugs:
            resolution = resolve_single_intervention(
                llm=llm,
                samplingParams=samplingParams,
                trialContext=trialContext,
                rawName=rawName,
                itype=itype,
                maxEntries=max_entries,
            )
            if resolution:
                matchedInterventions.append(resolution)

        # Record trial so checkpoint and resumption skip already processed trials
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

    # Final save
    save_checkpoint(annotationsByNct, outputPath)
    annotatedCount = sum(1 for d in annotationsByNct.values() if d.get("interventions"))
    print(
        f"Annotation complete! Successfully annotated {annotatedCount} trials "
        f"({len(annotationsByNct)} processed) to: {outputPath}",
        flush=True,
    )
    return annotationsByNct


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate AACT trials using offline Gemma Jev engine.")
    parser.add_argument("-n", type=int, default=None, help="Number of trials to sample (default: all)")
    parser.add_argument("--study_types", nargs="+", default=["INTERVENTIONAL"], help="Allowed study types")
    parser.add_argument("--statuses", nargs="+", default=["COMPLETED"], help="Allowed overall statuses")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--max_entries", type=int, default=100, help="Max RxNav approximateTerm entries (1-100)")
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
        output_path=args.output,
        checkpoint_interval=args.checkpoint_interval,
    )


if __name__ == "__main__":
    main()
