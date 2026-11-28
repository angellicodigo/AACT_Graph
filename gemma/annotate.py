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


def build_conversation(userMessage: str, assistantPrefill: str = "Answer: (") -> list[dict[str, str]]:
    return [
        {"role": "user", "content": userMessage},
        {"role": "assistant", "content": assistantPrefill},
    ]


def extract_letter_prob_by_token(
    logprobByTokenId: Mapping[int, Any],
    validLetters: Set[str],
) -> Mapping[str, float]:
    probByLetter: dict[str, float] = {}
    for logprobObj in logprobByTokenId.values():
        decodedToken = getattr(logprobObj, "decoded_token", "") or ""
        cleanedLetter = clean_token_text(decodedToken)
        if len(cleanedLetter) == 1 and cleanedLetter in validLetters:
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


def score_output(
    output: Any,
    letterByOption: Mapping[str, str],
) -> tuple[Mapping[str, float], float]:
    """Turns one vLLM RequestOutput into (probability by option, valid-letter mass)."""
    logprobByTokenId = output.outputs[0].logprobs[0]
    validLetters = set(letterByOption.values())

    rawProbByLetter = extract_letter_prob_by_token(logprobByTokenId, validLetters)
    validMass = sum(rawProbByLetter.values())
    normalizedProbByLetter = normalize_probabilities(rawProbByLetter, validMass)
    probByOption = map_prob_by_option(normalizedProbByLetter, letterByOption)

    return probByOption, validMass


MAX_OPTIONS = 26  # one letter per option, A-Z
DEFAULT_MAX_CANDIDATES = 100  # all RxNav candidates are eligible; Jev checks them best-first, in chunks
VERIFY_CHUNK = 5  # candidates verified per drug per batched Jev round


@dataclass(frozen=True)
class JevRequest:
    context: str
    question: str
    options: Sequence[DecisionOption]


def decide_jev_batch(
    llm: Any,
    samplingParams: Any,
    requests: Sequence[JevRequest],
) -> list[DecisionResult]:
    """Runs two-pass (forward + reversed option order) Jev decisions for many requests in ONE engine call."""
    if not requests:
        return []

    conversations: list[list[dict[str, str]]] = []
    letterMaps: list[tuple[dict[str, str], dict[str, str]]] = []
    for req in requests:
        if len(req.options) > MAX_OPTIONS:
            raise ValueError(f"At most {MAX_OPTIONS} options are supported, got {len(req.options)}")
        reversedOptions = list(reversed(req.options))
        letterMaps.append((
            {opt.label: chr(ord("A") + i) for i, opt in enumerate(req.options)},
            {opt.label: chr(ord("A") + i) for i, opt in enumerate(reversedOptions)},
        ))
        conversations.append(build_conversation(build_decision_prompt(req.context, req.question, req.options)))
        conversations.append(build_conversation(build_decision_prompt(req.context, req.question, reversedOptions)))

    # llm.chat applies the chat template the way the OpenAI-compatible server does and honors
    # chat_template_kwargs (enable_thinking=False); the old manual tokenizer.apply_chat_template
    # call silently ignored it. Same approach as gemma/test_gemma_jev.py.
    outputs = llm.chat(
        conversations,
        samplingParams,
        use_tqdm=False,
        add_generation_prompt=False,
        continue_final_message=True,
        chat_template_kwargs={"enable_thinking": False},
    )

    results: list[DecisionResult] = []
    for idx, (forwardLetters, reverseLetters) in enumerate(letterMaps):
        forwardProb, forwardMass = score_output(outputs[2 * idx], forwardLetters)
        reverseProb, reverseMass = score_output(outputs[2 * idx + 1], reverseLetters)
        averaged = average_option_distributions(forwardProb, reverseProb)
        winner = max(averaged.items(), key=lambda kv: kv[1])[0]
        # Worse of the two passes, so one bad pass can't hide behind a good one.
        minMass = min(forwardMass, reverseMass)
        results.append(DecisionResult(
            predictedOption=winner,
            probByOption=averaged,
            validMass=minMass,
            isConfident=minMass >= 0.5,
        ))
    return results


def decide_jev(
    llm: Any,
    samplingParams: Any,
    context: str,
    question: str,
    options: Sequence[DecisionOption],
) -> DecisionResult:
    """Executes a single two-pass order-debiased Jev decision."""
    return decide_jev_batch(llm, samplingParams, [JevRequest(context, question, options)])[0]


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


def build_verification_request(
    trialContext: str,
    rawIntervention: str,
    candidateName: str,
    candidateRxcui: str,
) -> JevRequest:
    question = (
        f'Trial Intervention: "{rawIntervention}"\n'
        f'Candidate RxNorm Concept: "{candidateName}" (RxCUI: {candidateRxcui})\n\n'
        f'Is this candidate an accurate, valid drug match for the trial intervention?'
    )
    options = [
        DecisionOption("yes", "valid drug match"),
        DecisionOption("no", "not a match / wrong entity"),
    ]
    return JevRequest(trialContext, question, options)


def is_valid_match(result: DecisionResult) -> tuple[bool, float]:
    probYes = result.probByOption.get("yes", 0.0)
    return (result.predictedOption == "yes") and (probYes >= 0.5), probYes


def verify_drug_candidate(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    rawIntervention: str,
    candidateName: str,
    candidateRxcui: str,
) -> tuple[bool, float]:
    """Asks Jev whether a candidate RxNorm concept accurately matches the intervention."""
    request = build_verification_request(trialContext, rawIntervention, candidateName, candidateRxcui)
    return is_valid_match(decide_jev(llm, samplingParams, request.context, request.question, request.options))


def build_class_request(
    trialContext: str,
    drugName: str,
    rxcui: str,
    classes: Sequence[Mapping[str, str]],
) -> JevRequest:
    options = [
        DecisionOption(
            label=f"C{idx}",
            description=f"[{c['classType']}] {c['rela']} -> {c['className']}",
        )
        for idx, c in enumerate(classes)
    ]
    question = (
        f'Drug: "{drugName}" (RxCUI: {rxcui})\n'
        f'Which of the following biological mechanism(s), physiological effect(s), '
        f'or disease indication(s) is this clinical trial primarily investigating or targeting?'
    )
    return JevRequest(trialContext, question, options)


def finalize_class_scores(
    classes: Sequence[Mapping[str, str]],
    result: DecisionResult,
) -> list[dict[str, Any]]:
    """Turns a class-scoring DecisionResult into classes with scores summing to 1.0, sorted descending."""
    rawScores = [result.probByOption.get(f"C{idx}", 0.0) for idx in range(len(classes))]
    totalScore = sum(rawScores)
    if totalScore <= 0.0:
        normalizedScores = [round(1.0 / len(classes), 4)] * len(classes)
    else:
        normalizedScores = [round(s / totalScore, 4) for s in rawScores]

    # Put the rounding residue on the largest score so it can never go negative.
    residue = round(1.0 - sum(normalizedScores), 4)
    topIdx = max(range(len(normalizedScores)), key=lambda i: normalizedScores[i])
    normalizedScores[topIdx] = round(normalizedScores[topIdx] + residue, 4)

    scored = [
        {**dict(c), "score": s}
        for c, s in zip(classes, normalizedScores)
        if s > 0.0
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


def trivial_class_scores(classes: Sequence[Mapping[str, str]]) -> Optional[list[dict[str, Any]]]:
    """Scores that need no LLM call: no classes, or exactly one class (all probability mass)."""
    if not classes:
        return []
    if len(classes) == 1:
        return [{**dict(classes[0]), "score": 1.0}]
    return None


def score_rxclasses_with_jev(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    drugName: str,
    rxcui: str,
    classes: Sequence[Mapping[str, str]],
) -> list[dict[str, Any]]:
    """Evaluates MED-RT classes with Jev, returning normalized probabilities summing to 1.0."""
    trivial = trivial_class_scores(classes)
    if trivial is not None:
        return trivial
    request = build_class_request(trialContext, drugName, rxcui, classes)
    return finalize_class_scores(classes, decide_jev(llm, samplingParams, request.context, request.question, request.options))


def get_candidates(rawName: str, maxEntries: int, maxCandidates: int) -> list[Mapping[str, Any]]:
    """Top RxNav candidates for an intervention (best RxNav score first, unique RxCUIs)."""
    matchResult = getApproximateMatch(rawName, maxEntries=maxEntries)
    if not matchResult or not matchResult.get("candidates"):
        return []
    ranked = sorted(
        matchResult["candidates"],
        key=lambda c: float(c.get("score") or 0.0),
        reverse=True,
    )
    candidates: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for cand in ranked:
        rxcui = str(cand.get("rxcui") or "")
        if not rxcui or not cand.get("name") or rxcui in seen:
            continue
        seen.add(rxcui)
        candidates.append(cand)
        if len(candidates) >= maxCandidates:
            break
    return candidates


def resolve_trial_interventions(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    drugs: Sequence[tuple[str, str]],
    maxEntries: int,
    maxCandidates: int = DEFAULT_MAX_CANDIDATES,
    classCache: Optional[dict[str, list[dict[str, str]]]] = None,
    verifyChunk: int = VERIFY_CHUNK,
) -> list[dict[str, Any]]:
    """Resolves all of a trial's interventions with two batched engine calls.

    Call 1 verifies every (intervention, candidate RxCUI) pair at once; call 2 scores the RxClasses
    of every verified drug at once. (Class scoring needs the verified RxCUI, so it can't be merged
    into call 1.) Both calls share the trial context, so prefix caching applies.
    """
    classCache = classCache if classCache is not None else {}
    uniqueDrugs = list(dict.fromkeys(drugs))

    # --- Call 1: verify candidates --------------------------------------------------------
    # Every RxNav candidate (up to maxEntries) is eligible, best RxNav score first, and the first
    # one Jev accepts wins, as in the original one-at-a-time loop. To keep this batched we verify in
    # rounds of `verifyChunk` candidates per still-unmatched drug and stop asking about a drug as
    # soon as it matches, so most drugs finish in round 1.
    pending: dict[tuple[str, str], list[Mapping[str, Any]]] = {
        drug: get_candidates(drug[0], maxEntries, maxCandidates) for drug in uniqueDrugs
    }
    matchedByDrug: dict[tuple[str, str], Mapping[str, Any]] = {}
    while True:
        verifyKeys: list[tuple[tuple[str, str], Mapping[str, Any]]] = []
        verifyRequests: list[JevRequest] = []
        for drug, cands in pending.items():
            if drug in matchedByDrug:
                continue
            for cand in cands[:verifyChunk]:
                verifyKeys.append((drug, cand))
                verifyRequests.append(
                    build_verification_request(trialContext, drug[0], str(cand["name"]), str(cand["rxcui"]))
                )
            pending[drug] = cands[verifyChunk:]
        if not verifyRequests:
            break
        for (drug, cand), result in zip(verifyKeys, decide_jev_batch(llm, samplingParams, verifyRequests)):
            if drug not in matchedByDrug and is_valid_match(result)[0]:
                matchedByDrug[drug] = cand  # chunk is in best-score-first order

    # --- Call 2: score RxClasses of verified drugs -----------------------------------------
    classesByDrug: dict[tuple[str, str], list[dict[str, str]]] = {}
    scoresByDrug: dict[tuple[str, str], list[dict[str, Any]]] = {}
    classRequests: list[JevRequest] = []
    classRequestDrugs: list[tuple[str, str]] = []
    for drug, cand in matchedByDrug.items():
        rxcui = str(cand["rxcui"])
        if rxcui not in classCache:
            classCache[rxcui] = getRxClassesByRxcui(rxcui, relaSource="MEDRT")
        classes = classCache[rxcui]
        if len(classes) > MAX_OPTIONS:
            # One answer letter per class; beyond A-Z the remainder can't be scored in a single call.
            print(f"Warning: RxCUI {rxcui} has {len(classes)} classes; scoring only the first {MAX_OPTIONS}.")
            classes = classes[:MAX_OPTIONS]
        classesByDrug[drug] = classes
        trivial = trivial_class_scores(classes)
        if trivial is not None:
            scoresByDrug[drug] = trivial
        else:
            classRequests.append(build_class_request(trialContext, str(cand["name"]), rxcui, classes))
            classRequestDrugs.append(drug)

    for drug, result in zip(classRequestDrugs, decide_jev_batch(llm, samplingParams, classRequests)):
        scoresByDrug[drug] = finalize_class_scores(classesByDrug[drug], result)

    resolutions: list[dict[str, Any]] = []
    for drug in uniqueDrugs:
        cand = matchedByDrug.get(drug)
        if cand is None:
            continue
        rawName, itype = drug
        resolutions.append({
            "rawName": rawName,
            "interventionType": itype,
            "rxcui": str(cand["rxcui"]),
            "matchedName": str(cand.get("name") or rawName),
            "score": str(cand.get("score") or "0"),
            "classes": scoresByDrug.get(drug, []),
        })
    return resolutions


def resolve_single_intervention(
    llm: Any,
    samplingParams: Any,
    trialContext: str,
    rawName: str,
    itype: str,
    maxEntries: int,
    maxCandidates: int = DEFAULT_MAX_CANDIDATES,
) -> Optional[dict[str, Any]]:
    """Resolves one raw intervention string to a verified RxCUI and scored RxClasses."""
    resolved = resolve_trial_interventions(
        llm, samplingParams, trialContext, [(rawName, itype)], maxEntries, maxCandidates
    )
    return resolved[0] if resolved else None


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
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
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
    parser.add_argument("--max_candidates", type=int, default=DEFAULT_MAX_CANDIDATES, help="Max RxNav candidates Jev may check per intervention (best score first, stops at first valid)")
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
