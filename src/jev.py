"""Jev Decision Engine for Gemma 4.

Implements constrained, calibrated one-token decision readout with order-debiasing,
valid-letter mass verification, candidate ranking, and batched execution under vLLM.

Based on specifications in:
extra/Gemma 4 on Minerva setup and run guide.pdf (Sammy Gelman, Nov 5, 2026).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Set

from dotenv import find_dotenv, load_dotenv

# vllm is imported inside initialize_gemma_engine, not here: importing it loads torch, takes seconds and
# prints Triton/GPU INFO lines, which is noise for anything that only needs the pure functions in this file
# (a notebook, the tests, the graph code).

MAX_OPTIONS = 26  # one letter per option, A-Z (up to 25 candidates + 1 None option)
DEFAULT_MAX_CANDIDATES = 25  # top candidates evaluated by Jev selection
DEFAULT_MAX_ENTRIES = 100  # RxNav approximateTerm limit


@dataclass(frozen=True)
class DecisionOption:
    """A discrete multiple-choice option with a semantic label and description."""
    label: str
    description: str = ""


@dataclass(frozen=True)
class DecisionResult:
    """The structured, calibrated outcome of a Jev evaluation."""
    predictedOption: str
    probByOption: Mapping[str, float]
    validMass: float
    isConfident: bool


@dataclass(frozen=True)
class JevRequest:
    """A single decision request comprising context, question, and candidate options."""
    context: str
    question: str
    options: Sequence[DecisionOption]


def resolve_model_path() -> str:
    """Resolves the filesystem path to the Gemma model directory from the environment.

    Inputs:
        None (reads GEMMA_PATH environment variable).
    Outputs:
        String filesystem path to the Gemma weights directory.
    """
    load_dotenv(find_dotenv())
    modelPath = os.getenv("GEMMA_PATH")
    if not modelPath:
        raise ValueError("GEMMA_PATH environment variable not found in .env or system environment.")
    if not os.path.isdir(modelPath):
        raise FileNotFoundError(f"Model directory specified by GEMMA_PATH does not exist: {modelPath}")
    return modelPath


def initialize_gemma_engine(modelPath: str) -> tuple[Any, Any]:
    """Initializes an offline vLLM engine instance and single-token sampling parameters.

    Inputs:
        modelPath: Directory path containing the model weights and tokenizer config.
    Outputs:
        Tuple containing the initialized vLLM LLM instance and SamplingParams configured for 1-token readout.
    """
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("vllm is not installed or available in this environment.") from exc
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
    """Normalizes raw token strings from tokenizer logprobs into standardized single uppercase characters.

    Inputs:
        rawToken: Raw token string emitted by the vLLM engine.
    Outputs:
        Cleaned uppercase token string with SentencePiece prefixes and punctuation stripped.
    """
    return rawToken.strip().lstrip("\u2581").strip().rstrip(").:").upper()


def format_option_line(index: int, option: DecisionOption) -> str:
    """Formats a single candidate option into prompt format with its corresponding letter.

    Inputs:
        index: Zero-based option position index (0 maps to A, 25 maps to Z).
        option: DecisionOption containing label and optional description.
    Outputs:
        Formatted prompt line string (e.g. '(A) Drug Name' or '(A) Drug Name: Description').
    """
    letter = chr(ord("A") + index)
    if option.description:
        return f"({letter}) {option.label}: {option.description}"
    return f"({letter}) {option.label}"


def build_decision_prompt(context: str, question: str, options: Sequence[DecisionOption]) -> str:
    """Constructs a standardized Jev prompt with context first, question second, and options list last.

    Inputs:
        context: Context narrative text (e.g. clinical trial summary).
        question: Specific decision question being asked.
        options: Sequence of DecisionOption instances to present.
    Outputs:
        Complete multi-line prompt string terminated with the single letter instruction.
    """
    optionsText = "\n".join(format_option_line(i, opt) for i, opt in enumerate(options))
    return (
        f"<note>\n{context}\n</note>\n\n"
        f"{question}\n"
        f"Options:\n{optionsText}\n"
        f"Answer with a single letter."
    )


def build_conversation(userMessage: str, assistantPrefill: str = "Answer: (") -> list[dict[str, str]]:
    """Builds a chat message payload with the assistant turn prefilled to force a single-token letter response.

    Inputs:
        userMessage: Formatted prompt text for the user turn.
        assistantPrefill: Prefill string for the assistant turn (defaults to 'Answer: (').
    Outputs:
        List of chat role-content dictionaries ready for chat templating.
    """
    return [
        {"role": "user", "content": userMessage},
        {"role": "assistant", "content": assistantPrefill},
    ]


def extract_letter_prob_by_token(
    logprobByTokenId: Mapping[int, Any],
    validLetters: Set[str],
) -> Mapping[str, float]:
    """Extracts exponentiated probability masses for valid option letters from token logprobs.

    Inputs:
        logprobByTokenId: Mapping of token IDs to logprob objects from vLLM output.
        validLetters: Set of single uppercase letters representing valid options.
    Outputs:
        Dictionary mapping valid single letter characters to their aggregated probability mass.
    """
    probByLetter: dict[str, float] = {}
    for logprobObj in logprobByTokenId.values():
        decodedToken = getattr(logprobObj, "decoded_token", "") or ""
        cleanedLetter = clean_token_text(decodedToken)
        if len(cleanedLetter) == 1 and cleanedLetter in validLetters:
            tokenProb = math.exp(logprobObj.logprob)
            probByLetter[cleanedLetter] = probByLetter.get(cleanedLetter, 0.0) + tokenProb
    return probByLetter


def normalize_probabilities(probByKey: Mapping[str, float], totalMass: float) -> Mapping[str, float]:
    """Normalizes an unscaled probability distribution so all values sum to 1.0.

    Inputs:
        probByKey: Mapping of keys to unnormalized probability floats.
        totalMass: Total sum of probabilities across all keys.
    Outputs:
        Dictionary with identical keys where values sum to 1.0 (or 0.0 if totalMass is non-positive).
    """
    if totalMass <= 0.0:
        return {k: 0.0 for k in probByKey}
    return {k: v / totalMass for k, v in probByKey.items()}


def map_prob_by_option(
    probByLetter: Mapping[str, float],
    letterByOption: Mapping[str, str],
) -> Mapping[str, float]:
    """Translates letter-indexed probabilities back to semantic option labels.

    Inputs:
        probByLetter: Mapping of uppercase option letters to normalized probabilities.
        letterByOption: Mapping of option semantic labels to their assigned letters.
    Outputs:
        Dictionary mapping option semantic labels to their assigned probabilities.
    """
    return {
        option: probByLetter.get(letter, 0.0)
        for option, letter in letterByOption.items()
    }


def average_option_distributions(
    forwardProbByOption: Mapping[str, float],
    reverseProbByOption: Mapping[str, float],
) -> Mapping[str, float]:
    """Averages forward and reverse option probability distributions to cancel positional letter bias.

    Inputs:
        forwardProbByOption: Option probability mapping from the original option order.
        reverseProbByOption: Option probability mapping from the reversed option order.
    Outputs:
        Debiased probability dictionary averaged across both evaluation passes.
    """
    return {
        option: (forwardProbByOption.get(option, 0.0) + reverseProbByOption.get(option, 0.0)) / 2.0
        for option in forwardProbByOption
    }


def score_output(
    output: Any,
    letterByOption: Mapping[str, str],
) -> tuple[Mapping[str, float], float]:
    """Extracts, normalizes, and maps option probabilities and valid letter mass from a vLLM output.

    Inputs:
        output: A single vLLM RequestOutput containing token logprob distributions.
        letterByOption: Mapping of option labels to their respective letters in this pass.
    Outputs:
        Tuple containing (probability map by option label, total valid letter probability mass).
    """
    logprobByTokenId = output.outputs[0].logprobs[0]
    validLetters = set(letterByOption.values())

    rawProbByLetter = extract_letter_prob_by_token(logprobByTokenId, validLetters)
    validMass = sum(rawProbByLetter.values())
    normalizedProbByLetter = normalize_probabilities(rawProbByLetter, validMass)
    probByOption = map_prob_by_option(normalizedProbByLetter, letterByOption)

    return probByOption, validMass


def decide_jev_batch(
    llm: Any,
    samplingParams: Any,
    requests: Sequence[JevRequest],
) -> list[DecisionResult]:
    """Executes order-debiased Jev decisions for multiple requests simultaneously in a single engine call.

    Inputs:
        llm: Initialized vLLM engine instance.
        samplingParams: Sampling parameters configured for 1-token top-20 logprobs.
        requests: Sequence of JevRequest objects to evaluate.
    Outputs:
        List of DecisionResult objects corresponding to each input request.
    """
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
        minMass = min(forwardMass, reverseMass)
        results.append(DecisionResult(
            predictedOption=winner,
            probByOption=averaged,
            validMass=minMass,
            isConfident=minMass >= 0.5,
        ))
    return results


def decide_single_pass_batch(
    llm: Any,
    samplingParams: Any,
    requests: Sequence[JevRequest],
) -> list[DecisionResult]:
    """Executes single-pass Jev decisions for multiple requests simultaneously without option reversal.

    Inputs:
        llm: Initialized vLLM engine instance.
        samplingParams: Sampling parameters configured for 1-token top-20 logprobs.
        requests: Sequence of JevRequest objects to evaluate.
    Outputs:
        List of DecisionResult objects corresponding to each input request.
    """
    if not requests:
        return []

    conversations: list[list[dict[str, str]]] = []
    letterMaps: list[dict[str, str]] = []
    for req in requests:
        if len(req.options) > MAX_OPTIONS:
            raise ValueError(f"At most {MAX_OPTIONS} options are supported, got {len(req.options)}")
        letterMaps.append({opt.label: chr(ord("A") + i) for i, opt in enumerate(req.options)})
        conversations.append(build_conversation(build_decision_prompt(req.context, req.question, req.options)))

    outputs = llm.chat(
        conversations,
        samplingParams,
        use_tqdm=False,
        add_generation_prompt=False,
        continue_final_message=True,
        chat_template_kwargs={"enable_thinking": False},
    )

    results: list[DecisionResult] = []
    for idx, letterMap in enumerate(letterMaps):
        probByOption, validMass = score_output(outputs[idx], letterMap)
        winner = max(probByOption.items(), key=lambda kv: kv[1])[0]
        results.append(DecisionResult(
            predictedOption=winner,
            probByOption=probByOption,
            validMass=validMass,
            isConfident=validMass >= 0.5,
        ))
    return results


def decide_jev(
    llm: Any,
    samplingParams: Any,
    context: str,
    question: str,
    options: Sequence[DecisionOption],
) -> DecisionResult:
    """Executes a single two-pass order-debiased Jev decision request.

    Inputs:
        llm: Initialized vLLM engine instance.
        samplingParams: Sampling parameters configured for 1-token top-20 logprobs.
        context: Context narrative text.
        question: Specific decision question being asked.
        options: Sequence of candidate options.
    Outputs:
        DecisionResult containing predicted winner, probability map, and confidence indicators.
    """
    return decide_jev_batch(llm, samplingParams, [JevRequest(context, question, options)])[0]


def is_valid_match(result: DecisionResult) -> tuple[bool, float]:
    """Evaluates a binary verification decision to confirm whether a candidate was accepted.

    Inputs:
        result: DecisionResult from a binary yes/no decision.
    Outputs:
        Tuple containing (True if accepted with probability >= 0.5, float probability of yes).
    """
    probYes = result.probByOption.get("yes", 0.0)
    return (result.predictedOption == "yes") and (probYes >= 0.5), probYes


def filter_top_candidates(
    rawCandidates: Sequence[Mapping[str, Any]],
    maxCount: int = DEFAULT_MAX_CANDIDATES,
) -> list[Mapping[str, Any]]:
    """Deduplicates candidate concepts by name keeping the highest score, and caps at the top count.

    Inputs:
        rawCandidates: Sequence of candidate dictionaries containing 'name', 'score', and 'rxcui'.
        maxCount: Maximum number of top unique candidates to return (defaults to 25).
    Outputs:
        List of deduplicated candidate dictionaries sorted descending by score, capped at maxCount.
    """
    bestCandidateByName: dict[str, Mapping[str, Any]] = {}
    for cand in rawCandidates:
        name = str(cand.get("name") or "").strip()
        rxcui = str(cand.get("rxcui") or "").strip()
        if not name or not rxcui:
            continue
        try:
            score = float(cand.get("score") or 0.0)
        except (ValueError, TypeError):
            score = 0.0

        dedupeKey = name.lower()
        existing = bestCandidateByName.get(dedupeKey)
        if existing is None:
            bestCandidateByName[dedupeKey] = cand
        else:
            try:
                existingScore = float(existing.get("score") or 0.0)
            except (ValueError, TypeError):
                existingScore = 0.0
            if score > existingScore:
                bestCandidateByName[dedupeKey] = cand

    sortedCandidates = sorted(
        bestCandidateByName.values(),
        key=lambda c: float(c.get("score") or 0.0),
        reverse=True,
    )
    return sortedCandidates[:maxCount]


def build_candidate_selection_request(
    trialContext: str,
    interventionName: str,
    candidates: Sequence[Mapping[str, Any]],
) -> JevRequest:
    """Builds a multiple-choice candidate selection request with top candidate names and a terminal None option.

    Inputs:
        trialContext: Formatted clinical context string of the trial.
        interventionName: Raw or cleaned clinical intervention name from the trial record.
        candidates: Sequence of deduplicated candidate dictionaries (up to 25).
    Outputs:
        JevRequest populated with candidate name options and a final None option.
    """
    options: list[DecisionOption] = [
        # the RxCUI is deliberately not shown to Jev; candidates are matched back by name
        DecisionOption(label=str(cand.get("name") or f"Concept_{i}"))
        for i, cand in enumerate(candidates)
    ]
    options.append(DecisionOption(label="None", description="None of the above / no valid match"))

    question = (
        f'Trial Intervention: "{interventionName}"\n\n'
        f"Choose the candidate concept that is the best, most accurate drug match to the intervention."
    )
    return JevRequest(trialContext, question, options)


def build_single_class_verification_request(
    trialContext: str,
    drugName: str,
    rxcui: str,
    classInfo: Mapping[str, str],
) -> JevRequest:
    """Builds a binary yes/no question verifying whether a trial investigates a specific MED-RT class.

    Inputs:
        trialContext: Formatted clinical context string of the trial.
        drugName: Verified drug concept name.
        rxcui: Concept unique identifier of the drug (kept for callers; deliberately not shown to Jev).
        classInfo: Dictionary containing 'className', 'classType', and 'rela'.
    Outputs:
        JevRequest configured for binary yes/no evaluation of the class relationship.
    """
    className = classInfo.get("className", "Unknown Class")
    classType = classInfo.get("classType", "Unknown Type")
    rela = classInfo.get("rela", "associated_with")

    question = (
        f'Drug: "{drugName}"\n'
        f"Class: {className} [{classType}]\n"
        f"Relationship: {rela}\n\n"
        f"Does this clinical trial investigate, evaluate, or target this disease indication, "
        f"mechanism of action, or physiological effect for this drug?"
    )
    options = [
        DecisionOption("yes", f"investigated or targeted: {rela} -> {className}"),
        DecisionOption("no", "not investigated or not targeted in this trial"),
    ]
    return JevRequest(trialContext, question, options)


def normalize_class_probabilities(
    classesWithRawScores: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalizes raw probabilities from independent binary class verifications so scores sum to 1.0.

    Inputs:
        classesWithRawScores: Sequence of class dictionaries containing a 'score' float from binary evaluation.
    Outputs:
        List of class dictionaries with normalized scores summing to 1.0, sorted descending by score.
    """
    if not classesWithRawScores:
        return []
    if len(classesWithRawScores) == 1:
        return [{**dict(classesWithRawScores[0]), "score": 1.0}]

    rawScores = [float(c.get("score") or 0.0) for c in classesWithRawScores]
    totalScore = sum(rawScores)
    numClasses = len(classesWithRawScores)

    if totalScore <= 0.0:
        normalizedScores = [round(1.0 / numClasses, 4)] * numClasses
    else:
        normalizedScores = [round(s / totalScore, 4) for s in rawScores]

    # Assign rounding residue to the highest score to ensure sum is exactly 1.0 without negatives
    residue = round(1.0 - sum(normalizedScores), 4)
    topIdx = max(range(numClasses), key=lambda i: normalizedScores[i])
    normalizedScores[topIdx] = round(normalizedScores[topIdx] + residue, 4)

    scoredClasses = [
        {**dict(c), "score": s}
        for c, s in zip(classesWithRawScores, normalizedScores)
        if s > 0.0
    ]
    scoredClasses.sort(key=lambda x: x["score"], reverse=True)
    return scoredClasses


def trivial_class_scores(classes: Sequence[Mapping[str, str]]) -> Optional[list[dict[str, Any]]]:
    """Returns predetermined scores for edge cases that require no LLM calls (0 or 1 class).

    Inputs:
        classes: Sequence of candidate class mappings.
    Outputs:
        Empty list if classes is empty, list with single class scored 1.0 if len is 1, or None otherwise.
    """
    if not classes:
        return []
    if len(classes) == 1:
        return [{**dict(classes[0]), "score": 1.0}]
    return None


def finalize_class_scores(
    classes: Sequence[Mapping[str, str]],
    result: DecisionResult,
) -> list[dict[str, Any]]:
    """Normalizes multiple-choice class decision probabilities so that scores sum to 1.0.

    Inputs:
        classes: Sequence of candidate class mappings.
        result: DecisionResult with option probabilities for C0, C1, etc.
    Outputs:
        List of class dictionaries with normalized scores summing to 1.0, sorted descending.
    """
    rawScores = [result.probByOption.get(f"C{idx}", 0.0) for idx in range(len(classes))]
    totalScore = sum(rawScores)
    if totalScore <= 0.0:
        normalizedScores = [round(1.0 / len(classes), 4)] * len(classes)
    else:
        normalizedScores = [round(s / totalScore, 4) for s in rawScores]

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
