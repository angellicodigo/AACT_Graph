"""Offline vLLM decision-engine emulating Jev (TypeSafe AI) behavior with Gemma 4.

Runs constrained, one-token decision scoring directly in Python without a
separate vLLM server. Each question is asked twice with the options in opposite
orders, and the two letter distributions are averaged to cancel position bias.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Set

from dotenv import find_dotenv, load_dotenv
try:
    from vllm import LLM, SamplingParams
    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False
    LLM = Any
    SamplingParams = Any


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
    load_dotenv(find_dotenv())
    modelPath = os.getenv("GEMMA_PATH")
    if not modelPath:
        raise ValueError("GEMMA_PATH environment variable not found in .env or system environment.")
    if not os.path.isdir(modelPath):
        raise FileNotFoundError(f"Model directory specified by GEMMA_PATH does not exist: {modelPath}")
    return modelPath


def clean_token_text(rawToken: str) -> str:
    return rawToken.strip().lstrip("▁").rstrip(").:").upper()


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
    """Turn one RequestOutput into (probability by option, valid-letter mass)."""
    logprobByTokenId = output.outputs[0].logprobs[0]
    validLetters = set(letterByOption.values())

    rawProbByLetter = extract_letter_prob_by_token(logprobByTokenId, validLetters)
    validMass = sum(rawProbByLetter.values())
    normalizedProbByLetter = normalize_probabilities(rawProbByLetter, validMass)
    probByOption = map_prob_by_option(normalizedProbByLetter, letterByOption)

    return probByOption, validMass


def decide(
    llm: LLM,
    samplingParams: SamplingParams,
    context: str,
    question: str,
    options: Sequence[DecisionOption],
) -> DecisionResult:
    reversedOptions = list(reversed(options))

    letterByOptionForward = {
        opt.label: chr(ord("A") + i) for i, opt in enumerate(options)
    }
    letterByOptionReverse = {
        opt.label: chr(ord("A") + i) for i, opt in enumerate(reversedOptions)
    }

    conversations = [
        build_conversation(build_decision_prompt(context, question, options)),
        build_conversation(build_decision_prompt(context, question, reversedOptions)),
    ]

    # llm.chat applies the chat template the same way the OpenAI-compatible
    # server does (single BOS, enable_thinking honored) and shares the prefix
    # cache across the two prompts.
    outputs = llm.chat(
        conversations,
        samplingParams,
        use_tqdm=False,
        add_generation_prompt=False,
        continue_final_message=True,
        chat_template_kwargs={"enable_thinking": False},
    )

    forwardProbByOption, forwardMass = score_output(outputs[0], letterByOptionForward)
    reverseProbByOption, reverseMass = score_output(outputs[1], letterByOptionReverse)

    averagedProbByOption = average_option_distributions(forwardProbByOption, reverseProbByOption)
    winningOption = max(averagedProbByOption.items(), key=lambda kv: kv[1])[0]

    # Use the worse of the two passes so one bad pass can't hide behind a good one.
    minMass = min(forwardMass, reverseMass)

    return DecisionResult(
        predictedOption=winningOption,
        probByOption=averagedProbByOption,
        validMass=minMass,
        isConfident=minMass >= 0.5,
    )


def initialize_gemma_engine(modelPath: str) -> tuple[LLM, SamplingParams]:
    engine = LLM(
        model=modelPath,
        max_model_len=32768,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        # enforce_eager=True,  # uncomment if startup/compile misbehaves; the guide says it's optional
    )
    samplingParams = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        top_p=1.0,
        logprobs=20,
    )
    return engine, samplingParams


def main() -> None:
    modelPath = resolve_model_path()

    print(f"Loading Gemma model from: {modelPath}")
    llm, samplingParams = initialize_gemma_engine(modelPath)

    sampleContext = (
        "Newborn H&P. MATERNAL LABS: HIV negative, HBsAg negative, GBS negative. "
        "Infant term, feeding well, exam normal."
    )
    sampleQuestion = 'Why was the label "HIV infection" attached?'

    options = [
        DecisionOption("asserted_current", "the patient has it"),
        DecisionOption("other_subject", "it is about someone else, such as the mother"),
        DecisionOption("negated", "a clinician states it is absent"),
        DecisionOption("not_found", "not in the note"),
    ]

    result = decide(llm, samplingParams, sampleContext, sampleQuestion, options)

    print("\n=== Decision Output (Jev Style) ===")
    print(f"Predicted Option: {result.predictedOption}")
    print(f"Confidence Mass : {result.validMass:.4f} (Confident: {result.isConfident})")
    print("Probabilities by Option:")
    for opt, prob in sorted(result.probByOption.items(), key=lambda kv: -kv[1]):
        print(f"  - {opt}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()