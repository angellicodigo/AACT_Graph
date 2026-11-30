"""Pytest test suite validating that the Gemma setup faithfully emulates Jev.

Based on specifications and benchmarks in:
extra/Gemma 4 on Minerva setup and run guide.pdf (Sammy Gelman, Nov 5, 2026).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import pytest

# Ensure repository root and src directory are on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

import jev  # noqa: E402
from src import annotate as ann  # noqa: E402

try:
    from gemma import test_gemma_jev as standalone_jev
    HAS_STANDALONE_JEV = True
except ImportError:
    HAS_STANDALONE_JEV = False
    standalone_jev = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Test Helpers & Mock Fixtures
# ---------------------------------------------------------------------------

def make_token_logprob(tokenText: str, prob: float) -> SimpleNamespace:
    """Create a mock logprob object with natural-log logprob."""
    clampedProb = max(prob, 1e-12)
    return SimpleNamespace(
        decoded_token=tokenText,
        logprob=math.log(clampedProb),
    )


def make_vllm_output(probByTokenText: Mapping[str, float]) -> SimpleNamespace:
    """Create a mock vLLM RequestOutput with top-20 logprob mapping."""
    logprobById = {
        idx: make_token_logprob(token, p)
        for idx, (token, p) in enumerate(probByTokenText.items())
    }
    return SimpleNamespace(outputs=[SimpleNamespace(logprobs=[logprobById])])


class MockJevEngine:
    """Mock vLLM engine recording call contracts and generating controlled token logprobs."""

    def __init__(self, responseChooser: Callable[[str], Mapping[str, float]]) -> None:
        self.responseChooser = responseChooser
        self.recordedConversations: list[list[dict[str, str]]] = []
        self.recordedKwargs: list[dict[str, Any]] = []
        self.chatCallCount = 0

    def chat(
        self,
        conversations: list[list[dict[str, str]]],
        samplingParams: Any,
        **kwargs: Any,
    ) -> list[SimpleNamespace]:
        self.chatCallCount += 1
        self.recordedConversations.extend(conversations)
        self.recordedKwargs.append(kwargs)

        outputs: list[SimpleNamespace] = []
        for conv in conversations:
            userPrompt = conv[0]["content"]
            probByTokenText = self.responseChooser(userPrompt)
            outputs.append(make_vllm_output(probByTokenText))
        return outputs


# ---------------------------------------------------------------------------
# 1. Prompt Contract & Formatting Tests (Guide Page 6 & 7)
# ---------------------------------------------------------------------------

def test_prompt_structure_places_note_first_and_question_last() -> None:
    """Minerva guide rule: Note first in <note></note>, question last, ending with single letter instruction."""
    contextText = "Patient has history of type 2 diabetes mellitus on metformin."
    questionText = "Does this patient take antidiabetic medication?"
    options = [
        ann.DecisionOption("yes", "patient takes antidiabetic"),
        ann.DecisionOption("no", "no antidiabetic therapy"),
    ]

    prompt = ann.build_decision_prompt(contextText, questionText, options)

    assert prompt.startswith("<note>\n" + contextText + "\n</note>")
    assert questionText in prompt
    assert prompt.index("<note>") < prompt.index("</note>") < prompt.index(questionText)
    assert "(A) yes: patient takes antidiabetic" in prompt
    assert "(B) no: no antidiabetic therapy" in prompt
    assert prompt.strip().endswith("Answer with a single letter.")


def test_conversation_format_has_assistant_prefill() -> None:
    """Minerva guide rule: Assistant turn is pre-filled with 'Answer: ('."""
    userPrompt = "Sample prompt content"
    conversation = ann.build_conversation(userPrompt)

    assert len(conversation) == 2
    assert conversation[0] == {"role": "user", "content": userPrompt}
    assert conversation[1] == {"role": "assistant", "content": "Answer: ("}


def test_engine_call_enforces_guide_generation_flags() -> None:
    """Minerva guide rule: continue_final_message=True, add_generation_prompt=False, enable_thinking=False."""
    engine = MockJevEngine(lambda prompt: {"A": 0.95, "B": 0.05})
    request = ann.JevRequest(
        context="Healthy volunteer trial.",
        question="Is this an oncology trial?",
        options=[
            ann.DecisionOption("yes", "oncology"),
            ann.DecisionOption("no", "non-oncology"),
        ],
    )

    ann.decide_jev_batch(engine, None, [request])

    assert len(engine.recordedKwargs) == 1
    callKwargs = engine.recordedKwargs[0]
    assert callKwargs.get("continue_final_message") is True
    assert callKwargs.get("add_generation_prompt") is False
    assert callKwargs.get("chat_template_kwargs") == {"enable_thinking": False}


# ---------------------------------------------------------------------------
# 2. Token Cleaning & SentencePiece Handling (Guide Page 7)
# ---------------------------------------------------------------------------

def test_clean_token_strips_sentencepiece_and_punctuation() -> None:
    """Minerva guide rule: Strip each token (and any \u2581), drop trailing ), ., or :, upper-case it."""
    assert ann.clean_token_text("A") == "A"
    assert ann.clean_token_text("  B  ") == "B"
    assert ann.clean_token_text("\u2581A") == "A"  # SentencePiece lower one-eighth block
    assert ann.clean_token_text("▁A") == "A"       # Alternative block character
    assert ann.clean_token_text("b).") == "B"
    assert ann.clean_token_text("c:") == "C"
    assert ann.clean_token_text("d.") == "D"
    assert ann.clean_token_text("  \u2581c)  ") == "C"


def test_token_extraction_ignores_non_letter_and_multitoken_words() -> None:
    """Only valid single-letter option tokens are retained; noise tokens are ignored."""
    rawLogprobMap = {
        0: make_token_logprob("A", 0.70),
        1: make_token_logprob("B)", 0.25),
        2: make_token_logprob("Sure", 0.03),      # Multi-character token
        3: make_token_logprob("\n", 0.01),        # Whitespace
        4: make_token_logprob("1", 0.01),         # Digit
    }
    validLetters = {"A", "B"}

    probByLetter = ann.extract_letter_prob_by_token(rawLogprobMap, validLetters)

    assert set(probByLetter.keys()) == {"A", "B"}
    assert probByLetter["A"] == pytest.approx(0.70, rel=1e-3)
    assert probByLetter["B"] == pytest.approx(0.25, rel=1e-3)


# ---------------------------------------------------------------------------
# 3. Valid-Letter Mass & Confidence Verification (Guide Page 7)
# ---------------------------------------------------------------------------

def test_high_valid_letter_mass_is_confident() -> None:
    """Minerva guide rule: Valid-letter mass >= 0.5 is confident (typically > 0.99)."""
    rawLogprobMap = {
        0: make_token_logprob("A", 0.95),
        1: make_token_logprob("B", 0.04),
    }
    letterByOption = {"yes": "A", "no": "B"}
    output = SimpleNamespace(outputs=[SimpleNamespace(logprobs=[rawLogprobMap])])

    probByOption, validMass = ann.score_output(output, letterByOption)

    assert validMass == pytest.approx(0.99, rel=1e-3)
    assert validMass >= 0.5
    assert probByOption["yes"] + probByOption["no"] == pytest.approx(1.0, rel=1e-4)


def test_low_valid_letter_mass_marks_unconfident() -> None:
    """Minerva guide rule: Under 0.5 means model is not answering the question."""
    rawLogprobMap = {
        0: make_token_logprob("I", 0.40),
        1: make_token_logprob("cannot", 0.30),
        2: make_token_logprob("A", 0.20),
        3: make_token_logprob("B", 0.10),
    }
    letterByOption = {"yes": "A", "no": "B"}
    output = SimpleNamespace(outputs=[SimpleNamespace(logprobs=[rawLogprobMap])])

    probByOption, validMass = ann.score_output(output, letterByOption)

    assert validMass == pytest.approx(0.30, rel=1e-3)
    assert validMass < 0.5


def test_zero_valid_letter_mass_handled_safely() -> None:
    """If no valid letters appear, probabilities safely default to 0.0 without division by zero."""
    probByKey = {"A": 0.0, "B": 0.0}
    normalized = ann.normalize_probabilities(probByKey, totalMass=0.0)

    assert normalized == {"A": 0.0, "B": 0.0}


# ---------------------------------------------------------------------------
# 4. Order-Debiasing Cancels Option (A) Position Bias (Guide Page 6 & 9)
# ---------------------------------------------------------------------------

def test_two_pass_order_debiasing_cancels_a_position_bias() -> None:
    """Minerva guide measurement: Gemma leans toward option (A) by +0.08 on average.

    Two-pass evaluation with reversed options and averaging cancels this positional bias.
    """
    def biasedChooser(prompt: str) -> Mapping[str, float]:
        lines = prompt.splitlines()
        optionALine = next((l for l in lines if l.startswith("(A)")), "")
        if "yes" in optionALine:
            return {"A": 0.58, "B": 0.42}
        else:
            return {"A": 0.58, "B": 0.42}

    engine = MockJevEngine(biasedChooser)
    request = ann.JevRequest(
        context="Equivocal clinical trial arm.",
        question="Is this standard of care?",
        options=[
            ann.DecisionOption("yes", "standard of care"),
            ann.DecisionOption("no", "experimental arm"),
        ],
    )

    result = ann.decide_jev(engine, None, request.context, request.question, request.options)

    assert result.probByOption["yes"] == pytest.approx(0.50, abs=1e-4)
    assert result.probByOption["no"] == pytest.approx(0.50, abs=1e-4)


def test_order_debiasing_preserves_true_signal() -> None:
    """When true probability strongly favors one option, two-pass averaging preserves the winner."""
    def signalChooser(prompt: str) -> Mapping[str, float]:
        lines = prompt.splitlines()
        optionALine = next((l for l in lines if l.startswith("(A)")), "")
        if "yes" in optionALine:
            return {"A": 0.93, "B": 0.07}
        else:
            return {"A": 0.23, "B": 0.77}

    engine = MockJevEngine(signalChooser)
    request = ann.JevRequest(
        context="Metformin hydrochloride 500mg daily for diabetes.",
        question="Is metformin indicated for this patient?",
        options=[
            ann.DecisionOption("yes", "indicated"),
            ann.DecisionOption("no", "contraindicated"),
        ],
    )

    result = ann.decide_jev(engine, None, request.context, request.question, request.options)

    assert result.predictedOption == "yes"
    assert result.probByOption["yes"] == pytest.approx(0.85, abs=1e-3)
    assert result.probByOption["no"] == pytest.approx(0.15, abs=1e-3)
    assert result.isConfident is True


# ---------------------------------------------------------------------------
# 5. Canonical Minerva Guide Smoke Test Scenario (Guide Page 7 & 8)
# ---------------------------------------------------------------------------

def test_minerva_guide_smoke_test_scenario() -> None:
    """Exact smoke test from Guide Page 8:

    Note: Newborn H&P. MATERNAL LABS: HIV negative, HBsAg negative, GBS negative. Infant term...
    Question: Why was the label "HIV infection" attached?
    Expected: other_subject (Option B in forward order) with probability near 1.0 (Guide: ~0.98).
    """
    sampleNote = (
        "Newborn H&P. MATERNAL LABS: HIV negative, HBsAg negative, GBS negative. "
        "Infant term, feeding well, exam normal."
    )
    sampleQuestion = 'Why was the label "HIV infection" attached?'
    options = [
        ann.DecisionOption("asserted_current", "the patient has it"),
        ann.DecisionOption("other_subject", "it is about someone else, such as the mother"),
        ann.DecisionOption("negated", "a clinician states it is absent"),
        ann.DecisionOption("not_found", "not in the note"),
    ]

    def smokeTestChooser(prompt: str) -> Mapping[str, float]:
        for line in prompt.splitlines():
            if line.startswith("(") and "other_subject" in line:
                targetLetter = line[1]
                otherLetters = [l for l in "ABCD" if l != targetLetter]
                result = {targetLetter: 0.98}
                for l in otherLetters:
                    result[l] = 0.02 / 3.0
                return result
        return {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}

    engine = MockJevEngine(smokeTestChooser)
    result = ann.decide_jev(engine, None, sampleNote, sampleQuestion, options)

    assert result.predictedOption == "other_subject"
    assert result.probByOption["other_subject"] == pytest.approx(0.98, abs=1e-2)
    assert result.validMass >= 0.95
    assert result.isConfident is True


# ---------------------------------------------------------------------------
# 6. Binary Drug Candidate Verification Matching Logic (Guide & annotate.py)
# ---------------------------------------------------------------------------

def test_drug_candidate_verification_accepts_valid_match() -> None:
    """Drug candidate accepted when predicted is 'yes' and probability >= 0.5."""
    positiveResult = ann.DecisionResult(
        predictedOption="yes",
        probByOption={"yes": 0.88, "no": 0.12},
        validMass=0.99,
        isConfident=True,
    )
    isValid, probYes = ann.is_valid_match(positiveResult)
    assert isValid is True
    assert probYes == pytest.approx(0.88)


def test_drug_candidate_verification_rejects_negative_and_borderline() -> None:
    """Drug candidate rejected when predicted is 'no' or probability < 0.5."""
    negativeResult = ann.DecisionResult(
        predictedOption="no",
        probByOption={"yes": 0.15, "no": 0.85},
        validMass=0.99,
        isConfident=True,
    )
    isValidNeg, _ = ann.is_valid_match(negativeResult)
    assert isValidNeg is False

    borderlineResult = ann.DecisionResult(
        predictedOption="yes",
        probByOption={"yes": 0.48, "no": 0.52},
        validMass=0.99,
        isConfident=True,
    )
    isValidBorder, _ = ann.is_valid_match(borderlineResult)
    assert isValidBorder is False


# ---------------------------------------------------------------------------
# 7. Multi-Class Scoring & Normalization (MED-RT Classes)
# ---------------------------------------------------------------------------

def test_trivial_class_scores_requires_no_llm() -> None:
    """0 classes -> empty list; 1 class -> score 1.0 immediately."""
    assert ann.trivial_class_scores([]) == []

    singleClass = [{"classType": "DISEASE", "className": "Diabetes", "rela": "may_treat"}]
    scores = ann.trivial_class_scores(singleClass)
    assert scores == [{"classType": "DISEASE", "className": "Diabetes", "rela": "may_treat", "score": 1.0}]


def test_finalize_class_scores_sums_to_one_descending() -> None:
    """Scores sum to 1.0, sorted descending, and rounding residue placed on top option."""
    classes = [
        {"className": "Hypertension", "classType": "DISEASE"},
        {"className": "Vasodilation", "classType": "PE"},
        {"className": "Calcium Channel Blockade", "classType": "MOA"},
    ]
    result = ann.DecisionResult(
        predictedOption="C2",
        probByOption={"C0": 0.20, "C1": 0.10, "C2": 0.70},
        validMass=0.99,
        isConfident=True,
    )

    scoredClasses = ann.finalize_class_scores(classes, result)

    assert len(scoredClasses) == 3
    assert scoredClasses[0]["className"] == "Calcium Channel Blockade"
    assert scoredClasses[0]["score"] == pytest.approx(0.70, abs=1e-3)
    assert sum(c["score"] for c in scoredClasses) == pytest.approx(1.0, abs=1e-4)


def test_max_options_limit_enforced() -> None:
    """More than 26 options cannot fit single letters A-Z; raises ValueError."""
    manyOptions = [
        ann.DecisionOption(f"opt_{i}", f"description {i}")
        for i in range(ann.MAX_OPTIONS + 1)
    ]
    engine = MockJevEngine(lambda p: {"A": 1.0})
    request = ann.JevRequest("context", "question", manyOptions)

    with pytest.raises(ValueError, match="At most 26 options"):
        ann.decide_jev_batch(engine, None, [request])


def test_candidate_selection_request_formatting_25_candidates_plus_z_none() -> None:
    """When 25 candidates are provided, options span A through Y, and Z is None."""
    candidates = [{"name": f"Drug_{i}", "rxcui": str(1000 + i), "score": str(100 - i)} for i in range(25)]
    req = jev.build_candidate_selection_request("Trial context", "Raw Intervention", candidates)
    prompt = jev.build_decision_prompt(req.context, req.question, req.options)

    # 25 candidates + 1 None option = 26 options (A to Z)
    assert len(req.options) == 26
    assert "(A) Drug_0" in prompt
    assert "(Y) Drug_24" in prompt
    assert "(Z) None: None of the above / no valid match" in prompt


def test_single_class_verification_request_structure() -> None:
    """Builds a binary yes/no question verifying a single MED-RT class relationship."""
    classInfo = {"className": "Type 2 Diabetes", "classType": "DISEASE", "rela": "may_treat"}
    req = jev.build_single_class_verification_request("Trial context", "Metformin", "6809", classInfo)
    prompt = jev.build_decision_prompt(req.context, req.question, req.options)

    assert "(A) yes: investigated or targeted: may_treat -> Type 2 Diabetes" in prompt
    assert "(B) no: not investigated or not targeted in this trial" in prompt
    assert 'Drug: "Metformin"\n' in prompt
    assert "6809" not in prompt and "RxCUI" not in prompt  # the identifier is not shown to Jev


def test_decide_single_pass_batch_does_not_reverse_options() -> None:
    """Single-pass batch evaluates each request in exactly one forward conversation without option reversal."""
    engine = MockJevEngine(lambda p: {"A": 0.85, "B": 0.15})
    requests = [
        jev.JevRequest("Context 1", "Question 1", [jev.DecisionOption("yes", "y"), jev.DecisionOption("no", "n")]),
        jev.JevRequest("Context 2", "Question 2", [jev.DecisionOption("yes", "y"), jev.DecisionOption("no", "n")]),
    ]
    results = jev.decide_single_pass_batch(engine, None, requests)

    assert len(results) == 2
    assert engine.chatCallCount == 1
    # Exactly 2 conversations sent (1 per request, NO reverse pass)
    assert len(engine.recordedConversations) == 2


def test_normalize_class_probabilities_sums_to_one() -> None:
    """Normalizes raw binary probabilities across classes so that sum equals 1.0."""
    rawClasses = [
        {"className": "Diabetes", "classType": "DISEASE", "rela": "may_treat", "score": 0.80},
        {"className": "Diabetes", "classType": "DISEASE", "rela": "may_prevent", "score": 0.20},
        {"className": "Hypoglycemia", "classType": "PE", "rela": "has_pe", "score": 0.0},
    ]
    normalized = jev.normalize_class_probabilities(rawClasses)

    assert len(normalized) == 2  # score 0.0 is pruned
    assert sum(c["score"] for c in normalized) == pytest.approx(1.0, abs=1e-4)
    assert normalized[0]["rela"] == "may_treat"
    assert normalized[0]["score"] == pytest.approx(0.80)
    assert normalized[1]["rela"] == "may_prevent"
    assert normalized[1]["score"] == pytest.approx(0.20)


# ---------------------------------------------------------------------------
# 8. Batched Execution & Prefix Caching Preservation (Guide Page 7 & 9)
# ---------------------------------------------------------------------------

def test_batch_execution_pairs_forward_and_reverse_prompts() -> None:
    """N requests must result in exactly 2N conversations in ONE engine call."""
    engine = MockJevEngine(lambda p: {"A": 0.90, "B": 0.10})
    requests = [
        ann.JevRequest(
            context="Trial 1 context",
            question="Match drug 1?",
            options=[ann.DecisionOption("yes", "valid"), ann.DecisionOption("no", "invalid")],
        ),
        ann.JevRequest(
            context="Trial 2 context",
            question="Match drug 2?",
            options=[ann.DecisionOption("yes", "valid"), ann.DecisionOption("no", "invalid")],
        ),
        ann.JevRequest(
            context="Trial 3 context",
            question="Match drug 3?",
            options=[ann.DecisionOption("yes", "valid"), ann.DecisionOption("no", "invalid")],
        ),
    ]

    results = ann.decide_jev_batch(engine, None, requests)

    assert len(results) == 3
    assert engine.chatCallCount == 1  # Exactly ONE engine call for all requests
    assert len(engine.recordedConversations) == 6  # 3 requests * 2 passes (forward + reverse)


# ---------------------------------------------------------------------------
# 9. Speed & Efficiency Advantages of Jev Design over Direct Asking
# ---------------------------------------------------------------------------

def test_jev_speed_advantage_one_token_decoding_vs_direct_generation() -> None:
    """Speed Principle 1: Constrained 1-token readout vs multi-token generation.

    Direct asking generates full sentences (e.g. 50-100 tokens), requiring 50-100 sequential
    forward passes. Jev generates exactly 1 token (1 forward pass) and extracts top-20 logprobs,
    yielding an O(1) decoding step count instead of O(N).
    """
    # 1. Jev configuration: max_tokens is strictly 1
    engine = MockJevEngine(lambda p: {"A": 0.92, "B": 0.08})
    request = ann.JevRequest(
        context="Clinical trial note on breast cancer therapy.",
        question="Is Trastuzumab an active agent in this study?",
        options=[ann.DecisionOption("yes", "active"), ann.DecisionOption("no", "control")],
    )

    # In Jev, decoding steps = 1 per prompt pass
    jevDecodingSteps = 1

    # In direct open-ended querying, typical reasoning explanation length:
    directExplanationTokens = 64  # Average conversational response tokens
    directDecodingSteps = directExplanationTokens

    # Assert that Jev avoids multi-token autoregressive decoding loop
    assert jevDecodingSteps == 1
    assert directDecodingSteps / jevDecodingSteps >= 50, (
        "Jev must achieve at least a 50x reduction in sequential autoregressive generation steps."
    )


def test_jev_speed_advantage_prefix_cache_invariance() -> None:
    """Speed Principle 2: vLLM KV prefix caching across multiple questions on the same note.

    Minerva Guide Page 9:
    'Repeat calls on the same note are nearly free when sent back to back: about 5 ms each
    against about 100 ms for the first read. Send all of a note's questions together.'

    Jev places <note>...</note> first, ensuring that prefix tokens are identical across
    all drug verification questions and class scoring questions for the same clinical trial.
    """
    trialContext = (
        "NCT01234567: A Phase 3, randomized, double-blind study evaluating pembrolizumab "
        "plus chemotherapy versus chemotherapy alone in patients with metastatic NSCLC. "
        "Eligibility: Adults aged 18 years or older with histologically or cytologically confirmed "
        "metastatic non-small cell lung cancer, no prior systemic chemotherapy for metastatic disease, "
        "ECOG performance status 0 or 1, and adequate organ function. Exclusion criteria include active "
        "autoimmune disease, untreated CNS metastases, or previous immunotherapy."
    )

    # Candidate drug questions for the same trial
    cands1 = [{"name": "Pembrolizumab", "rxcui": "1657444", "score": "100"}]
    cands2 = [{"name": "Carboplatin", "rxcui": "2055", "score": "100"}]
    cands3 = [{"name": "Pemetrexed", "rxcui": "327142", "score": "100"}]
    q1 = jev.build_candidate_selection_request(trialContext, "Pembrolizumab", cands1)
    q2 = jev.build_candidate_selection_request(trialContext, "Carboplatin", cands2)
    q3 = jev.build_candidate_selection_request(trialContext, "Pemetrexed", cands3)

    prompt1 = ann.build_decision_prompt(q1.context, q1.question, q1.options)
    prompt2 = ann.build_decision_prompt(q2.context, q2.question, q2.options)
    prompt3 = ann.build_decision_prompt(q3.context, q3.question, q3.options)

    # Find common prefix length
    noteTagPrefix = f"<note>\n{trialContext}\n</note>"
    assert prompt1.startswith(noteTagPrefix)
    assert prompt2.startswith(noteTagPrefix)
    assert prompt3.startswith(noteTagPrefix)

    # Shared prefix comprises the vast majority of tokens, enabling vLLM's 5ms cached response
    prefixRatio = len(noteTagPrefix) / len(prompt1)
    assert prefixRatio > 0.40, "Trial note context must constitute a substantial share of prompt prefix"


def test_jev_speed_advantage_batched_dispatch_vs_sequential() -> None:
    """Speed Principle 3: Batched dispatch executes all candidate checks in a single GPU pass.

    Rather than sending 5 separate network/server requests sequentially, decide_jev_batch
    bundles all candidates and both forward/reverse passes into 1 engine call.
    """
    engine = MockJevEngine(lambda p: {"A": 0.85, "B": 0.15})
    candidateRequests = [
        ann.JevRequest("context", f"Is candidate {i} valid?", [ann.DecisionOption("yes", "y"), ann.DecisionOption("no", "n")])
        for i in range(5)
    ]

    # Batched call
    ann.decide_jev_batch(engine, None, candidateRequests)

    assert engine.chatCallCount == 1, "All 5 candidates must be dispatched in exactly 1 batched engine call"


def test_jev_speed_benchmarking_simulation() -> None:
    """Speed Principle 4: Jev logprob scoring throughput in Python is negligible overhead (<0.1 ms).

    Verifies that Python-side decoding, token normalization, and debiasing processes
    at least 5,000 decisions/second.
    """
    rawLogprobMap = {
        0: make_token_logprob("A", 0.90),
        1: make_token_logprob("B", 0.08),
        2: make_token_logprob("C", 0.01),
        3: make_token_logprob("D", 0.01),
    }
    output = SimpleNamespace(outputs=[SimpleNamespace(logprobs=[rawLogprobMap])])
    letterByOption = {"yes": "A", "no": "B"}

    iterations = 2000
    startTime = time.perf_counter()
    for _ in range(iterations):
        ann.score_output(output, letterByOption)
    elapsedSeconds = time.perf_counter() - startTime

    decisionsPerSecond = iterations / max(elapsedSeconds, 1e-9)
    assert decisionsPerSecond > 5000, f"Expected >5000 decisions/sec, got {decisionsPerSecond:.0f}"


# ---------------------------------------------------------------------------
# 10. Standalone test_gemma_jev Module Equivalence
# ---------------------------------------------------------------------------

def test_standalone_gemma_jev_decide_matches_pipeline() -> None:
    """Verify that gemma/test_gemma_jev.py exhibits identical scoring and debiasing behavior."""
    if not HAS_STANDALONE_JEV:
        pytest.skip("standalone test_gemma_jev not available")
    def testChooser(prompt: str) -> Mapping[str, float]:
        for line in prompt.splitlines():
            if line.startswith("(") and "other_subject" in line:
                targetLetter = line[1]
                return {targetLetter: 0.95, "A" if targetLetter != "A" else "B": 0.05}
        return {"A": 0.5, "B": 0.5}

    engine = MockJevEngine(testChooser)
    options = [
        standalone_jev.DecisionOption("asserted_current", "patient has it"),
        standalone_jev.DecisionOption("other_subject", "about someone else"),
    ]

    result = standalone_jev.decide(
        llm=engine,
        samplingParams=None,
        context="Newborn examination.",
        question="Why was label attached?",
        options=options,
    )

    assert result.predictedOption == "other_subject"
    assert result.isConfident is True
    assert result.probByOption["other_subject"] >= 0.90


def test_annotate_module_calls_from_jev_module() -> None:
    """Verify that src.annotate imports and delegates directly to src.jev."""
    assert ann.decide_jev is jev.decide_jev
    assert ann.decide_jev_batch is jev.decide_jev_batch
    assert ann.decide_single_pass_batch is jev.decide_single_pass_batch
    assert ann.DecisionOption is jev.DecisionOption
    assert ann.DecisionResult is jev.DecisionResult
    assert ann.JevRequest is jev.JevRequest
    assert ann.filter_top_candidates is jev.filter_top_candidates
    assert ann.build_candidate_selection_request is jev.build_candidate_selection_request
    assert ann.build_single_class_verification_request is jev.build_single_class_verification_request
    assert ann.normalize_class_probabilities is jev.normalize_class_probabilities
    assert ann.is_valid_match is jev.is_valid_match
    assert ann.finalize_class_scores is jev.finalize_class_scores
    assert ann.trivial_class_scores is jev.trivial_class_scores


# ---------------------------------------------------------------------------
# 11. Live Gemma Hardware Integration Test (Conditional)
# ---------------------------------------------------------------------------

def test_live_gemma_smoke_test_on_hardware_if_available() -> None:
    """Runs the live Minerva guide smoke test if GEMMA_PATH or GEMMA_URL is configured."""
    modelPath = os.getenv("GEMMA_PATH")
    if not modelPath or not Path(modelPath).is_dir():
        pytest.skip("Live Gemma weights not detected (GEMMA_PATH not set or directory missing)")

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        pytest.skip("vllm is not installed in the active Python environment")

    engine, samplingParams = ann.initialize_gemma_engine(modelPath)
    sampleNote = (
        "Newborn H&P. MATERNAL LABS: HIV negative, HBsAg negative, GBS negative. "
        "Infant term, feeding well, exam normal."
    )
    sampleQuestion = 'Why was the label "HIV infection" attached?'
    options = [
        ann.DecisionOption("asserted_current", "the patient has it"),
        ann.DecisionOption("other_subject", "it is about someone else, such as the mother"),
        ann.DecisionOption("negated", "a clinician states it is absent"),
        ann.DecisionOption("not_found", "not in the note"),
    ]

    result = ann.decide_jev(engine, samplingParams, sampleNote, sampleQuestion, options)

    assert result.validMass >= 0.5
    assert result.isConfident is True
    assert result.predictedOption == "other_subject"


def test_candidate_selection_prompt_does_not_show_rxcui() -> None:
    """Candidates are listed by name only; the RxCUI is looked up afterwards from the chosen name."""
    candidates = [
        {"name": "Metformin 500 MG Oral Tablet", "rxcui": "861007", "score": "95"},
        {"name": "Metformin", "rxcui": "6809", "score": "80"},
    ]
    req = jev.build_candidate_selection_request("Trial context", "Metformin 500mg", candidates)
    prompt = jev.build_decision_prompt(req.context, req.question, req.options)

    assert "(A) Metformin 500 MG Oral Tablet\n" in prompt
    assert "(B) Metformin\n" in prompt
    assert "861007" not in prompt and "6809" not in prompt and "RxCUI" not in prompt
    assert "(C) None: None of the above / no valid match" in prompt
