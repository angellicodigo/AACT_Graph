"""Tests for src/annotate.py validating candidate selection and single-pass binary class scoring."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (SRC_DIR, REPO_ROOT):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from src import annotate as ann  # noqa: E402


class FakeAnnotationLLM:
    """Mock engine simulating Jev responses for candidate selection and binary class scoring."""

    def __init__(self, chooser) -> None:
        self.chooser = chooser
        self.chat_calls = 0

    def chat(self, conversations, samplingParams, **kwargs) -> list[SimpleNamespace]:
        assert kwargs["continue_final_message"] is True
        assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
        self.chat_calls += 1
        outputs = []
        for conv in conversations:
            prompt = conv[0]["content"]
            letters = {}
            for line in prompt.splitlines():
                if line.startswith("(") and line[2:4] == ") ":
                    labelPart = line[4:].split(":")[0].strip()
                    letters[labelPart] = line[1]
            chosenLabel = self.chooser(prompt)
            targetLetter = letters.get(chosenLabel, "A")
            logprobs = {
                i: SimpleNamespace(decoded_token=l, logprob=math.log(0.95 if l == targetLetter else 0.01))
                for i, l in enumerate(sorted(set(letters.values())))
            }
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(logprobs=[logprobById]) for logprobById in [logprobs]]))
        return outputs


def annotation_chooser(prompt: str) -> str:
    """Decision logic: selects Metformin if present, otherwise yes for Diabetes and no otherwise."""
    if "Choose the candidate concept that is the best" in prompt:
        for line in prompt.splitlines():
            if line.startswith("(") and "Metformin" in line:
                return line[4:].split(":")[0].strip()
        return "None"

    # Step 2: Binary yes/no for MED-RT classes
    if "Does this clinical trial investigate" in prompt:
        return "yes" if "Diabetes" in prompt else "no"

    return "no"


@pytest.fixture
def fake_rxnav(monkeypatch) -> None:
    def approx(name, maxEntries=100):
        return {
            "candidates": [
                {"rxcui": "1", "name": "Wrong Drug", "score": "95"},
                {"rxcui": "6809", "name": "Metformin", "score": "80"},
                {"rxcui": "6809", "name": "Metformin", "score": "60"},  # duplicate name with lower score
            ]
        }

    classes = [
        {"classType": "DISEASE", "classId": "D1", "className": "Diabetes", "rela": "may_treat"},
        {"classType": "DISEASE", "classId": "D1", "className": "Diabetes", "rela": "may_prevent"},  # same name, different rela
        {"classType": "PE", "classId": "P1", "className": "Headache", "rela": "has_pe"},
    ]
    monkeypatch.setattr(ann, "getApproximateMatch", approx)
    monkeypatch.setattr(ann, "getRxClassesByRxcui", lambda rxcui, relaSource="MEDRT": classes)


def test_trial_resolution_uses_two_batched_engine_calls(fake_rxnav) -> None:
    """Validates that candidate selection is call 1 and single-pass binary class scoring is call 2."""
    llm = FakeAnnotationLLM(annotation_chooser)
    out = ann.resolve_trial_interventions(
        llm, None, "ctx", [("Metformin 500mg", "DRUG"), ("Metformin tablet", "DRUG")], maxEntries=100
    )
    assert llm.chat_calls == 2  # exactly two batched calls: 1 selection batch + 1 single-pass class batch
    assert len(out) == 2
    assert [r["rxcui"] for r in out] == ["6809", "6809"]


def test_same_name_different_relas_evaluated_independently(fake_rxnav) -> None:
    """Classes with the same name but different relas are both evaluated independently."""
    llm = FakeAnnotationLLM(annotation_chooser)
    out = ann.resolve_trial_interventions(llm, None, "ctx", [("Metformin", "DRUG")], maxEntries=100)
    classes = out[0]["classes"]
    # Both may_treat and may_prevent should be evaluated
    relas = {c["rela"] for c in classes}
    assert "may_treat" in relas
    assert "may_prevent" in relas
    assert sum(c["score"] for c in classes) == pytest.approx(1.0, abs=1e-3)


def test_unverified_drug_is_dropped_when_jev_selects_none(monkeypatch) -> None:
    """When Jev selects 'None', the intervention is dropped from output."""
    monkeypatch.setattr(ann, "getApproximateMatch", lambda n, maxEntries=100: {
        "candidates": [{"rxcui": "999", "name": "Unrelated Chemical", "score": "50"}]
    })
    # Chooser selects "None"
    llm = FakeAnnotationLLM(lambda p: "None")
    out = ann.resolve_trial_interventions(llm, None, "ctx", [("Experimental Compound X", "DRUG")], maxEntries=100)
    assert out == []


def test_duplicate_candidate_names_keep_highest_score() -> None:
    """Candidate deduplication retains only the highest score for repeated names."""
    raw = [
        {"name": "Aspirin", "score": "60", "rxcui": "1"},
        {"name": "Aspirin", "score": "95", "rxcui": "2"},
        {"name": "Aspirin", "score": "80", "rxcui": "3"},
        {"name": "Ibuprofen", "score": "75", "rxcui": "4"},
    ]
    filtered = ann.filter_top_candidates(raw, maxCount=25)
    assert len(filtered) == 2
    aspirin = next(c for c in filtered if c["name"] == "Aspirin")
    assert aspirin["score"] == "95"
    assert aspirin["rxcui"] == "2"


def test_match_probability_is_recorded(fake_rxnav) -> None:
    """The probability Jev gave the chosen candidate is stored on each resolved intervention."""
    llm = FakeAnnotationLLM(annotation_chooser)
    out = ann.resolve_trial_interventions(llm, None, "ctx", [("Metformin 500mg", "DRUG")], maxEntries=100)
    assert 0.5 < out[0]["matchProbability"] <= 1.0
    assert out[0]["score"] == "80"  # RxNav's own score is unchanged and separate


def test_exact_name_match_skips_jev_and_uses_minus_one(monkeypatch) -> None:
    """A candidate named like the raw string (any case) is used directly, even if not in Jev's top list."""
    monkeypatch.setattr(ann, "getApproximateMatch", lambda n, maxEntries=100: {
        "candidates": [
            {"rxcui": "1156982", "name": "naltrexone Oral Product", "score": "90"},
            {"rxcui": "7243", "name": "Naltrexone", "score": "70"},
        ]
    })
    monkeypatch.setattr(ann, "getRxClassesByRxcui", lambda rxcui, relaSource="MEDRT": [])
    llm = FakeAnnotationLLM(lambda p: "None")
    out = ann.resolve_trial_interventions(llm, None, "ctx", [("naltrexone", "DRUG")], maxEntries=100)
    assert llm.chat_calls == 0
    assert out[0]["rxcui"] == "7243" and out[0]["matchProbability"] == -1.0


def test_no_exact_match_falls_back_to_jev(fake_rxnav) -> None:
    llm = FakeAnnotationLLM(annotation_chooser)
    out = ann.resolve_trial_interventions(llm, None, "ctx", [("Metformin 500mg", "DRUG")], maxEntries=100)
    assert llm.chat_calls >= 1 and 0.5 < out[0]["matchProbability"] <= 1.0
