"""Offline tests for gemma/annotate.py using a fake vLLM engine and fake RxNav."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma import annotate as ann  # noqa: E402


class FakeLLM:
    """Mimics llm.chat(): puts ~all probability on a letter chosen by `chooser(prompt)->option label`."""

    def __init__(self, chooser):
        self.chooser = chooser
        self.chat_calls = 0

    def chat(self, conversations, samplingParams, **kwargs):
        assert kwargs["continue_final_message"] is True
        assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
        self.chat_calls += 1
        outputs = []
        for conv in conversations:
            prompt = conv[0]["content"]
            letters = {}
            for line in prompt.splitlines():
                if line.startswith("(") and line[2:4] == ") ":
                    letters[line[4:].split(":")[0]] = line[1]
            target = letters[self.chooser(prompt)]
            logprobs = {
                i: SimpleNamespace(decoded_token=l, logprob=math.log(0.9 if l == target else 0.01))
                for i, l in enumerate(sorted(set(letters.values())))
            }
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(logprobs=[logprobs])]))
        return outputs


def chooser(prompt: str) -> str:
    if "valid drug match for the trial intervention" in prompt:
        return "yes" if 'Candidate RxNorm Concept: "Metformin' in prompt else "no"
    # class scoring: prefer the Diabetes class
    for line in prompt.splitlines():
        if line.startswith("(") and "Diabetes" in line:
            return line[4:].split(":")[0]
    return "C0"


@pytest.fixture
def fake_rxnav(monkeypatch):
    def approx(name, maxEntries=10):
        return {"candidates": [
            {"rxcui": "1", "name": "Wrong Drug", "score": "90"},
            {"rxcui": "6809", "name": "Metformin", "score": "80"},
        ]}

    classes = [{"classType": "DISEASE", "classId": "D1", "className": "Diabetes", "rela": "may_treat"}] + [
        {"classType": "PE", "classId": f"P{i}", "className": f"Effect {i}", "rela": "has_pe"} for i in range(14)
    ]
    monkeypatch.setattr(ann, "getApproximateMatch", approx)
    monkeypatch.setattr(ann, "getRxClassesByRxcui", lambda rxcui, relaSource="MEDRT": classes)


def test_trial_resolution_uses_two_batched_engine_calls(fake_rxnav) -> None:
    llm = FakeLLM(chooser)
    out = ann.resolve_trial_interventions(
        llm, None, "ctx", [("Metformin 500mg", "DRUG"), ("metformin tablet", "DRUG")], maxEntries=10
    )
    assert llm.chat_calls == 2  # one verification batch + one class-scoring batch for the WHOLE trial
    assert [r["rxcui"] for r in out] == ["6809", "6809"]  # lower-ranked correct candidate found after wrong one


def test_all_classes_kept_up_to_26_and_scores_sum_to_one(fake_rxnav) -> None:
    out = ann.resolve_trial_interventions(FakeLLM(chooser), None, "ctx", [("Metformin", "DRUG")], 10)
    classes = out[0]["classes"]
    assert len(classes) == 15  # previously silently truncated to 10
    assert sum(c["score"] for c in classes) == pytest.approx(1.0, abs=1e-3)
    assert classes[0]["className"] == "Diabetes"
    assert all(c["score"] >= 0 for c in classes)


def test_unverified_drug_is_dropped(monkeypatch) -> None:
    monkeypatch.setattr(ann, "getApproximateMatch", lambda n, maxEntries=10: {"candidates": [
        {"rxcui": "1", "name": "Wrong Drug", "score": "90"}]})
    monkeypatch.setattr(ann, "getRxClassesByRxcui", lambda *a, **k: [])
    out = ann.resolve_trial_interventions(FakeLLM(chooser), None, "ctx", [("KPG818", "DRUG")], 10)
    assert out == []


def test_clean_token_handles_sentencepiece_prefix() -> None:
    assert ann.clean_token_text("▁A") == "A"
    assert ann.clean_token_text("b).") == "B"


def test_more_than_26_classes_does_not_crash(monkeypatch, fake_rxnav) -> None:
    many = [{"classType": "PE", "classId": f"P{i}", "className": f"Effect {i}", "rela": "has_pe"} for i in range(40)]
    monkeypatch.setattr(ann, "getRxClassesByRxcui", lambda rxcui, relaSource="MEDRT": many)
    out = ann.resolve_trial_interventions(FakeLLM(chooser), None, "ctx", [("Metformin", "DRUG")], 10)
    assert len(out[0]["classes"]) == ann.MAX_OPTIONS
