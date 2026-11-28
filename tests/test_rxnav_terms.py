import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rxnav


class _Resp:
    def __init__(self, code, body=None):
        self.status_code, self._body = code, body

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


OK = {"approximateGroup": {"candidate": [{"rxcui": "1", "name": "x", "score": "9"}]}}


def test_normalize_lookup_term():
    n = rxnav.normalize_lookup_term
    assert n("  Aspirin 81–mg ") == "Aspirin 81-mg"
    assert n("ＡＳＰＩＲＩＮ") == "ASPIRIN"
    assert n("​placebo\x00") == "placebo"
    assert n('"Metformin".') == "Metformin"
    assert len(n("word " * 200)) <= rxnav.MAX_TERM_CHARS


def test_case_variants_share_one_call_and_failures_not_cached(monkeypatch):
    rxnav._match_cache.clear()
    calls = []
    monkeypatch.setattr(rxnav.time, "sleep", lambda s: None)
    monkeypatch.setattr(rxnav.session, "get", lambda *a, **k: (calls.append(1), _Resp(200, OK))[1])
    assert rxnav.getApproximateMatch("Aspirin")["rxcui"] == "1"
    assert rxnav.getApproximateMatch(" ASPIRIN. ")["rxcui"] == "1"
    assert len(calls) == 1
    monkeypatch.setattr(rxnav.session, "get", lambda *a, **k: _Resp(200))  # bad JSON
    assert rxnav.getApproximateMatch("zzz") is None
    assert ("zzz", 20) not in rxnav._match_cache
