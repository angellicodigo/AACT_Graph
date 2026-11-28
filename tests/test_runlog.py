"""Tests for run diagnostics: they must be informative and, above all, never break the run."""

import json
from pathlib import Path
import sys
import time

import pytest
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import generate_graph as gg  # noqa: E402
import runlog  # noqa: E402
from runlog import RunLog  # noqa: E402


@pytest.fixture
def captured():
    lines: list[str] = []
    handler = logger.add(lambda m: lines.append(str(m)), level="DEBUG", format="{level}|{message}")
    yield lines
    logger.remove(handler)


def test_memory_snapshot_reports_rss_without_psutil(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)  # make `import psutil` fail
    snap = runlog.memory_snapshot()
    assert snap["rss_mb"] and snap["rss_mb"] > 1
    assert snap["peak_rss_mb"] and snap["sys_total_mb"]
    assert "rss=" in runlog.format_snapshot(snap)
    assert gg.get_memory_usage_mb() > 1  # used to be None whenever psutil was missing


def test_disabled_runlog_is_a_noop(captured) -> None:
    rl = RunLog(enabled=False)
    rl.start()
    with rl.phase("x") as info:
        pass
    rl.stop()
    assert info["seconds"] == 0.0 and captured == [] and not rl.phase_seconds


def test_phase_records_time_and_memory_and_restores_phase_name(captured) -> None:
    rl = RunLog(enabled=True)
    rl.start()
    with rl.phase("allocate") as info:
        blob = bytearray(40 * 1024 * 1024)
        blob[::4096] = b"x" * len(blob[::4096])  # touch pages so they count toward RSS
        time.sleep(0.05)
    assert info["seconds"] >= 0.05
    assert info["rss_delta_mb"] > 20
    assert rl.phase_name == "startup"
    assert rl.phase_seconds["allocate"] >= 0.05
    del blob
    rl.stop()
    text = "\n".join(captured)
    assert "RUN START" in text and "RUN SUMMARY" in text and "allocate" in text


def test_exception_in_phase_propagates_and_is_logged(captured) -> None:
    rl = RunLog(enabled=True)
    rl.start()
    with pytest.raises(ValueError):
        with rl.phase("boom"):
            raise ValueError("bad")
    rl.log_failure(ValueError("bad"))
    rl.stop()
    assert any("RUN FAILED" in line for line in captured)
    assert rl.phase_name == "startup"


def test_broken_memory_probe_never_breaks_the_run(monkeypatch, captured) -> None:
    monkeypatch.setattr(runlog, "memory_snapshot", lambda: (_ for _ in ()).throw(RuntimeError("probe broke")))
    rl = RunLog(enabled=True)
    rl.start()
    with rl.phase("still works") as info:
        pass
    rl.trace_top("x")
    rl.stop()
    assert info is not None


def test_heartbeat_reports_current_phase(captured) -> None:
    rl = RunLog(enabled=True, interval_s=1.0)
    rl.start()
    with rl.phase("slow step"):
        time.sleep(1.4)
    rl.stop()
    assert any("HEARTBEAT" in line and "slow step" in line for line in captured)


def test_threshold_warning_logged_once_for_highest_level(monkeypatch, captured) -> None:
    monkeypatch.setattr(
        runlog, "memory_snapshot", lambda: {"rss_mb": 96.0, "peak_rss_mb": 96.0, "cgroup_limit_mb": 100.0}
    )
    rl = RunLog(enabled=True)
    rl.sample()
    rl.sample()
    warnings = [line for line in captured if line.startswith("WARNING") and "MEMORY" in line]
    assert len(warnings) == 1 and "96%" in warnings[0]


def test_peak_is_attributed_to_the_phase_that_raised_it(captured) -> None:
    rl = RunLog(enabled=True)
    rl.start()
    with rl.phase("small"):
        pass
    with rl.phase("big"):
        blob = bytearray(120 * 1024 * 1024)
        blob[::4096] = b"x" * len(blob[::4096])
    del blob
    rl.stop()
    assert rl.hwm_raised_in and rl.hwm_raised_in[-1][0] == "big"


def test_tracemalloc_opt_in_smoke(captured) -> None:
    rl = RunLog(enabled=True, trace_memory=True)
    rl.start()
    keep = [str(i) * 50 for i in range(50000)]
    rl.trace_top("smoke")
    rl.stop()
    assert any("TRACEMALLOC" in line for line in captured) and keep


def test_streaming_logs_per_batch_breakdown(tmp_path: Path, monkeypatch, captured) -> None:
    ann = {f"NCT{i:08d}": {"interventions": [{
        "rawName": "A", "interventionType": "DRUG", "rxcui": "1", "matchedName": "A",
        "classes": [{"classType": "DISEASE", "classId": "D1", "className": "Dx", "rela": "may_treat", "score": 0.9}]}]}
        for i in range(7)}
    ann["NCT99999999"] = {"interventions": []}
    f = tmp_path / "a.json"
    f.write_text(json.dumps(ann), encoding="utf-8")
    monkeypatch.setattr(gg, "extract_clinical_info", lambda ncts, d, **k: {n: {"nctId": n} for n in ncts})
    monkeypatch.setattr(gg, "get_trial_conditions", lambda n, b, r: ([(x, "Pain") for x in n], [], []))

    rl = RunLog(enabled=True)
    rl.start()
    gg.stream_annotated_graph_to_parquet(f, tmp_path, tmp_path, "g", batch_size=3, runlog=rl)
    rl.stop()
    text = "\n".join(captured)
    for needle in ("Batch 1:", "Batch 3:", "hydrate=", "in-memory indexes", "Largest equivalence concepts",
                   "drugless skipped", "Final nodes file", "RUN SUMMARY"):
        assert needle in text, needle
    assert rl.phase_calls["hydrate trial records"] == 3


def test_generate_graph_with_log_writes_a_log_file_and_returns_paths(tmp_path: Path, monkeypatch) -> None:
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"NCT00000001": {"interventions": [{"rawName": "A", "interventionType": "DRUG",
        "rxcui": "1", "matchedName": "A", "classes": []}]}}), encoding="utf-8")
    monkeypatch.setenv("GRAPH_OUTPUT_PATH", str(tmp_path))
    monkeypatch.setattr(gg, "extract_clinical_info", lambda ncts, d, **k: {})
    monkeypatch.setattr(gg, "get_trial_conditions", lambda n, b, r: ([], [], []))
    g = gg.generate_graph(annotations_path=f, toExport=True, toLog=True, log_interval=1)
    logger.remove()
    logs = list(tmp_path.glob("*.log"))
    assert len(logs) == 1 and "RUN SUMMARY" in logs[0].read_text(encoding="utf-8")
    assert Path(g.graph["nodes_path"]).is_file()
