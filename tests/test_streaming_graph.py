"""Tests for the bounded-memory streaming Parquet builder (AACT flat files mocked)."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import generate_graph as gg  # noqa: E402


def _cls(t, i, n, r, s):
    return {"classType": t, "classId": i, "className": n, "rela": r, "score": s}


def _annotations(count: int) -> dict:
    out = {}
    for i in range(count):
        drug, rx = [("Metformin", "6809"), ("Aspirin", "1191")][i % 2]
        out[f"NCT{i:08d}"] = {"interventions": [{
            "rawName": f"{drug} tab", "interventionType": "DRUG", "rxcui": rx, "matchedName": drug,
            "classes": [_cls("DISEASE", "D1" if i % 2 == 0 else "D2", "Dx", "may_treat", 0.7),
                        _cls("PE", "P1", "Effect", "has_PE", 0.3)],
        }]}
    out["NCT99999999"] = {"interventions": []}  # drugless trial: must be skipped
    return out


def _fake_extract(ncts, data_dir, **kwargs):
    # Schema deliberately drifts between batches: a nested field and a column appear later,
    # and "optional" is all-null in early batches.
    recs = {}
    for n in ncts:
        i = int(n[3:])
        rec = {"nctId": n, "optional": None, "status": {"overall": "COMPLETED"}}
        if i >= 4:
            rec["status"] = {"overall": "COMPLETED", "why": "x"}
            rec["optional"] = "now a string"
            rec["newcol"] = i
        recs[n] = rec
    return recs


def _fake_conditions(ncts, browse, raw):
    return [(n, "Diabetes" if int(n[3:]) % 3 else "Pain") for n in sorted(ncts)], [], []


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(gg, "extract_clinical_info", _fake_extract)
    monkeypatch.setattr(gg, "get_trial_conditions", _fake_conditions)


def _edge_set(df: pd.DataFrame) -> set:
    return {(frozenset((s, t)), et) for s, t, et in zip(df["source"], df["target"], df["edge_type"])}


def test_streaming_matches_in_memory_star_graph(tmp_path: Path, patched) -> None:
    annotations = _annotations(11)
    annFile = tmp_path / "annotations.json"
    annFile.write_text(json.dumps(annotations), encoding="utf-8")

    nodes_p, edges_p = gg.stream_annotated_graph_to_parquet(
        annFile, tmp_path, tmp_path, "g", batch_size=3  # 11 trials -> 4 batches
    )
    df_nodes, df_edges = pd.read_parquet(nodes_p), pd.read_parquet(edges_p)

    ncts = [n for n, d in annotations.items() if d["interventions"]]
    ref = gg.assemble_annotated_graph(
        ncts, _fake_extract(ncts, None), _fake_conditions(set(ncts), None, None)[0], annotations,
    )

    assert set(df_nodes["node_id"]) == set(ref.nodes)
    assert not df_nodes["node_id"].duplicated().any()
    # shared condition nodes exist once even though their trials are spread across batches
    assert (df_nodes["node_type"] == "condition").sum() == 2
    assert not ((df_nodes["node_type"] == "condition") & df_nodes["label"].isna()).any()
    ref_edges = {(frozenset((u, v)), d["edge_type"]) for u, v, d in ref.edges(data=True)}
    assert _edge_set(df_edges) == ref_edges
    assert "NCT99999999" not in set(df_nodes["node_id"])


def test_schema_drift_between_batches_is_unified(tmp_path: Path, patched) -> None:
    annFile = tmp_path / "annotations.json"
    annFile.write_text(json.dumps(_annotations(11)), encoding="utf-8")
    nodes_p, _ = gg.stream_annotated_graph_to_parquet(annFile, tmp_path, tmp_path, "g", batch_size=3)

    df = pd.read_parquet(nodes_p)
    trials = df[df["node_type"] == "trial"].set_index("node_id")
    assert len(trials) == 11
    assert trials.loc["NCT00000001", "optional"] is None or pd.isna(trials.loc["NCT00000001", "optional"])
    assert trials.loc["NCT00000009", "optional"] == "now a string"
    assert trials.loc["NCT00000009", "status"]["why"] == "x"
    assert trials.loc["NCT00000001", "status"]["overall"] == "COMPLETED"


def test_max_trials_counts_only_annotated_and_no_leftovers(tmp_path: Path, patched) -> None:
    annFile = tmp_path / "annotations.json"
    annFile.write_text(json.dumps(_annotations(11)), encoding="utf-8")
    nodes_p, edges_p = gg.stream_annotated_graph_to_parquet(
        annFile, tmp_path, tmp_path, "g", max_trials=5, batch_size=2
    )
    df = pd.read_parquet(nodes_p)
    assert (df["node_type"] == "trial").sum() == 5
    # no temp or part files left behind
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".g_parts"))


def test_memory_index_is_per_concept_not_per_trial(tmp_path: Path, patched) -> None:
    """Hub edges per concept grow linearly with trials (star), not quadratically (clique)."""
    annFile = tmp_path / "annotations.json"
    annFile.write_text(json.dumps(_annotations(200)), encoding="utf-8")
    _, edges_p = gg.stream_annotated_graph_to_parquet(annFile, tmp_path, tmp_path, "g", batch_size=50)
    df = pd.read_parquet(edges_p)
    # 200 trials sharing a handful of concepts: a clique would be ~tens of thousands of same_* edges
    assert df["edge_type"].isin(["same_intervention", "same_rxcui", "same_class"]).sum() < 2000


def test_in_memory_export_is_atomic(tmp_path: Path) -> None:
    import networkx as nx
    g = nx.Graph()
    g.add_node("a", node_type="trial")
    g.add_node("b", node_type="trial")
    g.add_edge("a", "b", edge_type="x")
    n_p, e_p = gg.export_graph_to_parquet(g, tmp_path, "g")
    assert n_p.is_file() and e_p.is_file() and not list(tmp_path.glob("*.tmp"))
    assert len(pd.read_parquet(e_p)) == 1


def test_empty_annotations_still_write_valid_files(tmp_path: Path, patched) -> None:
    annFile = tmp_path / "annotations.json"
    annFile.write_text(json.dumps({"NCT00000001": {"interventions": []}}), encoding="utf-8")
    nodes_p, edges_p = gg.stream_annotated_graph_to_parquet(annFile, tmp_path, tmp_path, "g")
    assert len(pd.read_parquet(nodes_p)) == 0 and len(pd.read_parquet(edges_p)) == 0
