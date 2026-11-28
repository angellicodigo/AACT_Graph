"""Unit tests for RxClass retrieval and annotated trial-scoped graph construction."""

import json
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rxnav import getRxClassesByRxcui
from generate_graph import (
    add_cross_trial_equivalence_edges,
    assemble_annotated_graph,
    export_graph_to_parquet,
    generate_graph,
    load_graph_from_parquet,
    scan_ncts_from_annotations,
    stream_annotations_from_file,
)


def test_get_rx_classes_by_rxcui() -> None:
    """Tests that getRxClassesByRxcui retrieves DISEASE, MOA, and PE for Metformin (6809)."""
    classes = getRxClassesByRxcui("6809", relaSource="MEDRT")
    assert len(classes) > 0

    classTypes = {c["classType"] for c in classes}
    assert "DISEASE" in classTypes
    assert any(c["rela"] == "may_treat" for c in classes)

    # Check required fields on each class item
    for c in classes:
        assert "classType" in c
        assert "classId" in c
        assert "className" in c
        assert "rela" in c


def test_assemble_annotated_graph_topology() -> None:
    """Tests the trial-scoped unmerged graph assembly with weighted edges and equivalence links."""
    mockTargetNcts = ["NCT00000001", "NCT00000002"]

    mockTrialRecords = {
        "NCT00000001": {
            "nctId": "NCT00000001",
            "briefTitle": "Metformin Trial for Diabetes",
            "phase": "PHASE3",
        },
        "NCT00000002": {
            "nctId": "NCT00000002",
            "briefTitle": "Metformin & Insulin Study",
            "phase": "PHASE4",
        },
    }

    mockConditions = [
        ("NCT00000001", "Diabetes Mellitus, Type 2"),
        ("NCT00000002", "Diabetes Mellitus, Type 2"),
    ]

    mockAnnotations = {
        "NCT00000001": {
            "interventions": [
                {
                    "rawName": "Metformin 500mg",
                    "interventionType": "DRUG",
                    "rxcui": "6809",
                    "matchedName": "Metformin",
                    "score": "100",
                    "classes": [
                        {
                            "classType": "DISEASE",
                            "classId": "D003924",
                            "className": "Diabetes Mellitus, Type 2",
                            "rela": "may_treat",
                            "score": 0.8,
                        },
                        {
                            "classType": "PE",
                            "classId": "N0000008646",
                            "className": "Decreased Gluconeogenesis",
                            "rela": "has_pe",
                            "score": 0.2,
                        },
                    ],
                }
            ]
        },
        "NCT00000002": {
            "interventions": [
                {
                    "rawName": "Metformin 500mg",
                    "interventionType": "DRUG",
                    "rxcui": "6809",
                    "matchedName": "Metformin",
                    "score": "100",
                    "classes": [
                        {
                            "classType": "DISEASE",
                            "classId": "D003924",
                            "className": "Diabetes Mellitus, Type 2",
                            "rela": "may_treat",
                            "score": 0.7,
                        },
                        {
                            "classType": "DISEASE",
                            "classId": "D000138",
                            "className": "Acidosis",
                            "rela": "ci_with",
                            "score": 0.3,
                        },
                    ],
                }
            ]
        },
    }

    graph = assemble_annotated_graph(
        targetNcts=mockTargetNcts,
        trialRecordsByNct=mockTrialRecords,
        trialConditions=mockConditions,
        annotationsByNct=mockAnnotations,
    )

    # 1. Verify trial nodes have node_type="trial" and hydrated info
    assert graph.has_node("NCT00000001")
    assert graph.nodes["NCT00000001"]["node_type"] == "trial"
    assert graph.nodes["NCT00000001"]["briefTitle"] == "Metformin Trial for Diabetes"

    assert graph.has_node("NCT00000002")
    assert graph.nodes["NCT00000002"]["node_type"] == "trial"
    assert graph.nodes["NCT00000002"]["phase"] == "PHASE4"

    # 2. Verify scoped intervention nodes
    assert graph.has_node("int_NCT00000001_0")
    assert graph.nodes["int_NCT00000001_0"]["node_type"] == "intervention"
    assert graph.has_edge("NCT00000001", "int_NCT00000001_0")

    # 3. Verify scoped RxCUI nodes
    rx1 = "rx_NCT00000001_0_6809"
    rx2 = "rx_NCT00000002_0_6809"
    assert graph.has_node(rx1)
    assert graph.has_node(rx2)
    assert graph.nodes[rx1]["node_type"] == "rxcui"
    assert graph.has_edge("int_NCT00000001_0", rx1)

    # 4. Verify weighted rxcui -> class edges
    class1_dm = "class_NCT00000001_D003924_may_treat"
    assert graph.has_node(class1_dm)
    assert graph.nodes[class1_dm]["node_type"] == "rxcui_class"
    assert graph.has_edge(rx1, class1_dm)

    edgeData1 = graph.edges[rx1, class1_dm]
    assert edgeData1["weight"] == 0.8
    assert edgeData1["rela"] == "may_treat"
    assert edgeData1["edge_type"] == "may_treat"
    assert "may_treat (0.80)" in edgeData1["label"]

    class2_acid = "class_NCT00000002_D000138_ci_with"
    assert graph.has_node(class2_acid)
    edgeData2 = graph.edges[rx2, class2_acid]
    assert edgeData2["weight"] == 0.3
    assert edgeData2["rela"] == "ci_with"

    # 5. Verify cross-trial equivalence edges
    # Shared condition node: trial A -> condition <- trial B, with no same_condition edge
    cond = "cond_diabetes mellitus, type 2"
    assert graph.nodes[cond]["node_type"] == "condition"
    assert graph.has_edge("NCT00000001", cond) and graph.has_edge("NCT00000002", cond)
    assert graph.edges["NCT00000001", cond]["edge_type"] == "has_condition"
    assert sum(1 for _, d in graph.nodes(data=True) if d["node_type"] == "condition") == 1
    assert not any(d["edge_type"] == "same_condition" for _, _, d in graph.edges(data=True))

    # Same Intervention
    assert graph.has_edge("int_NCT00000001_0", "int_NCT00000002_0")
    assert graph.edges["int_NCT00000001_0", "int_NCT00000002_0"]["edge_type"] == "same_intervention"

    # Same RxCUI
    assert graph.has_edge(rx1, rx2)
    assert graph.edges[rx1, rx2]["edge_type"] == "same_rxcui"

    # Same RxClass
    class2_dm = "class_NCT00000002_D003924_may_treat"
    assert graph.has_edge(class1_dm, class2_dm)
    assert graph.edges[class1_dm, class2_dm]["edge_type"] == "same_class"


def test_generate_graph_from_annotations_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests end-to-end generate_graph loading from annotations.json (AACT flat files mocked)."""
    import generate_graph as gg
    monkeypatch.setattr(gg, "extract_clinical_info", lambda *a, **k: {})
    monkeypatch.setattr(gg, "get_trial_conditions", lambda *a, **k: ([], [], []))
    mockAnnotations = {
        "NCT00000001": {
            "interventions": [
                {
                    "rawName": "Aspirin",
                    "interventionType": "DRUG",
                    "rxcui": "1191",
                    "matchedName": "Aspirin",
                    "score": "100",
                    "classes": [
                        {
                            "classType": "DISEASE",
                            "classId": "D006261",
                            "className": "Headache",
                            "rela": "may_treat",
                            "score": 1.0,
                        }
                    ],
                }
            ]
        }
    }

    annFile = tmp_path / "test_annotations.json"
    with open(annFile, "w", encoding="utf-8") as f:
        json.dump(mockAnnotations, f)

    graph = generate_graph(annotations_path=annFile, n=1)
    assert graph.number_of_nodes() >= 3
    assert graph.has_node("NCT00000001")
    assert graph.nodes["NCT00000001"]["node_type"] == "trial"


def test_stream_annotations_from_file(tmp_path: Path) -> None:
    """Tests chunked streaming of annotations from standard JSON and max_trials early exit."""
    mock_data = {
        f"NCT0000000{i}": {
            "interventions": [{"rawName": f"Drug_{i}", "rxcui": str(1000 + i)}]
        }
        for i in range(1, 6)
    }
    json_path = tmp_path / "mock_annotations.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(mock_data, f, indent=2)

    # 1. Test streaming all items
    items = list(stream_annotations_from_file(json_path))
    assert len(items) == 5
    assert items[0][0] == "NCT00000001"
    assert items[4][0] == "NCT00000005"
    assert items[0][1]["interventions"][0]["rawName"] == "Drug_1"

    # 2. Test max_trials early termination
    items_limited = list(stream_annotations_from_file(json_path, max_trials=2))
    assert len(items_limited) == 2
    assert items_limited[0][0] == "NCT00000001"
    assert items_limited[1][0] == "NCT00000002"


def test_scan_ncts_from_annotations(tmp_path: Path) -> None:
    """Tests fast scanning of trial NCT IDs without decoding the JSON payload."""
    mock_data = {
        f"NCT000000{i:02d}": {"interventions": []}
        for i in range(1, 21)
    }
    json_path = tmp_path / "mock_annotations.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(mock_data, f)

    # Scan all NCTs
    ncts = scan_ncts_from_annotations(json_path)
    assert len(ncts) == 20
    assert ncts[0] == "NCT00000001"
    assert ncts[-1] == "NCT00000020"

    # Scan with max_trials
    ncts_limited = scan_ncts_from_annotations(json_path, max_trials=5)
    assert len(ncts_limited) == 5
    assert ncts_limited == [f"NCT000000{i:02d}" for i in range(1, 6)]


def test_cross_trial_equivalence_edges_form_a_star() -> None:
    """A concept shared by k nodes costs k-1 edges (hub = first node), never a clique."""
    import networkx as nx

    graph = nx.Graph()
    for n in ["n1", "n2", "n3", "n4"]:
        graph.add_node(n)
    add_cross_trial_equivalence_edges(graph, {"concept_1": ["n1", "n2", "n3", "n4"], "solo": ["n1"]}, "same_concept")
    assert graph.number_of_edges() == 3
    assert all(graph.has_edge("n1", leaf) for leaf in ("n2", "n3", "n4"))
    assert not graph.has_edge("n2", "n3")
    assert all(d["edge_type"] == "same_concept" for _, _, d in graph.edges(data=True))


def test_batch_parquet_export_roundtrip(tmp_path: Path) -> None:
    """Tests that export_graph_to_parquet writes in batches and load_graph_from_parquet reads back correctly."""
    import networkx as nx

    graph = nx.Graph()
    for i in range(100):
        graph.add_node(f"node_{i}", node_type="trial", score=float(i))
    for i in range(99):
        graph.add_edge(f"node_{i}", f"node_{i+1}", edge_type="connected", weight=1.0)

    nodes_path, edges_path = export_graph_to_parquet(graph, tmp_path, "test_graph", batch_size=25)
    assert nodes_path.is_file()
    assert edges_path.is_file()

    reloaded = load_graph_from_parquet(nodes_path, edges_path)
    assert reloaded.number_of_nodes() == 100
    assert reloaded.number_of_edges() == 99
    assert reloaded.nodes["node_10"]["node_type"] == "trial"
    assert reloaded.nodes["node_10"]["score"] == 10.0
    assert reloaded.edges["node_0", "node_1"]["edge_type"] == "connected"


def _ivn(classes):
    return {"interventions": [{"rawName": "Metformin", "interventionType": "DRUG", "rxcui": "6809",
                               "matchedName": "Metformin", "classes": classes}]}


def _c(rela, score, cid="D1"):
    return {"classType": "DISEASE", "classId": cid, "className": "Dx", "rela": rela, "score": score}


def test_same_class_different_rela_keeps_both_edges() -> None:
    """Regression: may_treat and may_prevent for one class used to overwrite each other."""
    g = assemble_annotated_graph(
        ["NCT00000001"], {}, [], {"NCT00000001": _ivn([_c("may_treat", 0.6), _c("may_prevent", 0.4)])}
    )
    scores = {d["rela"]: d["score"] for _, _, d in g.edges(data=True) if d.get("class_type")}
    assert scores == {"may_treat": 0.6, "may_prevent": 0.4}


def _same_class_edges(g) -> list:
    return [(u, v) for u, v, d in g.edges(data=True) if d.get("edge_type") == "same_class"]


def _two_trials(clsA: dict, clsB: dict, nameB: str = "Dx"):
    ann = {"NCT00000001": _ivn([clsA]), "NCT00000002": _ivn([{**clsB, "className": nameB}])}
    return assemble_annotated_graph(["NCT00000001", "NCT00000002"], {}, [], ann)


def test_same_class_links_different_relas_of_same_class_type() -> None:
    """may_treat (0.90) and may_diagnose (0.60) are both DISEASE relas, same name, both > 0.5 -> linked."""
    g = _two_trials(_c("may_treat", 0.9), _c("may_diagnose", 0.6))
    assert len(_same_class_edges(g)) == 1
    # The two class nodes stay separate, one per trial
    assert g.has_node("class_NCT00000001_D1_may_treat") and g.has_node("class_NCT00000002_D1_may_diagnose")


def test_same_class_rejects_relas_from_different_class_types() -> None:
    mixed = {"classType": "MOA", "classId": "D1", "className": "Dx", "rela": "CI_MoA", "score": 0.9}
    assert _same_class_edges(_two_trials(_c("may_treat", 0.9), mixed)) == []
    # PE vs MoA relas also never link
    pe = {"classType": "PE", "classId": "D1", "className": "Dx", "rela": "has_PE", "score": 0.9}
    moa = {"classType": "MOA", "classId": "D1", "className": "Dx", "rela": "has_MoA", "score": 0.9}
    assert _same_class_edges(_two_trials(pe, moa)) == []
    # but CI_PE and has_PE are the same class type
    ci_pe = {**pe, "rela": "CI_PE"}
    assert len(_same_class_edges(_two_trials(ci_pe, pe))) == 1


def test_same_class_requires_both_scores_above_half() -> None:
    assert _same_class_edges(_two_trials(_c("may_treat", 0.9), _c("may_treat", 0.5))) == []  # 0.50 is not above
    assert _same_class_edges(_two_trials(_c("may_treat", 0.4), _c("may_treat", 0.9))) == []
    assert len(_same_class_edges(_two_trials(_c("may_treat", 0.51), _c("may_treat", 0.51)))) == 1
    # low-score class nodes still exist with their weighted rxcui edge, they just aren't linked
    g = _two_trials(_c("may_treat", 0.4), _c("may_treat", 0.9))
    assert g.has_node("class_NCT00000001_D1_may_treat")


def test_same_class_requires_same_name_case_insensitive() -> None:
    assert _same_class_edges(_two_trials(_c("may_treat", 0.9), _c("may_treat", 0.9), nameB="Other")) == []
    assert len(_same_class_edges(_two_trials(_c("may_treat", 0.9), _c("may_treat", 0.9), nameB="dX"))) == 1


def test_condition_nodes_are_shared_but_interventions_and_rxcuis_are_not() -> None:
    ann = {n: _ivn([_c("may_treat", 0.9)]) for n in ("NCT00000001", "NCT00000002")}
    g = assemble_annotated_graph(
        list(ann), {}, [("NCT00000001", "Pain"), ("NCT00000002", "pain")], ann
    )
    types = {t: [n for n, d in g.nodes(data=True) if d["node_type"] == t] for t in ("condition", "intervention", "rxcui")}
    assert types["condition"] == ["cond_pain"]  # one shared node (case-insensitive)
    assert len(types["intervention"]) == 2 and len(types["rxcui"]) == 2
    edge_types = {d["edge_type"] for _, _, d in g.edges(data=True)}
    assert {"same_intervention", "same_rxcui"} <= edge_types and "same_condition" not in edge_types


def test_unmatched_trials_excluded_by_default() -> None:
    """Regression: trials recorded as {"interventions": []} must not enter the graph (or add condition nodes)."""
    ncts = ["NCT00000001", "NCT00000002", "NCT00000003"]
    ann = {"NCT00000001": _ivn([_c("may_treat", 1.0)]), "NCT00000002": {"interventions": []}, "NCT00000003": {"interventions": []}}
    conds = [(n, "Diabetes") for n in ncts]
    g = assemble_annotated_graph(ncts, {}, conds, ann)
    assert set(n for n, d in g.nodes(data=True) if d["node_type"] == "trial") == {"NCT00000001"}
    g = assemble_annotated_graph(ncts, {}, conds, ann, include_unannotated=True)
    assert len([1 for _, d in g.nodes(data=True) if d["node_type"] == "trial"]) == 3


def test_scan_annotated_ncts_counts_only_matched_trials(tmp_path: Path) -> None:
    from generate_graph import scan_annotated_ncts
    data = {"NCT00000001": {"interventions": []}, "NCT00000002": _ivn([_c("may_treat", 1.0)]),
            "NCT00000003": _ivn([_c("may_treat", 1.0)]), "NCT00000004": _ivn([_c("may_treat", 1.0)])}
    f = tmp_path / "a.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    assert scan_annotated_ncts(f) == ["NCT00000002", "NCT00000003", "NCT00000004"]
    assert scan_annotated_ncts(f, max_trials=2) == ["NCT00000002", "NCT00000003"]


def test_one_rxcui_node_per_intervention_even_when_a_trial_repeats_an_rxcui() -> None:
    """Regression: two interventions of one trial resolving to the same RxCUI used to share one rxcui node."""
    def iv(raw):
        return {"rawName": raw, "interventionType": "DRUG", "rxcui": "8375", "matchedName": "Placebo",
                "classes": [_c("may_treat", 1.0)]}

    ann = {
        "NCT00000001": {"interventions": [iv("Placebo"), iv("Placebo tablet"), iv("PLACEBO")]},
        "NCT00000002": {"interventions": [iv("Placebo")]},
    }
    g = assemble_annotated_graph(list(ann), {}, [], ann)
    count = lambda t: sum(1 for _, d in g.nodes(data=True) if d["node_type"] == t)
    assert count("intervention") == count("rxcui") == 4
    # each intervention still resolves to exactly one rxcui node
    for n, d in g.nodes(data=True):
        if d["node_type"] == "intervention":
            assert sum(1 for m in g.neighbors(n) if g.nodes[m]["node_type"] == "rxcui") == 1
