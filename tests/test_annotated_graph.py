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
from generate_graph import assemble_annotated_graph, generate_graph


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
    rx1 = "rx_NCT00000001_6809"
    rx2 = "rx_NCT00000002_6809"
    assert graph.has_node(rx1)
    assert graph.has_node(rx2)
    assert graph.nodes[rx1]["node_type"] == "rxcui"
    assert graph.has_edge("int_NCT00000001_0", rx1)

    # 4. Verify weighted rxcui -> class edges
    class1_dm = "class_NCT00000001_D003924"
    assert graph.has_node(class1_dm)
    assert graph.nodes[class1_dm]["node_type"] == "rxcui_class"
    assert graph.has_edge(rx1, class1_dm)

    edgeData1 = graph.edges[rx1, class1_dm]
    assert edgeData1["weight"] == 0.8
    assert edgeData1["rela"] == "may_treat"
    assert edgeData1["edge_type"] == "may_treat"
    assert "may_treat (0.80)" in edgeData1["label"]

    class2_acid = "class_NCT00000002_D000138"
    assert graph.has_node(class2_acid)
    edgeData2 = graph.edges[rx2, class2_acid]
    assert edgeData2["weight"] == 0.3
    assert edgeData2["rela"] == "ci_with"

    # 5. Verify cross-trial equivalence edges
    # Same Condition
    cond1 = "cond_NCT00000001_diabetes mellitus, type 2"
    cond2 = "cond_NCT00000002_diabetes mellitus, type 2"
    assert graph.has_edge(cond1, cond2)
    assert graph.edges[cond1, cond2]["edge_type"] == "same_condition"

    # Same Intervention
    assert graph.has_edge("int_NCT00000001_0", "int_NCT00000002_0")
    assert graph.edges["int_NCT00000001_0", "int_NCT00000002_0"]["edge_type"] == "same_intervention"

    # Same RxCUI
    assert graph.has_edge(rx1, rx2)
    assert graph.edges[rx1, rx2]["edge_type"] == "same_rxcui"

    # Same RxClass
    class2_dm = "class_NCT00000002_D003924"
    assert graph.has_edge(class1_dm, class2_dm)
    assert graph.edges[class1_dm, class2_dm]["edge_type"] == "same_class"


def test_generate_graph_from_annotations_file(tmp_path: Path) -> None:
    """Tests end-to-end generate_graph loading from annotations.json."""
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

    graph = generate_graph(annotations_path=annFile)
    assert graph.number_of_nodes() >= 3
    assert graph.has_node("NCT00000001")
    assert graph.nodes["NCT00000001"]["node_type"] == "trial"
