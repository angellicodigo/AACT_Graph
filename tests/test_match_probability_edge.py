"""The intervention -> rxcui edge is weighted by Jev's match probability."""

from __future__ import annotations

from pathlib import Path
import sys

import networkx as nx

REPO_ROOT = Path(__file__).resolve().parent.parent
for entry in (REPO_ROOT / "src", REPO_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from src import generate_graph as gg  # noqa: E402


def build(interventions):
    graph = nx.Graph()
    graph.add_node("NCT1", node_type="trial")
    gg.attach_intervention_hierarchy_for_trial(graph, "NCT1", interventions, {}, {}, {})
    return graph


def test_resolved_to_edge_is_weighted_by_match_probability():
    graph = build([{"rawName": "Metformin", "rxcui": "6809", "matchedName": "Metformin", "matchProbability": 0.83, "classes": []}])
    edge = graph.edges["int_NCT1_0", "rx_NCT1_0_6809"]
    assert edge["edge_type"] == "resolved_to"
    assert edge["weight"] == 0.83 and "score" not in edge


def test_exact_match_edge_has_weight_minus_one():
    graph = build([{"rawName": "Naltrexone", "rxcui": "7243", "matchedName": "Naltrexone", "matchProbability": -1.0, "classes": []}])
    edge = graph.edges["int_NCT1_0", "rx_NCT1_0_7243"]
    assert edge["weight"] == -1.0 and edge["label"] == "resolved_to (exact)"


def test_class_edge_has_weight_but_no_score():
    cls = {"classId": "D1", "className": "Diabetes", "classType": "DISEASE", "rela": "may_treat", "score": 0.7}
    graph = build([{"rawName": "Metformin", "rxcui": "6809", "matchedName": "Metformin", "matchProbability": 0.9, "classes": [cls]}])
    edge = graph.edges["rx_NCT1_0_6809", "class_NCT1_D1_may_treat"]
    assert edge["weight"] == 0.7 and "score" not in edge


def test_older_annotations_without_probability_still_load():
    graph = build([{"rawName": "Metformin", "rxcui": "6809", "matchedName": "Metformin", "classes": []}])
    edge = graph.edges["int_NCT1_0", "rx_NCT1_0_6809"]
    assert edge["edge_type"] == "resolved_to"
    assert "weight" not in edge


def test_invalid_probability_is_ignored():
    for bad in ("abc", None, float("nan"), 1.5, -0.1):
        assert gg.parse_match_probability(bad) is None
    assert gg.parse_match_probability("0.25") == 0.25
