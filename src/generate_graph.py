"""Constructs a tripartite NetworkX graph of clinical trials, drugs, and conditions."""

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from loguru import logger
import networkx as nx
import pandas as pd
try:
    from read_aact import sample_trials
    from clinical_trial import (
        extract_clinical_info,
        get_trial_conditions,
        get_trial_interventions,
    )
    from rxnav import getApproximateMatch
except ModuleNotFoundError:
    from src.read_aact import sample_trials
    from src.clinical_trial import (
        extract_clinical_info,
        get_trial_conditions,
        get_trial_interventions,
    )
    from src.rxnav import getApproximateMatch

# TODO: Figure out what to do with COMBINATION_PRODUCT
CANDIDATE_DRUG_TYPES = frozenset(
    {
        "DRUG", 
        "BIOLOGICAL", 
        "DIETARY SUPPLEMENT", 
        "GENETIC", 
        "OTHER"
    }
)


def export_graph_to_parquet(graph: nx.Graph, output_dir: Path, base_name: str = "aact_annotated_graph") -> Tuple[Path, Path]:
    """Serializes NetworkX graph nodes and edges into fast columnar Parquet tables."""
    nodes_path = output_dir / f"{base_name}_nodes.parquet"
    edges_path = output_dir / f"{base_name}_edges.parquet"

    node_records = []
    for node, data in graph.nodes(data=True):
        record = {"node_id": str(node)}
        record.update(data)
        node_records.append(record)

    edge_records = []
    for u, v, data in graph.edges(data=True):
        record = {"source": str(u), "target": str(v)}
        record.update(data)
        edge_records.append(record)

    pd.DataFrame(node_records).to_parquet(nodes_path, index=False)
    pd.DataFrame(edge_records).to_parquet(edges_path, index=False)
    return nodes_path, edges_path


def load_graph_from_parquet(nodes_path: Path, edges_path: Path) -> nx.Graph:
    """Reconstructs NetworkX graph directly from nodes and edges Parquet tables."""
    df_nodes = pd.read_parquet(nodes_path)
    df_edges = pd.read_parquet(edges_path)

    graph = nx.Graph()
    for row in df_nodes.to_dict(orient="records"):
        node_id = row.pop("node_id")
        # filter out nan attributes
        clean_attrs = {k: v for k, v in row.items() if pd.notna(v)}
        graph.add_node(node_id, **clean_attrs)

    for row in df_edges.to_dict(orient="records"):
        source = row.pop("source")
        target = row.pop("target")
        clean_attrs = {k: v for k, v in row.items() if pd.notna(v)}
        graph.add_edge(source, target, **clean_attrs)

    return graph


def configure_logging(to_log: bool, output_dir: Path) -> None:
    """Configures Loguru handlers based on to_log parameter.

    If to_log is False, all handlers are removed so no logs are emitted.
    If to_log is True, logs are written exclusively to a timestamped file without printing to console.
    """
    logger.remove()
    if not to_log:
        return None

    log_path = output_dir / f"{datetime.now().strftime('%Y%m%d%H%M%S')}.log"
    logger.add(
        log_path,
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        encoding="utf-8",
    )


def format_candidate_summary(candidate: Mapping[str, Any]) -> str:
    """Formats a single candidate entry from approximateMatch."""
    rxcui = candidate.get("rxcui") or "NO_RXCUI"
    name = candidate.get("name") or "<unspecified>"
    score = candidate.get("score")
    rank = candidate.get("rank")
    return f"RxCUI:{rxcui} ('{name}', score={score}, rank={rank})"


def format_drug_resolution(
    raw_name: str,
    itype: str,
    match_data: Optional[Mapping[str, Any]],
) -> list[str]:
    """Formats drug intervention resolution and all approximateMatch candidates."""
    type_prefix = f"[{itype}] " if itype else ""
    if not match_data or not match_data.get("rxcui"):
        return [f"    - {type_prefix}{raw_name} -> [NO RXCUI MATCH]"]

    candidates: Sequence[Mapping[str, Any]] = match_data.get("candidates") or []
    top_summary = format_candidate_summary(match_data)
    lines = [f"    - {type_prefix}{raw_name} -> Selected: {top_summary}"]

    if candidates:
        lines.append(f"      approximateMatch candidate(s) ({len(candidates)}):")
        for idx, cand in enumerate(candidates, start=1):
            cand_summary = format_candidate_summary(cand)
            source = cand.get("source")
            source_suffix = f" [source={source}]" if source else ""
            lines.append(f"        #{idx}: {cand_summary}{source_suffix}")

    return lines


def format_trial_audit_log(
    nct: str,
    trial_index: int,
    total_trials: int,
    conditions: Sequence[str],
    drugs: Sequence[tuple[str, str]],
    resolutionByDrugName: Mapping[str, Optional[Mapping[str, Any]]],
) -> str:
    """Constructs a unified, multi-line audit string for a single trial."""
    header = f"[{trial_index}/{total_trials}] Trial {nct}:"

    if conditions:
        condition_lines = [f"  Conditions ({len(conditions)}):"] + [f"    - {cond}" for cond in conditions]
    else:
        condition_lines = ["  Conditions (0): [NO CONDITIONS FOUND]"]

    if drugs:
        drug_lines = [f"  Interventions ({len(drugs)}):"]
        for raw_name, itype in drugs:
            match_data = resolutionByDrugName.get(raw_name)
            drug_lines.extend(format_drug_resolution(raw_name, itype, match_data))
    else:
        drug_lines = ["  Interventions (0): [NO CANDIDATE DRUG INTERVENTIONS]"]

    return "\n".join([header] + condition_lines + drug_lines)


def resolve_and_log_trials(
    selected_ncts: Sequence[str],
    trial_drugs: Sequence[tuple[str, str, str]],
    trial_conditions: Sequence[tuple[str, str]],
    max_entries: int = 10,
) -> dict[str, Optional[dict[str, Any]]]:
    """Resolves interventions to RxCUIs per trial, logging each trial's full audit (conditions + interventions + approximateMatch results)."""
    drugsByNct: dict[str, list[tuple[str, str]]] = {}
    for nct, raw_name, itype in trial_drugs:
        drugsByNct.setdefault(nct, []).append((raw_name, itype))

    conditionsByNct: dict[str, list[str]] = {}
    for nct, cond_name in trial_conditions:
        cond_list = conditionsByNct.setdefault(nct, [])
        if cond_name not in cond_list:
            cond_list.append(cond_name)

    all_drug_names = [raw_name for _, raw_name, _ in trial_drugs]
    resolutionByDrugName = getApproximateMatch(all_drug_names, maxEntries=max_entries)

    total_trials = len(selected_ncts)
    for idx, nct in enumerate(selected_ncts, start=1):
        nct_drugs = drugsByNct.get(nct, [])
        nct_conditions = conditionsByNct.get(nct, [])

        audit_message = format_trial_audit_log(
            nct=nct,
            trial_index=idx,
            total_trials=total_trials,
            conditions=nct_conditions,
            drugs=nct_drugs,
            resolutionByDrugName=resolutionByDrugName,
        )
        logger.info(audit_message)

    return resolutionByDrugName


def add_cross_trial_equivalence_edges(
    graph: nx.Graph,
    nodesByKey: Mapping[str, Sequence[str]],
    edgeType: str,
) -> None:
    """Connects pairs of trial-scoped nodes across distinct trials that share the same concept."""
    for key, nodes in nodesByKey.items():
        uniqueNodes = list(dict.fromkeys(nodes))
        if len(uniqueNodes) < 2:
            continue
        for i in range(len(uniqueNodes)):
            for j in range(i + 1, len(uniqueNodes)):
                graph.add_edge(
                    uniqueNodes[i],
                    uniqueNodes[j],
                    edge_type=edgeType,
                    label=edgeType,
                )


def assemble_annotated_graph(
    targetNcts: Sequence[str],
    trialRecordsByNct: Mapping[str, Mapping[str, Any]],
    trialConditions: Sequence[tuple[str, str]],
    annotationsByNct: Mapping[str, Mapping[str, Any]],
) -> nx.Graph:
    """Assembles an undirected trial-scoped NetworkX graph with Jev-scored RxClasses and cross-trial equivalence edges."""
    graph = nx.Graph()

    condNodesByKey: dict[str, list[str]] = {}
    intNodesByKey: dict[str, list[str]] = {}
    rxNodesByKey: dict[str, list[str]] = {}
    classNodesByKey: dict[str, list[str]] = {}

    # 1. Trial nodes hydrated with clinical info
    for nct in targetNcts:
        trialInfo = dict(trialRecordsByNct.get(nct, {}))
        graph.add_node(nct, node_type="trial", label=nct, **trialInfo)

    # 2. Condition nodes (scoped per trial) and edges
    for nct, condName in trialConditions:
        if nct not in annotationsByNct:
            continue
        cleanCond = condName.strip()
        condKey = cleanCond.lower()
        nodeId = f"cond_{nct}_{condKey}"
        if not graph.has_node(nodeId):
            graph.add_node(
                nodeId,
                node_type="condition",
                label=cleanCond,
                condition=cleanCond,
                nct_id=nct,
            )
        graph.add_edge(nct, nodeId, edge_type="has_condition", label="has_condition")
        condNodesByKey.setdefault(condKey, []).append(nodeId)

    # 3. Interventions, RxCUIs, and weighted RxClass edges
    for nct in targetNcts:
        annotationData = annotationsByNct.get(nct, {})
        interventions = annotationData.get("interventions", [])

        for idx, item in enumerate(interventions):
            rawName = item.get("rawName") or ""
            itype = item.get("interventionType") or ""
            rxcui = str(item.get("rxcui") or "").strip()
            matchedName = item.get("matchedName") or rawName
            classes = item.get("classes", [])

            # Scoped intervention node
            intNodeId = f"int_{nct}_{idx}"
            graph.add_node(
                intNodeId,
                node_type="intervention",
                label=rawName,
                raw_name=rawName,
                intervention_type=itype,
                nct_id=nct,
            )
            graph.add_edge(nct, intNodeId, edge_type="has_intervention", label="has_intervention")
            intNodesByKey.setdefault(rawName.strip().lower(), []).append(intNodeId)

            if not rxcui:
                continue

            # Scoped RxCUI node
            rxNodeId = f"rx_{nct}_{rxcui}"
            if not graph.has_node(rxNodeId):
                graph.add_node(
                    rxNodeId,
                    node_type="rxcui",
                    label=matchedName,
                    rxcui=rxcui,
                    name=matchedName,
                    nct_id=nct,
                )
            graph.add_edge(intNodeId, rxNodeId, edge_type="resolved_to", label="resolved_to")
            rxNodesByKey.setdefault(rxcui, []).append(rxNodeId)

            # Scoped RxClass nodes and weighted edges
            for cls in classes:
                classId = str(cls.get("classId") or "").strip()
                className = str(cls.get("className") or "").strip()
                classType = str(cls.get("classType") or "").strip().upper()
                rela = str(cls.get("rela") or "").strip()
                score = float(cls.get("score") or 0.0)

                if not classId:
                    continue

                classNodeId = f"class_{nct}_{classId}"
                if not graph.has_node(classNodeId):
                    graph.add_node(
                        classNodeId,
                        node_type="rxcui_class",
                        label=className,
                        class_id=classId,
                        class_name=className,
                        class_type=classType,
                        nct_id=nct,
                    )
                classNodesByKey.setdefault(classId, []).append(classNodeId)

                graph.add_edge(
                    rxNodeId,
                    classNodeId,
                    weight=score,
                    edge_type=rela,
                    rela=rela,
                    score=score,
                    label=f"{rela} ({score:.2f})",
                    class_type=classType,
                )

    # 4. Cross-trial equivalence edges (connecting unmerged instances)
    add_cross_trial_equivalence_edges(graph, condNodesByKey, "same_condition")
    add_cross_trial_equivalence_edges(graph, intNodesByKey, "same_intervention")
    add_cross_trial_equivalence_edges(graph, rxNodesByKey, "same_rxcui")
    add_cross_trial_equivalence_edges(graph, classNodesByKey, "same_class")

    return graph


def assemble_graph(
    ncts: Iterable[str],
    trial_drugs: Sequence[tuple[str, str, str]],
    trial_conditions: Sequence[tuple[str, str]],
    resolved_rxnorm: Mapping[str, Optional[dict[str, Any]]],
    trial_records: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> nx.Graph:
    """Assembles a tripartite NetworkX graph connecting trials, drugs, and conditions."""
    graph = nx.Graph()

    # 1. Trial nodes
    for nct in ncts:
        trialInfo = dict(trial_records.get(nct, {})) if trial_records else {}
        graph.add_node(nct, node_type="trial", label=nct, **trialInfo)

    # 2. RxCUI Drug nodes and edges
    for nct, raw_name, _ in trial_drugs:
        match_data = resolved_rxnorm.get(raw_name)
        if match_data and match_data.get("rxcui"):
            rxcui = match_data["rxcui"]
            node_id = f"rx_{rxcui}"
            if not graph.has_node(node_id):
                graph.add_node(
                    node_id,
                    node_type="rxcui",
                    label=match_data.get("name") or raw_name,
                    rxcui=rxcui,
                    rxaui=match_data.get("rxaui"),
                    score=match_data.get("score"),
                    rank=match_data.get("rank"),
                    name=match_data.get("name"),
                    source=match_data.get("source"),
                )
            graph.add_edge(nct, node_id)

    # 3. MeSH Condition nodes and edges
    for nct, cond_name in trial_conditions:
        node_id = f"cond_{cond_name.lower()}"
        if not graph.has_node(node_id):
            graph.add_node(node_id, node_type="condition", label=cond_name)
        graph.add_edge(nct, node_id)

    return graph


def generate_graph(
    n: Optional[int] = None,
    study_types: tuple[str, ...] = ("INTERVENTIONAL",),
    statuses: Optional[tuple[str, ...]] = ("COMPLETED",),
    random_seed: Optional[int] = None,
    max_entries: int = 10,
    toExport: bool = False,
    toLog: bool = False,
    hasResults: bool = False,
    annotations_path: Optional[Path | str] = None,
) -> nx.Graph:
    """Extracts clinical trials, resolves drugs to RxNorm, and builds a NetworkX graph.

    If annotations_path is specified, builds an undirected trial-scoped graph with Jev-scored
    RxClasses (DISEASE, MoA, PE) and cross-trial equivalence edges (same_condition, same_intervention,
    same_rxcui, same_class).
    If annotations_path is omitted, builds the tripartite trial-drug-condition graph.
    """
    load_dotenv(find_dotenv())

    seed = random_seed if random_seed is not None else int(os.getenv("RANDOM_SEED", 42))
    data_dir_env = os.getenv("AACT_DATA_DIR", "").strip()
    if data_dir_env and Path(data_dir_env).expanduser().resolve().is_dir():
        data_dir = Path(data_dir_env).expanduser().resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent
        candidate_dirs = [d for d in (repo_root / "data" / "raw").iterdir() if d.is_dir() and (d / "studies.txt").is_file()] if (repo_root / "data" / "raw").is_dir() else []
        if candidate_dirs:
            data_dir = candidate_dirs[0]
        else:
            data_dir = repo_root / "data" / "raw" / "20261024_export_ctgov"

    output_dir_env = os.getenv("GRAPH_OUTPUT_PATH", "").strip()
    if output_dir_env:
        output_dir = Path(output_dir_env).expanduser().resolve()
    else:
        output_dir = (Path(__file__).resolve().parent.parent / "data" / "processed").resolve()
    if output_dir.suffix:
        output_dir = output_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_logging(toLog, output_dir)
    rng = random.Random(seed)

    browse_file = data_dir / "browse_conditions.txt"
    raw_cond_file = data_dir / "conditions.txt"

    # Branch A: Build from Jev annotations.json
    if annotations_path:
        ann_path = Path(annotations_path).expanduser().resolve()
        if not ann_path.is_file():
            raise FileNotFoundError(f"Annotations file not found: {ann_path}")

        logger.info(f"Loading annotations from: {ann_path}")
        with open(ann_path, "r", encoding="utf-8") as f:
            annotationsByNct = json.load(f)

        target_ncts = list(annotationsByNct.keys())
        if n is not None:
            target_ncts = target_ncts[:n]
        logger.info(f"Building annotated graph for {len(target_ncts)} trials...")

        # Hydrate trial records
        trial_records = extract_clinical_info(target_ncts, data_dir)

        # Extract conditions for target trials
        trial_conditions, _, _ = get_trial_conditions(
            set(target_ncts), browse_file, raw_cond_file
        )

        logger.info("Assembling annotated trial-scoped NetworkX graph...")
        graph = assemble_annotated_graph(
            targetNcts=target_ncts,
            trialRecordsByNct=trial_records,
            trialConditions=trial_conditions,
            annotationsByNct=annotationsByNct,
        )

        logger.info(
            f"Annotated Graph Summary: Total Nodes: {graph.number_of_nodes()} | Total Edges: {graph.number_of_edges()}"
        )

        if toExport:
            nodes_p, edges_p = export_graph_to_parquet(graph, output_dir, "aact_annotated_graph")
            logger.info(f"Saved annotated graph Parquet tables to: {nodes_p} and {edges_p}")

        return graph

    # Branch B: Standard unannotated graph generation
    logger.info(
        f"Sampling n={n} trials (seed={seed}, hasResults={hasResults})..."
        if n is not None
        else f"Scanning and selecting all matching trials (hasResults={hasResults})..."
    )

    studies_file = data_dir / "studies.txt"
    selected_ncts = sample_trials(
        n=n,
        study_types=study_types,
        statuses=statuses,
        studies_file=studies_file,
        rng=rng,
        has_results=hasResults,
    )

    if n is None:
        logger.info(f"Selected all {len(selected_ncts)} eligible trials.")
    else:
        logger.info(f"Selected {len(selected_ncts)} sampled trials.")

    # Hydrate trial clinical info for trial nodes
    trial_records = extract_clinical_info(selected_ncts, data_dir)

    logger.info("Extracting candidate drug interventions...")
    interventions_file = data_dir / "interventions.txt"
    trial_all_ints = get_trial_interventions(selected_ncts, interventions_file)
    trial_drugs = [item for item in trial_all_ints if not item[2] or item[2] in CANDIDATE_DRUG_TYPES]

    logger.info("Extracting conditions (MeSH browse with raw condition fallback)...")
    trial_conditions, mesh_conditions, raw_conditions = get_trial_conditions(
        set(selected_ncts), browse_file, raw_cond_file
    )

    logger.info(f"Resolving RxCUIs via RxNav API and logging trial audits (max_entries={max_entries})...")
    resolved_rxnorm = resolve_and_log_trials(
        selected_ncts=selected_ncts,
        trial_drugs=trial_drugs,
        trial_conditions=trial_conditions,
        max_entries=max_entries,
    )

    logger.info("Assembling NetworkX graph...")
    graph = assemble_graph(selected_ncts, trial_drugs, trial_conditions, resolved_rxnorm, trial_records=trial_records)

    logger.info(
        f"Graph Generation Summary: Total Nodes: {graph.number_of_nodes()} | Total Edges: {graph.number_of_edges()}"
    )

    if toExport:
        nodes_p, edges_p = export_graph_to_parquet(graph, output_dir, "aact_graph")
        logger.info(f"Saved graph Parquet tables to: {nodes_p} and {edges_p}")

    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AACT RxNorm NetworkX graph.")
    parser.add_argument(
        "-n",
        type=int,
        default=None,
        dest="num_trials",
        help="Number of trials to sample (defaults to all matching trials if omitted)",
    )
    parser.add_argument(
        "--study_types",
        nargs="+",
        default=["INTERVENTIONAL"],
        dest="study_types",
        help="Allowed study types (default: INTERVENTIONAL)",
    )
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=["COMPLETED"],
        dest="statuses",
        help="Allowed trial statuses (default: COMPLETED)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        dest="seed",
        help="Random seed for sampling (defaults to RANDOM_SEED in .env)",
    )
    parser.add_argument(
        "--max_entries",
        type=int,
        default=10,
        dest="max_entries",
        help="Maximum candidates per RxNav query (1-100, default: 10)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        dest="export",
        help="Save the graph as Parquet tables (nodes and edges)",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        dest="log",
        help="Enable pipeline logging (default: disabled)",
    )
    parser.add_argument(
        "--has_results",
        action="store_true",
        dest="has_results",
        help="Restrict to trials that have posted summary results",
    )
    parser.add_argument(
        "--annotations",
        type=str,
        default=None,
        dest="annotations_path",
        help="Path to annotations.json to build the trial-scoped annotated graph",
    )

    args = parser.parse_args()

    generate_graph(
        n=args.num_trials,
        study_types=tuple(args.study_types),
        statuses=tuple(args.statuses) if args.statuses else None,
        random_seed=args.seed,
        max_entries=args.max_entries,
        toExport=args.export,
        toLog=args.log,
        hasResults=args.has_results,
        annotations_path=args.annotations_path,
    )
