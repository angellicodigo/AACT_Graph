"""Constructs a tripartite NetworkX graph of clinical trials, drugs, and conditions."""

import argparse
import os
from pathlib import Path
import pickle
import random
import sys
from typing import Any, Iterable, Mapping, Optional, Sequence
from datetime import datetime
from dotenv import load_dotenv, find_dotenv
from loguru import logger
import networkx as nx
import requests

from extract import get_trial_conditions, get_trial_interventions, sample_trials
from rxnav import resolve_single_drug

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


def configure_logging(to_log: bool, output_dir: Path) -> Optional[Path]:
    """Configures Loguru handlers based on to_log parameter.

    If to_log is False, all handlers are removed so no logs are emitted.
    If to_log is True, logs are written to both stderr and a timestamped file.
    """
    logger.remove()
    if not to_log:
        return None

    log_path = output_dir / f"{datetime.now().strftime('%Y%m%d%H%M%S')}.log"
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )
    logger.add(
        log_path,
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        encoding="utf-8",
    )
    return log_path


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
    session: requests.Session,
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

    resolutionByDrugName: dict[str, Optional[dict[str, Any]]] = {}
    total_trials = len(selected_ncts)

    for idx, nct in enumerate(selected_ncts, start=1):
        nct_drugs = drugsByNct.get(nct, [])
        nct_conditions = conditionsByNct.get(nct, [])

        for raw_name, _ in nct_drugs:
            if raw_name not in resolutionByDrugName:
                resolutionByDrugName[raw_name] = resolve_single_drug(
                    raw_name, session=session, maxEntries=max_entries
                )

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


def assemble_graph(
    ncts: Iterable[str],
    trial_drugs: Sequence[tuple[str, str, str]],
    trial_conditions: Sequence[tuple[str, str]],
    resolved_rxnorm: Mapping[str, Optional[dict[str, Any]]],
) -> nx.Graph:
    """Assembles a tripartite NetworkX graph connecting trials, drugs, and conditions."""
    graph = nx.Graph()

    # 1. Study nodes
    for nct in ncts:
        graph.add_node(nct, node_type="study", label=nct)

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
    toExport: bool = True,
    toLog: bool = False,
) -> nx.Graph:
    """Extracts clinical trials, resolves drugs to RxNorm, and builds a NetworkX graph.

    If n is omitted (None), all matching trials are selected and processed.
    If to_log (or toLog) is False (the default), all logging is suppressed.
    """
    if toLog is not None:
        to_log = toLog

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

    log_path = configure_logging(toLog, output_dir)
    rng = random.Random(seed)

    # 1. Select or sample trials
    logger.info(
        f"Sampling n={n} trials (seed={seed})..."
        if n is not None
        else "Scanning and selecting all matching trials..."
    )

    studies_file = data_dir / "studies.txt"
    selected_ncts = sample_trials(n, study_types, statuses, studies_file, rng)

    if n is None:
        logger.info(f"Selected all {len(selected_ncts)} eligible trials.")
    else:
        logger.info(f"Selected {len(selected_ncts)} sampled trials.")

    # 2. Extract interventions and conditions
    logger.info("Extracting candidate drug interventions...")
    interventions_file = data_dir / "interventions.txt"
    trial_all_ints = get_trial_interventions(selected_ncts, interventions_file)
    trial_drugs = [item for item in trial_all_ints if not item[2] or item[2] in CANDIDATE_DRUG_TYPES]

    logger.info("Extracting conditions (MeSH browse with raw condition fallback)...")
    browse_file = data_dir / "browse_conditions.txt"
    raw_cond_file = data_dir / "conditions.txt"
    trial_conditions, mesh_conditions, raw_conditions = get_trial_conditions(
        set(selected_ncts), browse_file, raw_cond_file
    )

    # 3. Resolve interventions via RxNorm and log trial details (max_entries=10)
    logger.info(f"Resolving RxCUIs via RxNav API and logging trial audits (max_entries={max_entries})...")
    with requests.Session() as session:
        resolved_rxnorm = resolve_and_log_trials(
            selected_ncts=selected_ncts,
            trial_drugs=trial_drugs,
            trial_conditions=trial_conditions,
            session=session,
            max_entries=max_entries,
        )

    # 4. Assemble graph
    logger.info("Assembling NetworkX graph...")
    graph = assemble_graph(selected_ncts, trial_drugs, trial_conditions, resolved_rxnorm)

    # 5. Summary logging
    logger.info(
        f"Graph Generation Summary: Total Nodes: {graph.number_of_nodes()} | Total Edges: {graph.number_of_edges()}"
    )

    # 6. Export serialized graph if requested
    if toExport:
        pickle_path = output_dir / "aact_graph.pkl"
        with open(pickle_path, "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Saved graph pickle to: {pickle_path}")

    return graph


def str_to_bool(val: str | bool) -> bool:
    """Parses flexible boolean strings (true/false, 1/0, yes/no) for CLI arguments."""
    if isinstance(val, bool):
        return val
    if val.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if val.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {val!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AACT RxNorm NetworkX graph.")
    parser.add_argument(
        "-n",
        "--num-trials",
        type=int,
        default=None,
        help="Number of trials to sample (defaults to all matching trials if omitted)",
    )
    parser.add_argument(
        "--study-types",
        nargs="+",
        default=["INTERVENTIONAL"],
        help="Allowed study types (default: INTERVENTIONAL)",
    )
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=["COMPLETED"],
        help="Allowed trial statuses (default: COMPLETED)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling (defaults to RANDOM_SEED in .env)",
    )
    parser.add_argument(
        "--max-entries",
        type=int,
        default=10,
        help="Maximum candidates per RxNav query (1-100, default: 10)",
    )
    parser.add_argument(
        "--no-export",
        action="store_false",
        dest="export",
        help="Skip saving graph to pickle file",
    )
    parser.add_argument(
        "--toLog",
        "--log",
        nargs="?",
        const=True,
        default=False,
        type=str_to_bool,
        dest="to_log",
        help="Enable pipeline logging (e.g. --toLog, --toLog True/False, default: False)",
    )

    args = parser.parse_args()

    generate_graph(
        n=args.num_trials,
        study_types=tuple(args.study_types),
        statuses=tuple(args.statuses) if args.statuses else None,
        random_seed=args.seed,
        max_entries=args.max_entries,
        toExport=args.export,
        toLog=args.to_log,
    )
