"""Constructs a tripartite NetworkX graph of clinical trials, drugs, and conditions."""

import argparse
import os
from pathlib import Path
import pickle
import random
import sys
from typing import Iterable, Mapping, Optional, Sequence
from datetime import datetime
import dotenv
import networkx as nx
import requests

# Ensure src directory is available in sys.path regardless of execution working directory
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extract import get_trial_conditions, get_trial_interventions, sample_trials
from logger import PipelineLogger
from rxnav import batch_resolve_rxnorm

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


def assemble_graph(
    ncts: Iterable[str],
    trial_drugs: Sequence[tuple[str, str, str]],
    trial_conditions: Sequence[tuple[str, str]],
    resolved_rxnorm: Mapping[str, Optional[dict[str, Optional[str]]]],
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
    export: bool = True,
) -> nx.Graph:
    """Extracts clinical trials, resolves drugs to RxNorm, and builds a NetworkX graph.

    If n is omitted (None), all matching trials are selected and processed.
    """
    dotenv.load_dotenv(".env")

    seed = random_seed if random_seed is not None else int(os.getenv("RANDOM_SEED"))

    data_dir_str = os.getenv("AACT_DATA_DIR")
    data_dir = Path(data_dir_str).expanduser().resolve()
    output_dir_str = os.getenv("GRAPH_OUTPUT_PATH")
    output_dir = Path(output_dir_str).expanduser().resolve()
    if output_dir.suffix:
        output_dir = output_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / f"{datetime.now().strftime("%Y%m%d%H%M%S")}.log"
    logger = PipelineLogger(log_path)
    rng = random.Random(seed)

    # 1. Select or sample trials
    if n is not None:
        logger.log_stage(f"Sampling n={n} trials (seed={seed})...")
    else:
        logger.log_stage("Scanning and selecting all matching trials...")

    studies_file = data_dir / "studies.txt"
    selected_ncts = sample_trials(n, study_types, statuses, studies_file, rng)

    if n is None:
        logger.log_stage(f"Selected all {len(selected_ncts)} eligible trials.")

    # 2. Extract interventions & resolve via RxNorm (single-level thread pool)
    logger.log_stage("Extracting interventions and resolving RxCUIs via RxNav API...")
    interventions_file = data_dir / "interventions.txt"
    trial_all_ints = get_trial_interventions(selected_ncts, interventions_file)

    # item[2] is intervention_type. From interventions.txt, there are 11 unique intervention types
    # BEHAVIORAL, BIOLOGICAL, COMBINATION_PRODUCT, DEVICE, DIAGNOSTIC_TEST, DIETARY_SUPPLEMENT, DRUG,
    # GENTIC, PROCEDURE, RADIATION, and OTHER
    trial_drugs = [item for item in trial_all_ints if not item[2] or item[2] in CANDIDATE_DRUG_TYPES]
    unique_drug_names = {item[1] for item in trial_drugs}

    with requests.Session() as session:
        resolved_rxnorm = batch_resolve_rxnorm(
            unique_drug_names, session=session
        )

    # 3. Extract conditions (MeSH with fallback)
    logger.log_stage("Extracting conditions (MeSH browse with raw condition fallback)...")
    browse_file = data_dir / "browse_conditions.txt"
    raw_cond_file = data_dir / "conditions.txt"
    trial_conditions, mesh_conditions, raw_conditions = get_trial_conditions(
        selected_ncts, browse_file, raw_cond_file
    )

    # 4. Assemble graph
    logger.log_stage("Assembling NetworkX graph...")
    graph = assemble_graph(selected_ncts, trial_drugs, trial_conditions, resolved_rxnorm)

    # 5. Comprehensive audit logging
    logger.log_trial_details(
        selected_ncts, trial_all_ints, mesh_conditions, raw_conditions, resolved_rxnorm
    )
    logger.log_summary(graph.number_of_nodes(), graph.number_of_edges())

    # 6. Export serialized graph if requested
    if export:
        pickle_path = output_dir / "aact_graph.pkl"
        with open(pickle_path, "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.log_stage(f"Saved graph pickle to: {pickle_path}")

    return graph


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
        "--no-export",
        action="store_false",
        dest="export",
        help="Skip saving graph to pickle file",
    )

    args = parser.parse_args()

    generate_graph(
        n=args.num_trials,
        study_types=tuple(args.study_types),
        statuses=tuple(args.statuses) if args.statuses else None,
        random_seed=args.seed,
        export=args.export,
    )
