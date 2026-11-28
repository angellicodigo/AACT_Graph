import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import pandas as pd
    from pathlib import Path
    import networkx as nx
    from collections.abc import Sized
    from collections import Counter, defaultdict
    import numpy as np
    from dotenv import find_dotenv, load_dotenv
    import marimo as mo

    load_dotenv(find_dotenv(usecwd=True))
    return Counter, Path, defaultdict, mo, np, nx, os, pd


@app.cell
def _(Path, os, pd):
    BASE_NAME = "aact_annotated_graph"

    repo_root = Path(__file__).resolve().parent.parent
    out = os.getenv("GRAPH_OUTPUT_PATH", "").strip()
    data_path = repo_root / out
    if not data_path.is_absolute():
        data_path = _repo_root / data_path

    nodes_parquet = data_path / f"{BASE_NAME}_nodes.parquet"
    edges_parquet = data_path / f"{BASE_NAME}_edges.parquet"

    df_nodes = pd.read_parquet(nodes_parquet)
    df_edges = pd.read_parquet(edges_parquet)
    return df_edges, df_nodes


@app.cell
def _(df_edges, df_nodes, np, nx, pd):
    def is_valid_value(value: object) -> bool:
        """Check if an attribute value is present and non-null."""
        if value is None:
            return False
        # If it's an array or list, check non-emptiness without scalar truth check
        if isinstance(value, (list, tuple, set, np.ndarray)):
            return len(value) > 0
        # For scalars (float, str, int, etc.), use pd.notna
        try:
            return bool(pd.notna(value))
        except (ValueError, TypeError):
            return True


    def build_graph(df_nodes: pd.DataFrame, df_edges: pd.DataFrame) -> nx.Graph:
        """Build an attributed NetworkX graph from node and edge DataFrames."""
        # 1. Initialize graph and load edges with all attribute columns
        graph = nx.from_pandas_edgelist(
            df_edges,
            source="source",
            target="target",
            edge_attr=[c for c in df_edges.columns if c not in ("source", "target")],
        )

        # 2. Extract and filter node attributes safely
        node_records = df_nodes.set_index("node_id").to_dict(orient="index")
        clean_node_attrs = {
            nid: {k: v for k, v in attrs.items() if is_valid_value(v)}
            for nid, attrs in node_records.items()
        }
        nx.set_node_attributes(graph, clean_node_attrs)

        return graph

    graph = build_graph(df_nodes, df_edges)
    return (graph,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Descriptive Statistics
    """)


@app.cell
def _(Counter, defaultdict, graph, np, nx):
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()

    degrees = dict(graph.degree())
    degree_values = list(degrees.values())
    max_deg_node, max_deg_val = max(degrees.items(), key=lambda item: item[1])
    min_deg_node, min_deg_val = min(degrees.items(), key=lambda item: item[1])
    avg_degree = float(np.mean(degree_values))
    median_degree = float(np.median(degree_values))

    # 2. Connectivity & components
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    num_components = len(components)
    giant_comp_size = len(components[0]) if components else 0
    giant_comp_pct = (giant_comp_size / num_nodes) * 100
    num_isolates = sum(1 for d in degree_values if d == 0)

    # 3. Density
    density = nx.density(graph)

    # 4. Node type breakdown
    node_type_counts = Counter(
        data.get("node_type", "unspecified")
        for _, data in graph.nodes(data=True)
    )

    # 5. Trial-to-trial connectivity analysis
    trial_nodes = [
        n for n, d in graph.nodes(data=True)
        if d.get("node_type") == "trial"
    ]
    trial_set = set(trial_nodes)
    total_trials = len(trial_nodes)

    # Direct trial <-> trial edges
    direct_trial_edges = sum(
        1 for u, v in graph.edges()
        if u in trial_set and v in trial_set
    )

    # Indirect trial connectivity: trials that share at least one entity (condition/intervention/etc.)
    trials_with_shared_entity = set()
    for t in trial_nodes:
        has_shared = False
        for nbr in graph.neighbors(t):
            # Look at entity neighbors and see if another trial is attached to them
            if any(other != t and other in trial_set for other in graph.neighbors(nbr)):
                has_shared = True
                break
        if has_shared:
            trials_with_shared_entity.add(t)

    # Trials reachable from other trials within the same connected component
    trials_in_multi_trial_comp = 0
    for comp in components:
        comp_trials = sum(1 for n in comp if n in trial_set)
        if comp_trials > 1:
            trials_in_multi_trial_comp += comp_trials

    # 6. Trial connectivity to class types: DISEASE, MOA, PE
    # Traverses: trial -> intervention (handles multiple per trial) -> rxcui -> rxcui_class
    target_classes = {"DISEASE", "MOA", "PE"}
    trials_by_class = defaultdict(set)

    for t in trial_nodes:
        for nbr in graph.neighbors(t):
            if graph.nodes[nbr].get("node_type") == "intervention":
                for rx in graph.neighbors(nbr):
                    if graph.nodes[rx].get("node_type") == "rxcui":
                        for cls_node in graph.neighbors(rx):
                            cls_data = graph.nodes[cls_node]
                            if cls_data.get("node_type") == "rxcui_class":
                                ct = str(cls_data.get("class_type", "")).upper()
                                if ct in target_classes:
                                    trials_by_class[ct].add(t)

    # Metadata for the highest degree node
    max_node_attrs = graph.nodes[max_deg_node]
    max_node_label = (
        max_node_attrs.get("label")
        or max_node_attrs.get("name")
        or str(max_deg_node)
    )
    max_node_type = max_node_attrs.get("node_type", "unspecified")

    # Display results
    print("=" * 65)
    print("GRAPH DESCRIPTIVE STATISTICS")
    print("=" * 65)
    print(f"Total Nodes:                      {num_nodes:,}")
    print(f"Total Edges:                      {num_edges:,}")
    print(f"Graph Density:                    {density:.6e}")
    print("-" * 65)
    print("DEGREE METRICS")
    print(f"  Average Degree:                 {avg_degree:.2f}")
    print(f"  Median Degree:                  {median_degree:.1f}")
    print(f"  Max Degree Node:                {max_deg_node}")
    print(f"    - Label / Name:               {max_node_label}")
    print(f"    - Entity Type:                {max_node_type}")
    print(f"    - Degree Value:               {max_deg_val:,}")
    print(f"  Min Degree Node:                {min_deg_node} (degree={min_deg_val})")
    print(f"  Isolated Nodes (deg=0):         {num_isolates:,}")
    print("-" * 65)
    print("CONNECTIVITY & COMPONENTS")
    print(f"  Connected Components:           {num_components:,}")
    print(f"  Giant Component Size:           {giant_comp_size:,} nodes ({giant_comp_pct:.2f}% of graph)")
    print("-" * 65)
    print("TRIAL CONNECTIVITY")
    print(f"  Total Trial Nodes:              {total_trials:,}")
    print(f"  Direct Trial-Trial Edges:       {direct_trial_edges:,}")
    print(f"  Trials Co-connected via Entity: {len(trials_with_shared_entity):,} "
          f"({(len(trials_with_shared_entity) / max(total_trials, 1)) * 100:.2f}%)")
    print(f"  Trials in Multi-Trial Island:   {trials_in_multi_trial_comp:,} "
          f"({(trials_in_multi_trial_comp / max(total_trials, 1)) * 100:.2f}%)")
    print("-" * 65)
    print("TRIALS CONNECTED TO CLASS TYPES (DISEASE, MOA, PE)")
    for cls_name in sorted(target_classes):
        linked_count = len(trials_by_class[cls_name])
        pct = (linked_count / max(total_trials, 1)) * 100
        print(f"  - {cls_name:<15} {linked_count:>10,} trials ({pct:>5.1f}%)")
    print("-" * 65)
    print("NODE TYPE POPULATION")
    for ntype, count in node_type_counts.most_common():
        pct = (count / num_nodes) * 100
        print(f"  - {ntype:<22} {count:>10,} ({pct:>5.1f}%)")
    print("=" * 65)


@app.cell
def _(graph):
    int_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "intervention"]
    rxcui_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "rxcui"]

    # 1. How many RxCUIs does each intervention connect to?
    rx_per_int = [
        sum(1 for nbr in graph.neighbors(i) if graph.nodes[nbr].get("node_type") == "rxcui")
        for i in int_nodes
    ]
    unmapped_ints = sum(1 for c in rx_per_int if c == 0)
    single_match_ints = sum(1 for c in rx_per_int if c == 1)
    multi_match_ints = sum(1 for c in rx_per_int if c > 1)

    # 2. How many interventions collapse into each RxCUI?
    ints_per_rx = [
        sum(1 for nbr in graph.neighbors(rx) if graph.nodes[nbr].get("node_type") == "intervention")
        for rx in rxcui_nodes
    ]
    shared_rx = sum(1 for c in ints_per_rx if c > 1)

    print("=" * 60)
    print("INTERVENTION vs. RXCUI AUDIT")
    print("=" * 60)
    print(f"Total Intervention nodes:       {len(int_nodes):,}")
    print(f"Total RxCUI nodes:              {len(rxcui_nodes):,}")
    print("-" * 60)
    print(f"Interventions with 0 RxCUIs:    {unmapped_ints:,}  (unmapped in annotations.json)")
    print(f"Interventions with 1 RxCUI:     {single_match_ints:,}")
    print(f"Interventions with >1 RxCUIs:   {multi_match_ints:,}   (combination drugs)")
    print("-" * 60)
    print(f"RxCUIs linked to >1 term:       {shared_rx:,}   (multiple text variants merged)")
    print("=" * 60)


if __name__ == "__main__":
    app.run()
