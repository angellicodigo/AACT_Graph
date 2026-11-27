import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from dotenv import find_dotenv, load_dotenv
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    load_dotenv(find_dotenv(usecwd=True))
    return (
        Path,
        connected_components,
        coo_matrix,
        mo,
        np,
        os,
        pd,
        plt,
        pq,
    )


@app.cell
def _(Path, os, pd, pq):
    # Parquet pair written by generate_graph.py: "<BASE_NAME>_nodes.parquet" / "<BASE_NAME>_edges.parquet"
    #   annotated graph (--annotations): aact_annotated_graph    plain tripartite graph: aact_graph
    BASE_NAME = "aact_annotated_graph"

    _repo_root = Path(__file__).resolve().parent.parent
    _out = os.getenv("GRAPH_OUTPUT_PATH", "").strip()
    data_path = Path(_out).expanduser() if _out else Path("data/processed")
    if not data_path.is_absolute():
        data_path = _repo_root / data_path

    nodes_parquet = data_path / f"{BASE_NAME}_nodes.parquet"
    edges_parquet = data_path / f"{BASE_NAME}_edges.parquet"

    # Trial nodes carry large nested clinical records; load only the flat columns the analysis needs.
    _node_cols = [
        "node_id", "node_type", "label", "nct_id", "rxcui", "name", "raw_name",
        "intervention_type", "class_id", "class_name", "class_type", "rela",
    ]
    _available = set(pq.read_schema(nodes_parquet).names)
    df_nodes = pd.read_parquet(nodes_parquet, columns=[c for c in _node_cols if c in _available])
    df_edges = pd.read_parquet(edges_parquet)

    for _col in ("edge_type", "class_type", "rela", "score", "weight"):
        if _col not in df_edges.columns:
            df_edges[_col] = pd.NA

    pd.DataFrame(
        [
            {"file": nodes_parquet.name, "rows": len(df_nodes), "columns": ", ".join(df_nodes.columns)},
            {"file": edges_parquet.name, "rows": len(df_edges), "columns": ", ".join(df_edges.columns)},
        ]
    )
    return BASE_NAME, data_path, df_edges, df_nodes, edges_parquet, nodes_parquet


@app.cell
def _(df_edges, df_nodes, pd):
    # Tag every edge endpoint with its node type; check referential integrity
    node_type_of = df_nodes.drop_duplicates("node_id").set_index("node_id")["node_type"]
    df_edges["source_type"] = df_edges["source"].map(node_type_of)
    df_edges["target_type"] = df_edges["target"].map(node_type_of)

    duplicate_node_ids = int(df_nodes["node_id"].duplicated().sum())
    self_loops = int((df_edges["source"] == df_edges["target"]).sum())
    dangling_edges = int(df_edges["source_type"].isna().sum() + df_edges["target_type"].isna().sum())

    df_node_types = (
        df_nodes["node_type"].value_counts(dropna=False).rename_axis("node_type").reset_index(name="count")
    )
    df_node_types["percent"] = (df_node_types["count"] / len(df_nodes) * 100).round(2)

    _a = df_edges[["source_type", "target_type"]].fillna("MISSING").astype(str)
    df_edges["endpoint_pair"] = [
        f"{s} - {t}" if s <= t else f"{t} - {s}" for s, t in zip(_a["source_type"], _a["target_type"])
    ]
    df_endpoint_pairs = df_edges["endpoint_pair"].value_counts().rename_axis("endpoint_pair").reset_index(name="count")
    df_endpoint_pairs["percent"] = (df_endpoint_pairs["count"] / len(df_edges) * 100).round(2)

    df_edge_types = (
        df_edges["edge_type"].fillna("(none)").value_counts().rename_axis("edge_type").reset_index(name="count")
    )
    df_edge_types["percent"] = (df_edge_types["count"] / len(df_edges) * 100).round(2)

    print(
        f"nodes={len(df_nodes):,}  edges={len(df_edges):,}  duplicate node ids={duplicate_node_ids}  "
        f"self-loops={self_loops}  edge endpoints missing from nodes={dangling_edges}"
    )
    return (
        dangling_edges,
        df_edge_types,
        df_endpoint_pairs,
        df_node_types,
        duplicate_node_ids,
        node_type_of,
        self_loops,
    )


@app.cell
def _(df_node_types, plt):
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.bar(df_node_types["node_type"].astype(str), df_node_types["count"])
    _ax.set_title("Nodes by type")
    _ax.set_ylabel("count")
    _ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    _ax
    return


@app.cell
def _(df_edge_types):
    # Edge composition. same_* rows are the cross-trial equivalence edges; these dominate graph size.
    df_edge_types
    return


@app.cell
def _(df_endpoint_pairs):
    df_endpoint_pairs
    return


@app.cell
def _(df_edges, df_nodes, np, pd):
    # Degree per node (undirected), indexed by node_id
    _ends = np.concatenate([df_edges["source"].to_numpy(), df_edges["target"].to_numpy()])
    degree = pd.Series(_ends).value_counts().reindex(df_nodes["node_id"]).fillna(0).astype(int)
    degree.describe()
    return (degree,)


@app.cell
def _(connected_components, coo_matrix, degree, df_edges, df_nodes, np, pd):
    # Connected components / isolates (sparse, no NetworkX graph needed)
    _idx = pd.Index(df_nodes["node_id"])
    _s = _idx.get_indexer(df_edges["source"])
    _t = _idx.get_indexer(df_edges["target"])
    _ok = (_s >= 0) & (_t >= 0)
    _n = len(_idx)
    _adj = coo_matrix((np.ones(_ok.sum()), (_s[_ok], _t[_ok])), shape=(_n, _n))
    n_components, _labels = connected_components(_adj, directed=False)

    component_of = pd.Series(_labels, index=df_nodes["node_id"].to_numpy(), name="component")
    component_sizes = component_of.value_counts()
    isolated_nodes = int((degree == 0).sum())
    giant_component_pct = float(component_sizes.iloc[0] / _n * 100) if _n else 0.0

    _top = component_sizes.head(10).index
    _tmp = df_nodes.assign(component=_labels)
    df_components = (
        _tmp[_tmp["component"].isin(_top)]
        .groupby("component")["node_type"]
        .agg(nodes="size", node_types=lambda s: s.value_counts().to_dict())
        .sort_values("nodes", ascending=False)
        .reset_index(drop=True)
    )
    print(
        f"components={n_components:,}  isolated nodes={isolated_nodes:,}  "
        f"giant component={component_sizes.iloc[0]:,} nodes ({giant_component_pct:.2f}%)"
    )
    df_components
    return (
        component_of,
        component_sizes,
        df_components,
        giant_component_pct,
        isolated_nodes,
        n_components,
    )


@app.cell
def _(component_sizes, plt):
    _sizes = component_sizes.iloc[1:51].to_numpy()
    _fig, _ax = plt.subplots(figsize=(8, 3.2))
    _ax.plot(range(2, len(_sizes) + 2), _sizes, marker="o", markersize=3)
    _ax.set_title("Size of components ranked 2-50")
    _ax.set_xlabel("component rank")
    _ax.set_ylabel("nodes")
    _ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _ax
    return


@app.cell
def _(df_edges, pd):
    # Oriented edge tables (parquet stores undirected edges in arbitrary source/target order)
    def oriented(a_type: str, b_type: str, edge_type=None) -> pd.DataFrame:
        """(a, b) endpoint pairs between node types a_type and b_type, regardless of stored direction."""
        _e = df_edges if edge_type is None else df_edges[df_edges["edge_type"] == edge_type]
        _fwd = _e[(_e["source_type"] == a_type) & (_e["target_type"] == b_type)][["source", "target"]]
        _rev = _e[(_e["source_type"] == b_type) & (_e["target_type"] == a_type)][["target", "source"]]
        _rev.columns = ["source", "target"]
        return pd.concat([_fwd, _rev], ignore_index=True).rename(columns={"source": a_type, "target": b_type})

    trial_condition = oriented("trial", "condition")
    trial_intervention = oriented("trial", "intervention")
    intervention_rxcui = oriented("intervention", "rxcui")
    rxcui_class = oriented("rxcui", "rxcui_class")
    trial_rxcui_direct = oriented("trial", "rxcui")  # plain (unannotated) graph links trials straight to RxCUIs
    return (
        intervention_rxcui,
        oriented,
        rxcui_class,
        trial_condition,
        trial_intervention,
        trial_rxcui_direct,
    )


@app.cell
def _(df_nodes, pd, trial_condition, trial_intervention, trial_rxcui_direct):
    # Trial completeness: which trials have a condition and a drug link
    _trials = df_nodes.loc[df_nodes["node_type"] == "trial", "node_id"]
    _has_cond = _trials.isin(trial_condition["trial"])
    _has_drug = _trials.isin(trial_intervention["trial"]) | _trials.isin(trial_rxcui_direct["trial"])

    total_trials = len(_trials)
    trials_without_drug = int((~_has_drug).sum())
    trials_without_condition = int((~_has_cond).sum())

    df_trial_completeness = pd.DataFrame(
        {
            "category": ["condition + drug", "condition only", "drug only", "neither"],
            "trials": [
                int((_has_cond & _has_drug).sum()),
                int((_has_cond & ~_has_drug).sum()),
                int((~_has_cond & _has_drug).sum()),
                int((~_has_cond & ~_has_drug).sum()),
            ],
        }
    )
    df_trial_completeness["percent"] = (df_trial_completeness["trials"] / max(total_trials, 1) * 100).round(2)
    df_trial_completeness
    return (
        df_trial_completeness,
        total_trials,
        trials_without_condition,
        trials_without_drug,
    )


@app.cell
def _(df_edges, pd):
    # Equivalence (same_*) edges: how many nodes they touch and the largest per-node fan-out.
    # Each concept is a star: one hub of degree k-1 and k-1 leaves of degree 1, so max_degree is the largest concept.
    # Condition nodes are shared (no same_condition edges); same_class edges only join classes scoring above 0.5.
    _rows = []
    for _etype in sorted(t for t in df_edges["edge_type"].dropna().unique() if str(t).startswith("same_")):
        _e = df_edges[df_edges["edge_type"] == _etype]
        _d = pd.concat([_e["source"], _e["target"]]).value_counts()
        _rows.append(
            {
                "edge_type": _etype,
                "edges": len(_e),
                "nodes_touched": len(_d),
                "max_degree": int(_d.max()),
                "mean_degree": round(float(_d.mean()), 2),
                "share_of_all_edges_pct": round(len(_e) / len(df_edges) * 100, 2),
            }
        )
    df_equivalence = pd.DataFrame(_rows)
    df_equivalence
    return (df_equivalence,)


@app.cell
def _(df_edges, pd, plt):
    # Class-annotation edges (rxcui -> RxClass): class type / relation mix and Jev score distribution
    class_edges = df_edges[df_edges["class_type"].notna()].copy()
    class_edges["score"] = pd.to_numeric(class_edges["score"], errors="coerce")

    df_class_mix = (
        class_edges.groupby(["class_type", "rela"])["score"]
        .agg(edges="size", mean_score="mean", median_score="median")
        .round(4)
        .reset_index()
        .sort_values("edges", ascending=False)
    )

    _fig, _ax = plt.subplots(figsize=(8, 3.5))
    _ax.hist(class_edges["score"].dropna(), bins=40)
    _ax.set_title("Jev score on rxcui -> class edges")
    _ax.set_xlabel("score")
    _ax.set_ylabel("edges")
    _ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    _ax
    return class_edges, df_class_mix


@app.cell
def _(df_class_mix):
    df_class_mix
    return


@app.cell
def _(class_edges, np, pd):
    # Per-drug class scores should sum to 1.0 (score_rxclasses_with_jev normalizes them)
    _src_is_rx = class_edges["source_type"] == "rxcui"
    class_edges["rx_node"] = np.where(_src_is_rx, class_edges["source"], class_edges["target"])
    score_sum_by_rx = class_edges.groupby("rx_node")["score"].sum()
    bad_score_sums = int((~np.isclose(score_sum_by_rx, 1.0, atol=1e-3)).sum())
    pd.DataFrame(
        [
            {
                "rxcui nodes with class edges": len(score_sum_by_rx),
                "score sum != 1.0 (tol 1e-3)": bad_score_sums,
                "min sum": round(float(score_sum_by_rx.min()), 4) if len(score_sum_by_rx) else None,
                "max sum": round(float(score_sum_by_rx.max()), 4) if len(score_sum_by_rx) else None,
            }
        ]
    )
    return bad_score_sums, score_sum_by_rx


@app.cell
def _(df_nodes, pd, trial_condition):
    # Most common entities. Condition nodes are shared, so count the trials linked to each one;
    # the other entity nodes are trial-scoped, so count distinct trials (nct_id).
    def top_entities(node_type: str, key_cols: list, n: int = 15) -> pd.DataFrame:
        _d = df_nodes[df_nodes["node_type"] == node_type]
        _keys = [c for c in key_cols if c in _d.columns]
        if _d.empty or not _keys:
            return pd.DataFrame()
        _counter = "nct_id" if "nct_id" in _d.columns else "node_id"
        return (
            _d.groupby(_keys, dropna=False)[_counter].nunique()
            .sort_values(ascending=False).head(n).rename("trials").reset_index()
        )

    _cond_label = df_nodes.drop_duplicates("node_id").set_index("node_id")["label"]
    df_top_conditions = (
        trial_condition.groupby("condition")["trial"].nunique()
        .sort_values(ascending=False).head(15).rename("trials").reset_index()
    )
    df_top_conditions["label"] = df_top_conditions["condition"].map(_cond_label)
    df_top_conditions = df_top_conditions[["label", "trials"]]
    df_top_drugs = top_entities("rxcui", ["rxcui", "name"])
    df_top_classes = top_entities("rxcui_class", ["class_type", "rela", "class_name"])
    df_top_raw_interventions = top_entities("intervention", ["raw_name"])
    return (
        df_top_classes,
        df_top_conditions,
        df_top_drugs,
        df_top_raw_interventions,
        top_entities,
    )


@app.cell
def _(df_top_conditions):
    df_top_conditions
    return


@app.cell
def _(df_top_drugs):
    df_top_drugs
    return


@app.cell
def _(df_top_classes):
    df_top_classes
    return


@app.cell
def _(df_top_raw_interventions):
    df_top_raw_interventions
    return


@app.cell
def _(degree, df_nodes, df_edges, pd, plt):
    # Trial degree distribution and outliers (multi-arm / basket trials)
    _trial_ids = df_nodes.loc[df_nodes["node_type"] == "trial", "node_id"]
    trial_degree = degree.reindex(_trial_ids)

    df_trial_degree_summary = pd.DataFrame(
        [
            {
                "trials": len(trial_degree),
                "mean": round(float(trial_degree.mean()), 2),
                "median": float(trial_degree.median()),
                "p95": float(trial_degree.quantile(0.95)),
                "p99": float(trial_degree.quantile(0.99)),
                "max": int(trial_degree.max()) if len(trial_degree) else 0,
            }
        ]
    )

    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(11, 3.5))
    _a1.hist(trial_degree, bins=range(0, 26), align="left")
    _a1.set_title("Trial degree (<= 25)")
    _a1.set_xlabel("degree")
    _a1.set_ylabel("trials")
    _counts = trial_degree.value_counts().sort_index()
    _counts = _counts[_counts.index > 0]
    _a2.loglog(_counts.index, _counts.values, marker="o", linestyle="none")
    _a2.set_title("Trial degree, log-log")
    _a2.set_xlabel("degree")
    _a2.set_ylabel("trials")
    for _a in (_a1, _a2):
        _a.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    _fig
    return df_trial_degree_summary, trial_degree


@app.cell
def _(df_trial_degree_summary):
    df_trial_degree_summary
    return


@app.cell
def _(trial_degree):
    trial_degree.sort_values(ascending=False).head(15).rename("degree").reset_index().rename(
        columns={"node_id": "trial"}
    )
    return


@app.cell
def _(df_nodes, intervention_rxcui, pd, trial_condition, trial_intervention):
    # Condition <-> drug pairs through shared trials: condition - trial - intervention - rxcui
    _cond_label = df_nodes.drop_duplicates("node_id").set_index("node_id")["label"]
    _drug_name = df_nodes.drop_duplicates("node_id").set_index("node_id")["name"]

    _paths = (
        trial_condition.merge(trial_intervention, on="trial")
        .merge(intervention_rxcui, on="intervention")
    )
    _paths["condition_name"] = _paths["condition"].map(_cond_label).str.lower()
    _paths["drug"] = _paths["rxcui"].map(_drug_name)

    df_condition_drug_pairs = (
        _paths.groupby(["condition_name", "drug"])["trial"].nunique()
        .sort_values(ascending=False).head(20).rename("trials").reset_index()
        if len(_paths)
        else pd.DataFrame(columns=["condition_name", "drug", "trials"])
    )
    df_condition_drug_pairs
    return (df_condition_drug_pairs,)


@app.cell
def _(
    bad_score_sums,
    dangling_edges,
    df_edges,
    df_equivalence,
    duplicate_node_ids,
    giant_component_pct,
    isolated_nodes,
    n_components,
    pd,
    self_loops,
    total_trials,
    trials_without_condition,
    trials_without_drug,
):
    # Scorecard: measured values only
    _same_pct = float(df_equivalence["share_of_all_edges_pct"].sum()) if len(df_equivalence) else 0.0
    df_scorecard = pd.DataFrame(
        [
            ("duplicate node ids", duplicate_node_ids),
            ("self-loops", self_loops),
            ("edge endpoints missing from nodes file", dangling_edges),
            ("isolated nodes", isolated_nodes),
            ("connected components", n_components),
            ("giant component (% of nodes)", round(giant_component_pct, 2)),
            ("trials without a condition (%)", round(trials_without_condition / max(total_trials, 1) * 100, 2)),
            ("trials without a drug (%)", round(trials_without_drug / max(total_trials, 1) * 100, 2)),
            ("same_* equivalence edges (% of all edges)", round(_same_pct, 2)),
            ("rxcui nodes whose class scores don't sum to 1", bad_score_sums),
            ("total edges", len(df_edges)),
        ],
        columns=["metric", "value"],
    )
    df_scorecard
    return (df_scorecard,)


if __name__ == "__main__":
    app.run()
