"""Constructs a tripartite NetworkX graph of clinical trials, drugs, and conditions."""

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
from collections import Counter
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence, Tuple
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
    from runlog import (
        RunLog,
        TimedIterator,
        approx_collection_mb,
        collect_garbage,
        describe_graph,
        file_size_mb,
        memory_snapshot,
    )
except ModuleNotFoundError:
    from src.read_aact import sample_trials
    from src.clinical_trial import (
        extract_clinical_info,
        get_trial_conditions,
        get_trial_interventions,
    )
    from src.rxnav import getApproximateMatch
    from src.runlog import (
        RunLog,
        TimedIterator,
        approx_collection_mb,
        collect_garbage,
        describe_graph,
        file_size_mb,
        memory_snapshot,
    )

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


def get_memory_usage_mb() -> Optional[float]:
    """Returns current process RSS in megabytes (psutil if installed, else /proc), or None if unknown."""
    return memory_snapshot().get("rss_mb")


def format_memory_notice(prefix: str = "Memory RSS") -> str:
    """Formats an informational string reporting current memory usage."""
    mem = get_memory_usage_mb()
    return f"{prefix}: {mem:.1f} MB" if mem is not None else ""


def stream_annotations_from_file(
    file_path: Path | str,
    max_trials: Optional[int] = None,
    chunk_size: int = 65536,
) -> Iterator[Tuple[str, dict[str, Any]]]:
    """Incrementally yields (nct_id, annotation_dict) from a JSON object or JSONL file without loading the whole file into RAM."""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {path}")

    # Use ijson if installed for fast streaming
    try:
        import ijson
        logger.info(f"Annotation parser: ijson {getattr(ijson, '__version__', '?')} (backend: {getattr(ijson, 'backend', '?')})")
        count = 0
        with open(path, "rb") as f:
            for k, v in ijson.kvitems(f, ""):
                yield str(k), v
                count += 1
                if max_trials is not None and count >= max_trials:
                    return
        return
    except ImportError:
        logger.warning("Annotation parser: ijson not installed, using the slower pure-Python fallback decoder (pip install ijson)")

    decoder = json.JSONDecoder()
    count = 0

    with open(path, "r", encoding="utf-8") as f:
        buffer = ""
        # Find opening '{'
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                return
            buffer += chunk
            brace_pos = buffer.find("{")
            if brace_pos != -1:
                buffer = buffer[brace_pos + 1:]
                break

        while True:
            # Skip whitespace and commas
            while True:
                buffer = buffer.lstrip(" \t\r\n,")
                if buffer:
                    break
                chunk = f.read(chunk_size)
                if not chunk:
                    return
                buffer += chunk

            if buffer.startswith("}"):
                break

            # Decode key
            while True:
                try:
                    key, end_idx = decoder.raw_decode(buffer)
                    buffer = buffer[end_idx:]
                    break
                except json.JSONDecodeError:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        return
                    buffer += chunk

            # Skip colon
            while True:
                buffer = buffer.lstrip(" \t\r\n")
                if buffer:
                    if buffer.startswith(":"):
                        buffer = buffer[1:]
                        break
                    else:
                        raise ValueError(f"Expected ':', got '{buffer[0]}'")
                chunk = f.read(chunk_size)
                if not chunk:
                    return
                buffer += chunk

            # Decode value
            while True:
                buffer = buffer.lstrip(" \t\r\n")
                if not buffer:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        return
                    buffer += chunk
                    continue
                try:
                    val, end_idx = decoder.raw_decode(buffer)
                    buffer = buffer[end_idx:]
                    yield str(key), val
                    count += 1
                    if max_trials is not None and count >= max_trials:
                        return
                    break
                except json.JSONDecodeError:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        return
                    buffer += chunk


def scan_ncts_from_annotations(
    file_path: Path | str,
    max_trials: Optional[int] = None,
    chunk_size: int = 65536,
) -> list[str]:
    """Extracts trial NCT IDs from annotations with minimal memory overhead."""
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {path}")

    pattern = re.compile(r'"(NCT\d{8})"\s*:')
    ncts: list[str] = []
    seen: set[str] = set()
    leftover = ""

    with open(path, "r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            text = leftover + chunk
            for match in pattern.finditer(text):
                nct = match.group(1)
                if nct not in seen:
                    seen.add(nct)
                    ncts.append(nct)
                    if max_trials is not None and len(ncts) >= max_trials:
                        return ncts
            leftover = text[-32:] if len(text) >= 32 else text

    # Fallback to streaming keys if regex scan found no matches (e.g. non-standard or mock keys)
    if not ncts:
        for nct, _ in stream_annotations_from_file(path, max_trials=max_trials, chunk_size=chunk_size):
            if nct not in seen:
                seen.add(nct)
                ncts.append(nct)

    return ncts


def scan_annotated_ncts(
    file_path: Path | str,
    max_trials: Optional[int] = None,
) -> list[str]:
    """NCT IDs of trials that have at least one matched intervention (max_trials counts only these)."""
    ncts: list[str] = []
    for nct, data in stream_annotations_from_file(file_path):
        if data.get("interventions"):
            ncts.append(nct)
            if max_trials is not None and len(ncts) >= max_trials:
                break
    return ncts


def export_nodes_to_parquet(graph: nx.Graph, nodes_path: Path, batch_size: int = 100000) -> None:
    """Exports graph nodes to Parquet in bounded-memory batches."""
    batch_records: list[dict[str, Any]] = []

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        writer: Optional[pq.ParquetWriter] = None
        for node, data in graph.nodes(data=True):
            record = {"node_id": str(node)}
            record.update(data)
            batch_records.append(record)

            if len(batch_records) >= batch_size:
                df_batch = pd.DataFrame(batch_records)
                table = pa.Table.from_pandas(df_batch, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(nodes_path, table.schema)
                writer.write_table(table)
                batch_records.clear()

        if batch_records:
            df_batch = pd.DataFrame(batch_records)
            table = pa.Table.from_pandas(df_batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(nodes_path, table.schema)
            writer.write_table(table)
            batch_records.clear()

        if writer is not None:
            writer.close()
        elif not nodes_path.exists():
            pd.DataFrame(columns=["node_id"]).to_parquet(nodes_path, index=False)
    except Exception:
        records = []
        for node, data in graph.nodes(data=True):
            rec = {"node_id": str(node)}
            rec.update(data)
            records.append(rec)
        pd.DataFrame(records).to_parquet(nodes_path, index=False)


def export_edges_to_parquet(graph: nx.Graph, edges_path: Path, batch_size: int = 100000) -> None:
    """Exports graph edges to Parquet in bounded-memory batches."""
    batch_records: list[dict[str, Any]] = []

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        writer: Optional[pq.ParquetWriter] = None
        for u, v, data in graph.edges(data=True):
            record = {"source": str(u), "target": str(v)}
            record.update(data)
            batch_records.append(record)

            if len(batch_records) >= batch_size:
                df_batch = pd.DataFrame(batch_records)
                table = pa.Table.from_pandas(df_batch, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(edges_path, table.schema)
                writer.write_table(table)
                batch_records.clear()

        if batch_records:
            df_batch = pd.DataFrame(batch_records)
            table = pa.Table.from_pandas(df_batch, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(edges_path, table.schema)
            writer.write_table(table)
            batch_records.clear()

        if writer is not None:
            writer.close()
        elif not edges_path.exists():
            pd.DataFrame(columns=["source", "target"]).to_parquet(edges_path, index=False)
    except Exception:
        records = []
        for u, v, data in graph.edges(data=True):
            rec = {"source": str(u), "target": str(v)}
            rec.update(data)
            records.append(rec)
        pd.DataFrame(records).to_parquet(edges_path, index=False)


def export_graph_to_parquet(
    graph: nx.Graph,
    output_dir: Path,
    base_name: str = "aact_annotated_graph",
    batch_size: int = 100000,
) -> Tuple[Path, Path]:
    """Serializes NetworkX graph nodes and edges into fast columnar Parquet tables in streaming batches."""
    nodes_path = output_dir / f"{base_name}_nodes.parquet"
    edges_path = output_dir / f"{base_name}_edges.parquet"

    # Write to temp files and rename, so an interrupted export never leaves a truncated Parquet file
    # (a Parquet file without its footer cannot be opened by any reader).
    nodes_tmp = nodes_path.with_name(nodes_path.name + ".tmp")
    edges_tmp = edges_path.with_name(edges_path.name + ".tmp")
    export_nodes_to_parquet(graph, nodes_tmp, batch_size=batch_size)
    export_edges_to_parquet(graph, edges_tmp, batch_size=batch_size)
    os.replace(nodes_tmp, nodes_path)
    os.replace(edges_tmp, edges_path)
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


def build_batch_graph(
    batchItems: Sequence[tuple[str, Mapping[str, Any]]],
    trialRecordsByNct: Mapping[str, Mapping[str, Any]],
    trialConditions: Sequence[tuple[str, str]],
    knownSharedNodes: set[str],
) -> tuple[nx.Graph, dict[str, dict[str, list[str]]], list[dict[str, Any]]]:
    """Builds the nodes/edges for one batch of trials (no cross-trial equivalence edges yet).

    Returns the batch graph, the batch's node ids grouped by equivalence key per edge type, and edges
    to shared condition nodes that an earlier batch already wrote. knownSharedNodes is updated in place.
    """
    graph = nx.Graph()
    nodesByKeyByType: dict[str, dict[str, list[str]]] = {
        "same_intervention": {},
        "same_rxcui": {},
        "same_class": {},
    }
    extraEdges: list[dict[str, Any]] = []
    conditionsByNct = index_conditions_by_nct(trialConditions)

    for nct, annotationData in batchItems:
        attach_trial_node(graph, nct, trialRecordsByNct)
        attach_condition_nodes_for_trial(
            graph, nct, conditionsByNct.get(nct, []), knownSharedNodes, extraEdges
        )
        attach_intervention_hierarchy_for_trial(
            graph,
            nct,
            annotationData.get("interventions", []),
            nodesByKeyByType["same_intervention"],
            nodesByKeyByType["same_rxcui"],
            nodesByKeyByType["same_class"],
        )
    return graph, nodesByKeyByType, extraEdges


def link_batch_to_hubs(
    nodesByKeyByType: Mapping[str, Mapping[str, Sequence[str]]],
    hubByConcept: dict[str, str],
    conceptCounts: Optional[dict[str, int]] = None,
) -> list[dict[str, Any]]:
    """Star-links each concept's nodes to that concept's hub; returns the equivalence edge records.

    The hub is the first node ever seen for the concept, possibly in an earlier batch that is already
    on disk, so memory stays O(distinct concepts) however many trials share a concept.
    """
    records: list[dict[str, Any]] = []
    for edgeType, nodesByKey in nodesByKeyByType.items():
        for key, nodes in nodesByKey.items():
            leaves = list(dict.fromkeys(nodes))
            conceptKey = f"{edgeType}\x00{key}"
            if conceptCounts is not None:
                conceptCounts[conceptKey] = conceptCounts.get(conceptKey, 0) + len(leaves)
            hub = hubByConcept.get(conceptKey)
            if hub is None:
                hub = leaves[0]
                hubByConcept[conceptKey] = hub
                leaves = leaves[1:]
            for leaf in leaves:
                records.append({"source": hub, "target": leaf, "edge_type": edgeType, "label": edgeType})
    return records


def write_rows_to_parquet(rows: Sequence[Mapping[str, Any]], path: Path) -> bool:
    """Writes heterogeneous row dicts to Parquet via Arrow; returns False (writes nothing) for no rows.

    Built column-wise instead of with pandas, which turns an all-None column into float64 NaN and so
    makes parts irreconcilable with later batches where that column holds strings or structs.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        return False
    columns: dict[str, list[Any]] = {}
    for row in rows:
        for key in row:
            columns.setdefault(key, [])
    for key, values in columns.items():
        values.extend(row.get(key) for row in rows)
    pq.write_table(pa.table(columns), path)
    return True


def merge_parquet_parts(partPaths: Sequence[Path], outPath: Path, emptyColumns: Sequence[str]) -> None:
    """Concatenates Parquet part files into one file, one part in memory at a time.

    Parts can disagree on schema (e.g. a nested field that is all-null in the first batch), so a unified
    schema is computed from the part footers first. The output is written to a temp file and renamed,
    so a killed job never leaves a truncated file at the final path.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmpPath = outPath.with_name(outPath.name + ".tmp")
    if tmpPath.exists():
        tmpPath.unlink()

    if not partPaths:
        pd.DataFrame(columns=list(emptyColumns)).to_parquet(tmpPath, index=False)
        os.replace(tmpPath, outPath)
        return

    unified = pa.unify_schemas([pq.read_schema(p) for p in partPaths], promote_options="permissive")
    with pq.ParquetWriter(tmpPath, unified) as writer:
        for part in partPaths:
            table = pq.read_table(part)
            if not table.schema.equals(unified):
                try:
                    columns = [
                        table.column(f.name) if f.name in table.column_names else pa.nulls(table.num_rows, f.type)
                        for f in unified
                    ]
                    table = pa.Table.from_arrays(columns, schema=pa.schema([f for f in unified])).cast(unified)
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
                    table = pa.Table.from_pylist(table.to_pylist(), schema=unified)
            writer.write_table(table)
    os.replace(tmpPath, outPath)


def stream_annotated_graph_to_parquet(
    annotations_path: Path | str,
    data_dir: Path,
    output_dir: Path,
    base_name: str = "aact_annotated_graph",
    max_trials: Optional[int] = None,
    batch_size: int = 5000,
    runlog: Optional[RunLog] = None,
) -> Tuple[Path, Path]:
    """Builds the annotated graph batch-by-batch straight to Parquet with bounded memory.

    Peak memory is one batch of trials plus two small indexes: the shared condition nodes already written
    and a hub per equivalence concept (intervention / RxCUI / class). Cross-trial equivalence edges use a
    star per concept (first-seen node is the hub), which equals assemble_annotated_graph(...).

    With an enabled RunLog every batch logs a per-phase time / memory breakdown, so the step that uses
    the memory is visible (see runlog.py).
    """
    import shutil

    runlog = runlog or RunLog(enabled=False)
    nodesPath = output_dir / f"{base_name}_nodes.parquet"
    edgesPath = output_dir / f"{base_name}_edges.parquet"
    partsDir = output_dir / f".{base_name}_parts"
    if partsDir.exists():
        shutil.rmtree(partsDir)
    partsDir.mkdir(parents=True)

    browseFile = data_dir / "browse_conditions.txt"
    rawCondFile = data_dir / "conditions.txt"

    hubByConcept: dict[str, str] = {}
    knownSharedNodes: set[str] = set()
    conceptCounts: Optional[dict[str, int]] = {} if runlog.enabled else None
    nodeParts: list[Path] = []
    edgeParts: list[Path] = []
    totalTrials = totalNodes = totalEdges = totalBatches = skippedDrugless = 0
    totalNodeTypes: Counter = Counter()
    totalEdgeTypes: Counter = Counter()
    reader = TimedIterator(stream_annotations_from_file(annotations_path))

    def phase_str(info: Mapping[str, float]) -> str:
        return f"{info['seconds']:.1f}s({info['rss_delta_mb']:+,.0f}MB)"

    def log_top_concepts(top_n: int = 10) -> None:
        if not conceptCounts:
            return
        biggest = sorted(conceptCounts.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        logger.info(
            "Largest equivalence concepts (nodes linked to one hub): "
            + "; ".join(f"{k.replace(chr(0), ' / ')}={v:,}" for k, v in biggest)
        )

    def flush(batch: list[tuple[str, Mapping[str, Any]]]) -> None:
        nonlocal totalTrials, totalNodes, totalEdges, totalBatches
        batchNo = totalBatches + 1
        ncts = [nct for nct, _ in batch]
        readSeconds = reader.take_seconds()
        logger.debug(f"Batch {batchNo}: starting with {len(batch)} trials ({ncts[0]} .. {ncts[-1]})")

        with runlog.phase("hydrate trial records") as phHydrate:
            records = extract_clinical_info(ncts, data_dir, include_criteria=False, include_descriptions=False)
        with runlog.phase("extract conditions") as phCond:
            conditions, _, _ = get_trial_conditions(set(ncts), browseFile, rawCondFile)
        with runlog.phase("build batch graph") as phBuild:
            graph, nodesByKeyByType, sharedConditionEdges = build_batch_graph(
                batch, records, conditions, knownSharedNodes
            )
        with runlog.phase("link equivalence hubs") as phLink:
            equivalenceEdges = link_batch_to_hubs(nodesByKeyByType, hubByConcept, conceptCounts)
        with runlog.phase("serialize rows") as phRows:
            nodeRows = [{"node_id": str(n), **d} for n, d in graph.nodes(data=True)]
            edgeRows = [{"source": str(u), "target": str(v), **d} for u, v, d in graph.edges(data=True)]
            edgeRows.extend(sharedConditionEdges)
            edgeRows.extend(equivalenceEdges)

        nodeTypes: Counter = Counter()
        edgeTypes: Counter = Counter()
        if runlog.enabled:
            nodeTypes.update(r.get("node_type", "?") for r in nodeRows)
            edgeTypes.update(r.get("edge_type", "?") for r in edgeRows)
            totalNodeTypes.update(nodeTypes)
            totalEdgeTypes.update(edgeTypes)
        nHydrated, nConditionRows = len(records), len(conditions)

        idx = totalBatches
        nodePart = partsDir / f"nodes_{idx:05d}.parquet"
        edgePart = partsDir / f"edges_{idx:05d}.parquet"
        with runlog.phase("write parquet parts") as phWrite:
            if write_rows_to_parquet(nodeRows, nodePart):
                nodeParts.append(nodePart)
            if write_rows_to_parquet(edgeRows, edgePart):
                edgeParts.append(edgePart)

        totalBatches += 1
        totalTrials += len(batch)
        totalNodes += len(nodeRows)
        totalEdges += len(edgeRows)

        if runlog.enabled:
            logger.info(
                f"Batch {batchNo}: +{len(batch)} trials (total {totalTrials:,}; read {reader.items:,} annotations, "
                f"{skippedDrugless:,} drugless skipped) | time/RSS-delta: read_annotations={readSeconds:.1f}s "
                f"hydrate={phase_str(phHydrate)} conditions={phase_str(phCond)} build={phase_str(phBuild)} "
                f"link={phase_str(phLink)} serialize={phase_str(phRows)} write={phase_str(phWrite)}"
            )
            logger.info(
                f"Batch {batchNo}: nodes={len(nodeRows):,} edges={len(edgeRows):,} "
                f"(shared-condition edges={len(sharedConditionEdges):,}, equivalence edges={len(equivalenceEdges):,}) | "
                f"cumulative nodes={totalNodes:,} edges={totalEdges:,} | hydrated records={nHydrated:,} "
                f"condition rows={nConditionRows:,} | parts on disk: nodes={file_size_mb(nodePart) or 0:,.1f}MB "
                f"edges={file_size_mb(edgePart) or 0:,.1f}MB"
            )
            logger.debug(f"Batch {batchNo}: node types={dict(nodeTypes)} edge types={dict(edgeTypes)}")
            logger.info(
                f"Batch {batchNo}: in-memory indexes: hub index {len(hubByConcept):,} concepts "
                f"(~{approx_collection_mb(hubByConcept):,.0f}MB), shared condition nodes {len(knownSharedNodes):,} "
                f"(~{approx_collection_mb(knownSharedNodes):,.0f}MB) | {format_memory_notice()}"
            )
            runlog.trace_top(f"batch {batchNo}")
            if batchNo % 10 == 0:
                log_top_concepts()

    batch: list[tuple[str, Mapping[str, Any]]] = []
    annotated = 0
    for nct, data in reader:
        if not data.get("interventions"):
            skippedDrugless += 1
            continue  # drugless trials are not part of the annotated graph
        batch.append((nct, data))
        annotated += 1
        if len(batch) >= batch_size:
            flush(batch)
            batch = []
            collect_garbage(runlog, "gc.collect")
        if max_trials is not None and annotated >= max_trials:
            break
    if batch:
        flush(batch)
    del batch
    collect_garbage(runlog, "gc.collect")

    if runlog.enabled:
        logger.info(
            f"Finished reading annotations: {reader.items:,} read in {reader.total_seconds:,.0f}s, "
            f"{annotated:,} annotated trials used, {skippedDrugless:,} drugless skipped"
        )
        logger.info(f"Totals before merge: {totalBatches} batches | node types={dict(totalNodeTypes)}")
        logger.info(f"Totals before merge: edge types={dict(totalEdgeTypes)}")
        log_top_concepts()

    logger.info("Merging batch parts into final Parquet files...")
    with runlog.phase("merge nodes parquet"):
        merge_parquet_parts(nodeParts, nodesPath, ["node_id"])
    with runlog.phase("merge edges parquet"):
        merge_parquet_parts(edgeParts, edgesPath, ["source", "target"])
    shutil.rmtree(partsDir, ignore_errors=True)

    if runlog.enabled:
        try:
            import pyarrow.parquet as pq

            logger.info(
                f"Final nodes file: {nodesPath} ({file_size_mb(nodesPath) or 0:,.1f}MB, "
                f"{pq.ParquetFile(nodesPath).metadata.num_rows:,} rows) | edges file: {edgesPath} "
                f"({file_size_mb(edgesPath) or 0:,.1f}MB, {pq.ParquetFile(edgesPath).metadata.num_rows:,} rows)"
            )
        except Exception as exc:
            logger.debug(f"could not read final parquet metadata: {exc!r}")
    return nodesPath, edgesPath


def configure_logging(to_log: bool, output_dir: Path) -> Optional[Path]:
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
        encoding="utf-8",  # default sink is thread-safe and line-buffered, so lines survive a SIGKILL
    )
    print(f"Logging to: {log_path}", flush=True)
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
    """Connects trial-scoped nodes across distinct trials that share the same concept.

    Each concept gets a star: the first node is the hub and every other node links to it, so a concept
    shared by k nodes costs k-1 edges (a clique would cost k*(k-1)/2 and grows quadratically).
    """
    for nodes in nodesByKey.values():
        uniqueNodes = list(dict.fromkeys(nodes))
        if len(uniqueNodes) < 2:
            continue
        hubNode = uniqueNodes[0]
        for leafNode in uniqueNodes[1:]:
            graph.add_edge(hubNode, leafNode, edge_type=edgeType, label=edgeType)


# Class type of each rela (DISEASE / MoA / PE tree). Two classes may only be linked when their relas
# belong to the same class type, e.g. may_treat and may_diagnose (DISEASE) but not may_treat and CI_MoA.
CLASS_TYPE_BY_RELA: dict[str, str] = {
    "ci_with": "DISEASE",
    "induces": "DISEASE",
    "may_diagnose": "DISEASE",
    "may_prevent": "DISEASE",
    "may_treat": "DISEASE",
    "ci_moa": "MOA",
    "has_moa": "MOA",
    "ci_pe": "PE",
    "has_pe": "PE",
}
CLASS_LINK_MIN_SCORE = 0.5  # both RxCUI -> class scores must be strictly above this


def class_equivalence_key(classType: str, rela: str, className: str, score: float) -> Optional[str]:
    """Key under which class nodes of different trials are linked, or None if this class must not be linked.

    Linked when: (1) the RxCUI -> class score is above CLASS_LINK_MIN_SCORE, (2) the class names match
    (case-insensitive) and (3) the relas belong to the same class type.
    """
    name = className.strip().lower()
    if score <= CLASS_LINK_MIN_SCORE or not name:
        return None
    classTypeGroup = CLASS_TYPE_BY_RELA.get(rela.strip().lower(), classType.strip().upper())
    return f"{classTypeGroup}|{name}"


def index_conditions_by_nct(trialConditions: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    """Groups trial conditions by NCT ID."""
    conditionsByNct: dict[str, list[str]] = {}
    for nct, condName in trialConditions:
        cleanCond = condName.strip()
        if cleanCond:
            conditionsByNct.setdefault(nct, []).append(cleanCond)
    return conditionsByNct


def attach_trial_node(
    graph: nx.Graph,
    nct: str,
    trialRecordsByNct: Mapping[str, Mapping[str, Any]],
) -> None:
    """Adds a trial node hydrated with its clinical record."""
    if not graph.has_node(nct):
        trialInfo = dict(trialRecordsByNct.get(nct, {}))
        graph.add_node(nct, node_type="trial", label=nct, **trialInfo)


def attach_condition_nodes_for_trial(
    graph: nx.Graph,
    nct: str,
    conditions: Sequence[str],
    knownSharedNodes: Optional[set[str]] = None,
    extraEdges: Optional[list[dict[str, Any]]] = None,
) -> None:
    """Links a trial to its condition nodes. Condition nodes are SHARED: one node per condition name.

    So trial A and trial B with the same condition give trial A -> condition <- trial B, with no
    equivalence edge. When building in batches, knownSharedNodes holds the condition nodes already
    written by earlier batches; edges to those go to extraEdges because the node is not in this
    batch's graph (adding the edge to the graph would create an attribute-less duplicate node).
    """
    seenKeys: set[str] = set()
    for cleanCond in conditions:
        condKey = cleanCond.lower()
        if condKey in seenKeys:
            continue
        seenKeys.add(condKey)

        nodeId = f"cond_{condKey}"
        if graph.has_node(nodeId):
            graph.add_edge(nct, nodeId, edge_type="has_condition", label="has_condition")
        elif knownSharedNodes is not None and nodeId in knownSharedNodes and extraEdges is not None:
            extraEdges.append(
                {"source": nct, "target": nodeId, "edge_type": "has_condition", "label": "has_condition"}
            )
        else:
            graph.add_node(nodeId, node_type="condition", label=cleanCond, condition=cleanCond)
            graph.add_edge(nct, nodeId, edge_type="has_condition", label="has_condition")
            if knownSharedNodes is not None:
                knownSharedNodes.add(nodeId)


def parse_match_probability(value: Any) -> Optional[float]:
    """Returns the match probability: a float in [0, 1], -1.0 for an exact-name match, None when missing/invalid."""
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if probability != probability or not (probability == -1.0 or 0.0 <= probability <= 1.0):  # NaN or out of range
        return None
    return probability


def attach_intervention_hierarchy_for_trial(
    graph: nx.Graph,
    nct: str,
    interventions: Sequence[Mapping[str, Any]],
    intNodesByKey: dict[str, list[str]],
    rxNodesByKey: dict[str, list[str]],
    classNodesByKey: dict[str, list[str]],
) -> None:
    """Attaches trial-scoped intervention, RxCUI (one per intervention) and RxClass nodes with weighted edges."""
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

        # One RxCUI node per intervention (not per distinct RxCUI in the trial), so the number of
        # intervention nodes equals the number of RxCUI nodes even when two interventions of one trial
        # resolve to the same RxCUI (e.g. "Placebo" and "Placebo tablet").
        rxNodeId = f"rx_{nct}_{idx}_{rxcui}"
        graph.add_node(
            rxNodeId,
            node_type="rxcui",
            label=matchedName,
            rxcui=rxcui,
            name=matchedName,
            nct_id=nct,
        )
        # Weight the edge by Jev's probability for this match. Annotations written before this field existed
        # have no matchProbability, so those edges simply carry no weight.
        matchProbability = parse_match_probability(item.get("matchProbability"))
        if matchProbability is None:
            graph.add_edge(intNodeId, rxNodeId, edge_type="resolved_to", label="resolved_to")
        else:
            graph.add_edge(
                intNodeId,
                rxNodeId,
                edge_type="resolved_to",
                weight=matchProbability,  # -1 marks an exact name match (Jev was not asked)
                label="resolved_to (exact)" if matchProbability == -1.0 else f"resolved_to ({matchProbability:.2f})",
            )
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

            # One node per (classId, rela): the same class can relate to a drug in several ways
            # (e.g. may_treat AND may_prevent) and an nx.Graph edge can only hold one of them.
            relaKey = rela.lower()
            classNodeId = f"class_{nct}_{classId}_{relaKey}"
            if not graph.has_node(classNodeId):
                graph.add_node(
                    classNodeId,
                    node_type="rxcui_class",
                    label=className,
                    class_id=classId,
                    class_name=className,
                    class_type=classType,
                    rela=rela,
                    nct_id=nct,
                )
            equivalenceKey = class_equivalence_key(classType, rela, className, score)
            if equivalenceKey is not None:
                classNodesByKey.setdefault(equivalenceKey, []).append(classNodeId)

            graph.add_edge(
                rxNodeId,
                classNodeId,
                weight=score,
                edge_type=rela,
                rela=rela,
                label=f"{rela} ({score:.2f})",
                class_type=classType,
            )


def assemble_annotated_graph(
    targetNcts: Sequence[str],
    trialRecordsByNct: Mapping[str, Mapping[str, Any]],
    trialConditions: Sequence[tuple[str, str]],
    annotationsByNct: Mapping[str, Mapping[str, Any]] | Iterable[tuple[str, Mapping[str, Any]]],
    include_unannotated: bool = False,
) -> nx.Graph:
    """Assembles an undirected NetworkX graph with Jev-scored RxClasses and cross-trial equivalence edges.

    Conditions are shared nodes. Interventions, RxCUIs and RxClasses are trial-scoped copies linked across
    trials by same_intervention / same_rxcui / same_class edges (same_class only under class_equivalence_key).

    Trials with no matched drug (annotations record them as {"interventions": []}) are left out
    unless include_unannotated is True; otherwise they enter the graph with only condition nodes.
    """
    graph = nx.Graph()

    intNodesByKey: dict[str, list[str]] = {}
    rxNodesByKey: dict[str, list[str]] = {}
    classNodesByKey: dict[str, list[str]] = {}

    conditionsByNct = index_conditions_by_nct(trialConditions)
    processedNcts: set[str] = set()

    annotationItems: Iterable[tuple[str, Mapping[str, Any]]]
    if isinstance(annotationsByNct, Mapping):
        annotationItems = annotationsByNct.items()
    else:
        annotationItems = annotationsByNct

    targetNctSet = set(targetNcts) if targetNcts else None

    # Stream or iterate trial annotations one-by-one to maintain bounded memory
    for nct, annotationData in annotationItems:
        if targetNctSet is not None and nct not in targetNctSet:
            continue
        if not include_unannotated and not annotationData.get("interventions"):
            continue

        attach_trial_node(graph, nct, trialRecordsByNct)
        trialConditionsList = conditionsByNct.get(nct, [])
        attach_condition_nodes_for_trial(graph, nct, trialConditionsList)

        interventions = annotationData.get("interventions", [])
        attach_intervention_hierarchy_for_trial(
            graph,
            nct,
            interventions,
            intNodesByKey,
            rxNodesByKey,
            classNodesByKey,
        )
        processedNcts.add(nct)

    # Optionally keep targetNcts that had no intervention annotations
    for nct in (targetNcts if include_unannotated else []):
        if nct not in processedNcts:
            attach_trial_node(graph, nct, trialRecordsByNct)
            trialConditionsList = conditionsByNct.get(nct, [])
            attach_condition_nodes_for_trial(graph, nct, trialConditionsList)

    # Cross-trial equivalence edges (connecting unmerged instances)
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


def _generate_graph(
    n: Optional[int] = None,
    study_types: tuple[str, ...] = ("INTERVENTIONAL",),
    statuses: Optional[tuple[str, ...]] = ("COMPLETED",),
    random_seed: Optional[int] = None,
    max_entries: int = 10,
    toExport: bool = False,
    toLog: bool = False,
    hasResults: bool = False,
    annotations_path: Optional[Path | str] = None,
    in_memory: bool = False,
    batch_size: int = 5000,
    runlog: Optional[RunLog] = None,
) -> nx.Graph:
    """Extracts clinical trials, resolves drugs to RxNorm, and builds a NetworkX graph.

    If annotations_path is specified, builds an undirected graph with Jev-scored RxClasses
    (DISEASE, MoA, PE): shared condition nodes, trial-scoped intervention / RxCUI / RxClass nodes, and
    cross-trial equivalence edges (same_intervention, same_rxcui, same_class).
    If annotations_path is omitted, builds the tripartite trial-drug-condition graph.

    With annotations_path and toExport, the graph is streamed to Parquet in batches of batch_size trials
    with bounded memory (see stream_annotated_graph_to_parquet) and an empty graph carrying the output
    paths in graph.graph is returned. Pass in_memory=True to build the whole NetworkX graph instead.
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
    runlog = runlog or RunLog(enabled=False)
    runlog.start(
        config={
            "n": n, "annotations_path": str(annotations_path) if annotations_path else None,
            "export": toExport, "in_memory": in_memory, "batch_size": batch_size, "seed": seed,
            "output_dir": str(output_dir), "study_types": study_types, "statuses": statuses,
        },
        data_dir=data_dir,
        extra_files={"annotations file": Path(annotations_path).expanduser()} if annotations_path else {},
    )

    browse_file = data_dir / "browse_conditions.txt"
    raw_cond_file = data_dir / "conditions.txt"

    # Branch A: Build from Jev annotations.json
    if annotations_path:
        ann_path = Path(annotations_path).expanduser().resolve()
        if not ann_path.is_file():
            raise FileNotFoundError(f"Annotations file not found: {ann_path}")

        if toExport and not in_memory:
            logger.info(
                f"Streaming annotated graph to Parquet in batches of {batch_size} trials "
                f"(star topology for cross-trial equivalence edges)..."
            )
            nodes_p, edges_p = stream_annotated_graph_to_parquet(
                ann_path, data_dir, output_dir, "aact_annotated_graph", max_trials=n, batch_size=batch_size,
                runlog=runlog,
            )
            logger.info(f"Saved annotated graph Parquet tables to: {nodes_p} and {edges_p} | {format_memory_notice()}")
            empty = nx.Graph()
            empty.graph["nodes_path"] = str(nodes_p)
            empty.graph["edges_path"] = str(edges_p)
            return empty

        memNotice = format_memory_notice()
        logger.info(f"Scanning target trial NCT IDs from: {ann_path} {memNotice}")
        with runlog.phase("scan target NCT IDs"):
            target_ncts = scan_annotated_ncts(ann_path, max_trials=n)
        logger.info(f"Target trials identified: {len(target_ncts)} | {format_memory_notice()}")

        # Hydrate trial records without heavy text columns (detailed descriptions & criteria) to preserve memory
        logger.info(f"Hydrating clinical records for {len(target_ncts)} trials...")
        with runlog.phase("hydrate trial records"):
            trial_records = extract_clinical_info(target_ncts, data_dir, include_criteria=False, include_descriptions=False)
        logger.info(f"Hydrated clinical records ({len(trial_records):,}; ~{approx_collection_mb(trial_records):,.0f}MB shallow). {format_memory_notice()}")

        # Extract conditions for target trials
        logger.info("Extracting conditions for target trials...")
        with runlog.phase("extract conditions"):
            trial_conditions, _, _ = get_trial_conditions(
                set(target_ncts), browse_file, raw_cond_file
            )
        logger.info(f"Extracted {len(trial_conditions):,} condition rows. {format_memory_notice()}")

        logger.info("Assembling annotated trial-scoped NetworkX graph via streamed annotations...")
        annotation_stream = stream_annotations_from_file(ann_path, max_trials=n)
        with runlog.phase("assemble annotated graph"):
            graph = assemble_annotated_graph(
                targetNcts=target_ncts,
                trialRecordsByNct=trial_records,
                trialConditions=trial_conditions,
                annotationsByNct=annotation_stream,
            )
        logger.info(f"Assembled graph: {describe_graph(graph)}")

        # Release intermediate extraction tables to free memory
        del trial_records
        del trial_conditions
        collect_garbage(runlog, "gc.collect")

        logger.info(
            f"Annotated Graph Summary: Total Nodes: {graph.number_of_nodes():,} | Total Edges: {graph.number_of_edges():,} | {format_memory_notice()}"
        )

        if toExport:
            logger.info("Exporting annotated graph to Parquet in streaming batches...")
            with runlog.phase("export parquet"):
                nodes_p, edges_p = export_graph_to_parquet(graph, output_dir, "aact_annotated_graph")
            logger.info(f"Saved annotated graph Parquet tables to: {nodes_p} and {edges_p} | {format_memory_notice()}")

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
    in_memory: bool = False,
    batch_size: int = 5000,
    log_interval: float = 30.0,
    trace_memory: bool = False,
) -> nx.Graph:
    """Extracts clinical trials, resolves drugs to RxNorm, and builds a NetworkX graph.

    See _generate_graph for the graph designs. With toLog the run writes a timestamped .log file into the
    output directory: environment and memory limits, per-phase time and memory for every batch, a heartbeat
    every log_interval seconds (current phase, RSS, system / cgroup memory), warnings at 70/80/90/95% of
    the cgroup or machine memory limit, which phase raised the peak, the
    largest equivalence concepts, and a final summary. trace_memory adds tracemalloc allocation sites (slow).
    """
    runlog = RunLog(
        enabled=toLog,
        interval_s=log_interval,
        trace_memory=trace_memory,
    )
    try:
        return _generate_graph(
            n=n, study_types=study_types, statuses=statuses, random_seed=random_seed,
            max_entries=max_entries, toExport=toExport, toLog=toLog, hasResults=hasResults,
            annotations_path=annotations_path, in_memory=in_memory, batch_size=batch_size, runlog=runlog,
        )
    except BaseException as exc:
        runlog.log_failure(exc)
        raise
    finally:
        runlog.stop()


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
    parser.add_argument(
        "--in_memory",
        action="store_true",
        dest="in_memory",
        help="Build the whole annotated graph in RAM instead of streaming to Parquet (needs much more memory than streaming)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=5000,
        dest="batch_size",
        help="Trials per batch when streaming the annotated graph to Parquet (default: 5000)",
    )

    parser.add_argument(
        "--log_interval",
        type=float,
        default=30.0,
        dest="log_interval",
        help="With --log: seconds between memory heartbeat lines (default: 30)",
    )
    parser.add_argument(
        "--trace_memory",
        action="store_true",
        dest="trace_memory",
        help="With --log: also log the top Python allocation sites per batch via tracemalloc (slows the run ~2x)",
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
        in_memory=args.in_memory,
        batch_size=args.batch_size,
        log_interval=args.log_interval,
        trace_memory=args.trace_memory,
    )
