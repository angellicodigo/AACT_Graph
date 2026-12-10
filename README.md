# AACT_Graph

A Python pipeline for building and analyzing a clinical trial knowledge graph from [AACT](https://aact.ctti-clinicaltrials.org/) (Aggregate Analysis of ClinicalTrials.gov) flat-file exports. It cleans and resolves trial drug interventions to RxNorm RxCUIs and RxClass categories (`DISEASE`, `MOA`, `PE`) using the NLM RxNav API and an offline Gemma 4 + vLLM decision engine ("Jev"), exports the resulting graph to Parquet/NetworkX, and provides a `marimo` notebook for interactive analysis.

## Pipeline Overview

1. **Intervention Cleaning & Candidate Retrieval** (`src/intervention_cleaner.py`, `src/rxnav.py`)
   - Sanitizes raw intervention strings, strips unbalanced delimiters and trademark symbols, filters sentinel values, and splits combination therapies into constituent drugs.
   - Queries the RxNav REST API (`approximateTerm` and RxClass endpoints) to retrieve candidate RxCUIs and drug classes.
2. **Offline Gemma 4 Jev Annotation** (`src/annotate.py`, `src/jev.py`)
   - Evaluates candidate RxCUIs and RxClasses (`DISEASE`, `MOA`, `PE`) in the context of each clinical trial using constrained, order-debiased one-token probability readouts under vLLM.
   - Writes checkpointed results to `annotations.json`.
3. **Graph Construction & Parquet Export** (`src/generate_graph.py`)
   - **Annotated mode (`--annotations`)**: Builds an undirected graph containing trial nodes, shared condition nodes (MeSH terms from `browse_conditions.txt` with `conditions.txt` fallback), trial-scoped intervention/RxCUI/RxClass nodes, and cross-trial equivalence edges (`same_intervention`, `same_rxcui`, `same_class`). Supports memory-bounded streaming to Parquet (`aact_annotated_graph_nodes.parquet` and `aact_annotated_graph_edges.parquet`) or in-memory NetworkX assembly (`--in_memory`).
   - **Direct mode (without `--annotations`)**: Samples trials from AACT, resolves interventions directly via RxNav approximate matching, and builds a tripartite NetworkX graph connecting trials, RxCUI drugs, and conditions.
4. **Interactive Analysis** (`notebooks/analyze_graph.py`)
   - A `marimo` notebook that loads the exported node and edge Parquet tables into NetworkX for exploration.

## Directory Structure

```text
AACT_Graph/
├── data/
│   ├── processed/                  # Exported Parquet graph tables and run logs
│   └── raw/                        # AACT pipe-delimited flat-file exports (e.g., 20261024_export_ctgov/)
├── extra/                          # Legacy/exploratory scripts, notebooks, logs, and reference PDFs
├── gemma/
│   ├── annotate.py                 # Backward-compatible shim pointing to src/annotate.py
│   ├── test_gemma.py               # Gemma model smoke test
│   ├── test_gemma_jev.py           # Gemma Jev decision smoke test
│   └── gemma-4-12B-it/             # Local Gemma 4 model weights (git-ignored)
├── jobs/                           # Cluster job stdout/logs (git-ignored)
├── notebooks/
│   └── analyze_graph.py            # Marimo notebook for analyzing the exported Parquet graph
├── src/
│   ├── __init__.py
│   ├── annotate.py                 # Offline Gemma Jev annotation pipeline -> annotations.json
│   ├── clinical_trial.py           # Trial metadata, condition, and intervention extractors
│   ├── generate_graph.py           # NetworkX graph builder and streaming Parquet exporter
│   ├── intervention_cleaner.py     # Drug string normalization and combination splitting
│   ├── jev.py                      # Gemma 4 / vLLM Jev decision engine
│   ├── logger.py                   # Pipeline milestone and trial-audit logger
│   ├── read_aact.py                # Chunked AACT flat-file reader and trial sampler
│   ├── runlog.py                   # Memory, timing, and environment diagnostics
│   └── rxnav.py                    # RxNav REST API client
├── tests/
│   ├── test_annotate.py
│   ├── test_intervention_cleaner.py
│   ├── test_jev.py
│   ├── test_match_probability_edge.py
│   ├── test_paperclip_trials.py
│   ├── test_rxnav_terms.py
│   └── trial.txt
├── .env                            # Local environment variables (not committed)
├── .gitignore
├── environment.yml                 # Conda environment specification (Python 3.12)
└── README.md
```

## Setup

### 1. Conda Environment

```bash
conda env create -f environment.yml -y
conda activate aact
```

To update an existing environment:

```bash
conda env update -f environment.yml --prune
```

### 2. Environment Variables

Create a `.env` file in the repository root as needed:

- `AACT_DATA_DIR`: Path to the extracted AACT flat-file directory containing `studies.txt`, `interventions.txt`, `conditions.txt`, and `browse_conditions.txt` (defaults to the first valid directory under `data/raw/`).
- `GRAPH_OUTPUT_PATH`: Output directory for exported Parquet files and logs (defaults to `data/processed/`).
- `GEMMA_PATH`: Path to the local Gemma 4 weights directory (required by `src/annotate.py` / `src/jev.py`).
- `RANDOM_SEED`: Default random seed for trial sampling (defaults to `42`).

## Usage

### Annotate Trials (Offline Gemma 4 + vLLM)

```bash
python src/annotate.py -n 100 --has_results --output annotations.json
```

### Build the Knowledge Graph

Stream an annotated graph to Parquet (recommended for large runs):

```bash
python src/generate_graph.py --annotations annotations.json --export --log
```

Or build an unannotated tripartite graph for a sampled subset of trials:

```bash
python src/generate_graph.py -n 500 --export --log
```

### Analyze the Graph

```bash
marimo edit notebooks/analyze_graph.py
```

### Run Tests

```bash
pytest
```
