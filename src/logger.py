"""Pipeline logger for AACT Clinical Trials & RxNorm graph generation."""

from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence


class PipelineLogger:
    """Manages milestone logging and detailed trial auditing to a log file."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("=== AACT RxNorm Graph Generation Pipeline Log ===\n")
            f.write(f"Run Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    def log_stage(self, message: str) -> None:
        """Logs a high-level pipeline milestone to stdout and the log file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] [INFO] {message}"
        print(formatted)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{formatted}\n")

    def log_trial_details(
        self,
        ncts: Iterable[str],
        trial_drugs: Sequence[tuple[str, str, str]],
        mesh_conditions: Sequence[tuple[str, str]],
        raw_conditions: Sequence[tuple[str, str]],
        resolved_rxnorm: Mapping[str, Optional[dict[str, Optional[str]]]],
    ) -> None:
        """Logs comprehensive per-trial audit details including both MeSH and raw conditions.

        Aggregates trial-level inspections into a single clean pass, avoiding
        the need to litter manual log() calls across core computational functions.
        """
        meshByNct: dict[str, list[str]] = {}
        for nct, condition in mesh_conditions:
            meshByNct.setdefault(nct, []).append(condition)

        rawByNct: dict[str, list[str]] = {}
        for nct, condition in raw_conditions:
            rawByNct.setdefault(nct, []).append(condition)

        interventionsByNct: dict[str, list[tuple[str, str]]] = {}
        for nct, drug_name, itype in trial_drugs:
            interventionsByNct.setdefault(nct, []).append((drug_name, itype))

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write("TRIAL-BY-TRIAL AUDIT DETAILS\n")
            f.write("=" * 80 + "\n\n")

            for nct in sorted(ncts):
                f.write(f"Trial NCT ID: {nct}\n")

                # 1. MeSH Conditions
                mesh_list = meshByNct.get(nct, [])
                if mesh_list:
                    f.write("  MeSH Conditions (browse_conditions.txt):\n")
                    for cond in mesh_list:
                        f.write(f"    - {cond}\n")
                else:
                    f.write("  MeSH Conditions (browse_conditions.txt): [NO MESH FOUND]\n")

                # 2. Raw Conditions
                raw_list = rawByNct.get(nct, [])
                if raw_list:
                    f.write("  Raw Conditions (conditions.txt):\n")
                    for cond in raw_list:
                        f.write(f"    - {cond}\n")
                else:
                    f.write("  Raw Conditions (conditions.txt): [NO RAW CONDITION FOUND]\n")

                # 3. Interventions & RxCUIs
                interventions = interventionsByNct.get(nct, [])
                if interventions:
                    f.write("  Interventions:\n")
                    for drug_name, itype in interventions:
                        type_prefix = f"[{itype}] " if itype else ""
                        match_data = resolved_rxnorm.get(drug_name)
                        if match_data and match_data.get("rxcui"):
                            rxcui = match_data["rxcui"]
                            canonical_name = match_data.get("name") or drug_name
                            score = match_data.get("score")
                            f.write(
                                f"    - {type_prefix}{drug_name} -> RxCUI: {rxcui} ({canonical_name}) Score: {score}\n"
                            )
                        else:
                            f.write(
                                f"    - {type_prefix}{drug_name} -> [NO RXCUI FOUND]\n"
                            )
                else:
                    f.write("  Interventions: [NO INTERVENTIONS FOUND]\n")

                f.write("-" * 80 + "\n")

    def log_summary(self, total_nodes: int, total_edges: int) -> None:
        """Logs final graph statistics and completion timestamp."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            f"[{timestamp}] [COMPLETED] Graph Generation Summary:\n"
            f"Total Nodes: {total_nodes} | Total Edges: {total_edges}\n"
        )
        print(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n{message}\n")
