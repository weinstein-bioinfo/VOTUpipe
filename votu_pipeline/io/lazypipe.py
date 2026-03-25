"""Parsers for LazypipeX output files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def get_filtered_contig_ids(
    annot_path: Path,
    vi_clen: int,
    ph_clen: int,
    min_qcov: float,
    min_bitscore: float,
    taxonomy_fields: List[str],
) -> Dict[str, dict]:
    """Parse annot_table.tsv and return {contig_id: hit_dict} for passing contigs.

    Filters by division (Viruses/Phages), contig length, query coverage, and bitscore.
    When a contig has multiple rows, the row with the highest bitscore is kept.
    """
    best: Dict[str, dict] = {}

    with annot_path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {col: i for i, col in enumerate(header)}

        for line in fh:
            parts = line.rstrip("\n").split("\t")
            division = parts[idx["division"]] if "division" in idx else ""
            if division not in ("Viruses", "Phages"):
                continue

            contig_id = parts[idx["contig"]]
            try:
                bitscore = float(parts[idx["bitscore"]])
                clen = int(parts[idx["clen"]])
                qcov = float(parts[idx["qcov"]])
            except (ValueError, IndexError, KeyError):
                continue

            if contig_id not in best or bitscore > best[contig_id]["bitscore"]:
                tax = {
                    f: (parts[idx[f]] if f in idx and idx[f] < len(parts) else "")
                    for f in taxonomy_fields
                }
                best[contig_id] = {
                    "bitscore": bitscore,
                    "division": division,
                    "clen": clen,
                    "qcov": qcov,
                    **tax,
                }

    result = {}
    for contig_id, hit in best.items():
        min_clen = vi_clen if hit["division"] == "Viruses" else ph_clen
        if (hit["clen"] >= min_clen
                and hit["qcov"] >= min_qcov
                and hit["bitscore"] >= min_bitscore):
            result[contig_id] = hit

    return result


def load_idxstats(path: Path) -> Dict[str, Tuple[int, int]]:
    """Return {contig_id: (length_bp, mapped_reads)} from samtools idxstats."""
    counts: Dict[str, Tuple[int, int]] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                counts[parts[0]] = (int(parts[1]), int(parts[2]))
    return counts


def parse_assembly_stats(path: Path) -> Dict[str, str]:
    """Return {key: value} from a tab-separated two-column stats file."""
    stats: Dict[str, str] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                stats[parts[0]] = parts[1]
    return stats
