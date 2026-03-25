"""FASTA read/write/filter utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple


def iter_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    """Yield (contig_id, sequence) tuples from a FASTA file.

    Handles both single-line and multi-line FASTA.
    Only the first token of the header is used as the contig ID.
    """
    name: Optional[str] = None
    seq_parts: list[str] = []
    with path.open() as fh:
        for line in fh:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq_parts)
                name = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
    if name is not None:
        yield name, "".join(seq_parts)


def extract_contigs(
    fasta_path: Path,
    contig_ids: Dict[str, dict],
    sample_id: str,
) -> Iterator[Tuple[str, dict, str]]:
    """Yield (renamed_id, hit_dict, sequence) for matching contigs.

    Renames contig IDs to SampleID.OriginalContigID format.
    """
    for contig_id, seq in iter_fasta(fasta_path):
        if contig_id in contig_ids:
            yield f"{sample_id}.{contig_id}", contig_ids[contig_id], seq


def write_fasta(
    records: Iterable[Tuple[str, str]],
    path: Path,
    mode: str = "w",
) -> int:
    """Write (id, sequence) pairs to a FASTA file. Returns count written."""
    count = 0
    with path.open(mode) as fh:
        for seq_id, seq in records:
            fh.write(f">{seq_id}\n{seq}\n")
            count += 1
    return count
