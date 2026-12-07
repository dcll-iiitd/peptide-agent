"""
novelty_corpus.md Step G helper: run local blastp-short against the combined
AMPSphere+dataset BLAST database (built by scripts/build_blast_db.py) for a
set of final candidate sequences, and report best identity, coverage and
subject accession per candidate.

Local only -- shells out to the locally installed `blastp` binary
(-task blastp-short, BLAST+'s preset for short query peptides), never a web
BLAST call. Imported by scripts/generate_novel_batch.py (Step H); not meant
to be run standalone, though `python scripts/blast_check.py` works as a
smoke test if a BLAST db already exists at data/novelty_corpus/blastdb/combined.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PREFIX = ROOT / "data/novelty_corpus/blastdb/combined"


def blast_available() -> bool:
    return shutil.which("blastp") is not None


def run_blastp_short(
    seqs: dict[str, str], db_prefix: Path | str = DEFAULT_DB_PREFIX
) -> dict[str, dict | None]:
    """seqs: {query_id: sequence}. Returns {query_id: best-hit dict or None}.

    Best hit per query = highest percent identity among blastp-short's
    returned hits (ties broken by bitscore, both already sorted by blastp
    by default). best-hit dict: {identity, coverage, subject, length,
    qlen, evalue} where coverage = alignment length / query length (query
    is short, so local-alignment coverage against the query is the
    meaningful denominator, not subject length).
    """
    results: dict[str, dict | None] = {qid: None for qid in seqs}
    if not seqs:
        return results
    if not blast_available():
        return results

    db_prefix = str(db_prefix)
    fd, query_path = tempfile.mkstemp(suffix=".fasta")
    os.close(fd)
    out_fd, out_path = tempfile.mkstemp(suffix=".tsv")
    os.close(out_fd)
    try:
        with open(query_path, "w", encoding="utf-8") as f:
            for qid, seq in seqs.items():
                f.write(f">{qid}\n{seq.upper()}\n")

        proc = subprocess.run(
            [
                "blastp",
                "-task", "blastp-short",
                "-query", query_path,
                "-db", db_prefix,
                "-outfmt", "6 qseqid sseqid pident length qlen evalue bitscore",
                "-max_target_seqs", "5",
                "-out", out_path,
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return results

        qlen_map = {qid: len(seq) for qid, seq in seqs.items()}
        best_bitscore: dict[str, float] = {}
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 7:
                    continue
                qseqid, sseqid, pident, length, qlen, evalue, bitscore = parts
                bitscore_f = float(bitscore)
                if qseqid not in best_bitscore or bitscore_f > best_bitscore[qseqid]:
                    best_bitscore[qseqid] = bitscore_f
                    results[qseqid] = {
                        "identity": float(pident),
                        "coverage": round(int(length) / max(qlen_map.get(qseqid, 1), 1), 3),
                        "subject": sseqid,
                        "length": int(length),
                        "qlen": int(qlen),
                        "evalue": float(evalue),
                    }
        return results
    finally:
        try:
            os.unlink(query_path)
        except OSError:
            pass
        try:
            os.unlink(out_path)
        except OSError:
            pass


if __name__ == "__main__":
    import sys

    if not blast_available():
        print("blastp not found on PATH.")
        sys.exit(1)
    demo = {"demo1": "KLLKLLKLWKK", "demo2": "ACDEFGHIKLMNPQRSTVWY"}
    for qid, hit in run_blastp_short(demo).items():
        print(qid, hit)
