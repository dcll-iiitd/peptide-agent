"""
novelty_corpus.md Step G: local BLAST setup.

Checks BLAST+ is installed (makeblastdb -version). If not, prints a message
and stops -- the PhD installs it, this script does not attempt to fetch or
install anything.

Builds one combined protein FASTA (AMPSphere + our 105,510-peptide dataset)
at data/novelty_corpus/fasta/combined.faa, then makeblastdb's it into a
local BLAST database at data/novelty_corpus/blastdb/combined.* -- both
paths are under data/novelty_corpus/, already gitignored in full.

Headers are kept opaque (never parsed for internal structure), same policy
as the rest of novelty_corpus.md:
  - AMPSphere: its own ">AMP... | SPHERE-..." header, used as-is.
  - dataset: ">dataset:{task_id}" (task_id is already an opaque string in
    data/peptides_with_length.jsonl).

Local only. No web BLAST, no network calls.

Usage: python scripts/build_blast_db.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AMPSPHERE_FASTA = ROOT / "data/novelty_corpus/fasta/ampsphere.faa"
DATASET_JSONL = ROOT / "data/peptides_with_length.jsonl"
COMBINED_FASTA = ROOT / "data/novelty_corpus/fasta/combined.faa"
BLASTDB_DIR = ROOT / "data/novelty_corpus/blastdb"
BLASTDB_PREFIX = BLASTDB_DIR / "combined"


def check_blast_installed() -> bool:
    exe = shutil.which("makeblastdb")
    if not exe:
        return False
    try:
        out = subprocess.run(
            ["makeblastdb", "-version"], capture_output=True, text=True, timeout=10
        )
        return out.returncode == 0
    except Exception:
        return False


def build_combined_fasta() -> int:
    """Writes COMBINED_FASTA, returns the number of sequences written."""
    n = 0
    with open(COMBINED_FASTA, "w", encoding="utf-8") as out:
        with open(AMPSPHERE_FASTA, "r", encoding="utf-8") as f:
            for line in f:
                out.write(line if line.endswith("\n") else line + "\n")
        with open(AMPSPHERE_FASTA, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(">"):
                    n += 1

        with open(DATASET_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                seq = row.get("sequence", "")
                task_id = row.get("task_id", "")
                if not seq:
                    continue
                out.write(f">dataset:{task_id}\n{seq}\n")
                n += 1
    return n


def main() -> int:
    if not check_blast_installed():
        print(
            "STOP: BLAST+ (makeblastdb) is not installed or not on PATH. "
            "Install BLAST+ first; this script will not attempt to install it."
        )
        return 1

    out = subprocess.run(["makeblastdb", "-version"], capture_output=True, text=True)
    print(out.stdout.strip())

    if not AMPSPHERE_FASTA.exists():
        print(f"ERROR: {AMPSPHERE_FASTA} not found -- run Step C first.")
        return 1
    if not DATASET_JSONL.exists():
        print(f"ERROR: {DATASET_JSONL} not found.")
        return 1

    COMBINED_FASTA.parent.mkdir(parents=True, exist_ok=True)
    BLASTDB_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Building combined FASTA at {COMBINED_FASTA} (AMPSphere + dataset)...")
    n = build_combined_fasta()
    size_mb = COMBINED_FASTA.stat().st_size / (1024 * 1024)
    print(f"Wrote {n} sequences, {size_mb:.1f} MB.")

    print(f"Running makeblastdb -> {BLASTDB_PREFIX} ...")
    result = subprocess.run(
        [
            "makeblastdb",
            "-in", str(COMBINED_FASTA),
            "-dbtype", "prot",
            "-out", str(BLASTDB_PREFIX),
            "-title", "AMPSphere+dataset combined (novelty_corpus.md Step G)",
        ],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print("makeblastdb FAILED:")
        print(result.stderr)
        return 1

    print(f"BLAST database ready at {BLASTDB_PREFIX}.*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
