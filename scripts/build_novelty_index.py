"""
novelty_corpus.md Step D: pack every 9-mer from each source into an int64
(5 bits/residue, 45 bits, no hashing) and save one sorted unique .npy per
source, memory-mappable and queryable with np.searchsorted.

Source order (PhD, 2026-11-27 correction): dataset first, AMPSphere second.
This is the order Step E's shares_db_kmer will check in -- first match wins
for the logged source, but Step E also needs to know whether the *other*
source matches too, so this script reports both sets' membership for the
coverage check rather than short-circuiting.

Non-standard-residue policy (default, confirmed by PhD): uppercase any
lowercase letters; break k-mer windows at X, B, Z, U, O (and, defensively,
any other character outside the 20 standard AAs) -- a window is only
generated from a maximal run of valid letters, never spanning a bad
character. Reports how many windows this removes vs. the naive (no-break)
window count, separately from the unique/duplicate reduction of building a
set.

Headers/task_ids are stored and compared as opaque accession strings only
(never parsed for internal structure).

Usage: python scripts/build_novelty_index.py
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AMPSPHERE_FASTA = ROOT / "data/novelty_corpus/fasta/ampsphere.faa"
DATASET_JSONL = ROOT / "data/peptides_with_length.jsonl"
INDEX_DIR = ROOT / "data/novelty_corpus/index"

K = 9
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard AAs, index = 5-bit code
AA_CODE = {aa: i for i, aa in enumerate(AA_ORDER)}
STANDARD_AA = set(AA_ORDER)

# Source order matters for Step E's "log first match, note if other source
# also matches" rule -- dataset is checked first.
SOURCES = ["dataset", "ampsphere"]


def pack_kmer(kmer: str) -> int:
    """5 bits/residue, big-endian: value = sum(code(c_i) * 32**i) via shift."""
    value = 0
    for ch in kmer:
        value = (value << 5) | AA_CODE[ch]
    return value


def unpack_kmer(value: int, k: int = K) -> str:
    chars = []
    for _ in range(k):
        chars.append(AA_ORDER[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def valid_runs(seq: str):
    """Split seq (already uppercased) into maximal runs of standard-AA-only
    characters, breaking at any other character (X, B, Z, U, O, or
    anything else outside the 20 standard letters)."""
    run = []
    for ch in seq:
        if ch in STANDARD_AA:
            run.append(ch)
        else:
            if run:
                yield "".join(run)
                run = []
    if run:
        yield "".join(run)


def kmers_for_sequence(seq: str, k: int = K):
    """Yield packed k-mers for one sequence, honoring the break policy."""
    seq = seq.upper()
    for run in valid_runs(seq):
        for i in range(len(run) - k + 1):
            yield pack_kmer(run[i : i + k])


def iter_ampsphere_sequences():
    with open(AMPSPHERE_FASTA, "r", encoding="utf-8") as f:
        header = None
        seq_parts: list[str] = []
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_parts)
                header = line
                seq_parts = []
            else:
                seq_parts.append(line)
        if header is not None:
            yield header, "".join(seq_parts)


def iter_dataset_sequences():
    with open(DATASET_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seq = row.get("sequence", "")
            accession = row.get("task_id", "")
            if seq:
                yield accession, seq


def build_source_index(source: str):
    """Returns (sorted unique np.int64 array, naive_window_count,
    kept_window_count_before_dedup, raw_sequence_count)."""
    if source == "ampsphere":
        records = iter_ampsphere_sequences()
    elif source == "dataset":
        records = iter_dataset_sequences()
    else:
        raise ValueError(source)

    kmer_set: set[int] = set()
    naive_windows = 0
    kept_windows = 0
    n_seqs = 0

    for _accession, seq in records:
        n_seqs += 1
        seq_upper = seq.upper()
        naive_windows += max(0, len(seq_upper) - K + 1)
        for packed in kmers_for_sequence(seq_upper, K):
            kept_windows += 1
            kmer_set.add(packed)

    arr = np.array(sorted(kmer_set), dtype=np.int64)
    return arr, naive_windows, kept_windows, n_seqs


def find_accession_for_kmer(source: str, kmer: str) -> list[str]:
    """Step D's 'recover accession/header for a hit' capability -- a second
    pass over the source's sequences for an exact k-mer, returned as the
    opaque accession/header strings that contain it. Not used by this
    script's own run (nothing is being screened yet); exists for Step E to
    call once it exists."""
    kmer = kmer.upper()
    if source == "ampsphere":
        records = iter_ampsphere_sequences()
    elif source == "dataset":
        records = iter_dataset_sequences()
    else:
        raise ValueError(source)
    hits = []
    for accession, seq in records:
        if kmer in seq.upper():
            hits.append(str(accession))
    return hits


def main() -> int:
    if not AMPSPHERE_FASTA.exists():
        print(f"ERROR: {AMPSPHERE_FASTA} not found -- run Step C (qc_novelty_sources.py) first.")
        return 1
    if not DATASET_JSONL.exists():
        print(f"ERROR: {DATASET_JSONL} not found.")
        return 1

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    for source in SOURCES:
        t0 = time.time()
        arr, naive, kept, n_seqs = build_source_index(source)
        elapsed = time.time() - t0
        removed = naive - kept
        out_path = INDEX_DIR / f"{source}_9mer.npy"
        np.save(out_path, arr)
        arrays[source] = arr
        print(
            f"[{source}] sequences={n_seqs} naive_windows={naive} "
            f"kept_windows(after break policy)={kept} removed_by_break_policy={removed} "
            f"unique_9mers={len(arr)} ({elapsed:.1f}s) -> {out_path}"
        )

    # Coverage: how many AMPSphere 9-mers are NOT in the dataset's set.
    ampsphere_set = set(arrays["ampsphere"].tolist())
    dataset_set = set(arrays["dataset"].tolist())
    not_in_dataset = len(ampsphere_set - dataset_set)
    pct = 100 * not_in_dataset / max(len(ampsphere_set), 1)
    print(
        f"Coverage: {not_in_dataset}/{len(ampsphere_set)} AMPSphere 9-mers "
        f"({pct:.2f}%) are NOT in the 105,510-peptide dataset's 9-mer set."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
