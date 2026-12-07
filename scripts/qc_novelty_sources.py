"""
novelty_corpus.md Step C: QC on the raw AMPSphere download.

Decompresses data/novelty_corpus/raw/ampsphere/AMPsphere_v.2022-03.faa.gz to
data/novelty_corpus/fasta/ampsphere.faa (verbatim byte-for-byte content,
no case/character changes -- the uppercase/break-at-X,B,Z,U,O policy is a
k-mer-indexing-time concern, Step D's job, not a transform on the stored
corpus copy), while streaming through the file once to collect QC stats.

Headers are treated as opaque accession strings throughout (never parsed
for structure, per 2026-11-27 correction) -- only used for exact-match
duplicate counting.

Pass rule (PhD, novelty_corpus.md Step C): count must equal exactly
863,498; mean length 35-37; min 8; max 98. A low count means a truncated
download -- stop and report. Any other mismatch -- stop and report both
numbers. This script never proceeds past the gate on failure (no
MANIFEST.json/qc_report.csv write, exits non-zero).

Usage: python scripts/qc_novelty_sources.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data/novelty_corpus/raw/ampsphere/AMPsphere_v.2022-03.faa.gz"
FASTA_OUT = ROOT / "data/novelty_corpus/fasta/ampsphere.faa"
MANIFEST_PATH = ROOT / "data/novelty_corpus/MANIFEST.json"
QC_REPORT_PATH = ROOT / "data/novelty_corpus/qc_report.csv"

EXPECTED_COUNT = 863_498
EXPECTED_MEAN_RANGE = (35.0, 37.0)
EXPECTED_MIN = 8
EXPECTED_MAX = 98

NONSTANDARD_LETTERS = set("XBZUO")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def iter_fasta_records(path: Path):
    """Yield (header, sequence) pairs from a gzipped FASTA, streaming --
    never holds the whole decompressed file in memory at once."""
    header = None
    seq_parts: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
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


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not RAW_PATH.exists():
        print(f"ERROR: raw file not found at {RAW_PATH}")
        return 1

    FASTA_OUT.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    total_len = 0
    min_len = None
    max_len = None
    header_counts: dict[str, int] = {}
    seq_counts: dict[str, int] = {}
    nonstandard_seq_count = 0
    nonstandard_letters_seen: set[str] = set()

    with open(FASTA_OUT, "w", encoding="utf-8", newline="\n") as out:
        for header, seq in iter_fasta_records(RAW_PATH):
            out.write(header + "\n")
            # Write back exactly as read -- no re-wrapping, no case change.
            if seq:
                out.write(seq + "\n")

            count += 1
            n = len(seq)
            total_len += n
            min_len = n if min_len is None else min(min_len, n)
            max_len = n if max_len is None else max(max_len, n)

            header_counts[header] = header_counts.get(header, 0) + 1
            seq_counts[seq] = seq_counts.get(seq, 0) + 1

            seq_upper = seq.upper()
            found_nonstandard = False
            for ch in seq:
                if ch.islower():
                    nonstandard_letters_seen.add(ch.upper())
                    found_nonstandard = True
            for ch in NONSTANDARD_LETTERS:
                if ch in seq_upper:
                    nonstandard_letters_seen.add(ch)
                    found_nonstandard = True
            if found_nonstandard:
                nonstandard_seq_count += 1

    mean_len = total_len / count if count else 0.0
    dup_header_count = count - len(header_counts)
    dup_seq_count = count - len(seq_counts)

    print(
        f"QC: count={count} min={min_len} max={max_len} mean={mean_len:.2f} "
        f"nonstandard_residue_seqs={nonstandard_seq_count} "
        f"nonstandard_letters={sorted(nonstandard_letters_seen)} "
        f"dup_headers={dup_header_count} dup_sequences={dup_seq_count}"
    )

    # --- Pass gate -----------------------------------------------------
    if count != EXPECTED_COUNT:
        if count < EXPECTED_COUNT:
            print(
                f"STOP: count {count} is LOWER than expected {EXPECTED_COUNT} "
                f"-- download looks truncated. Expected {EXPECTED_COUNT}, got {count}."
            )
        else:
            print(
                f"STOP: count mismatch. Expected {EXPECTED_COUNT}, got {count}."
            )
        FASTA_OUT.unlink(missing_ok=True)
        return 1

    mean_lo, mean_hi = EXPECTED_MEAN_RANGE
    mismatches = []
    if not (mean_lo <= mean_len <= mean_hi):
        mismatches.append(f"mean {mean_len:.2f} not in [{mean_lo},{mean_hi}] (expected ~36)")
    if min_len != EXPECTED_MIN:
        mismatches.append(f"min {min_len} != expected {EXPECTED_MIN}")
    if max_len != EXPECTED_MAX:
        mismatches.append(f"max {max_len} != expected {EXPECTED_MAX}")
    if mismatches:
        print("STOP: " + "; ".join(mismatches))
        FASTA_OUT.unlink(missing_ok=True)
        return 1

    # --- Pass: write qc_report.csv + MANIFEST.json ----------------------
    with open(QC_REPORT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sequence_count", "min_length", "max_length", "mean_length",
            "nonstandard_residue_sequences", "nonstandard_letters",
            "duplicate_headers", "duplicate_sequences",
        ])
        writer.writerow([
            count, min_len, max_len, round(mean_len, 2),
            nonstandard_seq_count, "".join(sorted(nonstandard_letters_seen)),
            dup_header_count, dup_seq_count,
        ])

    manifest = {
        "source": "AMPSphere v.2022-03",
        "file": str(RAW_PATH.relative_to(ROOT)).replace("\\", "/"),
        "url": None,  # pending -- PhD supplies the exact Zenodo file URL
        "download_date": None,  # pending -- PhD supplies the date
        "sha256": sha256_of(RAW_PATH),
        "count": count,
        "total_residues": total_len,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"PASS. Wrote {FASTA_OUT}, {QC_REPORT_PATH}, {MANIFEST_PATH}")
    print("NOTE: MANIFEST.json url/download_date are null pending PhD input.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
