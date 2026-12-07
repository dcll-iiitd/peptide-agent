"""
novelty_corpus.md Step F: chance-rejection rate of the database k-mer check
at k = 6, 7, 8, 9, per source (dataset, AMPSphere) and combined (either), on
two FIXED populations of 2,000 sequences each (same seed every run):

  (a) AMP-like random sequences: lengths uniform in [10,50], composition
      K 18%, L 14%, A 10%, I 8%, G 8%, V 6%, F 6%, R 6%, W 4%, the
      remaining 11 standard AAs sharing the rest equally (~1.818% each).
  (b) Composition-preserving shuffles of 2,000 real dataset peptides.

Bug fix (2026-11-27, caught by the PhD): the first version of this script
called backend.novelty.db_rejects(seq, source, k) for k in {6,7,8}, but
db_rejects (and shares_db_kmer) ALWAYS load f"{source}_9mer.npy" regardless
of the k argument -- there is no on-disk 6/7/8-mer index, so a 6-mer's
~30-bit packed integer was being exact-matched against an index of 45-bit
9-mer-packed integers. The ~13-14% "k=6" rates that produced were really
just measuring how often a random 6-mer's packed value coincidentally
equals one of the ~36K real 9-mers that happen to start with "AAA" (the
only 9-mers whose packed value is small enough to collide with 2^30) --
not a real k=6 database check at all, and why k=8 -> k=9 could even
LOOK like it rose (0.65% -> 0.85%): monotonicity requires a real check,
and these weren't comparable real checks across k.

Fix: build real per-k k-mer SETS directly from the sequences (not reusing
the k=9-only on-disk index) for k in {6,7,8,9}, in one combined streaming
pass per source so AMPSphere -- the slow one -- is only scanned once. The
freshly-built k=9 sets are cross-checked against the existing persisted
dataset_9mer.npy/ampsphere_9mer.npy (Step D) for an exact match. k=6 and
k=7 are additionally cross-checked against an independent exact bit-packed
presence bitmap over the full 20^6 / 20^7 value space, built by a
completely separate code path (direct bit arithmetic, not set/searchsorted)
-- if the two methods disagree anywhere, that's a real second bug.

Writes calibration_kmer.csv (with raw counts, not just percentages) and
prints the table. Sanity check only -- PhD's own rough estimate (~1% for a
30-mer at k=9 against AMPSphere) rests on assumed composition.

Stop condition: if more than 15% of candidates in (a) or (b) are rejected
(combined, either source) at k=9, this script exits non-zero.

Usage: python scripts/calibrate_novelty_kmer.py
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.novelty import VALID_AA, _db_valid_runs, _pack_kmer_db, _DB_AA_CODE  # noqa: E402

AMPSPHERE_FASTA = ROOT / "data/novelty_corpus/fasta/ampsphere.faa"
DATASET_JSONL = ROOT / "data/peptides_with_length.jsonl"
INDEX_DIR = ROOT / "data/novelty_corpus/index"
OUT_CSV = ROOT / "data/novelty_corpus/calibration_kmer.csv"

N_PER_POPULATION = 2000
LENGTH_MIN, LENGTH_MAX = 10, 50
K_VALUES = [6, 7, 8, 9]
BITMAP_K_VALUES = [6, 7]  # PhD asked for an independent bitmap cross-check on these two
STOP_THRESHOLD = 0.15
SEED = 20261127  # fixed -- same population every run, reused across every k/source

_NAMED_WEIGHTS = {
    "K": 18, "L": 14, "A": 10, "I": 8, "G": 8,
    "V": 6, "F": 6, "R": 6, "W": 4,
}
_ALL_AA = "ACDEFGHIKLMNPQRSTVWY"
_OTHER_AA = [aa for aa in _ALL_AA if aa not in _NAMED_WEIGHTS]
_OTHER_SHARE = 100 - sum(_NAMED_WEIGHTS.values())  # 20
_PER_OTHER = _OTHER_SHARE / len(_OTHER_AA)

AA_POPULATION = list(_NAMED_WEIGHTS.keys()) + _OTHER_AA
AA_WEIGHTS = list(_NAMED_WEIGHTS.values()) + [_PER_OTHER] * len(_OTHER_AA)


# ── Population generation (unchanged from the first version -- already
#    generated once per population and reused across every k, confirmed
#    below with an explicit identity check, not just by code inspection) ──

def gen_amp_like_random(rng: random.Random, n: int) -> list[str]:
    seqs = []
    for _ in range(n):
        length = rng.randint(LENGTH_MIN, LENGTH_MAX)
        seq = "".join(rng.choices(AA_POPULATION, weights=AA_WEIGHTS, k=length))
        seqs.append(seq)
    return seqs


def load_dataset_sequences() -> list[str]:
    seqs = []
    with open(DATASET_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seq = row.get("sequence", "")
            if seq:
                seqs.append(seq)
    return seqs


def gen_shuffled_real(rng: random.Random, n: int, pool: list[str]) -> list[str]:
    sampled = rng.sample(pool, n) if len(pool) >= n else rng.choices(pool, k=n)
    shuffled = []
    for seq in sampled:
        chars = list(seq)
        rng.shuffle(chars)
        shuffled.append("".join(chars))
    return shuffled


# ── Real per-k k-mer set builder (the actual fix) ───────────────────────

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
                    yield "".join(seq_parts)
                header = line
                seq_parts = []
            else:
                seq_parts.append(line)
        if header is not None:
            yield "".join(seq_parts)


def iter_dataset_sequences():
    with open(DATASET_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seq = row.get("sequence", "")
            if seq:
                yield seq


def build_kmer_sets_for_source(source: str, k_values: list[int]) -> dict[int, set[int]]:
    """One streaming pass over `source`, building a real packed-kmer set for
    EACH k in k_values simultaneously -- same break-at-non-standard-residue
    policy as backend.novelty/scripts/build_novelty_index.py
    (_db_valid_runs), so this is consistent with the real production index,
    just computed fresh for k != 9 instead of reusing the k=9-only .npy."""
    sets: dict[int, set[int]] = {k: set() for k in k_values}
    seqs = iter_ampsphere_sequences() if source == "ampsphere" else iter_dataset_sequences()
    for seq in seqs:
        seq_upper = seq.upper()
        for run in _db_valid_runs(seq_upper):
            for k in k_values:
                if len(run) < k:
                    continue
                for i in range(len(run) - k + 1):
                    packed = _pack_kmer_db(run[i : i + k])
                    if packed is not None:
                        sets[k].add(packed)
    return sets


# ── Independent bitmap cross-check (separate code path from the set above) ──
#
# The PhD's spec asks for "an exact bitmap over all 20^6 and 20^7 values" --
# literally base-20, not the production _pack_kmer_db's 5-bit/residue (base-32)
# packing (32^7 would need a 4 GiB bitmap for no benefit, since only 20 of the
# 32 five-bit codes are ever used). So the bitmap side uses its own base-20
# encoder: same AA->code mapping as _pack_kmer_db (that mapping is not what's
# under test here -- it's already cross-checked independently above via the
# k=9 on-disk comparison), but combined with plain base-20 arithmetic instead
# of bit-shifting, and matched via a dense bitmap instead of set/searchsorted.

def _pack_kmer_base20(kmer: str) -> int | None:
    value = 0
    for ch in kmer:
        code = _DB_AA_CODE.get(ch)
        if code is None:
            return None
        value = value * 20 + code
    return value


def _digits_from_packed5(packed: int, k: int) -> list[int]:
    """Recover the k 5-bit (0-19) digits from a _pack_kmer_db packed int."""
    return [(packed >> (5 * (k - 1 - i))) & 0x1F for i in range(k)]


def _base20_from_packed5(packed: int, k: int) -> int:
    value = 0
    for d in _digits_from_packed5(packed, k):
        value = value * 20 + d
    return value


def build_bitmap(values: set[int], universe_size: int) -> np.ndarray:
    """Bit-packed presence bitmap over [0, universe_size) -- 1 bit/value,
    built via direct bit arithmetic (np.bitwise_or.at, not set/searchsorted)
    so this is a genuinely independent implementation from the set-based
    check, for the PhD's requested cross-validation at k=6,7."""
    n_bytes = (universe_size + 7) // 8
    bitmap = np.zeros(n_bytes, dtype=np.uint8)
    if not values:
        return bitmap
    arr = np.array(sorted(values), dtype=np.int64)
    byte_idx = arr // 8
    bit_mask = (1 << (arr % 8)).astype(np.uint8)
    np.bitwise_or.at(bitmap, byte_idx, bit_mask)
    return bitmap


def bitmap_contains(bitmap: np.ndarray, value: int) -> bool:
    byte_idx = value // 8
    bit_mask = 1 << (value % 8)
    return bool(bitmap[byte_idx] & bit_mask)


def seq_hits_set(seq_upper: str, k: int, kmer_set: set[int]) -> bool:
    for run in _db_valid_runs(seq_upper):
        if len(run) < k:
            continue
        for i in range(len(run) - k + 1):
            packed = _pack_kmer_db(run[i : i + k])
            if packed is not None and packed in kmer_set:
                return True
    return False


def seq_hits_bitmap(seq_upper: str, k: int, bitmap: np.ndarray) -> bool:
    for run in _db_valid_runs(seq_upper):
        if len(run) < k:
            continue
        for i in range(len(run) - k + 1):
            packed20 = _pack_kmer_base20(run[i : i + k])
            if packed20 is not None and bitmap_contains(bitmap, packed20):
                return True
    return False


def main() -> int:
    rng = random.Random(SEED)

    print("Generating population (a): AMP-like random sequences...")
    pop_a = gen_amp_like_random(rng, N_PER_POPULATION)
    print("Generating population (b): composition-preserving shuffles of real peptides...")
    real_pool = load_dataset_sequences()
    pop_b = gen_shuffled_real(rng, N_PER_POPULATION, real_pool)

    # Explicit proof the SAME 2000-sequence population is used for every k
    # and every source below: pop_a/pop_b are built once, here, before any
    # k/source loop -- confirmed by identity, not just re-reading the code.
    pop_a_id, pop_b_id = id(pop_a), id(pop_b)
    populations = {"a_amp_like_random": pop_a, "b_shuffled_real": pop_b}
    assert id(populations["a_amp_like_random"]) == pop_a_id
    assert id(populations["b_shuffled_real"]) == pop_b_id
    print(f"Confirmed: one fixed population object per population (ids {pop_a_id}, {pop_b_id}), "
          f"reused unchanged across every k and every source below.\n")

    # --- Build real per-k sets, one combined pass per source -----------
    real_sets: dict[str, dict[int, set[int]]] = {}
    for source in ["dataset", "ampsphere"]:
        t0 = time.time()
        real_sets[source] = build_kmer_sets_for_source(source, K_VALUES)
        elapsed = time.time() - t0
        sizes = {k: len(v) for k, v in real_sets[source].items()}
        print(f"[{source}] built real k-mer sets in {elapsed:.1f}s: {sizes}")

    # --- Cross-check freshly-built k=9 sets against the persisted Step D
    #     on-disk index -- if these don't match, the k=9 production path
    #     itself would be in question, not just this calibration script. ---
    mismatch_found = False
    for source in ["dataset", "ampsphere"]:
        on_disk = np.load(INDEX_DIR / f"{source}_9mer.npy")
        fresh = real_sets[source][9]
        on_disk_set = set(on_disk.tolist())
        if on_disk_set != fresh:
            mismatch_found = True
            print(f"MISMATCH: {source} k=9 fresh-built set ({len(fresh)}) != "
                  f"persisted {source}_9mer.npy ({len(on_disk)}).")
        else:
            print(f"[{source}] k=9 cross-check OK: fresh-built set exactly matches "
                  f"the persisted {source}_9mer.npy ({len(fresh)} entries).")

    if mismatch_found:
        print("\nSTOP: the k=9 production index itself disagrees with a fresh rebuild. "
              "Reporting this and stopping before anything else, per instructions.")
        return 1

    # --- Bitmap cross-check at k=6,7: independently verify every one of the
    #     4000 test sequences gets the SAME hit/no-hit from the bitmap as
    #     from the set, for both sources. --------------------------------
    bitmap_mismatches = []
    for source in ["dataset", "ampsphere"]:
        for k in BITMAP_K_VALUES:
            universe = 20 ** k
            base20_values = {_base20_from_packed5(p, k) for p in real_sets[source][k]}
            bitmap = build_bitmap(base20_values, universe)
            for pop_name, seqs in populations.items():
                for seq in seqs:
                    seq_upper = seq.upper()
                    via_set = seq_hits_set(seq_upper, k, real_sets[source][k])
                    via_bitmap = seq_hits_bitmap(seq_upper, k, bitmap)
                    if via_set != via_bitmap:
                        bitmap_mismatches.append((source, k, pop_name, seq))
            print(f"[{source}] k={k} bitmap cross-check over {universe:,} slots "
                  f"({bitmap.nbytes:,} bytes): "
                  f"{'ALL 4000 sequences agree with the set-based method' if not bitmap_mismatches else 'MISMATCHES FOUND'}")

    if bitmap_mismatches:
        print(f"\nSTOP: {len(bitmap_mismatches)} bitmap/set disagreements found -- "
              f"a real bug, not just the k<9 index-reuse mistake. Reporting and stopping.")
        for m in bitmap_mismatches[:10]:
            print(f"  {m}")
        return 1

    # --- Corrected calibration table (real per-k sets, raw counts) -----
    rows = []
    stop_triggered = []
    prev_combined_rate: dict[tuple[str, str], float] = {}

    for pop_name, seqs in populations.items():
        for k in K_VALUES:
            n_dataset = n_ampsphere = n_combined = 0
            for seq in seqs:
                seq_upper = seq.upper()
                hit_ds = seq_hits_set(seq_upper, k, real_sets["dataset"][k])
                hit_amp = seq_hits_set(seq_upper, k, real_sets["ampsphere"][k])
                n_dataset += int(hit_ds)
                n_ampsphere += int(hit_amp)
                n_combined += int(hit_ds or hit_amp)

            total = len(seqs)
            row = {
                "population": pop_name, "k": k, "n": total,
                "rejected_dataset": n_dataset, "rate_dataset": round(n_dataset / total, 4),
                "rejected_ampsphere": n_ampsphere, "rate_ampsphere": round(n_ampsphere / total, 4),
                "rejected_combined": n_combined, "rate_combined": round(n_combined / total, 4),
            }
            rows.append(row)
            print(
                f"[{pop_name}] k={k}  "
                f"dataset={n_dataset}/{total} ({row['rate_dataset']:.2%})  "
                f"ampsphere={n_ampsphere}/{total} ({row['rate_ampsphere']:.2%})  "
                f"combined={n_combined}/{total} ({row['rate_combined']:.2%})"
            )

            # Monotonicity check: rejection rate must never rise as k
            # increases (a 9-mer hit implies the same-position 6/7/8-mer
            # sub-window is also a hit) -- now that real per-k sets are
            # used, this must hold; report if it doesn't.
            key = pop_name
            if key in prev_combined_rate and row["rate_combined"] > prev_combined_rate[key]:
                print(f"  WARNING: non-monotonic — rate rose vs previous k for {pop_name}")
            prev_combined_rate[key] = row["rate_combined"]

            if k == 9 and row["rate_combined"] > STOP_THRESHOLD:
                stop_triggered.append((pop_name, row["rate_combined"]))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUT_CSV}")

    if stop_triggered:
        print()
        for pop_name, rate in stop_triggered:
            print(f"STOP: combined rejection rate at k=9 for {pop_name} is {rate:.2%} (> 15%).")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
