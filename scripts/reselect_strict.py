"""
Ad hoc follow-up to Step H: re-select the final 5 from the 8 candidates
accepted in the real 30-attempt run (scripts/batch_h_run6.log /
results/novel_batch.xlsx), this time enforcing NOVELTY_REL_RUN at 0.3 and a
BLAST identity cutoff of 70% with coverage >= 80% as hard filters on the
final selection -- not live during generation, just applied retrospectively
to the already-accepted pool, per the PhD's explicit request. No rule is
relaxed: a candidate failing either filter is dropped outright, and if a
length bin ends up with no surviving candidate, this script says so rather
than backfilling with a candidate that fails a filter.

The 8 accepted sequences + their requested bins are hardcoded from the
30-attempt run's log -- not re-generated (this is a filter-only exercise on
already-accepted output, and the PhD asked for "the final selection only").

Usage: python scripts/reselect_strict.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["NOVELTY_MODE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(override=True)

import pandas as pd

from backend.agent import ACTIVITY_PRESET_MAP, _pick_reference
from backend.novelty import build_reference_set, shared_run_against
from backend.rag.peptide_retriever import search_similar_peptides
from scripts.blast_check import run_blastp_short
from scripts.generate_novel_batch import build_task, rel_run_fraction, select_final_five

STRICT_REL_RUN_THRESHOLD = 0.3
STRICT_BLAST_MIN_IDENT = 70.0
STRICT_BLAST_MIN_COV = 0.8

# From scripts/batch_h_run6.log (the completed 30-attempt run), in
# chronological attempt order.
ACCEPTED = [
    ("KLLKLGANTSKI", (10, 15)),
    ("KSTNFQLFLLYLLGTKNISA", (16, 25)),
    ("GIGKQGTISTIWAKGSANTVNMQNLGLQFS", (26, 35)),
    ("GIGKLITFNKATMSGGGFQWGGSWLNMIAVTNVTTQSNSSAQQ", (36, 50)),
    ("AIGRFLQSARKF", (10, 15)),
    ("KFLHFSNNWAMITSLGQTGK", (16, 25)),
    ("GRVLMANTTWQAVKTLISFSSGMQNNGGLI", (26, 35)),
    ("LHINKGTKNISA", (10, 15)),
]

OUT_XLSX = ROOT / "results" / "novel_batch_strict.xlsx"


def main() -> None:
    preset = ACTIVITY_PRESET_MAP["anti-bacterial"]

    rows = []
    for seq, (lo, hi) in ACCEPTED:
        task = build_task(lo, hi)
        reference = _pick_reference(
            preset, task["length"], task["charge"], task["hydrophobicity"],
            length_min=lo, length_max=hi,
        )
        rag = search_similar_peptides(task, top_k=5)
        refs = build_reference_set(reference, preset, rag)
        run, ref = shared_run_against(seq, refs)
        rows.append({
            "Sequence": seq,
            "Requested range": f"{lo}-{hi}",
            "Longest shared run": run,
            "Shared with": ref,
            "Rel run fraction": round(rel_run_fraction(run, len(seq)), 3),
        })

    hits = run_blastp_short({r["Sequence"]: r["Sequence"] for r in rows})
    for r in rows:
        hit = hits.get(r["Sequence"])
        r["BLAST identity %"] = hit["identity"] if hit else ""
        r["BLAST coverage"] = hit["coverage"] if hit else ""
        r["BLAST subject"] = hit["subject"] if hit else ""

    print("All 8 accepted candidates (rel-run fraction + BLAST):")
    for r in rows:
        print(f"  {r['Sequence']:<46} bin={r['Requested range']:<6} "
              f"relrun={r['Rel run fraction']:.3f} ({r['Longest shared run']!r} vs {r['Shared with']!r})  "
              f"BLAST id={r['BLAST identity %']}% cov={r['BLAST coverage']} subj={r['BLAST subject']}")

    survivors, dropped = [], []
    for r in rows:
        fails = []
        if r["Rel run fraction"] > STRICT_REL_RUN_THRESHOLD:
            fails.append(f"NOVELTY_REL_RUN: {r['Rel run fraction']:.1%} > {STRICT_REL_RUN_THRESHOLD:.0%}")
        ident, cov = r["BLAST identity %"], r["BLAST coverage"]
        if ident != "" and ident >= STRICT_BLAST_MIN_IDENT and cov != "" and cov >= STRICT_BLAST_MIN_COV:
            fails.append(
                f"BLAST: {ident}% identity, {cov} coverage >= "
                f"{STRICT_BLAST_MIN_IDENT:.0f}%/{STRICT_BLAST_MIN_COV:.0%}"
            )
        if fails:
            dropped.append((r, fails))
        else:
            survivors.append(r)

    print()
    print(f"Dropped by strict filters ({len(dropped)}/{len(rows)}):")
    for r, fails in dropped:
        print(f"  {r['Sequence']} (bin {r['Requested range']}): {'; '.join(fails)}")

    final = select_final_five(survivors)
    for i, row in enumerate(final):
        others = [f["Sequence"] for f in final if f is not row]
        from backend.novelty import max_pairwise_identity
        row["Max identity to batch"] = round(max_pairwise_identity(row["Sequence"], others), 3) if others else 0.0

    bins_covered = {r["Requested range"] for r in final}
    all_bins = {"10-15", "16-25", "26-35", "36-50"}
    missing_bins = sorted(all_bins - bins_covered)
    leftover = [r["Sequence"] for r in survivors if r not in final]

    print()
    print(f"Reselected final {len(final)}/5 (one per bin + one more, from survivors only):")
    for r in final:
        print(f"  {r['Sequence']} (bin {r['Requested range']})")
    print(f"Bins with NO surviving candidate: {missing_bins if missing_bins else 'none -- all 4 bins covered'}")
    print(f"Leftover survivors not selected: {leftover if leftover else 'none'}")

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    columns = ["Sequence", "Requested range", "Longest shared run", "Shared with",
               "Rel run fraction", "BLAST identity %", "BLAST coverage", "BLAST subject",
               "Max identity to batch"]
    pd.DataFrame(final, columns=columns).to_excel(OUT_XLSX, index=False)
    print(f"\nWrote {OUT_XLSX}")


if __name__ == "__main__":
    main()
