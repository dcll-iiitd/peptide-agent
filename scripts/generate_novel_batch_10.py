"""
Ad hoc follow-up to Step H: generate 10 candidates that pass every filter
live (not retrospectively), with a specific length-bin distribution, for
the PhD to review today.

Differences from scripts/generate_novel_batch.py:

  - Target is 10 accepted candidates across FOUR length bins with explicit
    per-bin quotas: 10-15 x2, 16-25 x3, 26-35 x3, 36-50 x2. Bins are cycled
    in that fixed order, skipping any bin whose quota is already met, until
    either every quota is met or MAX_ATTEMPTS (120) is reached.
  - NOVELTY_REL_RUN (0.3) and a BLAST gate (>=70% identity AND >=80%
    coverage) are LIVE hard filters during generation here, not just a
    retrospective report.
  - THREE additional hard filters between already-accepted batch members
    (on top of the existing pairwise-identity<0.60 check): no shared run
    > 6 residues with any batch member, and no shared run > 30% of the
    shorter of the two peptides. All three are checked per already-accepted
    mate in check_batch_pairwise() below.
  - Per-attempt seed = attempt number. The gateway accepts a `seed` field
    (confirmed by a direct test against the OpenAI-compatible client), but
    backend/models.py's generate() doesn't expose one and is on the
    never-edit list. Instead of editing it, this script monkey-patches the
    *client instance's* `chat.completions.create` method at runtime --
    bound to this one Python process, invisible to models.py's own code,
    a no-op for every other caller. Confirmed working: a connectivity test
    showed the wrapped call reaching the real HTTP request with the
    injected seed before failing on an (unrelated) dead tunnel.
  - Incremental checkpointing: results/novel_batch_10.xlsx is rewritten
    after every single acceptance, so a mid-run crash/gateway outage never
    loses already-accepted candidates.
  - Per-attempt wall-clock time is recorded and reported.
  - A real gateway outage (preflight check, or 3 consecutive empty
    generations, or an exception agent.generate() doesn't swallow) stops
    the run immediately with an explicit message -- never retried silently.

classify_rejection() is reused unchanged from scripts/generate_novel_batch.py
for every single-candidate check (property rules, exact/RAG copy,
repetitive, shared-run-vs-reference <6, 9-mer-vs-db, BLAST gate,
NOVELTY_REL_RUN-vs-reference) -- called with accepted_seqs=[] so its own
(simpler) pairwise-identity check never fires; check_batch_pairwise() below
replaces it with the three-rule batch-diversity gate this run asks for.

Usage: python scripts/generate_novel_batch_10.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

os.environ["NOVELTY_MODE"] = "1"
os.environ["NOVELTY_REL_RUN"] = "1"
os.environ["NOVELTY_REL_RUN_THRESHOLD"] = "0.3"
os.environ["NOVELTY_BLAST_MIN_IDENT"] = "70"
os.environ["NOVELTY_BLAST_MIN_COV"] = "0.8"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(override=True)

import pandas as pd

from backend import models
from backend.agent import ACTIVITY_PRESET_MAP, PepForgeAgent, _pick_reference
from backend.novelty import build_reference_set, longest_shared_run, max_pairwise_identity, shared_run_against
from backend.rag.peptide_retriever import search_similar_peptides
from backend.rulebook import validate_sequence
from scripts.blast_check import blast_available, run_blastp_short
from scripts.generate_novel_batch import (
    ACTIVITY,
    BLAST_GATE,
    MAX_IDENTITY,
    PB_COMPONENT_KEYS,
    REL_RUN_THRESHOLD,
    build_task,
    classify_rejection,
    compute_charge,
    compute_gravy,
    compute_hydro_pct,
    db_status_str,
    preflight_gateway_check,
    preflight_novelty_index_check,
    rel_run_fraction,
)

TARGET_BY_BIN: dict[tuple[int, int], int] = {
    (10, 15): 2, (16, 25): 3, (26, 35): 3, (36, 50): 2,
}
BIN_ORDER = [(10, 15), (16, 25), (26, 35), (36, 50)]
TARGET_TOTAL = sum(TARGET_BY_BIN.values())
MAX_ATTEMPTS = 120
AGENT_MAX_RETRIES = 3
AGENT_THRESHOLD = 0.30
CONSECUTIVE_EMPTY_STOP = 3

OUT_DIR = ROOT / "results"
XLSX_PATH = OUT_DIR / "novel_batch_10.xlsx"
CSV_PATH = OUT_DIR / "novelty_report_10.csv"
TIMING_CSV_PATH = OUT_DIR / "novel_batch_10_timing.csv"

# Rulebook v3.0 Step H (.claude/rulebook_v3.md): stamped on every output
# row so a result can be traced to the gate version that produced it.
RULEBOOK_VERSION = "rulebook v3.0 (files dated 9 Dec 2026)"


# ---------------------------------------------------------------------------
# Per-attempt seed, injected by wrapping the client INSTANCE's bound method
# at runtime -- backend/models.py is never edited or re-imported differently;
# models.generate() calls client.chat.completions.create(**create_kwargs)
# exactly as before, it just happens to be a different callable object by
# the time it runs. Scoped to this process/script only.
#
# Also bounds every request to REQUEST_TIMEOUT_SECONDS: a prior run hit a
# dead tunnel mid-call and two attempts hung for 3,817s and 17,965s before
# the connection error finally surfaced -- the openai client's own
# retry/backoff on a Cloudflare 530 took far longer than any reasonable
# wait, which defeats "stop and tell me, don't retry silently" if the
# exception itself takes hours to raise. An explicit per-request timeout
# here (not in models.py) makes a dead gateway fail fast instead.
# ---------------------------------------------------------------------------
REQUEST_TIMEOUT_SECONDS = 60

_client = models._get_client()
_original_create = _client.chat.completions.create
_current_seed: dict[str, int | None] = {"value": None}


def _seeded_create(*args, **kwargs):
    kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
    if _current_seed["value"] is not None:
        kwargs.setdefault("seed", _current_seed["value"])
    return _original_create(*args, **kwargs)


_client.chat.completions.create = _seeded_create


def check_batch_pairwise(seq: str, accepted_seqs: list[str]) -> tuple[bool, str | None, str]:
    """Three rules against every already-accepted batch member: pairwise
    identity < 0.60 (reused from the base script's MAX_IDENTITY), shared
    run <= 6 residues, and shared run <= 30% of the shorter peptide. All
    three computed per-mate (not just against the globally-longest run)
    so the 30%-of-shorter-peptide denominator is always correct for the
    specific pair being compared."""
    seq_u = seq.upper()
    for mate in accepted_seqs:
        mate_u = mate.upper()
        ident = SequenceMatcher(None, seq_u, mate_u, autojunk=False).ratio()
        if ident >= MAX_IDENTITY:
            return False, "identity_to_batch", f"pairwise identity {ident:.2f} >= {MAX_IDENTITY:.2f} vs {mate!r}"
        run = longest_shared_run(seq_u, mate_u)
        if len(run) > 6:
            return False, "shared_run_to_batch", f"shares run {run!r} (len {len(run)}) > 6 with batch member {mate!r}"
        frac = len(run) / max(min(len(seq_u), len(mate_u)), 1)
        if frac > 0.30:
            return False, "rel_run_to_batch", (
                f"shares run {run!r} = {frac:.1%} of the shorter peptide (> 30%) with batch member {mate!r}"
            )
    return True, None, ""


def classify_rejection_v2(
    seq: str, reference: str, rag_examples: list[dict], refs: list[str], accepted_seqs: list[str],
) -> tuple[bool, str | None, str]:
    # accepted_seqs=[] here deliberately -- skips the base function's own
    # (simpler) identity-only pairwise check; check_batch_pairwise below is
    # the real gate for everything batch-diversity-related this run.
    ok, cat, detail = classify_rejection(seq, reference, rag_examples, refs, [], True, BLAST_GATE)
    if not ok:
        return ok, cat, detail
    return check_batch_pairwise(seq, accepted_seqs)


def save_progress(accepted_rows: list[dict], blast_ran: bool) -> None:
    """Rewrites results/novel_batch_10.xlsx with everything accepted SO
    FAR -- called after every single acceptance so a mid-run crash never
    loses already-accepted candidates."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for r in accepted_rows:
        r["Rulebook version"] = RULEBOOK_VERSION
    columns = [
        "Sequence", "Length", "Charge", "Hydro %", "GRAVY", "PeptideBLEU",
        *[f"PB_{k}" for k in PB_COMPONENT_KEYS],
        "Longest shared run (vs reference)", "Shared with",
        "Longest shared run (vs batch)", "Shared with (batch)", "Max identity to batch",
        "Rel run fraction", "Rulebook status", "Iterations",
        "Requested range", "Time (s)", "Rulebook version",
    ]
    if blast_ran:
        columns += ["BLAST identity %", "BLAST coverage", "BLAST subject"]
    pd.DataFrame(accepted_rows, columns=columns if accepted_rows else None).to_excel(XLSX_PATH, index=False)


def main() -> None:
    preflight_error = preflight_gateway_check()
    if preflight_error:
        print(f"STOP: gateway preflight check failed -- {preflight_error}")
        return

    novelty_preflight_error = preflight_novelty_index_check()
    if novelty_preflight_error:
        print(f"STOP: novelty preflight check failed -- {novelty_preflight_error}")
        return

    preset = ACTIVITY_PRESET_MAP[ACTIVITY]
    agent = PepForgeAgent(threshold=AGENT_THRESHOLD, max_retries=AGENT_MAX_RETRIES)

    remaining = dict(TARGET_BY_BIN)
    accepted_rows: list[dict] = []
    accepted_seqs: list[str] = []
    rejected_rows: list[dict] = []
    all_attempt_seqs: list[str] = []
    attempt_times: list[tuple[int, tuple[int, int], float]] = []

    attempts = 0
    bin_cycle_idx = 0
    consecutive_empty = 0
    stopped_early_reason = ""

    internal_rejections: Counter = Counter()
    batch_rejections: Counter = Counter()

    while attempts < MAX_ATTEMPTS and sum(remaining.values()) > 0:
        for _ in range(len(BIN_ORDER)):
            bin_ = BIN_ORDER[bin_cycle_idx % len(BIN_ORDER)]
            bin_cycle_idx += 1
            if remaining[bin_] > 0:
                break
        else:
            break
        length_min, length_max = bin_
        attempts += 1
        _current_seed["value"] = attempts  # seed = attempt number, per instruction

        task = build_task(length_min, length_max)
        charge_mid, hydro_mid = task["charge"], task["hydrophobicity"]
        reference = _pick_reference(
            preset, task["length"], charge_mid, hydro_mid,
            length_min=length_min, length_max=length_max,
        )
        rag_examples = search_similar_peptides(task, top_k=5)
        refs = build_reference_set(reference, preset, rag_examples)

        print(f"[{attempts}/{MAX_ATTEMPTS}] bin {length_min}-{length_max} "
              f"(remaining: {remaining}) seed={attempts}...", flush=True)
        t0 = time.time()
        try:
            result = agent.generate(task)
        except Exception as exc:
            stopped_early_reason = f"generate() raised at attempt {attempts}: {exc}"
            print(f"STOP: {stopped_early_reason}")
            break
        elapsed = time.time() - t0
        attempt_times.append((attempts, bin_, round(elapsed, 2)))
        seq = (result.sequence or "").upper()
        all_attempt_seqs.append(seq)

        consecutive_empty = consecutive_empty + 1 if not seq else 0

        for log_row in result.trace:
            if log_row.get("passed", False):
                continue
            t_seq = (log_row.get("sequence") or "")
            ok, cat, _ = classify_rejection(t_seq, reference, rag_examples, refs, [], False)
            internal_rejections[cat if not ok else "other_internal"] += 1

        validation = validate_sequence(seq, task) if seq else {"valid": False, "issues": ["empty sequence"]}
        run_ref, shared_with_ref = shared_run_against(seq, refs) if seq else ("", "")
        run_batch, shared_with_batch = shared_run_against(seq, accepted_seqs) if seq and accepted_seqs else ("", "")
        row = {
            "Sequence": seq,
            "Length": len(seq),
            "Charge": compute_charge(seq) if seq else "",
            "Hydro %": round(compute_hydro_pct(seq), 1) if seq else "",
            "GRAVY": round(compute_gravy(seq), 3) if seq else "",
            "PeptideBLEU": round(result.score, 4) if result.score is not None else "",
            "Longest shared run (vs reference)": run_ref,
            "Shared with": shared_with_ref,
            "Longest shared run (vs batch)": run_batch,
            "Shared with (batch)": shared_with_batch,
            "Rel run fraction": round(rel_run_fraction(run_ref, len(seq)), 3) if seq else "",
            "Rulebook status": "valid" if validation.get("valid") else "; ".join(validation.get("issues", [])),
            "Iterations": result.iterations,
            "Requested range": f"{length_min}-{length_max}",
            "Time (s)": round(elapsed, 1),
        }
        for key in PB_COMPONENT_KEYS:
            row[f"PB_{key}"] = round(result.components.get(key), 4) if key in result.components else ""

        ok, category, detail = classify_rejection_v2(seq, reference, rag_examples, refs, accepted_seqs)
        if ok:
            accepted_rows.append(row)
            accepted_seqs.append(seq)
            remaining[bin_] -= 1
            print(f"    ACCEPTED ({len(accepted_rows)}/{TARGET_TOTAL}): {seq} "
                  f"(len={len(seq)}, bleu={row['PeptideBLEU']}, {elapsed:.1f}s)")
            save_progress(accepted_rows, blast_ran=False)  # cheap intermediate save; BLAST columns added at the end
        else:
            row["Reason"] = detail
            rejected_rows.append(row)
            batch_rejections[category] += 1
            print(f"    rejected ({category}: {detail}): {seq!r} [{elapsed:.1f}s]")

        if consecutive_empty >= CONSECUTIVE_EMPTY_STOP:
            stopped_early_reason = (
                f"{consecutive_empty} consecutive empty generations at attempt {attempts} -- "
                f"gateway likely failed mid-run"
            )
            print(f"STOP: {stopped_early_reason}. Stopping rather than retrying silently.")
            break

    # Step G: BLAST on the final accepted set (already screened live by
    # BLAST_GATE at acceptance time -- recomputed here purely to populate
    # report columns, not to re-filter).
    blast_ran = False
    if blast_available() and accepted_rows:
        hits = run_blastp_short({r["Sequence"]: r["Sequence"] for r in accepted_rows})
        for r in accepted_rows:
            hit = hits.get(r["Sequence"])
            r["BLAST identity %"] = hit["identity"] if hit else ""
            r["BLAST coverage"] = hit["coverage"] if hit else ""
            r["BLAST subject"] = hit["subject"] if hit else ""
        blast_ran = True

    # Final pairwise columns over the COMPLETE accepted set (each row's
    # value during the loop only reflects batch members accepted BEFORE it).
    for i, row in enumerate(accepted_rows):
        others = [r["Sequence"] for j, r in enumerate(accepted_rows) if j != i]
        row["Max identity to batch"] = round(max_pairwise_identity(row["Sequence"], others), 3) if others else 0.0
        if others:
            run, mate = shared_run_against(row["Sequence"], others)
            row["Longest shared run (vs batch)"] = run
            row["Shared with (batch)"] = mate
        else:
            row["Longest shared run (vs batch)"] = ""
            row["Shared with (batch)"] = ""

    save_progress(accepted_rows, blast_ran)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        report_columns = [
            "Sequence", "Length", "Charge", "Hydro %", "GRAVY", "PeptideBLEU",
            "Longest shared run (vs reference)", "Shared with",
            "Longest shared run (vs batch)", "Shared with (batch)",
            "Rel run fraction", "Rulebook status", "Iterations",
            "Requested range", "Time (s)", "Reason", "Rulebook version",
        ]
        for row in rejected_rows:
            row["Rulebook version"] = RULEBOOK_VERSION
        writer = csv.DictWriter(f, fieldnames=report_columns)
        writer.writeheader()
        for row in rejected_rows:
            writer.writerow({k: row.get(k, "") for k in report_columns})

    with open(TIMING_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["attempt", "bin", "time_seconds"])
        for a, b, t in attempt_times:
            writer.writerow([a, f"{b[0]}-{b[1]}", t])

    # --- Reporting ---------------------------------------------------
    print()
    if stopped_early_reason:
        print(f"STOPPED EARLY: {stopped_early_reason}")
    print(f"Attempts used: {attempts}/{MAX_ATTEMPTS}")
    print(f"Accepted: {len(accepted_rows)}/{TARGET_TOTAL}")
    print("Per-bin result (target vs found):")
    for b in BIN_ORDER:
        found = TARGET_BY_BIN[b] - remaining[b]
        status = "OK" if remaining[b] == 0 else f"SHORT by {remaining[b]} -- could not fill within {MAX_ATTEMPTS} attempts"
        print(f"  {b[0]}-{b[1]}: target={TARGET_BY_BIN[b]} found={found}  [{status}]")

    c = Counter(all_attempt_seqs)
    non_empty = [s for s in all_attempt_seqs if s]
    print()
    print(f"Distinct non-empty sequences produced: {len(set(non_empty))} across {len(all_attempt_seqs)} attempts")
    print(f"Duplicate (repeat) instances among non-empty: {len(non_empty) - len(set(non_empty))}")
    print(f"Empty-sequence attempts: {all_attempt_seqs.count('')}")
    for seq, n in c.most_common():
        if n > 1:
            print(f"  {n}x  {seq!r}")

    print()
    print("Rejection-reason table (internal loop iterations vs. batch-stage attempts):")
    all_cats = sorted(set(internal_rejections) | set(batch_rejections))
    print(f"  {'reason':<26} {'internal':>10} {'batch-stage':>12} {'total':>8}")
    for cat in all_cats:
        i_n, b_n = internal_rejections.get(cat, 0), batch_rejections.get(cat, 0)
        print(f"  {cat:<26} {i_n:>10} {b_n:>12} {i_n + b_n:>8}")
    print(f"  {'TOTAL':<26} {sum(internal_rejections.values()):>10} {sum(batch_rejections.values()):>12}")

    print()
    print("Per-attempt timing:")
    for a, b, t in attempt_times:
        print(f"  attempt {a:>3}  bin {b[0]}-{b[1]:<3}  {t:>6.1f}s")
    if attempt_times:
        times = [t for _, _, t in attempt_times]
        print(f"  mean={sum(times)/len(times):.1f}s  min={min(times):.1f}s  max={max(times):.1f}s  total={sum(times):.1f}s")

    print()
    print("=== Final accepted batch -- full candidate table ===")
    for i, r in enumerate(accepted_rows, 1):
        print(f"\n[{i}] {r['Sequence']}")
        print(f"    length={r['Length']}  charge={r['Charge']:+d}  hydro%={r['Hydro %']} (A,I,L,M,F,W,V)  "
              f"GRAVY={r['GRAVY']}  PeptideBLEU={r['PeptideBLEU']}")
        print(f"    longest shared run vs references: {r['Longest shared run (vs reference)']!r} "
              f"vs {r['Shared with']!r}")
        print(f"    9-mer status: {db_status_str(r['Sequence'])}")
        print(f"    BLAST: identity={r.get('BLAST identity %', '')}%  coverage={r.get('BLAST coverage', '')}  "
              f"subject={r.get('BLAST subject', '')}")
        print(f"    max identity to rest of batch: {r['Max identity to batch']}")
        print(f"    longest shared run to any other batch member: {r['Longest shared run (vs batch)']!r} "
              f"vs {r['Shared with (batch)']!r}")
        print(f"    length bin requested: {r['Requested range']}")

    print()
    print(f"Wrote {XLSX_PATH}, {CSV_PATH}, {TIMING_CSV_PATH}")


if __name__ == "__main__":
    main()
