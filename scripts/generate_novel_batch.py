"""
novelty_corpus.md Step H: generate a batch of 5 novel AMP candidates, using
the real 9-mer database check (shares_db_kmer, Step E) instead of Phase 3's
superseded 7-mer is_novel_against_db.

Runs the real agent (backend.agent.PepForgeAgent, NOVELTY_MODE=1) for a full
~30 attempts (not stopping early once 5 are accepted -- the PhD wants the
real acceptance rate and rejection table over the whole run), then selects
the final 5 afterwards: one per length bin (10-15, 16-25, 26-35, 36-50, in
that order) plus one more, picked chronologically from whatever was
accepted. Every candidate is checked fresh in this script, never trusted
from the agent's own rulebook/PeptideBLEU components, so a bug in the
agent's internal validation can't silently pass a bad candidate through:

  - characters only in ACDEFGHIKLMNPQRSTVWY
  - length 10-50
  - net charge +2..+5 (simple integer sum: K,R=+1, D,E=-1, H=0)
  - hydrophobic fraction 30-50% using A,I,L,M,F,W,V (novelty_corpus.md's set)
  - GRAVY (Kyte-Doolittle average) between -0.5 and +0.5
  - not an exact copy of the reference or a verbatim RAG example
  - not internally repetitive (tandem-repeat motif)
  - is_novel against the reference set (effective reference + preset pool
    + every RAG example for that request) -- fixed NOVELTY_MAX_RUN=6 rule
  - shares_db_kmer against AMPSphere + our 105,510-peptide dataset (9-mer);
    each hit is counted under its own source-specific rejection reason
  - (NOVELTY_REL_RUN=1 only, default off) longest shared run / length above
    REL_RUN_THRESHOLD
  - (NOVELTY_BLAST_MIN_IDENT/NOVELTY_BLAST_MIN_COV, default off) BLAST best
    identity/coverage above both thresholds -- catches divergent-homolog
    cases exact k-mer matching misses; no default threshold is chosen here,
    that's the PhD's call, this only wires the flag and reports a scan
  - pairwise identity to every already-accepted candidate below 60%

classify_rejection() below reimplements backend.novelty.is_copy_like's
individual sub-checks (same primitives, same order) rather than calling
is_copy_like() as one bool, so each rejection can be tagged with WHICH
condition fired -- is_copy_like itself (used unchanged inside
PepForgeAgent.generate()'s internal loop) still gates selection as one bool
there; this script needs the per-reason breakdown for its report.

Counts rejections at two levels: "internal" (every non-passing iteration
inside one agent.generate() call, reclassified from result.trace) and
"batch-stage" (the one sequence each attempt contributes, checked by
classify_rejection here) -- so the acceptance-rate/rejection-reason
reporting reflects both the agent's own iterate-toward-threshold loop and
this script's independent final gate, across the full attempt count.

A preflight gateway check runs before the loop, and a consecutive-empty-
generation circuit breaker runs during it: PepForgeAgent.generate() catches
every LLM-call exception internally and falls back to a degenerate
(empty-sequence) AgentResult rather than raising (confirmed by reading
every agent.py call site -- ATTEMPT 1 and every edit-escalation tier each
have their own try/except), so a real gateway outage would otherwise show
up only as a wall of "empty" rejections with no indication anything
systemic was wrong. This script does not modify that agent.py behavior; it
adds its own outer check instead.

Step G (local BLAST) runs at the end on the final 5, on every candidate
accepted across all attempts, and on the old Phase 3 batch (if present),
against the combined AMPSphere+dataset BLAST database built by
scripts/build_blast_db.py.

Outputs (written to results/, gitignored):
  results/novel_batch.xlsx     - the selected final 5, every column computed here
  results/novelty_report.csv   - every rejected attempt and why

Usage: python scripts/generate_novel_batch.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Must be set before backend.agent/backend.novelty read it (they check the
# env var fresh on every call, not at import time, but set it up front here
# regardless so every code path this script touches sees it consistently).
os.environ["NOVELTY_MODE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(override=True)

import pandas as pd

from backend import models
from backend.agent import ACTIVITY_PRESET_MAP, PepForgeAgent, _pick_reference
from backend.novelty import (
    CHARGE_AA,
    HYDRO_AA,
    VALID_AA,
    build_reference_set,
    db_index_problems,
    is_novel,
    is_repetitive,
    max_pairwise_identity,
    novelty_mode_on,
    shared_run_against,
    shares_db_kmer,
)
from backend.novelty import NOVELTY_ALLOW_UNCHECKED_ENV, _unchecked_override_on, _warn_missing_index_once
from backend.rag.peptide_retriever import search_similar_peptides
from backend.rulebook import KD_HYDRO, validate_sequence
from scripts.blast_check import blast_available, run_blastp_short

ACTIVITY = "anti-bacterial"  # AMP preset -- matches the PhD's reviewed batch
LENGTH_RANGES = [(10, 15), (16, 25), (26, 35), (36, 50)]
CHARGE_MIN, CHARGE_MAX = 2, 5
HYDRO_MIN, HYDRO_MAX = 30.0, 50.0
GRAVY_MIN, GRAVY_MAX = -0.5, 0.5
MAX_IDENTITY = 0.60
TARGET_ACCEPTED = 5
MAX_ATTEMPTS = 30  # run the full count -- do not stop early once 5 are accepted
AGENT_MAX_RETRIES = 3
AGENT_THRESHOLD = 0.30
CONSECUTIVE_EMPTY_STOP = 3  # circuit breaker: this many empty generations in a row -> stop, don't retry silently

# NOVELTY_REL_RUN (default off): reject if (longest shared run with a
# reference) / (peptide length) exceeds REL_RUN_THRESHOLD. "Still open" per
# novelty_corpus.md -- the PhD hasn't decided whether this is on by default,
# so it stays off unless explicitly enabled; the retrospective report below
# runs regardless of the live flag, to show how many candidates it WOULD
# reject either way.
NOVELTY_REL_RUN_ON = os.environ.get("NOVELTY_REL_RUN") == "1"
REL_RUN_THRESHOLD = float(os.environ.get("NOVELTY_REL_RUN_THRESHOLD", "0.3"))

# NOVELTY_BLAST_MIN_IDENT / NOVELTY_BLAST_MIN_COV (default off, both must be
# set to go live): reject if BLAST best identity% >= NOVELTY_BLAST_MIN_IDENT
# AND coverage >= NOVELTY_BLAST_MIN_COV. No default threshold is chosen --
# the PhD decides; the retrospective scan below uses fixed report-only
# scan points (60/70/80% identity, coverage >= 80%) regardless of whether
# this flag is live.
_blast_min_ident_env = os.environ.get("NOVELTY_BLAST_MIN_IDENT")
_blast_min_cov_env = os.environ.get("NOVELTY_BLAST_MIN_COV")
BLAST_GATE = (
    (float(_blast_min_ident_env), float(_blast_min_cov_env))
    if _blast_min_ident_env is not None and _blast_min_cov_env is not None
    else None
)
BLAST_REPORT_THRESHOLDS = [60, 70, 80]
BLAST_REPORT_MIN_COV = 0.80

OUT_DIR = ROOT / "results"
XLSX_PATH = OUT_DIR / "novel_batch.xlsx"
CSV_PATH = OUT_DIR / "novelty_report.csv"
RULEBOOK_VERSION = "rulebook v3.0 (files dated 9 Dec 2026)"

OLD_XLSX_PATH = ROOT / "scripts" / "novel_batch.xlsx"  # Phase 3's prior run, for comparison only

PB_COMPONENT_KEYS = [
    "ngram_bleu", "charge", "hydrophobicity", "functional_group",
    "property_distribution", "structural", "blosum",
]


def compute_charge(seq: str) -> int:
    return sum(CHARGE_AA.get(aa, 0) for aa in seq.upper())


def compute_hydro_pct(seq: str) -> float:
    seq = seq.upper()
    return 100 * sum(1 for aa in seq if aa in HYDRO_AA) / max(len(seq), 1)


def compute_gravy(seq: str) -> float:
    """Kyte-Doolittle average hydropathy -- reuses backend.rulebook.KD_HYDRO
    (read-only import; rulebook.py itself is never edited) since the
    rulebook doesn't expose this as its own check (novelty_filter.md
    Phase 3: 'GRAVY ... the rulebook does not check this')."""
    seq = seq.upper()
    return sum(KD_HYDRO.get(aa, 0.0) for aa in seq) / max(len(seq), 1)


def rel_run_fraction(run: str, length: int) -> float:
    return len(run) / max(length, 1) if length else 0.0


def db_status_str(seq: str) -> str:
    """Per-source 9-mer hit/no-hit, derived from shares_db_kmer's single
    (first-match-source, other_hit-bool) result -- enough to reconstruct
    both sources' status without a second accession lookup for the source
    that didn't win the first-match race.

    T11: reports the index status plainly rather than silently reading as
    "no hit" when the index couldn't actually be checked."""
    hit, source, accession, kmer, other_hit, status = shares_db_kmer(seq)
    if status != "ok":
        return f"NOT CHECKED ({status})"
    if not hit:
        return "dataset: no hit | ampsphere: no hit"
    if source == "dataset":
        ds, amp = f"HIT ({kmer!r}, acc={accession!r})", ("HIT (same k-mer)" if other_hit else "no hit")
    else:
        amp, ds = f"HIT ({kmer!r}, acc={accession!r})", ("HIT (same k-mer)" if other_hit else "no hit")
    return f"dataset: {ds} | ampsphere: {amp}"


def classify_rejection(
    seq: str,
    reference: str,
    rag_examples: list[dict],
    refs: list[str],
    accepted_seqs: list[str],
    check_rel_run: bool,
    blast_gate: tuple[float, float] | None = None,
) -> tuple[bool, str | None, str]:
    """Returns (accepted, category, detail). category is None iff accepted.
    Order matches backend.novelty.is_copy_like's own check order (exact
    copy -> RAG copy -> repetitive -> shared run -> db k-mer), with the
    plain property checks ahead of all of them and BLAST gate /
    NOVELTY_REL_RUN / batch identity after."""
    seq = seq.upper()
    if not seq:
        return False, "empty", "empty sequence"

    bad_chars = sorted(set(seq) - VALID_AA)
    if bad_chars:
        return False, "invalid_chars", f"invalid characters: {bad_chars}"
    if not (10 <= len(seq) <= 50):
        return False, "length", f"length {len(seq)} outside 10-50"

    charge = compute_charge(seq)
    if not (CHARGE_MIN <= charge <= CHARGE_MAX):
        return False, "charge", f"charge {charge:+d} outside {CHARGE_MIN:+d}..{CHARGE_MAX:+d}"

    hydro = compute_hydro_pct(seq)
    if not (HYDRO_MIN <= hydro <= HYDRO_MAX):
        return False, "hydrophobic_fraction", (
            f"hydrophobic fraction {hydro:.1f}% outside {HYDRO_MIN:.0f}-{HYDRO_MAX:.0f}%"
        )

    gravy = compute_gravy(seq)
    if not (GRAVY_MIN <= gravy <= GRAVY_MAX):
        return False, "gravy", f"GRAVY {gravy:.3f} outside {GRAVY_MIN:+.1f}..{GRAVY_MAX:+.1f}"

    if reference and seq == reference.strip().upper():
        return False, "exact_copy_reference", f"exact copy of reference {reference!r}"

    for ex in (rag_examples or []):
        ex_seq = ex.get("sequence") if isinstance(ex, dict) else ex
        if ex_seq and seq == str(ex_seq).strip().upper():
            return False, "exact_copy_rag", f"verbatim copy of RAG example {ex_seq!r}"

    if is_repetitive(seq):
        return False, "repetitive", "internally repetitive (tandem-repeat motif)"

    # T11 (.claude/next_tasks.md, 13 Dec 2026): the two checks below are
    # the NOVELTY_MODE-gated ones (shared-run-vs-reference, 9-mer-vs-db).
    # If the flag is genuinely off, they must be reported as "not checked"
    # rather than silently falling through to "accepted" -- in practice
    # this script forces NOVELTY_MODE=1 at import (see top of file), so
    # this branch only fires for a caller that imports classify_rejection
    # directly after resetting the env var.
    if not novelty_mode_on():
        return False, "novelty_not_checked", "NOVELTY_MODE is off; novelty was not evaluated"

    if not is_novel(seq, refs):
        run, ref = shared_run_against(seq, refs)
        return False, "shared_run_with_reference", (
            f"shares run {run!r} (len {len(run)}) with reference {ref!r}"
        )

    hit, source, accession, kmer, other_hit, db_status = shares_db_kmer(seq)
    if db_status != "ok":
        if _unchecked_override_on():
            _warn_missing_index_once(db_index_problems())
            return False, "novelty_unchecked_override", db_status
        return False, "novelty_index_error", db_status
    if hit:
        return False, f"9mer_hit_{source}", (
            f"shares 9-mer {kmer!r} with {source} (accession={accession!r}, "
            f"also_in_other_source={other_hit})"
        )

    if blast_gate is not None:
        min_ident, min_cov = blast_gate
        bhit = run_blastp_short({seq: seq}).get(seq)
        if bhit and bhit["identity"] >= min_ident and bhit["coverage"] >= min_cov:
            return False, "blast_identity_violation", (
                f"BLAST identity {bhit['identity']}% coverage {bhit['coverage']} vs "
                f"{bhit['subject']} (>= {min_ident}%/{min_cov})"
            )

    if check_rel_run:
        run, ref = shared_run_against(seq, refs)
        frac = len(run) / max(len(seq), 1)
        if frac > REL_RUN_THRESHOLD:
            return False, "rel_run_violation", (
                f"shares run {run!r} (len {len(run)}) = {frac:.1%} of sequence "
                f"with reference {ref!r} (> {REL_RUN_THRESHOLD:.0%})"
            )

    if accepted_seqs:
        max_id = max_pairwise_identity(seq, accepted_seqs)
        if max_id >= MAX_IDENTITY:
            return False, "identity_to_batch", (
                f"pairwise identity to batch {max_id:.2f} >= {MAX_IDENTITY:.2f}"
            )

    return True, None, ""


def build_task(length_min: int, length_max: int) -> dict:
    charge_mid = (CHARGE_MIN + CHARGE_MAX) / 2.0
    hydro_mid = (HYDRO_MIN + HYDRO_MAX) / 2.0
    return dict(
        activities=[ACTIVITY],
        length=(length_min + length_max) // 2,
        length_min=length_min,
        length_max=length_max,
        charge=charge_mid,  # legacy single-value key -- agent.py's _resolve_charge/primer read this
        charge_min=CHARGE_MIN,
        charge_max=CHARGE_MAX,
        hydrophobicity=hydro_mid,  # legacy 0-100 key -- feeds agent.py's internal _pick_reference call
        hydro_min=HYDRO_MIN,
        hydro_max=HYDRO_MAX,
        max_retries=AGENT_MAX_RETRIES,
        threshold=AGENT_THRESHOLD,
    )


def preflight_gateway_check() -> str | None:
    """Returns None if the gateway is reachable and returned real content;
    otherwise an error message. Run once before burning 30 attempts against
    a dead gateway."""
    try:
        out = models.generate("Reply with just the word OK.", system="You are a helpful assistant.", max_tokens=10)
    except Exception as exc:
        return f"gateway call raised: {exc}"
    if not out:
        return "gateway returned an empty response (0 tokens) even after its own internal retries"
    return None


def preflight_novelty_index_check() -> str | None:
    """T11: this script forces NOVELTY_MODE=1 at import, so classify_rejection
    now rejects EVERY candidate with category "novelty_index_error" if the
    9-mer index is unavailable -- the run would otherwise burn every attempt
    rejecting candidates for an invisible reason. Returns None if both
    index files are present (or NOVELTY_ALLOW_UNCHECKED is explicitly set,
    in which case a loud warning is printed instead of stopping); otherwise
    an error message naming the missing file(s)."""
    problems = db_index_problems()
    if not problems:
        return None
    if _unchecked_override_on():
        _warn_missing_index_once(problems)
        return None
    return (
        f"9-mer novelty index unavailable: {'; '.join(problems)}. "
        f"Run scripts/build_novelty_index.py, or set {NOVELTY_ALLOW_UNCHECKED_ENV}=1 "
        f"to proceed with every result marked unchecked (development only)."
    )


def select_final_five(all_accepted: list[dict]) -> list[dict]:
    """One per length bin (LENGTH_RANGES order) -- the first accepted
    candidate in each bin -- plus one more, the next chronologically
    accepted candidate not already selected. Falls back to whatever's
    available if fewer than 4 bins produced an accepted candidate."""
    selected: list[dict] = []
    selected_seqs: set[str] = set()
    for lo, hi in LENGTH_RANGES:
        key = f"{lo}-{hi}"
        for row in all_accepted:
            if row["Requested range"] == key and row["Sequence"] not in selected_seqs:
                selected.append(row)
                selected_seqs.add(row["Sequence"])
                break
    for row in all_accepted:
        if len(selected) >= TARGET_ACCEPTED:
            break
        if row["Sequence"] not in selected_seqs:
            selected.append(row)
            selected_seqs.add(row["Sequence"])
    return selected[:TARGET_ACCEPTED]


def count_blast_threshold_violations(
    rows: list[dict], thresholds: list[int], min_cov: float
) -> tuple[dict[int, int], int]:
    counts = {t: 0 for t in thresholds}
    n_with_data = 0
    for r in rows:
        ident, cov = r.get("BLAST identity %", ""), r.get("BLAST coverage", "")
        if ident == "" or cov == "":
            continue
        n_with_data += 1
        for t in thresholds:
            if ident >= t and cov >= min_cov:
                counts[t] += 1
    return counts, n_with_data


def main() -> None:
    preflight_error = preflight_gateway_check()
    if preflight_error:
        print(f"STOP: gateway preflight check failed -- {preflight_error}")
        print("Not running the batch. Fix the gateway (fresh tunnel URL in .env) and re-run.")
        return

    novelty_preflight_error = preflight_novelty_index_check()
    if novelty_preflight_error:
        print(f"STOP: novelty preflight check failed -- {novelty_preflight_error}")
        return

    preset = ACTIVITY_PRESET_MAP[ACTIVITY]  # 'amp'
    agent = PepForgeAgent(threshold=AGENT_THRESHOLD, max_retries=AGENT_MAX_RETRIES)

    all_accepted_rows: list[dict] = []
    accepted_seqs: list[str] = []
    rejected_rows: list[dict] = []
    attempts = 0
    length_idx = 0
    consecutive_empty = 0
    stopped_early_reason = ""

    internal_rejections: Counter = Counter()
    batch_rejections: Counter = Counter()

    while attempts < MAX_ATTEMPTS:
        length_min, length_max = LENGTH_RANGES[length_idx % len(LENGTH_RANGES)]
        length_idx += 1
        attempts += 1

        task = build_task(length_min, length_max)
        charge_mid = task["charge"]
        hydro_mid = task["hydrophobicity"]

        # Reconstructed independently of the agent's internal state (no
        # AgentResult field exposes the actual reference/RAG examples it
        # used) -- _pick_reference/search_similar_peptides are pure/
        # deterministic, called here with the exact same arguments
        # agent.generate() uses internally, so this reproduces the same
        # reference set without needing to thread new fields through
        # AgentResult. Reused for classifying result.trace's internal rows
        # below, too -- same reference/rag_examples/refs apply to every
        # iteration inside one generate() call.
        reference = _pick_reference(
            preset, task["length"], charge_mid, hydro_mid,
            length_min=length_min, length_max=length_max,
        )
        rag_examples = search_similar_peptides(task, top_k=5)
        refs = build_reference_set(reference, preset, rag_examples)

        print(f"[{attempts}/{MAX_ATTEMPTS}] requesting length {length_min}-{length_max}...", flush=True)
        t0 = time.time()
        try:
            result = agent.generate(task)
        except Exception as exc:
            # agent.generate() catches every LLM-call exception internally
            # (confirmed by reading every models.generate call site) and
            # falls back to a degenerate AgentResult rather than raising --
            # so an exception reaching HERE is not normal per-candidate
            # flakiness, it's something unexpected. Stop rather than retry
            # silently, per instruction.
            stopped_early_reason = f"generate() raised at attempt {attempts}: {exc}"
            print(f"STOP: {stopped_early_reason}")
            break
        elapsed = time.time() - t0
        seq = (result.sequence or "").upper()

        consecutive_empty = consecutive_empty + 1 if not seq else 0

        # Internal-loop accounting: every iteration inside this one
        # generate() call that didn't pass (result.trace), reclassified by
        # the same fresh checks used at the batch stage. A trace row that
        # clears every classify_rejection check but still wasn't marked
        # `passed` by the agent (e.g. score below threshold/NGRAM_FLOOR/
        # BLOSUM_FLOOR, or a rulebook issue classify_rejection doesn't
        # separately check) falls into "other_internal".
        for log_row in result.trace:
            if log_row.get("passed", False):
                continue
            t_seq = (log_row.get("sequence") or "")
            ok, cat, _ = classify_rejection(t_seq, reference, rag_examples, refs, [], False)
            internal_rejections[cat if not ok else "other_internal"] += 1

        validation = validate_sequence(seq, task) if seq else {"valid": False, "issues": ["empty sequence"]}
        run, shared_with = shared_run_against(seq, refs) if seq else ("", "")
        row = {
            "Sequence": seq,
            "Length": len(seq),
            "Charge": compute_charge(seq) if seq else "",
            "Hydro %": round(compute_hydro_pct(seq), 1) if seq else "",
            "GRAVY": round(compute_gravy(seq), 3) if seq else "",
            "PeptideBLEU": round(result.score, 4) if result.score is not None else "",
            "Longest shared run": run,
            "Shared with": shared_with,
            "Rel run fraction": round(rel_run_fraction(run, len(seq)), 3) if seq else "",
            "Rulebook status": "valid" if validation.get("valid") else "; ".join(validation.get("issues", [])),
            "Iterations": result.iterations,
            "Requested range": f"{length_min}-{length_max}",
            "Time (s)": round(elapsed, 1),
        }
        for key in PB_COMPONENT_KEYS:
            row[f"PB_{key}"] = round(result.components.get(key), 4) if key in result.components else ""

        ok, category, detail = classify_rejection(
            seq, reference, rag_examples, refs, accepted_seqs, NOVELTY_REL_RUN_ON, BLAST_GATE
        )
        if ok:
            all_accepted_rows.append(row)
            accepted_seqs.append(seq)
            print(f"    ACCEPTED: {seq} (len={len(seq)}, bleu={row['PeptideBLEU']})")
        else:
            row["Reason"] = detail
            rejected_rows.append(row)
            batch_rejections[category] += 1
            print(f"    rejected ({category}: {detail}): {seq!r}")

        if consecutive_empty >= CONSECUTIVE_EMPTY_STOP:
            stopped_early_reason = (
                f"{consecutive_empty} consecutive empty generations at attempt {attempts} -- "
                f"gateway likely failed mid-run"
            )
            print(f"STOP: {stopped_early_reason}. Stopping rather than retrying silently.")
            break

    # Selection: one per length bin plus one more, from everything accepted
    # across the full run (not just the first 5 chronologically).
    final_rows = select_final_five(all_accepted_rows)
    final_seqs = [r["Sequence"] for r in final_rows]

    # "Max identity to batch" column, scoped to the final selected 5 (not
    # the full accepted pool) -- each candidate's identity against the rest
    # of the actual deliverable batch.
    for i, row in enumerate(final_rows):
        others = final_seqs[:i] + final_seqs[i + 1:]
        row["Max identity to batch"] = round(max_pairwise_identity(row["Sequence"], others), 3) if others else 0.0

    # Retrospective NOVELTY_REL_RUN check -- runs regardless of whether the
    # flag was live during generation, per novelty_corpus.md Step H:
    # "Report how many accepted candidates it would reject."
    new_rel_violations = sum(
        1 for r in final_rows if r["Rel run fraction"] not in ("", None) and r["Rel run fraction"] > REL_RUN_THRESHOLD
    )

    old_batch_rows: list[dict] = []
    old_rel_violations = 0
    if OLD_XLSX_PATH.exists():
        old_df = pd.read_excel(OLD_XLSX_PATH)
        old_batch_rows = old_df.to_dict("records")
        for r in old_batch_rows:
            frac = rel_run_fraction(str(r.get("Longest shared run", "")), int(r.get("Length", 0)) or 1)
            r["Rel run fraction"] = round(frac, 3)
            if frac > REL_RUN_THRESHOLD:
                old_rel_violations += 1

    # Step G: local BLAST on every candidate accepted across the full run
    # (so the retrospective NOVELTY_BLAST_MIN_IDENT/COV scan below can cover
    # all of them, not just the final 5) and on the old Phase 3 batch, if
    # present, against the combined AMPSphere+dataset db built by
    # scripts/build_blast_db.py. Skips gracefully if blastp isn't installed.
    blast_ran = False
    if blast_available():
        all_hits = run_blastp_short({r["Sequence"]: r["Sequence"] for r in all_accepted_rows if r["Sequence"]})
        for r in all_accepted_rows:
            hit = all_hits.get(r["Sequence"])
            r["BLAST identity %"] = hit["identity"] if hit else ""
            r["BLAST coverage"] = hit["coverage"] if hit else ""
            r["BLAST subject"] = hit["subject"] if hit else ""
        if old_batch_rows:
            old_hits = run_blastp_short({r["Sequence"]: r["Sequence"] for r in old_batch_rows if r.get("Sequence")})
            for r in old_batch_rows:
                hit = old_hits.get(r.get("Sequence", ""))
                r["BLAST identity %"] = hit["identity"] if hit else ""
                r["BLAST coverage"] = hit["coverage"] if hit else ""
                r["BLAST subject"] = hit["subject"] if hit else ""
        blast_ran = True
    else:
        print("\nSTOP (Step G): blastp is not installed/on PATH -- skipping local BLAST.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for r in final_rows:
        r["Rulebook version"] = RULEBOOK_VERSION

    columns = [
        "Sequence", "Length", "Charge", "Hydro %", "GRAVY", "PeptideBLEU",
        *[f"PB_{k}" for k in PB_COMPONENT_KEYS],
        "Longest shared run", "Shared with", "Rel run fraction",
        "Max identity to batch", "Rulebook status", "Iterations",
        "Rulebook version",
    ]
    if blast_ran:
        columns += ["BLAST identity %", "BLAST coverage", "BLAST subject"]
    pd.DataFrame(final_rows, columns=columns if final_rows else None).to_excel(XLSX_PATH, index=False)

    report_columns = [
        "Sequence", "Length", "Charge", "Hydro %", "GRAVY", "PeptideBLEU",
        "Longest shared run", "Shared with", "Rel run fraction", "Rulebook status", "Iterations",
        "Requested range", "Time (s)", "Reason", "Rulebook version",
    ]
    for row in rejected_rows:
        row["Rulebook version"] = RULEBOOK_VERSION
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=report_columns)
        writer.writeheader()
        for row in rejected_rows:
            writer.writerow({k: row.get(k, "") for k in report_columns})

    print()
    print(f"Independent property check hydrophobic set: {sorted(HYDRO_AA)}")
    print(f"Length bins (requested, cycled in order): {LENGTH_RANGES}")
    print(f"NOVELTY_REL_RUN live this run: {NOVELTY_REL_RUN_ON} (threshold={REL_RUN_THRESHOLD:.0%})")
    print(f"NOVELTY_BLAST_MIN_IDENT/COV live this run: {'ON ' + str(BLAST_GATE) if BLAST_GATE else 'OFF'}")
    if stopped_early_reason:
        print(f"STOPPED EARLY: {stopped_early_reason}")

    print()
    print(f"Attempts run: {attempts}/{MAX_ATTEMPTS}")
    print(f"Accepted across all {attempts} attempts: {len(all_accepted_rows)} "
          f"(real acceptance rate {len(all_accepted_rows) / attempts:.1%})")
    print(f"Selected final {len(final_rows)}/{TARGET_ACCEPTED} by the length-bin rule: {final_seqs}")

    print()
    print(f"Rejection-reason table (internal loop iterations vs. batch-stage attempts, across all {attempts} attempts):")
    all_cats = sorted(set(internal_rejections) | set(batch_rejections))
    print(f"  {'reason':<28} {'internal':>10} {'batch-stage':>12} {'total':>8}")
    for cat in all_cats:
        i_n = internal_rejections.get(cat, 0)
        b_n = batch_rejections.get(cat, 0)
        print(f"  {cat:<28} {i_n:>10} {b_n:>12} {i_n + b_n:>8}")
    print(f"  {'TOTAL':<28} {sum(internal_rejections.values()):>10} {sum(batch_rejections.values()):>12}")

    print()
    print(f"NOVELTY_REL_RUN retrospective check (threshold={REL_RUN_THRESHOLD:.0%}, "
          f"applied regardless of whether it was live this run):")
    print(f"  final 5: {new_rel_violations}/{len(final_rows)} would be rejected")
    if old_batch_rows:
        print(f"  old batch ({OLD_XLSX_PATH}): {old_rel_violations}/{len(old_batch_rows)} would be rejected")
        for r in old_batch_rows:
            if r["Rel run fraction"] > REL_RUN_THRESHOLD:
                print(f"    -> {r.get('Sequence')!r} shares {r.get('Longest shared run')!r} "
                      f"with {r.get('Shared with')!r} ({r['Rel run fraction']:.1%} of length)")

    if blast_ran:
        print()
        print(f"NOVELTY_BLAST_MIN_IDENT/NOVELTY_BLAST_MIN_COV retrospective scan "
              f"(coverage >= {BLAST_REPORT_MIN_COV:.0%}; thresholds are report-only scan points, "
              f"not a chosen cutoff -- the PhD decides):")
        final_counts, _ = count_blast_threshold_violations(final_rows, BLAST_REPORT_THRESHOLDS, BLAST_REPORT_MIN_COV)
        all_counts, _ = count_blast_threshold_violations(all_accepted_rows, BLAST_REPORT_THRESHOLDS, BLAST_REPORT_MIN_COV)
        for t in BLAST_REPORT_THRESHOLDS:
            print(f"  >= {t}% identity: final 5 -> {final_counts[t]}/{len(final_rows)} would be rejected; "
                  f"all {len(all_accepted_rows)} accepted (this {attempts}-attempt run) -> "
                  f"{all_counts[t]}/{len(all_accepted_rows)} would be rejected")

        print()
        print("Candidates where the 9-mer rule found nothing but BLAST shows high identity "
              "(illustrates the gap Step G's notes describe -- exact k-mer matching misses divergent homologs):")
        any_flagged = False
        for r in all_accepted_rows:
            hit, _source, _accession, _kmer, _other, db_status = shares_db_kmer(r["Sequence"])
            ident, cov = r.get("BLAST identity %", ""), r.get("BLAST coverage", "")
            if db_status != "ok":
                continue  # T11: "not checked" is not the same as "no hit" -- skip, don't misreport
            if not hit and ident != "" and ident >= 70 and cov != "" and cov >= 0.8:
                any_flagged = True
                print(f"  {r['Sequence']}: BLAST identity={ident}% coverage={cov} "
                      f"subject={r.get('BLAST subject', '')}, no 9-mer shared with either source")
        if not any_flagged:
            print("  none this run")

    print()
    print("=== Final 5 -- full candidate table ===")
    for i, r in enumerate(final_rows, 1):
        print(f"\n[{i}] {r['Sequence']}")
        print(f"    length={r['Length']}  charge={r['Charge']:+d}  "
              f"hydro%={r['Hydro %']} (set A,I,L,M,F,W,V)  GRAVY={r['GRAVY']}  PeptideBLEU={r['PeptideBLEU']}")
        print(f"    longest shared run vs references: {r['Longest shared run']!r} vs reference {r['Shared with']!r}")
        print(f"    9-mer status: {db_status_str(r['Sequence'])}")
        print(f"    BLAST: identity={r.get('BLAST identity %', '')}%  "
              f"coverage={r.get('BLAST coverage', '')}  subject={r.get('BLAST subject', '')}")
        print(f"    max identity to rest of final batch: {r['Max identity to batch']}")
        print(f"    length bin requested: {r['Requested range']}")

    print()
    print("Per-component PeptideBLEU breakdown, final 5:")
    for r in final_rows:
        comps = ", ".join(f"{k}={r.get(f'PB_{k}', '')}" for k in PB_COMPONENT_KEYS)
        print(f"  {r['Sequence']}: PeptideBLEU={r['PeptideBLEU']}  {comps}")
    if old_batch_rows:
        print("Old batch (scripts/novel_batch.xlsx): no stored per-component PeptideBLEU breakdown "
              "(the Phase 3 script only saved the aggregate score) -- aggregate only:")
        for r in old_batch_rows:
            print(f"  {r.get('Sequence')}: PeptideBLEU={r.get('PeptideBLEU')}")

    print()
    print(f"Wrote {XLSX_PATH} and {CSV_PATH}")

    if len(final_rows) < TARGET_ACCEPTED:
        print(f"WARNING: only {len(final_rows)}/{TARGET_ACCEPTED} candidates were ever accepted across "
              f"{attempts} attempts.")


if __name__ == "__main__":
    main()
