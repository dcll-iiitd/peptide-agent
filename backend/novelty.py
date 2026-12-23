"""
Novelty filter for PepForge (anti reference/RAG-chunk-leakage).

Everything here is inert unless the caller checks NOVELTY_MODE itself —
this module never reads the env var to change its own return values, so
importing/calling it does not require NOVELTY_MODE to be set. Callers
(agent.py, harness/graph.py) are responsible for branching on
`novelty_mode_on()` before using these checks to affect selection.

A review (novelty_filter.md) of 10 generated candidates found 4/10
contain contiguous chunks of the reference peptides. Causes identified
while reading agent.py/sequence_editor.py:
`inject_reference_motif` splices literal reference fragments in,
`build_edit_prompt`'s ngram-rescue branch asks the LLM to reuse a literal
fragment, and (found independently, not in the original diagnosis)
`deterministic_edit`'s short-sequence padding constant (`AMP_PAD` in
sequence_editor.py) itself contains a literal fragment of the `_AMP_REFS`
pool, leaking reference material into candidates that never go anywhere
near `inject_reference_motif`.
"""

from __future__ import annotations

import hashlib
import json
import os
from difflib import SequenceMatcher

from . import aa_tables

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# PhD's definition (novelty_corpus.md decision, 2026-11-27 correction):
# A, I, L, M, F, W, V -- no C, no Y. Supersedes novelty_filter.md's
# A,I,L,M,F,W,V,C (item 8 of that review) now that the two disagree.
# Rulebook v3.0 Step D3: sourced from aa_tables.HYDROPHOBIC (same 7
# letters, A F I L M V W) instead of a hand-written literal -- the content
# was already identical, only the source changed. This set is still only
# read by NOVELTY_MODE-only code in this module (_composition_pad's
# novelty-mode branch, novelty_break, shares_db_kmer's callers) -- never
# by the off-path.
HYDRO_AA = aa_tables.HYDROPHOBIC
# T6: sourced from aa_tables.CHARGE instead of a hand-written dict -- same
# values (K/R=+1, D/E=-1, every other residue 0).
CHARGE_AA = aa_tables.CHARGE


def novelty_mode_on() -> bool:
    """Read fresh every call (not cached at import time) so tests can
    toggle the env var at runtime without reloading modules."""
    return os.environ.get("NOVELTY_MODE", "0") == "1"


# T11 (.claude/next_tasks.md, 13 Dec 2026, "Novelty fails closed"): T10
# found shares_db_kmer() returns the exact same (False, None, None, None,
# False) shape whether it genuinely checked and found nothing, or the 9-mer
# index files were simply missing -- silently "fails open". An explicit,
# opt-in override for development machines that don't have the (large,
# gitignored) index files: still never treated as "accepted", only ever
# "unchecked", and only ever activated with a loud warning.
NOVELTY_ALLOW_UNCHECKED_ENV = "NOVELTY_ALLOW_UNCHECKED"

_warned_unchecked_override = False


def _unchecked_override_on() -> bool:
    return os.environ.get(NOVELTY_ALLOW_UNCHECKED_ENV, "0") == "1"


def _warn_missing_index_once(problems: list[str]) -> None:
    """Prints once per process (not once per candidate) -- a batch run can
    call the 9-mer check thousands of times."""
    global _warned_unchecked_override
    if _warned_unchecked_override:
        return
    _warned_unchecked_override = True
    print(
        "=" * 70 + "\n"
        f"[novelty] WARNING: {NOVELTY_ALLOW_UNCHECKED_ENV}=1 -- the 9-mer "
        f"novelty database is unavailable ({'; '.join(problems)}).\n"
        "[novelty] Continuing with novelty UNCHECKED. Every affected "
        "result is marked unchecked, never accepted. Do not use this "
        "override for a real run.\n" + "=" * 70
    )


def _default_max_run() -> int:
    return int(os.environ.get("NOVELTY_MAX_RUN", "6"))


def longest_shared_run(a: str, b: str) -> str:
    """Longest contiguous substring shared between a and b (case-insensitive).

    autojunk=False: difflib's default autojunk heuristic treats elements
    that recur very frequently as "junk" and excludes them from matching —
    tuned for line-diffing text, not a 20-symbol amino acid alphabet where
    single letters recur constantly and legitimately. With autojunk on,
    find_longest_match can silently miss real shared runs.
    """
    a_u, b_u = a.upper(), b.upper()
    matcher = SequenceMatcher(None, a_u, b_u, autojunk=False)
    match = matcher.find_longest_match(0, len(a_u), 0, len(b_u))
    return a_u[match.a: match.a + match.size]


def shared_run_against(seq: str, refs: list[str]) -> tuple[str, str]:
    """Longest run shared between seq and any reference in refs, and which
    reference it came from. Returns ("", "") if seq or refs is empty."""
    best_run = ""
    best_ref = ""
    if not seq:
        return best_run, best_ref
    for ref in refs:
        if not ref:
            continue
        run = longest_shared_run(seq, ref)
        if len(run) > len(best_run):
            best_run = run
            best_ref = ref
    return best_run, best_ref


def is_novel(seq: str, refs: list[str], max_run: int | None = None) -> bool:
    """False if seq shares a run >= max_run with any reference in refs.
    True (novel) if seq or refs is empty — nothing to compare against."""
    if max_run is None:
        max_run = _default_max_run()
    if not seq or not refs:
        return True
    run, _ = shared_run_against(seq, refs)
    return len(run) < max_run


def is_repetitive(seq: str) -> bool:
    """A sequence dominated by one short repeating motif (e.g. a model
    degenerating into "KLLKLLKLLKLLKLLKLLKLLK"-style padding) is trivial,
    not a genuine candidate — same rejection class as an exact/RAG copy:
    aggregate metrics like property_distribution/structural can reward this
    without it being a real generation.

    Moved here from backend/agent.py (same algorithm, unchanged) so
    harness/graph.py's track_best_node can share one implementation instead
    of duplicating it (see novelty_filter.md).

    Checks every repeat-unit length from 4 to len(seq)//2 at every starting
    position for the longest run of consecutive (tandem) repeats of that
    unit; flags the sequence if any such run alone covers more than 60% of
    the total sequence length."""
    n = len(seq)
    for unit_len in range(4, n // 2 + 1):
        for start in range(n - unit_len + 1):
            unit = seq[start:start + unit_len]
            repeats = 1
            pos = start + unit_len
            while seq[pos:pos + unit_len] == unit:
                repeats += 1
                pos += unit_len
            if unit_len * repeats > 0.6 * n:
                return True
    return False


def is_copy_like(
    seq: str,
    reference: str = "",
    rag_examples: list[dict] | None = None,
    refs: list[str] | None = None,
    max_run: int | None = None,
) -> bool:
    """Single copy-like/trivial-candidate guard used identically by
    backend/agent.py (legacy path) and harness/graph.py's track_best_node
    (harness path) — novelty_filter.md's "one is_copy_like(seq)
    used everywhere."

    True if `seq` is any of:
      - an exact copy of `reference`
      - a verbatim copy of one of `rag_examples` (list of {"sequence": ...}
        dicts, as returned by rag_retrieval_tool/search_similar_peptides)
      - internally repetitive (is_repetitive)
      - (only when `refs` is given AND NOVELTY_MODE is on) sharing a run
        >= max_run with any reference in `refs` — callers decide whether to
        pass `refs` at all based on novelty_mode_on(), so this function
        itself staying silent on NOVELTY_MODE when refs=None keeps it safe
        to call unconditionally without accidentally gating on the flag
        twice.
    """
    if not seq:
        return False

    if reference and seq.strip().upper() == reference.strip().upper():
        return True

    if rag_examples:
        seq_upper = seq.strip().upper()
        for ex in rag_examples:
            ex_seq = ex.get("sequence") if isinstance(ex, dict) else ex
            if ex_seq and seq_upper == str(ex_seq).strip().upper():
                return True

    if is_repetitive(seq):
        return True

    if refs and novelty_mode_on() and not is_novel(seq, refs, max_run=max_run):
        return True

    # Rule: complete exact matches against Pool A should be rejected
    # during generation. Checked independently of, and before, the 9-mer
    # check below -- needed for peptides shorter than 9 aa, which have no
    # 9-mer window at all. Deliberately whole-sequence equality only:
    # containment (either direction, any length) is NOT rejected at
    # generation time, only reported post-generation, by the screening
    # module.
    #
    # No NOVELTY_ALLOW_UNCHECKED escape for this one -- it must fail
    # closed with an explicit error status, with no opt-in-unchecked
    # fallback (unlike shares_db_kmer's missing-index path below, which
    # predates this and does have one).
    if novelty_mode_on():
        exact_hit, exact_status = is_exact_poolA_match(seq)
        if exact_status != "ok":
            return True
        if exact_hit:
            return True

    # novelty_corpus.md Step E: the 9-mer database check (AMPSphere + our
    # own dataset) applies wherever NOVELTY_MODE applies, independent of
    # whether a `refs` argument was given (it doesn't need one — it checks
    # against the two on-disk indexes, not the reference/RAG set above).
    #
    # T11: status != "ok" means the index couldn't actually be checked
    # (missing/failed to load) -- fails CLOSED (treated as copy-like, i.e.
    # excluded from best/passing) rather than the old silent fail-open.
    # The NOVELTY_ALLOW_UNCHECKED override does not change this outcome,
    # only whether a loud warning is printed -- "unchecked" is still never
    # "accepted".
    if novelty_mode_on():
        hit, _source, _accession, _kmer, _other, status = shares_db_kmer(seq)
        if status != "ok":
            if _unchecked_override_on():
                _warn_missing_index_once(db_index_problems())
            return True
        if hit:
            return True

    return False


def max_pairwise_identity(seq: str, kept: list[str]) -> float:
    """Highest similarity between seq and any sequence already in `kept`.

    Uses difflib.SequenceMatcher.ratio() (2 * matching chars / total length,
    autojunk=False) rather than a global-alignment percent identity — this
    reuses the same library/semantics as longest_shared_run above instead of
    adding a new alignment dependency (e.g. Biopython/Needleman-Wunsch) for
    what is a batch-diversity heuristic, not a publishable identity score.
    Document this choice wherever this value is reported.
    """
    if not seq or not kept:
        return 0.0
    seq_u = seq.upper()
    return max(
        SequenceMatcher(None, seq_u, other.upper(), autojunk=False).ratio()
        for other in kept
    )


def build_reference_set(
    effective_reference: str = "",
    preset: str | None = None,
    rag_examples: list[dict] | None = None,
) -> list[str]:
    """Reference set for novelty checking: the effective (scoring) reference,
    every canonical reference in the preset's pool (backend.agent's
    _PRESET_REF_POOLS), and every RAG example retrieved for this task (all
    of them — rag_retrieval_tool/search_similar_peptides already return up
    to the full top_k, not a truncated subset)."""
    refs: list[str] = []
    if effective_reference:
        refs.append(effective_reference)

    if preset:
        # Local import: backend.agent imports is_copy_like/novelty_break
        # from this module, so a module-level import here would
        # be circular.
        from backend.agent import _PRESET_REF_POOLS

        for entry in _PRESET_REF_POOLS.get(preset, []):
            seq = entry[0] if isinstance(entry, (list, tuple)) else entry
            if seq:
                refs.append(seq)

    for ex in (rag_examples or []):
        seq = ex.get("sequence") if isinstance(ex, dict) else None
        if seq:
            refs.append(seq)

    seen: set[str] = set()
    deduped: list[str] = []
    for r in refs:
        ru = r.strip().upper()
        if ru and ru not in seen:
            seen.add(ru)
            deduped.append(r)
    return deduped


def _clamp_sub(seq_list: list[str], pos: int, sub: str, task: dict) -> bool:
    """Try substituting seq_list[pos] with `sub` in place; keep the change
    only if net charge and hydrophobic fraction (PhD's HYDRO_AA, this
    module's CHARGE_AA) stay within the task's ranges, widened by one unit/5
    points of slack since this is one edit among several breaks applied in
    the same pass and the loop deliberately doesn't re-check after every
    single substitution. Returns whether the change was kept."""
    charge_min = task.get('charge_min', task.get('charge', 3) - 1)
    charge_max = task.get('charge_max', task.get('charge', 3) + 2)
    hydro_min = task.get('hydro_min', 35)
    hydro_max = task.get('hydro_max', 55)

    original = seq_list[pos]
    seq_list[pos] = sub
    charge = sum(CHARGE_AA.get(aa, 0) for aa in seq_list)
    hydro = 100 * sum(1 for aa in seq_list if aa in HYDRO_AA) / max(len(seq_list), 1)
    if (charge_min - 1) <= charge <= (charge_max + 1) and (hydro_min - 5) <= hydro <= (hydro_max + 5):
        return True
    seq_list[pos] = original
    return False


def novelty_break(sequence: str, refs: list[str], task: dict, max_run: int | None = None) -> str:
    """Deterministic (no LLM) edit: if `sequence` shares a run >= max_run
    with any reference in refs, substitute one residue every 3 positions
    inside that run with a BLOSUM-conservative alternative (the same
    _CONSERVATIVE_SUBS table sequence_editor.py's escape tiers already use),
    skipping any substitution that would push net charge or hydrophobic
    fraction outside the task's range. Returns `sequence` unchanged if it's
    already novel, or if refs/sequence is empty.

    Guarantees the run is actually broken (forces the run's midpoint to
    change if every charge/hydro-safe substitution attempt above was
    skipped) — same guarantee deterministic_edit() gives for its own no-op
    case in sequence_editor.py.
    """
    if max_run is None:
        max_run = _default_max_run()
    if not sequence or not refs:
        return sequence

    run, _ref = shared_run_against(sequence, refs)
    if len(run) < max_run:
        return sequence

    from backend.tools.sequence_editor import _CONSERVATIVE_SUBS

    seq_upper = sequence.upper()
    start = seq_upper.find(run)
    if start < 0:
        return sequence

    seq_list = list(seq_upper)
    positions = list(range(start, start + len(run), 3))

    changed_any = False
    for pos in positions:
        aa = seq_list[pos]
        sub = _CONSERVATIVE_SUBS.get(aa, 'A' if aa != 'A' else 'G')
        if sub != aa and _clamp_sub(seq_list, pos, sub, task):
            changed_any = True

    if not changed_any:
        mid = start + len(run) // 2
        aa = seq_list[mid]
        seq_list[mid] = _CONSERVATIVE_SUBS.get(aa, 'A' if aa != 'A' else 'G')

    return ''.join(seq_list)


# == Step E: 9-mer database check (novelty_corpus.md) ========================
# Supersedes the NOVELTY_CHECK_DB/is_novel_against_db 7-mer check below
# (novelty_corpus.md: "Where novelty_filter.md and this file disagree, this
# file wins") -- that function is left in place rather than deleted (still
# used by scripts/generate_novel_batch.py until Step H updates it), but
# is_copy_like no longer calls it; shares_db_kmer is the real check now,
# always applied whenever NOVELTY_MODE is on (no separate opt-in flag).
#
# Rule: generation-time checks use Pool A only -- Pool B, UniProt and
# AMPSphere are used only after the final peptide is chosen. This used to
# check the "dataset" index (Pool A + Pool B combined) and the AMPSphere
# index; it now checks only the Pool A index below. Neither old index file
# (data/novelty_corpus/index/dataset_9mer.npy or ampsphere_9mer.npy) is
# edited or deleted -- the post-generation screening module still loads
# ampsphere_9mer.npy from that same old directory, via the same
# NOVELTY_DB_INDEX_DIR env var, independently of this module now.

_DB_K_DEFAULT = 9
_DB_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"  # must match scripts/build_novelty_index.py's AA_ORDER
_DB_AA_CODE = {aa: i for i, aa in enumerate(_DB_AA_ORDER)}

# Pool A only (see the note above) -- one source, so the "other source
# also matched" logic further down degrades to always-False automatically.
_DB_SOURCES = ["poolA"]
# The one constant naming the index path -- overridable via
# NOVELTY_POOLA_INDEX_PATH (a full file path, not a directory --
# deliberately a different env var from NOVELTY_DB_INDEX_DIR, which still
# means something else entirely to the post-generation screening module.
_POOLA_INDEX_PATH_DEFAULT = "data/novelty_corpus/stage2b/index/poolA_9mer.npy"
_POOLA_FASTA_DEFAULT = "data/novelty_corpus/stage2b/fasta/poolA.faa"

# No longer read by _load_db_indexes() (Pool A only now), but
# _first_accession_for_kmer's "ampsphere"/"dataset" branches below are
# left in place rather than deleted (same "leave it, don't delete" stance
# as is_novel_against_db elsewhere in this module) -- these two constants
# must stay defined so those branches don't NameError if ever reached.
_DB_AMPSPHERE_FASTA_DEFAULT = "data/novelty_corpus/fasta/ampsphere.faa"
_DB_DATASET_JSONL_DEFAULT = "data/peptides_with_length.jsonl"

_db_indexes: dict | None = None  # lazily loaded, cached; {} means "unavailable"
_db_index_problems: list[str] | None = None  # T11: which file(s)/why, [] means ok


def _db_k() -> int:
    return int(os.environ.get("NOVELTY_DB_K", str(_DB_K_DEFAULT)))


def _pack_kmer_db(kmer: str) -> int | None:
    """Same 5-bit/residue packing as scripts/build_novelty_index.py's
    pack_kmer -- kept in sync manually (duplicated, not imported, so this
    module has no dependency on scripts/). Returns None if any character
    isn't one of the 20 standard AAs."""
    value = 0
    for ch in kmer:
        code = _DB_AA_CODE.get(ch)
        if code is None:
            return None
        value = (value << 5) | code
    return value


def _db_valid_runs(seq: str):
    """Split seq (already uppercased) into maximal runs of standard-AA-only
    characters -- same break policy used when the index was built."""
    run: list[str] = []
    for ch in seq:
        if ch in VALID_AA:
            run.append(ch)
        else:
            if run:
                yield "".join(run)
                run = []
    if run:
        yield "".join(run)


def _load_db_indexes() -> dict:
    global _db_indexes, _db_index_problems
    if _db_indexes is not None:
        return _db_indexes

    problems: list[str] = []
    try:
        import numpy as np
    except ImportError:
        problems.append("numpy not installed")
        _db_indexes, _db_index_problems = {}, problems
        return _db_indexes

    path = os.environ.get("NOVELTY_POOLA_INDEX_PATH", _POOLA_INDEX_PATH_DEFAULT)
    loaded = {}
    if not os.path.exists(path):
        problems.append(path)
    else:
        try:
            # mmap_mode="r": same reasoning as the old two-source load --
            # memory-mapped at query time, not loaded fully into RAM.
            loaded["poolA"] = np.load(path, mmap_mode="r")
        except Exception as exc:
            problems.append(f"{path} (load failed: {exc})")
    _db_indexes = loaded
    _db_index_problems = problems
    return _db_indexes


def db_index_problems() -> list[str]:
    """T11: which 9-mer index
    file is missing or failed to load, named by path (plus any load-
    exception text). Empty list means the Pool A index is genuinely
    available. This is the single source of truth shares_db_kmer/
    is_copy_like/classify_rejection use to tell "checked, no hit" apart
    from "couldn't check" -- T10 found the old code silently returned the
    exact same shape for both."""
    _load_db_indexes()
    return list(_db_index_problems or [])


def _first_accession_for_kmer(source: str, kmer: str) -> str | None:
    """Step D's 'recover accession/header for a hit' capability: a second
    pass over the source's sequences for an exact k-mer (case-insensitive),
    returning the first opaque accession/header string that contains it.
    Lazy -- only called once per actual hit from shares_db_kmer, never for
    the bulk per-kmer scan (same 'only for rejected candidates' note Step D
    gives for this)."""
    kmer = kmer.upper()
    try:
        if source == "poolA":
            path = os.environ.get("NOVELTY_POOLA_FASTA", _POOLA_FASTA_DEFAULT)
            if not os.path.exists(path):
                return None
            header = None
            seq_parts: list[str] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    if line.startswith(">"):
                        if header is not None and kmer in "".join(seq_parts).upper():
                            return header
                        header = line[1:].strip()
                        seq_parts = []
                    else:
                        seq_parts.append(line)
                if header is not None and kmer in "".join(seq_parts).upper():
                    return header
            return None

        if source == "ampsphere":
            path = os.environ.get("NOVELTY_AMPSPHERE_FASTA", _DB_AMPSPHERE_FASTA_DEFAULT)
            if not os.path.exists(path):
                return None
            header = None
            seq_parts: list[str] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    if line.startswith(">"):
                        if header is not None and kmer in "".join(seq_parts).upper():
                            return header
                        header = line
                        seq_parts = []
                    else:
                        seq_parts.append(line)
                if header is not None and kmer in "".join(seq_parts).upper():
                    return header
            return None

        if source == "dataset":
            path = os.environ.get("NOVELTY_DATASET_JSONL", _DB_DATASET_JSONL_DEFAULT)
            if not os.path.exists(path):
                return None
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    seq = row.get("sequence", "")
                    if seq and kmer in seq.upper():
                        return str(row.get("task_id", ""))
            return None
    except Exception:
        return None
    return None


# == Exact Pool A match (any length) =========================================
# "Reject a generated peptide that is a complete exact match to a Pool A
# peptide, any length." Loads the same poolA.faa fasta _first_accession_
# for_kmer's "poolA" branch reads (NOVELTY_POOLA_FASTA override, same env
# var) once into an in-memory set of whole uppercased sequences -- this is
# a separate mechanism from shares_db_kmer's 9-mer index, needed because a
# peptide shorter than k=9 has no 9-mer window to check at all.

_poolA_exact_seqs: set[str] | None = None  # lazily loaded, cached; set() is a valid loaded-but-empty result
_poolA_exact_problem: str | None = None  # None once loaded cleanly


def _load_poolA_exact_set() -> tuple[set[str], str | None]:
    global _poolA_exact_seqs, _poolA_exact_problem
    if _poolA_exact_seqs is not None:
        return _poolA_exact_seqs, _poolA_exact_problem

    path = os.environ.get("NOVELTY_POOLA_FASTA", _POOLA_FASTA_DEFAULT)
    if not os.path.exists(path):
        _poolA_exact_seqs, _poolA_exact_problem = set(), path
        return _poolA_exact_seqs, _poolA_exact_problem

    try:
        seqs: set[str] = set()
        header = None
        parts: list[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                if line.startswith(">"):
                    if header is not None:
                        seqs.add("".join(parts).upper())
                    header = line[1:].strip()
                    parts = []
                else:
                    parts.append(line.strip())
            if header is not None:
                seqs.add("".join(parts).upper())
        _poolA_exact_seqs, _poolA_exact_problem = seqs, None
    except Exception as exc:
        _poolA_exact_seqs, _poolA_exact_problem = set(), f"{path} (load failed: {exc})"

    return _poolA_exact_seqs, _poolA_exact_problem


def poolA_exact_problem() -> str | None:
    """None if poolA.faa (NOVELTY_POOLA_FASTA override) loaded cleanly into
    the in-memory exact-match set; otherwise names the missing/unreadable
    file. Checked upfront by backend.agent.generate()/harness.graph.rag_node,
    the same pattern db_index_problems() already gives the 9-mer index, so a
    missing file stops the run once with a visible reason instead of
    silently rejecting every candidate one at a time via is_copy_like."""
    _, problem = _load_poolA_exact_set()
    return problem


def is_exact_poolA_match(seq: str) -> tuple[bool, str]:
    """Whole-sequence, case-insensitive exact match against every Pool A
    peptide, any length. Returns (hit, status): status is "ok" when the
    set loaded (hit may be True or False), or "error:missing_index:<path>"
    when poolA.faa is missing/unreadable -- same convention shares_db_kmer's
    status uses. Never raises."""
    if not seq:
        return False, "ok"
    seqs, problem = _load_poolA_exact_set()
    if problem:
        return False, f"error:missing_index:{problem}"
    return seq.strip().upper() in seqs, "ok"


def db_rejects(seq: str, source: str, k: int | None = None) -> bool:
    """Fast boolean-only check (no accession lookup) for one specific
    source -- used by Step F's calibration script to measure chance-
    rejection rate per source/k without paying shares_db_kmer's second-pass
    accession-lookup cost on every hit. Fails open (False) if numpy/the
    index for `source` isn't available, or seq is too short."""
    if k is None:
        k = _db_k()
    if not seq or len(seq) < k:
        return False

    indexes = _load_db_indexes()
    arr = indexes.get(source)
    if arr is None or len(arr) == 0:
        return False

    import numpy as np

    seq_upper = seq.upper()
    for run in _db_valid_runs(seq_upper):
        for i in range(len(run) - k + 1):
            kmer = run[i : i + k]
            packed = _pack_kmer_db(kmer)
            if packed is None:
                continue
            pos = np.searchsorted(arr, packed)
            if pos < len(arr) and arr[pos] == packed:
                return True
    return False


def shares_db_kmer(
    seq: str, k: int | None = None
) -> tuple[bool, str | None, str | None, str | None, bool, str]:
    """Checks `seq` against the Pool A 9-mer database index built by
    scripts/build_novelty_index.py / scripts/stage2b's prep scripts
    (novelty_corpus.md Step D -- generation-time checks use Pool A only).

    Scans seq's k-mers in order (honoring the same uppercase + break-at-
    non-standard-residue policy used to build the index), and returns on
    the first one that hits the Pool A index.

    Returns (hit, source, accession, kmer, also_in_other_source, status):
      - hit: whether any k-mer matched the Pool A index
      - source: "poolA" on a hit, else None
      - accession: the opaque accession/header string containing that
        k-mer in Pool A (second-pass lookup, only computed on a hit)
      - kmer: the literal matched k-mer substring
      - also_in_other_source: always False now -- there is only one
        source checked here (Pool B/UniProt/AMPSphere are checked only
        post-generation, by the screening module, never here).
        Kept in the return shape so existing callers unpacking all six
        values don't need to change.
      - status: "ok" when a real check ran (hit may be True or False, and
        seq-too-short-to-check-at-all also reports "ok" -- there is
        nothing wrong with the index in that case, just nothing to check),
        or "error:missing_index:<path>" when the Pool A 9-mer index file
        is missing or failed to load.

    T11 (.claude/next_tasks.md, 13 Dec 2026): previously returned the
    exact same (False, None, None, None, False) shape whether the check
    genuinely ran and found nothing, or the index files were simply
    missing -- silently "failing open". `status` makes that distinction
    explicit; this function itself never decides accept/reject for that
    case, callers do (see is_copy_like, scripts/generate_novel_batch.py's
    classify_rejection). k defaults to NOVELTY_DB_K (default 9). Never
    raises; never blocks generation.
    """
    if k is None:
        k = _db_k()
    no_hit_ok = (False, None, None, None, False, "ok")
    if not seq or len(seq) < k:
        return no_hit_ok

    indexes = _load_db_indexes()
    problems = db_index_problems()
    if problems:
        return (False, None, None, None, False, "error:missing_index:" + "; ".join(problems))

    import numpy as np

    seq_upper = seq.upper()
    for run in _db_valid_runs(seq_upper):
        for i in range(len(run) - k + 1):
            kmer = run[i : i + k]
            packed = _pack_kmer_db(kmer)
            if packed is None:
                continue
            for source in _DB_SOURCES:
                arr = indexes.get(source)
                if arr is None or len(arr) == 0:
                    continue
                pos = np.searchsorted(arr, packed)
                if pos < len(arr) and arr[pos] == packed:
                    other_source = next((s for s in _DB_SOURCES if s != source), None)
                    other_hit = False
                    other_arr = indexes.get(other_source) if other_source else None
                    if other_arr is not None and len(other_arr) > 0:
                        pos2 = np.searchsorted(other_arr, packed)
                        other_hit = bool(pos2 < len(other_arr) and other_arr[pos2] == packed)
                    accession = _first_accession_for_kmer(source, kmer)
                    return True, source, accession, kmer, other_hit, "ok"
    return no_hit_ok


# == Optional k-mer database check (NOVELTY_CHECK_DB=1, default off) ========
# Superseded by shares_db_kmer above (novelty_corpus.md Step E) -- left in
# place only because scripts/generate_novel_batch.py still calls it; Step H
# will switch the batch script to shares_db_kmer and this becomes dead code.

_KMER_K = 7
_KMER_INDEX_PATH = os.environ.get("PEPTIDE_KMER_INDEX_PATH", "data/peptide_kmer_index.npy")
_KMER_SOURCE_PATH = os.environ.get("PEPTIDE_KMER_SOURCE_PATH", "data/peptides_with_length.jsonl")

_kmer_index = None  # lazily loaded/built; False sentinel means "unavailable"


def _kmer_hash(kmer: str) -> int:
    # hashlib, not Python's builtin hash() -- str hashing is salted per
    # process (PYTHONHASHSEED) unless disabled, so a builtin hash computed
    # when the index was *built* would not reproduce when later *checked*
    # in a different process. blake2b is deterministic across processes/runs.
    return int.from_bytes(hashlib.blake2b(kmer.encode(), digest_size=8).digest(), 'big')


def _load_or_build_kmer_index():
    global _kmer_index
    if _kmer_index is not None:
        return _kmer_index

    try:
        import numpy as np
    except ImportError:
        _kmer_index = False
        return _kmer_index

    if os.path.exists(_KMER_INDEX_PATH):
        try:
            _kmer_index = np.load(_KMER_INDEX_PATH)
            return _kmer_index
        except Exception:
            pass

    if not os.path.exists(_KMER_SOURCE_PATH):
        _kmer_index = False
        return _kmer_index

    try:
        hashes: set[int] = set()
        with open(_KMER_SOURCE_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    seq = json.loads(line).get('sequence', '')
                except Exception:
                    continue
                seq = seq.upper()
                for i in range(len(seq) - _KMER_K + 1):
                    kmer = seq[i:i + _KMER_K]
                    if all(c in VALID_AA for c in kmer):
                        hashes.add(_kmer_hash(kmer))

        arr = np.array(sorted(hashes), dtype=np.uint64)
        try:
            os.makedirs(os.path.dirname(_KMER_INDEX_PATH) or '.', exist_ok=True)
            np.save(_KMER_INDEX_PATH, arr)
        except Exception:
            pass
        _kmer_index = arr
    except Exception:
        _kmer_index = False

    return _kmer_index


def is_novel_against_db(seq: str, k: int = _KMER_K) -> bool:
    """NOVELTY_CHECK_DB=1 only (reads the flag itself, unlike the rest of
    this module, since this is the one check expensive enough that callers
    shouldn't have to pay its first-call index-build cost unless they opted
    in): False if `seq` shares any k-mer with the ~105K-peptide database
    (data/peptides_with_length.jsonl). Fails open (returns True/"novel") if
    numpy, the source file, or the cached index aren't available, or the
    flag is off — never blocks generation."""
    if os.environ.get("NOVELTY_CHECK_DB", "0") != "1":
        return True

    index = _load_or_build_kmer_index()
    if index is False or index is None or len(index) == 0:
        return True

    import numpy as np

    seq_u = seq.upper()
    if len(seq_u) < k:
        return True

    for i in range(len(seq_u) - k + 1):
        kmer = seq_u[i:i + k]
        if not all(c in VALID_AA for c in kmer):
            continue
        h = _kmer_hash(kmer)
        pos = np.searchsorted(index, h)
        if pos < len(index) and index[pos] == h:
            return False
    return True
