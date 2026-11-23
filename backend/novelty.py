"""
Novelty filter for PepForge (anti reference/RAG-chunk-leakage).

Everything here is inert unless the caller checks NOVELTY_MODE itself —
this module never reads the env var to change its own return values, so
importing/calling it does not require NOVELTY_MODE to be set. Callers
(agent.py, harness/graph.py) are responsible for branching on
`novelty_mode_on()` before using these checks to affect selection.

Phase 0 finding (novelty_filter.md): the PhD reviewed 10 generated
candidates and found 4/10 contain contiguous chunks of the reference
peptides. Causes identified while reading agent.py/sequence_editor.py:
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

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# PhD's definition (item 8, novelty_filter.md review): A, I, L, M, F, W, V, C.
# Deliberately a distinct set from rulebook.HYDROPHOBIC_AAS /
# prompt_builder._ANCHOR_HYDRO_AA / sequence_editor.HYDRO_AA (Phase 0 found
# those three already disagree with each other) — this module never touches
# those, it only uses this set for the novelty-mode-only code added here.
HYDRO_AA = set("AILMFWVC")
CHARGE_AA = {'K': 1, 'R': 1, 'D': -1, 'E': -1}


def novelty_mode_on() -> bool:
    """Read fresh every call (not cached at import time) so tests can
    toggle the env var at runtime without reloading modules."""
    return os.environ.get("NOVELTY_MODE", "0") == "1"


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


def max_pairwise_identity(seq: str, kept: list[str]) -> float:
    """Highest similarity between seq and any sequence already in `kept`.

    Uses difflib.SequenceMatcher.ratio() (2 * matching chars / total length,
    autojunk=False) rather than a global-alignment percent identity — this
    reuses the same library/semantics as longest_shared_run above instead of
    adding a new alignment dependency (e.g. Biopython/Needleman-Wunsch) for
    what is a batch-diversity heuristic, not a publishable identity score.
    Document this choice wherever this value is reported (Phase 3).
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
        # from this module (Phase 2), so a module-level import here would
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


# == Optional k-mer database check (NOVELTY_CHECK_DB=1, default off) ========
# Phase 1 spec: "Measure how many generated candidates this rejects before
# enabling it by default" is Phase 3/verification work (out of scope for
# this change) — this is wired as an available, flag-gated function only,
# not called from is_copy_like/novelty_break/agent.py/graph.py yet.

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
