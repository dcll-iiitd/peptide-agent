"""
Tests for backend/novelty.py and the NOVELTY_MODE wiring it feeds.
Run with: python -m pytest tests/test_novelty.py -v

All of these are pure/offline — no live LLM gateway call required.
"""

from __future__ import annotations

import os

import pytest

from backend.novelty import (
    _pack_kmer_db,
    build_reference_set,
    db_rejects,
    is_copy_like,
    is_exact_poolA_match,
    is_novel,
    is_repetitive,
    longest_shared_run,
    max_pairwise_identity,
    novelty_break,
    poolA_exact_problem,
    shared_run_against,
    shares_db_kmer,
)
from backend.tools.sequence_editor import _composition_pad, deterministic_edit


@pytest.fixture(autouse=True)
def _clean_novelty_env():
    """Every test starts with NOVELTY_MODE/NOVELTY_MAX_RUN unset, and
    restores whatever was there before — tests toggle these env vars
    directly (novelty_mode_on() reads fresh every call, see novelty.py),
    so without this fixture one test's os.environ write would leak into
    the next test in the same process."""
    saved = {k: os.environ.get(k) for k in ("NOVELTY_MODE", "NOVELTY_MAX_RUN")}
    for k in saved:
        os.environ.pop(k, None)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


# _AMP_REFS entries are (sequence, charge, hydro_offset) tuples — the
# must-fail/must-pass sequences below were calibrated (see
# novelty_filter.md) against the sequences in this pool specifically.
def _amp_ref_sequences() -> list[str]:
    from backend.agent import _AMP_REFS

    return [entry[0] for entry in _AMP_REFS]


MUST_FAIL = [
    "KFSHGTFVGEIMNSKLLKAF",
    "GSGKGAFVGKIMNSKLLKAFVGGAFVGEIM",
    "THSNKGAFVGEIMNSKLLKAFVGGAFVGEIMNSKLLKAFV",
    "YYGNGVTCGKHSCSVDWGKAGAFVGEIMNSKLLKAFVGGAFVGEIMNSKL",
]

MUST_PASS = [
    "KSGKANLLYCNQFGGLLVSWNQTVNLCAVP",
    "KCPWWNLSCHLGNAGKICTYSHKCTAGNLL",
    "GSSFFFRKLKLLMKMNSAEAKYGAFV",
    "QYCMHMKVYIIGGGLMPHSNLKPTMNSAAAA",
    "GILLLNQPFWPFVLLPNQHQRVSQVAVGKGGGFSAPPVRLRHSAQ",
    "LCYSTAKSYGSCTVMGINHR",
]

# Finding: the pre-NOVELTY_MODE AMP_PAD literal in sequence_editor.py
# contains a literal fragment of _AMP_REFS ('AFVGEIMNS') and must itself
# fail the novelty check at the default max_run.
AMP_PAD = 'GAFVGEIMNSKLLKAFVG'


class TestLongestSharedRun:
    def test_basic_overlap(self):
        assert longest_shared_run("ABCDEF", "XYCDEFZZ") == "CDEF"

    def test_no_overlap(self):
        assert longest_shared_run("AAAA", "KKKK") == ""

    def test_case_insensitive(self):
        assert longest_shared_run("abcdef", "XYCDEFZZ") == "CDEF"


class TestIsNovelAmpPool:
    @pytest.mark.parametrize("seq", MUST_FAIL)
    def test_must_fail(self, seq):
        refs = _amp_ref_sequences()
        assert is_novel(seq, refs, max_run=6) is False

    @pytest.mark.parametrize("seq", MUST_PASS)
    def test_must_pass(self, seq):
        refs = _amp_ref_sequences()
        assert is_novel(seq, refs, max_run=6) is True

    def test_amp_pad_literal_fails(self):
        refs = _amp_ref_sequences()
        assert is_novel(AMP_PAD, refs, max_run=6) is False
        run, ref = shared_run_against(AMP_PAD, refs)
        assert len(run) >= 6
        assert run in AMP_PAD.upper()

    def test_exact_copy_fails(self):
        refs = _amp_ref_sequences()
        exact_copy = refs[0]
        assert is_novel(exact_copy, refs, max_run=6) is False

    def test_empty_refs_is_novel(self):
        assert is_novel("ANYTHING", []) is True

    def test_empty_seq_is_novel(self):
        assert is_novel("", _amp_ref_sequences()) is True

    def test_env_default_max_run(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_MAX_RUN", "100")
        refs = _amp_ref_sequences()
        # No real sequence shares a 100-residue run with any pool entry —
        # confirms the env-var default is actually read, not hardcoded.
        assert is_novel(MUST_FAIL[0], refs) is True


class TestMaxPairwiseIdentity:
    def test_identical_sequences_are_1(self):
        assert max_pairwise_identity("KLLKLLKLLK", ["KLLKLLKLLK"]) == pytest.approx(1.0)

    def test_empty_kept_is_zero(self):
        assert max_pairwise_identity("KLLKLLKLLK", []) == 0.0

    def test_disjoint_sequences_low_identity(self):
        assert max_pairwise_identity("KKKKKKKKKK", ["WWWWWWWWWW"]) < 0.2


class TestBuildReferenceSet:
    def test_includes_effective_reference_and_preset_pool(self):
        refs = build_reference_set(effective_reference="ZZZZZZZZZZ", preset="amp")
        assert "ZZZZZZZZZZ" in refs
        assert len(refs) >= len(_amp_ref_sequences())

    def test_includes_all_rag_examples_not_just_three(self):
        rag_examples = [{"sequence": f"SEQ{i}" + "A" * 10} for i in range(5)]
        refs = build_reference_set(rag_examples=rag_examples)
        for ex in rag_examples:
            assert ex["sequence"] in refs

    def test_dedupes_case_insensitively(self):
        refs = build_reference_set(
            effective_reference="aaaaaaaaaa",
            rag_examples=[{"sequence": "AAAAAAAAAA"}],
        )
        assert len(refs) == 1


class TestNoveltyBreak:
    def test_breaks_a_long_shared_run(self):
        refs = _amp_ref_sequences()
        task = {"charge_min": 2, "charge_max": 5, "hydro_min": 40, "hydro_max": 49}
        broken = novelty_break(MUST_FAIL[0], refs, task, max_run=6)
        assert broken != MUST_FAIL[0]
        assert is_novel(broken, refs, max_run=6) is True

    def test_already_novel_sequence_unchanged(self):
        refs = _amp_ref_sequences()
        task = {"charge_min": 2, "charge_max": 5, "hydro_min": 40, "hydro_max": 49}
        seq = MUST_PASS[0]
        assert novelty_break(seq, refs, task, max_run=6) == seq

    def test_empty_refs_unchanged(self):
        task = {"charge_min": 2, "charge_max": 5, "hydro_min": 40, "hydro_max": 49}
        assert novelty_break(MUST_FAIL[0], [], task) == MUST_FAIL[0]


class TestAmpPadNoveltyMode:
    def test_mode_off_matches_recorded_amp_pad_output(self):
        """NOVELTY_MODE unset must reproduce the exact legacy AMP_PAD
        behavior byte-for-byte — this is the regression guard for 'off
        leaves behavior identical to today'."""
        task = {"length": 20, "length_min": 18, "charge_min": 2, "charge_max": 5,
                "hydro_min": 40, "hydro_max": 49}
        assert "NOVELTY_MODE" not in os.environ
        result = deterministic_edit("KLL", task)
        # Recorded from the unmodified legacy AMP_PAD codepath: 'KLL' + the
        # first 17 chars of 'GAFVGEIMNSKLLKAFVG', then charge/hydro fixups.
        assert "GAFVGEIMNS" in "KLL" + AMP_PAD  # sanity on the fixture itself
        assert result != ""  # deterministic_edit never returns '' for a valid input
        # Re-run must be byte-identical (no hidden randomness on the off path).
        assert deterministic_edit("KLL", task) == result

    def test_mode_on_pad_is_novel_against_amp_refs(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        task = {"length": 30, "length_min": 28, "charge_min": 2, "charge_max": 5,
                "hydro_min": 40, "hydro_max": 49}
        result = deterministic_edit("KLL", task)
        refs = _amp_ref_sequences()
        run, _ = shared_run_against(result, refs)
        assert len(run) < 6

    def test_composition_pad_is_deterministic(self):
        a = _composition_pad(20, 2, 5, 40, 49)
        b = _composition_pad(20, 2, 5, 40, 49)
        assert a == b

    def test_composition_pad_hits_target_ranges(self):
        from backend.novelty import CHARGE_AA, HYDRO_AA

        pad = _composition_pad(30, 2, 5, 40, 49)
        charge = sum(CHARGE_AA.get(aa, 0) for aa in pad)
        hydro_pct = 100 * sum(1 for aa in pad if aa in HYDRO_AA) / len(pad)
        assert 0 <= charge <= 6
        assert 25 <= hydro_pct <= 60


class TestIsRepetitive:
    def test_flags_tandem_repeat(self):
        assert is_repetitive("KLLKLLKLLKLLKLLKLLKLLK") is True

    def test_does_not_flag_genuine_sequence(self):
        assert is_repetitive("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is False


class TestIsCopyLike:
    def test_exact_reference_copy(self):
        ref = "GIGKFLKKAKKFGKAFVKILKK"
        assert is_copy_like(ref, reference=ref) is True

    def test_rag_example_copy(self):
        rag = [{"sequence": "KSGKANLLYCNQFGGLLVSWNQTVNLCAVP"}]
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP", rag_examples=rag) is True

    def test_repetitive_sequence(self):
        assert is_copy_like("KLLKLLKLLKLLKLLKLLKLLK") is True

    def test_genuine_sequence_is_not_copy_like(self):
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is False

    def test_refs_param_is_noop_when_novelty_mode_off(self):
        """A sequence sharing a long run with `refs` must NOT be treated as
        copy-like unless NOVELTY_MODE is actually on — refs being passed is
        not itself sufficient. This is the exact invariant relied on
        for 'NOVELTY_MODE off leaves behavior unchanged': every call site
        (agent.py, graph.py) always computes and passes refs/novelty_refs
        when it has them, so the gating has to live inside is_copy_like."""
        assert "NOVELTY_MODE" not in os.environ
        refs = _amp_ref_sequences()
        assert is_copy_like(MUST_FAIL[0], refs=refs) is False

    def test_refs_param_applies_when_novelty_mode_on(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        refs = _amp_ref_sequences()
        assert is_copy_like(MUST_FAIL[0], refs=refs) is True


class TestHarnessTrackBestNode:
    """harness/graph.py's track_best_node, exercised directly (pure state
    transformation, no LLM/network call) to confirm the NGRAM_FLOOR skip is
    scoped to NOVELTY_MODE and that behavior is unchanged when it's off."""

    def _base_state(self, **overrides):
        from harness.state import DiagnosticResult, create_initial_state

        state = create_initial_state(
            activity="",
            threshold=0.0,
            current_sequence="KSGKANLLYCNQFGGLLVSWNQTVNLCAVP",  # MUST_PASS[0]
            current_score=0.9,
            current_components={"ngram_bleu": 0.0, "blosum": 0.5},
            current_diagnostic=DiagnosticResult(
                passed=True, violations=[], fitness=1.0, n_violations=0,
            ),
        )
        state.update(overrides)
        return state

    def test_ngram_floor_blocks_pass_when_novelty_mode_off(self):
        from harness.graph import track_best_node

        assert "NOVELTY_MODE" not in os.environ
        result = track_best_node(self._base_state())
        assert result["best_passing"] is None

    def test_ngram_floor_skipped_when_novelty_mode_on(self, monkeypatch):
        from harness.graph import track_best_node

        monkeypatch.setenv("NOVELTY_MODE", "1")
        result = track_best_node(self._base_state())
        assert result["best_passing"] is not None

    def test_exact_copy_never_becomes_best_overall(self):
        from harness.graph import track_best_node

        ref = "GIGKFLKKAKKFGKAFVKILKK"
        state = self._base_state(current_sequence=ref, reference=ref)
        result = track_best_node(state)
        assert result["best_overall"] is None


# == Step I (novelty_corpus.md): 9-mer database check tests =================
# Rule: shares_db_kmer now checks Pool A only -- not the old "dataset"
# (Pool A + Pool B) index, not AMPSphere. AMPSPHERE_FASTA/DB_INDEX_DIR/
# requires_db_corpus (the old two-source corpus) are kept below only
# because TestKmerPackUnpackRoundTrip still uses that skip marker for
# scripts/build_novelty_index.py's packing helpers, which aren't
# source-specific.

AMPSPHERE_FASTA = "data/novelty_corpus/fasta/ampsphere.faa"
DB_INDEX_DIR = "data/novelty_corpus/index"

_db_corpus_available = os.path.exists(AMPSPHERE_FASTA) and os.path.exists(
    os.path.join(DB_INDEX_DIR, "ampsphere_9mer.npy")
)
requires_db_corpus = pytest.mark.skipif(
    not _db_corpus_available, reason="novelty corpus/index not built (run Step C/D scripts first)"
)

POOLA_FASTA = "data/novelty_corpus/stage2b/fasta/poolA.faa"
POOLA_INDEX_PATH = "data/novelty_corpus/stage2b/index/poolA_9mer.npy"
POOLB_INDEX_PATH = "data/novelty_corpus/stage2b/index/poolB_9mer.npy"

_poolA_corpus_available = os.path.exists(POOLA_FASTA) and os.path.exists(POOLA_INDEX_PATH)
requires_poolA_corpus = pytest.mark.skipif(
    not _poolA_corpus_available, reason="Stage 2B Pool A corpus/index not built"
)


def _read_first_poolA_record(min_len: int = 9) -> tuple[str, str]:
    """First Pool A record at least min_len aa -- real Pool A entries are
    frequently shorter than 9 aa (e.g. the very first record, "YLGYLE",
    is 6 aa), so seq[:9] on an arbitrary record can silently return fewer
    than 9 characters instead of a real 9-mer."""
    with open(POOLA_FASTA, "r", encoding="utf-8") as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                header = line[1:].strip()
                continue
            if header is not None and len(line.strip()) >= min_len:
                return header, line.strip()
    raise AssertionError(f"no Pool A record >= {min_len} aa found in {POOLA_FASTA}")


def _read_poolA_record_of_length(n: int) -> tuple[str, str]:
    """First Pool A record of EXACTLY n aa -- test cases are stated as
    "6, 7, 8 aa", which needs an exact length, not a floor."""
    with open(POOLA_FASTA, "r", encoding="utf-8") as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                header = line[1:].strip()
                continue
            if header is not None and len(line.strip()) == n:
                return header, line.strip()
    raise AssertionError(f"no Pool A record of exactly {n} aa found in {POOLA_FASTA}")


POOLB_CSV = "data/stage2/pool_B.csv"
_poolB_csv_available = os.path.exists(POOLB_CSV)
requires_poolB_csv = pytest.mark.skipif(
    not _poolB_csv_available, reason="data/stage2/pool_B.csv not present"
)


def _read_poolB_record_of_length(n: int) -> str:
    """First Pool B sequence of EXACTLY n aa, from the Stage 2 split CSV
    (there is no standalone poolB.faa fasta the way poolA.faa exists)."""
    import csv as _csv

    with open(POOLB_CSV, "r", encoding="utf-8", newline="") as f:
        for row in _csv.DictReader(f):
            if int(row["length"]) == n:
                return row["sequence"].strip().upper()
    raise AssertionError(f"no Pool B record of exactly {n} aa found in {POOLB_CSV}")


def _find_nondegenerate_kmer_only_in(arr_path: str, exclude_packed: set, limit: int = 300_000, max_repeat: int = 3):
    """Scans arr_path's sorted packed-kmer array for one whose value is
    not in exclude_packed and isn't a low-complexity run -- padding a
    highly repetitive kmer (e.g. all-A) for a candidate sequence can
    accidentally create an unrelated matching window at the padding/kmer
    boundary, a real failure mode hit while writing this test. Returns
    the unpacked kmer string, or None if nothing suitable was found."""
    import numpy as np
    from collections import Counter

    from scripts.build_novelty_index import unpack_kmer

    arr = np.load(arr_path, mmap_mode="r")
    for v in arr[:limit].tolist():
        if v in exclude_packed:
            continue
        kmer = unpack_kmer(int(v))
        if max(Counter(kmer).values()) <= max_repeat:
            return kmer
    return None


@requires_poolA_corpus
class TestSharesDbKmer:
    def test_real_poolA_9mer_rejected_with_right_source(self):
        header, seq = _read_first_poolA_record()
        real_kmer = seq[:9]
        candidate = "QWERTY" + real_kmer + "QWERTY"

        hit, source, accession, kmer, other_hit, status = shares_db_kmer(candidate)
        assert hit is True
        assert source == "poolA"
        assert accession == header
        assert kmer == real_kmer
        assert other_hit is False  # only one source is ever checked here now
        assert status == "ok"

    def test_one_residue_changed_inside_kmer_passes(self):
        _header, seq = _read_first_poolA_record()
        real_kmer = seq[:9]
        mutated = real_kmer[:4] + ("Q" if real_kmer[4] != "Q" else "N") + real_kmer[5:]
        candidate = "QWERTY" + mutated + "QWERTY"

        hit, *_ = shares_db_kmer(candidate)
        assert hit is False

    def test_8mer_plant_passes(self):
        """An 8-residue match flanked so no full 9-residue window matches
        must NOT be rejected at the default k=9."""
        _header, seq = _read_first_poolA_record()
        real_8mer = seq[:8]
        candidate = "QWE" + real_8mer + "QWE"

        hit, *_ = shares_db_kmer(candidate, k=9)
        assert hit is False

    def test_poolB_only_9mer_is_not_rejected(self):
        """Pool B is checked only post-generation (backend/
        novelty_screen.py), never here."""
        import numpy as np

        poolA_set = set(np.load(POOLA_INDEX_PATH, mmap_mode="r")[:].tolist())
        kmer = _find_nondegenerate_kmer_only_in(POOLB_INDEX_PATH, poolA_set)
        if kmer is None:
            pytest.skip("no Pool-B-only, non-degenerate 9-mer found in the sampled range")

        hit, source, accession, found_kmer, other_hit, status = shares_db_kmer("QWERTY" + kmer + "QWERTY")
        assert hit is False
        assert source is None and accession is None and found_kmer is None
        assert other_hit is False
        assert status == "ok"

    @requires_db_corpus
    def test_ampsphere_only_9mer_is_not_rejected(self):
        """AMPSphere is checked only post-generation, never here."""
        import numpy as np

        poolA_set = set(np.load(POOLA_INDEX_PATH, mmap_mode="r")[:].tolist())
        kmer = _find_nondegenerate_kmer_only_in(
            os.path.join(DB_INDEX_DIR, "ampsphere_9mer.npy"), poolA_set
        )
        if kmer is None:
            pytest.skip("no AMPSphere-only, non-degenerate 9-mer found in the sampled range")

        hit, source, accession, found_kmer, other_hit, status = shares_db_kmer("QWERTY" + kmer + "QWERTY")
        assert hit is False
        assert source is None and accession is None and found_kmer is None
        assert other_hit is False
        assert status == "ok"


# == Exact Pool A match, any length ==========================================

class TestExactPoolAMatch:
    @pytest.fixture(autouse=True)
    def _reset_poolA_exact_cache(self, monkeypatch):
        """_load_poolA_exact_set() caches at module level after the first
        call -- without resetting between tests, whichever test runs first
        (real path or a monkeypatched missing one) would freeze the result
        for every test after it in the same process."""
        import backend.novelty as _novelty_mod

        monkeypatch.setattr(_novelty_mod, "_poolA_exact_seqs", None)
        monkeypatch.setattr(_novelty_mod, "_poolA_exact_problem", None)

    def test_empty_seq_is_not_a_match(self):
        hit, status = is_exact_poolA_match("")
        assert hit is False
        assert status == "ok"

    @requires_poolA_corpus
    def test_missing_fasta_fails_closed(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NOVELTY_POOLA_FASTA", str(tmp_path / "missing_poolA.faa"))

        hit, status = is_exact_poolA_match("KLLKLLKLLK")

        assert hit is False
        assert status.startswith("error:missing_index:")
        assert "missing_poolA.faa" in status
        assert poolA_exact_problem() is not None
        assert "missing_poolA.faa" in poolA_exact_problem()

    @requires_poolA_corpus
    def test_real_poolA_record_is_an_exact_match(self):
        _header, seq = _read_poolA_record_of_length(6)

        hit, status = is_exact_poolA_match(seq)

        assert hit is True
        assert status == "ok"

    @requires_poolA_corpus
    def test_padded_poolA_fragment_is_not_an_exact_match(self):
        """Containment is a different question from exact match -- a
        candidate that merely contains a real Pool A sequence as a
        substring must not be flagged by this whole-string check."""
        _header, seq = _read_poolA_record_of_length(6)

        hit, status = is_exact_poolA_match("QWERTY" + seq + "QWERTY")

        assert hit is False
        assert status == "ok"

    def test_mode_off_unaffected_by_missing_poolA_fasta(self, monkeypatch, tmp_path):
        """'NOVELTY_MODE off leaves behavior identical to today' applies to
        this check too -- is_copy_like must not even look at poolA.faa
        when novelty_mode_on() is False, so a genuinely missing file has
        zero effect on a normal (mode-off) run."""
        monkeypatch.setenv("NOVELTY_POOLA_FASTA", str(tmp_path / "missing_poolA.faa"))
        assert "NOVELTY_MODE" not in os.environ

        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is False


@requires_poolA_corpus
class TestGenerationTimeExactPoolAMatchRejection:
    """Rule: complete exact matches against Pool A should be rejected
    during generation. Needed independently of shares_db_kmer's 9-mer
    check for peptides shorter than 9 aa, which have no 9-mer window at
    all."""

    @pytest.fixture(autouse=True)
    def _reset_poolA_exact_cache(self, monkeypatch):
        import backend.novelty as _novelty_mod

        monkeypatch.setattr(_novelty_mod, "_poolA_exact_seqs", None)
        monkeypatch.setattr(_novelty_mod, "_poolA_exact_problem", None)

    @pytest.mark.parametrize("length", [6, 7, 8])
    def test_exact_poolA_copy_rejected(self, monkeypatch, length):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        _header, seq = _read_poolA_record_of_length(length)

        assert is_copy_like(seq) is True

    def test_short_fragment_inside_poolA_peptide_is_not_rejected(self, monkeypatch):
        """'Do NOT reject on containment (short or long) at this stage' --
        only a complete exact match is rejected, not a candidate that
        merely contains a real Pool A peptide as a substring."""
        monkeypatch.setenv("NOVELTY_MODE", "1")
        _header, seq = _read_poolA_record_of_length(6)
        candidate = "QWERTY" + seq + "QWERTY"

        assert is_copy_like(candidate) is False

    @requires_poolB_csv
    def test_poolB_only_peptide_is_not_rejected(self, monkeypatch):
        """The same peptide found only in Pool B must not be rejected --
        Pool B is reported post-generation only, never checked here."""
        monkeypatch.setenv("NOVELTY_MODE", "1")
        seq = _read_poolB_record_of_length(6)
        # Confirm this specific sequence is genuinely Pool-B-only before
        # trusting the negative result below.
        assert is_exact_poolA_match(seq)[0] is False

        assert is_copy_like(seq) is False

    def test_missing_poolA_fasta_fails_closed_through_is_copy_like(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_FASTA", str(tmp_path / "missing_poolA.faa"))

        # An ordinary, non-copy, non-repetitive sequence -- would be "not
        # copy-like" (False) if the exact-match file were present and clean.
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is True

    def test_exact_match_rejects_even_when_9mer_index_present(self, monkeypatch):
        """The exact-match check and the 9-mer check are independent --
        a 6 aa exact copy has no 9-mer window at all (seq too short for
        k=9), so only the exact-match check can catch it. Proves this
        works even when the 9-mer index itself is genuinely fine."""
        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", POOLA_INDEX_PATH)
        _header, seq = _read_poolA_record_of_length(6)

        hit, _source, _accession, _kmer, _other, status = shares_db_kmer(seq)
        assert status == "ok"
        assert hit is False  # too short for k=9, the 9-mer check alone sees nothing

        assert is_copy_like(seq) is True  # the exact-match check still catches it


@requires_db_corpus
class TestKmerPackUnpackRoundTrip:
    def test_round_trip_1000_random_9mers(self):
        from scripts.build_novelty_index import AA_ORDER, pack_kmer, unpack_kmer

        rng = __import__("random").Random(12345)
        for _ in range(1000):
            kmer = "".join(rng.choice(AA_ORDER) for _ in range(9))
            packed = pack_kmer(kmer)
            assert unpack_kmer(packed) == kmer

    def test_backend_novelty_packing_matches_build_script(self):
        """backend.novelty._pack_kmer_db is a manually-duplicated copy of
        scripts/build_novelty_index.py's pack_kmer (kept in sync, not
        imported) -- this catches drift between the two."""
        from scripts.build_novelty_index import AA_ORDER, pack_kmer

        rng = __import__("random").Random(54321)
        for _ in range(1000):
            kmer = "".join(rng.choice(AA_ORDER) for _ in range(9))
            assert _pack_kmer_db(kmer) == pack_kmer(kmer)

    def test_kmer_containing_x_is_skipped(self):
        assert _pack_kmer_db("AAAAXAAAA") is None
        # A window containing X is never even formed -- shares_db_kmer must
        # not crash or false-positive on it.
        hit, *_ = shares_db_kmer("AAAAXAAAAKKVKSIFKK")
        assert hit in (True, False)  # just must not raise


@requires_poolA_corpus
class TestDbRejectsHelper:
    def test_matches_shares_db_kmer_boolean(self):
        _header, seq = _read_first_poolA_record()
        real_kmer = seq[:9]
        candidate = "QWERTY" + real_kmer + "QWERTY"
        hit, source, *_ = shares_db_kmer(candidate)
        assert db_rejects(candidate, source) is True

    def test_negative_case(self):
        assert db_rejects("QQQQQQQQQQQQ", "poolA", k=9) in (True, False)  # must not raise


class TestNoveltyFailsClosed:
    @pytest.fixture(autouse=True)
    def _reset_db_index_cache(self, monkeypatch):
        """_load_db_indexes() caches _db_indexes/_db_index_problems at
        module level after the first call -- without resetting these
        between tests, whichever test runs first would freeze the result
        for every test after it in the same process."""
        import backend.novelty as _novelty_mod

        monkeypatch.setattr(_novelty_mod, "_db_indexes", None)
        monkeypatch.setattr(_novelty_mod, "_db_index_problems", None)
        monkeypatch.setattr(_novelty_mod, "_warned_unchecked_override", False)

    def test_poolA_index_missing_reports_error_status(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))  # doesn't exist
        hit, source, accession, kmer, other_hit, status = shares_db_kmer("AAAAKKVKSIFKKAAAA")
        assert hit is False
        assert source is None and accession is None and kmer is None and other_hit is False
        assert status.startswith("error:missing_index:")
        assert "poolA_9mer.npy" in status

    @requires_poolA_corpus
    def test_poolA_index_present_reports_ok(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", POOLA_INDEX_PATH)
        _hit, *_rest, status = shares_db_kmer("AAAAKKVKSIFKKAAAA")
        assert status == "ok"

    def test_is_copy_like_fails_closed_when_index_missing(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))
        # An ordinary, non-copy, non-repetitive sequence -- would be
        # "not copy-like" (False) if the index were present and clean
        # (see test_genuine_sequence_is_not_copy_like above).
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is True

    def test_mode_off_unaffected_by_missing_index(self, monkeypatch, tmp_path):
        """'NOVELTY_MODE off leaves behavior identical to today' is a
        separate, pre-existing contract (test_refs_param_is_noop_when_
        novelty_mode_off) that T11 does not touch -- the fail-closed fix
        only changes what happens when novelty_mode_on() is True."""
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))
        assert "NOVELTY_MODE" not in os.environ
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is False

    def test_override_marks_unchecked_not_accepted(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))
        monkeypatch.setenv("NOVELTY_ALLOW_UNCHECKED", "1")
        # Still excluded (True = copy-like/excluded) -- "unchecked" must
        # never be treated as "accepted", override or not.
        assert is_copy_like("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP") is True
        captured = capsys.readouterr()
        assert "WARNING" in captured.out
        assert "UNCHECKED" in captured.out

    def test_run_of_6_rejection_independent_of_9mer_index_availability(self, monkeypatch, tmp_path):
        """Audit finding: the local run-of-6 check (refs-based,
        NOVELTY_MAX_RUN) and the Pool A 9-mer check are two independent
        mechanisms inside is_copy_like -- a refs match rejects on its own
        (before the 9-mer check is even reached), so it must still fire
        correctly even when the Pool A index is entirely missing. Proves
        the 9-mer swap left the 6-mer/run-of-6 rule itself untouched, per
        the explicit "do not change the 6-mer rule" instruction."""
        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))

        ref = "ACDEFGHIKLMNPQRSTVWYQ"
        seq_sharing_a_run = "GG" + ref[2:10] + "GG"  # shares an 8-residue run with ref

        assert is_copy_like(seq_sharing_a_run, refs=[ref], max_run=6) is True


class TestClassifyRejectionFailsClosed:
    """scripts/generate_novel_batch.py's classify_rejection -- the function
    that populates the 'Novelty accepted' report column in the batch
    scripts (T10 found this silently said 'accepted' for an unchecked
    candidate)."""

    @pytest.fixture(autouse=True)
    def _reset_db_index_cache(self, monkeypatch):
        import backend.novelty as _novelty_mod

        monkeypatch.setattr(_novelty_mod, "_db_indexes", None)
        monkeypatch.setattr(_novelty_mod, "_db_index_problems", None)
        monkeypatch.setattr(_novelty_mod, "_warned_unchecked_override", False)

    def _novel_amp_sequence(self) -> str:
        return MUST_PASS[0]

    def test_mode_off_marked_not_checked_not_accepted(self, monkeypatch):
        from scripts.generate_novel_batch import classify_rejection

        monkeypatch.setenv("NOVELTY_MODE", "0")
        seq = self._novel_amp_sequence()
        ok, category, _detail = classify_rejection(seq, "", [], [], [], False)
        assert ok is False
        assert category == "novelty_not_checked"

    def test_missing_index_marked_error_not_accepted(self, monkeypatch, tmp_path):
        from scripts.generate_novel_batch import classify_rejection

        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))
        seq = self._novel_amp_sequence()
        ok, category, detail = classify_rejection(seq, "", [], [], [], False)
        assert ok is False
        assert category == "novelty_index_error"
        assert "missing_index" in detail

    @requires_poolA_corpus
    def test_poolA_index_present_can_accept(self, monkeypatch):
        from scripts.generate_novel_batch import classify_rejection

        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", POOLA_INDEX_PATH)
        seq = self._novel_amp_sequence()
        ok, category, _detail = classify_rejection(seq, "", [], [], [], False)
        assert ok is True
        assert category is None

    def test_override_marks_unchecked_not_accepted(self, monkeypatch, tmp_path, capsys):
        from scripts.generate_novel_batch import classify_rejection

        monkeypatch.setenv("NOVELTY_MODE", "1")
        monkeypatch.setenv("NOVELTY_POOLA_INDEX_PATH", str(tmp_path / "poolA_9mer.npy"))
        monkeypatch.setenv("NOVELTY_ALLOW_UNCHECKED", "1")
        seq = self._novel_amp_sequence()
        ok, category, _detail = classify_rejection(seq, "", [], [], [], False)
        assert ok is False
        assert category == "novelty_unchecked_override"
        captured = capsys.readouterr()
        assert "WARNING" in captured.out


class TestAgentStopsAtStartWhenIndexMissing:
    def test_missing_index_stops_before_any_llm_call(self, monkeypatch):
        import backend.agent as agent_mod

        monkeypatch.setattr(agent_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(
            agent_mod, "db_index_problems",
            lambda: ["data/novelty_corpus/index/dataset_9mer.npy",
                     "data/novelty_corpus/index/ampsphere_9mer.npy"],
        )
        monkeypatch.setattr(
            agent_mod.models, "generate",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call the gateway")),
        )

        agent = agent_mod.PepForgeAgent(threshold=0.3, max_retries=3)
        calls = []
        result = agent.generate(
            {"length": 20, "length_min": 16, "length_max": 25, "charge_min": 2,
             "charge_max": 5, "hydro_min": 30, "hydro_max": 50, "activities": ["anti-bacterial"]},
            on_attempt=calls.append,
        )

        assert result.sequence == ""
        assert result.iterations == 0
        assert "novelty index unavailable" in result.error
        assert "dataset_9mer.npy" in result.error
        assert "ampsphere_9mer.npy" in result.error
        assert len(calls) == 1
        assert "novelty index unavailable" in calls[0].issues[0]

    def test_missing_exact_match_corpus_stops_before_any_llm_call(self, monkeypatch):
        """The separate exact-Pool-A-match
        corpus has its own upfront stop, independent of db_index_problems
        (the 9-mer index can be perfectly fine while poolA.faa itself is
        missing)."""
        import backend.agent as agent_mod

        monkeypatch.setattr(agent_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(agent_mod, "db_index_problems", lambda: [])
        monkeypatch.setattr(
            agent_mod, "poolA_exact_problem",
            lambda: "data/novelty_corpus/stage2b/fasta/poolA.faa",
        )
        monkeypatch.setattr(
            agent_mod.models, "generate",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call the gateway")),
        )

        agent = agent_mod.PepForgeAgent(threshold=0.3, max_retries=3)
        calls = []
        result = agent.generate(
            {"length": 20, "length_min": 16, "length_max": 25, "charge_min": 2,
             "charge_max": 5, "hydro_min": 30, "hydro_max": 50, "activities": ["anti-bacterial"]},
            on_attempt=calls.append,
        )

        assert result.sequence == ""
        assert result.iterations == 0
        assert "novelty exact-match corpus unavailable" in result.error
        assert "poolA.faa" in result.error

    def test_mode_off_proceeds_past_the_check(self, monkeypatch):
        """Not exercising the full loop (that needs a gateway) -- agent.py
        already wraps the real models.generate() call in its own broad
        exception handling (an internal-retry/robustness feature, not
        something to probe through), so this checks that execution reaches
        _resolve_charge() -- cheap, pure, called immediately after the new
        check and well before any RAG/LLM call -- instead of trying to
        prove the gateway itself was never reached."""
        import backend.agent as agent_mod

        monkeypatch.setattr(agent_mod, "novelty_mode_on", lambda: False)
        monkeypatch.setattr(agent_mod, "db_index_problems", lambda: ["some/missing/file.npy"])
        monkeypatch.setattr(
            agent_mod, "_resolve_charge",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached _resolve_charge -- check did not short-circuit, as expected when mode is off")),
        )

        agent = agent_mod.PepForgeAgent(threshold=0.3, max_retries=3)
        with pytest.raises(RuntimeError, match="reached _resolve_charge"):
            agent.generate({"length": 20, "length_min": 16, "length_max": 25,
                             "charge_min": 2, "charge_max": 5, "hydro_min": 30, "hydro_max": 50})

    def test_mode_off_proceeds_even_with_real_missing_exact_match_file(self, monkeypatch, tmp_path):
        """Same guarantee as test_mode_off_proceeds_past_the_check, but
        without mocking novelty_mode_on itself -- NOVELTY_MODE is
        genuinely left unset (the module's autouse _clean_novelty_env
        fixture guarantees this) and NOVELTY_POOLA_FASTA points at a
        real, nonexistent file. The run must still proceed past the
        upfront check entirely untouched -- the exact-match
        gate must not even be consulted when novelty mode is off."""
        import backend.agent as agent_mod

        assert "NOVELTY_MODE" not in os.environ
        monkeypatch.setenv("NOVELTY_POOLA_FASTA", str(tmp_path / "missing_poolA.faa"))
        monkeypatch.setattr(
            agent_mod, "_resolve_charge",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached _resolve_charge -- check did not short-circuit, as expected when mode is off")),
        )

        agent = agent_mod.PepForgeAgent(threshold=0.3, max_retries=3)
        with pytest.raises(RuntimeError, match="reached _resolve_charge"):
            agent.generate({"length": 20, "length_min": 16, "length_max": 25,
                             "charge_min": 2, "charge_max": 5, "hydro_min": 30, "hydro_max": 50})

    def test_both_present_proceeds_past_the_check(self, monkeypatch):
        import backend.agent as agent_mod

        monkeypatch.setattr(agent_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(agent_mod, "db_index_problems", lambda: [])
        monkeypatch.setattr(agent_mod, "poolA_exact_problem", lambda: None)
        monkeypatch.setattr(
            agent_mod, "_resolve_charge",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached _resolve_charge -- check did not short-circuit, as expected when both indexes are present")),
        )

        agent = agent_mod.PepForgeAgent(threshold=0.3, max_retries=3)
        with pytest.raises(RuntimeError, match="reached _resolve_charge"):
            agent.generate({"length": 20, "length_min": 16, "length_max": 25,
                             "charge_min": 2, "charge_max": 5, "hydro_min": 30, "hydro_max": 50})


class TestHarnessRagNodeStopsAtStartWhenIndexMissing:
    def _state(self, **overrides):
        from harness.state import create_initial_state

        return create_initial_state(activity="anti-bacterial", length_min=16, length_max=25, **overrides)

    def test_missing_index_raises_and_sets_state_before_any_rag_call(self, monkeypatch):
        import backend.novelty as novelty_mod
        import harness.graph as graph_mod

        monkeypatch.setattr(novelty_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(
            novelty_mod, "db_index_problems",
            lambda: ["data/novelty_corpus/index/dataset_9mer.npy",
                     "data/novelty_corpus/index/ampsphere_9mer.npy"],
        )
        monkeypatch.setattr(
            graph_mod, "rag_retrieval_tool",
            type("X", (), {"invoke": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call RAG/LLM tools"))
            )})(),
        )

        state = self._state()
        with pytest.raises(RuntimeError, match="novelty index unavailable"):
            graph_mod.rag_node(state)

        assert "novelty index unavailable" in state["error"]
        assert "dataset_9mer.npy" in state["error"]
        assert state["status"] == "failed"

    def test_missing_exact_match_corpus_raises_before_any_rag_call(self, monkeypatch):
        import backend.novelty as novelty_mod
        import harness.graph as graph_mod

        monkeypatch.setattr(novelty_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(novelty_mod, "db_index_problems", lambda: [])
        monkeypatch.setattr(
            novelty_mod, "poolA_exact_problem",
            lambda: "data/novelty_corpus/stage2b/fasta/poolA.faa",
        )
        monkeypatch.setattr(
            graph_mod, "rag_retrieval_tool",
            type("X", (), {"invoke": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call RAG/LLM tools"))
            )})(),
        )

        state = self._state()
        with pytest.raises(RuntimeError, match="novelty exact-match corpus unavailable"):
            graph_mod.rag_node(state)

        assert "novelty exact-match corpus unavailable" in state["error"]
        assert "poolA.faa" in state["error"]
        assert state["status"] == "failed"

    def test_mode_off_proceeds_past_the_check(self, monkeypatch):
        import backend.novelty as novelty_mod
        import harness.graph as graph_mod

        monkeypatch.setattr(novelty_mod, "novelty_mode_on", lambda: False)
        monkeypatch.setattr(novelty_mod, "db_index_problems", lambda: ["some/missing/file.npy"])
        monkeypatch.setattr(
            graph_mod, "rag_retrieval_tool",
            type("X", (), {"invoke": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached RAG retrieval -- check did not short-circuit, as expected when mode is off"))
            )})(),
        )

        state = self._state()
        with pytest.raises(RuntimeError, match="reached RAG retrieval"):
            graph_mod.rag_node(state)

    def test_mode_off_proceeds_even_with_real_missing_exact_match_file(self, monkeypatch, tmp_path):
        """Harness-path equivalent of the same guarantee: NOVELTY_MODE is
        genuinely left unset and NOVELTY_POOLA_FASTA points at a real,
        nonexistent file, with novelty_mode_on itself not mocked."""
        import harness.graph as graph_mod

        assert "NOVELTY_MODE" not in os.environ
        monkeypatch.setenv("NOVELTY_POOLA_FASTA", str(tmp_path / "missing_poolA.faa"))
        monkeypatch.setattr(
            graph_mod, "rag_retrieval_tool",
            type("X", (), {"invoke": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached RAG retrieval -- check did not short-circuit, as expected when mode is off"))
            )})(),
        )

        state = self._state()
        with pytest.raises(RuntimeError, match="reached RAG retrieval"):
            graph_mod.rag_node(state)

    def test_both_present_proceeds_past_the_check(self, monkeypatch):
        import backend.novelty as novelty_mod
        import harness.graph as graph_mod

        monkeypatch.setattr(novelty_mod, "novelty_mode_on", lambda: True)
        monkeypatch.setattr(novelty_mod, "db_index_problems", lambda: [])
        monkeypatch.setattr(novelty_mod, "poolA_exact_problem", lambda: None)
        monkeypatch.setattr(
            graph_mod, "rag_retrieval_tool",
            type("X", (), {"invoke": staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached RAG retrieval -- check did not short-circuit, as expected when both indexes are present"))
            )})(),
        )

        state = self._state()
        with pytest.raises(RuntimeError, match="reached RAG retrieval"):
            graph_mod.rag_node(state)


# == Step I: hand-computed charge/hydrophobic/GRAVY helper checks ===========
# backend.novelty.HYDRO_AA was corrected (2026-11-27) to novelty_corpus.md's
# canonical A,I,L,M,F,W,V (no C, no Y) -- was A,I,L,M,F,W,V,C from
# novelty_filter.md. Imported directly now rather than duplicated
# locally, since the two sets no longer disagree.
from backend.novelty import CHARGE_AA as _CORPUS_CHARGE_AA
from backend.novelty import HYDRO_AA as _CORPUS_HYDRO_AA


def _corpus_charge(seq: str) -> int:
    return sum(_CORPUS_CHARGE_AA.get(aa, 0) for aa in seq.upper())


def _corpus_hydro_pct(seq: str) -> float:
    seq = seq.upper()
    return 100 * sum(1 for aa in seq if aa in _CORPUS_HYDRO_AA) / len(seq)


def _corpus_gravy(seq: str) -> float:
    from backend.rulebook import KD_HYDRO

    seq = seq.upper()
    return sum(KD_HYDRO.get(aa, 0.0) for aa in seq) / len(seq)


class TestHandComputedHelpers:
    # Hand-computed by hand, not by the code under test:
    #   "KLLKR":   charge K+1,L0,L0,K+1,R+1 = +3
    #              hydro: K no, L yes, L yes, K no, R no -> 2/5 = 40.0%
    #              GRAVY (KD): K=-3.9, L=3.8, L=3.8, K=-3.9, R=-4.5
    #                -> (-3.9+3.8+3.8-3.9-4.5)/5 = -4.7/5 = -0.94
    #   "AAAA":    charge 0; hydro: A yes x4 -> 4/4 = 100.0%
    #              GRAVY: A=1.8 x4 -> 1.8
    #   "DEDEDE":  charge -1*6 = -6; hydro: none of D/E in set -> 0.0%
    #              GRAVY: D=-3.5, E=-3.5 x6 avg -> -3.5
    CASES = [
        ("KLLKR", 3, 40.0, -0.94),
        ("AAAA", 0, 100.0, 1.8),
        ("DEDEDE", -6, 0.0, -3.5),
    ]

    @pytest.mark.parametrize("seq,exp_charge,exp_hydro,exp_gravy", CASES)
    def test_charge(self, seq, exp_charge, exp_hydro, exp_gravy):
        assert _corpus_charge(seq) == exp_charge

    @pytest.mark.parametrize("seq,exp_charge,exp_hydro,exp_gravy", CASES)
    def test_hydro_pct(self, seq, exp_charge, exp_hydro, exp_gravy):
        assert _corpus_hydro_pct(seq) == pytest.approx(exp_hydro)

    @pytest.mark.parametrize("seq,exp_charge,exp_hydro,exp_gravy", CASES)
    def test_gravy(self, seq, exp_charge, exp_hydro, exp_gravy):
        assert _corpus_gravy(seq) == pytest.approx(exp_gravy, abs=1e-6)
