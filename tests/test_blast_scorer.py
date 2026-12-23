"""
Tests for backend/blast_scorer.py: BLAST_DB_PATH now defaults to the
frozen combined_v2 db (Pool A + Pool B + AMPSphere + UniProt, built
outside this repo); closest_match_sequence resolution falls back to
COMBINED_V2_FASTA_FALLBACK when the db-adjacent .fasta hasn't been
copied into place yet; closest_match_source surfaces the header's
"|"-prefix; a missing database fails closed (never silently auto-builds
a different db under the configured name, never reports "novel" for a
database that couldn't be checked).

No test existed for this module before now. Run with:
python -m pytest tests/test_blast_scorer.py -v
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import backend.blast_scorer as blast_scorer
from backend.blast_scorer import _resolve_closest_match_fasta, assess_novelty


class TestDefaultDbPath:
    def test_default_points_at_frozen_combined_v2(self):
        # Reads the source text directly, not the already-imported
        # module's BLAST_DB_PATH constant: this repo's local .env sets
        # BLAST_DB_PATH=data/blast_db/known_peptides_db (the old legacy
        # default), so whichever test module triggers load_dotenv() first
        # in a full-suite run would make that override visible process-
        # wide before this module's own import -- same reasoning as
        # tests/test_peptide_retriever.py's analogous test for
        # PEPTIDE_INDEX_PATH.
        source = Path(blast_scorer.__file__).read_text(encoding="utf-8")
        assert '"data/novelty_corpus/stage2b/blastdb/combined_v2/combined_v2"' in source


class TestResolveClosestMatchFasta:
    def test_prefers_db_adjacent_fasta_when_present(self, monkeypatch, tmp_path):
        db_path = str(tmp_path / "combined_v2")
        (tmp_path / "combined_v2.fasta").write_text(">x\nACDE\n")
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", db_path)
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(tmp_path / "does_not_exist.faa"))

        assert _resolve_closest_match_fasta() == str(tmp_path / "combined_v2.fasta")

    def test_falls_back_when_db_adjacent_fasta_missing(self, monkeypatch, tmp_path):
        db_path = str(tmp_path / "combined_v2")  # no "{db_path}.fasta" written
        fallback = tmp_path / "fasta" / "combined_v2.faa"
        fallback.parent.mkdir()
        fallback.write_text(">x\nACDE\n")
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", db_path)
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(fallback))

        assert _resolve_closest_match_fasta() == str(fallback)

    def test_none_when_neither_exists(self, monkeypatch, tmp_path):
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", str(tmp_path / "combined_v2"))
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(tmp_path / "missing.faa"))

        assert _resolve_closest_match_fasta() is None


class TestMissingDatabase:
    def test_missing_db_returns_explicit_status_never_novel(self, monkeypatch):
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: False)
        built = {"called": False}

        def _fake_build(*a, **k):
            built["called"] = True
            return True

        monkeypatch.setattr(blast_scorer, "build_blast_db", _fake_build)

        result = assess_novelty("ACDEFGHIKLMNPQRSTVWY")

        # Never silently builds a *different* db under the configured name.
        assert built["called"] is False
        assert result["error"] is not None
        assert "BLAST database not found" in result["error"]
        assert result["novelty_label"] == "unknown"
        assert result["novelty_label"] != "novel"
        assert result["similarity_score"] is None
        assert result["closest_match_id"] is None
        assert result["closest_match_sequence"] is None
        assert result["closest_match_source"] is None


def _make_fake_run(tsv_text: str):
    def _fake_run(cmd, **kwargs):
        match = re.search(r'-out (\S+)', cmd)
        with open(match.group(1), "w") as f:
            f.write(tsv_text)

        class _Result:
            returncode = 0

        return _Result()

    return _fake_run


class TestAssessNoveltyFound:
    def test_found_resolves_closest_match_via_fallback_fasta(self, monkeypatch, tmp_path):
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", str(tmp_path / "combined_v2"))  # no .fasta next to it

        fallback = tmp_path / "combined_v2.faa"
        fallback.write_text(">PoolA|row42\nKLLKLLKLLK\n")
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(fallback))

        # pident=96, qcovs=100 -> similarity_score = 0.96 -> "known"
        tsv = "query\tPoolA|row42\t96.0\t10\t100\t1e-05\t50.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("KLLKLLKLLK")

        assert result["error"] is None
        assert result["similarity_score"] == pytest.approx(0.96)
        assert result["novelty_label"] == "known"
        assert result["closest_match_id"] == "PoolA|row42"
        assert result["closest_match_sequence"] == "KLLKLLKLLK"
        assert result["closest_match_source"] == "PoolA"

    def test_found_but_fasta_unresolvable_still_reports_real_label(self, monkeypatch, tmp_path):
        """A missing fasta only blanks closest_match_sequence -- the real
        BLAST hit (from the .phr/.pin/.psq db files, not the fasta) still
        drives novelty_label correctly, never defaulting to 'novel'."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", str(tmp_path / "combined_v2"))
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(tmp_path / "also_missing.faa"))

        tsv = "query\tPoolA|row42\t96.0\t10\t100\t1e-05\t50.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("KLLKLLKLLK")

        assert result["novelty_label"] == "known"
        assert result["closest_match_id"] == "PoolA|row42"
        assert result["closest_match_source"] == "PoolA"
        assert result["closest_match_sequence"] is None


class TestAssessNoveltyNotFound:
    def test_not_found_is_genuinely_novel(self, monkeypatch, tmp_path):
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", str(tmp_path / "combined_v2"))
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(tmp_path / "missing.faa"))
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(""))  # empty TSV -- no hits

        result = assess_novelty("ACDEFGHIKLMNPQRSTVWY")

        assert result["error"] is None
        assert result["similarity_score"] == 0.0
        assert result["novelty_label"] == "novel"
        assert result["closest_match_id"] is None
        assert result["closest_match_sequence"] is None
        assert result["closest_match_source"] is None


class TestCutoffsUnchanged:
    """Do not change any threshold or rule value -- pins the exact
    boundaries (>=0.95 known, >=0.70 similar, >=0.40 low_similarity)."""

    def _run_with_score(self, monkeypatch, tmp_path, pident, qcovs):
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", str(tmp_path / "combined_v2"))
        monkeypatch.setattr(blast_scorer, "COMBINED_V2_FASTA_FALLBACK", str(tmp_path / "missing.faa"))
        tsv = f"query\tPoolA|row1\t{pident}\t10\t{qcovs}\t1e-05\t50.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))
        return assess_novelty("ACDEFGHIKLMNPQRSTVWY")

    def test_0_95_is_known(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 95.0, 100.0)["novelty_label"] == "known"

    def test_just_below_0_95_is_similar(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 94.9, 100.0)["novelty_label"] == "similar"

    def test_0_70_is_similar(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 70.0, 100.0)["novelty_label"] == "similar"

    def test_just_below_0_70_is_low_similarity(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 69.9, 100.0)["novelty_label"] == "low_similarity"

    def test_0_40_is_low_similarity(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 40.0, 100.0)["novelty_label"] == "low_similarity"

    def test_just_below_0_40_is_novel(self, monkeypatch, tmp_path):
        assert self._run_with_score(monkeypatch, tmp_path, 39.9, 100.0)["novelty_label"] == "novel"


class TestShortPeptideKnownRequiresExactMatch:
    """Rule: for sequences shorter than SHORT_PEPTIDE_LEN_THRESHOLD
    (9 aa), 'known' requires a
    genuine exact whole-sequence match -- checked via
    backend.novelty_screen.containment(), independent of (and overriding)
    whatever BLAST's own 0.95/0.70/0.40 cutoffs would have said."""

    def test_real_exact_match_ylgyle_is_known(self, monkeypatch):
        """YLGYLE is a real, exact 6 aa Pool A peptide (PoolA|row0).
        BLAST itself is mocked to report ZERO hits (label would be
        'novel' under the old cutoff-only logic) to prove the override
        is independent of whatever BLAST concluded."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(""))  # no hits

        result = assess_novelty("YLGYLE")

        assert result["novelty_label"] == "known"
        assert result["similarity_score"] == 1.0
        assert result["closest_match_sequence"] == "YLGYLE"
        assert result["closest_match_id"] == "PoolA|row0"
        assert result["closest_match_source"] == "PoolA"

    def test_real_exact_match_agwnip_is_known(self, monkeypatch):
        """AGWNIP is a real, exact 6 aa Pool B peptide (PoolB|row14) --
        this is the specific case the plan's fix targets: BLAST itself
        is mocked to report its top hit against a DIFFERENT, unrelated
        id (simulating the bug being fixed -- the badge previously
        showed PoolA|row552 while the real identical copy was
        PoolB|row14). The corrected source must be the pool that
        actually holds the identical copy, not whichever BLAST picked."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        tsv = "query\tPoolA|row999999\t97.0\t6\t100\t3.0\t20.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("AGWNIP")

        assert result["novelty_label"] == "known"
        assert result["similarity_score"] == 1.0
        assert result["closest_match_sequence"] == "AGWNIP"
        assert result["closest_match_id"] == "PoolB|row14"
        assert result["closest_match_source"] == "PoolB"

    def test_contained_but_not_identical_is_not_known(self, monkeypatch):
        """A short sequence that is only contained inside a longer
        peptide (not itself a whole corpus entry) must not be 'known',
        even though BLAST's own cutoff would say so here (pident=100,
        qcovs=100 over the whole short query -> similarity 1.0)."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "_screen_identical_match", lambda seq: (True, None))
        tsv = "query\tPoolA|row1\t100.0\t8\t100\t1e-04\t30.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("KLLKLLKL")  # 8 aa

        assert result["novelty_label"] != "known"
        assert result["novelty_label"] == "similar"  # stepped down one notch from "known"
        # Bullet 4 of the plan: identity/BLAST-hit fields stay as BLAST
        # computed them for the not-exact case -- only the label changes.
        assert result["similarity_score"] == pytest.approx(1.0)
        assert result["closest_match_id"] == "PoolA|row1"

    def test_chance_blast_hit_with_weak_evalue_is_not_known(self, monkeypatch):
        """A short made-up sequence can score a deceptively high
        pident*qcovs against an unrelated chance hit (this scoring
        formula never looks at E-value at all) -- with E-value in the
        weak 2-8 range here, confirms the exact-match requirement still
        overrides a high but coincidental score."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "_screen_identical_match", lambda seq: (True, None))
        tsv = "query\tAMPSphere|xyz\t95.0\t8\t100\t5.0\t18.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("QWERTYQW")  # 8 aa, made up

        assert result["novelty_label"] != "known"

    def test_8aa_uses_short_rule(self, monkeypatch):
        """8 aa is strictly below the 9 aa threshold -- the exact-match
        override applies (a high BLAST score alone is not enough)."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "_screen_identical_match", lambda seq: (True, None))
        tsv = "query\tPoolA|row1\t99.0\t8\t100\t1e-05\t25.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        query = "QWERTYQW"
        assert len(query) == 8
        result = assess_novelty(query)

        assert result["novelty_label"] != "known"

    def test_9aa_uses_old_rule(self, monkeypatch):
        """9 aa is NOT short -- the exact-match override must not even
        be consulted; a high BLAST score is still reported as 'known'
        exactly as before this phase."""
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)

        def _must_not_be_called(seq):
            raise AssertionError("short-peptide exact-match check must not run for a 9 aa query")

        monkeypatch.setattr(blast_scorer, "_screen_identical_match", _must_not_be_called)
        tsv = "query\tPoolA|row1\t99.0\t9\t100\t1e-05\t28.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        query = "QWERTYQWE"
        assert len(query) == 9
        result = assess_novelty(query)

        assert result["novelty_label"] == "known"

    def test_missing_exact_match_corpus_returns_unknown_never_novel(self, monkeypatch):
        monkeypatch.setattr(blast_scorer, "_check_blast_available", lambda: True)
        monkeypatch.setattr(blast_scorer, "_db_exists", lambda: True)
        monkeypatch.setattr(blast_scorer, "_screen_identical_match", lambda seq: (False, None))
        tsv = "query\tPoolA|row1\t10.0\t8\t100\t9.0\t10.0\n"
        monkeypatch.setattr(blast_scorer.subprocess, "run", _make_fake_run(tsv))

        result = assess_novelty("QWERTYQW")

        assert result["novelty_label"] == "unknown"
        assert result["novelty_label"] != "novel"
        assert result["error"] is not None


class TestScreenIdenticalMatchHelper:
    def test_real_exact_match_found(self):
        from backend.blast_scorer import _screen_identical_match

        checked, match = _screen_identical_match("YLGYLE")

        assert checked is True
        assert match is not None
        assert match["id"] == "PoolA|row0"
        assert match["source"] == "PoolA"

    def test_no_exact_match_found(self):
        from backend.blast_scorer import _screen_identical_match

        checked, match = _screen_identical_match("QWERTYQWE")

        assert checked is True
        assert match is None

    def test_missing_corpus_reports_not_checked(self, monkeypatch):
        import backend.novelty_screen as novelty_screen_mod

        monkeypatch.setattr(
            novelty_screen_mod, "load_resources",
            lambda *a, **k: {"fasta_problem": "combined_v2.faa missing", "sequences": []},
        )

        from backend.blast_scorer import _screen_identical_match

        checked, match = _screen_identical_match("YLGYLE")

        assert checked is False
        assert match is None


REAL_COMBINED_V2_DB = "data/novelty_corpus/stage2b/blastdb/combined_v2/combined_v2"
_real_db_available = os.path.exists(f"{REAL_COMBINED_V2_DB}.phr")
requires_real_combined_v2_db = pytest.mark.skipif(
    not _real_db_available, reason="Stage 2B combined_v2 BLAST db not present"
)


@requires_real_combined_v2_db
class TestRealCombinedV2Integration:
    def test_real_db_adjacent_fasta_already_copied_into_place(self, monkeypatch):
        """Confirms the specific manual step of copying combined_v2.faa
        to that name next to the db has actually landed in this checkout
        -- if true, the fallback path in
        _resolve_closest_match_fasta is a safety net, not the live path.
        Monkeypatches BLAST_DB_PATH explicitly rather than relying on the
        module's live value: this repo's local .env overrides
        BLAST_DB_PATH to the old legacy default, so the ambient value
        can't be trusted to reflect the new code default here."""
        monkeypatch.setattr(blast_scorer, "BLAST_DB_PATH", REAL_COMBINED_V2_DB)

        assert blast_scorer._resolve_closest_match_fasta() == f"{REAL_COMBINED_V2_DB}.fasta"
