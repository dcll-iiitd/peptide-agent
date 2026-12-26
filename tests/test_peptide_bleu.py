"""
Tests for backend/peptide_bleu.py
(.claude/updates/stage3_peptidebleu/peptidebleu_small_fix_plan.md).

No test file existed for this module before this task. Covers the plan's
two changes:
  1. HYDROPHOBIC_AAS -> aa_tables.HYDROPHOBIC (Y no longer hydrophobic).
  2. Any character outside ACDEFGHIKLMNPQRSTVWY (in either sequence) now
     scores 0.0 for every component, instead of being silently stripped.
All seven component formulations and weights are unchanged by this task
(confirmed by the pre-existing pytest suite still passing unmodified).

Run with: python -m pytest tests/test_peptide_bleu.py -v
"""

from __future__ import annotations

import pytest

from backend.aa_tables import HYDROPHOBIC
from backend.peptide_bleu import (
    classify_sequence,
    peptide_metric,
    score_components,
)


class TestHydrophobicSetFromAaTables:
    """Change 1: backend.peptide_bleu no longer defines its own
    hydrophobic set -- it uses aa_tables.HYDROPHOBIC (A,F,I,L,M,V,W --
    no Y, unlike the old hand-written 'AVILMFYW')."""

    def test_property_distribution_treats_y_as_not_hydrophobic(self):
        """C5 (property_distribution): an all-A reference vs an all-Y
        prediction used to score 1.0 (Y counted hydrophobic, same as A)
        and now scores 0.0 (Y no longer hydrophobic, A still is) --
        hand-computed and confirmed against the real aa_tables.HYDROPHOBIC
        set, not just asserted against a hardcoded expectation."""
        assert "Y" not in HYDROPHOBIC
        assert "A" in HYDROPHOBIC

        result = score_components("AAAA", "YYYY")["property_distribution"]

        assert result == 0.0

    def test_classify_sequence_treats_y_as_not_hydrophobic(self):
        assert classify_sequence("YYYY")["hydrophobic_percent"] == 0.0
        assert classify_sequence("AAAA")["hydrophobic_percent"] == 100.0

    def test_c3_hydrophobicity_component_unaffected(self):
        """C3 ('hydrophobicity') never used HYDROPHOBIC_AAS -- it uses the
        continuous KD_HYDRO scale -- so Change 1 must not touch it. Uses a
        pair whose KD-based score doesn't collapse to the 0.0 floor, so a
        regression that broke this component wouldn't hide behind a
        coincidental zero."""
        from backend.peptide_bleu import KD_HYDRO

        ref, pred = "LLLL", "YLLL"
        avg = lambda s: sum(KD_HYDRO[aa] for aa in s) / len(s)
        diff = abs(avg(ref) - avg(pred))
        scale = max(abs(avg(ref)), 1.0)
        expected = max(0.0, 1.0 - diff / scale)

        comp = score_components(ref, pred)

        assert 0.0 < expected < 1.0  # sanity: the hand-computed value itself isn't trivial
        assert comp["hydrophobicity"] == pytest.approx(expected)


class TestInvalidCharactersScoreZero:
    """Change 2: a character outside the 20 canonical amino acids, in
    either sequence, makes the whole pair score 0.0 -- no longer silently
    stripped before scoring."""

    ALL_ZERO = {
        "ngram_bleu": 0.0, "charge": 0.0, "hydrophobicity": 0.0,
        "functional_group": 0.0, "property_distribution": 0.0,
        "structural": 0.0, "blosum": 0.0,
    }

    def test_b_in_reference_scores_zero(self):
        assert peptide_metric("KLLBKLL", "KLLKLLK") == 0.0

    def test_b_in_prediction_scores_zero(self):
        assert peptide_metric("KLLKLLK", "KLLBKLL") == 0.0

    def test_score_components_all_zero_when_reference_invalid(self):
        assert score_components("KLLBKLL", "KLLKLLK") == self.ALL_ZERO

    def test_score_components_all_zero_when_prediction_invalid(self):
        assert score_components("KLLKLLK", "KLLBKLL") == self.ALL_ZERO

    @pytest.mark.parametrize("bad_char", ["B", "Z", "U", "O", "X", "*", "-", "1"])
    def test_each_non_canonical_character_scores_zero(self, bad_char):
        pred = f"KLL{bad_char}KLL"
        assert peptide_metric("KLLKLLKLL", pred) == 0.0
        assert score_components("KLLKLLKLL", pred) == self.ALL_ZERO

    def test_valid_sequences_unaffected_by_the_new_check(self):
        """Sanity: the invalid-character check doesn't zero out ordinary,
        fully-canonical sequences."""
        score = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK")
        assert score > 0.0
        assert score != 0.0


class TestCaseAndWhitespaceUnchanged:
    """Plan: 'keep whatever the code already does about letter case and
    surrounding whitespace.' Existing behaviour (documented in
    .claude/updates/peptidebleu_callers.md): the code upper-cases first,
    so comparison is case-insensitive; whitespace (and any other
    non-canonical character, before this change) was silently stripped
    out before scoring. After Change 2, whitespace specifically is still
    tolerated/stripped -- only non-whitespace invalid characters now
    zero the score."""

    def test_lowercase_scores_the_same_as_uppercase(self):
        lower = peptide_metric("kllkllkllk", "KLLKLFKLLK")
        upper = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK")
        assert lower == upper
        assert lower != 0.0

    def test_mixed_case_scores_the_same_as_uppercase(self):
        mixed = peptide_metric("KllKllKllK", "kLLkLFkLLK")
        upper = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK")
        assert mixed == upper

    def test_surrounding_whitespace_does_not_change_the_score(self):
        padded = peptide_metric("  KLLKLLKLLK  ", "KLLKLFKLLK")
        unpadded = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK")
        assert padded == unpadded
        assert padded != 0.0

    def test_internal_whitespace_is_tolerated_not_invalid(self):
        """A space is not one of the 20 canonical letters, but it is not
        treated as an 'invalid character' for Change 2's purposes either
        -- it's stripped out exactly like _clean() always stripped it."""
        with_space = peptide_metric("KLLK LLKLLK", "KLLKLFKLLK")
        without_space = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK")
        assert with_space == without_space
        assert with_space != 0.0


class TestIdenticalValidSequencesStillScoreOne:
    def test_identical_valid_sequence_scores_one(self):
        assert peptide_metric("ACDEFGHIKLMN", "ACDEFGHIKLMN") == 1.0

    def test_identical_valid_sequence_components_all_one(self):
        comp = score_components("ACDEFGHIKLMN", "ACDEFGHIKLMN")
        assert all(v == pytest.approx(1.0) for v in comp.values())


class TestVerboseReportsInvalidClearly:
    def test_verbose_does_not_raise_and_reports_invalid(self, capsys):
        score = peptide_metric("KLLBKLL", "KLLKLLK", verbose=True)

        assert score == 0.0
        captured = capsys.readouterr()
        assert "INVALID" in captured.out

    def test_verbose_on_valid_sequences_unaffected(self, capsys):
        score = peptide_metric("KLLKLLKLLK", "KLLKLFKLLK", verbose=True)

        captured = capsys.readouterr()
        assert "INVALID" not in captured.out
        assert "ngram_bleu" in captured.out
        assert score != 0.0
