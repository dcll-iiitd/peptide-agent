"""
Tests for new rulebook (Stage 1): backend/aa_tables.py, the merged
backend/rulebook.py (Step D1b, Step D5 -- rulebook_updated_v3.py's
bands/composition_flags no longer exist as a separate module, they were
merged into backend/rulebook.py; Step D6 -- check()/RulebookResult/
CriterionResult don't exist at all any more, folded directly into
validate_sequence(), which is the only validation function) and the
harness gate (harness/diagnostic.py + harness/descriptor.py, Step D2b).
See .claude/rulebook_v3.md Step E.

Run with: python -m pytest tests/test_rulebook.py -v
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from backend import aa_tables
from backend.prompt_builder import rag_example_hydro_pct
from backend.rulebook import CHARGE_MAP, HYDROPHOBIC_AAS, KD_HYDRO, validate_sequence
from harness.diagnostic import check_sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

FULL_TASK = {
    "length_min": 10, "length_max": 50,
    "charge_min": 2, "charge_max": 5,
    "hydro_min": 30, "hydro_max": 50,
}

# (sequence, expected `valid`) -- only reference #8 fails under the new
# gate (hydrophobic% drops to 25.0 once Y/C no longer count as
# hydrophobic). See .claude/rulebook_v3.md Verification sequences.
REFERENCE_TEN = [
    ("KSGKANLLYCNQFGGLLVSWNQTVNLCAVP", True),
    ("KCPWWNLSCHLGNAGKICTYSHKCTAGNLL", True),
    ("KFSHGTFVGEIMNSKLLKAF", True),
    ("GSSFFFRKLKLLMKMNSAEAKYGAFV", True),
    ("QYCMHMKVYIIGGGLMPHSNLKPTMNSAAAA", True),
    ("GILLLNQPFWPFVLLPNQHQRVSQVAVGKGGGFSAPPVRLRHSAQ", True),
    ("GSGKGAFVGKIMNSKLLKAFVGGAFVGEIM", True),
    ("LCYSTAKSYGSCTVMGINHR", False),
    ("THSNKGAFVGEIMNSKLLKAFVGGAFVGEIMNSKLLKAFV", True),
    ("YYGNGVTCGKHSCSVDWGKAGAFVGEIMNSKLLKAFVGGAFVGEIMNSKL", True),
]

# All ten pass; #6 carries an odd-cysteine flag but is still valid.
CURRENT_TEN = [
    "KFLHFSNNWAMITSLGQTGK",
    "GLLRWFELRQVQVIIKYLQQQKPIKYLQQQ",
    "GIGKLITFNKATMSGGGFQWGGSWLNMIAVTNVTTQSNSSAQQ",
    "GIGKQGTISTIWAKGSANTVNMQNLGLQFS",
    "THINKANTTWQAVKTIISFSSGMQNNGGLI",
    "STNQLFRKIVYIWHNQTCFL",
    "THINKQNNLSNASKFTAVGILSMVQQWFGATTQNIGMGGSSWS",
    "KKKKKALLLVSAWYHVN",
    "STKKLLRKILLL",
    "KLASPVYKAFN",
]

ALL_TWENTY = [s for s, _ in REFERENCE_TEN] + CURRENT_TEN


# ── the ten reference candidates ────────────────────────────────────────────

class TestReferenceTen:
    @pytest.mark.parametrize("seq,expected_valid", REFERENCE_TEN)
    def test_reference_ten(self, seq, expected_valid):
        v = validate_sequence(seq, FULL_TASK)
        assert v["valid"] is expected_valid, f"{seq}: issues={v['issues']}"


# ── single-criterion boundaries, inclusive at both ends (design decision 1) ─

class TestHydroBoundary:
    """50.0 passes, 50.01 fails, 30.0 passes, 29.99 fails -- isolated with
    an hydro-only task so length/charge can't confound the verdict. Uses
    N=10000 synthetic sequences (A=hydrophobic, G=not) so the target
    percentage is reproduced exactly, with no rounding ambiguity in the
    *input*."""

    HYDRO_TASK = {"hydro_min": 30, "hydro_max": 50}

    @staticmethod
    def _seq_at_pct(pct: float) -> str:
        count = round(pct / 100 * 10000)
        return "A" * count + "G" * (10000 - count)

    @pytest.mark.parametrize("pct,expected_valid", [
        (50.0, True), (50.01, False), (30.0, True), (29.99, False),
    ])
    def test_hydro_boundary(self, pct, expected_valid):
        seq = self._seq_at_pct(pct)
        v = validate_sequence(seq, self.HYDRO_TASK)
        assert v["valid"] is expected_valid, (
            f"pct={pct}: valid={v['valid']} issues={v['issues']} "
            f"displayed hydro_percent={v['hydro_percent']}"
        )


class TestChargeBoundary:
    """Charge 2 and 5 pass, 1 and 6 fail. Length and hydro held fixed
    (length 20, hydro 35%) so only charge varies."""

    @pytest.mark.parametrize("charge,expected_valid", [
        (1, False), (2, True), (5, True), (6, False),
    ])
    def test_charge_boundary(self, charge, expected_valid):
        seq = "L" * 7 + "K" * charge + "G" * (20 - 7 - charge)
        v = validate_sequence(seq, FULL_TASK)
        assert v["valid"] is expected_valid, f"charge=+{charge}: issues={v['issues']}"


class TestLengthBoundary:
    """Length 10 and 50 pass, 9 and 51 fail. Charge (+3) and hydro
    (~40-44%) held inside range for every length so only length varies."""

    @pytest.mark.parametrize("length,composition,expected_valid", [
        (9,  (4, 3, 2),  False),
        (10, (4, 3, 3),  True),
        (50, (20, 3, 27), True),
        (51, (20, 3, 28), False),
    ])
    def test_length_boundary(self, length, composition, expected_valid):
        L, K, G = composition
        seq = "L" * L + "K" * K + "G" * G
        assert len(seq) == length
        v = validate_sequence(seq, FULL_TASK)
        assert v["valid"] is expected_valid, f"len={length}: issues={v['issues']}"


# ── composition / charge-table edge cases ───────────────────────────────────

class TestCompositionEdgeCases:
    def test_tyrosine_not_hydrophobic(self):
        assert "Y" not in HYDROPHOBIC_AAS
        v = validate_sequence("Y" * 20, {"hydro_min": 0, "hydro_max": 100})
        assert v["hydro_percent"] == 0.0

    def test_cysteine_not_hydrophobic(self):
        assert "C" not in HYDROPHOBIC_AAS
        v = validate_sequence("C" * 20, {"hydro_min": 0, "hydro_max": 100})
        assert v["hydro_percent"] == 0.0

    def test_histidine_counts_zero_in_charge(self):
        v = validate_sequence("H" * 20, {"charge_min": -99, "charge_max": 99})
        assert v["net_charge"] == 0

    def test_lowercase_input_handled(self):
        upper = validate_sequence("KLLKLLKLLK", FULL_TASK)
        lower = validate_sequence("kllkllkllk", FULL_TASK)
        assert upper == lower

    def test_invalid_sequence_rejected(self):
        v = validate_sequence("KLLKXZB123", FULL_TASK)
        assert v["valid"] is False
        assert any("Invalid amino acids" in i for i in v["issues"])


class TestAmidation:
    def test_amidation_adds_one_at_ph_7_4(self):
        seq = "GIGKFLHSAKKFGKAFVGEIMNS"
        free = aa_tables.charge_at_pH(seq, pH=7.4, cterm="free")
        amidated = aa_tables.charge_at_pH(seq, pH=7.4, cterm="amidated")
        assert round(amidated - free, 2) == 1.00


class TestAdvisoryFlags:
    """Odd cysteine and long proline runs are flags, never issues -- they
    must not affect `valid` or rulebook_score (design decision 3)."""

    def test_odd_cysteine_is_flag_not_issue(self):
        # reference #5
        seq = "QYCMHMKVYIIGGGLMPHSNLKPTMNSAAAA"
        v = validate_sequence(seq, FULL_TASK)
        assert v["valid"] is True
        assert any("odd cysteine" in f for f in v["flags"])
        assert not any("cysteine" in i.lower() for i in v["issues"])

    def test_long_proline_run_is_flag_not_issue(self):
        seq = "L" * 7 + "K" * 3 + "PPPP" + "G" * 6
        v = validate_sequence(seq, FULL_TASK)
        assert v["valid"] is True, v["issues"]
        assert any("proline" in f for f in v["flags"])
        assert not any("proline" in i.lower() for i in v["issues"])

    def test_rulebook_score_unchanged_by_flags(self):
        from backend.rulebook import rulebook_score
        flagged = validate_sequence(
            "QYCMHMKVYIIGGGLMPHSNLKPTMNSAAAA", FULL_TASK)
        assert rulebook_score(flagged) == 1.0


class TestActivitySpecificRemoved:
    """Old Rule 7 is deleted outright -- an activity whose old
    ACTIVITY_CONSTRAINTS bounds would have rejected this sequence no
    longer does, and the table itself no longer exists."""

    def test_activity_bounds_no_longer_reject(self):
        # 11 aa is inside the general 10-50 task window but was outside
        # the old 'signal-peptide' ACTIVITY_CONSTRAINTS (15-30).
        seq = "L" * 4 + "K" * 3 + "G" * 4
        assert len(seq) == 11
        task = dict(FULL_TASK, activities=["signal-peptide"])
        v = validate_sequence(seq, task)
        assert v["valid"] is True, v["issues"]
        assert not any("Activity" in i for i in v["issues"])

    def test_activity_constraints_table_removed(self):
        import backend.rulebook as rb
        assert not hasattr(rb, "ACTIVITY_CONSTRAINTS")


class TestReExports:
    def test_hydrophobic_aas(self):
        assert HYDROPHOBIC_AAS == frozenset("AFILMVW")

    def test_kd_hydro(self):
        assert KD_HYDRO == aa_tables.KD

    def test_charge_map_agrees_with_aa_tables(self):
        # CHARGE_MAP is a re-export (CHARGE_MAP = CHARGE in backend/rulebook.py),
        # same as HYDROPHOBIC_AAS/KD_HYDRO -- not a separately hand-written
        # dict any more. Used by validate_sequence's own net_charge
        # computation (including the legacy single-value fallback's
        # pass/fail decision), not merely for display.
        assert CHARGE_MAP == aa_tables.CHARGE


class TestRagExampleHydroPct:
    """Step D4: the RAG example hint in the Attempt-1 prompt must recompute
    hydro% from the example's own sequence via aa_tables.HYDROPHOBIC, not
    print the stored ex['hydro_pct'] (computed by
    backend/rag/peptide_retriever.py with the Y/C-inclusive 'LIVFWMAYC'
    set). YLGYLE: Y,L,G,Y,L,E -- only the two L's are hydrophobic under
    AFILMVW (2/6 = 33.3%); the stored field says 66.7% (counts both Y's
    too)."""

    def test_ylgyle_is_33_3_not_66_7(self):
        pct = rag_example_hydro_pct("YLGYLE")
        assert round(pct, 1) == 33.3
        assert round(pct, 1) != 66.7


# ── the two gates agree ─────────────────────────────────────────────────────

class TestGateParityReferenceSet:
    """validate_sequence (legacy) and harness/diagnostic.py's
    check_sequence (harness) must agree on pass/fail for all 20 reviewed
    sequences."""

    @pytest.mark.parametrize("seq", ALL_TWENTY)
    def test_gates_agree(self, seq):
        v = validate_sequence(seq, FULL_TASK)
        d = check_sequence(seq, FULL_TASK)
        assert v["valid"] == d.passed, (
            f"{seq}: legacy={v['valid']} (issues={v['issues']}) "
            f"harness={d.passed} (violations={[x['rule'] for x in d.violations]})"
        )


class TestGateParityBoundary:
    """New synthetic boundary parity test: run the same length/charge/
    hydro boundary sequences used above, plus invalid-alphabet sequences,
    through BOTH gates and report any disagreement. Collected into one
    assertion so a failure lists every disagreeing case at once, not just
    the first."""

    LENGTH_CASES = [(9, (4, 3, 2)), (10, (4, 3, 3)), (50, (20, 3, 27)), (51, (20, 3, 28))]
    CHARGE_CASES = [1, 2, 5, 6]
    HYDRO_CASES = [29.9, 30.0, 50.0, 50.01]
    INVALID_CASES = ["XKLLXZZB", "klkl1kl", "ACDEFXYZ"]

    @staticmethod
    def _hydro_seq(pct: float) -> str:
        count = round(pct / 100 * 10000)
        return "A" * count + "G" * (10000 - count)

    def test_boundary_parity(self):
        disagreements = []

        for length, (L, K, G) in self.LENGTH_CASES:
            seq = "L" * L + "K" * K + "G" * G
            v = validate_sequence(seq, FULL_TASK)
            d = check_sequence(seq, FULL_TASK)
            if v["valid"] != d.passed:
                disagreements.append(
                    f"length={length}: legacy={v['valid']} harness={d.passed}")

        for charge in self.CHARGE_CASES:
            seq = "L" * 7 + "K" * charge + "G" * (20 - 7 - charge)
            v = validate_sequence(seq, FULL_TASK)
            d = check_sequence(seq, FULL_TASK)
            if v["valid"] != d.passed:
                disagreements.append(
                    f"charge=+{charge}: legacy={v['valid']} harness={d.passed}")

        hydro_task = {"hydro_min": 30, "hydro_max": 50}
        for pct in self.HYDRO_CASES:
            seq = self._hydro_seq(pct)
            v = validate_sequence(seq, hydro_task)
            d = check_sequence(seq, hydro_task)
            if v["valid"] != d.passed:
                disagreements.append(
                    f"hydro={pct}: legacy={v['valid']} "
                    f"(displayed hydro_percent={v['hydro_percent']}) "
                    f"harness={d.passed} (descriptor hydro_pct rounds to 1dp "
                    f"vs backend.rulebook.validate_sequence()'s 3dp -- see report)")

        for seq in self.INVALID_CASES:
            v = validate_sequence(seq, FULL_TASK)
            d = check_sequence(seq, FULL_TASK)
            if v["valid"] != d.passed:
                disagreements.append(
                    f"invalid seq={seq!r}: legacy={v['valid']} harness={d.passed}")

        assert not disagreements, "\n" + "\n".join(disagreements)

    def test_hydro_50_01_end_to_end_through_validate_sequence(self):
        """The 50.01 case specifically, through validate_sequence alone
        (not just the cross-gate comparison above) -- must fail even
        though the *displayed* hydro_percent (rounded to 1dp) shows 50.0,
        because the pass/fail verdict is decided by
        validate_sequence()'s own internal 3dp-precision value."""
        seq = self._hydro_seq(50.01)
        v = validate_sequence(seq, {"hydro_min": 30, "hydro_max": 50})
        assert v["hydro_percent"] == 50.0          # display rounds down
        assert v["valid"] is False                  # but the gate still fails it


# ── no stray hydrophobic-set definitions ────────────────────────────────────

class TestSingleSourceOfTruth:
    """No module in backend/ or harness/ may define its own hydrophobic
    set -- aa_tables.py is the only source. backend/peptide_bleu.py is the
    one allowed exception until Stage 3. backend/rag/peptide_retriever.py
    is also exempted here (Step D3): it still defines its own HYDRO_AA =
    set('LIVFWMAYC'), by explicit instruction left untouched pending the
    FAISS audit (how many of the 105,510 dataset rows' hydro% actually
    differ between the old and canonical sets, and whether the live index
    is a stale pre-built file on disk vs rebuilt from this function) --
    see the Step D3 report, not this test file, for that audit's results."""

    HISTORICAL_LITERALS = (
        "AVILMFYW", "AILMFWVC", "LIVFWMAYC", "AILMFWV",
    )
    ALLOWED_EXCEPTIONS = {"backend/peptide_bleu.py", "backend/rag/peptide_retriever.py"}
    SOURCE_OF_TRUTH = {"backend/aa_tables.py"}

    def test_no_stray_hydrophobic_literals(self):
        offenders = []
        for py_file in list((REPO_ROOT / "backend").rglob("*.py")) + list((REPO_ROOT / "harness").rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            if rel in self.ALLOWED_EXCEPTIONS or rel in self.SOURCE_OF_TRUTH:
                continue
            for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), 1):
                # Code only -- Step D3's own explanatory comments quote
                # these literals by name (e.g. "instead of 'LIVFWMAYC'"),
                # which isn't a stray definition. Cut at the first '#'.
                code = line.split("#", 1)[0]
                for literal in self.HISTORICAL_LITERALS:
                    if re.search(rf'["\']{literal}["\']', code):
                        offenders.append(f"{rel}:{lineno}: contains {literal!r}")
        assert not offenders, "\n" + "\n".join(offenders)


# ── one definition for charge/length/hydrophobic classes (T7) ──────────────

class TestClassLabelSingleSource:
    """T7 (11 Dec 2026, Deeksha): sir's bands (charge_classes/
    length_classes/hydrophobic_classes in backend/rulebook.py) are the
    only charge/length classifier in the repo. backend/rulebook.py's own
    former CHARGE_CLASS_THRESHOLDS/LENGTH_CLASS_THRESHOLDS/_charge_class/
    _length_class and harness/descriptor.py's own former _charge_class/
    _length_class (different thresholds, different label strings --
    net charge +3 was "positive" there, "strongly positive" here) were
    deleted; both now call backend.rulebook's functions directly."""

    SOURCE_OF_TRUTH = {"backend/rulebook.py"}
    _CLASSIFIER_DEF_RE = re.compile(
        r"^\s*def\s+_?(charge_class|length_class|hydro_class|hydrophobic_class)\b"
    )
    _THRESHOLD_ASSIGN_RE = re.compile(r"\b[A-Za-z_]*(CLASS_THRESHOLDS|_BANDS)\b\s*[:=]")

    def test_charge_plus_3_matches_between_backend_and_harness(self):
        from harness.descriptor import calculate_descriptors

        seq = "LLLKKK"  # net charge +3 (3 K's, rest neutral)
        task = {
            "length_min": 2, "length_max": 50,
            "charge_min": -99, "charge_max": 99,
            "hydro_min": 0, "hydro_max": 100,
        }
        v = validate_sequence(seq, task)
        d = calculate_descriptors(seq)

        assert v["net_charge"] == 3
        assert v["charge_class"] == "weak_cationic,core_amp,strongly_cationic"
        assert v["charge_class"] == d.charge_class
        assert v["length_class"] == d.length_class

    def test_dash_when_no_band_matches(self):
        # length 0 matches none of LENGTH_BANDS (smallest lower bound is 2).
        v = validate_sequence("", {"length_min": 0, "length_max": 100})
        assert v["length_class"] == "-"

    def test_no_other_module_defines_class_thresholds(self):
        offenders = []
        for py_file in list((REPO_ROOT / "backend").rglob("*.py")) + list((REPO_ROOT / "harness").rglob("*.py")):
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            if rel in self.SOURCE_OF_TRUTH:
                continue
            for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if self._CLASSIFIER_DEF_RE.match(code) or self._THRESHOLD_ASSIGN_RE.search(code):
                    offenders.append(f"{rel}:{lineno}: {code.strip()!r}")
        assert not offenders, "\n" + "\n".join(offenders)
