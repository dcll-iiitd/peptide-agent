"""
Tests for scripts/generate_novel_batch.py.

v3.0 design decision: GRAVY (Kyte-Doolittle average) is computed and
reported but never decides pass/fail -- it overlaps with hydrophobic
percent, which already gates. classify_rejection() must not reject a
candidate for GRAVY being outside -0.5..+0.5; compute_gravy() must still
be available to populate the reported "GRAVY" column.

Run with: python -m pytest tests/test_generate_novel_batch.py -v
"""

from __future__ import annotations

import scripts.generate_novel_batch as gnb

# Charge +3 (3x K, K/R=+1), hydrophobic fraction exactly 30% (6x L out of
# 20, A/F/I/L/M/V/W set), both within the script's gates -- but the
# Kyte-Doolittle average (6x L=+3.8, 3x K=-3.9, 11x N=-3.5) is -1.37,
# well outside -0.5..+0.5. Not repetitive (verified: is_repetitive is
# False for this arrangement).
GRAVY_OUT_OF_BAND_SEQ = "LKNNLNKNLNNKLNNLNNLN"


def test_gravy_out_of_band_precondition():
    """Sanity check on the fixture sequence itself, so the test below
    actually exercises the out-of-band case it claims to."""
    gravy = gnb.compute_gravy(GRAVY_OUT_OF_BAND_SEQ)
    assert not (-0.5 <= gravy <= 0.5)


def test_gravy_does_not_cause_rejection(monkeypatch):
    """A peptide with GRAVY outside -0.5..+0.5 but otherwise clean
    (valid chars/length/charge/hydro, not a copy, not repetitive, novel,
    no db k-mer hit) must be accepted -- GRAVY alone must never produce
    category == "gravy", and here must not block acceptance at all."""
    monkeypatch.setenv("NOVELTY_MODE", "1")
    # Stub out the 9-mer db check so this test doesn't depend on whether
    # the (large, gitignored) novelty index files are built locally --
    # classify_rejection's db-kmer step is not what this test is about.
    monkeypatch.setattr(
        gnb, "shares_db_kmer",
        lambda seq, k=None: (False, None, None, None, False, "ok"),
    )

    accepted, category, detail = gnb.classify_rejection(
        seq=GRAVY_OUT_OF_BAND_SEQ,
        reference="",
        rag_examples=[],
        refs=[],
        accepted_seqs=[],
        check_rel_run=False,
    )

    assert category != "gravy"
    assert accepted is True
    assert category is None
