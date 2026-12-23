"""
Tests for harness/novelty.py:
- _faiss_fallback: a missing/unreadable retrieval index must return an
  explicit error status, never raise and never look like a genuine
  "novel" result.
- assess_novelty_detailed / _blast_db_missing / _unknown_blast_db_missing:
  a missing BLAST *database* must report an explicit unknown status
  instead of silently falling back to FAISS; a missing BLAST
  *installation* still falls back to FAISS, unchanged.

Run with: python -m pytest tests/test_harness_novelty.py -v
"""

from __future__ import annotations

from harness.novelty import (
    _blast_db_missing,
    _faiss_fallback,
    _unknown_blast_db_missing,
    assess_novelty_detailed,
)


def test_missing_retrieval_index_returns_explicit_error_not_raise(monkeypatch):
    def _boom(task, top_k=1):
        raise RuntimeError("[RAG] Retrieval index unavailable: missing.faiss / missing.pkl")

    monkeypatch.setattr("backend.rag.peptide_retriever.search_similar_peptides", _boom)

    result = _faiss_fallback("KLLKLLKLLK")

    assert result["error"] is not None
    assert "missing.faiss" in result["error"]
    assert result["is_novel"] is None  # never a value that looks like "novel"
    assert result["novelty_label"] == "unknown"
    assert result["source"] == "faiss_fallback"


class TestBlastDbMissingHelpers:
    def test_true_when_installed_but_db_absent(self):
        assert _blast_db_missing({"blast_available": True, "db_exists": False}) is True

    def test_false_when_blast_not_installed(self):
        """Not installed means FAISS fallback still applies -- a
        different situation from a configured-but-missing database."""
        assert _blast_db_missing({"blast_available": False, "db_exists": False}) is False

    def test_false_when_db_present(self):
        assert _blast_db_missing({"blast_available": True, "db_exists": True}) is False

    def test_unknown_result_shape_never_looks_like_novel(self):
        result = _unknown_blast_db_missing({"error": "BLAST database not found at X"})

        assert result["is_novel"] is None  # never True/False -- "unchecked", not "novel"
        assert result["novelty_label"] == "unknown"
        assert result["similarity"] is None
        assert result["source"] == "blast"
        assert result["error"] == "BLAST database not found at X"


class TestAssessNoveltyDetailedBlastDbMissing:
    """assess_novelty_detailed's three-way branch: BLAST not installed ->
    FAISS fallback (unchanged); BLAST installed but db missing -> explicit
    unknown status (new); any other BLAST error -> FAISS fallback
    (unchanged)."""

    def test_blast_not_installed_still_falls_back_to_faiss(self, monkeypatch):
        monkeypatch.setattr("backend.blast_scorer._check_blast_available", lambda: False)
        stub_faiss = {"similarity": 0.1, "novelty_label": "novel", "source": "faiss_fallback"}
        monkeypatch.setattr("harness.novelty._faiss_fallback", lambda seq: stub_faiss)

        result = assess_novelty_detailed("KLLKLLKLLK")

        assert result == stub_faiss

    def test_missing_db_returns_explicit_unknown_not_faiss(self, monkeypatch):
        monkeypatch.setattr("backend.blast_scorer._check_blast_available", lambda: True)
        monkeypatch.setattr(
            "backend.blast_scorer.assess_novelty",
            lambda seq, **k: {
                "error": "BLAST database not found at data/novelty_corpus/stage2b/blastdb/combined_v2/combined_v2",
                "similarity_score": None,
                "novelty_label": "unknown",
                "blast_available": True,
                "db_exists": False,
            },
        )
        monkeypatch.setattr(
            "harness.novelty._faiss_fallback",
            lambda seq: (_ for _ in ()).throw(AssertionError("must not fall back to FAISS for a missing db")),
        )

        result = assess_novelty_detailed("KLLKLLKLLK")

        assert result["error"] is not None
        assert "database not found" in result["error"]
        assert result["novelty_label"] == "unknown"
        assert result["is_novel"] is None
        assert result["source"] == "blast"

    def test_other_blast_error_still_falls_back_to_faiss(self, monkeypatch):
        """A real BLAST failure that is NOT 'database missing' (e.g. a
        timeout, with the db genuinely present) keeps the existing
        FAISS-fallback behavior."""
        monkeypatch.setattr("backend.blast_scorer._check_blast_available", lambda: True)
        monkeypatch.setattr(
            "backend.blast_scorer.assess_novelty",
            lambda seq, **k: {
                "error": "BLAST timed out after 30 seconds",
                "similarity_score": None,
                "novelty_label": "unknown",
                "blast_available": True,
                "db_exists": True,
            },
        )
        stub_faiss = {"similarity": 0.1, "novelty_label": "novel", "source": "faiss_fallback"}
        monkeypatch.setattr("harness.novelty._faiss_fallback", lambda seq: stub_faiss)

        result = assess_novelty_detailed("KLLKLLKLLK")

        assert result == stub_faiss

    def test_real_blast_hit_is_returned_unchanged(self, monkeypatch):
        """Genuine success path (db present, real hit) is untouched by
        this fix."""
        monkeypatch.setattr("backend.blast_scorer._check_blast_available", lambda: True)
        monkeypatch.setattr(
            "backend.blast_scorer.assess_novelty",
            lambda seq, **k: {
                "error": None,
                "similarity_score": 0.9,
                "novelty_label": "known",
                "blast_available": True,
                "db_exists": True,
                "closest_match_sequence": None,
            },
        )
        monkeypatch.setattr(
            "harness.novelty._faiss_fallback",
            lambda seq: (_ for _ in ()).throw(AssertionError("must not fall back to FAISS on a real hit")),
        )

        result = assess_novelty_detailed("KLLKLLKLLK")

        assert result["similarity"] == 0.9
        assert result["novelty_label"] == "known"
        assert result["source"] == "blast"
