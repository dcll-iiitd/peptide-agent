"""
Tests for backend/server.py's legacy SSE final-event payload (T11b2,
.claude/next_tasks.md, 13 Dec 2026). Offline only -- no gateway call, no
running server; _legacy_result_payload is a pure function of an
AgentResult, pulled out of _generate_stream specifically so it's testable
without any of that async/threading/queue scaffolding.
"""

from __future__ import annotations

from backend.agent import AgentResult
from backend.server import _legacy_result_payload


def _base_result(**overrides) -> AgentResult:
    defaults = dict(
        sequence="KLLKLLKLWKK", score=0.71, rulebook_score=1.0, components={"ngram_bleu": 0.5},
        rulebook={"valid": True}, iterations=3, trace=[{"mode": "generate"}], time_seconds=12.3,
        reference_used="default:amp", rag_examples_used=5, rag_sequences=["GIGKFLHSAKKF"],
    )
    defaults.update(overrides)
    return AgentResult(**defaults)


class TestLegacyResultPayloadError:
    def test_error_is_none_for_a_normal_successful_result(self):
        r = _base_result()
        payload = _legacy_result_payload(r)
        assert payload["error"] is None
        assert payload["sequence"] == "KLLKLLKLWKK"

    def test_error_default_empty_string_normalizes_to_none(self):
        """AgentResult.error defaults to '' (never unset/missing) -- the
        payload must not leak that empty string through as a falsy-but-
        truthy-looking value; it must be None."""
        r = _base_result()
        assert r.error == ""
        assert _legacy_result_payload(r)["error"] is None

    def test_error_reason_is_included_verbatim_when_generate_stopped_early(self):
        """Mirrors backend/agent.py's T11b early-stop AgentResult shape
        exactly (sequence/iterations empty/zero, error set)."""
        r = _base_result(
            sequence="", score=None, rulebook_score=0.0, components={}, rulebook={},
            iterations=0, trace=[{"mode": "error", "issues": ["novelty index unavailable: x.npy; y.npy"]}],
            reference_used="", rag_examples_used=0, rag_sequences=[],
            error="novelty index unavailable: x.npy; y.npy",
        )
        payload = _legacy_result_payload(r)
        assert payload["error"] == "novelty index unavailable: x.npy; y.npy"
        assert payload["sequence"] == ""
        assert payload["iterations"] == 0

    def test_payload_still_carries_every_other_existing_field(self):
        """Adding "error" must not drop or rename anything the frontend/
        eval scripts already read from this payload."""
        r = _base_result()
        payload = _legacy_result_payload(r)
        for key in (
            "sequence", "score", "rulebook_score", "reference_used", "components",
            "rulebook", "iterations", "trace", "time_seconds", "rag_examples_used",
            "rag_sequences", "error",
        ):
            assert key in payload
