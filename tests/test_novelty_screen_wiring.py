"""
Tests for backend.novelty_screen.screen() wired into backend/server.py's
legacy SSE path and harness/graph.py's post_hoc_node, gated off by default
(NOVELTY_SCREEN=1 to enable), additive only.

Two things this file exists to guarantee, per the "result never reaches
candidate selection, retries or prompts" requirement:
  1. post_hoc_node (where novelty_screen is computed on the harness path)
     is graph-structurally terminal -- its only outgoing edge is to
     output_guardrail -> END, never back to generate/score/edit/track.
  2. The string "novelty_screen" never appears in any module that decides
     candidate selection, retries, or builds a prompt.

Run with: python -m pytest tests/test_novelty_screen_wiring.py -v
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import harness.graph as graph_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubTool:
    """Replaces esmfold_tool/dssp_tool/novelty_tool for post_hoc_node unit
    tests so they don't make real HTTP/subprocess calls."""

    def __init__(self, result: dict):
        self._result = result

    def invoke(self, args):
        return self._result


def _minimal_state(sequence: str) -> dict:
    return {
        "best_passing": None,
        "best_overall": None,
        "current_sequence": sequence,
    }


@pytest.fixture(autouse=True)
def _stub_post_hoc_tools(monkeypatch):
    monkeypatch.setattr(
        graph_mod, "esmfold_tool",
        _StubTool({"mean_plddt": None, "confidence": None, "interpretation": None, "pdb": None}),
    )
    monkeypatch.setattr(graph_mod, "dssp_tool", _StubTool({}))
    monkeypatch.setattr(graph_mod, "novelty_tool", _StubTool({}))


class TestNoveltyScreenGate:
    """Rule: NOVELTY_SCREEN is on by default now -- any value other than
    "0" enables it, "0" disables."""

    def test_default_unset_calls_screen_and_stores_result(self, monkeypatch):
        monkeypatch.delenv("NOVELTY_SCREEN", raising=False)
        stub_result = {
            "status": "ok", "containment": {}, "shared_substring_pct": {},
            "blast": {}, "cumulative_coverage": 0.1,
        }

        import backend.novelty_screen as novelty_screen_mod
        monkeypatch.setattr(novelty_screen_mod, "screen", lambda query: stub_result)

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] == stub_result

    def test_explicit_zero_leaves_novelty_screen_none(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_SCREEN", "0")

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] is None

    def test_explicit_one_calls_screen_and_stores_result(self, monkeypatch):
        monkeypatch.setenv("NOVELTY_SCREEN", "1")
        stub_result = {
            "status": "ok", "containment": {}, "shared_substring_pct": {},
            "blast": {}, "cumulative_coverage": 0.1,
        }

        import backend.novelty_screen as novelty_screen_mod
        monkeypatch.setattr(novelty_screen_mod, "screen", lambda query: stub_result)

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] == stub_result

    def test_any_nonzero_value_enables(self, monkeypatch):
        """Plan's own words: 'any value other than "0" enables; "0" turns
        it off' -- not just the literal string "1"."""
        monkeypatch.setenv("NOVELTY_SCREEN", "yes")
        stub_result = {"status": "ok"}

        import backend.novelty_screen as novelty_screen_mod
        monkeypatch.setattr(novelty_screen_mod, "screen", lambda query: stub_result)

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] == stub_result

    def test_enabled_but_screen_raises_fails_closed_to_none(self, monkeypatch):
        """Additive means a failure here must never break post_hoc_node or
        propagate -- same contract as esmfold_tool/novelty_tool above it."""
        monkeypatch.delenv("NOVELTY_SCREEN", raising=False)  # exercises the new default-on path

        import backend.novelty_screen as novelty_screen_mod

        def _boom(query):
            raise RuntimeError("blastp exploded")

        monkeypatch.setattr(novelty_screen_mod, "screen", _boom)

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] is None

    def test_missing_index_status_passes_through_without_raising(self, monkeypatch):
        """screen() fails closed internally for a missing index -- it
        returns a status string, it does not raise -- so the request must
        still complete and carry that explicit status, not silently
        collapse to None the way a genuine exception does above."""
        monkeypatch.delenv("NOVELTY_SCREEN", raising=False)

        import backend.novelty_screen as novelty_screen_mod
        missing_index_result = {
            "status": "error:missing_index:data/novelty_corpus/stage2b/index/poolA_9mer.npy",
            "containment": {}, "shared_substring_pct": {}, "blast": {},
            "cumulative_coverage": None,
        }
        monkeypatch.setattr(novelty_screen_mod, "screen", lambda query: missing_index_result)

        result = graph_mod.post_hoc_node(_minimal_state("ACDEFGHIKLMNPQRSTVWY"))

        assert result["novelty_screen"] is not None
        assert result["novelty_screen"]["status"].startswith("error:missing_index:")

    def test_default_on_but_empty_sequence_stays_none(self, monkeypatch):
        monkeypatch.delenv("NOVELTY_SCREEN", raising=False)

        result = graph_mod.post_hoc_node(_minimal_state(""))

        assert result["novelty_screen"] is None


class TestGraphEdgesNeverRouteBackFromPostHoc:
    """post_hoc_node is where novelty_screen is computed on the harness
    path -- it must be graph-structurally terminal, confirmed via
    LangGraph's own public get_graph() API rather than re-parsing source."""

    def test_post_hocs_only_outgoing_edge_is_output_guardrail(self):
        compiled = graph_mod.build_graph()
        edges = compiled.get_graph().edges

        from_post_hoc = [e for e in edges if e.source == "post_hoc"]

        assert len(from_post_hoc) == 1
        assert from_post_hoc[0].target == "output_guardrail"

    def test_no_edge_from_post_hoc_reaches_selection_or_retry_nodes(self):
        compiled = graph_mod.build_graph()
        edges = compiled.get_graph().edges

        forbidden_targets = {"generate", "score", "edit", "track", "rag"}
        from_post_hoc_targets = {e.target for e in edges if e.source == "post_hoc"}

        assert not (from_post_hoc_targets & forbidden_targets)


class TestNoveltyScreenNeverReachesCoreLogic:
    """grep check: the string "novelty_screen" must never appear in any
    module that decides candidate selection, retries, or builds a prompt
    -- only in the additive wiring/display plumbing (server.py,
    harness/graph.py's post_hoc_node, harness/state.py, harness/sse_bridge.py,
    backend/novelty_screen.py itself, and tests)."""

    FORBIDDEN_FILES = [
        "backend/agent.py",
        "backend/rulebook.py",
        "backend/peptide_bleu.py",
        "backend/prompt_builder.py",
        "backend/tools/sequence_editor.py",
        "backend/novelty.py",
        "harness/edit_operator.py",
        "harness/descriptor.py",
        "harness/diagnostic.py",
    ]

    def test_novelty_screen_absent_from_core_logic_files(self):
        offenders = []
        for rel in self.FORBIDDEN_FILES:
            path = REPO_ROOT / rel
            if not path.exists():
                continue
            if "novelty_screen" in path.read_text(encoding="utf-8"):
                offenders.append(rel)

        assert not offenders, f"'novelty_screen' found in: {offenders}"

    def test_novelty_screen_in_graph_py_is_confined_to_post_hoc_node(self):
        """harness/graph.py legitimately mentions novelty_screen (that's
        the wiring this test file covers) -- but only inside post_hoc_node,
        never inside generate_node/score_node/edit_node/track_node."""
        import harness.graph as g

        for name in ("generate_node", "score_node", "edit_node", "track_node", "track_best_node"):
            func = getattr(g, name, None)
            if func is None:
                continue
            source = inspect.getsource(func)
            assert "novelty_screen" not in source, f"{name} references novelty_screen"

        post_hoc_source = inspect.getsource(g.post_hoc_node)
        assert "novelty_screen" in post_hoc_source
