"""
Tests for harness/tools.py's rulebook_tool (Stage 2 Step 3): it now passes
windows_for_task(task) as validate_sequence()'s class_windows param, so
distributional_conformity reports a real pass/fail verdict instead of
always being "unavailable".

Never reads the real data/03_windows.csv -- points CLASS_WINDOWS_PATH at a
tmp_path fixture file, per .claude/updates/stage2_aa_tables_consistency.md.

Run with: python -m pytest tests/test_harness_tools.py -v
"""

from __future__ import annotations

import backend.class_windows as class_windows_mod
from harness.tools import rulebook_tool

CSV_HEADER = "class,criterion,p10,p90,n_peptides\n"
GOOD_CSV = (
    CSV_HEADER
    + "anti-bacterial,length,9.0,45.0,20845\n"
    + "anti-bacterial,charge,0.0,7.0,20845\n"
    + "anti-bacterial,hydrophobic_pct,21.951,61.538,20845\n"
)


def _reset_cache():
    class_windows_mod._cache = None
    class_windows_mod._cache_path = None


class TestRulebookToolDistributionalConformity:
    def setup_method(self):
        _reset_cache()

    def test_pass_with_windows_file(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))
        task = {"activities": ["anti-bacterial"]}

        # 20 AA, charge +4, 40% hydrophobic -- inside all three windows.
        result = rulebook_tool.invoke(
            {"sequence": "KKKKLLLLLLLLSSSSSSSS", "task": task}
        )

        assert result["distributional_conformity"] == "pass"

    def test_fail_with_windows_file(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))
        task = {"activities": ["anti-bacterial"]}

        # Length 3 is well outside the anti-bacterial length window (9-45).
        result = rulebook_tool.invoke({"sequence": "KLL", "task": task})

        assert result["distributional_conformity"] == "fail"

    def test_unavailable_with_no_windows_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(tmp_path / "missing.csv"))
        task = {"activities": ["anti-bacterial"]}

        result = rulebook_tool.invoke(
            {"sequence": "KKKKLLLLLLLLSSSSSSSS", "task": task}
        )

        assert result["distributional_conformity"] == "unavailable"
