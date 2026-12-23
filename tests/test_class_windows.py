"""
Tests for backend/class_windows.py (Stage 2 Step 6): the loader for
03_windows.csv and the task -> single-class resolver that feeds
validate_sequence()'s class_windows parameter.

None of these tests read the real data/03_windows.csv -- each one points
CLASS_WINDOWS_PATH (or passes path= directly) at a tmp_path fixture file,
per .claude/updates/stage6_wiring.md.

Run with: python -m pytest tests/test_class_windows.py -v
"""

from __future__ import annotations

import backend.class_windows as class_windows_mod
from backend.class_windows import load_class_windows, windows_for_task
from backend.rulebook import validate_sequence

CSV_HEADER = "class,criterion,p10,p90,n_peptides\n"
GOOD_CSV = (
    CSV_HEADER
    + "anti-bacterial,length,9.0,45.0,20845\n"
    + "anti-bacterial,charge,0.0,7.0,20845\n"
    + "anti-bacterial,hydrophobic_pct,21.951,61.538,20845\n"
    + "drug-delivery,length,7.0,25.0,1754\n"
    + "drug-delivery,charge,2.0,9.0,1754\n"
    + "drug-delivery,hydrophobic_pct,10.0,40.0,1754\n"
)


def _reset_cache():
    class_windows_mod._cache = None
    class_windows_mod._cache_path = None


class TestLoadClassWindows:
    def setup_method(self):
        _reset_cache()

    def test_round_trip(self, tmp_path):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)

        windows = load_class_windows(str(csv_path))

        assert windows == {
            "anti-bacterial": {
                "length": (9.0, 45.0),
                "charge": (0.0, 7.0),
                "hydrophobic_pct": (21.951, 61.538),
            },
            "drug-delivery": {
                "length": (7.0, 25.0),
                "charge": (2.0, 9.0),
                "hydrophobic_pct": (10.0, 40.0),
            },
        }

    def test_env_var_is_read_when_no_path_given(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))

        windows = load_class_windows()

        assert windows is not None
        assert "anti-bacterial" in windows

    def test_missing_file_returns_none(self, tmp_path):
        missing = tmp_path / "does_not_exist.csv"

        assert load_class_windows(str(missing)) is None

    def test_wrong_columns_returns_none(self, tmp_path):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text("class,criterion,lo,hi,n\nanti-bacterial,length,9.0,45.0,20845\n")

        assert load_class_windows(str(csv_path)) is None

    def test_caches_after_first_read(self, tmp_path):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)

        first = load_class_windows(str(csv_path))
        csv_path.write_text(CSV_HEADER)  # now only a header -- would be {} if re-read
        second = load_class_windows(str(csv_path))

        assert second is first


class TestWindowsForTask:
    def setup_method(self):
        _reset_cache()

    def test_single_activity_returns_that_class(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))

        result = windows_for_task({"activities": ["anti-bacterial"]})

        assert result == {
            "length": (9.0, 45.0),
            "charge": (0.0, 7.0),
            "hydrophobic_pct": (21.951, 61.538),
        }

    def test_zero_activities_returns_none(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))

        assert windows_for_task({"activities": []}) is None
        assert windows_for_task({}) is None

    def test_several_activities_returns_none(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))

        result = windows_for_task({"activities": ["anti-bacterial", "drug-delivery"]})

        assert result is None

    def test_unknown_class_returns_none(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))

        assert windows_for_task({"activities": ["not-a-real-class"]}) is None

    def test_no_file_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(tmp_path / "missing.csv"))

        assert windows_for_task({"activities": ["anti-bacterial"]}) is None


class TestValidateSequenceWithClassWindows:
    """End-to-end: windows_for_task() feeding validate_sequence()'s
    class_windows param produces a real pass/fail distributional_conformity
    verdict, and stays 'unavailable' exactly when windows_for_task() is None."""

    def setup_method(self):
        _reset_cache()

    def test_sequence_inside_window_passes(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))
        task = {"activities": ["anti-bacterial"]}

        # 20 AA, charge +4, 40% hydrophobic (8 L / 20) -- inside all three
        # anti-bacterial windows (length 9-45, charge 0-7, hydro 21.951-61.538).
        seq = "KKKKLLLLLLLLSSSSSSSS"
        v = validate_sequence(seq, task, class_windows=windows_for_task(task))

        assert v["distributional_conformity"] == "pass"

    def test_sequence_outside_window_fails(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))
        task = {"activities": ["anti-bacterial"]}

        # Length 3 is well outside the anti-bacterial length window (9-45).
        seq = "KLL"
        v = validate_sequence(seq, task, class_windows=windows_for_task(task))

        assert v["distributional_conformity"] == "fail"

    def test_several_activities_stays_unavailable(self, tmp_path, monkeypatch):
        csv_path = tmp_path / "windows.csv"
        csv_path.write_text(GOOD_CSV)
        monkeypatch.setenv("CLASS_WINDOWS_PATH", str(csv_path))
        task = {"activities": ["anti-bacterial", "drug-delivery"]}

        seq = "KKKKLLLLLLLLSSSSSSSS"
        v = validate_sequence(seq, task, class_windows=windows_for_task(task))

        assert v["distributional_conformity"] == "unavailable"

    def test_no_class_windows_param_stays_unavailable(self):
        """Unchanged default behaviour: callers that don't pass class_windows
        at all still see 'unavailable', exactly as before this task."""
        v = validate_sequence("KKKKLLLLLLLLSSSSSSSS", {"activities": ["anti-bacterial"]})

        assert v["distributional_conformity"] == "unavailable"
