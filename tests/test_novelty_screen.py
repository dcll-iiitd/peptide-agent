"""
Tests for backend/novelty_screen.py: none of these tests touch
generation/post-generation code.

Resource dicts are hand-built in most tests (not loaded from real corpus
files, which live outside git) so the computational logic can be checked
against hand-worked-out expected values. load_resources() itself is
tested separately against tmp_path fixtures only.

Run with: python -m pytest tests/test_novelty_screen.py -v
"""

from __future__ import annotations

import os
import re
import shutil as _real_shutil

import numpy as np
import pytest

import backend.novelty_screen as novelty_screen
from backend.novelty import _pack_kmer_db
from backend.novelty_screen import (
    cumulative_coverage,
    containment,
    load_resources,
    run_blast_screen,
    screen,
    shared_substring_pct,
)


def _resources(sequences=None, index_problems=None, fasta_problem=None, indexes=None):
    return {
        "indexes": indexes or {},
        "index_problems": index_problems or [],
        "sequences": sequences or [],
        "fasta_problem": fasta_problem,
    }


# ── containment ──────────────────────────────────────────────────────────

class TestContainment:
    def test_identical(self):
        res = _resources(sequences=[("PoolA|row1", "KLLKLLKLLK")])

        result = containment("KLLKLLKLLK", res)

        assert result["status"] == "ok"
        assert result["identical"] == {"PoolA": {"id": "PoolA|row1", "source": "PoolA"}}
        assert result["query_in_reference"] is None
        assert result["reference_in_query"] is None

    def test_query_inside_longer_reference(self):
        res = _resources(sequences=[("PoolB|row5", "AAAAKLLKLLKLLKAAAA")])

        result = containment("KLLKLLKLLK", res)

        assert result["identical"] is None
        assert result["query_in_reference"] == {
            "PoolB": {"id": "PoolB|row5", "source": "PoolB", "ref_len": 18},
        }
        assert result["reference_in_query"] is None

    def test_reference_inside_longer_query(self):
        res = _resources(sequences=[("AMPSphere|xyz", "KLLKLLKLLK")])

        result = containment("AAAAKLLKLLKLLKAAAA", res)

        assert result["identical"] is None
        assert result["query_in_reference"] is None
        assert result["reference_in_query"] == {
            "AMPSphere": {"id": "AMPSphere|xyz", "source": "AMPSphere", "ref_len": 10},
        }

    def test_reference_below_length_floor_is_skipped(self):
        # "KLL" (len 3) is contained in the query but shorter than the
        # default min_ref_len=9 -- too short to be a meaningful signal.
        res = _resources(sequences=[("PoolA|row9", "KLL")])

        result = containment("AAAAKLLAAAA", res)

        assert result["reference_in_query"] is None

    def test_reference_below_floor_is_reported_with_lower_floor(self):
        res = _resources(sequences=[("PoolA|row9", "KLL")])

        result = containment("AAAAKLLAAAA", res, min_ref_len=3)

        assert result["reference_in_query"] == {
            "PoolA": {"id": "PoolA|row9", "source": "PoolA", "ref_len": 3},
        }

    def test_identical_ignores_length_floor(self):
        # A 7 aa reference identical to a 7 aa query is still "identical",
        # even though it's shorter than the default min_ref_len=9 -- the
        # floor exists to filter trivial containment noise, not exact matches.
        res = _resources(sequences=[("PoolB|row2", "KLLKLLK")])

        result = containment("KLLKLLK", res)

        assert result["identical"] == {"PoolB": {"id": "PoolB|row2", "source": "PoolB"}}

    def test_same_short_reference_inside_longer_query_still_floored(self):
        # The same short reference, this time genuinely contained inside a
        # longer query (not identical to it) -- the floor still applies.
        res = _resources(sequences=[("PoolB|row2", "KLLKLLK")])

        result = containment("AAAKLLKLLKAAA", res)

        assert result["identical"] is None
        assert result["reference_in_query"] is None

    def test_fails_closed_on_missing_fasta(self):
        res = _resources(fasta_problem="data/novelty_corpus/stage2b/fasta/combined_v2.faa")

        result = containment("KLLKLLKLLK", res)

        assert result["status"].startswith("error:missing_index:")
        assert result["identical"] is None
        assert result["query_in_reference"] is None
        assert result["reference_in_query"] is None

    def test_empty_query_matches_nothing(self):
        res = _resources(sequences=[("PoolA|row1", "KLLKLLKLLK")])

        result = containment("", res)

        assert result["identical"] is None
        assert result["query_in_reference"] is None
        assert result["reference_in_query"] is None


class TestContainmentPerSource:
    """Rule: every source where found, not first match only -- a
    query/reference pair matched in more than one source must be
    reported for each source, not just whichever was encountered first
    while scanning resources["sequences"]."""

    def test_identical_reported_for_every_source(self):
        res = _resources(sequences=[
            ("PoolA|row1", "KLLKLLKLLK"),
            ("PoolB|row7", "KLLKLLKLLK"),
        ])

        result = containment("KLLKLLKLLK", res)

        assert result["identical"] == {
            "PoolA": {"id": "PoolA|row1", "source": "PoolA"},
            "PoolB": {"id": "PoolB|row7", "source": "PoolB"},
        }

    def test_query_in_reference_reported_for_every_source(self):
        res = _resources(sequences=[
            ("PoolA|row1", "AAAAKLLKLLKLLKAAAA"),
            ("UniProt|row2", "GGGGKLLKLLKLLKGGGG"),
        ])

        result = containment("KLLKLLKLLK", res)

        assert result["query_in_reference"] == {
            "PoolA": {"id": "PoolA|row1", "source": "PoolA", "ref_len": 18},
            "UniProt": {"id": "UniProt|row2", "source": "UniProt", "ref_len": 18},
        }

    def test_reference_in_query_reported_for_every_source(self):
        res = _resources(sequences=[
            ("PoolA|row1", "KLLKLLKLLK"),
            ("AMPSphere|row2", "KLLKLLKLLK"),
        ])

        result = containment("AAAAKLLKLLKLLKAAAA", res)

        assert result["reference_in_query"] == {
            "PoolA": {"id": "PoolA|row1", "source": "PoolA", "ref_len": 10},
            "AMPSphere": {"id": "AMPSphere|row2", "source": "AMPSphere", "ref_len": 10},
        }

    def test_only_first_match_kept_per_source(self):
        res = _resources(sequences=[
            ("PoolA|row1", "AAAAKLLKLLKLLKAAAA"),
            ("PoolA|row2", "GGGGKLLKLLKLLKGGGG"),
        ])

        result = containment("KLLKLLKLLK", res)

        assert result["query_in_reference"] == {
            "PoolA": {"id": "PoolA|row1", "source": "PoolA", "ref_len": 18},
        }


# ── shared_substring_pct ─────────────────────────────────────────────────

def _index_with_kmers(kmers: list[str]) -> "np.ndarray":
    packed = sorted({_pack_kmer_db(k) for k in kmers})
    return np.array(packed, dtype=np.int64)


class TestSharedSubstringPct:
    def test_single_window_full_match_in_one_source(self):
        query = "AAAAAAAAA"  # exactly one 9-mer window
        res = _resources(indexes={
            "poolA": _index_with_kmers([query]),
            "poolB": np.array([], dtype=np.int64),
            "uniprot": np.array([], dtype=np.int64),
            "ampsphere": np.array([], dtype=np.int64),
        })

        result = shared_substring_pct(query, res, k=9)

        assert result["status"] == "ok"
        assert result["too_short"] is False
        assert result["by_source"]["poolA"] == 100.0
        assert result["by_source"]["poolB"] == 0.0
        assert result["any_source"] == 100.0

    def test_partial_coverage_from_overlapping_windows(self):
        # len 10, k=9 -> windows at [0:9] and [1:10]. Only the first
        # window ("AAAAAAAAA") is indexed, covering residues 0-8 (9 of 10).
        query = "AAAAAAAAAC"
        res = _resources(indexes={
            "poolA": np.array([], dtype=np.int64),
            "poolB": _index_with_kmers(["AAAAAAAAA"]),
            "uniprot": np.array([], dtype=np.int64),
            "ampsphere": np.array([], dtype=np.int64),
        })

        result = shared_substring_pct(query, res, k=9)

        assert result["by_source"]["poolB"] == pytest.approx(90.0)
        assert result["by_source"]["poolA"] == 0.0
        assert result["any_source"] == pytest.approx(90.0)

    def test_any_source_unions_across_sources(self):
        # Residues 0-8 covered via poolA's window, residues 1-9 covered
        # via uniprot's window -- neither alone covers all 10 positions,
        # but the union does.
        res = _resources(indexes={
            "poolA": _index_with_kmers(["AAAAAAAAA"]),
            "poolB": np.array([], dtype=np.int64),
            "uniprot": _index_with_kmers(["AAAAAAAAC"]),
            "ampsphere": np.array([], dtype=np.int64),
        })

        result = shared_substring_pct("AAAAAAAAAC", res, k=9)

        assert result["by_source"]["poolA"] == pytest.approx(90.0)
        assert result["by_source"]["uniprot"] == pytest.approx(90.0)
        assert result["any_source"] == pytest.approx(100.0)

    def test_too_short_query_returns_zero_not_error(self):
        res = _resources(indexes={src: np.array([], dtype=np.int64) for src in novelty_screen._ALL_SOURCES})

        result = shared_substring_pct("AAAA", res, k=9)

        assert result["status"] == "ok"
        assert result["too_short"] is True
        assert result["any_source"] == 0.0
        assert all(v == 0.0 for v in result["by_source"].values())

    def test_fails_closed_on_missing_index(self):
        res = _resources(index_problems=["data/novelty_corpus/stage2b/index/poolA_9mer.npy"])

        result = shared_substring_pct("AAAAAAAAA", res, k=9)

        assert result["status"].startswith("error:missing_index:")
        assert result["by_source"] == {}
        assert result["any_source"] is None


# ── cumulative_coverage ──────────────────────────────────────────────────

class TestCumulativeCoverage:
    def test_overlapping_hits_hand_computed(self):
        # qlen=10. hit1 covers 1-6 @80, hit2 covers 4-10 @90.
        # pos 1-3: 80 (3 residues), pos 4-6: max(80,90)=90 (3), pos 7-10: 90 (4).
        # sum = 240 + 270 + 360 = 870 -> 870/(100*10) = 0.87
        hsps = [
            {"qstart": 1, "qend": 6, "pident": 80.0},
            {"qstart": 4, "qend": 10, "pident": 90.0},
        ]

        assert cumulative_coverage(hsps, 10) == pytest.approx(0.87)

    def test_disjoint_hits_hand_computed(self):
        # qlen=10. hit1 covers 1-3 @100, hit2 covers 8-10 @50. Positions
        # 4-7 uncovered (0).
        # sum = 300 + 0 + 150 = 450 -> 450/1000 = 0.45
        hsps = [
            {"qstart": 1, "qend": 3, "pident": 100.0},
            {"qstart": 8, "qend": 10, "pident": 50.0},
        ]

        assert cumulative_coverage(hsps, 10) == pytest.approx(0.45)

    def test_single_hit_full_coverage_matches_existing_score_shape(self):
        # One hit covering the whole query at pident=72 reduces to the
        # same shape as (pident/100)*(qcovs/100) with qcovs=100.
        hsps = [{"qstart": 1, "qend": 20, "pident": 72.0}]

        assert cumulative_coverage(hsps, 20) == pytest.approx(0.72)

    def test_no_hits_is_zero(self):
        assert cumulative_coverage([], 10) == 0.0

    def test_non_positive_qlen_is_zero(self):
        assert cumulative_coverage([{"qstart": 1, "qend": 5, "pident": 90.0}], 0) == 0.0


# ── run_blast_screen ─────────────────────────────────────────────────────

class TestRunBlastScreenFailClosed:
    def test_missing_binary_fails_closed(self, monkeypatch):
        monkeypatch.setattr(novelty_screen.shutil, "which", lambda name: None)

        result = run_blast_screen("ACDEFGHIK")

        assert result["status"].startswith("error:missing_index:")
        assert result["hits"] == []
        assert result["best_by_source"] == {}

    def test_missing_db_fails_closed(self, monkeypatch):
        monkeypatch.setattr(novelty_screen.shutil, "which", lambda name: "/usr/bin/blastp")
        monkeypatch.setattr(novelty_screen, "_blast_db_exists", lambda db_path: False)

        result = run_blast_screen("ACDEFGHIK")

        assert result["status"].startswith("error:missing_index:")
        assert result["hits"] == []


class TestRunBlastScreenParsing:
    """Canned-output parsing: subprocess.run is monkeypatched so no real
    blastp/db is needed. The fake extracts the -out path from the shell
    command and writes a fixed TSV there, mimicking what blastp would."""

    CANNED_TSV = (
        "PoolA|row1\t95.0\t9\t2\t10\t20\t1e-05\n"
        "PoolA|row2\t80.0\t9\t2\t10\t20\t1e-03\n"
        "PoolB|row9\t60.0\t9\t12\t20\t20\t1e-01\n"
    )

    def _fake_run(self, cmd, **kwargs):
        match = re.search(r'-out "([^"]+)"', cmd)
        out_path = match.group(1)
        with open(out_path, "w") as f:
            f.write(self.CANNED_TSV)

        class _Result:
            returncode = 0

        return _Result()

    def test_parses_hits_and_best_by_source(self, monkeypatch):
        monkeypatch.setattr(novelty_screen.shutil, "which", lambda name: "/usr/bin/blastp")
        monkeypatch.setattr(novelty_screen, "_blast_db_exists", lambda db_path: True)
        monkeypatch.setattr(novelty_screen.subprocess, "run", self._fake_run)

        result = run_blast_screen("ACDEFGHIKLMNPQRSTVW")

        assert result["status"] == "ok"
        assert len(result["hits"]) == 3
        assert result["best_by_source"]["PoolA"]["pident"] == 95.0
        assert result["best_by_source"]["PoolB"]["pident"] == 60.0

    def test_canned_hits_feed_cumulative_coverage(self, monkeypatch):
        monkeypatch.setattr(novelty_screen.shutil, "which", lambda name: "/usr/bin/blastp")
        monkeypatch.setattr(novelty_screen, "_blast_db_exists", lambda db_path: True)
        monkeypatch.setattr(novelty_screen.subprocess, "run", self._fake_run)

        result = run_blast_screen("ACDEFGHIKLMNPQRSTVW")
        coverage = cumulative_coverage(result["hits"], qlen=20)

        # pos 2-10 best=95 (PoolA|row1 beats PoolA|row2 there), pos 11
        # uncovered, pos 12-20 best=60 (PoolB|row9). pos1 uncovered.
        # sum = 9*95 + 0 + 9*60 = 855 + 540 = 1395 -> 1395/2000 = 0.6975
        assert coverage == pytest.approx(0.6975)


class TestRunBlastScreenQuoting:
    def test_paths_with_spaces_are_quoted_in_command(self, tmp_path, monkeypatch):
        # A real db directory/file with a space in the name -- exercises
        # the actual quoting fix, not just a mocked _blast_db_exists.
        db_dir = tmp_path / "db with space"
        db_dir.mkdir()
        db_path = str(db_dir / "combined_v2")
        (db_dir / "combined_v2.phr").write_text("stub")

        monkeypatch.setattr(novelty_screen.shutil, "which", lambda name: "/usr/bin/blastp")

        captured = {}

        def _fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            out_match = re.search(r'-out "([^"]+)"', cmd)
            with open(out_match.group(1), "w"):
                pass  # empty TSV -- just checking the command shape

            class _Result:
                returncode = 0

            return _Result()

        monkeypatch.setattr(novelty_screen.subprocess, "run", _fake_run)

        result = run_blast_screen("ACDEFGHIK", db_path=db_path)

        assert result["status"] == "ok"
        assert f'-db "{db_path}"' in captured["cmd"]
        assert re.search(r'-query "[^"]+"', captured["cmd"])
        assert re.search(r'-out "[^"]+"', captured["cmd"])


@pytest.mark.skipif(
    _real_shutil.which("blastp") is None
    or not novelty_screen._blast_db_exists(novelty_screen._blast_db_path()),
    reason="blastp binary or the Stage 2B combined_v2 BLAST db is not available in this environment",
)
class TestRunBlastScreenIntegration:
    def test_real_blast_run_against_combined_v2(self):
        result = run_blast_screen("ACDEFGHIKLMNPQRSTVWY")

        assert result["status"] == "ok"
        assert isinstance(result["hits"], list)


# ── load_resources ───────────────────────────────────────────────────────

class TestLoadResources:
    @pytest.fixture(autouse=True)
    def _reset_cache(self, monkeypatch):
        monkeypatch.setattr(novelty_screen, "_resources", None)
        monkeypatch.setattr(novelty_screen, "_resources_dir", None)

    def test_everything_missing_fails_closed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NOVELTY_DB_INDEX_DIR", str(tmp_path / "no_ampsphere_here"))

        result = load_resources(str(tmp_path / "empty_screen_dir"))

        assert len(result["index_problems"]) == 4  # poolA, poolB, uniprot, ampsphere
        assert result["fasta_problem"] is not None
        assert result["sequences"] == []
        assert result["indexes"] == {}

    def test_caches_per_resolved_dir(self, tmp_path):
        first = load_resources(str(tmp_path))
        second = load_resources(str(tmp_path))

        assert second is first

        third = load_resources(str(tmp_path / "other"))
        assert third is not first


# ── screen (combining) ───────────────────────────────────────────────────

class TestScreenCombines:
    def test_all_components_ok_rolls_up_to_ok(self, monkeypatch):
        monkeypatch.setattr(
            novelty_screen, "containment",
            lambda query, resources, min_ref_len=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "ok", "hits": []},
        )

        result = screen("ACDEFGHIK", resources={})

        assert result["status"] == "ok"

    def test_missing_index_failure_rolls_up_to_error_missing_index(self, monkeypatch):
        """A genuinely missing/unreadable file (containment's only
        failure mode) keeps the "error:missing_index:" top-level prefix."""
        monkeypatch.setattr(
            novelty_screen, "containment",
            lambda query, resources, min_ref_len=9: {"status": "error:missing_index:fasta missing"},
        )
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "ok", "hits": []},
        )

        result = screen("ACDEFGHIK", resources={})

        # Must never look like a clean "novel" result when a component
        # could not be checked.
        assert result["status"] != "ok"
        assert result["status"].startswith("error:missing_index:")
        assert "containment:error:missing_index:fasta missing" in result["status"]

    def test_non_missing_index_failure_rolls_up_to_error_screen_failed(self, monkeypatch):
        """A failure that is NOT a
        missing file (e.g. run_blast_screen timing out with the binary
        and db both genuinely present) must not be mislabeled
        "error:missing_index:" -- it gets a different prefix instead."""
        monkeypatch.setattr(
            novelty_screen, "containment",
            lambda query, resources, min_ref_len=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "error:timeout", "hits": []},
        )

        result = screen("ACDEFGHIK", resources={})

        assert result["status"] != "ok"
        assert not result["status"].startswith("error:missing_index:")
        assert result["status"].startswith("error:screen_failed:")
        assert "blast:error:timeout" in result["status"]

    def test_mixed_missing_index_and_other_failure(self, monkeypatch):
        """One component missing a file, another failing for an unrelated
        reason -- the non-missing-index prefix wins since not every
        failure here is genuinely a missing file."""
        monkeypatch.setattr(
            novelty_screen, "containment",
            lambda query, resources, min_ref_len=9: {"status": "error:missing_index:fasta missing"},
        )
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "error:some unexpected exception", "hits": []},
        )

        result = screen("ACDEFGHIK", resources={})

        assert result["status"].startswith("error:screen_failed:")
        assert "containment:error:missing_index:fasta missing" in result["status"]
        assert "blast:error:some unexpected exception" in result["status"]

    def test_blast_failure_leaves_cumulative_coverage_none_not_zero(self, monkeypatch):
        """0.0 would look like 'checked, no coverage found' -- None makes
        clear coverage was never computed."""
        monkeypatch.setattr(
            novelty_screen, "containment",
            lambda query, resources, min_ref_len=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "error:missing_index:no db", "hits": []},
        )

        result = screen("ACDEFGHIK", resources={})

        assert result["cumulative_coverage"] is None


class TestScreenPassesLowerContainmentFloor:
    """Rule: screen() must call containment() with min_ref_len=6, not
    containment's own default of 9, so a reference as short as 6 aa is
    reported."""

    def test_screen_calls_containment_with_min_ref_len_6(self, monkeypatch):
        captured = {}

        def _fake_containment(query, resources, min_ref_len=9):
            captured["min_ref_len"] = min_ref_len
            return {
                "status": "ok", "identical": None,
                "query_in_reference": None, "reference_in_query": None,
            }

        monkeypatch.setattr(novelty_screen, "containment", _fake_containment)
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "ok", "hits": []},
        )

        screen("ACDEFGHIK", resources={})

        assert captured["min_ref_len"] == 6

    def test_6aa_reference_fragment_reported_through_real_containment(self, monkeypatch):
        """End-to-end (real containment(), not mocked): a 6 aa reference
        contained inside a longer query would be invisible at the old
        default of min_ref_len=9, but screen() must surface it."""
        res = _resources(sequences=[("PoolA|row0", "YLGYLE")])  # 6 aa
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "ok", "hits": []},
        )

        result = screen("AAAAYLGYLEAAAA", resources=res)

        assert result["containment"]["reference_in_query"] == {
            "PoolA": {"id": "PoolA|row0", "source": "PoolA", "ref_len": 6},
        }

    def test_5aa_reference_fragment_still_below_the_new_floor(self, monkeypatch):
        """Pins down the exact boundary: min_ref_len=6 means 5 aa is still
        too short to report, not an accidental off-by-one."""
        res = _resources(sequences=[("PoolA|row9", "YLGYL")])  # 5 aa
        monkeypatch.setattr(
            novelty_screen, "shared_substring_pct",
            lambda query, resources, k=9: {"status": "ok"},
        )
        monkeypatch.setattr(
            novelty_screen, "run_blast_screen",
            lambda query, db_path=None: {"status": "ok", "hits": []},
        )

        result = screen("AAAAYLGYLAAAA", resources=res)

        assert result["containment"]["reference_in_query"] is None
