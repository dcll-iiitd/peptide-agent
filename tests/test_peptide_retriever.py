"""
Tests for backend/rag/peptide_retriever.py.

TestComputePropertiesMatchesAaTables/TestRowToVectorMatchesAaTables/
TestTaskToVectorUnchanged (Stage 2 Step 4): _compute_properties() now
calls aa_tables.net_charge/hydrophobic_pct directly instead of its own
hand-written CHARGE_AA/HYDRO_AA ('LIVFWMAYC', Y/C-inclusive). These are
pure functions over an in-memory sequence or dict -- no real files read.

TestDefaultIndexIsPoolA/TestMissingIndexRaisesWithoutRebuilding/
TestPoolBNeverReturnedByDefault: the default retrieval index/meta are
now the frozen Pool A-only index, and a missing/unreadable configured
index raises rather than silently rebuilding from the full (Pool A +
Pool B) dataset. The
integration-style tests in these classes do read the real frozen index
and data/stage2/pool_B.csv -- skipped with a clear reason if either is
absent from the checkout.

Run with: python -m pytest tests/test_peptide_retriever.py -v
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import backend.rag.peptide_retriever as retriever_mod
from backend import aa_tables
from backend.rag.peptide_retriever import (
    ACTIVITY_COLS,
    PeptideRetriever,
    _compute_properties,
    _row_to_vector,
    _task_to_vector,
)

# 20+ sequences that contain C and/or Y, so the old Y/C-inclusive HYDRO_AA
# would have disagreed with aa_tables.HYDROPHOBIC (AFILMVW -- no Y, no C).
SEQUENCES_WITH_C_AND_Y = [
    "KCYLLGC", "YYYYYYYYYY", "CCCCCCCCCC", "ACDEFGHIKLMNPQRSTVWY",
    "KSGKANLLYCNQFGGLLVSWNQTVNLCAVP", "KCPWWNLSCHLGNAGKICTYSHKCTAGNLL",
    "YLGYLE", "CYCYCYCYCY", "KLLKLLKLLKY", "ACYKLLGG",
    "GGGCYYKKLL", "KKKKCCCCYYYY", "LLLLCCCCYYYY", "WFYCKR",
    "AAACYYKKRR", "VILMFYWC", "KRHCY", "DECYKL", "NQSTCY",
    "PGCYAA", "FWYCKLLV", "MCYKLLAA",
]


class TestComputePropertiesMatchesAaTables:
    @pytest.mark.parametrize("seq", SEQUENCES_WITH_C_AND_Y)
    def test_matches_net_charge_and_hydrophobic_pct(self, seq):
        charge, hydro = _compute_properties(seq)

        assert charge == aa_tables.net_charge(seq)
        assert hydro == pytest.approx(aa_tables.hydrophobic_pct(seq))

    def test_no_longer_counts_y_or_c_as_hydrophobic(self):
        # YLGYLE: Y,L,G,Y,L,E -- only the two L's are hydrophobic under
        # AFILMVW (2/6 = 33.3%), not 66.7% (the old LIVFWMAYC set counted
        # both Y's too).
        _, hydro = _compute_properties("YLGYLE")

        assert round(hydro, 1) == 33.3
        assert round(hydro, 1) != 66.7


class TestRowToVectorMatchesAaTables:
    @pytest.mark.parametrize("seq", SEQUENCES_WITH_C_AND_Y)
    def test_vector_matches_expected_layout(self, seq):
        row = {"sequence": seq, "anti-bacterial": 1, "drug-delivery": 0}

        vec = _row_to_vector(row)

        charge = aa_tables.net_charge(seq)
        hydro = aa_tables.hydrophobic_pct(seq)
        expected = [charge / 10.0, hydro / 100.0, len(seq) / 50.0]
        expected += [1.0 if col == "anti-bacterial" else 0.0 for col in ACTIVITY_COLS]

        assert vec.dtype == np.float32
        assert vec.tolist() == pytest.approx(expected)


class TestTaskToVectorUnchanged:
    def test_task_to_vector_layout(self):
        task = {
            "charge": 4,
            "hydro_min": 30,
            "hydro_max": 50,
            "length": 20,
            "activities": ["anti-bacterial"],
        }

        vec = _task_to_vector(task)

        expected = [4 / 10.0, 40.0 / 100.0, 20 / 50.0]
        expected += [1.0 if col == "anti-bacterial" else 0.0 for col in ACTIVITY_COLS]

        assert vec.shape == (1, len(expected))
        assert vec[0].tolist() == pytest.approx(expected)

    def test_task_to_vector_defaults(self):
        vec = _task_to_vector({})

        expected = [0 / 10.0, 45.0 / 100.0, 15 / 50.0]
        expected += [0.0 for _ in ACTIVITY_COLS]

        assert vec[0].tolist() == pytest.approx(expected)


# == Frozen Pool A default ====================================================

REAL_POOLA_INDEX = "data/stage2/step4_final/peptide_index_poolA.faiss"
REAL_POOLA_META = "data/stage2/step4_final/peptide_index_poolA_meta.pkl"
POOLA_INDEX_PARAMS = "data/stage2/step4_final/params.json"
POOLB_CSV = "data/stage2/pool_B.csv"

_poolA_index_available = os.path.exists(REAL_POOLA_INDEX) and os.path.exists(REAL_POOLA_META)
requires_poolA_index = pytest.mark.skipif(
    not _poolA_index_available, reason="frozen Pool A retrieval index not present"
)


class TestDefaultIndexIsPoolA:
    def test_default_paths_point_at_frozen_poolA_index(self):
        # Reads the source text directly rather than the already-imported
        # module's INDEX_PATH/META_PATH constants: those are computed once
        # at import time from os.environ, and this repo's local .env
        # already sets PEPTIDE_INDEX_PATH/PEPTIDE_META_PATH (to the other,
        # byte-identical copy of this same frozen index at the repo root)
        # -- whichever test module happens to import backend.server (and
        # so trigger load_dotenv()) first in a full-suite run makes that
        # override visible process-wide before this file's import, which
        # would make a constant-value assertion here flaky depending on
        # test collection order, not on whether the code's own default is
        # correct.
        from pathlib import Path

        source = Path(retriever_mod.__file__).read_text(encoding="utf-8")
        assert '"data/stage2/step4_final/peptide_index_poolA.faiss"' in source
        assert '"data/stage2/step4_final/peptide_index_poolA_meta.pkl"' in source

    @requires_poolA_index
    def test_default_load_uses_poolA_index(self):
        if not os.path.exists(POOLA_INDEX_PARAMS):
            pytest.skip("index build metadata (params.json) not present")

        import json

        with open(POOLA_INDEX_PARAMS) as f:
            expected_count = json.load(f)["indexed_peptides"]

        r = PeptideRetriever()

        assert r.ready is True
        assert r._index.ntotal == expected_count


class TestMissingIndexRaisesWithoutRebuilding:
    def test_missing_index_raises_and_never_rebuilds(self, monkeypatch, tmp_path):
        monkeypatch.setattr(retriever_mod, "INDEX_PATH", str(tmp_path / "missing.faiss"))
        monkeypatch.setattr(retriever_mod, "META_PATH", str(tmp_path / "missing.pkl"))
        monkeypatch.delenv("PEPTIDE_ALLOW_FULL_DATASET", raising=False)

        called = {"build": False}

        def _fake_build(self):
            called["build"] = True

        monkeypatch.setattr(PeptideRetriever, "_build", _fake_build)

        with pytest.raises(RuntimeError) as exc_info:
            PeptideRetriever()

        assert "missing.faiss" in str(exc_info.value)
        assert "missing.pkl" in str(exc_info.value)
        assert called["build"] is False

    def test_opt_in_flag_rebuilds_and_warns(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(retriever_mod, "INDEX_PATH", str(tmp_path / "missing.faiss"))
        monkeypatch.setattr(retriever_mod, "META_PATH", str(tmp_path / "missing.pkl"))
        monkeypatch.setenv("PEPTIDE_ALLOW_FULL_DATASET", "1")

        called = {"build": False}

        def _fake_build(self):
            called["build"] = True
            self._ready = True  # pretend the rebuild succeeded

        monkeypatch.setattr(PeptideRetriever, "_build", _fake_build)

        r = PeptideRetriever()

        assert called["build"] is True
        assert r.ready is True
        captured = capsys.readouterr()
        assert "WARNING" in captured.out
        assert "PEPTIDE_ALLOW_FULL_DATASET" in captured.out


@requires_poolA_index
class TestPoolBNeverReturnedByDefault:
    def test_100_poolB_shaped_queries_never_return_a_poolB_sequence(self):
        if not os.path.exists(POOLB_CSV):
            pytest.skip("data/stage2/pool_B.csv not present")

        import pandas as pd

        poolB_df = pd.read_csv(POOLB_CSV)
        poolB_sequences = set(poolB_df["sequence"].astype(str).str.upper())
        sample_rows = poolB_df.sample(n=100, random_state=20261222)

        r = PeptideRetriever()
        assert r.ready is True

        offenders = []
        for _, row in sample_rows.iterrows():
            seq = str(row["sequence"])
            charge, hydro = _compute_properties(seq)
            task = {
                "charge": charge,
                "hydro_min": hydro,
                "hydro_max": hydro,
                "length": len(seq),
                "activities": [col for col in ACTIVITY_COLS if row.get(col, 0) == 1],
            }
            for result in r.search(task, top_k=5):
                if result["sequence"].upper() in poolB_sequences:
                    offenders.append((seq, result["sequence"]))

        assert not offenders, f"{len(offenders)} Pool B sequence(s) returned: {offenders[:5]}"
