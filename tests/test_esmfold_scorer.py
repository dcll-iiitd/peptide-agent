"""
Tests for backend/esmfold_scorer.py (.claude/esmfold_local_plan.md): the
local ESMFold fold service client, replacing the dead api.esmatlas.com.
All HTTP calls are mocked -- no real network access, no real SSH tunnel
required.

Run with: python -m pytest tests/test_esmfold_scorer.py -v
"""

from __future__ import annotations

import requests

import backend.esmfold_scorer as esmfold_scorer
from backend.esmfold_scorer import _rescale_pdb_bfactors, get_plddt

ESMFOLD_URL = "http://localhost:8765"


class _Resp:
    def __init__(self, status_code, json_body=None, text=""):
        self.status_code = status_code
        self._json_body = json_body
        self.text = text if text else (str(json_body) if json_body is not None else "")

    def json(self):
        if self._json_body is None:
            raise ValueError("no JSON body")
        return self._json_body


def _ok_body(mean_plddt=0.93, per_residue=None, **overrides):
    body = {
        "status": "ok",
        "pdb": "ATOM ...",
        "mean_plddt": mean_plddt,
        "plddt_per_residue": per_residue if per_residue is not None else [0.9, 0.95, 0.94],
        "seconds": 1.2,
        "model": "esmfold_v1",
        "revision": "abc123",
        "weights_sha256": "deadbeef" * 8,
    }
    body.update(overrides)
    return body


class TestUrlNotConfigured:
    def test_missing_esmfold_url_fails_closed_without_network_call(self, monkeypatch):
        monkeypatch.delenv("ESMFOLD_URL", raising=False)
        monkeypatch.setattr(
            requests, "post",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call the network")),
        )

        result = get_plddt("KLLKLLKLLK")

        assert result["mean_plddt"] is None
        assert result["error"] is not None
        assert "ESMFOLD_URL" in result["error"]
        assert result["confidence"] == "unknown"
        assert result["passes"] is False


class TestLocalValidation:
    """Sequence-shape checks happen before any network call -- mirrors the
    service's own documented constraints (upper-case standard 20 letters,
    length 2-200), not a new judgment call."""

    def _assert_no_network(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(
            requests, "post",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call the network")),
        )

    def test_empty_sequence(self, monkeypatch):
        self._assert_no_network(monkeypatch)
        result = get_plddt("")
        assert result["mean_plddt"] is None
        assert "Empty" in result["error"]

    def test_invalid_amino_acid(self, monkeypatch):
        self._assert_no_network(monkeypatch)
        result = get_plddt("KLLXKLLK")
        assert result["mean_plddt"] is None
        assert "Invalid" in result["error"]

    def test_too_short(self, monkeypatch):
        self._assert_no_network(monkeypatch)
        result = get_plddt("K")
        assert result["mean_plddt"] is None

    def test_too_long(self, monkeypatch):
        self._assert_no_network(monkeypatch)
        result = get_plddt("K" * 201)
        assert result["mean_plddt"] is None


class TestOk:
    def test_ok_rescales_0_to_1_into_0_to_100(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, _ok_body(mean_plddt=0.93)))

        result = get_plddt("KLLKLLKLLK")

        assert result["error"] is None
        assert result["mean_plddt"] == 93.0
        assert result["per_residue"] == [90.0, 95.0, 94.0]
        assert result["confidence"] == "very_high"
        assert result["passes"] is True
        assert result["pdb"] == "ATOM ..."

    def test_ok_threads_provenance_fields(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(
            requests, "post",
            lambda *a, **k: _Resp(200, _ok_body(model="esmfold_v1", revision="abc123", weights_sha256="deadbeef" * 8)),
        )

        result = get_plddt("KLLKLLKLLK")

        assert result["model"] == "esmfold_v1"
        assert result["revision"] == "abc123"
        assert result["weights_sha256"] == "deadbeef" * 8
        assert result["plddt_scale"] is not None and "0-1" in result["plddt_scale"]

    def test_request_posts_json_sequence_to_fold_endpoint(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        captured = {}

        def _fake_post(url, json=None, timeout=None, **kwargs):
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            return _Resp(200, _ok_body())

        monkeypatch.setattr(requests, "post", _fake_post)

        get_plddt("KLLKLLKLLK")

        assert captured["url"] == f"{ESMFOLD_URL}/fold"
        assert captured["json"] == {"sequence": "KLLKLLKLLK"}
        assert captured["timeout"] == 60


def _pdb_line(b_factor, record="ATOM  ", body_len=60, suffix="           C"):
    """Builds a line with the b-factor sitting exactly at PDB columns
    61-66 (0-indexed slice [60:66]), the only part of the line
    _rescale_pdb_bfactors reads/rewrites -- everything else is filler
    standing in for coordinate/occupancy columns, long enough that the
    slice positions line up the same way a real ESMFold ATOM record's do."""
    prefix = record + "X" * (body_len - len(record))  # cols 0-59
    return prefix + f"{b_factor:6.2f}" + suffix


class TestPdbBFactorRescale:
    def test_atom_line_rescaled_preserving_other_columns(self):
        line = _pdb_line(0.93)

        result = _rescale_pdb_bfactors(line)

        assert float(result[60:66]) == 93.0
        assert result[:60] == line[:60]
        assert result[66:] == line[66:]
        assert len(result) == len(line)

    def test_hetatm_line_also_rescaled(self):
        line = _pdb_line(0.5, record="HETATM")

        result = _rescale_pdb_bfactors(line)

        assert float(result[60:66]) == 50.0

    def test_multiple_atom_lines_each_rescaled(self):
        pdb = "\n".join([_pdb_line(0.93), _pdb_line(0.10), _pdb_line(1.0)])

        result = _rescale_pdb_bfactors(pdb)
        lines = result.split("\n")

        assert float(lines[0][60:66]) == 93.0
        assert float(lines[1][60:66]) == 10.0
        assert float(lines[2][60:66]) == 100.0

    def test_non_atom_lines_untouched(self):
        pdb = "\n".join([
            "HEADER    PROTEIN",
            _pdb_line(0.8),
            "TER",
            "END",
        ])

        result = _rescale_pdb_bfactors(pdb)
        lines = result.split("\n")

        assert lines[0] == "HEADER    PROTEIN"
        assert float(lines[1][60:66]) == 80.0
        assert lines[2] == "TER"
        assert lines[3] == "END"

    def test_malformed_atom_line_passed_through_unchanged(self):
        malformed = "ATOM  too short"

        result = _rescale_pdb_bfactors(malformed)

        assert result == malformed  # never raises, falls back as-is

    def test_none_pdb_passthrough(self):
        assert _rescale_pdb_bfactors(None) is None

    def test_empty_pdb_passthrough(self):
        assert _rescale_pdb_bfactors("") == ""

    def test_get_plddt_returns_pdb_with_rescaled_bfactors_end_to_end(self, monkeypatch):
        pdb = "\n".join([_pdb_line(0.93), _pdb_line(0.5)])
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, _ok_body(pdb=pdb)))

        result = get_plddt("KLLKLLKLLK")

        lines = result["pdb"].split("\n")
        assert float(lines[0][60:66]) == 93.0
        assert float(lines[1][60:66]) == 50.0


class TestConfidenceBandsUnchanged:
    """Do not change any threshold: 90/70/50 boundaries, pinned exactly as
    the pre-existing _build_result() cutoffs were."""

    def _result_for(self, monkeypatch, mean_0_to_1):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, _ok_body(mean_plddt=mean_0_to_1)))
        return get_plddt("KLLKLLKLLK")

    def test_90_is_very_high(self, monkeypatch):
        assert self._result_for(monkeypatch, 0.90)["confidence"] == "very_high"

    def test_just_below_90_is_high(self, monkeypatch):
        assert self._result_for(monkeypatch, 0.899)["confidence"] == "high"

    def test_70_is_high_and_passes(self, monkeypatch):
        r = self._result_for(monkeypatch, 0.70)
        assert r["confidence"] == "high"
        assert r["passes"] is True

    def test_just_below_70_is_low_and_fails(self, monkeypatch):
        r = self._result_for(monkeypatch, 0.699)
        assert r["confidence"] == "low"
        assert r["passes"] is False

    def test_50_is_low(self, monkeypatch):
        assert self._result_for(monkeypatch, 0.50)["confidence"] == "low"

    def test_just_below_50_is_very_low(self, monkeypatch):
        assert self._result_for(monkeypatch, 0.499)["confidence"] == "very_low"


class TestHttp400NeverRetried:
    def test_400_fails_closed_with_detail_no_retry(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        calls = {"n": 0}

        def _fake_post(*a, **k):
            calls["n"] += 1
            return _Resp(400, {"status": "failed", "error": "sequence too long"})

        monkeypatch.setattr(requests, "post", _fake_post)

        result = get_plddt("KLLKLLKLLK")

        assert calls["n"] == 1  # never retried
        assert result["mean_plddt"] is None
        assert "400" in result["error"]
        assert "sequence too long" in result["error"]


class TestHttp500RetriedThenFails:
    def test_500_retries_up_to_2_times_then_fails(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        calls = {"n": 0}

        def _fake_post(*a, **k):
            calls["n"] += 1
            return _Resp(500, {"status": "failed", "error": "fold crashed"})

        monkeypatch.setattr(requests, "post", _fake_post)
        monkeypatch.setattr(esmfold_scorer.time, "sleep", lambda s: None)

        result = get_plddt("KLLKLLKLLK")

        assert calls["n"] == 3  # 1 initial + 2 retries
        assert result["mean_plddt"] is None
        assert "500" in result["error"]
        assert "fold crashed" in result["error"]

    def test_500_then_200_succeeds_without_exhausting_retries(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        calls = {"n": 0}

        def _fake_post(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                return _Resp(500, {"status": "failed", "error": "transient"})
            return _Resp(200, _ok_body())

        monkeypatch.setattr(requests, "post", _fake_post)
        monkeypatch.setattr(esmfold_scorer.time, "sleep", lambda s: None)

        result = get_plddt("KLLKLLKLLK")

        assert calls["n"] == 2
        assert result["error"] is None
        assert result["mean_plddt"] is not None


class TestTimeoutRetriedThenFails:
    def test_timeout_retries_up_to_2_times_then_fails(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        calls = {"n": 0}

        def _fake_post(*a, **k):
            calls["n"] += 1
            raise requests.exceptions.Timeout("timed out")

        monkeypatch.setattr(requests, "post", _fake_post)
        monkeypatch.setattr(esmfold_scorer.time, "sleep", lambda s: None)

        result = get_plddt("KLLKLLKLLK")

        assert calls["n"] == 3
        assert result["mean_plddt"] is None
        assert "Timeout" in result["error"]
        assert result["confidence"] == "unknown"


class TestConnectionRefusedRetriedThenFails:
    def test_connection_refused_retries_up_to_2_times_then_fails(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        calls = {"n": 0}

        def _fake_post(*a, **k):
            calls["n"] += 1
            raise requests.exceptions.ConnectionError("refused")

        monkeypatch.setattr(requests, "post", _fake_post)
        monkeypatch.setattr(esmfold_scorer.time, "sleep", lambda s: None)

        result = get_plddt("KLLKLLKLLK")

        assert calls["n"] == 3
        assert result["mean_plddt"] is None
        assert "Connection refused" in result["error"]
        assert "tunnel" in result["error"].lower()


class TestNeverRaises:
    def test_malformed_json_response_does_not_raise(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, None, text="not json"))

        result = get_plddt("KLLKLLKLLK")

        assert result["mean_plddt"] is None
        assert result["error"] is not None

    def test_status_not_ok_in_200_response_fails_closed(self, monkeypatch):
        monkeypatch.setenv("ESMFOLD_URL", ESMFOLD_URL)
        monkeypatch.setattr(
            requests, "post",
            lambda *a, **k: _Resp(200, {"status": "failed", "error": "fold diverged"}),
        )

        result = get_plddt("KLLKLLKLLK")

        assert result["mean_plddt"] is None
        assert "fold diverged" in result["error"]
