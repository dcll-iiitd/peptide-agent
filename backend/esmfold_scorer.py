"""
Computes pLDDT structural confidence via the local ESMFold service,
reached through an SSH tunnel to the lab server while the developer's
tunnel window is open. Replaces the now-dead api.esmatlas.com (HTTP 410
as of this change) -- no fallback to any external fold API, by design.

ESMFOLD_URL is read from .env only -- no default URL in code. When it's
unset, or the tunnel isn't open, "service not reachable" is a normal,
expected outcome, not an error worth surfacing loudly: the run continues
and the peptide gets structure: unavailable with a short reason.

Safe: always returns a dict, never raises, never affects agent logic.
Reference: Lin et al. (2023) Science 379:1123-1130
"""

from __future__ import annotations
import os
import time
import requests

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

_RETRY_ATTEMPTS = 3  # 1 initial try + up to 2 retries
_RETRY_WAIT_SECONDS = 2


def _esmfold_url() -> str | None:
    """Read fresh every call (not cached at import time) so .env changes
    take effect without reloading the module -- same convention
    backend/novelty.py's novelty_mode_on() uses for its own env read."""
    return os.environ.get("ESMFOLD_URL") or None


def _empty(error: str) -> dict:
    return {
        "mean_plddt":     None,
        "per_residue":    [],
        "confidence":     "unknown",
        "passes":         False,
        "interpretation": error,
        "error":          error,
        "pdb":            None,
        "model":          None,
        "revision":       None,
        "weights_sha256": None,
        "plddt_scale":    None,
    }


def _rescale_pdb_bfactors(pdb_text: str | None) -> str | None:
    """ATOM/HETATM records carry pLDDT in the B-factor column (PDB columns
    61-66, 0-indexed slice [60:66], format %6.2f) -- the service writes
    this on the same native 0-1 scale as its JSON mean_plddt/
    plddt_per_residue fields, so it needs the same *100 rescale applied
    here, at the same boundary, or anything that reads confidence
    straight off the PDB text (frontend/components/StructureViewer.js's
    3Dmol colorfunc reads atom.b directly, never through our JSON fields)
    would compare a 0-1 value against 0-100-scale thresholds. Unconditional,
    matching the unconditional *100 applied to the JSON fields above -- no
    runtime scale-detection, since the service's scale is documented, not
    guessed. Column width/position is preserved exactly; a line that fails
    to parse as expected is passed through unchanged rather than raising."""
    if not pdb_text:
        return pdb_text

    lines = pdb_text.split("\n")
    out = []
    for line in lines:
        if line[:6] not in ("ATOM  ", "HETATM"):
            out.append(line)
            continue
        try:
            b_factor = float(line[60:66])
            rescaled = f"{b_factor * 100:6.2f}"
            out.append(line[:60] + rescaled + line[66:])
        except (ValueError, IndexError):
            out.append(line)
    return "\n".join(out)


def _build_result(data: dict) -> dict:
    """`data` is the /fold endpoint's JSON body for a status "ok" reply.
    mean_plddt/plddt_per_residue arrive on a 0-1 scale; rescaled by *100
    here, along with the PDB text's own B-factor column (see
    _rescale_pdb_bfactors), so every existing confidence band below, and
    every other place in this codebase that compares pLDDT against a
    number or formats it as a percentage (see
    .claude/updates/esmfold_scale_check.md), keeps working against the
    same 0-100 convention it always has -- this is a unit conversion at
    the boundary, not a threshold change."""
    mean = data.get("mean_plddt")
    if mean is None:
        return _empty("Fold service response had no mean_plddt value")

    per_residue = data.get("plddt_per_residue") or []
    mean_100 = round(mean * 100, 2)
    per_residue_100 = [round(p * 100, 2) for p in per_residue]

    if mean_100 >= 90:
        conf, interp = "very_high", "Excellent — well-folded peptide"
    elif mean_100 >= 70:
        conf, interp = "high",      "Confident — reliable backbone predicted"
    elif mean_100 >= 50:
        conf, interp = "low",       "Low — possibly flexible or disordered"
    else:
        conf, interp = "very_low",  "Very low — likely intrinsically disordered"

    return {
        "mean_plddt":     mean_100,
        "per_residue":    per_residue_100,
        "confidence":     conf,
        "passes":         mean_100 >= 70,
        "interpretation": interp,
        "error":          None,
        "pdb":            _rescale_pdb_bfactors(data.get("pdb")),
        "model":          data.get("model"),
        "revision":       data.get("revision"),
        "weights_sha256": data.get("weights_sha256"),
        # Describes this app's own output scale (mean_plddt, per_residue,
        # AND the PDB text's B-factor column -- all three) -- not the
        # fold service's native scale, which is 0-1 for all of them.
        "plddt_scale":    "0-100 (mean_plddt, per_residue, and PDB B-factors all rescaled from the service's native 0-1)",
    }


def get_plddt(sequence: str) -> dict:
    """
    Get ESMFold pLDDT for a peptide sequence, via the local fold service
    at ESMFOLD_URL. ALWAYS returns a dict. NEVER raises. NEVER affects
    agent logic -- a failure (service unset/unreachable, bad sequence,
    failed fold) just means structure: unavailable with a reason.

    Returns:
        mean_plddt:      float 0-100 or None (rescaled from the service's 0-1)
        per_residue:     list of floats 0-100, or []
        confidence:      "very_high"|"high"|"low"|"very_low"|"unknown"
        passes:          bool (True if mean >= 70)
        interpretation:  human-readable string
        error:           None or error description string
        pdb:             raw PDB-format structure text, or None -- B-factor
                         column rescaled to 0-100 to match mean_plddt/
                         per_residue (see _rescale_pdb_bfactors)
        model:           service's reported model name, or None
        revision:        service's reported model revision, or None
        weights_sha256:  service's reported weights hash, or None
        plddt_scale:     note describing the rescale applied, or None on failure
    """
    if not sequence:
        return _empty("Empty sequence")
    seq = sequence.upper().strip()
    if not all(c in VALID_AA for c in seq):
        return _empty("Invalid amino acid characters")
    if not (2 <= len(seq) <= 200):
        return _empty("Sequence length out of range (2-200 AA) for this service")

    url = _esmfold_url()
    if not url:
        return _empty("ESMFOLD_URL not configured in .env -- service not reachable")

    last_error = "service not reachable"
    for attempt in range(_RETRY_ATTEMPTS):
        try:
            resp = requests.post(f"{url}/fold", json={"sequence": seq}, timeout=60)
        except requests.exceptions.Timeout:
            last_error = "Timeout contacting the fold service"
            if attempt < _RETRY_ATTEMPTS - 1:
                time.sleep(_RETRY_WAIT_SECONDS)
                continue
            return _empty(f"{last_error} after {attempt + 1} attempts -- service not reachable")
        except requests.exceptions.ConnectionError:
            last_error = "Connection refused"
            if attempt < _RETRY_ATTEMPTS - 1:
                time.sleep(_RETRY_WAIT_SECONDS)
                continue
            return _empty(f"{last_error} -- service not reachable (is the SSH tunnel open?)")
        except Exception as e:
            return _empty(str(e))

        if resp.status_code == 400:
            # Bad sequence per the service's own validation -- never retried.
            detail = _error_detail(resp)
            return _empty(f"HTTP 400: {detail}")

        if resp.status_code >= 500:
            last_error = f"HTTP {resp.status_code}"
            if attempt < _RETRY_ATTEMPTS - 1:
                time.sleep(_RETRY_WAIT_SECONDS)
                continue
            detail = _error_detail(resp)
            return _empty(f"HTTP {resp.status_code} after {attempt + 1} attempts: {detail}")

        if resp.status_code != 200:
            return _empty(f"HTTP {resp.status_code}: {resp.text[:200]}")

        try:
            data = resp.json()
        except Exception as e:
            return _empty(f"Could not parse JSON response: {e}")

        if data.get("status") != "ok":
            return _empty(data.get("error") or "Fold service reported failure")

        return _build_result(data)

    return _empty(last_error)


def _error_detail(resp) -> str:
    try:
        return resp.json().get("error", resp.text[:200])
    except Exception:
        return resp.text[:200]


if __name__ == "__main__":
    for seq in ["KLLKLLKLLK", "GIGKFLHSAKKFGKAFVGEIMNS", "GGGGGGGG"]:
        r = get_plddt(seq)
        val = f"{r['mean_plddt']:.1f} ({r['confidence']})" \
              if r['mean_plddt'] else f"FAILED: {r['error']}"
        print(f"{seq:30s}  pLDDT: {val}")
