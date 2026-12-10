"""
Component 2: actionable diagnostic rule checker.

Replaces the pass/fail-only backend/rulebook.py check (still used elsewhere,
untouched) with violations carrying exact positions and fix hints, so
edit_node can target specific residues instead of "charge too high".

See .claude/plan/week2.md Task 1 for the spec.

Rulebook v3.0 Step D2b (9 Dec 2026, .claude/rulebook_v3.md version 3,
design decision 6 -- supersedes Step D2/7 Dec): task ranges are INCLUSIVE
at both ends again (sir's 9 Dec correction), so _check_hydrophobicity's
half-open `<` comparison and `>=` branch split from Step D2 are reverted
back to `<=`/`>`. Poly-proline and cysteine parity are no longer
violations -- they are advisory flags (Rule 10), computed by the same
backend.rulebook.composition_flags() the legacy gate uses, so the two
gates report identical flag text. _check_activity_specific is deleted
outright (old Rule 7), along with its ACTIVITY_CONSTRAINTS import.

Step D5: backend/rulebook_updated_v3.py no longer exists as a separate
module -- it was merged into backend/rulebook.py, which is now the
single rulebook file. composition_flags is imported from there.

Step D6: backend/rulebook.py's separate check()/RulebookResult/
CriterionResult are also gone -- that logic is folded directly into
validate_sequence(), which is the only validation function there now.
"""

import os
import sys

# Allow `python harness/diagnostic.py` to find the `harness` package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rulebook import composition_flags
from harness.descriptor import _HYDROPHOBIC, _NEGATIVE, _POSITIVE, calculate_descriptors
from harness.state import DiagnosticResult

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

# Rulebook v3.0 Step D2 (design decision 6): hint text that lists
# hydrophobic letters must come from aa_tables.HYDROPHOBIC (via
# harness.descriptor._HYDROPHOBIC), not be hand-written. Previously this
# module wrote "L/I/V/A" (too-high direction) and "L/I/V/F/W/M" (too-low
# direction) -- two different, both incomplete, subsets of the old
# AILMFWVC set. Both directions now list the same full set.
_HYDRO_LETTERS = "/".join(sorted(_HYDROPHOBIC))


def _positions(sequence: str, aa_set: set) -> list:
    """1-indexed positions of residues in aa_set."""
    return [i + 1 for i, c in enumerate(sequence) if c in aa_set]


def _check_valid_aa(sequence: str) -> dict | None:
    positions = [i + 1 for i, c in enumerate(sequence) if c not in VALID_AA]
    if not positions:
        return None
    invalid_chars = [sequence[p - 1] for p in positions]
    return {
        "rule": "valid_aa",
        "current": invalid_chars,
        "target": "all chars in ACDEFGHIKLMNPQRSTVWY",
        "excess": len(positions),
        "fix": "replace invalid chars with nearest valid AA",
        "positions": positions,
    }


def _check_length(descriptors, task: dict) -> dict | None:
    length_min = task.get("length_min")
    length_max = task.get("length_max")
    if length_min is None or length_max is None:
        return None
    length = descriptors.length
    if length_min <= length <= length_max:
        return None

    target_mid = (length_min + length_max) // 2
    excess = length - target_mid
    if length < length_min:
        fix = f"add {length_min - length} residues"
    else:
        fix = f"remove {length - length_max} residues from end"

    return {
        "rule": "length",
        "current": length,
        "target": f"{length_min}-{length_max}",
        "excess": excess,
        "fix": fix,
        "positions": [],
    }


def _check_net_charge(sequence: str, descriptors, task: dict) -> dict | None:
    charge_min = task.get("charge_min")
    charge_max = task.get("charge_max")
    if charge_min is None or charge_max is None:
        return None
    charge = descriptors.net_charge
    if charge_min <= charge <= charge_max:
        return None

    if charge > charge_max:
        nearest_bound = charge_max
        excess = charge - nearest_bound
        positions = _positions(sequence, _POSITIVE)
        fix = f"replace {excess} K/R with Q/N"
    else:
        nearest_bound = charge_min
        excess = charge - nearest_bound
        positions = _positions(sequence, _NEGATIVE)
        fix = f"add {abs(excess)} K/R"

    return {
        "rule": "net_charge",
        "current": charge,
        "target": f"{charge_min:+d} to {charge_max:+d}",
        "excess": excess,
        "fix": fix,
        "positions": positions,
    }


def _check_hydrophobicity(sequence: str, descriptors, task: dict) -> dict | None:
    hydro_min = task.get("hydro_min")
    hydro_max = task.get("hydro_max")
    if hydro_min is None or hydro_max is None:
        return None
    # Rulebook v3.0 Step E finding 1: compare against hydro_pct_precise
    # (3dp), the same precision backend.rulebook.validate_sequence() uses
    # (its 'descriptors' key) -- not descriptors.hydro_pct (1dp, display
    # only). A sequence at 50.01% displays as 50.0% but must still fail a
    # <=50 bound, matching the legacy gate. Do not compare raw, unrounded
    # floats either: validate_sequence() itself rounds to 3dp before
    # comparing, so matching its exact value (not just "more precise than
    # 1dp") is what guarantees parity.
    hydro_pct = descriptors.hydro_pct_precise
    # Rulebook v3.0 Step D2b (design decision 1): inclusive at both ends,
    # same as length and charge -- sir's 9 Dec correction restores this
    # after Step D2's half-open version. Exactly hydro_max passes again.
    if hydro_min <= hydro_pct <= hydro_max:
        return None

    if hydro_pct > hydro_max:
        nearest_bound = hydro_max
        excess = round(hydro_pct - nearest_bound, 1)
        positions = _positions(sequence, _HYDROPHOBIC)
        n = max(1, round(abs(excess) / 100.0 * max(descriptors.length, 1)))
        fix = f"replace {n} {_HYDRO_LETTERS} with S/T/N/Q"
    else:
        nearest_bound = hydro_min
        excess = round(hydro_pct - nearest_bound, 1)
        positions = [i + 1 for i, c in enumerate(sequence) if c not in _HYDROPHOBIC]
        n = max(1, round(abs(excess) / 100.0 * max(descriptors.length, 1)))
        fix = f"replace {n} S/T/N/Q with {_HYDRO_LETTERS}"

    return {
        "rule": "hydrophobicity",
        "current": hydro_pct,
        "target": f"{hydro_min}% to {hydro_max}%",
        "excess": excess,
        "fix": fix,
        "positions": positions,
    }


def check_sequence(sequence: str, task: dict) -> DiagnosticResult:
    """Run all diagnostic rules against a sequence and return a DiagnosticResult
    with actionable violations (position + fix hint), not just pass/fail.
    """
    seq = sequence.upper().strip()
    descriptors = calculate_descriptors(seq)

    violations = []
    flags: list[str] = []

    invalid_aa_violation = _check_valid_aa(seq)
    if invalid_aa_violation:
        violations.append(invalid_aa_violation)

    # Range checks are only meaningful on a sequence made entirely of valid
    # AA chars — calculate_descriptors() silently skips invalid chars in its
    # charge/hydro sums, so range violations on top of an invalid_aa
    # violation would describe stats computed while ignoring the bad chars.
    if not invalid_aa_violation:
        for check in (
            _check_length(descriptors, task),
            _check_net_charge(seq, descriptors, task),
            _check_hydrophobicity(seq, descriptors, task),
        ):
            if check:
                violations.append(check)
        # Rulebook v3.0 Step D2b (design decisions 1, 3, 6): odd cysteine
        # count and long proline runs are advisory, never violations --
        # computed by the same backend.rulebook.composition_flags() the
        # legacy gate (also in backend/rulebook.py) calls, so flag text matches
        # between the two gates exactly. Old Rule 7 (activity-specific
        # length/charge bounds, _check_activity_specific) is deleted
        # outright, not demoted to a flag -- same as the legacy gate.
        flags = composition_flags(seq)

    n_violations = len(violations)
    return DiagnosticResult(
        passed=n_violations == 0,
        violations=violations,
        fitness=max(0.0, round(1.0 - 0.2 * n_violations, 2)),
        n_violations=n_violations,
        flags=flags,
    )


if __name__ == "__main__":
    task = {
        "length_min": 10,
        "length_max": 50,
        "charge_min": 2,
        "charge_max": 5,
        "hydro_min": 30.0,
        "hydro_max": 50.0,
        "activities": ["anti-bacterial"],
    }
    result = check_sequence("KKKKKKKKKKLLLLLLLLLLL", task)
    print(f"passed: {result.passed}")
    print(f"n_violations: {result.n_violations}")
    print(f"fitness: {result.fitness}")
    for v in result.violations:
        print(f"  - {v}")
