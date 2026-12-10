"""Rulebook v3.0 -- bands, classification and the gate.

Implements Rule_document-Aminoacid-Properties-v3.docx (sir, 9 Dec 2026).
Every residue-level value comes from aa_tables.py. This module holds the
policy: the bands, the class implications and the two verdicts.

validate_sequence() is the single entry point. It applies the task ranges
(inclusive at both ends), the advisory flags (Rule 10), the aggregation
hotspots (Rule 8) and the descriptors, and returns the answer in the shape
the rest of PepForge expects.

Everything under the "ADDED" banner is PepForge-specific:
legacy keys and fix-hint messages, the single-value fallback bounds, the
old class labels and rulebook_score().
"""

from __future__ import annotations

import math
from typing import Iterable

from .aa_tables import (
    CHARGE,
    CTerm,
    HYDROPHOBIC,
    KD,
    NTerm,
    charge_at_pH,
    hydrophobic_moment,
    hydrophobic_pct,
    linear_moment,
    mean_kd,
    net_charge,
    peptide_mw,
)

# ── Bands. Half-open [lower, upper). upper=None means unbounded. ────────────

Band = tuple[float, float | None, str, str]  # lower, upper, name, implication

LENGTH_BANDS: tuple[Band, ...] = (
    (2,    10,   "very_short",      "cell-cell communication, neuropeptide, minimal inhibitor core"),
    (10,   51,   "core_window",     "antibacterial, antifungal, anticancer, antiparasitic, antiviral, toxic, CPP, immunological, inhibitor"),
    (15,   31,   "signal_peptide",  "signal peptide"),
    (51,   101,  "long",            "metabolic hormone, structural; predominantly non-functional"),
    (101,  None, "protein",         "protein, not a peptide; excluded"),
)

CHARGE_BANDS: tuple[Band, ...] = (
    (-math.inf, 0,    "anionic",            "non-functional or highly specific (6% of AMPs)"),
    (0,         2,    "near_neutral",       "cell-cell communication, metabolic hormone, immunological epitope, inhibitor"),
    (1,         4,    "weak_cationic",      "antiviral, anticancer, immunological, metabolic"),
    (2,         6,    "core_amp",           "antibacterial, antifungal, antiparasitic, toxic"),
    (3,         10,   "strongly_cationic",  "CPP; most CPPs carry > 5 positive residues"),
)

# A4: the sub-40% band is named but carries no implication, because the
# source document states none. Do not add one here.
HYDRO_BANDS: tuple[Band, ...] = (
    (0,   40,   "low_hydrophobic",   ""),
    (40,  50,   "amp_core",          "antibacterial, antifungal, antiviral, anticancer"),
    (50,  101,  "high_hydrophobic",  "toxic, signal-peptide h-region"),
)


def _match(value: float, bands: Iterable[Band]) -> list[tuple[str, str]]:
    """Every band containing value, half-open [lower, upper). Multi-label."""
    return [
        (name, implication)
        for lo, hi, name, implication in bands
        if value >= lo and (hi is None or value < hi)
    ]


def charge_classes(q: float) -> list[str]:
    """Rule 5. Every charge class a value matches. See A1: not a partition."""
    return [n for n, _ in _match(q, CHARGE_BANDS)]


def length_classes(n: int) -> list[str]:
    """Rule 4. Every length class a value matches. See A2: not a partition."""
    return [nm for nm, _ in _match(n, LENGTH_BANDS)]


def hydrophobic_classes(pct: float) -> list[str]:
    """Rule 5. Half-open, so exactly 50.0 is high_hydrophobic. See A3."""
    return [n for n, _ in _match(pct, HYDRO_BANDS)]


# ── Rule 10: advisory composition flags ─────────────────────────────────────
# A threshold, so policy, so it lives here rather than in aa_tables.py.

def composition_flags(seq: str, max_pro_run: int = 3) -> list[str]:
    """Rule 10. Advisory flags, never rejections.

    Both checks were being enforced in the agent's code while this document
    stated neither. Promoted here as advisories rather than gates:

    - Cysteine parity. An odd count means at least one cysteine cannot
      complete an intrachain disulfide. Many characterised AMPs carry a
      single unpaired cysteine, so rejecting on it would exclude genuine
      candidates -- it would reject candidate 5 of the ten reviewed.
    - Proline runs longer than max_pro_run. Same family as Rule 8.

    The agent's activity-specific length and charge bounds are deliberately
    NOT here. They are hand-coded per-class windows, superseded by the
    empirical windows in verdict 2. Two sources for one quantity is how the
    five hydrophobic definitions arose.
    """
    seq = seq.upper()
    flags: list[str] = []
    n_cys = seq.count("C")
    if n_cys % 2:
        flags.append(f"odd cysteine count ({n_cys}): at least one unpaired")
    run_len = 0
    for aa in seq:
        run_len = run_len + 1 if aa == "P" else 0
        if run_len == max_pro_run + 1:
            flags.append(f"run of more than {max_pro_run} consecutive prolines")
            break
    return flags


# ── Rule 8: aggregation screen ──────────────────────────────────────────────

def aggregation_hotspots(seq: str, minlen: int = 5) -> list[tuple[int, int, str]]:
    """Rule 8. Runs of >= minlen consecutive hydrophobic residues, no proline.

    Returns (1-based start, length, residues). Advisory, not a gate: an
    insoluble peptide does not report a real MIC, but this is a heuristic.
    """
    seq = seq.upper()
    runs: list[tuple[int, int, str]] = []
    cur = 0
    for i, aa in enumerate(seq):
        if aa in HYDROPHOBIC:          # P is special, so never in HYDROPHOBIC
            cur += 1
        else:
            if cur >= minlen:
                runs.append((i - cur + 1, cur, seq[i - cur : i]))
            cur = 0
    if cur >= minlen:
        runs.append((len(seq) - cur + 1, cur, seq[len(seq) - cur :]))
    return runs


# ═══════════════════════════════════════════════════════════════════════════
# ADDED (legacy API): everything below this line is PepForge-specific, not
# part of new rulebook. It is the validate_sequence() / rulebook_score()
# surface every caller in this repo imports, plus the single-value fallback
# bounds and the re-exports other modules import by name.
# ═══════════════════════════════════════════════════════════════════════════

VALID_AAS = set(CHARGE)

CHARGE_MAP = CHARGE

KD_HYDRO = KD
HYDROPHOBIC_AAS = HYDROPHOBIC

CHARGE_CLASS_THRESHOLDS = [
    (-99, -3, 'strongly negative'),
    (-3, -1, 'weakly negative'),
    (-1, 1, 'neutral'),
    (1, 3, 'weakly positive'),
    (3, 99, 'strongly positive'),
]

LENGTH_CLASS_THRESHOLDS = [
    (0, 10, 'very short'),
    (10, 20, 'short'),
    (20, 40, 'medium'),
    (40, 80, 'long'),
    (80, 9999, 'very long'),
]


# ADDED (legacy API)
def _charge_class(q: float) -> str:
    for lo, hi, label in CHARGE_CLASS_THRESHOLDS:
        if lo <= q < hi:
            return label
    return 'strongly positive'


# ADDED (legacy API)
def _length_class(length: int) -> str:
    for lo, hi, label in LENGTH_CLASS_THRESHOLDS:
        if lo <= length < hi:
            return label
    return 'very long'


# The three gated criteria, in the order they are reported.
_GATED = ("length", "charge", "hydrophobic_pct")


def validate_sequence(
    seq: str,
    task: dict,
    class_windows: dict[str, tuple[float, float]] | None = None,
    nterm: NTerm = "free",
    cterm: CTerm = "free",
) -> dict:
    """Rulebook v3.0 gate. Callers use this function only.

    Supports range keys (length_min/max, charge_min/max, hydro_min/max) and
    legacy single-value keys (length, charge, hydrophobicity, ref_net_charge,
    ref_hydrophobic_pct). Range keys take priority when present.

    Task ranges are INCLUSIVE at both ends, unlike the class bands above.
    This is deliberate and must not be "fixed" for consistency: a request
    for 30 to 50% hydrophobic means 30 to 50 inclusive, so a peptide at
    exactly 50.0% passes. The half-open convention exists only to close
    gaps in the document's own overlapping bands.

    Two verdicts, never one. spec_compliance asks whether the agent followed
    the task. distributional_conformity asks whether the peptide resembles
    its class; it is "unavailable" until class_windows (the p10-p90 windows
    from 03_windows.csv) is supplied, and never falls back to the fixed
    bands.

    Rule 10 flags (odd cysteine count, long proline runs) and Rule 8
    hotspots are advisory: they never touch `issues`, `valid` or
    rulebook_score().
    """
    issues: list[str] = []
    seq = (seq or "").upper().strip()

    # Rule 1: valid amino acids
    invalid = [c for c in seq if c not in VALID_AAS]
    if invalid:
        issues.append(f"Invalid amino acids: {set(invalid)}")

    seq_clean = ''.join(c for c in seq if c in VALID_AAS)
    n = len(seq_clean)

    q_net = net_charge(seq_clean)                       # Rule 2, int
    hpct = hydrophobic_pct(seq_clean) if n else 0.0     # Rule 3, unrounded
    hydro_pct = round(hpct, 1)                          # for messages only
    hydro_vals = [KD_HYDRO.get(aa, 0) for aa in seq_clean]
    avg_hydro = sum(hydro_vals) / max(n, 1)

    # Descriptors, classes, hotspots, flags. An empty sequence has none.
    descriptors: dict[str, float] = {}
    classes: dict[str, list[str]] = {}
    hotspots: list[tuple[int, int, str]] = []
    flags: list[str] = []
    if n:
        mu, mu_at = hydrophobic_moment(seq_clean)
        mw = peptide_mw(seq_clean)
        descriptors = {
            "length": float(n),
            "charge": float(q_net),
            "charge_pH7.4": round(charge_at_pH(seq_clean, nterm=nterm, cterm=cterm), 3),
            "hydrophobic_pct": round(hpct, 3),
            "gravy": round(mean_kd(seq_clean), 3),
            "uH": round(mu, 4),
            "uH_window_start": float(mu_at) if mu_at else 0.0,
            "uH_linear": round(linear_moment(seq_clean), 4),
            "mw": round(mw, 2) if mw else 0.0,
        }
        classes = {
            "length": length_classes(n),
            "charge": charge_classes(q_net),
            "hydrophobic_pct": hydrophobic_classes(hpct),
        }
        hotspots = aggregation_hotspots(seq_clean)
        flags = composition_flags(seq_clean)

    # The ranges the task asked for. Passed through exactly as given.
    task_spec: dict[str, tuple[float, float]] = {}
    if 'length_min' in task and 'length_max' in task:
        task_spec['length'] = (float(task['length_min']), float(task['length_max']))
    if 'charge_min' in task and 'charge_max' in task:
        task_spec['charge'] = (float(task['charge_min']), float(task['charge_max']))
    if 'hydro_min' in task and 'hydro_max' in task:
        task_spec['hydrophobic_pct'] = (float(task['hydro_min']), float(task['hydro_max']))

    # The values compared. 3-decimal precision, so 50.01% fails a 50% bound.
    values = {
        "length": float(n),
        "charge": float(q_net),
        "hydrophobic_pct": round(hpct, 3),
    }

    criteria: list[dict] = []
    spec_results: list[bool] = []
    dist_results: list[bool] = []
    for key in _GATED:
        value = values[key]

        win = task_spec.get(key)
        if win:
            ok = win[0] <= value <= win[1]          # inclusive, see docstring
            spec_results.append(ok)
            criteria.append({"name": key, "value": value, "window": win,
                             "window_source": "task",
                             "verdict": "pass" if ok else "fail", "note": ""})
        else:
            criteria.append({"name": key, "value": value, "window": None,
                             "window_source": "none", "verdict": "unavailable",
                             "note": "no task range given"})

        cwin = (class_windows or {}).get(key)
        if cwin:
            ok = cwin[0] <= value <= cwin[1]        # inclusive: empirical percentiles
            dist_results.append(ok)
            criteria.append({"name": f"{key}@class", "value": value, "window": cwin,
                             "window_source": "class_distribution",
                             "verdict": "pass" if ok else "fail", "note": ""})
        else:
            criteria.append({"name": f"{key}@class", "value": value, "window": None,
                             "window_source": "none", "verdict": "unavailable",
                             "note": "03_windows.csv not wired in"})

    spec_compliance = (
        "pass" if spec_results and all(spec_results)
        else "fail" if spec_results else "unavailable"
    )
    distributional_conformity = (
        "pass" if dist_results and all(dist_results)
        else "fail" if dist_results else "unavailable"
    )

    def _failed(name: str) -> bool:
        return any(c["name"] == name and c["window_source"] == "task"
                   and c["verdict"] == "fail" for c in criteria)

    # Rule 2: length check.
    if 'length' in task_spec:
        len_lo = int(task['length_min'])
        len_hi = int(task['length_max'])
        if _failed('length'):
            issues.append(f"Length {n} outside range {len_lo}–{len_hi}")
    elif task.get('length') is not None:
        # legacy single-value fallback, not in rule document, pending sir's decision
        target_len = task['length']
        if abs(n - target_len) > 2:
            issues.append(f"Length {n} is outside tolerance (target {target_len} ± 2)")

    # Rule 3: net charge check.
    if 'charge' in task_spec:
        c_lo = float(task['charge_min'])
        c_hi = float(task['charge_max'])
        if _failed('charge'):
            if q_net < c_lo:
                issues.append(
                    f"Net charge {q_net:+.0f} too low "
                    f"(target {c_lo:+.0f} to {c_hi:+.0f}): add K or R residues."
                )
            else:
                issues.append(
                    f"Net charge {q_net:+.0f} too high "
                    f"(target {c_lo:+.0f} to {c_hi:+.0f}): add D/E or replace K/R."
                )
    else:
        # legacy single-value fallback, not in rule document, pending sir's decision
        target_charge = task.get('charge') if 'charge' in task else task.get('ref_net_charge')
        if target_charge is not None:
            target_charge = float(target_charge)
            if abs(q_net - target_charge) >= 2:
                diff = int(q_net - target_charge)
                if diff > 0:
                    issues.append(
                        f"Net charge {q_net:+.0f} too high "
                        f"(target {target_charge:+.0f} ± 1): "
                        f"replace {diff} K/R with neutral AA or add D/E."
                    )
                else:
                    issues.append(
                        f"Net charge {q_net:+.0f} too low "
                        f"(target {target_charge:+.0f} ± 1): "
                        f"replace {abs(diff)} neutral AA with K or R."
                    )

    # Rule 4: hydrophobicity check.
    if 'hydrophobic_pct' in task_spec:
        h_lo = float(task['hydro_min'])
        h_hi = float(task['hydro_max'])
        if _failed('hydrophobic_pct'):
            direction = ('add L/I/V/F/W/M/A' if hpct < h_lo
                         else 'replace L/I/V/F/W with S/T/N/Q/G')
            issues.append(
                f"Hydrophobicity {hydro_pct:.1f}% outside range "
                f"{h_lo:.0f}%–{h_hi:.0f}%: {direction}."
            )
    elif task.get('ref_hydrophobic_pct') is not None:
        # legacy single-value fallback, not in rule document, pending sir's decision
        target_hydro_pct = float(task['ref_hydrophobic_pct'])
        if abs(hydro_pct - target_hydro_pct) > 15:
            issues.append(
                f"Hydrophobicity {hydro_pct:.1f}% outside target "
                f"{target_hydro_pct:.1f}% ± 15%: "
                f"{'add L/I/V/F/W/M/A' if hydro_pct < target_hydro_pct else 'replace L/I/V/F/W with S/T/N/Q/G'}."
            )
    else:
        # legacy single-value fallback (GRAVY-based, branch 4c), not in rule
        # document, pending sir's decision
        target_hydro = task.get('hydrophobicity')
        if target_hydro is not None:
            if abs(avg_hydro - target_hydro) > 0.5:
                issues.append(
                    f"Avg hydrophobicity {avg_hydro:.3f} is outside tolerance "
                    f"(target {target_hydro:.3f} ± 0.5)"
                )

    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'flags': flags,
        'net_charge': q_net,
        'hydrophobicity': round(avg_hydro, 3),
        'hydro_percent': round(hydro_pct, 1),
        'length': n,
        'charge_class': _charge_class(q_net),
        'length_class': _length_class(n),
        # Rulebook v3.0 fields (sir's verdicts and descriptors)
        'spec_compliance': spec_compliance,
        'distributional_conformity': distributional_conformity,
        'descriptors': descriptors,
        'classes': classes,
        'hotspots': hotspots,
        'criteria': criteria,
    }


# ADDED (legacy API)
def rulebook_score(validation: dict) -> float:
    """
    Convert rulebook validation result to a 0-1 fitness score.
    Each issue deducts 0.2 from 1.0 (floor at 0.0).
    """
    n_issues = len(validation.get('issues', []))
    return round(max(0.0, 1.0 - n_issues * 0.2), 4)
