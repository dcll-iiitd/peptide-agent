"""Rulebook v3.0 -- bands, classification and the gate.

Implements Rule_document-Aminoacid-Properties-v3.docx. Replaces
backend/rulebook.py.

This module defines NO tables. Every residue-level value and every
per-sequence quantity comes from aa_tables.py. What lives here is policy:
the bands, the class implications, and the two verdicts. That split is
deliberate -- the old module mixed the two, and its private hydrophobic set
(AVILMFYW, which wrongly counted tyrosine) was one of five in the
repository.

Three things changed that alter behaviour, not just style:

  1. Tables come from aa_tables.py. The old set counted tyrosine.
  2. Bands are half-open [lower, upper), so exactly 50.0% hydrophobic is
     high_hydrophobic, not amp_core. Four of ten reviewed candidates sit on
     exactly 50.0.
  3. check() returns two independent verdicts and the full value set, not a
     single boolean. The old flag returned PASS on all ten reviewed
     candidates while one sat outside the AMP hydrophobic band.

Charge and length bands are multi-label by design: the source document's
bands overlap, and they are overlapping evidence rather than a partition.
See Rulebook v3.0, Part 2, A1 and A2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal

from .aa_tables import (
    CTerm,
    HYDROPHOBIC,
    NTerm,
    charge_at_pH,
    hydrophobic_moment,
    hydrophobic_pct,
    is_valid,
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


# ── Rule 8: aggregation screen ──────────────────────────────────────────────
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


# ── The gate ────────────────────────────────────────────────────────────────

Verdict = Literal["pass", "fail", "unavailable"]


@dataclass
class CriterionResult:
    """One criterion's value, the window it was tested against, and why."""

    name: str
    value: float
    window: tuple[float, float] | None
    window_source: str                 # "task" | "class_distribution" | "none"
    verdict: Verdict
    note: str = ""


@dataclass
class RulebookResult:
    sequence: str
    valid: bool
    termini: tuple[str, str] = ("free", "free")
    descriptors: dict[str, float] = field(default_factory=dict)
    classes: dict[str, list[str]] = field(default_factory=dict)
    spec_compliance: Verdict = "unavailable"
    distributional_conformity: Verdict = "unavailable"
    criteria: list[CriterionResult] = field(default_factory=list)
    hotspots: list[tuple[int, int, str]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"{self.sequence}  (len {len(self.sequence)})",
            f"  termini                   N:{self.termini[0]} / C:{self.termini[1]}",
            f"  spec compliance           {self.spec_compliance}",
            f"  distributional conformity {self.distributional_conformity}",
        ]
        for c in self.criteria:
            win = f"[{c.window[0]}, {c.window[1]})" if c.window else "-"
            lines.append(
                f"    {c.name:<22} {c.value:>8.3f}  vs {win:<14} "
                f"({c.window_source})  {c.verdict}"
                + (f"  {c.note}" if c.note else "")
            )
        if self.hotspots:
            lines.append("  aggregation: " + "; ".join(
                f"pos{p} len{l} {t}" for p, l, t in self.hotspots))
        for f in self.flags:
            lines.append(f"  flag: {f}")
        return "\n".join(lines)


GATED = ("length", "charge", "hydrophobic_pct")


def check(
    seq: str,
    task_spec: dict[str, tuple[float, float]] | None = None,
    class_windows: dict[str, tuple[float, float]] | None = None,
    nterm: NTerm = "free",
    cterm: CTerm = "free",
) -> RulebookResult:
    """Rulebook v3.0 gate. Two verdicts, never one.

    task_spec: the ranges the generation task requested, e.g.
        {"length": (10, 50), "charge": (2, 5), "hydrophobic_pct": (30, 50)}

        INCLUSIVE AT BOTH ENDS, unlike the bands above. This is deliberate
        and must not be "fixed" for consistency. A request for 30 to 50%
        hydrophobic means 30 to 50 inclusive, as it would anywhere else.
        The half-open convention exists to close a gap in this document's
        own overlapping bands; applying it to a request would reject a
        peptide at exactly 50.0% that the task asked for. Three of the ten
        reviewed candidates sit there.

        Verdict 1 asks whether the agent followed instructions. Verdict 2
        asks whether the peptide resembles its class. Making the first
        half-open to match the second hides the informative case: a peptide
        that met the request exactly while sitting at the edge of the
        high-hydrophobic band.

    class_windows: the p10-p90 window for this peptide's activity class,
        loaded from 03_windows.csv. Inclusive at both ends: these are
        empirical percentiles, not the document's bands.

    Either may be None. A criterion with no window returns "unavailable"
    rather than silently falling back to the fixed bands -- that fallback is
    what made the old single flag meaningless.
    """
    seq = (seq or "").upper()
    res = RulebookResult(sequence=seq, valid=is_valid(seq))
    if not res.valid:
        return res

    q_net = net_charge(seq)
    hpct = hydrophobic_pct(seq)
    mu, mu_at = hydrophobic_moment(seq)
    mw = peptide_mw(seq)

    res.termini = (nterm, cterm)
    res.descriptors = {
        "length": float(len(seq)),
        "charge": float(q_net),
        "charge_pH7.4": round(charge_at_pH(seq, nterm=nterm, cterm=cterm), 3),
        "hydrophobic_pct": round(hpct, 3),
        "gravy": round(mean_kd(seq), 3),
        "uH": round(mu, 4),
        "uH_window_start": float(mu_at) if mu_at else 0.0,
        "uH_linear": round(linear_moment(seq), 4),
        "mw": round(mw, 2) if mw else 0.0,
    }

    res.classes = {
        "length": length_classes(len(seq)),
        "charge": charge_classes(q_net),
        "hydrophobic_pct": hydrophobic_classes(hpct),
    }

    res.hotspots = aggregation_hotspots(seq)
    res.flags = composition_flags(seq)

    spec_results, dist_results = [], []
    for key in GATED:
        value = res.descriptors[key]

        win = (task_spec or {}).get(key)
        if win:
            ok = win[0] <= value <= win[1]      # inclusive: see docstring
            spec_results.append(ok)
            res.criteria.append(
                CriterionResult(key, value, win, "task", "pass" if ok else "fail"))
        else:
            res.criteria.append(
                CriterionResult(key, value, None, "none", "unavailable",
                                "no task range given"))

        cwin = (class_windows or {}).get(key)
        if cwin:
            ok = cwin[0] <= value <= cwin[1]    # inclusive: empirical percentiles
            dist_results.append(ok)
            res.criteria.append(
                CriterionResult(f"{key}@class", value, cwin, "class_distribution",
                                "pass" if ok else "fail"))
        else:
            res.criteria.append(
                CriterionResult(f"{key}@class", value, None, "none", "unavailable",
                                "03_windows.csv not wired in"))

    res.spec_compliance = (
        "pass" if spec_results and all(spec_results)
        else "fail" if spec_results else "unavailable"
    )
    res.distributional_conformity = (
        "pass" if dist_results and all(dist_results)
        else "fail" if dist_results else "unavailable"
    )
    return res


if __name__ == "__main__":
    TEN = [
        "KSGKANLLYCNQFGGLLVSWNQTVNLCAVP",
        "KCPWWNLSCHLGNAGKICTYSHKCTAGNLL",
        "KFSHGTFVGEIMNSKLLKAF",
        "GSSFFFRKLKLLMKMNSAEAKYGAFV",
        "QYCMHMKVYIIGGGLMPHSNLKPTMNSAAAA",
        "GILLLNQPFWPFVLLPNQHQRVSQVAVGKGGGFSAPPVRLRHSAQ",
        "GSGKGAFVGKIMNSKLLKAFVGGAFVGEIM",
        "LCYSTAKSYGSCTVMGINHR",
        "THSNKGAFVGEIMNSKLLKAFVGGAFVGEIMNSKLLKAFV",
        "YYGNGVTCGKHSCSVDWGKAGAFVGEIMNSKLLKAFVGGAFVGEIMNSKL",
    ]
    SPEC = {"length": (10, 50), "charge": (2, 5), "hydrophobic_pct": (30, 50)}

    print("Rulebook v3.0 -- ten reviewed candidates, task band 30-50% hydrophobic\n")
    for i, s in enumerate(TEN, 1):
        r = check(s, task_spec=SPEC)
        d = r.descriptors
        print(
            f"{i:>2}  len {int(d['length']):>2}  "
            f"q {int(d['charge']):+d} (pH7.4 {d['charge_pH7.4']:+.2f})  "
            f"hyd {d['hydrophobic_pct']:>5.1f}%  "
            f"GRAVY {d['gravy']:+.3f}  uH {d['uH']:.3f}  "
            f"spec={r.spec_compliance}  dist={r.distributional_conformity}"
        )
        print(f"      classes: charge={','.join(r.classes['charge']) or '-'}  "
              f"hyd={','.join(r.classes['hydrophobic_pct'])}")
        if r.hotspots:
            print("      aggregation: " + "; ".join(
                f"pos{p} len{l} {t}" for p, l, t in r.hotspots))
        for f in r.flags:
            print(f"      flag: {f}")
