"""
Single source of truth for amino acid properties.

Transcribed from Rule_document-Aminoacid-Properties-v3.docx (Rulebook v3.0).
Every module that needs a charge, a pKa, a hydrophobicity value or a
property class imports from here. Do not redefine these tables anywhere
else. If this file and the rule document disagree, the document wins and
this file is wrong.

Before this module existed the repository held five different hydrophobic
sets, two of which ran in the same request:

    harness/descriptor.py      AILMFWVC   shown in the interface
    backend/rulebook.py        AVILMFYW   used for the pass/fail decision
    backend/peptide_bleu.py    AVILMFYW   used by property_distribution
    backend/prompt_builder.py  LIVFWMAYC  shown to the model as a hint
    EvoPeptBench core.py       AFILMVW    correct

Only the last matched the rule document. Replacing those five with imports
from this module changed the rulebook verdict for 2 of 10 reviewed
candidates, so this is a behavioural change, not a tidy-up.

WHAT BELONGS HERE: per-residue tables, and functions that compute a number
from a sequence using those tables. WHAT DOES NOT: bands, thresholds and
pass/fail decisions. Those are policy and live in rulebook.py.
"""

from __future__ import annotations

import math
from typing import Literal

# ── Alphabet ────────────────────────────────────────────────────────────────

VALID_AA: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")


# ── Property class (rule document, Property class column) ───────────────────

PROPERTY_CLASS: dict[str, str] = {
    "A": "hydrophobic",      "C": "special",          "D": "negative",
    "E": "negative",         "F": "hydrophobic",      "G": "special",
    "H": "positive",         "I": "hydrophobic",      "K": "positive",
    "L": "hydrophobic",      "M": "hydrophobic",      "N": "polar_uncharged",
    "P": "special",          "Q": "polar_uncharged",  "R": "positive",
    "S": "polar_uncharged",  "T": "polar_uncharged",  "V": "hydrophobic",
    "W": "hydrophobic",      "Y": "polar_aromatic",
}

# Derived, never hand-written. Cysteine is special, tyrosine is polar
# aromatic, tryptophan ("Hydrophobic/Aromatic" in the table) is hydrophobic.
HYDROPHOBIC: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "hydrophobic"
)
POLAR_UNCHARGED: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "polar_uncharged"
)
POSITIVE: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "positive"
)
NEGATIVE: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "negative"
)
SPECIAL: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "special"
)
POLAR_AROMATIC: frozenset[str] = frozenset(
    aa for aa, cls in PROPERTY_CLASS.items() if cls == "polar_aromatic"
)

# Aromatic cuts across the property classes rather than being one of them,
# so it is listed explicitly rather than derived.
AROMATIC: frozenset[str] = frozenset("FWY")


# ── Functional group (rule document, Functional group column) ───────────────
# Descriptive only. Nothing computes with it; it is here so that this file
# is a complete transcription of the table rather than a partial one.

FUNCTIONAL_GROUP: dict[str, str] = {
    "A": "methyl",            "C": "thiol",             "D": "carboxylate",
    "E": "carboxylate",       "F": "phenyl",            "G": "H (no side chain)",
    "H": "imidazole",         "I": "branched alkyl",    "K": "epsilon-amino",
    "L": "branched alkyl",    "M": "thioether",         "N": "amide",
    "P": "cyclic (N-locked)", "Q": "amide",             "R": "guanidinium",
    "S": "hydroxyl",          "T": "hydroxyl",          "V": "isopropyl",
    "W": "indole",            "Y": "phenol",
}


# ── Charge at pH 7 (rule document, Charge column) ───────────────────────────
# Histidine is uncharged at pH 7 (pKa 6.0). For pH 7.4 see charge_at_pH().

CHARGE: dict[str, int] = {
    "A": 0, "C": 0, "D": -1, "E": -1, "F": 0,
    "G": 0, "H": 0, "I": 0,  "K": +1, "L": 0,
    "M": 0, "N": 0, "P": 0,  "Q": 0,  "R": +1,
    "S": 0, "T": 0, "V": 0,  "W": 0,  "Y": 0,
}


# ── Side-chain pKa (rule document, pKa side chain column) ───────────────────
# Split by ionisation direction, which is chemistry and not property class:
# cysteine and tyrosine are acidic but their classes are special and polar
# aromatic. Only these seven residues ionise; the rest have no pKa.

PKA_BASIC: dict[str, float] = {"H": 6.00, "K": 10.53, "R": 12.48}
PKA_ACIDIC: dict[str, float] = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07}
PKA_SIDE_CHAIN: dict[str, float] = {**PKA_BASIC, **PKA_ACIDIC}

# Terminal pKa. NOT from the rule document, and the source of these two
# numbers is UNVERIFIED. They were previously attributed to Bjellqvist, which
# cannot be correct: Bjellqvist terminal pKa values are residue-dependent, so
# that set gives a table of terminal values, not a single pair. EMBOSS iep is
# the likely source but has not been confirmed. Flagged as an open item in
# Rulebook v3.0, Rule 6. Trace the source before publication; do not cite a
# set for these values until then.
#
# Effect of the uncertainty is small: at pH 7.4 both terminals are far enough
# from their pKa that a plausible alternative pair shifts net charge by well
# under 0.1. The citation is the problem, not the arithmetic.
PKA_NTERM: float = 8.6
PKA_CTERM: float = 3.6


# ── Kyte-Doolittle hydrophobicity (rule document) ───────────────────────────

KD: dict[str, float] = {
    "A": 1.8,  "C": 2.5,  "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5,  "K": -3.9, "L": 3.8,
    "M": 1.9,  "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2,  "W": -0.9, "Y": -1.3,
}


# ── Eisenberg consensus hydrophobicity ──────────────────────────────────────
# NOT from the rule document. Added in v3.0 for Rule 7, the hydrophobic
# moment. A different scale from Kyte-Doolittle: the two are not
# interchangeable and neither may be substituted for the other. It lives
# here rather than in rulebook.py so that nobody retypes it elsewhere.

EISENBERG: dict[str, float] = {
    "A": 0.62,  "C": 0.29,  "D": -0.90, "E": -0.74, "F": 1.19,
    "G": 0.48,  "H": -0.40, "I": 1.38,  "K": -1.50, "L": 1.06,
    "M": 0.64,  "N": -0.78, "P": 0.12,  "Q": -0.85, "R": -2.53,
    "S": -0.18, "T": -0.05, "V": 1.08,  "W": 0.81,  "Y": 0.26,
}


# ── Molecular weight (rule document, Da) ────────────────────────────────────

MW: dict[str, float] = {
    "A": 89.1,  "C": 121.2, "D": 133.1, "E": 147.1, "F": 165.2,
    "G": 75.0,  "H": 155.2, "I": 131.2, "K": 146.2, "L": 131.2,
    "M": 149.2, "N": 132.1, "P": 115.1, "Q": 146.2, "R": 174.2,
    "S": 105.1, "T": 119.1, "V": 117.1, "W": 204.2, "Y": 181.2,
}

WATER: float = 18.02   # lost per peptide bond


# ── Terminal state (Rulebook v3.0, Rule 6) ──────────────────────────────────

NTerm = Literal["free", "acetylated"]
CTerm = Literal["free", "amidated"]


# ── Derived quantities ──────────────────────────────────────────────────────

def is_valid(seq: str) -> bool:
    """Rule 1. True if seq is non-empty and every character is canonical."""
    return bool(seq) and all(aa in VALID_AA for aa in seq.upper())


def net_charge(seq: str) -> int:
    """Rule 2. Q_net = sum of per-residue charge at pH 7.

    Histidine counts as uncharged here. That is correct at pH 7 and
    optimistic at physiological pH; see charge_at_pH().
    """
    return sum(CHARGE.get(aa, 0) for aa in seq.upper())


def charge_at_pH(
    seq: str,
    pH: float = 7.4,
    nterm: NTerm = "free",
    cterm: CTerm = "free",
) -> float:
    """Rule 6. Q_7.4 by Henderson-Hasselbalch over side chains and termini.

    Terminal state is a parameter, not an assumption, and matters more than
    the pKa values do. For a free peptide the termini nearly cancel at
    pH 7.4 (+0.94 and -1.00, net -0.06), which is why they look safe to
    ignore. Amidate the C-terminus and that -1.00 disappears, moving net
    charge by a full unit on a scale where peptides sit at +2 to +5.
    C-terminal amidation occurs in roughly a third of amphibian AMPs.

    Defaults are free at both ends. Any sequence whose terminal state is
    unknown is computed as free, and that assumption must be stated
    wherever the figure is reported.
    """
    seq = seq.upper()
    q = 0.0
    if nterm == "free":
        q += 1.0 / (1.0 + 10 ** (pH - PKA_NTERM))
    elif nterm != "acetylated":
        raise ValueError(f"nterm must be 'free' or 'acetylated', got {nterm!r}")
    if cterm == "free":
        q -= 1.0 / (1.0 + 10 ** (PKA_CTERM - pH))
    elif cterm != "amidated":
        raise ValueError(f"cterm must be 'free' or 'amidated', got {cterm!r}")
    for aa in seq:
        if aa in PKA_BASIC:
            q += 1.0 / (1.0 + 10 ** (pH - PKA_BASIC[aa]))
        if aa in PKA_ACIDIC:
            q -= 1.0 / (1.0 + 10 ** (PKA_ACIDIC[aa] - pH))
    return q


def mean_kd(seq: str) -> float:
    """Rule 3, H_peptide. Mean Kyte-Doolittle score, the GRAVY value.

    A signed real roughly in [-4.5, 4.5]. The rule document gives no
    pass/fail band for this quantity. Do not compare it against the
    40-50% band, which belongs to hydrophobic_pct().
    """
    seq = seq.upper()
    return sum(KD.get(aa, 0.0) for aa in seq) / len(seq) if seq else 0.0


def hydrophobic_pct(seq: str) -> float:
    """Rule 3, Hydrophobic %. Percentage of residues in the hydrophobic class.

    This is the quantity the [40, 50) AMP core and [50, 100] high-hydrophobic
    bands apply to. Not the same as mean_kd().
    """
    seq = seq.upper()
    return 100.0 * sum(1 for aa in seq if aa in HYDROPHOBIC) / len(seq) if seq else 0.0


def hydrophobic_moment(
    seq: str, window: int = 11, delta_deg: float = 100.0
) -> tuple[float, int | None]:
    """Rule 7. Max Eisenberg <uH> over sliding windows, and its 1-based start.

    delta_deg = 100 is the alpha-helical periodicity. Pass delta_deg = 0 for
    the non-periodic control, which scored AUC 0.56 against 0.89-0.92 for
    the periodic form. That contrast is the evidence that facial
    segregation, not hydrophobic content, carries the signal.

    No threshold is given anywhere: report the value, do not gate on it
    until one is derived from this project's own per-class distributions.
    """
    seq = seq.upper()
    if not seq:
        return 0.0, None
    d = math.radians(delta_deg)
    w = min(window, len(seq))
    best, best_at = 0.0, None
    for i in range(len(seq) - w + 1):
        sub = seq[i : i + w]
        sx = sum(EISENBERG[a] * math.cos(d * j) for j, a in enumerate(sub))
        sy = sum(EISENBERG[a] * math.sin(d * j) for j, a in enumerate(sub))
        mu = math.hypot(sx, sy) / w
        if mu > best:
            best, best_at = mu, i + 1
    return best, best_at


def linear_moment(seq: str) -> float:
    """The delta = 0 control for Rule 7. Report alongside <uH>, never instead."""
    seq = seq.upper()
    return abs(sum(EISENBERG[a] for a in seq)) / len(seq) if seq else 0.0


def aromatic_pct(seq: str) -> float:
    """Percentage of F, W or Y residues."""
    seq = seq.upper()
    return 100.0 * sum(1 for aa in seq if aa in AROMATIC) / len(seq) if seq else 0.0


def residue_mass_sum(seq: str) -> float:
    """Sum of residue molecular weights, water NOT subtracted.

    Rarely what you want. Use peptide_mw() for the mass of an actual peptide.
    """
    return sum(MW.get(aa, 0.0) for aa in seq.upper())


def peptide_mw(seq: str) -> float | None:
    """Molecular weight of the peptide: residue sum minus water per bond.

    Returns None for a non-canonical sequence rather than a wrong number,
    because the caller usually needs to know it could not be computed --
    a ug/mL to uM conversion with a guessed mass is silently wrong.
    """
    seq = (seq or "").upper()
    if not is_valid(seq):
        return None
    return residue_mass_sum(seq) - WATER * (len(seq) - 1)


def class_profile(seq: str) -> dict[str, float]:
    """Fraction of residues in each property class. Sums to 1.0."""
    seq = seq.upper()
    n = len(seq) or 1
    out = {c: 0.0 for c in set(PROPERTY_CLASS.values())}
    for aa in seq:
        cls = PROPERTY_CLASS.get(aa)
        if cls:
            out[cls] += 1.0 / n
    return out


# ── Consistency checks ──────────────────────────────────────────────────────
# These run at import. If a table is edited inconsistently the module fails
# loudly rather than silently changing every score downstream.

assert set(PROPERTY_CLASS) == VALID_AA, "PROPERTY_CLASS must cover the alphabet exactly"
assert set(FUNCTIONAL_GROUP) == VALID_AA, "FUNCTIONAL_GROUP must cover the alphabet"
assert set(CHARGE) == VALID_AA, "CHARGE must cover the alphabet exactly"
assert set(KD) == VALID_AA, "KD must cover the alphabet exactly"
assert set(EISENBERG) == VALID_AA, "EISENBERG must cover the alphabet exactly"
assert set(MW) == VALID_AA, "MW must cover the alphabet exactly"

assert HYDROPHOBIC == frozenset("AFILMVW"), (
    f"HYDROPHOBIC is {''.join(sorted(HYDROPHOBIC))}, expected AFILMVW per the "
    "rule document: cysteine is special, tyrosine is polar aromatic"
)
assert POSITIVE == frozenset("HKR")
assert NEGATIVE == frozenset("DE")
assert SPECIAL == frozenset("CGP")
assert POLAR_AROMATIC == frozenset("Y")
assert sum(abs(v) for v in CHARGE.values()) == 4, "exactly K, R, D, E carry charge"

# pKa cross-checks against the property classes
assert set(PKA_BASIC) == POSITIVE, "the basic residues are exactly the positive class"
assert NEGATIVE <= set(PKA_ACIDIC), "D and E must have an acidic pKa"
assert set(PKA_SIDE_CHAIN) == frozenset("CDEHKRY"), (
    "exactly seven residues ionise: C D E H K R Y"
)
assert not (set(PKA_BASIC) & set(PKA_ACIDIC)), "no residue is both acidic and basic"


if __name__ == "__main__":
    for s in ("GIGKFLHSAKKFGKAFVGEIMNS", "LCYSTAKSYGSCTVMGINHR"):
        mu, at = hydrophobic_moment(s)
        print(s)
        print(f"  length            {len(s)}")
        print(f"  net charge pH 7   {net_charge(s):+d}")
        print(f"  charge pH 7.4     {charge_at_pH(s):+.2f}  "
              f"(amidated: {charge_at_pH(s, cterm='amidated'):+.2f})")
        print(f"  hydrophobic %     {hydrophobic_pct(s):.1f}")
        print(f"  mean KD (GRAVY)   {mean_kd(s):+.3f}")
        print(f"  <uH>              {mu:.3f} at window {at}")
        print(f"  linear moment     {linear_moment(s):.3f}")
        print(f"  aromatic %        {aromatic_pct(s):.1f}")
        print(f"  peptide MW        {peptide_mw(s):.1f} Da")
        print()
