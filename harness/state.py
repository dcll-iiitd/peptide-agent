"""
AgentState schema shared across all LangGraph nodes.

See .claude/plan/state_schema.md for the field-by-field spec.
"""

from dataclasses import dataclass, field
from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


@dataclass
class PeptideDescriptors:
    sequence: str
    length: int
    net_charge: int
    hydro_pct: float
    gravy: float
    aromaticity: float
    mol_weight: float
    charge_class: str
    length_class: str
    # Rulebook v3.0 Step E finding 1: hydro_pct above is rounded to 1dp for
    # display (unchanged). The gate in harness/diagnostic.py must compare
    # against the same 3dp-precision value backend/rulebook.py's
    # validate_sequence() uses, or a sequence at e.g. 50.01% displays as
    # 50.0% and wrongly passes a <=50 bound here while correctly failing
    # there.
    # Defaulted so the existing PeptideDescriptors(**dict) call site in
    # harness/graph.py doesn't need to change.
    hydro_pct_precise: float = field(default=0.0)


@dataclass
class DiagnosticResult:
    passed: bool
    violations: list
    fitness: float
    n_violations: int
    # Rulebook v3.0 Step D2b: advisory flags (odd cysteine, long proline
    # runs) -- never counted in n_violations/fitness/passed. Defaulted so
    # the existing keyword-only call sites in harness/graph.py and
    # tests/test_novelty.py don't need to change.
    flags: list = field(default_factory=list)


@dataclass
class EditOperation:
    operation: str
    position: int
    from_aa: str
    to_aa: str
    reason: str
    component: str


@dataclass
class CandidateResult:
    sequence: str
    descriptors: Optional[PeptideDescriptors]
    bleu_score: float
    rulebook: Optional[DiagnosticResult]
    plddt: Optional[float]
    helix_pct: Optional[float]
    novelty: Optional[float]
    closest_match: Optional[str]
    iteration: int
    edit_op: Optional[EditOperation]


class AgentState(TypedDict):
    # Task specification
    activity: str
    length_min: int
    length_max: int
    charge_min: int
    charge_max: int
    hydro_min: float
    hydro_max: float
    threshold: float
    max_retries: int

    # Generation state
    iteration: int
    current_sequence: str
    current_score: float
    current_components: dict  # PeptideBLEU per-component breakdown (Week 3 edit_operator_tool needs this)
    current_descriptors: Optional[PeptideDescriptors]
    current_diagnostic: Optional[DiagnosticResult]

    # RAG context
    rag_examples: list
    reference: str
    reference_source: str

    # Candidates
    candidates: list
    best_passing: Optional[CandidateResult]
    best_overall: Optional[CandidateResult]

    # Edit tracking
    last_edit_op: Optional[EditOperation]
    edit_history: list
    consecutive_stuck: int
    # set[int] would need custom merge handling in LangGraph state
    # updates — using list[int] instead per state_schema.md's
    # implementation note.
    changed_positions: list
    # {operation_type: {count, improvements, avg_delta}} — which edit
    # operations actually improve the score (Week 3 task 5).
    edit_stats: dict
    # current_score as of the previous lap, so track_best_node can compute
    # this lap's score delta for edit_stats.
    prev_score: float

    # Post-hoc
    plddt_score: Optional[float]
    helix_pct: Optional[float]
    novelty_score: Optional[float]
    closest_match: Optional[str]
    # Closes the harness/legacy Structure+Novelty field gap documented in
    # frontend/AUDIT.md Q17-19.
    pdb_string: Optional[str]
    plddt_confidence: Optional[str]
    # Real reason string when pLDDT/ESMFold fails (same "interpretation"
    # key legacy's plddt_interp already surfaces); was previously dropped
    # entirely on this path.
    plddt_interp: Optional[str]
    # ESMFold local-service plan, step 5: provenance recorded in the same
    # place the other run settings/outcomes (plddt_score, etc.) live.
    # None whenever plddt_score is None (service unset/unreachable/failed).
    esmfold_model: Optional[str]
    esmfold_revision: Optional[str]
    esmfold_weights_sha256: Optional[str]
    plddt_scale: Optional[str]
    sheet_pct: Optional[float]
    coil_pct: Optional[float]
    novelty_label: Optional[str]
    # "blast" or "faiss_fallback", from novelty_tool's new "source" field
    # (harness/novelty.py), so the UI can label FAISS-fallback results as
    # a property-space nearest neighbor rather than true sequence
    # alignment.
    novelty_source: Optional[str]
    # backend.novelty_screen.screen()'s result dict, or None when
    # NOVELTY_SCREEN is explicitly "0" (on by default now) or the
    # sequence is empty. Additive only, same contract as
    # novelty_score/closest_match above: never influences candidate
    # selection, retries, or prompts.
    novelty_screen: Optional[dict]
    # Decision 8 — per-residue secondary structure string (e.g. "HHHCCSS...")
    # for the Structure tab's residue strip. Confirmed present on dssp_tool's
    # return dict (backend/dssp_scorer.py) before adding this field.
    ss_string: Optional[str]

    # Control flow
    early_stop: bool
    error: Optional[str]
    status: str
    # pending -> generating -> scoring -> validating
    # -> deciding -> editing -> complete -> failed

    # Human-in-the-loop (Week 4 task 1) — default False, opt-in only.
    hitl_enabled: bool
    # Transient one-lap flag: a researcher's "modify" decision routes
    # straight back to score_node instead of edit_node, then resets.
    hitl_modified: bool

    # Messages (for slash commands, Week 3)
    messages: Annotated[list, add_messages]


def create_initial_state(**overrides) -> AgentState:
    """Build an AgentState dict populated with defaults, overridden by kwargs.

    TypedDict has no runtime defaults, so callers use this factory instead
    of instantiating AgentState() directly.
    """
    state: AgentState = {
        "activity": "",
        "length_min": 10,
        "length_max": 50,
        "charge_min": 2,
        "charge_max": 5,
        "hydro_min": 30.0,
        "hydro_max": 50.0,
        "threshold": 0.35,
        "max_retries": 6,
        "iteration": 0,
        "current_sequence": "",
        "current_score": 0.0,
        "current_components": {},
        "current_descriptors": None,
        "current_diagnostic": None,
        "rag_examples": [],
        "reference": "",
        "reference_source": "",
        "candidates": [],
        "best_passing": None,
        "best_overall": None,
        "last_edit_op": None,
        "edit_history": [],
        "consecutive_stuck": 0,
        "changed_positions": [],
        "edit_stats": {},
        "prev_score": 0.0,
        "plddt_score": None,
        "helix_pct": None,
        "novelty_score": None,
        "closest_match": None,
        "pdb_string": None,
        "plddt_confidence": None,
        "plddt_interp": None,
        "esmfold_model": None,
        "esmfold_revision": None,
        "esmfold_weights_sha256": None,
        "plddt_scale": None,
        "sheet_pct": None,
        "coil_pct": None,
        "novelty_label": None,
        "novelty_source": None,
        "novelty_screen": None,
        "ss_string": None,
        "early_stop": False,
        "error": None,
        "status": "pending",
        "hitl_enabled": False,
        "hitl_modified": False,
        "messages": [],
    }
    state.update(overrides)
    return state
