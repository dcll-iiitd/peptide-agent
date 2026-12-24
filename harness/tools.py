"""
@tool-wrapped functions over the existing backend/ modules.

See .claude/plan/tools_spec.md for the original spec and .claude/harness.md's
rules: backend modules are imported lazily (inside each function body, not
at module scope) and no tool ever raises — failures come back as a plain
{"error": "..."} dict instead, matching how every wrapped backend function
already fails open.

Signatures below were verified against the actual backend source (not the
tools_spec.md draft, which is stale for esmfold_tool/dssp_tool/
blast_novelty_tool — see .claude/plan/tools_spec.md discrepancies noted in
harness dev notes).
"""

from typing import Optional

from langchain_core.tools import tool


@tool
def rag_retrieval_tool(task: dict, top_k: int = 5) -> dict:
    """Retrieve the top-k most similar peptides from the local dataset for a task.

    task: dict with any of charge, hydro_min, hydro_max, length, activities.
    Returns {"examples": [...]} — each example has sequence/length/charge/
    hydro_pct/activities. Empty list if the RAG index/dataset isn't available.
    """
    try:
        from backend.rag.peptide_retriever import search_similar_peptides

        return {"examples": search_similar_peptides(task, top_k=top_k)}
    except Exception as e:
        return {"error": str(e)}


@tool
def descriptor_tool(sequence: str) -> dict:
    """Compute physicochemical descriptors (length, charge, hydro%, gravy,
    aromaticity, mol_weight, charge_class, length_class) for a peptide sequence.
    """
    try:
        from harness.descriptor import calculate_descriptors, descriptors_to_dict

        return descriptors_to_dict(calculate_descriptors(sequence))
    except Exception as e:
        return {"error": str(e)}


@tool
def peptide_bleu_tool(
    reference: str, sequence: str, activity: Optional[str] = None
) -> dict:
    """Score a generated sequence against a reference with PeptideBLEU.

    Returns {"score": float, "components": {ngram_bleu, charge,
    hydrophobicity, functional_group, property_distribution, structural,
    blosum}}.
    """
    try:
        from backend.peptide_bleu import peptide_metric, score_components

        return {
            "score": peptide_metric(reference, sequence, activity=activity),
            "components": score_components(reference, sequence),
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def rulebook_tool(sequence: str, task: dict) -> dict:
    """Validate a sequence against task constraints (length/charge/hydro/etc).

    Returns the validation dict (valid/issues/...) plus a "score" key
    (0-1, deducts 0.2 per issue) from rulebook_score().
    """
    try:
        from backend.class_windows import windows_for_task
        from backend.rulebook import rulebook_score, validate_sequence

        validation = validate_sequence(sequence, task, class_windows=windows_for_task(task))
        validation["score"] = rulebook_score(validation)
        return validation
    except Exception as e:
        return {"error": str(e)}


@tool
def diagnostic_tool(sequence: str, task: dict) -> dict:
    """Run the actionable diagnostic rule checker against a sequence.

    Unlike rulebook_tool, each violation carries current/target/excess/fix/
    positions so an edit step can target exact residues instead of a plain
    pass/fail. Returns {passed, violations, fitness, n_violations}.
    """
    try:
        from dataclasses import asdict

        from harness.diagnostic import check_sequence

        return asdict(check_sequence(sequence, task))
    except Exception as e:
        return {"error": str(e)}


@tool
def esmfold_tool(sequence: str) -> dict:
    """Fold a peptide sequence with the local ESMFold service and return
    pLDDT confidence.

    Returns {mean_plddt, per_residue, confidence, passes, interpretation,
    error, pdb, model, revision, weights_sha256, plddt_scale}. mean_plddt
    is None on any failure (ESMFOLD_URL unset, service unreachable,
    timeout, bad sequence, failed fold) — this never raises.
    """
    try:
        from backend.esmfold_scorer import get_plddt

        return get_plddt(sequence)
    except Exception as e:
        return {"error": str(e)}


@tool
def dssp_tool(
    pdb_string: str,
    reference_pdb: Optional[str] = None,
    activities: Optional[list] = None,
) -> dict:
    """Compute secondary structure (helix/sheet/coil %) from an ESMFold PDB string.

    Returns {ss_string, helix_pct, sheet_pct, turn_pct, coil_pct, n_helix,
    n_sheet, interpretation, dssp_available, error, ...}. turn_pct is always
    0 (pydssp's 3-state output has no separate turn category).
    """
    try:
        from backend.dssp_scorer import get_secondary_structure

        return get_secondary_structure(
            pdb_string, reference_pdb=reference_pdb, activities=activities
        )
    except Exception as e:
        return {"error": str(e)}


@tool
def blast_novelty_tool(sequence: str, top_k: int = 1) -> dict:
    """Assess novelty of a sequence via BLAST similarity against the known-peptide DB.

    Returns {similarity_score, all_scores, novelty_label, interpretation,
    blast_available, db_exists, error}. Low similarity = novel.
    """
    try:
        from backend.blast_scorer import assess_novelty

        return assess_novelty(sequence, top_k=top_k)
    except Exception as e:
        return {"error": str(e)}


@tool
def novelty_tool(sequence: str) -> dict:
    """Novelty check with full closest-match details (Component 3).

    BLAST against the local 105K database first; falls back to a FAISS
    property-space nearest-neighbor lookup if BLAST isn't available.

    Returns {similarity, novelty_label, closest_match, closest_length,
    closest_charge, closest_activity, is_novel, database}.
    """
    try:
        from harness.novelty import assess_novelty_detailed

        return assess_novelty_detailed(sequence)
    except Exception as e:
        return {"error": str(e)}


@tool
def edit_operator_tool(
    sequence: str,
    task: dict,
    scores: dict | None = None,
    violations: list | None = None,
    edit_history: list | None = None,
    changed_positions: list | None = None,
) -> dict:
    """Ask the LLM for ONE structured edit instruction and apply it deterministically.

    Replaces free-form "rewrite the whole sequence" edits — the LLM returns
    a single {operation, position, from_aa, to_aa} instruction, and
    apply_edit() validates it against the real sequence before applying, so
    an invalid edit (wrong from_aa, out-of-range position) is structurally
    impossible to actually apply — it falls back to the unchanged sequence.

    edit_history/changed_positions are optional context so the LLM avoids
    repeating the same edit or the same position when previous edits
    haven't moved the score.

    Returns {operation: dict|None, new_sequence: str, valid: bool,
    reason_rejected: str|None}.
    """
    try:
        from dataclasses import asdict

        from harness.edit_operator import apply_edit, generate_edit_operation

        op = generate_edit_operation(
            sequence, task, scores, violations, edit_history, changed_positions
        )
        if op is None:
            return {
                "operation": None,
                "new_sequence": sequence,
                "valid": False,
                "reason_rejected": "LLM did not return a usable edit instruction",
            }

        new_sequence = apply_edit(sequence, op)
        valid = new_sequence != sequence
        return {
            "operation": asdict(op),
            "new_sequence": new_sequence,
            "valid": valid,
            "reason_rejected": None if valid else "edit failed validation (position/from_aa mismatch)",
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def reference_selector_tool(
    preset: str,
    target_length: int,
    target_charge: float,
    target_hydro_pct: Optional[float] = None,
    length_min: Optional[int] = None,
    length_max: Optional[int] = None,
) -> dict:
    """Pick the canonical reference peptide closest to the target task in
    (length, charge, hydro%) space for a given activity preset.

    Returns {"reference": "<sequence>"} — empty string if the preset is unknown.
    """
    try:
        from backend.agent import _pick_reference

        return {
            "reference": _pick_reference(
                preset,
                target_length,
                target_charge,
                target_hydro_pct=target_hydro_pct,
                length_min=length_min,
                length_max=length_max,
            )
        }
    except Exception as e:
        return {"error": str(e)}


ALL_TOOLS = [
    rag_retrieval_tool,
    descriptor_tool,
    peptide_bleu_tool,
    rulebook_tool,
    diagnostic_tool,
    esmfold_tool,
    dssp_tool,
    blast_novelty_tool,
    novelty_tool,
    edit_operator_tool,
    reference_selector_tool,
]
