"""
FastAPI server with Server-Sent Events streaming for the peptide agent.
"""

from __future__ import annotations
import json
import logging
import os
import sys
import asyncio
from pathlib import Path
from typing import AsyncIterator

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

# Allow running as `python server.py` from the backend dir
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel, Field

from backend.agent import PepForgeAgent, AgentResult, AttemptLog
from backend import models

app = FastAPI(title="PepForge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    # Range-based inputs (preferred — sent by the new frontend form)
    length_min: int | None = Field(None, ge=2, le=200)
    length_max: int | None = Field(None, ge=2, le=200)
    charge_min: float | None = None
    charge_max: float | None = None
    hydro_min: float | None = None   # hydrophobic % 0-100
    hydro_max: float | None = None   # hydrophobic % 0-100
    # Legacy single-value fallbacks (still accepted for eval scripts)
    length: int = Field(12, ge=2, le=200)
    charge: float = 0.0
    hydrophobicity: float = 0.0
    activities: list[str] = Field(default_factory=list)
    mol_weight: float | None = None
    hydro_percent: float | None = None
    aromaticity_percent: float | None = None
    reference: str | None = None
    max_retries: int = Field(6, ge=1, le=10)
    threshold: float = Field(0.35, ge=0.0, le=1.0)
    prompt_override: str | None = None
    # Week 4 task 3 — only meaningful when POST /generate?harness=true;
    # ignored entirely by the legacy PepForgeAgent path below.
    hitl_enabled: bool = False


class ResumeRequest(BaseModel):
    thread_id: str
    decision: dict


class CommandRequest(BaseModel):
    text: str
    thread_id: str = ""

# ── SSE streaming endpoint ───────────────────────────────────────────────────

def _legacy_result_payload(r: AgentResult) -> dict:
    """The `result` dict the legacy SSE final event sends over the wire.
    Pure/sync -- pulled out of _generate_stream (an async generator wrapped
    in threading/queue plumbing) so it's testable without any of that.

    T11b2 (.claude/next_tasks.md, 13 Dec 2026): error is only non-None when
    generate() stopped before producing a sequence (currently: NOVELTY_MODE
    on + the 9-mer index missing, see backend/agent.py) -- previously this
    payload had no field for that at all, so a missing index showed up as
    just a blank sequence with no reason anywhere in the response."""
    return {
        "sequence": r.sequence,
        "score": r.score,
        "rulebook_score": r.rulebook_score,
        "reference_used": r.reference_used,
        "components": r.components,
        "rulebook": r.rulebook,
        "iterations": r.iterations,
        "trace": r.trace,
        "time_seconds": r.time_seconds,
        "rag_examples_used": r.rag_examples_used,
        "rag_sequences": r.rag_sequences,
        "error": r.error or None,
    }


async def _generate_stream(req: GenerateRequest) -> AsyncIterator[dict]:
    task = req.model_dump()
    if req.reference is None:
        task['reference'] = ''

    # When range params are provided, derive single-value equivalents used by
    # reference selection and the assistant primer logic in agent.py.
    if req.length_min is not None and req.length_max is not None:
        task['length'] = req.length_max          # size max_tokens conservatively
    if req.charge_min is not None and req.charge_max is not None:
        task['charge'] = (req.charge_min + req.charge_max) / 2
    if req.hydro_min is not None and req.hydro_max is not None:
        task['ref_hydrophobic_pct'] = int((req.hydro_min + req.hydro_max) / 2)
        task.pop('hydrophobicity', None)

    loop = asyncio.get_event_loop()
    attempt_queue: asyncio.Queue = asyncio.Queue()

    def on_attempt(log: AttemptLog):
        status = "pass" if log.passed else "fail" if log.sequence else "error"
        from .rulebook import rulebook_score as _rb_score
        rb = _rb_score(log.rulebook) if log.rulebook else None
        loop.call_soon_threadsafe(
            attempt_queue.put_nowait,
            {
                "type": "attempt",
                "n": log.n,
                "sequence": log.sequence,
                "score": log.score,
                "rulebook_score": rb,
                "status": status,
                "issues": log.issues,
                "passed": log.passed,
                "components": log.components,
                "rulebook": log.rulebook,
                "mode": log.mode,
                "weakest": log.weakest,
                "delta_score": log.delta_score,
            }
        )

    agent = PepForgeAgent(
        threshold=req.threshold,
        max_retries=req.max_retries,
    )

    # Run agent in thread pool so we don't block the event loop
    result_holder: list[AgentResult] = []

    def run_agent():
        result = agent.generate(task, on_attempt=on_attempt)
        result_holder.append(result)
        loop.call_soon_threadsafe(attempt_queue.put_nowait, {"type": "__done__"})

    import concurrent.futures
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.run_in_executor(executor, run_agent)

    # Stream attempt events as they arrive
    while True:
        event = await attempt_queue.get()
        if event.get("type") == "__done__":
            break
        yield {"data": json.dumps(event)}

    # Final result
    if result_holder:
        r = result_holder[0]
        final = {
            "type": "final",
            "result": _legacy_result_payload(r),
        }

        # pLDDT scoring — additive only, computed once on the final sequence,
        # never affects generation/retry logic. Never raises. Run off the
        # event loop since get_plddt() does a blocking HTTP call (up to ~60s).
        plddt: dict = {}
        try:
            from .esmfold_scorer import get_plddt
            if r.sequence:
                plddt = await loop.run_in_executor(executor, get_plddt, r.sequence)
                final["result"]["plddt_score"]      = plddt.get("mean_plddt")
                final["result"]["plddt_confidence"] = plddt.get("confidence")
                final["result"]["plddt_passes"]     = plddt.get("passes", False)
                final["result"]["plddt_interp"]     = plddt.get("interpretation")
                final["result"]["plddt_pdb"]        = plddt.get("pdb")
                # ESMFold local-service plan, step 5: record provenance in
                # the same result dict the other run settings/outcomes
                # (reference_used, rag_examples_used, etc.) already live in.
                final["result"]["esmfold_model"]          = plddt.get("model")
                final["result"]["esmfold_revision"]        = plddt.get("revision")
                final["result"]["esmfold_weights_sha256"]  = plddt.get("weights_sha256")
                final["result"]["plddt_scale"]              = plddt.get("plddt_scale")
            else:
                final["result"]["plddt_score"] = final["result"]["plddt_confidence"] = None
                final["result"]["plddt_passes"] = False
                final["result"]["plddt_interp"] = "No sequence generated"
                final["result"]["plddt_pdb"] = None
                final["result"]["esmfold_model"] = final["result"]["esmfold_revision"] = None
                final["result"]["esmfold_weights_sha256"] = final["result"]["plddt_scale"] = None
        except Exception:
            final["result"]["plddt_score"] = final["result"]["plddt_confidence"] = None
            final["result"]["plddt_passes"] = False
            final["result"]["plddt_interp"] = "pLDDT scoring unavailable"
            final["result"]["plddt_pdb"] = None
            final["result"]["esmfold_model"] = final["result"]["esmfold_revision"] = None
            final["result"]["esmfold_weights_sha256"] = final["result"]["plddt_scale"] = None

        # ── Structural graph analysis (temporarily disabled — will re-enable in future) ──
        # try:
        #     pdb_text = plddt.get("pdb")
        #     if pdb_text:
        #         from .graph_features import pdb_to_graph_features
        #         graph = pdb_to_graph_features(pdb_text)
        #         final["result"]["graph_features"] = graph if graph.get("error") is None else None
        #     else:
        #         final["result"]["graph_features"] = None
        # except Exception:
        #     final["result"]["graph_features"] = None
        final["result"]["graph_features"] = None  # placeholder until graph analysis re-enabled

        # DSSP secondary structure — additive only, derived from the same PDB
        # structure pLDDT already fetched above (no new API call). Never
        # raises; null on any failure (no PDB, DSSP binary missing, etc).
        try:
            pdb_text = plddt.get("pdb")
            if pdb_text:
                from .dssp_scorer import get_secondary_structure
                dssp = get_secondary_structure(
                    pdb_string=pdb_text,
                    reference_pdb=None,  # reference PDB not fetched separately — no new API call
                    activities=task.get("activities", []),
                )
                final["result"]["secondary_structure"] = {
                    "ss_string":      dssp.get("ss_string"),
                    "helix_pct":      dssp.get("helix_pct"),
                    "sheet_pct":      dssp.get("sheet_pct"),
                    "turn_pct":       dssp.get("turn_pct"),
                    "coil_pct":       dssp.get("coil_pct"),
                    "n_helix":        dssp.get("n_helix"),
                    "n_sheet":        dssp.get("n_sheet"),
                    "interpretation": dssp.get("interpretation"),
                    "ss_similarity":  dssp.get("ss_similarity"),
                    "dssp_available": dssp.get("dssp_available"),
                    "error":          dssp.get("error"),
                }
            else:
                final["result"]["secondary_structure"] = None
        except Exception:
            final["result"]["secondary_structure"] = None

        # BLAST novelty assessment — additive only, runs ONCE on the final
        # best sequence (never during the retry loop). LOW similarity_score
        # = novel (good), HIGH = already known (bad). Never raises; null on
        # any failure (BLAST/makeblastdb not installed, no sequence, etc).
        try:
            from .blast_scorer import assess_novelty
            if r.sequence:
                blast = await loop.run_in_executor(executor, assess_novelty, r.sequence)
                final["result"]["blast_similarity"] = {
                    "similarity_score": blast.get("similarity_score"),
                    "novelty_label":    blast.get("novelty_label"),
                    "interpretation":   blast.get("interpretation"),
                    "blast_available":  blast.get("blast_available"),
                    "db_exists":        blast.get("db_exists"),
                    "error":            blast.get("error"),
                    # Rule: display the closest match on both pages for
                    # consistency -- same field name blast_scorer.
                    # assess_novelty() already returns, previously
                    # dropped on this route entirely (frontend/pages/
                    # GeneratePage.js hardcoded null for it with a "no
                    # closest_match field at all" comment that was true
                    # until now).
                    "closest_match_sequence": blast.get("closest_match_sequence"),
                    "closest_match_id":       blast.get("closest_match_id"),
                    "closest_match_source":   blast.get("closest_match_source"),
                }
            else:
                final["result"]["blast_similarity"] = None
        except Exception:
            final["result"]["blast_similarity"] = None
        # Novelty screening — additive only, runs ONCE on the final
        if os.environ.get("NOVELTY_SCREEN", "1") != "0":
            try:
                from .novelty_screen import screen
                if r.sequence:
                    novelty_screen = await loop.run_in_executor(executor, screen, r.sequence)
                else:
                    novelty_screen = None
            except Exception:
                novelty_screen = None
            final["result"]["novelty_screen"] = novelty_screen
        else:
            final["result"]["novelty_screen"] = None

        yield {"data": json.dumps(final)}


def _harness_task_overrides(req: GenerateRequest) -> dict:
    """GenerateRequest -> harness.state.create_initial_state() kwargs.

    req.reference is intentionally NOT forwarded: harness/graph.py's rag_node
    unconditionally overwrites state["reference"] with its own auto-selected
    pick every run (see harness/graph.py rag_node), so a user-supplied
    reference would be silently discarded anyway — a pre-existing harness
    limitation from Week 1, not something to paper over here.
    """
    overrides: dict = {
        "activity": req.activities[0] if req.activities else "",
        "threshold": req.threshold,
        "max_retries": req.max_retries,
        "hitl_enabled": req.hitl_enabled,
    }
    if req.length_min is not None:
        overrides["length_min"] = req.length_min
    if req.length_max is not None:
        overrides["length_max"] = req.length_max
    if req.charge_min is not None:
        overrides["charge_min"] = int(req.charge_min)
    if req.charge_max is not None:
        overrides["charge_max"] = int(req.charge_max)
    if req.hydro_min is not None:
        overrides["hydro_min"] = req.hydro_min
    if req.hydro_max is not None:
        overrides["hydro_max"] = req.hydro_max
    return overrides


@app.post("/generate")
async def generate_endpoint(req: GenerateRequest, harness: bool = Query(False)):
    if harness:
        from harness.sse_bridge import generate_harness_stream

        return EventSourceResponse(generate_harness_stream(_harness_task_overrides(req)))
    return EventSourceResponse(_generate_stream(req))


@app.post("/resume")
async def resume_endpoint(req: ResumeRequest):
    """Resume a harness=true generation paused for HITL approval (Week 4 task 3).
    No-op (returns resumed: false) if nothing is currently paused on this
    thread_id — e.g. it already completed, or harness/hitl was never enabled.
    """
    from harness.sse_bridge import push_hitl_decision

    resumed = push_hitl_decision(req.thread_id, req.decision)
    return JSONResponse({"resumed": resumed})


@app.post("/command")
async def command_endpoint(req: CommandRequest):
    """Slash command endpoint (Week 4 task 5) — frontend/app.js's command bar.
    Runs execute_command() in the default executor since /generate and
    /edit sub-commands make real blocking LLM calls; running it directly on
    the event loop would stall every other concurrent request for as long as
    that call takes.
    """
    import uuid as _uuid

    from harness.commands import execute_command

    thread_id = req.thread_id or str(_uuid.uuid4())
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, execute_command, req.text, thread_id)
    if result is None:
        return JSONResponse({"error": f"not a valid command: {req.text!r}"}, status_code=400)
    return JSONResponse(result)


# ── Health endpoint ──────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return models.health_check()


# ── Run directly ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        app_dir=str(Path(__file__).parent.parent),
    )
