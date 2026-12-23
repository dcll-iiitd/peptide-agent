"""
Screening checks: sequence containment, corpus-wide shared-substring
coverage, and cumulative multi-hit BLAST coverage against the combined
corpus (Pool A, Pool B, UniProt, combined_v2 -- built outside git).

Wired into generation's post-generation path -- backend/server.py's
legacy SSE final event and harness/graph.py's post_hoc_node both call
screen() now, gated by NOVELTY_SCREEN (on by default). Every public
function is still pure (no scoring/retry side effects) and never raises.
A missing resource (index file or FASTA) reports
status="error:missing_index:<paths>" -- the same convention
backend.novelty.shares_db_kmer uses -- never a value that looks like a
genuine "no hit". A failure that is NOT a missing resource (e.g. a BLAST
timeout, or a generic exception from run_blast_screen) reports
status="error:screen_failed:<detail>" instead -- still unambiguously
non-"ok", but not mislabeled as a missing file when it isn't one.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile

# Reuse backend.novelty's 5-bit/residue k-mer packing rather than adding a
# third duplicate of it (backend/novelty.py and scripts/build_novelty_index.py
# already duplicate this once, deliberately, to keep scripts/ import-free of
# backend/ -- that reasoning doesn't apply here, both modules are in backend/).
from .novelty import _pack_kmer_db

_SCREEN_DIR_DEFAULT = "data/novelty_corpus/stage2b"
_STAGE2B_SOURCES = ("poolA", "poolB", "uniprot")
_ALL_SOURCES = _STAGE2B_SOURCES + ("ampsphere",)

# Same dir/env var backend.novelty._load_db_indexes already uses for the
# AMPSphere 9-mer array -- not a new default, reusing the existing one.
_AMPSPHERE_INDEX_DIR_ENV = "NOVELTY_DB_INDEX_DIR"
_AMPSPHERE_INDEX_DIR_DEFAULT = "data/novelty_corpus/index"

_resources: dict | None = None
_resources_dir: str | None = None


def _screen_dir(screen_dir: str | None = None) -> str:
    return screen_dir or os.environ.get("NOVELTY_SCREEN_DIR", _SCREEN_DIR_DEFAULT)


def _parse_fasta(path: str) -> list[tuple[str, str]]:
    """Minimal FASTA reader: [(header-without-'>', sequence), ...], folding
    multi-line sequences onto one string."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq_parts: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq_parts)))
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        if header is not None:
            records.append((header, "".join(seq_parts)))
    return records


def load_resources(screen_dir: str | None = None) -> dict:
    """Loads the three 9-mer arrays (poolA/poolB/uniprot, from
    screen_dir or NOVELTY_SCREEN_DIR, default data/novelty_corpus/stage2b)
    plus the existing AMPSphere 9-mer array (from the same dir/env var
    backend.novelty already uses) and combined_v2.faa (sequences for the
    containment check), once, lazily, cached per resolved dir.

    Never raises. Returns {"indexes": {source: array}, "index_problems":
    [path, ...], "sequences": [(id, seq), ...], "fasta_problem": None or a
    path/reason string}. An empty index_problems list means all four
    arrays loaded; a non-empty one means at least one did not -- callers
    fail closed on that, never silently treating a missing array as "zero
    hits".
    """
    global _resources, _resources_dir
    resolved = _screen_dir(screen_dir)
    if _resources is not None and _resources_dir == resolved:
        return _resources

    index_problems: list[str] = []
    indexes: dict = {}

    try:
        import numpy as np
    except ImportError:
        np = None
        index_problems.append("numpy not installed")

    if np is not None:
        for source in _STAGE2B_SOURCES:
            path = os.path.join(resolved, "index", f"{source}_9mer.npy")
            if not os.path.exists(path):
                index_problems.append(path)
                continue
            try:
                indexes[source] = np.load(path, mmap_mode="r")
            except Exception as exc:
                index_problems.append(f"{path} (load failed: {exc})")

        ampsphere_dir = os.environ.get(_AMPSPHERE_INDEX_DIR_ENV, _AMPSPHERE_INDEX_DIR_DEFAULT)
        ampsphere_path = os.path.join(ampsphere_dir, "ampsphere_9mer.npy")
        if not os.path.exists(ampsphere_path):
            index_problems.append(ampsphere_path)
        else:
            try:
                indexes["ampsphere"] = np.load(ampsphere_path, mmap_mode="r")
            except Exception as exc:
                index_problems.append(f"{ampsphere_path} (load failed: {exc})")

    fasta_path = os.path.join(resolved, "fasta", "combined_v2.faa")
    sequences: list[tuple[str, str]] = []
    fasta_problem: str | None = None
    if not os.path.exists(fasta_path):
        fasta_problem = fasta_path
    else:
        try:
            sequences = _parse_fasta(fasta_path)
        except Exception as exc:
            fasta_problem = f"{fasta_path} (parse failed: {exc})"

    result = {
        "indexes": indexes,
        "index_problems": index_problems,
        "sequences": sequences,
        "fasta_problem": fasta_problem,
    }
    _resources, _resources_dir = result, resolved
    return result


def containment(query: str, resources: dict, min_ref_len: int = 9) -> dict:
    """String-matching containment check (no BLAST -- BLAST is documented
    as unreliable for exact match on peptides under ~20 aa, see
    stage2b_audit_report.md Risks) against every sequence in
    resources["sequences"].

    References shorter than min_ref_len are skipped in both directions --
    too short for either "contains" or "is contained by" to be a
    meaningful signal. min_ref_len is a caller-supplied parameter, not a
    judgment call made here.

    Returns {"status": "ok" | "error:missing_index:<path>", "identical":
    None | {source: {"id", "source"}}, "query_in_reference": None |
    {source: {"id", "source", "ref_len"}}, "reference_in_query": None |
    {source: {"id", "source", "ref_len"}}} -- every source where found is
    reported, not first match only, keyed by source name, so a query that is
    identical to peptides in both Pool A and Pool B is reported under both
    keys instead of only whichever was encountered first in
    resources["sequences"]. Within a single source, only the first match
    found is kept. Never raises.
    """
    empty = {
        "identical": None,
        "query_in_reference": None,
        "reference_in_query": None,
    }

    fasta_problem = resources.get("fasta_problem")
    if fasta_problem:
        return {"status": f"error:missing_index:{fasta_problem}", **empty}

    q = (query or "").strip().upper()
    identical: dict[str, dict] = {}
    query_in_reference: dict[str, dict] = {}
    reference_in_query: dict[str, dict] = {}

    for seq_id, ref in resources.get("sequences", []):
        r = (ref or "").strip().upper()
        source = seq_id.split("|", 1)[0] if "|" in seq_id else seq_id

        # Identical has no length floor: a short reference that happens to
        # equal the query byte-for-byte is a genuine identical match, not
        # the trivial-containment noise the floor exists to filter out.
        # The floor applies only to the two containment directions below.
        if q and q == r:
            identical.setdefault(source, {"id": seq_id, "source": source})
            continue

        if len(r) < min_ref_len:
            continue

        if q and q in r and q != r:
            query_in_reference.setdefault(source, {"id": seq_id, "source": source, "ref_len": len(r)})
        elif r and r in q and r != q:
            reference_in_query.setdefault(source, {"id": seq_id, "source": source, "ref_len": len(r)})

    return {
        "status": "ok",
        "identical": identical or None,
        "query_in_reference": query_in_reference or None,
        "reference_in_query": reference_in_query or None,
    }


def shared_substring_pct(query: str, resources: dict, k: int = 9) -> dict:
    """Share of query residues covered by at least one k-mer window found
    in each of the four 9-mer indexes (Pool A, Pool B, UniProt, AMPSphere),
    and in any of them (union).

    Query shorter than k returns 0.0 everywhere with too_short=True, not
    an error -- there's nothing wrong with the indexes in that case, just
    nothing to check (same reasoning as backend.novelty.shares_db_kmer's
    seq-too-short branch). A missing index fails closed: status is
    "error:missing_index:<paths>" and no percentages are computed. Never
    raises.
    """
    index_problems = resources.get("index_problems", [])
    if index_problems:
        return {
            "status": "error:missing_index:" + "; ".join(index_problems),
            "too_short": False,
            "by_source": {},
            "any_source": None,
        }

    q = (query or "").upper()
    n = len(q)
    if n < k:
        return {
            "status": "ok",
            "too_short": True,
            "by_source": {src: 0.0 for src in _ALL_SOURCES},
            "any_source": 0.0,
        }

    import numpy as np

    indexes = resources.get("indexes", {})
    covered_any = [False] * n
    by_source_pct: dict[str, float] = {}

    for source in _ALL_SOURCES:
        arr = indexes.get(source)
        covered = [False] * n
        if arr is not None and len(arr) > 0:
            for start in range(n - k + 1):
                kmer = q[start:start + k]
                packed = _pack_kmer_db(kmer)
                if packed is None:
                    continue
                pos = np.searchsorted(arr, packed)
                if pos < len(arr) and arr[pos] == packed:
                    for i in range(start, start + k):
                        covered[i] = True
                        covered_any[i] = True
        by_source_pct[source] = 100.0 * sum(covered) / n

    return {
        "status": "ok",
        "too_short": False,
        "by_source": by_source_pct,
        "any_source": 100.0 * sum(covered_any) / n,
    }


def cumulative_coverage(hsps: list[dict], qlen: int) -> float:
    """Union-of-all-hits query coverage: for each query position, the best
    pident of any hit covering it (0 if none), averaged over qlen and
    normalised to [0,1].

    One hit alone, covering the whole query, reduces to pident/100 -- the
    same shape as backend.blast_scorer.assess_novelty's
    (pident/100)*(qcovs/100) score, generalised to multiple
    overlapping/disjoint hits instead of relying on a single best hit's
    own qcovs. qstart/qend follow BLAST's 1-based inclusive convention.
    Never raises; returns 0.0 for qlen<=0 or no hits.
    """
    if qlen <= 0 or not hsps:
        return 0.0

    best = [0.0] * (qlen + 1)  # 1-indexed; best[0] unused
    for hit in hsps:
        pident = float(hit.get("pident", 0.0))
        start = max(1, int(hit.get("qstart", 0)))
        end = min(qlen, int(hit.get("qend", 0)))
        if start > end:
            continue
        for pos in range(start, end + 1):
            if pident > best[pos]:
                best[pos] = pident

    return sum(best[1:]) / (100.0 * qlen)


def _blast_db_path(screen_dir: str | None = None) -> str:
    return os.path.join(_screen_dir(screen_dir), "blastdb", "combined_v2", "combined_v2")


def _blast_db_exists(db_path: str) -> bool:
    return any(os.path.exists(f"{db_path}.{ext}") for ext in ("phr", "pin", "psq"))


def _parse_blast_tsv(path: str) -> list[dict]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    cols = ["sseqid", "pident", "length", "qstart", "qend", "qlen", "evalue"]
    hits = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f, fieldnames=cols, delimiter="\t"):
            hits.append({
                "sseqid": row["sseqid"],
                "pident": float(row["pident"]),
                "length": int(row["length"]),
                "qstart": int(row["qstart"]),
                "qend": int(row["qend"]),
                "qlen": int(row["qlen"]),
                "evalue": float(row["evalue"]),
            })
    return hits


def run_blast_screen(query: str, db_path: str | None = None) -> dict:
    """blastp against the combined_v2 database, with the same
    search settings backend.blast_scorer.assess_novelty uses (PAM30, word
    size 2, E-value 10, 30s timeout) except -max_target_seqs 500 and no
    per-query top-k truncation -- the point here is the union of ALL hit
    regions (see cumulative_coverage), not just the single best one.

    Returns {"status": "ok" | "error:...", "hits": [raw rows], "best_by_source":
    {source: best row}} where source is the sseqid's "Source|..." prefix
    (PoolA/PoolB/AMPSphere/UniProt). Never raises; a missing blastp binary
    or missing DB fails closed with a status string, never a silent empty
    "no hits" result.
    """
    if db_path is None:
        db_path = _blast_db_path()

    empty = {"hits": [], "best_by_source": {}}

    if shutil.which("blastp") is None:
        return {"status": "error:missing_index:blastp binary not found", **empty}
    if not _blast_db_exists(db_path):
        return {"status": f"error:missing_index:{db_path}", **empty}

    query_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".fasta", delete=False, prefix="pepforge_screen_query_"
        ) as qf:
            qf.write(f">query\n{(query or '').upper()}\n")
            query_path = qf.name

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tsv", delete=False, prefix="pepforge_screen_out_"
        ) as of:
            out_path = of.name

        outfmt = "6 sseqid pident length qstart qend qlen evalue"
        cmd = (
            f"blastp -query \"{query_path}\" "
            f"-db \"{db_path}\" "
            f"-task blastp-short "
            f"-matrix PAM30 "
            f"-word_size 2 "
            f"-evalue 10 "
            f"-max_target_seqs 500 "
            f"-outfmt \"{outfmt}\" "
            f"-out \"{out_path}\" "
            f"-num_threads 1"
        )

        subprocess.run(
            cmd, shell=True, check=True,
            capture_output=True, text=True,
            timeout=30,
        )

        hits = _parse_blast_tsv(out_path)
    except subprocess.TimeoutExpired:
        return {"status": "error:timeout", **empty}
    except Exception as exc:
        return {"status": f"error:{exc}", **empty}
    finally:
        for path in (query_path, out_path):
            if path:
                try:
                    os.unlink(path)
                except Exception:
                    pass

    best_by_source: dict[str, dict] = {}
    for hit in hits:
        source = hit["sseqid"].split("|", 1)[0]
        current = best_by_source.get(source)
        if current is None or hit["pident"] > current["pident"]:
            best_by_source[source] = hit

    return {"status": "ok", "hits": hits, "best_by_source": best_by_source}


def screen(query: str, resources: dict | None = None) -> dict:
    """Combines containment, corpus-wide shared-substring coverage, and
    BLAST-based cumulative multi-hit coverage into one dict.

    Never raises, and never reports a component that failed to load as if
    it had run and found nothing: each component's own status is
    preserved verbatim under its key, and the top-level status lists
    every component that could not be checked, prefixed
    "error:missing_index:" only when every failing component is
    genuinely a missing/unreadable file, or "error:screen_failed:" when
    at least one failure is something else (e.g. a BLAST timeout). A
    non-"ok" top-level status means "could not fully screen", never
    "novel", regardless of which of the two prefixes it carries.
    """
    if resources is None:
        resources = load_resources()

    # Lower the containment length floor from containment()'s own default
    # of 9 to 6 here, so a reference as short as 6 aa is reported by
    # default without every other caller of containment() needing to pass
    # this explicitly.
    containment_result = containment(query, resources, min_ref_len=6)
    shared_pct_result = shared_substring_pct(query, resources)
    blast_result = run_blast_screen(query)

    coverage = None
    if blast_result.get("status") == "ok":
        coverage = cumulative_coverage(blast_result.get("hits", []), len(query or ""))

    # "error:missing_index:" must mean a genuinely missing/unreadable file --
    # not every possible failure. A component's own status already makes
    # this distinction (containment/shared_substring_pct only ever fail
    # with "error:missing_index:...", but run_blast_screen can also fail
    # with "error:timeout" or a generic "error:<exception>" when the
    # binary/db ARE present). Roll up missing-index failures under that
    # label, and any other kind of failure under "error:screen_failed:"
    # instead, so the top-level status never calls a timeout a missing file.
    problems = []
    only_missing_index = True
    for name, result in (
        ("containment", containment_result),
        ("shared_substring_pct", shared_pct_result),
        ("blast", blast_result),
    ):
        status = result.get("status", "ok")
        if status != "ok":
            problems.append(f"{name}:{status}")
            if not status.startswith("error:missing_index:"):
                only_missing_index = False

    if not problems:
        top_status = "ok"
    elif only_missing_index:
        top_status = "error:missing_index:" + "; ".join(problems)
    else:
        top_status = "error:screen_failed:" + "; ".join(problems)

    return {
        "status": top_status,
        "containment": containment_result,
        "shared_substring_pct": shared_pct_result,
        "blast": blast_result,
        "cumulative_coverage": coverage,
    }
