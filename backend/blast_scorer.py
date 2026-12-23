# backend/blast_scorer.py
# ─────────────────────────────────────────────────────────────────────────────
# BLAST similarity scoring for novelty assessment.
#
# Compares generated peptide against the peptide database using BLASTP.
# Similarity Score = (Identity% / 100) * (Coverage% / 100)
#
# LOW score  = novel peptide (good for research)
# HIGH score = already exists in database (not novel)
#
# ─────────────────────────────────────────────────────────────────────────────

import csv
import os
import shutil
import subprocess
import tempfile

# Paths — DATASET_PATH shares the same env var/default as backend/rag/peptide_retriever.py
# (data/peptides.csv is the real dataset file in this repo, not peptides_dataset.csv).
DATASET_PATH = os.environ.get(
    "PEPTIDE_DATASET_PATH",
    "data/peptides.csv"
)
BLAST_DB_PATH = os.environ.get(
    "BLAST_DB_PATH",
    "data/novelty_corpus/stage2b/blastdb/combined_v2/combined_v2"
)
# _lookup_fasta_sequence's primary read is {BLAST_DB_PATH}.fasta --
# combined_v2.faa is expected to be copied next to the db under that
# name, but this fallback means a teammate who hasn't made that copy yet
# still gets closest_match_sequence resolved.
COMBINED_V2_FASTA_FALLBACK = "data/novelty_corpus/stage2b/fasta/combined_v2.faa"

# Rule: for short peptides, mark them as Known only if the entire
# sequence matches exactly. Short means strictly shorter than this
# threshold -- the same boundary backend/rulebook.py's LENGTH_BANDS
# already uses for its "very_short" band (not a new judgment call here);
# kept as its own constant rather than importing rulebook.py so this
# module stays independent of it, per "one named constant so it can
# change in one place."
SHORT_PEPTIDE_LEN_THRESHOLD = 9

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def _check_blast_available() -> bool:
    """Check if BLAST binary is installed."""
    return shutil.which('blastp') is not None


def _check_makeblastdb_available() -> bool:
    """Check if makeblastdb binary is installed."""
    return shutil.which('makeblastdb') is not None


def is_natural(peptide: str) -> bool:
    """Check if peptide contains only standard amino acids."""
    return all(aa in VALID_AA for aa in peptide.upper())


def peptides_to_fasta(peptide_list: list, keys: list = None,
                       output_file: str = None,
                       prefix: str = "seq") -> str:
    """Convert list of peptide sequences to FASTA format."""
    fasta_data = []
    for i, seq in enumerate(peptide_list):
        header = f">{keys[i]}" if keys is not None else f">{prefix}_{i+1}"
        sequence = str(seq).strip().upper()
        fasta_data.append(f"{header}\n{sequence}\n")
    fasta_string = "".join(fasta_data)
    if output_file:
        os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
        with open(output_file, 'w') as f:
            f.write(fasta_string)
        return output_file
    return fasta_string


def build_blast_db(
    db_path: str = BLAST_DB_PATH,
    min_len: int = 6,
    max_len: int = 50,
) -> bool:
    """
    Build BLAST database from peptide dataset CSV.
    Only needs to run once — database saved to disk.
    Returns True if successful, False otherwise.
    """
    if not _check_makeblastdb_available():
        print("[BLAST] makeblastdb not found. "
              "Install: sudo apt-get install ncbi-blast+")
        return False

    if not os.path.exists(DATASET_PATH):
        print(f"[BLAST] Dataset not found at {DATASET_PATH}")
        return False

    try:
        print(f"[BLAST] Building database from {DATASET_PATH}...")
        with open(DATASET_PATH, newline='') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []

            # Get sequence column
            seq_col = None
            for col in fieldnames:
                if 'seq' in col.lower():
                    seq_col = col
                    break
            if seq_col is None:
                seq_col = fieldnames[0]

            peptides = [row[seq_col] for row in reader if row.get(seq_col)]

        # Filter by length and valid AA
        filtered = [
            p.strip().upper() for p in peptides
            if min_len <= len(p.strip()) <= max_len
            and is_natural(p.strip())
        ]
        print(f"[BLAST] Retained {len(filtered)}/{len(peptides)} peptides")

        # Write FASTA
        os.makedirs(os.path.dirname(db_path) or '.', exist_ok=True)
        fasta_path = f"{db_path}.fasta"
        peptides_to_fasta(filtered, output_file=fasta_path, prefix="known")

        # Build BLAST DB
        cmd = (f"makeblastdb -in {fasta_path} "
               f"-dbtype prot -out {db_path}")
        subprocess.run(
            cmd, shell=True, check=True,
            capture_output=True, text=True
        )
        print(f"[BLAST] Database built at {db_path}")
        return True

    except Exception as e:
        print(f"[BLAST] Database build failed: {e}")
        return False


def _db_exists() -> bool:
    """Check if BLAST database files exist."""
    return (
        os.path.exists(f"{BLAST_DB_PATH}.phr") or
        os.path.exists(f"{BLAST_DB_PATH}.pin") or
        os.path.exists(f"{BLAST_DB_PATH}.psq")
    )


def assess_novelty(
    sequence: str,
    top_k: int = 1,
    evalue: float = 10.0,
    matrix: str = "PAM30",
    word_size: int = 2,
    task: str = "blastp-short",
) -> dict:
    """
    Assess novelty of a generated peptide via BLAST similarity.

    LOW similarity score = novel peptide (good)
    HIGH similarity score = already known peptide (not novel)

    For sequences shorter than SHORT_PEPTIDE_LEN_THRESHOLD, "known" is only ever
    returned for a genuine exact whole-sequence match (checked against
    the combined corpus via backend.novelty_screen.containment(), not
    BLAST's own cutoff) -- a high-scoring but non-exact short-peptide hit
    is stepped down one label instead. Sequences at or above the
    threshold are unaffected; the 0.95/0.70/0.40 cutoffs are unchanged.

    SAFE: Always returns dict. Never raises. Never blocks generation.

    Returns:
        {
            similarity_score:   float 0-1 (top hit) or None
            all_scores:         list of top_k scores
            novelty_label:      "novel" | "low_similarity" | "similar" | "known" | "unknown"
            interpretation:     human-readable string
            blast_available:    bool
            db_exists:          bool
            error:              None or error string
            closest_match_id:   top hit's header id (e.g. "PoolA|row123") or None
            closest_match_sequence: resolved sequence text or None (no hit, or
                                 neither {BLAST_DB_PATH}.fasta nor
                                 COMBINED_V2_FASTA_FALLBACK could be read)
            closest_match_source: header id's "|"-prefix (e.g. "PoolA") or None
        }
    """
    if not sequence or not is_natural(sequence):
        return _empty("Invalid sequence")

    if not _check_blast_available():
        return _empty(
            "BLAST not installed. "
            "Run: sudo apt-get install ncbi-blast+"
        )

    if not _db_exists():
        # BLAST_DB_PATH defaults to the frozen combined_v2 db (Pool A +
        # Pool B + AMPSphere + UniProt), built outside this repo -- silently
        # auto-building a *different* db (build_blast_db() only ever
        # builds from DATASET_PATH/peptides.csv) at that same path would
        # make a stale/wrong database look like the real combined_v2 one.
        # "Missing database... explicit status, never 'novel'": fail
        # closed here instead.
        return _empty(f"BLAST database not found at {BLAST_DB_PATH}")

    query_path = None
    out_path = None
    try:
        # Write query to temp file
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.fasta',
            delete=False, prefix='pepforge_blast_query_'
        ) as qf:
            qf.write(f">query\n{sequence.upper()}\n")
            query_path = qf.name

        # Run BLASTP
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.tsv',
            delete=False, prefix='pepforge_blast_out_'
        ) as of:
            out_path = of.name

        outfmt = (
            "6 qseqid sseqid pident length "
            "qcovs evalue bitscore"
        )
        cmd = (
            f"blastp -query {query_path} "
            f"-db {BLAST_DB_PATH} "
            f"-task {task} "
            f"-matrix {matrix} "
            f"-word_size {word_size} "
            f"-evalue {evalue} "
            f"-outfmt \"{outfmt}\" "
            f"-out {out_path} "
            f"-num_threads 1"
        )

        subprocess.run(
            cmd, shell=True, check=True,
            capture_output=True, text=True,
            timeout=30
        )

        # Parse results
        scores = []
        top_id = None
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            cols = [
                "qseqid", "sseqid", "pident",
                "length", "qcovs", "evalue", "bitscore"
            ]
            with open(out_path, newline='') as f:
                rows = list(csv.DictReader(f, fieldnames=cols, delimiter="\t"))

            for row in rows:
                row["similarity_score"] = (
                    (float(row["pident"]) / 100.0) * (float(row["qcovs"]) / 100.0)
                )
            rows_sorted = sorted(
                rows, key=lambda r: r["similarity_score"], reverse=True
            )
            all_scores = [round(r["similarity_score"], 4) for r in rows_sorted]
            scores = all_scores[:top_k] if top_k > 0 else all_scores
            if rows_sorted:
                top_id = str(rows_sorted[0]["sseqid"])

        top_score = scores[0] if scores else 0.0
        fasta_path = _resolve_closest_match_fasta()
        closest_sequence = (
            _lookup_fasta_sequence(fasta_path, top_id) if (top_id and fasta_path) else None
        )
        # combined_v2 headers are "PoolA|row<N>", "PoolB|row<N>",
        # "AMPSphere|...", "UniProt|..." -- show the source (first field)
        # alongside the closest match.
        closest_source = (
            top_id.split("|", 1)[0] if (top_id and "|" in top_id) else None
        )

        # Novelty label
        if not scores:
            label = "novel"
            interp = "No match found in database — completely novel peptide"
        elif top_score >= 0.95:
            label = "known"
            interp = (
                f"Very high similarity ({top_score:.2f}) — "
                f"nearly identical to a known peptide in database"
            )
        elif top_score >= 0.70:
            label = "similar"
            interp = (
                f"Moderate similarity ({top_score:.2f}) — "
                f"structurally related to known peptide"
            )
        elif top_score >= 0.40:
            label = "low_similarity"
            interp = (
                f"Low similarity ({top_score:.2f}) — "
                f"distant relative of known peptide"
            )
        else:
            label = "novel"
            interp = (
                f"Very low similarity ({top_score:.2f}) — "
                f"novel peptide with minimal database overlap"
            )

        # Rule: for short peptides, mark them as Known only if the entire
        # sequence matches exactly. BLAST's own cutoff-based label is
        # unreliable at this length (blastp-short/PAM30/word_size 2 with
        # evalue 10 is loose enough that a >=0.95 top hit doesn't
        # guarantee a true whole-sequence copy, and can even pick a
        # different source than the one actually holding the identical
        # copy -- the "badge showed PoolA|row552 while the identical copy
        # was PoolB|row14" case this fixes). Overrides label/identity/
        # closest_match only for the exact-match case; BLAST's own
        # all_scores/db_exists/etc. are untouched either way.
        if len(sequence) < SHORT_PEPTIDE_LEN_THRESHOLD:
            checked, identical = _screen_identical_match(sequence)
            if not checked:
                return _empty(
                    "Exact-match corpus unavailable for short-peptide check "
                    f"(sequence shorter than {SHORT_PEPTIDE_LEN_THRESHOLD} aa)"
                )
            if identical:
                label = "known"
                top_score = 1.0
                top_id = identical["id"]
                closest_sequence = sequence.upper()
                closest_source = identical["source"]
                interp = (
                    f"Exact whole-sequence match in {closest_source} "
                    f"({top_id}) -- short peptide ({len(sequence)} aa), identity 1.0"
                )
            elif label == "known":
                label = "similar"
                interp = (
                    f"Stepped down from 'known' to 'similar': short peptide "
                    f"({len(sequence)} aa) has a high-scoring BLAST hit "
                    "but no exact whole-sequence match in the combined database"
                )

        return {
            "similarity_score": round(top_score, 4),
            "all_scores": scores,
            "novelty_label": label,
            "interpretation": interp,
            "blast_available": True,
            "db_exists": True,
            "error": None,
            "closest_match_id": top_id,
            "closest_match_sequence": closest_sequence,
            "closest_match_source": closest_source,
        }

    except subprocess.TimeoutExpired:
        return _empty("BLAST timed out after 30 seconds")
    except Exception as e:
        return _empty(str(e))
    finally:
        for path in (query_path, out_path):
            if path:
                try:
                    os.unlink(path)
                except Exception:
                    pass


def _screen_identical_match(sequence: str) -> tuple[bool, dict | None]:
    """Looks up whether `sequence` is an exact whole-sequence match
    against the combined corpus (Pool A, Pool B, AMPSphere,
    UniProt), by reusing backend.novelty_screen.containment()'s
    "identical" field -- the same per-source exact-match check the
    post-generation screen already computes (load_resources() caches the
    parsed corpus at module level, so this does not add a second index;
    it's the same cache screen() already warms).

    Returns (checked, match). checked is False only when the corpus
    itself (combined_v2.faa) couldn't be read -- callers must fail closed
    in that case, never trust the BLAST-cutoff label. When checked is
    True, match is the first identical-match dict ({"id", "source"}) if
    any source has one, else None (genuinely no exact match). Never
    raises -- a failure to even import/call the screening module counts
    as "could not check" (checked=False), same as a missing fasta.
    """
    try:
        from .novelty_screen import containment, load_resources

        resources = load_resources()
        if resources.get("fasta_problem"):
            return False, None

        result = containment(sequence, resources)
        identical = result.get("identical")
        if not identical:
            return True, None
        # identical is {source: {"id", "source"}, ...} -- a query
        # identical in more than one source is rare but not impossible;
        # which to prefer isn't specified, so the first
        # (dict insertion order, i.e. whichever source's record the
        # corpus scan reached first) is the least surprising choice.
        first_source = next(iter(identical))
        return True, identical[first_source]
    except Exception:
        return False, None


def _resolve_closest_match_fasta() -> str | None:
    """{BLAST_DB_PATH}.fasta is the primary location _lookup_fasta_sequence
    reads from; falls back to COMBINED_V2_FASTA_FALLBACK if that's
    missing. Returns None if neither exists --
    callers must treat that as "sequence unresolvable", not "no hit"."""
    primary = f"{BLAST_DB_PATH}.fasta"
    if os.path.exists(primary):
        return primary
    if os.path.exists(COMBINED_V2_FASTA_FALLBACK):
        return COMBINED_V2_FASTA_FALLBACK
    return None


def _lookup_fasta_sequence(fasta_path: str, header_id: str) -> str | None:
    """Resolve a BLAST sseqid (e.g. 'known_42') back to its sequence text
    by reading the same FASTA file the BLAST DB was built from."""
    if not header_id or not os.path.exists(fasta_path):
        return None
    try:
        with open(fasta_path) as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if line.startswith(">") and line[1:].strip() == header_id:
                return lines[i + 1].strip() if i + 1 < len(lines) else None
    except Exception:
        return None
    return None


def _empty(error: str) -> dict:
    return {
        "similarity_score": None,
        "all_scores": [],
        "novelty_label": "unknown",
        "interpretation": error,
        "blast_available": _check_blast_available(),
        "db_exists": _db_exists(),
        "error": error,
        "closest_match_id": None,
        "closest_match_sequence": None,
        "closest_match_source": None,
    }


if __name__ == "__main__":
    print(f"BLAST available:    {_check_blast_available()}")
    print(f"makeblastdb:        {_check_makeblastdb_available()}")
    print(f"DB exists:          {_db_exists()}")

    if not _db_exists():
        print("Building DB...")
        build_blast_db()

    result = assess_novelty("GIGKFLHSAKKFGKAFVGEIMNS")
    print(f"Test sequence similarity: {result['similarity_score']}")
    print(f"Novelty: {result['novelty_label']}")
    print(f"Interpretation: {result['interpretation']}")
