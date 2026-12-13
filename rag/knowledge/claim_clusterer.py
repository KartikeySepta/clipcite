"""
STEP 11: CLAIM CLUSTERING

Groups claims that express the same idea in different words, using the exact same
tool as Step 4 (embeddings + cosine similarity) — just pointed at claim text instead
of transcript chunk text.

This ALSO catches something we found by accident in Step 3: when chunks overlap
(by design, from Step 2), the same sentence can get extracted as a claim twice —
once from each overlapping chunk. Clustering merges those back into one claim
with multiple evidence references, instead of double-counting them as "2 sources agree".

Original claims are NEVER modified or deleted — clustering only ADDS a cluster_id
to each one, and separately records which claims belong to which cluster.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.config import WORKSPACES_DIR, EMBEDDING_MODEL, CROSS_VIDEO_ADJUDICATION_FLOOR

# Same-video claims at/above this cosine are auto-merged, no LLM. True duplicates from chunk
# overlap score near 1.0; 0.87 merged distinct steps of one argument.
SAME_VIDEO_MERGE_THRESHOLD = 0.92

_model = None
_emb_cache: dict = {}
_emb_cache_model = None


def get_model():
    """Load the embedding model once and reuse it (loading is the slow part)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_normalized(texts: list[str]) -> np.ndarray:
    """Unit-length embeddings, one row per text, so E @ E.T is every cosine at once.

    Remembers the previous call's texts, so `synthesize` reuses what `cluster` computed when
    both run in one process (cli add, the API pipeline). Only one call's worth is kept, so
    the long-running API process does not grow with every workspace.
    """
    global _emb_cache, _emb_cache_model
    model = get_model()
    cache = _emb_cache if model is _emb_cache_model else {}
    missing = [t for t in dict.fromkeys(texts) if t not in cache]
    if missing:
        E = np.asarray(model.encode(missing, show_progress_bar=False), dtype=np.float32).reshape(len(missing), -1)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        cache.update(zip(missing, E))
    _emb_cache, _emb_cache_model = {t: cache[t] for t in texts}, model
    return np.array([cache[t] for t in texts])


def _call_gemini(prompt: str) -> str:
    """Delegates to the centralized wrapper (per-task routing + fallback, core/llm.py)."""
    from core.llm import generate_content
    return generate_content(prompt, task="adjudication")


def adjudicate_merge(claim_a: str, claim_b: str, context_a: str = "", context_b: str = "") -> tuple[bool, str, bool]:
    """
    Ask the LLM whether two claims assert the SAME checkable thing and should merge.

    The bar is deliberately strict: merge ONLY if same assertion, same subject, AND same
    scope/reference population/timeframe. Claims that are merely topically similar — or that
    quote different reference populations (e.g. "global, all ages" vs "adults only") — must
    stay separate. Optional surrounding chunk text is provided because scope often lives in
    the context, not the claim sentence itself.

    Returns (should_merge, reason, errored):
      - errored=False → a REAL verdict from the model (merge True/False is trustworthy).
      - errored=True  → we could NOT get a verdict (LLM/all-providers failure, or unparseable
                        output). merge is forced False (conservative), but the caller MUST
                        count this separately — it is NOT a genuine "these claims differ".
    """
    ctx_a = f'\nContext for A: "{context_a}"' if context_a else ""
    ctx_b = f'\nContext for B: "{context_b}"' if context_b else ""
    prompt = f"""You decide whether two claims extracted from videos express the SAME single
checkable assertion (and should be MERGED into one cluster) or are DIFFERENT assertions
that must stay SEPARATE.

SCOPE RUBRIC (strict): Merge ONLY if they assert the same fact about the same subject AND
the same scope — same reference population, region/country, timeframe, and units. If they
differ in ANY of those — even when topically similar, sharing numbers, or clearly related —
do NOT merge. Two claims reporting a similar finding for DIFFERENT populations or regions
are a distinct synthesis category (they may agree or corroborate at the synthesis layer),
but they are NOT the same claim and must not be collapsed into one.
Examples of NON-merges:
  - "ADHD affects 5-8% of the global population (all ages)" vs "~4% of adults have ADHD"
    (different reference population: all-ages global vs adults).
  - "adult ADHD prevalence in Canada is ~4.4%" vs "~4% of US adults have ADHD"
    (same metric, DIFFERENT region).

Claim A: "{claim_a}"{ctx_a}
Claim B: "{claim_b}"{ctx_b}

Return ONLY JSON, no markdown fences: {{"merge": true or false, "reason": "one sentence"}}"""

    # 1) The LLM call itself. A failure here is INFRA (rate limits / all providers exhausted),
    #    not a judgment — surface it as errored, never as a genuine no-merge.
    try:
        raw = _call_gemini(prompt).strip()
    except Exception as e:
        return False, f"INFRA FAILURE (no verdict obtained): {e}", True

    # 2) Parsing the model's reply. Unparseable = we still didn't get a real verdict.
    try:
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw.strip())
        return bool(parsed.get("merge", False)), str(parsed.get("reason", "")), False
    except Exception as e:
        return False, f"UNPARSEABLE model reply (no verdict): {e}", True


def cluster_claims(
    claims: list[dict],
    adjudicate: bool = False,
    context_by_claim_id: dict | None = None,
    provenance_by_claim_id: dict | None = None,
    same_video_threshold: float = SAME_VIDEO_MERGE_THRESHOLD,
    cross_floor: float = CROSS_VIDEO_ADJUDICATION_FLOOR,
):
    """
    Complete-link clustering with union-find. The result depends only on the SET of claims,
    never on their order: claims are put in claim_id order first and candidate pairs are
    processed strongest-first with index tie-breaks.

    A merge of two groups happens only if EVERY pair in the merged group is approved, so a
    chain A~B~C never pulls in A and C when A and C are not alike:
      - same-video pair:  approved iff cosine >= same_video_threshold (no LLM)
      - cross-video pair: approved iff cosine >= cross_floor AND the LLM says merge for
                          THAT pair (asked once per pair; never inherited from another pair)

    Pass 1 joins same-video duplicates. Pass 2 (only with adjudicate=True) tries each claim's
    single most similar other-video claim, which keeps LLM calls near one per claim.

    Returns (cluster_assignments, cluster_summaries, stats) in the caller's claim order.
    """
    context_by_claim_id = context_by_claim_id or {}
    provenance_by_claim_id = provenance_by_claim_id or {}
    stats = {"within_auto_merges": 0, "cross_adjudications": 0, "cross_merges": 0,
             "adjudication_errors": 0}   # errors are LLM/infra failures, NOT no-merge verdicts
    if not claims:
        return [], [], stats

    order = sorted(range(len(claims)), key=lambda i: (claims[i]["claim_id"], claims[i]["claim"]))
    cl = [claims[i] for i in order]
    n = len(cl)
    vids = np.array([provenance_by_claim_id.get(c["claim_id"]) or c.get("video_id") or ""
                     for c in cl])
    E = embed_normalized([c["claim"] for c in cl])
    S = E @ E.T
    same = vids[:, None] == vids[None, :]

    parent = list(range(n))
    members = {i: [i] for i in range(n)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(ra, rb):
        if rb < ra:
            ra, rb = rb, ra
        parent[rb] = ra
        members[ra].extend(members.pop(rb))

    verdicts = {}

    def llm_approves(i, j):
        key = (min(i, j), max(i, j))
        if key not in verdicts:
            stats["cross_adjudications"] += 1
            merge, _reason, errored = adjudicate_merge(
                cl[i]["claim"], cl[j]["claim"],
                context_by_claim_id.get(cl[i]["claim_id"], ""),
                context_by_claim_id.get(cl[j]["claim_id"], ""),
            )
            stats["adjudication_errors"] += errored
            verdicts[key] = merge
        return verdicts[key]

    def try_merge(i, j, ask_llm):
        ra, rb = find(i), find(j)
        if ra == rb:
            return False
        ga, gb = members[ra], members[rb]
        sub = S[np.ix_(ga, gb)]
        sv = same[np.ix_(ga, gb)]
        if (sub[sv] < same_video_threshold).any() or (sub[~sv] < cross_floor).any():
            return False
        if (~sv).any():
            if not ask_llm:
                return False
            # Strongest pairs first: a "no" there stops before spending calls on the rest.
            for x, y in sorted(np.argwhere(~sv).tolist(), key=lambda p: (-sub[p[0], p[1]], p[0], p[1])):
                if not llm_approves(ga[x], gb[y]):
                    return False
        union(ra, rb)
        return True

    def strongest_first(pairs):
        return sorted(pairs, key=lambda p: (-S[p[0], p[1]], p[0], p[1]))

    same_pairs = np.argwhere(np.triu(same & (S >= same_video_threshold), 1)).tolist()
    for i, j in strongest_first(same_pairs):
        stats["within_auto_merges"] += try_merge(i, j, ask_llm=False)

    if adjudicate:
        cross_S = np.where(same, -np.inf, S)
        best = cross_S.argmax(axis=1)
        cross_pairs = {(min(i, int(j)), max(i, int(j))) for i, j in enumerate(best)
                       if cross_S[i, j] >= cross_floor}
        for i, j in strongest_first(cross_pairs):
            stats["cross_merges"] += try_merge(i, j, ask_llm=True)

    # Cluster ids follow claim_id order, so they are stable across input orders too.
    cluster_of_root = {}
    for i in range(n):
        cluster_of_root.setdefault(find(i), f"cluster_{len(cluster_of_root):04d}")
    assignments = [None] * n
    for pos, i in enumerate(order):
        assignments[i] = cluster_of_root[find(pos)]
    cluster_summaries = [
        {"cluster_id": cid, "size": len(members[root]),
         "member_claim_ids": [cl[m]["claim_id"] for m in sorted(members[root])]}
        for root, cid in cluster_of_root.items()
    ]
    return assignments, cluster_summaries, stats


def run_clustering_for_workspace(workspace_id: str, adjudicate: bool = True):
    claims_path = Path(WORKSPACES_DIR) / workspace_id / "claims.json"
    with open(claims_path) as f:
        claims = json.load(f)

    # Build claim_id -> source-chunk text, so the gray-zone adjudicator can see the scope/
    # reference-population context that often lives in the surrounding text, not the claim itself.
    context_by_claim_id = {}
    provenance_by_claim_id = {}   # claim_id -> true source video (from evidence chunk)
    chunks_path = Path(WORKSPACES_DIR) / workspace_id / "chunks.json"
    if chunks_path.exists():
        chunk_text = {c["chunk_id"]: c["text"] for c in json.load(open(chunks_path))}
        for c in claims:
            ev = c.get("evidence") or []
            if ev:
                context_by_claim_id[c["claim_id"]] = chunk_text.get(ev[0]["chunk_id"], "")
                provenance_by_claim_id[c["claim_id"]] = ev[0]["chunk_id"].rsplit("_c", 1)[0]

    assignments, cluster_summaries, stats = cluster_claims(
        claims, adjudicate=adjudicate,
        context_by_claim_id=context_by_claim_id,
        provenance_by_claim_id=provenance_by_claim_id,
    )

    # Attach cluster_id to each claim WITHOUT touching anything else about it
    for claim, cluster_id in zip(claims, assignments):
        claim["cluster_id"] = cluster_id

    claims_out_path = Path(WORKSPACES_DIR) / workspace_id / "claims.json"
    with open(claims_out_path, "w") as f:
        json.dump(claims, f, indent=2)

    clusters_out_path = Path(WORKSPACES_DIR) / workspace_id / "clusters.json"
    with open(clusters_out_path, "w") as f:
        json.dump(cluster_summaries, f, indent=2)

    return claims, cluster_summaries, stats


if __name__ == "__main__":
    workspace_id = sys.argv[1] if len(sys.argv) > 1 else "rag_research"
    claims, clusters, stats = run_clustering_for_workspace(workspace_id)

    multi_member_clusters = [c for c in clusters if c["size"] > 1]

    print(f"{len(claims)} claims -> {len(clusters)} clusters")
    print(f"({len(multi_member_clusters)} clusters have more than 1 member — real grouping happened)")
    print(f"adjudications: cross={stats['cross_adjudications']} "
          f"| cross-merges kept={stats['cross_merges']}\n")

    for c in sorted(multi_member_clusters, key=lambda x: -x["size"]):
        print(f"--- {c['cluster_id']} ({c['size']} members) ---")
        for claim_id in c["member_claim_ids"]:
            claim_text = next(cl["claim"] for cl in claims if cl["claim_id"] == claim_id)
            print(f"  [{claim_id}] {claim_text}")
        print()