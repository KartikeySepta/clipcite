"""
Tests for the claims pipeline fixes — offline, no network, no LLM, no embedding model.

  python3 -m pytest rag/tests/test_claims_fixes.py -v

Embeddings are a fixed text -> vector table, and every LLM call is a stub.
"""

import json
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

RAG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAG))

try:
    import sentence_transformers  # noqa: F401
except Exception:  # not installed, or broken install: the tests never load a real model
    _st = types.ModuleType("sentence_transformers")
    _st.SentenceTransformer = object
    sys.modules["sentence_transformers"] = _st

import core.config as config
import knowledge.claim_clusterer as cc
import knowledge.claim_extractor as ce
import knowledge.synthesizer as sy
from core.models import TranscriptChunk
from knowledge.density import compute_density


def _no_real_llm(*a, **k):
    raise AssertionError("a test reached a real LLM call; stub it")


# Every LLM hook these modules use starts out refusing; each test installs its own stub.
ce.call_gemini = sy.call_gemini = cc._call_gemini = _no_real_llm


class _TableModel:
    def __init__(self, table):
        self.table = table

    def encode(self, texts, show_progress_bar=False):
        return np.array([self.table[t] for t in texts], dtype=float)


def _unit(deg):
    r = np.radians(deg)
    return np.array([np.cos(r), np.sin(r), 0.0])


def _use_vectors(table):
    cc._model = _TableModel(table)


class _Adjudicator:
    """Swap claim_clusterer.adjudicate_merge for a stub; records every pair asked."""

    def __init__(self, verdict):
        self.verdict, self.asked = verdict, []

    def __call__(self, a, b, ca="", cb=""):
        self.asked.append(frozenset((a, b)))
        return self.verdict(a, b), "", False

    def __enter__(self):
        self.original, cc.adjudicate_merge = cc.adjudicate_merge, self
        return self

    def __exit__(self, *exc):
        cc.adjudicate_merge = self.original


# ─── 1, 2, 10: claim extraction ───────────────────────────────────────────────

def _chunk(i, vid="vidA"):
    return TranscriptChunk(chunk_id=f"{vid}_c{i:04d}", workspace_id="w", video_id=vid, video_title="",
                           channel="", start_seconds=i * 60, end_seconds=i * 60 + 70, is_estimated=True,
                           nearest_chapter_title=None, text=f"text {vid} {i}", chunk_index=i,
                           content_hash=f"h{vid}{i}")


def _claim_json(text, chunk_id):
    return {"claim": text, "claim_type": "fact", "stance": "neutral",
            "evidence": [{"chunk_id": chunk_id, "evidence_text": "x"}]}


def _honest(prompt):
    import re
    ids = re.findall(r'chunk_id: "([^"]+)"', prompt)
    return json.dumps([_claim_json(f"claim from {i}", i) for i in ids])


def test_evidence_must_cite_a_chunk_from_this_batch_not_just_the_corpus():
    ce.call_gemini = _honest
    chunks = [_chunk(i) for i in range(5)]
    _, _, cache, _ = ce.extract_claims_for_chunks(chunks, batch_size=5, cache={})

    chunks.append(_chunk(5))
    ce.call_gemini = lambda p: json.dumps([_claim_json("really from c0005", "vidA_c0004")])
    _, rejections, cache, _ = ce.extract_claims_for_chunks(chunks, batch_size=5, cache=cache)

    assert [c["claim"] for c in cache["hvidA4"]] == ["claim from vidA_c0004"]
    assert any("vidA_c0004" in r["reason"] for r in rejections)


def test_unparseable_reply_is_not_cached_and_is_retried():
    ce.call_gemini = lambda p: "Sorry, I can't help with that."
    chunks = [_chunk(0)]
    _, _, cache, stats = ce.extract_claims_for_chunks(chunks, batch_size=5, cache={})
    assert "hvidA0" not in cache
    assert stats["failed_batches"] == 1

    calls = []
    ce.call_gemini = lambda p: calls.append(p) or _honest(p)
    claims, _, cache, stats = ce.extract_claims_for_chunks(chunks, batch_size=5, cache=cache)
    assert len(calls) == 1 and stats["failed_batches"] == 0
    assert [c["claim"] for c in claims] == ["claim from vidA_c0000"]


def test_json_object_instead_of_array_counts_as_a_failure():
    ce.call_gemini = lambda p: json.dumps({"claims": []})
    _, _, cache, stats = ce.extract_claims_for_chunks([_chunk(0)], batch_size=5, cache={})
    assert cache == {} and stats["failed_batches"] == 1


def test_chunk_with_zero_claims_is_cached_as_empty():
    ce.call_gemini = lambda p: "[]"
    _, _, cache, stats = ce.extract_claims_for_chunks([_chunk(0)], batch_size=5, cache={})
    assert cache == {"hvidA0": []} and stats["failed_batches"] == 0


def test_llm_error_mid_run_keeps_earlier_batches_in_the_callers_cache():
    n = {"calls": 0}

    def dies_on_third(prompt):
        n["calls"] += 1
        if n["calls"] == 3:
            raise RuntimeError("429")
        return _honest(prompt)

    ce.call_gemini = dies_on_third
    cache = {}
    try:
        ce.extract_claims_for_chunks([_chunk(i, "vidB") for i in range(15)], batch_size=5, cache=cache)
        raise AssertionError("expected the LLM error to propagate")
    except RuntimeError:
        pass
    assert len(cache) == 10


def test_cli_extract_saves_the_cache_even_when_the_llm_fails():
    import cli
    root = Path(_tmpdir())
    (root / "w").mkdir(parents=True)
    from dataclasses import asdict
    (root / "w" / "chunks.json").write_text(json.dumps([asdict(_chunk(i)) for i in range(10)]))
    old_dir, config.WORKSPACES_DIR = config.WORKSPACES_DIR, str(root)
    ce.WORKSPACES_DIR = str(root)
    n = {"calls": 0}

    def dies_on_second(prompt):
        n["calls"] += 1
        if n["calls"] == 2:
            raise RuntimeError("429")
        return _honest(prompt)

    ce.call_gemini = dies_on_second
    try:
        cli.cmd_extract_claims(types.SimpleNamespace(workspace_id="w"))
        raise AssertionError("expected the LLM error to propagate")
    except RuntimeError:
        pass
    finally:
        config.WORKSPACES_DIR = ce.WORKSPACES_DIR = old_dir
    assert len(json.loads((root / "w" / "claims_cache.json").read_text())) == 5


def test_empty_or_blank_claim_text_is_rejected():
    raw = json.dumps([_claim_json("", "vidA_c0000"), _claim_json("   ", "vidA_c0000"),
                      {**_claim_json("x", "vidA_c0000"), "claim": None},
                      _claim_json("real claim", "vidA_c0000")])
    accepted, rejected = ce.parse_and_validate_claims(raw, {"vidA_c0000"}, "vidA")
    assert [c.claim for c in accepted] == ["real claim"]
    assert sum("empty claim text" in r["reason"] for r in rejected) == 3


# ─── 4: clustering ────────────────────────────────────────────────────────────

def _claims(spec):
    """spec: list of (claim_id, video_id)."""
    return [{"claim_id": cid, "claim": cid, "video_id": vid} for cid, vid in spec]


def _partition(claims, **kw):
    _, summaries, stats = cc.cluster_claims(claims, **kw)
    return sorted(sorted(s["member_claim_ids"]) for s in summaries), stats


def test_complete_link_never_chains_dissimilar_claims():
    # A~B and B~C are each above 0.92, A~C is not: A and C must never share a cluster.
    _use_vectors({"A": _unit(0), "B": _unit(20), "C": _unit(38)})
    for order in (["A", "B", "C"], ["C", "B", "A"], ["B", "A", "C"], ["A", "C", "B"]):
        parts, _ = _partition(_claims([(x, "v") for x in order]))
        assert not any({"A", "C"} <= set(p) for p in parts), (order, parts)


def test_no_centroid_drift():
    # Each claim is 15 degrees past the previous one (cos .966): a running centroid would
    # swallow them all; complete link keeps every pair in a cluster at/above the threshold.
    table = {f"x{i}": _unit(15 * i) for i in range(8)}
    _use_vectors(table)
    _, summaries, _ = cc.cluster_claims(_claims([(k, "v") for k in table]))
    for s in summaries:
        E = np.array([table[m] for m in s["member_claim_ids"]])
        assert (E @ E.T).min() >= cc.SAME_VIDEO_MERGE_THRESHOLD - 1e-9


def test_result_does_not_depend_on_input_order():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((6, 16))
    table, spec = {}, []
    for g in range(6):           # 6 topics, 5 near-duplicates each, spread over 3 videos
        for k in range(5):
            cid = f"v{k % 3}_c{g:02d}{k}_claim0"
            table[cid] = base[g] + 0.15 * rng.standard_normal(16)
            spec.append((cid, f"v{k % 3}"))
    _use_vectors(table)
    claims = _claims(spec)

    def same_topic(a, b):
        return a.split("_c")[1][:2] == b.split("_c")[1][:2]

    with _Adjudicator(same_topic):
        a0, s0, stats = cc.cluster_claims(claims, adjudicate=True)
        reference = {c["claim_id"]: cid for c, cid in zip(claims, a0)}
        for seed in range(20):
            shuffled = claims[:]
            random.Random(seed).shuffle(shuffled)
            a, s, _ = cc.cluster_claims(shuffled, adjudicate=True)
            assert {c["claim_id"]: cid for c, cid in zip(shuffled, a)} == reference
            assert s == s0
    assert stats["within_auto_merges"] > 0 and stats["cross_merges"] > 0, "test must not be vacuous"


def test_one_approved_cross_video_pair_does_not_let_others_in_unasked():
    _use_vectors({"A1": _unit(0), "B1": _unit(10), "B2": _unit(20), "A2": _unit(-15)})
    with _Adjudicator(lambda a, b: {a, b} == {"A1", "B1"}) as judge:
        parts, stats = _partition(_claims([("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A")]),
                                  adjudicate=True)
    # Same-video duplicates still merge; no cross-video merge, since not every pair said yes.
    assert parts == [["A1", "A2"], ["B1", "B2"]]
    assert len(judge.asked) == len(set(judge.asked)), "a pair was adjudicated twice"
    assert stats["cross_merges"] == 0


def test_cross_video_merge_needs_every_cross_pair_approved():
    _use_vectors({"A1": _unit(0), "B1": _unit(10), "B2": _unit(20), "A2": _unit(-15)})
    with _Adjudicator(lambda a, b: True) as judge:
        parts, stats = _partition(_claims([("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A")]),
                                  adjudicate=True)
    assert parts == [["A1", "A2", "B1", "B2"]]
    assert set(judge.asked) == {frozenset(p) for p in
                                [("A1", "B1"), ("A1", "B2"), ("A2", "B1"), ("A2", "B2")]}


def test_same_video_duplicate_merges_even_when_a_closer_cross_video_claim_is_rejected():
    X = np.array([1.0, 0, 0])
    P = np.array([0.97, np.sqrt(1 - 0.97 ** 2), 0])            # other video, closest to X
    Q = np.array([0.95, 0, np.sqrt(1 - 0.95 ** 2)])            # same video as X
    _use_vectors({"X": X, "P": P, "Q": Q})
    with _Adjudicator(lambda a, b: False):
        parts, _ = _partition(_claims([("P", "B"), ("Q", "A"), ("X", "A")]), adjudicate=True)
    assert parts == [["P"], ["Q", "X"]]


def test_adjudicate_off_never_merges_across_videos():
    _use_vectors({"A": _unit(0), "B": _unit(1)})
    parts, stats = _partition(_claims([("A", "v1"), ("B", "v2")]))
    assert parts == [["A"], ["B"]] and stats["cross_adjudications"] == 0


# ─── 5: synthesis ─────────────────────────────────────────────────────────────

def test_relationship_parser_accepts_ids_wrapped_in_punctuation():
    ids = {"vidA_c0001_claim0", "vid-B_c0003_claim1"}
    for note in ["Both (vidA_c0001_claim0) and (vid-B_c0003_claim1) say X.",
                 "Claim 'vidA_c0001_claim0' matches \"vid-B_c0003_claim1\".",
                 "vidA_c0001_claim0; vid-B_c0003_claim1 agree"]:
        rel, _ = sy.parse_relationship_response(
            json.dumps({"relationship": "agreement", "synthesis_note": note}), ids)
        assert rel == "agreement"


def test_relationship_parser_still_rejects_an_unknown_id():
    try:
        sy.parse_relationship_response(json.dumps(
            {"relationship": "agreement", "synthesis_note": "(vidC_c0009_claim3) agrees"}),
            {"vidA_c0001_claim0"})
        raise AssertionError("should have raised")
    except ValueError as e:
        assert "vidC_c0009_claim3" in str(e)


def _synth_workspace(root):
    ws = root / "w"
    ws.mkdir(parents=True)
    claims = [
        {"claim_id": "vidA_c0001_claim0", "video_id": "vidA", "claim": "sleep 8 hours", "stance": "support",
         "evidence": [{"chunk_id": "vidA_c0001", "evidence_text": ""}]},
        {"claim_id": "vidB_c0003_claim0", "video_id": "vidB", "claim": "sleep eight hours", "stance": "support",
         "evidence": [{"chunk_id": "vidB_c0003", "evidence_text": ""}]},
        {"claim_id": "vidA_c0002_claim0", "video_id": "vidA", "claim": "coffee late is bad", "stance": "support",
         "evidence": [{"chunk_id": "vidA_c0002", "evidence_text": ""}]},
        {"claim_id": "vidB_c0004_claim0", "video_id": "vidB", "claim": "avoid coffee after noon",
         "stance": "support", "evidence": [{"chunk_id": "vidB_c0004", "evidence_text": ""}]},
    ]
    clusters = [{"cluster_id": "cluster_0000", "size": 2,
                 "member_claim_ids": ["vidA_c0001_claim0", "vidB_c0003_claim0"]},
                {"cluster_id": "cluster_0001", "size": 1, "member_claim_ids": ["vidA_c0002_claim0"]},
                {"cluster_id": "cluster_0002", "size": 1, "member_claim_ids": ["vidB_c0004_claim0"]}]
    videos = [{"video_id": "vidA", "channel": "@same"}, {"video_id": "vidB", "channel": "@same"}]
    (ws / "claims.json").write_text(json.dumps(claims))
    (ws / "clusters.json").write_text(json.dumps(clusters))
    (ws / "videos.json").write_text(json.dumps(videos))
    _use_vectors({"sleep 8 hours": _unit(0), "sleep eight hours": _unit(5),
                  "coffee late is bad": _unit(90), "avoid coffee after noon": _unit(95)})
    return ws


def test_one_failed_cluster_call_does_not_stop_themes_from_being_written():
    root = Path(_tmpdir())
    ws = _synth_workspace(root)
    old_dir, sy.WORKSPACES_DIR = sy.WORKSPACES_DIR, str(root)

    def flaky(prompt):
        if "sleep" in prompt and "8 hours" in prompt and "coffee" not in prompt:
            raise RuntimeError("429")
        return json.dumps({"relationship": "agreement", "synthesis_note": "same"})

    sy.call_gemini = flaky
    try:
        results, themes, failed = sy.run_synthesis_for_workspace("w")
    finally:
        sy.WORKSPACES_DIR = old_dir
    assert (ws / "cross_source_themes.json").exists()
    assert len(themes) == 2 and failed >= 1
    assert results[0].relationship == sy.UNCLASSIFIED
    # Two videos from one channel are one channel, not two.
    assert results[0].unique_channels == 1


def test_synthesize_is_not_cached_when_a_relationship_call_failed():
    import cli
    root = Path(_tmpdir())
    ws = _synth_workspace(root)
    old_dir = config.WORKSPACES_DIR
    config.WORKSPACES_DIR = sy.WORKSPACES_DIR = str(root)
    try:
        def rate_limited(prompt):
            raise RuntimeError("429")

        sy.call_gemini = rate_limited
        cli.cmd_synthesize(types.SimpleNamespace(workspace_id="w", force=False))
        assert not (ws / ".synthesis.sig").exists()
        sy.call_gemini = lambda p: json.dumps({"relationship": "agreement", "synthesis_note": "same"})
        cli.cmd_synthesize(types.SimpleNamespace(workspace_id="w", force=False))
        assert (ws / ".synthesis.sig").exists()
    finally:
        config.WORKSPACES_DIR = sy.WORKSPACES_DIR = old_dir


# ─── 8: density ───────────────────────────────────────────────────────────────

def test_density_counts_claims_not_evidence_references():
    videos = [{"video_id": "v1", "duration_seconds": 600}]
    chunks = [{"chunk_id": f"v1_c{i}", "video_id": "v1", "start_seconds": i * 60.0,
               "end_seconds": i * 60.0 + 60} for i in range(3)]
    claim = {"claim_id": "a", "video_id": "v1",
             "evidence": [{"chunk_id": f"v1_c{i}", "evidence_text": "x"} for i in range(3)]}
    assert compute_density(videos, chunks, [claim])[0]["claim_count"] == 1


# ─── 11: ingest ───────────────────────────────────────────────────────────────

def _tmpdir():
    import tempfile
    return tempfile.mkdtemp(prefix="claims_fixes_")


def _raw(root, name, transcript, vid="vidA"):
    p = Path(root) / name
    p.write_text(json.dumps([{"metadata": {"video_id": vid, "title": "T", "channel": "@c",
                                           "duration_seconds": 120},
                              "transcript": transcript}]))
    return str(p)


def _ingest(root, raw):
    import cli
    old_dir, config.WORKSPACES_DIR = config.WORKSPACES_DIR, str(root)
    try:
        cli.cmd_ingest(types.SimpleNamespace(raw_path=raw, workspace_id="w"))
    finally:
        config.WORKSPACES_DIR = old_dir
    return json.loads((Path(root) / "w" / "chunks.json").read_text())


def test_reingesting_a_retranscribed_video_replaces_its_chunks():
    root = _tmpdir()
    _ingest(root, _raw(root, "a.json", "[00:00] Speaker 1: the old wording of this transcript."))
    chunks = _ingest(root, _raw(root, "b.json", "[00:00] Speaker 1: a brand new transcript text."))
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "duplicate chunk_ids"
    assert all("old wording" not in c["text"] for c in chunks), "stale text kept"
    assert len(json.loads((Path(root) / "w" / "videos.json").read_text())) == 1


def test_reingesting_an_unchanged_video_is_a_noop_and_keeps_other_videos():
    root = _tmpdir()
    _ingest(root, _raw(root, "a.json", "[00:00] Speaker 1: video a says one thing.", vid="vidA"))
    first = _ingest(root, _raw(root, "b.json", "[00:00] Speaker 1: video b says another.", vid="vidB"))
    again = _ingest(root, _raw(root, "b2.json", "[00:00] Speaker 1: video b says another.", vid="vidB"))
    assert first == again
    assert {c["video_id"] for c in again} == {"vidA", "vidB"}


def test_empty_transcript_makes_ingest_exit_nonzero_and_write_nothing():
    root = _tmpdir()
    raw = _raw(root, "empty.json", "")
    proc = subprocess.run([sys.executable, str(RAG / "cli.py"), "ingest", raw, "w"],
                          cwd=root, capture_output=True, text=True)
    assert proc.returncode != 0
    assert not (Path(root) / config.WORKSPACES_DIR / "w" / "chunks.json").exists()


def test_atomic_write_leaves_the_old_file_intact_on_failure():
    import cli
    root = Path(_tmpdir())
    target = root / "videos.json"
    cli._write_json_atomic(target, [{"video_id": "ok"}])
    try:
        cli._write_json_atomic(target, [{"video_id": object()}])   # not serializable mid-write
        raise AssertionError("should have raised")
    except TypeError:
        pass
    assert json.loads(target.read_text()) == [{"video_id": "ok"}]
    assert [p.name for p in root.iterdir()] == ["videos.json"], "temp file left behind"


if __name__ == "__main__":
    failed = 0
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
