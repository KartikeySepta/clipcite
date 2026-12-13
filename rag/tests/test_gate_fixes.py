"""
Regression tests for the answer-gate audit fixes. Offline: the LLM and retrieval are stubbed.

  cd rag && python3 -m pytest tests/test_gate_fixes.py -v
"""

import json
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval.clips import find_clips, render_clips


def _chunk(cid, vid, text, score, start=10.0, end=70.0):
    return {"chunk_id": cid, "video_id": vid, "video_title": vid, "channel": vid, "text": text,
            "rerank_score": score, "start_seconds": start, "end_seconds": end}


def _run(candidates, gate_reply, videos=(), retrieve=None):
    def generate_fn(prompt, task=None):
        if "GENUINELY CONTRADICT" in prompt:
            return '{"conflicts": []}'
        return gate_reply if isinstance(gate_reply, str) else json.dumps(gate_reply)

    return find_clips("q", "ws", retrieve_fn=retrieve or (lambda q, w: candidates),
                      generate_fn=generate_fn, load_videos_fn=lambda w: list(videos))


def _answers(*chunk_ids):
    return {"verdicts": [{"chunk_id": c, "verdict": "answers", "sentence": 1} for c in chunk_ids]}


# ─── 1. Skip report comes from verdicts; unretrieved videos are "not checked" ───

def test_a_video_whose_answer_lost_its_slot_to_the_cap_is_not_skippable():
    cands = [_chunk(f"c{i}", f"v{i}", f"Take {i + 3} grams.", 10 - i) for i in range(6)]
    videos = [{"video_id": f"v{i}", "duration_seconds": 600} for i in range(6)]
    result = _run(cands, _answers(*[c["chunk_id"] for c in cands]), videos)
    assert len(result["clips"]) == 5
    assert result["skipped"]["video_ids"] == []


def test_a_video_the_gate_never_judged_is_not_checked_not_skippable():
    cands = [_chunk("a1", "vA", "Five grams.", 9.0), _chunk("b1", "vB", "I like the tub.", 8.0)]
    videos = [{"video_id": v, "duration_seconds": 600} for v in ("vA", "vB", "vC")]
    gate = {"verdicts": [{"chunk_id": "a1", "verdict": "answers", "sentence": 1},
                         {"chunk_id": "b1", "verdict": "mentions"}]}
    result = _run(cands, gate, videos)
    assert result["skipped"]["video_ids"] == ["vB"]
    assert result["not_checked"]["video_ids"] == ["vC"]
    out = render_clips(result)
    assert "1 video(s) not checked" in out
    assert "1 video(s) checked with no answering clip" in out


# ─── 2. Dedupe only same-video clips whose time ranges overlap ──────────────────

def test_the_same_words_in_two_different_videos_are_two_clips():
    cands = [_chunk("a1", "vA", "Five grams.", 9.0),
             _chunk("b1", "vB", "Most studies used five grams.", 8.0)]
    result = _run(cands, _answers("a1", "b1"))
    assert [c["video_id"] for c in result["clips"]] == ["vA", "vB"]


def test_a_short_span_inside_another_videos_span_is_not_dropped():
    cands = [_chunk("a1", "vA", "No.", 9.0), _chunk("b1", "vB", "He learned it on the piano.", 8.0)]
    result = _run(cands, _answers("a1", "b1"))
    assert len(result["clips"]) == 2


def test_overlapping_clips_from_one_video_keep_only_the_best_ranked():
    cands = [_chunk("c1", "v1", "APIs still exist.", 0.9, 240, 310),
             _chunk("c2", "v1", "Take a practical example.", 0.8, 300, 370)]
    result = _run(cands, _answers("c1", "c2"))
    assert [c["chunk_id"] for c in result["clips"]] == ["c1"]


def test_separate_moments_in_one_video_are_both_kept():
    cands = [_chunk("c1", "v1", "APIs still exist.", 0.9, 240, 310),
             _chunk("c2", "v1", "Take a practical example.", 0.8, 400, 470)]
    result = _run(cands, _answers("c1", "c2"))
    assert len(result["clips"]) == 2


# ─── 3. Fail closed ─────────────────────────────────────────────────────────────

CANDS = [_chunk("a1", "vA", "Five grams a day.", 9.0), _chunk("b1", "vB", "Three grams.", 8.0)]
VIDEOS = [{"video_id": "vA", "duration_seconds": 600}, {"video_id": "vB", "duration_seconds": 900}]


def test_valid_json_with_the_wrong_key_is_could_not_determine():
    result = _run(CANDS, {"results": [{"chunk_id": "a1", "verdict": "answers", "sentence": 1}]},
                  VIDEOS)
    assert result["gate_ran"] is False
    assert result["skipped"]["video_count"] == 0
    assert result["errors"]
    assert "could not determine" in render_clips(result).lower()


def test_a_reply_that_is_a_list_is_could_not_determine():
    result = _run(CANDS, "[]", VIDEOS)
    assert result["gate_ran"] is False


def test_verdicts_that_are_all_rejected_mean_nothing_was_checked():
    result = _run(CANDS, {"verdicts": [{"chunk_id": "nope", "verdict": "answers"}, "junk"]},
                  VIDEOS)
    assert result["gate_ran"] is False
    assert result["skipped"]["video_count"] == 0
    assert "could not determine" in render_clips(result).lower()


def test_a_chunk_the_gate_omitted_is_not_judged():
    result = _run(CANDS, {"verdicts": [{"chunk_id": "a1", "verdict": "mentions"}]}, VIDEOS)
    assert result["gate_ran"] is True
    assert result["skipped"]["video_ids"] == ["vA"]
    assert result["not_checked"]["video_ids"] == ["vB"]
    assert any("1 of 2" in e for e in result["errors"])


def test_empty_retrieval_is_could_not_determine_not_no_answer():
    result = _run([], _answers(), VIDEOS)
    assert result["gate_ran"] is False
    assert result["llm_calls"] == 0
    assert result["skipped"]["video_count"] == 0
    out = render_clips(result).lower()
    assert "could not determine" in out
    assert "no clip in this workspace answers" not in out


# ─── 5. BM25: Lucene IDF, empty corpus ──────────────────────────────────────────

def test_bm25_idf_falls_as_a_word_gets_more_common():
    from retrieval.bm25 import build_bm25_index
    chunks = [{"chunk_id": f"c{i}", "text": "the " + ("loading " if i < 30 else "") + f"u{i}"}
              for i in range(60)]
    bm25, _ = build_bm25_index(chunks)
    assert bm25.idf["u0"] > bm25.idf["loading"] > bm25.idf["the"] > 0


def test_bm25_matches_in_a_two_chunk_corpus():
    from retrieval.bm25 import bm25_search, build_bm25_index
    chunks = [{"chunk_id": "a", "text": "creatine loading phase"},
              {"chunk_id": "b", "text": "protein timing after workouts"}]
    bm25, _ = build_bm25_index(chunks)
    assert [r["chunk_id"] for r in bm25_search(bm25, chunks, "creatine loading")] == ["a"]


def test_bm25_empty_corpus_searches_to_nothing():
    from retrieval.bm25 import bm25_search, build_bm25_index
    bm25, chunks = build_bm25_index([])
    assert bm25_search(bm25, chunks, "anything") == []


# ─── 9. hybrid_search caches the index and joins is_estimated ───────────────────

def test_hybrid_search_reuses_the_index_until_chunks_json_changes():
    import tempfile
    import retrieval.bm25 as bm25_mod
    import retrieval.hybrid as hybrid

    tmp = Path(tempfile.mkdtemp())
    (tmp / "ws").mkdir()
    path = tmp / "ws" / "chunks.json"
    path.write_text(json.dumps([{"chunk_id": "c1", "video_id": "v", "text": "creatine dose",
                                 "is_estimated": True}]))
    loads = []
    saved = (hybrid.WORKSPACES_DIR, bm25_mod.WORKSPACES_DIR, hybrid.vector_search,
             hybrid.load_workspace_chunks)
    hybrid.WORKSPACES_DIR = bm25_mod.WORKSPACES_DIR = str(tmp)
    hybrid.vector_search = lambda q, workspace_id, top_k: [{"chunk_id": "c1", "text": "x"}]
    hybrid.load_workspace_chunks = lambda w: loads.append(w) or saved[3](w)
    try:
        first = hybrid.hybrid_search("creatine", "ws")
        hybrid.hybrid_search("dose", "ws")
        assert len(loads) == 1
        assert first[0]["is_estimated"] is True   # joined even though the vector copy lacks it

        path.write_text("[]")
        os.utime(path, ns=(path.stat().st_mtime_ns + 10**9,) * 2)
        hybrid.vector_search = lambda q, workspace_id, top_k: []
        assert hybrid.hybrid_search("creatine", "ws") == []   # empty corpus: no crash
        assert len(loads) == 2
    finally:
        (hybrid.WORKSPACES_DIR, bm25_mod.WORKSPACES_DIR, hybrid.vector_search,
         hybrid.load_workspace_chunks) = saved


# ─── 4. LLM retries: only transient errors, no sleep after the last try ─────────

def test_llm_retries_only_transient_errors_and_fails_fast_on_config():
    import dotenv
    import core.llm as llm

    calls, sleeps = [], []

    def call_provider(provider, *a, **k):
        calls.append(provider)
        raise llm._Transient("HTTP 503") if provider == "mistral" else RuntimeError("HTTP 401")

    saved = (dotenv.load_dotenv, llm._call_provider, llm.time.sleep, dict(os.environ))
    dotenv.load_dotenv = lambda *a, **k: None          # never read the real .env
    llm._call_provider = call_provider
    llm.time.sleep = sleeps.append
    try:
        os.environ.update(LLM_BACKEND="gemini,mistral", GEMINI_API_KEY="x", MISTRAL_API_KEY="x")
        try:
            llm.generate_content("p")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as e:
            assert "HTTP 503" in str(e)
        assert calls.count("gemini") == 1                  # permanent: tried once
        assert calls.count("mistral") == llm.MAX_RETRIES   # transient: retried
        assert len(sleeps) == llm.MAX_RETRIES - 1          # no sleep after the final try

        calls.clear()
        os.environ["LLM_BACKEND"] = "gemeni"
        try:
            llm.generate_content("p")
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert "gemeni" in str(e)
        os.environ.update(LLM_BACKEND="gemini", GEMINI_API_KEY="")
        try:
            llm.generate_content("p")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as e:
            assert "GEMINI_API_KEY" in str(e) and "None" not in str(e)
        assert calls == []
    finally:
        dotenv.load_dotenv, llm._call_provider, llm.time.sleep, env = saved
        os.environ.clear()
        os.environ.update(env)


# ─── 6. Citation parsing ────────────────────────────────────────────────────────

def _verify_citations():
    try:
        from chat.engine import verify_citations
    except Exception:   # sentence-transformers not installed; verify_citations is pure
        sys.modules.setdefault("retrieval.reranker", types.SimpleNamespace(rerank=None))
        from chat.engine import verify_citations
    return verify_citations


SOURCE_MAP = {"Source 1": {}, "Source 2": {}}


def test_timestamp_digits_are_not_source_numbers():
    check = _verify_citations()("Safe [Source 1, ~2:03] and [Source 2 at 14:05].", SOURCE_MAP)
    assert check["valid_citations"] == ["Source 1", "Source 2"]
    assert check["invalid_citations"] == []


def test_lowercase_and_parenthesised_citations_are_checked():
    verify = _verify_citations()
    assert verify("Cures cancer [source 7].", SOURCE_MAP)["invalid_citations"] == ["Source 7"]
    assert verify("Cures cancer (Source 7).", SOURCE_MAP)["invalid_citations"] == ["Source 7"]


def test_grouped_citations_still_count_every_number():
    check = _verify_citations()("Both [Source 1, 2, 4].", SOURCE_MAP)
    assert check["invalid_citations"] == ["Source 4"]


def test_grounded_answer_with_no_citations_is_not_verified():
    _verify_citations()
    import chat.engine as engine
    saved = (engine.hybrid_search, engine.rerank, engine.call_gemini)
    engine.hybrid_search = lambda q, workspace_id, top_k: []
    engine.rerank = lambda q, c, top_k: [{"chunk_id": "c1", "video_id": "v", "text": "words",
                                          "start_seconds": 0, "end_seconds": 5}]
    engine.call_gemini = lambda prompt: "Creatine is safe."
    try:
        result = engine.ask("is creatine safe?", "ws")
    finally:
        engine.hybrid_search, engine.rerank, engine.call_gemini = saved
    assert result["citation_check"]["cited_count"] == 0
    assert result["verified"] is False


# ─── 8. Watch links seek to the answering sentence ──────────────────────────────

THREE_SENTENCES = ("One two three four five. Six seven eight nine ten. "
                   "Eleven twelve thirteen fourteen fifteen.")


def _watch_url(sentence, start=100.0, end=160.0):
    cands = [_chunk("c1", "v1", THREE_SENTENCES, 0.9, start, end)]
    gate = {"verdicts": [{"chunk_id": "c1", "verdict": "answers", "sentence": sentence}]}
    return _run(cands, gate)["clips"][0]["watch_url"]


def test_watch_link_seeks_to_the_answering_sentence_minus_the_lead():
    # 10 of 15 words come before sentence 3: 100 + 10/15 * 60 = 140, minus the 3 s lead.
    assert _watch_url(3) == "https://youtu.be/v1?t=137"


def test_first_sentence_keeps_the_lead_and_clamps_at_zero():
    assert _watch_url(1) == "https://youtu.be/v1?t=97"
    assert _watch_url(1, start=1.0, end=5.0) == "https://youtu.be/v1?t=0"


# ─── 10. Missing timestamps do not crash context assembly ───────────────────────

def test_context_tolerates_a_chunk_without_timestamps():
    from retrieval.context import assemble_context
    _, source_map = assemble_context([{"chunk_id": "c1", "video_id": "v", "text": "words"}])
    assert source_map["Source 1"]["timestamp"] == "0:00–0:00"
