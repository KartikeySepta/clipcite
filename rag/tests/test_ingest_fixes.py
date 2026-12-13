"""
Tests for the ingest fixes: chunk overlap/size, transcript parsing, vector-store ids,
and validator anchoring. Offline: no network, no models (embeddings are stubbed).

  python3 -m pytest rag/tests/test_ingest_fixes.py -v
  or simply:  python3 rag/tests/test_ingest_fixes.py
"""

import contextlib
import hashlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.models import TranscriptSegment, Video
from core.security import safe_workspace_path, validate_workspace_id, validate_youtube_url
from ingestion.chunker import chunk_video, split_into_sentences
from ingestion.loader import count_words, load_videos, parse_transcript

try:
    import qdrant_client  # noqa: F401
    HAVE_QDRANT = True
except ImportError:
    HAVE_QDRANT = False


def _video(segments, duration=600):
    return Video(video_id="vidAAAAAAAA", title="t", channel="c", channel_url="", upload_date="",
                 duration_seconds=duration, view_count=0, like_count=0, segments=segments)


def _norm(text):
    return " ".join(text.split())


def _raises(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def _sentences(n, seed=0):
    """n sentences of varied length (3-60 words), like real speech."""
    rng = random.Random(seed)
    return [f"S{i:03d} " + " ".join(["w"] * rng.randint(2, 59)) + "." for i in range(n)]


# ─── 1. OVERLAP: every chunk is a contiguous span of the transcript ─────────────

def test_every_chunk_is_a_contiguous_span_of_the_transcript():
    sents = _sentences(120)
    # Spread over several segments, with a sentence cut across each boundary.
    words = " ".join(sents).split(" ")
    segs = [TranscriptSegment(i * 60.0, (i + 1) * 60.0 if i < 5 else None, None,
                              "\n".join(words[i * len(words) // 6:(i + 1) * len(words) // 6]))
            for i in range(6)]
    stream = _norm(" ".join(s.text for s in segs))
    chunks = chunk_video(_video(segs), "ws")
    assert len(chunks) > 3
    for c in chunks:
        assert _norm(c.text) in stream, c.chunk_id


def test_next_chunk_starts_with_the_flushed_chunks_last_sentence():
    sents = [f"S{i:02d} " + " ".join(["w"] * 19) + "." for i in range(30)]   # 20 words each
    chunks = chunk_video(_video([TranscriptSegment(0.0, None, None, " ".join(sents))]), "ws")
    for prev, nxt in zip(chunks, chunks[1:]):
        last = split_into_sentences(prev.text)[-1]
        assert nxt.text.startswith(last), (prev.chunk_id, last[:5], nxt.text[:5])
        assert nxt.text != prev.text   # progress: never re-emit the same chunk


def test_a_sentence_longer_than_the_target_still_makes_progress():
    text = "Short one. " + " ".join(["x"] * 1000) + ". Tail sentence here."
    chunks = chunk_video(_video([TranscriptSegment(0.0, None, None, text)]), "ws")
    assert 1 < len(chunks) < 20
    assert chunks[-1].text.endswith("Tail sentence here.")


# ─── 2. HARD SIZE CAP + non-Latin sentence ends ─────────────────────────────────

def test_unpunctuated_text_is_cut_to_the_cap():
    chunks = chunk_video(_video([TranscriptSegment(0.0, None, None, " ".join(["word"] * 1200))]), "ws")
    assert len(chunks) > 1
    assert max(count_words(c.text) for c in chunks) <= 2 * 180


def test_no_chunk_exceeds_twice_the_target():
    rng = random.Random(1)
    sents = [" ".join(["w"] * rng.choice([5, 14, 30, 89, 90, 150, 179, 181, 400])) + "." for _ in range(80)]
    for target, overlap in ((180, 25), (50, 10), (20, 5)):
        chunks = chunk_video(_video([TranscriptSegment(0.0, None, None, " ".join(sents))]), "ws",
                             target_words=target, overlap_words=overlap)
        assert max(count_words(c.text) for c in chunks) < 2 * target, target


def test_cjk_and_devanagari_sentences_split():
    assert len(split_into_sentences("这是第一句。这是第二句！对吗？")) == 3
    assert len(split_into_sentences("यह पहला वाक्य है। यह दूसरा है।")) == 2
    assert split_into_sentences("Pi is 3.14 today. Yes.") == ["Pi is 3.14 today.", "Yes."]

    zh = "这是一个关于检索增强生成的视频。" * 300
    chunks = chunk_video(_video([TranscriptSegment(0.0, None, None, zh)]), "ws")
    assert len(chunks) > 10
    assert max(count_words(c.text) for c in chunks) < 2 * 180   # ~1 token per CJK char


# ─── 3. A sentence across a segment boundary is not cut ─────────────────────────

def test_sentence_across_segment_boundary_stays_whole():
    raw = ("[00:00] " + " ".join(["a"] * 170) + ". The single most important thing you must\n"
           "[01:20] always do is test early. Then more words follow here.")
    with contextlib.redirect_stdout(io.StringIO()):
        segs = parse_transcript(raw, 600)
    sentence = "The single most important thing you must always do is test early."
    for c in chunk_video(_video(segs), "ws"):
        if "The single most" in c.text or "test early" in c.text:
            assert sentence in _norm(c.text), c.text[-60:]


# ─── 4. TIMESTAMP FORMATS + missing duration ────────────────────────────────────

def test_three_digit_minutes_and_hours_parse():
    segs = parse_transcript("[99:59] one. [100:00] two. [1:40:05] three.")
    assert [s.start_seconds for s in segs] == [5999, 6000, 6005]
    assert [s.text for s in segs] == ["one.", "two.", "three."]


def test_duration_none_does_not_crash():
    item = {"metadata": {"video_id": "vidAAAAAAAA", "title": "t", "duration_seconds": None},
            "transcript": "[00:00] Hello there everyone. [00:30] Last words here."}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump([item], f)
    with contextlib.redirect_stdout(io.StringIO()):
        video = load_videos(f.name)[0]
    Path(f.name).unlink()
    assert video.duration_seconds == round(30 + 3 / 2.5)   # last stamp + its words at 2.5 w/s
    assert chunk_video(video, "ws")

    # videos.json saved by the old loader: last segment end None AND duration None
    old = _video([TranscriptSegment(0.0, 10.0, None, "First bit."),
                  TranscriptSegment(10.0, None, None, "Second bit here.")], duration=None)
    chunks = chunk_video(old, "ws")
    assert chunks[-1].end_seconds == round(10 + 3 / 2.5, 1)


# ─── 5. SPEECH-RATE SANITY ──────────────────────────────────────────────────────

def test_last_segment_ends_when_its_words_are_said_not_at_video_end():
    segs = parse_transcript("[00:00] Intro words here. [01:00] Thanks for watching.", 600)
    assert segs[-1].end_seconds == 60 + 3 / 2.5

    long_tail = "[00:00] " + " ".join(["w"] * 3000)   # more words than fit before the end
    assert parse_transcript(long_tail, 600)[-1].end_seconds == 600


def test_backwards_timestamps_are_clamped_and_warned():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        segs = parse_transcript("[00:10] one two three. [00:05] four five. [00:20] six.", 60)
    starts = [s.start_seconds for s in segs]
    assert starts == sorted(starts)
    assert all(s.end_seconds >= s.start_seconds for s in segs)
    assert "went backwards" in out.getvalue()


def test_impossibly_fast_speech_warns_but_does_not_fail():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        segs = parse_transcript("[00:00] " + " ".join(["w"] * 500) + " [00:10] end.", 60)
    assert len(segs) == 2
    assert "300 wpm" in out.getvalue()

    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        parse_transcript("[00:00] " + " ".join(["w"] * 25) + " [00:10] end.", 60)   # 150 wpm
    assert quiet.getvalue() == ""


# ─── 6. VECTOR STORE: per-workspace point ids, incremental indexing ─────────────

@contextlib.contextmanager
def _fake_store():
    """In-memory Qdrant with stubbed embeddings; yields (vector_store, client, embedded_texts)."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams
    import retrieval.vector_store as vs

    client = QdrantClient(":memory:")
    client.create_collection(vs.COLLECTION_NAME,
                             vectors_config=VectorParams(size=vs.VECTOR_SIZE, distance=Distance.COSINE))
    embedded = []
    vec = [1.0] + [0.0] * (vs.VECTOR_SIZE - 1)
    real = vs.embed_batch, vs.embed_query
    vs.embed_batch = lambda texts: embedded.extend(texts) or [vec for _ in texts]
    vs.embed_query = lambda q: vec
    try:
        yield vs, client, embedded
    finally:
        vs.embed_batch, vs.embed_query = real
        client.close()


def _chunk(ws, i, text=None, video="dQw4w9WgXcQ"):
    text = text or f"chunk {i}"
    return {"chunk_id": f"{video}_c{i:04d}", "workspace_id": ws, "video_id": video, "text": text,
            "content_hash": hashlib.sha256(text.encode()).hexdigest()[:16]}


def test_point_id_includes_workspace_and_content():
    if not HAVE_QDRANT:
        return
    from retrieval.vector_store import point_id
    a = _chunk("research_A", 0)
    assert point_id(a) == point_id(dict(a))
    assert point_id(a) != point_id({**a, "workspace_id": "research_B"})
    assert point_id(a) != point_id({**a, "content_hash": "different"})


def test_same_video_in_two_workspaces_does_not_overwrite():
    if not HAVE_QDRANT:
        return
    with _fake_store() as (vs, client, _):
        vs.upsert_chunks([_chunk("research_A", 0)], client=client)
        vs.upsert_chunks([_chunk("research_B", 0)], client=client)
        assert len(vs.search("x", "research_A", client=client)) == 1
        assert len(vs.search("x", "research_B", client=client)) == 1

        assert vs.delete_workspace("research_B", client=client) == 1
        assert len(vs.search("x", "research_A", client=client)) == 1
        assert client.count(vs.COLLECTION_NAME).count == 1


def test_reindex_embeds_only_new_chunks():
    if not HAVE_QDRANT:
        return
    with _fake_store() as (vs, client, embedded):
        first = [_chunk("ws", i) for i in range(5)]
        assert vs.upsert_chunks(first, client=client) == 5
        embedded.clear()

        second_video = [_chunk("ws", i, video="BBBBBBBBBBB") for i in range(3)]
        assert vs.upsert_chunks(first + second_video, client=client) == 3
        assert embedded == [c["text"] for c in second_video]
        assert vs.upsert_chunks(first + second_video, client=client) == 0
        assert client.count(vs.COLLECTION_NAME).count == 8


def test_reindex_replaces_stale_points_for_the_same_chunk():
    if not HAVE_QDRANT:
        return
    from qdrant_client.models import PointStruct
    with _fake_store() as (vs, client, _):
        # A point written by the old scheme (id from chunk_id alone) ...
        old = _chunk("ws", 0, "old text")
        client.upsert(vs.COLLECTION_NAME, points=[PointStruct(
            id=int(hashlib.sha1(old["chunk_id"].encode()).hexdigest()[:15], 16),
            vector=[1.0] + [0.0] * (vs.VECTOR_SIZE - 1), payload=old)])
        # ... and the same chunk in another workspace, which must survive.
        vs.upsert_chunks([_chunk("other", 0, "old text")], client=client)

        vs.upsert_chunks([_chunk("ws", 0, "new text")], client=client)
        hits = vs.search("x", "ws", client=client)
        assert [h["text"] for h in hits] == ["new text"]
        assert len(vs.search("x", "other", client=client)) == 1


# ─── 10. VALIDATORS: a trailing newline is not a valid id ───────────────────────

def test_trailing_newline_is_rejected():
    assert _raises(validate_workspace_id, "research\n")
    assert _raises(safe_workspace_path, tempfile.gettempdir(), "research\n")
    assert _raises(validate_youtube_url, "https://www.youtube.com/watch?v=dQw4w9WgXcQ%0A")
    assert validate_workspace_id("research") == "research"

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scraper"))
    from security import validate_youtube_url as scraper_validate
    assert _raises(scraper_validate, "https://www.youtube.com/watch?v=dQw4w9WgXcQ%0A")
    assert scraper_validate("https://youtu.be/dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:   # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed" + ("" if HAVE_QDRANT else " (qdrant tests skipped)"))
    sys.exit(1 if failed else 0)
