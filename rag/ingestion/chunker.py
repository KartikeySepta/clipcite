"""
STEP 2: CHUNK

Your real data has a problem Step 1 uncovered: transcript segments are chapter-length
blocks (one segment = the ENTIRE 19-minute video), not sentence-length. So this step
has to do two jobs at once:

  1. Split the long segment text into ~300-700 word pieces, at sentence boundaries.
  2. Since the raw transcript doesn't give per-sentence timestamps, ESTIMATE each
     chunk's time by its position in the segment (word N out of 3759 total words),
     scaled across the segment's known start/end time. Then snap to the nearest real
     chapter marker as a trustworthy label.

Every chunk is honestly marked is_estimated=True, because we are guessing based on
word position, not reading a real per-sentence timestamp off the transcript.
"""

import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.models import Video, TranscriptChunk, Chapter
from core.config import CHUNK_TARGET_WORDS, CHUNK_OVERLAP_WORDS, WORKSPACES_DIR
from ingestion.loader import WORD_PATTERN, WORDS_PER_SECOND, count_words

# Split on sentence-ending punctuation — keeps the punctuation attached to the sentence
# it belongs to, so we never cut mid-sentence. Latin .!? need whitespace after them (so
# "3.5" stays whole); Chinese/Japanese 。！？ and the Hindi danda । often have none.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[。！？।])\s*")


def split_into_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def _split_long(sentence: str, max_words: int) -> list[str]:
    """Cut a 'sentence' longer than max_words (unpunctuated captions) at word boundaries."""
    starts = [m.start() for m in WORD_PATTERN.finditer(sentence)]
    bounds = [0, *starts[max_words::max_words], len(sentence)]
    return [sentence[a:b].strip() for a, b in zip(bounds, bounds[1:])]


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _nearest_chapter(chapters: list[Chapter], seconds: float) -> Chapter | None:
    """Find the latest chapter that starts at or before `seconds`."""
    best = None
    for ch in sorted(chapters, key=lambda c: c.start_seconds):
        if ch.start_seconds <= seconds:
            best = ch
        else:
            break
    return best


def chunk_video(
    video: Video,
    workspace_id: str,
    target_words: int = CHUNK_TARGET_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[TranscriptChunk]:
    """
    Turn one Video's segments into TranscriptChunks.

    Segment texts are joined into one flat stream, split into sentences, THEN packed into
    ~target_words chunks. This is deliberately segment-agnostic, because real transcripts
    come in two broken extremes:
      - one giant segment (a single 0:00 marker for the whole video), and
      - one segment PER sentence (a timestamp on every line).
    An earlier version reset chunking at every segment boundary, which produced one
    enormous chunk in the first case and hundreds of one-sentence chunks in the second.
    Packing a flat sentence stream produces consistent ~target_words chunks either way.

    Each sentence keeps its own estimated (start, end), so a chunk that spans multiple
    segments still gets an honest start (its first sentence) and end (its last sentence).

    No chunk exceeds 2 * target_words: sentences longer than target_words are cut at word
    boundaries, and overlap is kept under half a chunk. At the default 180 that is <= 359
    words (~470 tokens), inside the 512-token window of the embedder and the reranker.
    """
    # 1) Join segments BEFORE splitting sentences, so a sentence that straddles a segment
    #    boundary (Whisper cuts mid-sentence all the time) stays whole. word_times[i] is
    #    word i's estimated start, spread evenly over its own segment's span; the extra
    #    final entry is when the last word ends.
    texts, word_times, seg_end = [], [], 0.0
    for segment in video.segments:
        n = count_words(segment.text)
        if not n:
            continue
        start, seg_end = segment.start_seconds, segment.end_seconds
        if seg_end is None:   # videos.json written before the loader set the last segment's end
            duration = video.duration_seconds
            seg_end = duration if duration and duration > start else start + n / WORDS_PER_SECOND
        span = max(seg_end - start, 0.0)
        word_times.extend(start + span * i / n for i in range(n))
        texts.append(segment.text)
        seg_end = start + span
    word_times.append(seg_end)

    # Timed sentence units: {"text", "words", "start", "end"}.
    units = []
    pos, last = 0, len(word_times) - 1
    for sentence in split_into_sentences(" ".join(texts)):
        for piece in _split_long(sentence, target_words):
            wc = count_words(piece)
            units.append({"text": piece, "words": wc,
                          "start": word_times[min(pos, last)], "end": word_times[min(pos + wc, last)]})
            pos += wc

    # 2) Greedily pack sentence units into chunks up to target_words, with sentence overlap.
    chunks = []
    chunk_index = 0

    def flush(group):
        nonlocal chunk_index
        if not group:
            return
        text = " ".join(u["text"] for u in group)
        est_start = group[0]["start"]
        est_end = max(u["end"] for u in group)
        chapter = _nearest_chapter(video.chapters, est_start)

        chunks.append(TranscriptChunk(
            chunk_id=f"{video.video_id}_c{chunk_index:04d}",
            workspace_id=workspace_id,
            video_id=video.video_id,
            video_title=video.title,
            channel=video.channel,
            start_seconds=round(est_start, 1),
            end_seconds=round(est_end, 1),
            is_estimated=True,   # always True here — we never got real per-sentence timestamps
            nearest_chapter_title=chapter.title if chapter else None,
            text=text,
            chunk_index=chunk_index,
            content_hash=_content_hash(text),
        ))
        chunk_index += 1

    current = []
    current_words = 0
    added_since_flush = 0   # guards against emitting a trailing chunk that is ONLY overlap

    for unit in units:
        current.append(unit)
        current_words += unit["words"]
        added_since_flush += 1

        if current_words >= target_words:
            flush(current)

            # Carry the flushed chunk's tail into the next one, so the next chunk is a
            # contiguous span of the transcript and a quote across the join is whole in one
            # chunk: its last sentence (unless that is half a chunk or more, which would
            # make the next chunk mostly a repeat), then earlier ones up to overlap_words.
            # Never carry the ENTIRE just-flushed group — that would re-emit the same chunk
            # and stall progress.
            overlap = []
            overlap_count = 0
            for u in reversed(current[1:]):
                limit = overlap_words if overlap else (target_words - 1) // 2
                if overlap_count + u["words"] > limit:
                    break
                overlap.insert(0, u)
                overlap_count += u["words"]

            current = overlap
            current_words = overlap_count
            added_since_flush = 0

    # Flush the genuine leftover tail — but not if `current` is purely carried-over overlap.
    if added_since_flush > 0:
        flush(current)

    return chunks


def chunk_all_videos(videos: list[Video], workspace_id: str) -> list[TranscriptChunk]:
    all_chunks = []
    for video in videos:
        all_chunks.extend(chunk_video(video, workspace_id))
    return all_chunks


def save_chunks_to_workspace(chunks: list[TranscriptChunk], workspace_id: str) -> str:
    workspace_dir = Path(WORKSPACES_DIR) / workspace_id
    workspace_dir.mkdir(parents=True, exist_ok=True)
    out_path = workspace_dir / "chunks.json"

    payload = [asdict(c) for c in chunks]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return str(out_path)


if __name__ == "__main__":
    # Usage: python3 ingestion/chunker.py <workspace_id>
    import sys as _sys
    workspace_id = _sys.argv[1] if len(_sys.argv) > 1 else "default_workspace"

    videos_path = Path(WORKSPACES_DIR) / workspace_id / "videos.json"
    with open(videos_path) as f:
        raw_videos = json.load(f)

    # Rebuild Video objects (including nested Chapter/TranscriptSegment) from the saved JSON
    from core.models import TranscriptSegment
    videos = []
    for v in raw_videos:
        v["chapters"] = [Chapter(**c) for c in v.get("chapters", [])]
        v["segments"] = [TranscriptSegment(**s) for s in v.get("segments", [])]
        videos.append(Video(**v))

    chunks = chunk_all_videos(videos, workspace_id)

    print(f"Produced {len(chunks)} chunks from {len(videos)} video(s)\n")
    for c in chunks:
        word_count = len(c.text.split())
        print(f"[{c.chunk_index}] {c.start_seconds:.0f}s -> {c.end_seconds:.0f}s "
              f"(~{word_count}w, near chapter: '{c.nearest_chapter_title}')")
        print(f"     {c.text[:100]}...")
        print()

    saved_path = save_chunks_to_workspace(chunks, workspace_id)
    print(f"Saved chunks to: {saved_path}")