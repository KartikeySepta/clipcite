"""
STEP 5: VECTOR STORE

Wraps Qdrant behind a small interface so nothing else in the project calls Qdrant
directly — if you ever swap vector stores, this is the only file that changes.

THE ONE RULE THAT MATTERS MOST IN THIS FILE:
Every chunk stored here carries a workspace_id in its payload, and every search
is FILTERED by workspace_id. This is what stops one research topic's videos from
leaking into another topic's answers. It's tested explicitly below — two fake
workspaces, and a query in workspace A must NEVER return workspace B's data.

Uses Qdrant's local mode by default (a file on disk, no server needed) — good for
solo/small-scale use. Switch to a server URL later only if you actually need it.
"""

import sys
import threading
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (Distance, VectorParams, PointStruct, PointIdsList, Filter,
                                  FieldCondition, MatchValue)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retrieval.embeddings import embed_text, embed_batch, embed_query

COLLECTION_NAME = "transcript_chunks"
VECTOR_SIZE = 384   # bge-small-en-v1.5 output dimension — update if you change EMBEDDING_MODEL

_client = None
_client_thread_id = None   # the thread that opened the local store (see _close_client)

# The API's job worker thread and its request threads share this one client (hence
# force_disable_check_same_thread), but local Qdrant is not thread-safe, so every client
# call holds this lock. Re-entrant because get_client() is also called under it.
_lock = threading.RLock()


def get_client(path: str = "data/qdrant_db"):
    """Local on-disk Qdrant — no server process needed. Reused across calls."""
    global _client, _client_thread_id
    with _lock:
        if _client is None:
            _client = QdrantClient(path=path, force_disable_check_same_thread=True)
            _client_thread_id = threading.get_ident()
            if not _client.collection_exists(COLLECTION_NAME):
                _client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
                )
            # Close the local client cleanly at process exit. Without this, Qdrant's __del__
            # runs during interpreter teardown (when sys.meta_path is already None) and prints a
            # harmless-but-ugly "Exception ignored in __del__ ... ImportError" to the terminal.
            import atexit
            atexit.register(_close_client)
        return _client


def _close_client():
    """
    Close the local store, but only from the thread that opened it.

    Qdrant's local mode is backed by SQLite, and SQLite connections may only be
    used on their creating thread. Once the API runs the pipeline on a background
    worker thread, the atexit handler fires on the MAIN thread and closing there
    raises 'SQLite objects created in a thread can only be used in that same
    thread'. So a cross-thread call drops the reference without closing and
    leaves the real close to the owning thread (see close_client_for_thread).
    """
    global _client, _client_thread_id

    with _lock:
        if _client is None:
            return
        if _client_thread_id is not None and threading.get_ident() != _client_thread_id:
            # Not ours to close. Detach so nothing else tries.
            _client = None
            _client_thread_id = None
            return
        try:
            _client.close()
        except Exception:
            pass
        finally:
            _client = None
            _client_thread_id = None


def close_client_for_thread():
    """
    Public: release the local store from the current thread.

    The job worker calls this when a pipeline finishes, which both avoids the
    cross-thread teardown error and frees the Qdrant writer lock while idle, so
    a CLI run in another process is not blocked by a long-lived API server.
    """
    _close_client()


def point_id(chunk: dict) -> str:
    """
    Stable point id for one chunk IN one workspace. The workspace is part of it, so the
    same video in two workspaces is two points rather than one overwriting the other (and
    deleting one workspace no longer deletes the other's copy). The content hash makes
    changed text a new point, so skipping already-stored ids never keeps a stale vector.
    uuid5 is sha1-based and, unlike Python's hash(), stable across processes.
    """
    content = chunk.get("content_hash") or chunk["text"]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk['workspace_id']}/{chunk['chunk_id']}/{content}"))


def _stored_points(client: QdrantClient, workspace_id: str) -> dict:
    """point id -> chunk_id for every point already stored for this workspace."""
    flt = Filter(must=[FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))])
    stored, offset = {}, None
    while True:
        points, offset = client.scroll(collection_name=COLLECTION_NAME, scroll_filter=flt, limit=1000,
                                       offset=offset, with_payload=["chunk_id"], with_vectors=False)
        stored.update((p.id, (p.payload or {}).get("chunk_id")) for p in points)
        if offset is None:
            return stored


def upsert_chunks(chunks: list[dict], client: QdrantClient = None):
    """
    Store chunks with their embeddings + full metadata payload.
    Each chunk dict must have: chunk_id, workspace_id, video_id, text, start_seconds,
    end_seconds, channel, video_title (matches TranscriptChunk from Step 2).

    Only chunks not already stored are embedded, so adding one video to a workspace
    embeds just that video's chunks. Returns how many chunks were newly embedded.
    """
    new, stale = {}, []   # point id -> chunk not yet stored; point ids to drop
    with _lock:
        qc = client or get_client()
        for ws in {c["workspace_id"] for c in chunks}:
            mine = {point_id(c): c for c in chunks if c["workspace_id"] == ws}
            chunk_ids = {c["chunk_id"] for c in mine.values()}
            stored = _stored_points(qc, ws)
            new.update((pid, c) for pid, c in mine.items() if pid not in stored)
            # Same chunk_id under a different id = its old text, or an id from before the
            # workspace was part of it. Drop those so search doesn't return the chunk twice.
            stale += [pid for pid, cid in stored.items() if cid in chunk_ids and pid not in mine]

    points = []
    vectors = embed_batch([c["text"] for c in new.values()]) if new else []   # slow: outside the lock
    for (pid, chunk), vector in zip(new.items(), vectors):
        points.append(PointStruct(
            id=pid,
            vector=vector,
            payload={
                "chunk_id": chunk["chunk_id"],
                "workspace_id": chunk["workspace_id"],
                "video_id": chunk["video_id"],
                "video_title": chunk.get("video_title", ""),
                "channel": chunk.get("channel", ""),
                "start_seconds": chunk.get("start_seconds"),
                "end_seconds": chunk.get("end_seconds"),
                "text": chunk["text"],
            },
        ))

    with _lock:
        qc = client or get_client()
        if points:
            qc.upsert(collection_name=COLLECTION_NAME, points=points)
        if stale:   # only after the replacements are stored, so a failed embed leaves no gap
            qc.delete(collection_name=COLLECTION_NAME, points_selector=PointIdsList(points=stale))
    return len(points)


def delete_workspace(workspace_id: str, client: QdrantClient = None) -> int:
    """
    Delete all vectors belonging to a workspace (used when deleting a chat).

    Only the "collection doesn't exist yet" case is swallowed (nothing to delete).
    ANY other failure is raised — otherwise the caller would remove the folder and
    report success while the vectors silently leak in Qdrant.

    Returns the number of points that matched the workspace before deletion (0 if the
    collection didn't exist), so the caller can confirm something was actually removed.
    """
    flt = Filter(must=[FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))])
    with _lock:
        client = client or get_client()
        try:
            matched = client.count(collection_name=COLLECTION_NAME, count_filter=flt).count
        except Exception as e:
            if "not found" in str(e).lower() or "doesn't exist" in str(e).lower() or "does not exist" in str(e).lower():
                return 0  # collection not created yet — nothing to delete
            raise  # any other failure must surface, not be hidden
        client.delete(collection_name=COLLECTION_NAME, points_selector=flt)
    return matched


def search(query: str, workspace_id: str, top_k: int = 10, client: QdrantClient = None) -> list[dict]:
    """
    Search chunks by meaning, STRICTLY scoped to one workspace_id.
    Returns list of {chunk_id, video_id, text, start_seconds, end_seconds, score, ...}
    """
    query_vector = embed_query(query)   # NOT embed_text — queries need the BGE instruction prefix

    with _lock:
        results = (client or get_client()).query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=Filter(
                must=[FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))]
            ),
            limit=top_k,
        )

    return [
        {**point.payload, "score": point.score}
        for point in results.points
    ]


if __name__ == "__main__":
    # ============================================================
    # Full test using Qdrant's in-memory mode — no disk, no server.
    # Proves workspace isolation actually works before you trust it.
    # ============================================================
    test_client = QdrantClient(":memory:")
    test_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    fake_chunks = [
        {"chunk_id": "wsA_c1", "workspace_id": "workspace_A", "video_id": "vidA",
         "video_title": "Fiverr video", "channel": "Channel A",
         "start_seconds": 0, "end_seconds": 60, "text": "Don't rely only on Fiverr for freelance income"},
        {"chunk_id": "wsB_c1", "workspace_id": "workspace_B", "video_id": "vidB",
         "video_title": "Cooking video", "channel": "Channel B",
         "start_seconds": 0, "end_seconds": 60, "text": "Here's how to make great pasta at home"},
    ]

    n = upsert_chunks(fake_chunks, client=test_client)
    print(f"Upserted {n} chunks across 2 fake workspaces\n")

    print("--- Query 'freelance income advice' scoped to workspace_A ---")
    results_a = search("freelance income advice", workspace_id="workspace_A", top_k=5, client=test_client)
    for r in results_a:
        print(f"  [{r['workspace_id']}] {r['text']} (score={r['score']:.3f})")

    print("\n--- Query 'freelance income advice' scoped to workspace_B (should find NOTHING relevant) ---")
    results_b = search("freelance income advice", workspace_id="workspace_B", top_k=5, client=test_client)
    for r in results_b:
        print(f"  [{r['workspace_id']}] {r['text']} (score={r['score']:.3f})")

    print("\n--- CHECK: did workspace_B leak workspace_A's data? ---")
    leaked = any(r["workspace_id"] == "workspace_A" for r in results_b)
    print("LEAK DETECTED - BUG!" if leaked else "NO LEAK - isolation working correctly")