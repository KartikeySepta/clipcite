"""
Regression tests for the API / job-store / MCP audit fixes. Offline: no network,
no models, no real data directory.

  python3 -m pytest rag/tests/test_api_fixes.py -v
  python3 rag/tests/test_api_fixes.py          # without pytest

API tests skip when FastAPI or python-multipart is not installed (CI installs only pytest).
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

RAG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAG))

import core.jobs as J  # noqa: E402
from core.jobs import CANCELLED, DONE, INTERRUPTED, QUEUED, RUNNING, JobStore  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="clipcite-test-"))


def _wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _tmp_store():
    return JobStore(snapshot_path=Path(tempfile.mkdtemp(dir=_TMP)) / "jobs.json")


def _blocked(store, kind="block"):
    """Register a job kind that runs until the returned event is set."""
    gate = threading.Event()
    store.register(kind, lambda job: (gate.wait(5), {})[1])
    return gate


# ─── 5. SNAPSHOT ATOMICITY ─────────────────────────────────────────────────────

def test_concurrent_snapshots_never_tear_the_file():
    store = _tmp_store()
    for i in range(200):
        store._jobs[f"j{i}"] = J.Job(id=f"j{i}", kind="k", params={"x": "y" * 2000}, steps=[])
    path, bad, stop = store._snapshot_path, [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                json.loads(path.read_text())
            except FileNotFoundError:
                pass
            except ValueError:
                bad.append(1)

    r = threading.Thread(target=reader)
    r.start()
    writers = [threading.Thread(target=lambda: [store._snapshot() for _ in range(20)])
               for _ in range(6)]
    [t.start() for t in writers]
    [t.join() for t in writers]
    stop.set()
    r.join()
    assert not bad, f"reader saw {len(bad)} torn jobs.json files"
    assert len(json.loads(path.read_text())) == 200
    assert not list(path.parent.glob("*.tmp")), "temp files left behind"


def test_stale_snapshot_cannot_overwrite_terminal_state():
    store = _tmp_store()
    gate = _blocked(store, "k")
    job = store.submit("k", {}, ["a"])
    assert _wait_for(lambda: job.status == RUNNING)

    # Another thread builds a payload (job RUNNING) and stalls while writing it.
    inside, hold, real_dump = threading.Event(), threading.Event(), J.json.dump

    def slow_dump(obj, f, **kw):
        if threading.current_thread().name == "stale":
            inside.set()
            hold.wait(5)
        return real_dump(obj, f, **kw)

    J.json.dump = slow_dump
    try:
        stale = threading.Thread(target=store._snapshot, name="stale")
        stale.start()
        assert inside.wait(5)
        gate.set()            # the worker finishes and tries to persist DONE
        time.sleep(0.2)
        hold.set()            # only now does the stale RUNNING payload land
        stale.join()
        assert _wait_for(lambda: job.status == DONE)
    finally:
        J.json.dump = real_dump
    row = json.loads(store._snapshot_path.read_text())[0]
    assert row["status"] == DONE, "an older payload overwrote the terminal state"


def test_corrupt_snapshot_is_set_aside_not_overwritten():
    store = _tmp_store()
    path = store._snapshot_path
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = '[{"job_id": "old1", "status": "done"}, {"job_id": "old2"'
    path.write_text(torn)
    store.load_snapshot()
    store.register("k", lambda job: {})
    job = store.submit("k", {}, [])
    assert _wait_for(lambda: job.status == DONE)
    assert (path.parent / "jobs.json.corrupt").read_text() == torn
    assert [r["job_id"] for r in json.loads(path.read_text())] == [job.id]


# ─── 6. JOB LIFECYCLE ──────────────────────────────────────────────────────────

def test_interrupted_job_gets_a_finish_time():
    store = _tmp_store()
    store._snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    store._snapshot_path.write_text(json.dumps([{
        "job_id": "a", "kind": "k", "params": {}, "steps": ["s"], "status": "running",
        "created_at": time.time() - 7200, "started_at": time.time() - 3600}]))
    store.load_snapshot()
    job = store.get("a")
    assert job.status == INTERRUPTED and job.finished_at is not None
    d1 = job.to_dict()["duration_seconds"]
    time.sleep(0.15)
    assert job.to_dict()["duration_seconds"] == d1, "duration keeps growing"


def test_unterminated_print_stays_with_its_own_job():
    store = JobStore(snapshot_path=None)
    store.register("a", lambda job: (print("partial-from-A", end=""), {})[1])
    store.register("b", lambda job: (print("hello-from-B"), {})[1])
    a = store.submit("a", {}, [])
    assert _wait_for(lambda: a.status == DONE)
    b = store.submit("b", {}, [])
    assert _wait_for(lambda: b.status == DONE)
    assert a.log == ["partial-from-A"]
    assert b.log == ["hello-from-B"]


def test_queue_depth_ignores_cancelled_jobs():
    store = JobStore(snapshot_path=None)
    gate = _blocked(store)
    running = store.submit("block", {"n": 0}, [])
    assert _wait_for(lambda: running.status == RUNNING)
    for n in (1, 2, 3):
        store.cancel(store.submit("block", {"n": n}, []).id)
    store.submit("block", {"n": 4}, [])
    try:
        assert store.queue_depth() == 1
    finally:
        gate.set()


def test_cancelled_job_is_never_flipped_to_running():
    store = JobStore(snapshot_path=None)
    gate = _blocked(store)
    store.submit("block", {"n": 0}, [])
    queued = store.submit("block", {"n": 1}, [])
    store.cancel(queued.id)
    store._run_one(queued.id)          # what the worker does when it dequeues the id
    gate.set()
    assert queued.status == CANCELLED and queued.started_at is None


def test_cancel_during_last_step_reports_completion():
    store = JobStore(snapshot_path=None)
    in_step, release = threading.Event(), threading.Event()

    def fn(job):
        job.start_step("report")
        in_step.set()
        release.wait(5)
        job.finish_step()
        return {"r": 1}

    store.register("k", fn)
    job = store.submit("k", {}, ["report"])
    assert in_step.wait(5)
    assert store.cancel(job.id) is True
    release.set()
    assert _wait_for(lambda: job.status in J.TERMINAL_STATES)
    assert job.status == DONE and job.result == {"r": 1}
    assert any("cancel" in line.lower() for line in job.log), job.log


# ─── 13. IDEMPOTENT SUBMIT ─────────────────────────────────────────────────────

def test_duplicate_submit_returns_the_unfinished_job():
    store = JobStore(snapshot_path=None)
    gate = _blocked(store)
    try:
        first = store.submit("block", {"url": "u", "workspace_id": "w"}, [])
        assert store.submit("block", {"url": "u", "workspace_id": "w"}, []) is first
        assert store.submit("block", {"url": "v", "workspace_id": "w"}, []) is not first
        store.cancel(first.id)
        assert store.submit("block", {"url": "u", "workspace_id": "w"}, []) is not first
    finally:
        gate.set()


# ─── API ───────────────────────────────────────────────────────────────────────

def _api():
    """The API module wired to a temp data dir, plus a test client."""
    if "api" not in sys.modules:
        J._store._snapshot_path = _TMP / "api" / "jobs.json"
        J._store._loaded = False
    try:
        import api
        from fastapi.testclient import TestClient
    except (ImportError, RuntimeError) as e:   # FastAPI raises RuntimeError without multipart
        raise unittest.SkipTest(f"needs fastapi + python-multipart: {e}")
    api._workspaces_dir = lambda: str(_TMP / "workspaces")
    return api, TestClient(api.app)


@contextlib.contextmanager
def _api_key(value=None):
    old = os.environ.pop("API_KEY", None)
    if value:
        os.environ["API_KEY"] = value
    try:
        yield
    finally:
        os.environ.pop("API_KEY", None)
        if old is not None:
            os.environ["API_KEY"] = old


def _drain(store):
    assert _wait_for(lambda: not any(j.status in (QUEUED, RUNNING) for j in store.list(limit=500)))


def test_delete_workspace_cancels_queued_jobs_and_refuses_while_running():
    api, client = _api()
    store = api.get_store()
    gate = _blocked(store)
    ran = []
    store.register("add_text", lambda job: (ran.append(job.params["workspace_id"]), {})[1])
    fake_vs = types.ModuleType("retrieval.vector_store")
    fake_vs.delete_workspace = lambda ws: 0
    real_vs = sys.modules.get("retrieval.vector_store")
    sys.modules["retrieval.vector_store"] = fake_vs
    try:
        with _api_key():
            for ws in ("del_busy", "del_idle"):
                (_TMP / "workspaces" / ws).mkdir(parents=True, exist_ok=True)
            blocker = store.submit("block", {"workspace_id": "del_busy"}, [])
            assert _wait_for(lambda: blocker.status == RUNNING)
            queued = client.post("/add-text", json={"text": "some text to ingest",
                                                    "workspace_id": "del_idle"}).json()

            r = client.delete("/workspaces/del_busy")
            assert r.status_code == 409, r.text
            assert (_TMP / "workspaces" / "del_busy").exists()

            r = client.delete("/workspaces/del_idle")
            assert r.status_code == 200 and r.json()["jobs_removed"] == 1, r.text
            assert client.get(f"/jobs/{queued['job_id']}").status_code == 404
            gate.set()
            _drain(store)
            assert ran == [], "a queued job ran after its workspace was deleted"
    finally:
        gate.set()
        if real_vs is None:
            sys.modules.pop("retrieval.vector_store", None)
        else:
            sys.modules["retrieval.vector_store"] = real_vs


def test_pasted_text_is_not_persisted_or_returned():
    api, client = _api()
    store = api.get_store()
    gate = _blocked(store)
    store.register("add_text", lambda job: {})
    marker = "SECRET-PASTED-TEXT-" + "x" * 50
    try:
        with _api_key():
            blocker = store.submit("block", {"workspace_id": "txt_blocker"}, [])
            assert _wait_for(lambda: blocker.status == RUNNING)
            r = client.post("/add-text", json={"text": marker, "workspace_id": "txt_ws",
                                               "title": "Notes"})
            job_id = r.json()["job_id"]
            assert store.get(job_id).params["_text"] == marker, "pipeline lost its input"
            assert marker not in client.get("/jobs").text
            detail = client.get(f"/jobs/{job_id}").json()
            assert marker not in json.dumps(detail)
            assert detail["params"] == {"workspace_id": "txt_ws", "title": "Notes",
                                        "source_name": "manual_input"}
            assert marker not in store._snapshot_path.read_text()
            # Same text again while the first is still queued: same job, not a duplicate.
            again = client.post("/add-text", json={"text": marker, "workspace_id": "txt_ws",
                                                   "title": "Notes"})
            assert again.json()["job_id"] == job_id
    finally:
        gate.set()
        _drain(store)


def _pdf(text: str) -> bytes:
    """A minimal one-page PDF that draws `text` in Helvetica."""
    stream = b"BT /F1 24 Tf 72 700 Td (" + text.encode() + b") Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def test_upload_doc_txt_and_pdf():
    api, client = _api()
    store = api.get_store()
    seen = []
    store.register("add_text", lambda job: (seen.append(dict(job.params)), {})[1])
    with _api_key():
        r = client.post("/upload-doc", data={"workspace_id": "up_ws", "title": "My notes"},
                        files={"file": ("notes.txt", b"plain text notes for ingestion")})
        assert r.status_code == 202, r.text
        _drain(store)
        assert seen[-1]["title"] == "My notes"
        assert seen[-1]["_text"] == "plain text notes for ingestion"

        try:
            from pypdf import PdfWriter
        except ImportError:
            return
        r = client.post("/upload-doc", data={"workspace_id": "up_ws"},
                        files={"file": ("paper.pdf", _pdf("Extractable PDF sentence here"))})
        assert r.status_code == 202, r.text
        _drain(store)
        assert "Extractable PDF sentence here" in seen[-1]["_text"]
        assert seen[-1]["title"] == "paper"

        blank = io.BytesIO()
        w = PdfWriter()
        w.add_blank_page(612, 792)
        w.write(blank)
        r = client.post("/upload-doc", data={"workspace_id": "up_ws"},
                        files={"file": ("scan.pdf", blank.getvalue())})
        assert r.status_code == 400 and "no extractable text" in r.json()["detail"], r.text


def test_upload_doc_rejects_oversize_without_reading_it_all():
    api, _ = _api()
    from fastapi import HTTPException
    from starlette.datastructures import UploadFile

    class CountingReader(io.BytesIO):
        read_total = 0

        def read(self, n=-1):
            data = super().read(n)
            CountingReader.read_total += len(data)
            return data

    limit = api.MAX_UPLOAD_SIZE
    # Size known up front: rejected without reading a byte.
    up = UploadFile(file=CountingReader(b""), size=limit * 6, filename="big.txt")
    try:
        api.upload_doc(file=up, workspace_id="big_ws", title="", source_name="")
        raise AssertionError("oversize upload accepted")
    except HTTPException as e:
        assert e.status_code == 400 and "too large" in e.detail
    assert CountingReader.read_total == 0

    # Size unknown: reads at most limit + 1 bytes.
    up = UploadFile(file=CountingReader(b"a" * (limit + 1024 * 1024)), filename="big.txt")
    try:
        api.upload_doc(file=up, workspace_id="big_ws", title="", source_name="")
        raise AssertionError("oversize upload accepted")
    except HTTPException as e:
        assert e.status_code == 400
    assert CountingReader.read_total <= limit + 1


def test_get_endpoints_require_the_api_key_when_set():
    _, client = _api()
    with _api_key("s3cret"):
        assert client.get("/jobs").status_code == 401
        assert client.get("/workspaces").status_code == 401
        assert client.get("/jobs", headers={"X-API-Key": "s3cret"}).status_code == 200
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["auth_required"] is True


def test_wildcard_cors_origin_disables_credentials():
    _api()   # skip early when FastAPI is missing
    code = ("import api; from starlette.middleware.cors import CORSMiddleware;"
            "print([m.kwargs['allow_credentials'] for m in api.app.user_middleware"
            " if m.cls is CORSMiddleware][0])")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(RAG), *sys.path]),
           "ALLOWED_ORIGINS": "*"}
    out = subprocess.run([sys.executable, "-c", code], cwd=_TMP, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stdout + out.stderr


def test_optional_steps_do_not_fail_the_add():
    api, _ = _api()
    calls = []

    def ok(name):
        return lambda ns: calls.append(name)

    def boom(ns):
        raise RuntimeError("LLM quota")

    fake_cli = types.SimpleNamespace(**{f"cmd_{n}": ok(n) for n in api.RAG_STEPS})
    fake_cli.cmd_extract_claims = boom
    real_cli = sys.modules.get("cli")
    sys.modules["cli"] = fake_cli
    try:
        job = J.Job(id="x", kind="add_text", params={}, steps=api.TEXT_PIPELINE_STEPS)
        api._run_rag_steps(job, "raw.json", "ws")
        assert job.step_index == len(api.RAG_STEPS)
        assert any("extract_claims skipped" in line for line in job.log), job.log

        fake_cli.cmd_index = boom
        try:
            api._run_rag_steps(J.Job(id="y", kind="k", params={}, steps=[]), "raw.json", "ws")
            raise AssertionError("a failing index step must fail the job")
        except RuntimeError:
            pass
    finally:
        if real_cli is None:
            sys.modules.pop("cli", None)
        else:
            sys.modules["cli"] = real_cli


# ─── 14. MCP TRANSPORT ─────────────────────────────────────────────────────────

def _serve(*lines):
    import mcp_server
    out = io.StringIO()
    mcp_server.serve(io.StringIO("\n".join(lines) + "\n"), out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_bad_frames_get_errors_and_the_session_survives():
    follow_up = '{"jsonrpc":"2.0","id":99,"method":"tools/list"}'
    for frame, code in [('{"jsonrpc":"2.0","id":3,', -32700),
                        ("42", -32600),
                        ('[{"jsonrpc":"2.0","id":1,"method":"tools/list"}]', -32600),
                        ('{"jsonrpc":"2.0","id":2,"method":"tools/call","params":[1]}', -32602)]:
        replies = _serve(frame, follow_up)
        assert replies[0]["error"]["code"] == code, (frame, replies)
        assert replies[1]["id"] == 99, f"session died after {frame!r}"


def test_mcp_ping_and_notifications():
    replies = _serve('{"jsonrpc":"2.0","method":"initialize"}',
                     '{"jsonrpc":"2.0","id":4,"method":"ping"}')
    assert replies == [{"jsonrpc": "2.0", "id": 4, "result": {}}]


def test_mcp_tool_prints_do_not_corrupt_the_stream():
    import mcp_server
    real = mcp_server.tool_list_workspaces

    def noisy():
        print("loading models... 100%")
        return "- ws (1 video)"

    mcp_server.tool_list_workspaces = noisy
    stream = io.StringIO()   # stands in for the process stdout, which carries the protocol
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(stream):
            mcp_server.serve(io.StringIO('{"jsonrpc":"2.0","id":1,"method":"tools/call",'
                                         '"params":{"name":"list_workspaces"}}\n'))
    finally:
        mcp_server.tool_list_workspaces = real
    replies = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert replies[0]["result"]["content"][0]["text"] == "- ws (1 video)"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            fn()
            print(f"PASS {name}")
        except unittest.SkipTest as e:
            print(f"SKIP {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
