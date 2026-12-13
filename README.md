# clipcite

[![CI](https://github.com/KartikeySepta/clipcite/actions/workflows/ci.yml/badge.svg)](https://github.com/KartikeySepta/clipcite/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![MCP server](https://img.shields.io/badge/MCP-server-565B63)](#mcp-server-for-youtube-transcripts-claude-code-cursor) [![Runs local](https://img.shields.io/badge/runs%20local-Ollama%20%2B%20Whisper-2E7D32)](#run-it-fully-local)

**Ask a question across YouTube videos. Get verbatim, timestamped clips, or an honest "no answer".**

clipcite does selective, attributed question answering over video. You ask a question
across a set of YouTube videos. It answers with the passages that actually answer it, each
one a verbatim quote from the transcript with a timestamp and a link to that moment. When
no video answers, it says so instead of handing you the nearest-sounding passage. And when
something breaks, like a rate limit or a model reply it cannot parse, you see an error,
never a quiet "nothing found".

It transcribes the audio itself, so videos without captions work, and it can run entirely
on your own machine with Ollama and local Whisper.

**[Live demo](https://kartikeysepta.github.io/clipcite/demo/)** (real output over two real
videos, every timestamp playable, including a question it declines to answer) ·
**[Guide](https://kartikeysepta.github.io/clipcite/)**

This is real output, from the same two videos as the demo:

```
$ clipcite clips map "Does MCP replace my existing APIs?"
3 clip(s) answer: "Does MCP replace my existing APIs?"

[1] Google Cloud Tech — How Model Context Protocol (MCP) actually works
    ~4:05 → ~5:41   https://youtu.be/cGuyrANVi4A?t=242
    "APIs still exist. MCP just makes them model-friendly."

[2] Aishwarya Srinivasan — MCP Complete Explanation
    ~6:26 → ~7:40   https://youtu.be/_fzpnqt39jQ?t=383
    "Your APIs don't go anywhere."

[3] Aishwarya Srinivasan — MCP Complete Explanation
    ~7:24 → ~8:34   https://youtu.be/_fzpnqt39jQ?t=441
    "if somebody tells you MCP replaces your APIs, they've just completely misunderstood the stack."
```

And when the videos do not contain the answer:

```
$ clipcite clips map "How much does Claude Pro cost per month?"
No clip in this workspace answers: "How much does Claude Pro cost per month?"
The topic may be mentioned without being answered.
```

When two clips disagree, both are marked `! CONFLICTS with [n]`. It does not tell you which
one is right.

## Quickstart

```bash
git clone https://github.com/KartikeySepta/clipcite.git && cd clipcite
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -e ".[full]"
brew install ffmpeg deno                # macOS; use your package manager elsewhere
docker compose up -d pot-provider       # must be running whenever you add videos
echo "GEMINI_API_KEY=your_key" > .env   # or skip the key and run fully local (below)

clipcite add "https://www.youtube.com/watch?v=VIDEO_ID" my_research
clipcite clips my_research "your question"
```

`pip install "clipcite[full]"` will work once the package is on PyPI. It is not published
yet, so install from source for now. [Prerequisites](#prerequisites) explains the three
system pieces.

## Who it is for

- **Analysts mining talks, lectures and podcasts.** Find what was said about a topic, and
  where, across hours of video, without watching it all.
- **Fact-checkers and journalists.** Get the exact words and the second they were said,
  with a link anyone can open to check.
- **Agent builders.** Give an agent a tool that returns "no source answers this" when that
  is the truth, so it reports a gap instead of confabulating from the closest passage.

## Answer or abstain: how the gate decides

Ordinary retrieval returns passages that are *topically similar*. It has no notion of a
passage failing to answer, so it always returns something. clipcite adds an **answer
gate**: one batched LLM call that labels each retrieved passage `answers`, `mentions` or
`unrelated`. Only `answers` becomes a clip.

Two rules are enforced in code, not requested in a prompt:

- **A quote is always transcript text.** The model does not write the quote. It returns the
  number of the sentence that answers, and the program slices that sentence out of the
  transcript. If the number is out of range, or a model types out a span that is not
  word-for-word in the passage, that passage is downgraded to `mentions` and shows no clip.
- **An error never looks like an empty result.** "We checked and found nothing" and "we
  could not check" are different facts and are reported differently. If the gate fails,
  you get `COULD NOT DETERMINE`, not "no answer".

After the clips comes a skip report, which keeps two groups apart:

- videos **the gate checked and found no answer in**, with their total runtime. For this
  question, those are safe to skip.
- videos **not checked**: the gate judged none of their passages, usually because none
  ranked high enough to reach it (it reads the best 8 by default). That is not a "no"; it
  means they were not read for this question.

**About timestamps:** every timestamp is currently estimated from word position in the
transcript, and is marked `~`. Links start 3 seconds early on purpose, so you hear the
lead-in instead of missing the answer. See `rag/ingestion/chunker.py`.

Cost is about 2 LLM calls per question: one for the gate, one for the conflict check.

## A local NotebookLM alternative, compared

It is **not** a better summarizer than NotebookLM, and it does not try to be. The
difference is the answer format: the exact words and the second they were said, or no
answer at all. It also reads videos NotebookLM cannot.

|  | NotebookLM | clipcite |
|---|---|---|
| Answer format | written answer with citations | verbatim, timestamped quotes, or no answer |
| Videos without captions | not supported | transcribes the audio itself |
| Videos uploaded in the last 72 hours | may not import | work as soon as they are public |
| Where transcripts and questions go | Google | your machine, with Ollama + local Whisper |
| Source limit | 50 on the free tier | none set by clipcite |
| Use from scripts and agents | not in the consumer app | CLI, REST API, MCP server |

NotebookLM details are from Google's help pages as of December 2026.

## MCP server for YouTube transcripts (Claude Code, Cursor)

```json
{
  "mcpServers": {
    "clipcite": {
      "command": "/absolute/path/to/clipcite/.venv/bin/python",
      "args": ["/absolute/path/to/clipcite/rag/mcp_server.py"],
      "env": { "GEMINI_API_KEY": "..." }
    }
  }
}
```

Or, in Claude Code:

```bash
claude mcp add clipcite -e GEMINI_API_KEY=... -- /absolute/path/to/clipcite/.venv/bin/python /absolute/path/to/clipcite/rag/mcp_server.py
```

Your agent gets two tools, `search_clips` and `list_workspaces`. Ask it *"what do my videos
say about X"* and it comes back with timestamped quotes, or with nothing when nothing in
your videos answers. The tool description tells the agent an empty result is possible, so
an agent that gets "no source answers this" can say so instead of guessing.

The server searches videos you have already added with the CLI. It does not fetch
transcripts on demand. It has no SDK dependency: MCP is JSON-RPC over stdio, written with
the standard library. To keep it local, swap the env block for
`{ "LLM_BACKEND": "ollama", "OLLAMA_MODEL": "qwen2.5:7b" }`.

## Run it fully local

The defaults use Google Gemini in two places: transcription (`clipcite add` uses
`--engine cloud`) and the LLM steps (`LLM_BACKEND` defaults to `gemini`). To keep
everything on your machine, switch both:

```bash
ollama pull qwen2.5:7b                  # with the Ollama app or `ollama serve` running
export LLM_BACKEND=ollama OLLAMA_MODEL=qwen2.5:7b

clipcite add "https://www.youtube.com/watch?v=VIDEO_ID" my_research --engine local   # Whisper on your machine
clipcite clips my_research "your question"
```

Retrieval is always local: local embeddings, BM25 and a local cross-encoder. Those models
download from Hugging Face once, and the video itself still comes from YouTube. After
that, no transcript and no question leaves your machine, and there is no daily quota.

Pick the local model with care. The code's Ollama default is `llama3.2`, and the table
below shows why `qwen2.5:7b` is the better choice for the gate.

You can also split routing, keeping bulk claim extraction local and sending only the gate to
a cloud model: `EXTRACTION_BACKEND=ollama GATE_BACKEND=gemini`.

## How well the gate works

Retrieval does not depend on the LLM provider. The answer gate is an LLM call, so it does.
Measured against 24 hand-labeled examples in
[`rag/evals/dataset_clipcite_v1.json`](rag/evals/dataset_clipcite_v1.json), over the same
two videos as the demo:

| Provider | Answers found | Fabricated clips | Unusable replies |
|---|---|---|---|
| Gemini `3.1-flash-lite` | **7 of 7** | **0** | 0 of 6 |
| `qwen2.5:7b`, local | 3 of 7 | **0** | 0 of 6 |
| `llama3.2` 3B, local | 4 of 7 | 3 | 1 of 6 |

**The local models we measured found less, and one of them made things up.** qwen2.5:7b
fabricated nothing across the whole set. It declined to give a verdict for about half the
passages, and a passage with no verdict is never shown. llama3.2 at 3B is the one to avoid:
it asserted three answers that were not there. All three quoted real sentences and judged
them wrong, which is the limit of the verbatim rule: it stops invented text, not bad
judgment.

Raw label accuracy is the wrong headline, so it is not one. It counts a missing verdict as
wrong, but in use a missing verdict just means no clip, the same outcome as `mentions`.
What matters is whether you are shown something false, and how much you miss.

Constrained JSON decoding (`format: json` for Ollama) took unusable replies from 1 of 6 to
0 of 6.

Reproduce it, or measure your own provider (needs the demo videos in a workspace named
`map`):

```bash
cd rag
LLM_BACKEND=gemini python3 evals/evaluate_gate.py map
LLM_BACKEND=ollama OLLAMA_MODEL=qwen2.5:7b python3 evals/evaluate_gate.py map
```

## How much of a video is worth watching

```bash
clipcite density my_research     # no question needed
```

Reports claims per minute per video, counted rather than judged by an LLM. **Measured
caveat:** the claim-bearing *percentage* saturates. Across 7 real videos from 6 creators it
sat at 87-100%, because passages are about 180 words and nearly every one yields a claim,
so it tracks chunk size more than substance. It ships as a rough diagnostic and says so in
its own output. It is not a way to rank videos.

## Prerequisites

Beyond Python, pulling audio from YouTube reliably takes three external pieces:

| Requirement | Why | Install |
|---|---|---|
| **FFmpeg** | yt-dlp's audio postprocessor needs it | `brew install ffmpeg` |
| **Deno** (JS runtime) | Lets yt-dlp's `web` client pass YouTube's JS challenge, instead of silently returning an empty format list | `brew install deno` |
| **Docker + `bgutil-ytdlp-pot-provider`** | Generates a fresh, video-bound PO Token per request. Without it, downloads fail with 403 now and then, even when format listing works | see below |

**Start the PO Token provider.** It must be running *every time* you add videos. It is a
background service, not one-time setup, and it is in `docker-compose.yml`:

```bash
docker compose up -d pot-provider    # just the sidecar
docker compose up -d                 # or the sidecar + both APIs

curl http://127.0.0.1:4416/ping      # check it is up
```

The service is set to `restart: unless-stopped`, so it survives reboots. If you see
`403 Forbidden` on download while formats list fine, check `docker ps` first.

## Install

From source, which is the only path today:

```bash
git clone https://github.com/KartikeySepta/clipcite.git && cd clipcite
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[full]"
cp .env.example .env    # every setting is documented in this file
```

From PyPI, once published: `pip install "clipcite[full]"` (or `pipx install
"clipcite[full]"`). The bare `pip install clipcite` skips the ML stack, so it does not pull
about 2 GB of torch onto a machine that only wants to read the CLI help. `[full]` is the
working install.

You can also run any command straight from the repo with `cd rag && python3 cli.py ...`.

## Add many videos at once

```bash
cat > urls.txt << EOF
https://www.youtube.com/watch?v=abc123
https://www.youtube.com/watch?v=def456
EOF

clipcite batch urls.txt my_research          # add --engine local for Whisper
```

## Run it as a web API

```bash
cd rag && uvicorn api:app --reload --port 8000       # main API, docs at http://localhost:8000/docs
cd scraper && uvicorn api:app --reload --port 8001   # standalone transcription
```

On the main API, `POST /add` and `POST /batch` return a `job_id` right away and run in the
background; poll `GET /jobs/{job_id}` for progress. `POST /clips` runs the answer gate.

The scraper's `POST /transcribe` is **synchronous**: the request stays open until the
transcript is done, which takes minutes for a long video. Call it with a long timeout, or
go through the main API's `/add` instead. Set `API_KEY` in `.env` before exposing either
port beyond localhost.

## What it does not do

- It does **not** judge whether an argument is any good. Like `scite.ai` for papers, it can
  show you that sources conflict. It cannot tell you who is right.
- It cannot check claims against scientific literature. It only knows the videos you
  added, so its authority is capped by theirs.
- "Verbatim" means verbatim from the transcript. The transcript comes from speech
  recognition (Whisper or Gemini), so a misheard word is quoted as misheard. The
  timestamp link is there so you can check.
- Timestamps are estimates (see above), not word-level alignment.
- It is **not** a better summarizer than NotebookLM. If your videos have captions and you
  want a smooth overview, use NotebookLM: it is free and needs no setup.
- It is **not** the fastest way to skip filler in one popular video.
  [SponsorBlock](https://github.com/ajayyy/SponsorBlock) is crowdsourced, instant and free.
  clipcite is for the long tail: videos with no crowd data and no captions, and questions
  that are yours rather than the crowd's.

## How it works

```
YouTube URL
  → yt-dlp + Gemini or local Whisper    audio, not captions
  → chunk (~180 words, overlapping)
  → embed + index                       local embeddings, Qdrant on disk
  → extract claims                      evidence chunk_ids validated

question
  → hybrid retrieve (vector + BM25) + cross-encoder rerank
  → answer gate                         1 batched call: answers / mentions / unrelated
  → conflict check                      1 batched call over the kept clips
  → skip report                         checked with no answer, or not checked
  → ranked clips + timestamps
```

## Cookie-free by design

The scraper does **not** use browser cookies or a logged-in Google account. It relies on:

1. A rotating `player_client` list (`android_vr`, `visionos`, `web`) that does not depend
   on an authenticated session.
2. Deno as a real JS runtime, so the `web` client can pass YouTube's challenge.
3. The `bgutil-ytdlp-pot-provider` sidecar for per-video PO Tokens.

**Trade-off:** age-restricted, private and members-only videos will fail. That is a real
permissions check, not a bot check, and no client trick gets around it. Normal public
videos work end to end without touching a personal account, which avoids the lockout risk
that comes with cookie-based scraping at volume.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Requested format is not available` | `web` client only, no JS runtime | Add `android_vr`/`visionos` to `player_client` |
| `HTTP Error 403: Forbidden` on download (formats list fine) | `bgutil-provider` not running | `docker ps`, then restart the container if it is missing |
| macOS Keychain password prompt | `YT_COOKIES_BROWSER` set in `.env` | Remove it; cookies are not needed for public videos |
| `No supported JavaScript runtime` warning | Deno not installed | `brew install deno` |
| `LLM unavailable` | No API key, or Ollama not running | Set `GEMINI_API_KEY`, or `LLM_BACKEND=ollama` with Ollama up |

## FAQ

### Is there an open-source NotebookLM alternative for YouTube?

clipcite is one, MIT licensed. It is narrower than NotebookLM: it does not write summaries
or audio overviews. It answers a question with verbatim, timestamped quotes from your
videos, or tells you none of them answer.

### Is there a local NotebookLM alternative that runs on my own machine?

Yes. Set `LLM_BACKEND=ollama` for the language model and add videos with `--engine local`
for Whisper transcription. Retrieval is always local. The defaults use Gemini for both
steps, so you have to switch them. See [Run it fully local](#run-it-fully-local).

### Can I chat with a YouTube video?

Yes. `clipcite talk my_research` starts a chat grounded in your videos, with citations.
When you need the exact words, `clipcite clips` returns quotes and timestamps instead of a
written answer.

### How do I search within a YouTube video for what someone said?

Add the video, then ask with `clipcite clips`. It finds passages by meaning as well as by
keyword, keeps only the ones that answer, and links to the second they start. It works
across many videos at once.

### How is this different from YouTube transcript search?

Transcript search finds words. clipcite finds the passage that answers your question, even
when it uses different words, and drops passages that only mention the topic. It also
makes its own transcript from the audio, so the video does not need captions.

### Is there an MCP server for YouTube transcripts?

Yes: `rag/mcp_server.py`. It gives Claude Code, Cursor or any MCP client two tools,
`search_clips` and `list_workspaces`. It searches videos you have already added with the
CLI. It does not fetch transcripts on demand.

### Are the timestamps exact?

Not yet. Every timestamp is estimated from word position in the transcript and marked
`~`. Links start 3 seconds early so you hear the lead-in.

### What happens when no video answers my question?

You get no clips and a plain statement that nothing answers. If the check itself failed,
for example on a rate limit, you get an error that says so, never an empty result.

## Layout

```
clipcite/
├── rag/                  # the clipcite package (installs as `clipcite`)
│   ├── cli.py            #   CLI, 16 commands: add, batch, clips, chat, talk, density,
│   │                     #     status, list, delete, report, ingest, index,
│   │                     #     extract-claims, cluster, synthesize, evaluate
│   ├── __main__.py       #   entry point for the installed `clipcite` command
│   ├── api.py            #   REST API: /add, /batch, /clips, /chat, /jobs, /report, ...
│   ├── mcp_server.py     #   MCP server over stdio: search_clips, list_workspaces
│   ├── core/             #   config, LLM backends with fallback, jobs, security
│   ├── ingestion/        #   parse and chunk transcripts
│   ├── retrieval/        #   embeddings, vector store, BM25, hybrid fusion, reranker,
│   │                     #     and the answer gate (clips.py)
│   ├── knowledge/        #   claim extraction, clustering, synthesis, density
│   ├── chat/             #   grounded Q&A with citation checks
│   ├── evals/            #   retrieval and answer-gate evals, hand-labeled datasets
│   ├── tests/            #   offline test suite (runs in CI)
│   └── README.md         #   detailed usage
├── scraper/              # audio + metadata + transcript
│   ├── youtube.py        #   URL → audio → transcript → JSON (Gemini or local Whisper)
│   ├── api.py            #   REST wrapper (synchronous /transcribe)
│   └── security.py       #   URL validation
├── frontend/             # React web UI
├── docs/                 # GitHub Pages: guide and live demo
├── scripts/              # demo data builder, repo metadata, social card
├── pyproject.toml        # package metadata and extras ([full], [dev])
├── requirements.txt      # dependency list for a source install
├── docker-compose.yml    # both APIs + the PO token sidecar
├── Dockerfile
└── .env.example          # copy to .env; every setting is documented
```

More detail on the research engine is in [`rag/README.md`](rag/README.md).

## Under the hood

- **Claims are evidence-backed.** A claim citing a chunk_id that does not exist is discarded.
- **Citations are verified.** Grouped citations like `[Source 1, Source 2]` are each checked.
- **Cross-video synthesis.** Agreement and disagreement across creators is surfaced.
- **Scope-aware.** "Same stat for different countries" is flagged, not merged.
- **Cached.** Claims are cached by content hash, so re-runs do not re-call the LLM.
- **Rate-limit tolerant.** One central retry with exponential backoff for 429s, and
  `LLM_BACKEND=auto` falls through Gemini, Mistral and Grok on whichever keys you have.
