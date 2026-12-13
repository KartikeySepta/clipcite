# Launch checklist

For the owner. Work top to bottom; later steps link to things earlier steps create.

## 1. Rename and metadata

- [ ] Rename the repo (the remote is still `answergate`):
      `gh repo rename clipcite` ([docs](https://cli.github.com/manual/gh_repo_rename)).
      GitHub redirects the old URL. Check `git remote -v` afterwards and run
      `git remote set-url origin git@github.com:KartikeySepta/clipcite.git` if it did not update.
- [ ] Run `./scripts/setup-github-metadata.sh`. It sets the description, the homepage
      (https://kartikeysepta.github.io/clipcite/) and replaces the topics with the 20 in the script.
- [ ] Settings -> Pages: deploy from branch `main`, folder `/docs`.
- [ ] Re-render the social card from the repo root, then upload it in Settings -> General ->
      Social preview:

      ```bash
      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new \
        --hide-scrollbars --window-size=1280,640 --virtual-time-budget=4000 \
        --screenshot=docs/demo/social-card.png "file://$PWD/scripts/social-card.html"
      ```

- [ ] Google Search Console: add the property https://kartikeysepta.github.io/clipcite/ and
      submit `sitemap.xml`. Crawlers only read `robots.txt` at a host's root, so
      `docs/robots.txt` is ignored on a project page; the sitemap has to be submitted by hand.

## 2. Before PyPI

- [ ] `clipcite add` looks for `scraper/youtube.py` next to the package. The wheel does not
      include `scraper/`, so `add` and `batch` fail from a PyPI install today. Package the
      scraper (or vendor it into `rag/`) and test from a clean venv:
      `pip install dist/clipcite-0.1.0-py3-none-any.whl && clipcite add <url> test`.
- [ ] The MCP server has no console script. Add one (for example `clipcite-mcp`) so an MCP
      client and the MCP Registry can launch it with `uvx clipcite-mcp`.
- [ ] Confirm the skip report change (checked with no answer vs. not checked) has landed,
      since the README and guide describe it.

## 3. Publish

- [ ] PyPI as `clipcite` (the name was free on 2026-12-14):
      `python -m build && twine upload dist/*`, or set up
      [trusted publishing](https://docs.pypi.org/trusted-publishers/). Then drop the
      "not published yet" notes from `README.md` and `docs/index.html`.
- [ ] Tag the release: `git tag v0.1.0 && git push --tags`, then create a GitHub release
      with the notes below. The tag date matters for awesome-selfhosted later.

## 4. Submit

- [ ] [punkpeye/awesome-mcp-servers](https://github.com/punkpeye/awesome-mcp-servers): PR
      under "Search & Data Extraction" (or "Multimedia Process"), with the legend icons for
      Python, local service, and macOS/Windows/Linux.
- [ ] Official MCP Registry with the `mcp-publisher` CLI
      ([quickstart](https://github.com/modelcontextprotocol/registry/blob/main/docs/modelcontextprotocol-io/quickstart.mdx)):
      `brew install mcp-publisher`, add an `mcp-name: io.github.<your-login>/clipcite` line
      (an HTML comment is fine) to the README that ships to PyPI, then
      `mcp-publisher init`, `mcp-publisher login github`, `mcp-publisher publish`.
      Needs the PyPI package and the console script from step 2.
- [ ] [Ollama README](https://github.com/ollama/ollama), "Community Integrations" ->
      "RAG & Knowledge Bases": PR with one line.
- [ ] [EndoTheDev/Awesome-Ollama](https://github.com/EndoTheDev/Awesome-Ollama): PR.
- [ ] [Danielskry/Awesome-RAG](https://github.com/Danielskry/Awesome-RAG): PR.
- [ ] [openalternative.co](https://openalternative.co/submit): submit, and ask to be listed on
      the [NotebookLM alternatives](https://openalternative.co/alternatives/notebooklm) page.
- [ ] [alternativeto.net](https://alternativeto.net/software/notebooklm/): add clipcite as an
      alternative on the NotebookLM page (needs an account; the site blocks scripts, so check
      the URL in a browser).
- [ ] [Show HN](https://news.ycombinator.com/showhn.html), with the draft below. Post on a
      weekday morning US time and stay around to answer comments.
- [ ] Later: [awesome-selfhosted](https://github.com/awesome-selfhosted/awesome-selfhosted-data)
      requires a first release more than 4 months old, so not before the v0.1.0 tag is 4
      months old.

One line to reuse in list PRs:

> [clipcite](https://github.com/KartikeySepta/clipcite) - Ask a question across YouTube
> videos and get verbatim, timestamped clips, or no answer when none exists. Local with
> Ollama and Whisper. CLI, REST API and MCP server.

## Show HN draft

**Title:** Show HN: Clipcite, exact timestamped quotes from YouTube videos, or no answer

**Body:**

clipcite answers a question across a set of YouTube videos with verbatim, timestamped
quotes, and when none of the videos answer, it says so instead of returning the closest
passage. The model only picks a sentence number and the program slices the quote out of
the transcript, and a failed check shows up as an error, never as "nothing found". It
transcribes videos without captions, runs fully local with Ollama and Whisper (or with
Gemini), and comes with a CLI, REST API and MCP server; the live demo and the answer-gate
eval are linked from the README.

Demo: https://kartikeysepta.github.io/clipcite/demo/

## Release notes draft: v0.1.0

First tagged release, and the first under the name clipcite (previously answergate).

- `clipcite clips`: an answer gate that returns verbatim, timestamped clips that answer
  the question, or no answer. Clips that contradict each other are flagged. The skip
  report separates videos checked with no answer from videos not checked.
- Quotes are sliced from the transcript by sentence number, so the model never supplies
  the displayed text. Errors are reported as errors, never as "nothing found".
- Transcription from audio, so videos without captions work: Gemini by default, or local
  Whisper with `--engine local`.
- Local hybrid retrieval (vectors + BM25) with cross-encoder reranking.
- LLM backends: Gemini, Mistral, Grok and Ollama, with per-task routing.
- MCP server with `search_clips` and `list_workspaces`.
- REST API with background jobs for `/add` and `/batch`.
- Answer-gate eval on 24 hand-labeled examples: Gemini found 7 of 7 with 0 fabricated
  clips; `qwen2.5:7b` found 3 of 7 with 0 fabricated.

Known limitations: every timestamp is estimated from word position; the scraper's
`/transcribe` endpoint is synchronous; quotes are verbatim from the transcript, so speech
recognition errors carry through.
