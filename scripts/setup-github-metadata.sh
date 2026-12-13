#!/usr/bin/env bash
# Set the GitHub repo description, homepage and topics.
#
# These fields are most of GitHub's discovery surface: the description becomes the repo
# page's <title> and Google's snippet, and topics put the repo on GitHub's topic pages. A
# repo with neither can only be found by people who already know it exists.
#
# Requires the gh CLI:  brew install gh && gh auth login
#
#   ./scripts/setup-github-metadata.sh
#
# Run it after `gh repo rename clipcite` (see LAUNCH.md). Re-runnable: it sets the
# description and homepage, and replaces the full topic list, so a second run changes
# nothing.

set -euo pipefail

command -v gh >/dev/null 2>&1 || {
  echo "gh not found. Install it first:  brew install gh && gh auth login" >&2
  exit 1
}

DESCRIPTION="Open-source, local NotebookLM alternative for YouTube research. Ask a question across many videos and get timestamped clips with verbatim quotes, conflicts flagged, or no answer when none exists. Transcribes videos without captions (Whisper). Hybrid search + reranking, Ollama or Gemini. CLI, REST API and MCP server."

HOMEPAGE="https://kartikeysepta.github.io/clipcite/"

# GitHub allows 20. The first few are phrases people search for; the rest place the repo on
# the topic pages for what it is built from and who it is for.
TOPICS=(
  notebooklm-alternative
  video-search
  youtube-transcript
  notebooklm
  hallucination
  citations
  question-answering
  hybrid-search
  semantic-search
  retrieval-augmented-generation
  local-llm
  whisper
  youtube
  ollama
  local-first
  mcp-server
  self-hosted
  rag
  mcp
  claude-code
)

if (( ${#DESCRIPTION} > 350 )); then
  echo "Description is ${#DESCRIPTION} chars; GitHub's limit is 350." >&2
  exit 1
fi
if (( ${#TOPICS[@]} > 20 )); then
  echo "${#TOPICS[@]} topics; GitHub's limit is 20." >&2
  exit 1
fi

echo "Setting description (${#DESCRIPTION} chars) and homepage..."
gh repo edit --description "$DESCRIPTION" --homepage "$HOMEPAGE"

# PUT /topics replaces the whole list, so topics from earlier runs (gemini, qdrant, fastapi,
# python, cli, privacy, timestamps, ...) are dropped in the same call.
echo "Replacing topics with these ${#TOPICS[@]}..."
args=()
for t in "${TOPICS[@]}"; do args+=(-f "names[]=$t"); done
gh api --method PUT "repos/{owner}/{repo}/topics" "${args[@]}" --silent

echo
echo "Done. Verify:"
echo "  gh repo view --json name,description,homepageUrl,repositoryTopics"
echo
echo "If the repo is not called clipcite yet, rename it first and run this again:"
echo
echo "    gh repo rename clipcite"
echo
echo "GitHub keeps redirects from the old URL, so links you have already shared"
echo "keep working."
echo
echo "Two things gh cannot do. Set them in the web UI:"
echo "  1. Social preview: Settings -> General -> Social preview."
echo "     Re-render docs/demo/social-card.png from scripts/social-card.html"
echo "     first (LAUNCH.md has the command), then upload it (1280x640)."
echo "  2. Pages: Settings -> Pages -> deploy from branch main, folder /docs."
echo "     That publishes the guide and the demo the README links to."
