import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";
import {
  ArrowRight,
  Cloud,
  FileText,
  HardDrive,
  Link2,
  List,
  Loader2,
  Upload,
  Video,
} from "lucide-react";
import { useAddVideo, useAddBatch, useAddText, useUploadDoc } from "@/hooks/useJobs";
import { useWorkspaces } from "@/hooks/useWorkspaces";
import { cn } from "@/lib/utils";

type Mode = "single" | "batch" | "text";
type Engine = "cloud" | "local";

export function NewResearchPage() {
  const navigate = useNavigate();
  const [mode, setMode] = useState<Mode>("single");
  const [engine, setEngine] = useState<Engine>("cloud");
  const [url, setUrl] = useState("");
  const [batchUrls, setBatchUrls] = useState("");
  const [workspaceId, setWorkspaceId] = useState("");
  const [textContent, setTextContent] = useState("");
  const [textTitle, setTextTitle] = useState("");
  const [docFile, setDocFile] = useState<File | null>(null);
  const [showWsDropdown, setShowWsDropdown] = useState(false);

  const { data: workspacesData } = useWorkspaces();
  const addVideo = useAddVideo();
  const addBatch = useAddBatch();
  const addTextMutation = useAddText();
  const uploadDocMutation = useUploadDoc();
  const isPending = addVideo.isPending || addBatch.isPending || addTextMutation.isPending || uploadDocMutation.isPending;

  const workspaces = workspacesData?.workspaces ?? [];
  const filteredWorkspaces = workspaces.filter(
    (w) => !workspaceId || w.id.toLowerCase().includes(workspaceId.toLowerCase())
  );
  const urlCount = batchUrls.split("\n").filter((u) => u.trim()).length;
  const existing = workspaces.find((w) => w.id === workspaceId.trim());

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const ws = workspaceId.trim();
    if (!ws) return toast.error("Enter a workspace name");

    if (mode === "single") {
      const u = url.trim();
      if (!u) return toast.error("Paste a YouTube URL");
      addVideo.mutate(
        { url: u, workspaceId: ws, engine },
        {
          onSuccess: (d) => navigate(`/processing/${d.job_id}`),
          onError: (err) => toast.error(err.message || "Could not queue the video"),
        }
      );
    } else if (mode === "batch") {
      const urls = batchUrls
        .split("\n")
        .map((u) => u.trim())
        .filter(Boolean);
      if (!urls.length) return toast.error("Add at least one URL");
      addBatch.mutate(
        { urls, workspaceId: ws, engine },
        {
          onSuccess: () => navigate("/processing"),
          onError: (err) => toast.error(err.message || "Could not queue the batch"),
        }
      );
    } else if (mode === "text") {
      if (docFile) {
        uploadDocMutation.mutate(
          { file: docFile, workspaceId: ws, title: textTitle.trim() || undefined },
          {
            onSuccess: (d) => navigate(`/processing/${d.job_id}`),
            onError: (err) => toast.error(err.message || "Could not upload document"),
          }
        );
      } else {
        const t = textContent.trim();
        if (!t || t.length < 10) return toast.error("Enter at least 10 characters of text");
        addTextMutation.mutate(
          { text: t, workspaceId: ws, title: textTitle.trim() || undefined },
          {
            onSuccess: (d) => navigate(`/processing/${d.job_id}`),
            onError: (err) => toast.error(err.message || "Could not process text"),
          }
        );
      }
    }
  }

  return (
    <div className="mx-auto max-w-2xl">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-2xl font-semibold tracking-tight text-foreground">
          New Research
        </h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Add YouTube sources to create or extend a research workspace. Each video
          is transcribed, indexed, and analyzed for claims.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Mode toggle */}
        <div className="rounded-xl border border-border bg-card p-6 shadow-sm">
          <label className="text-sm font-medium text-foreground">Source type</label>
          <div className="mt-3 flex gap-2">
            <ModeButton
              active={mode === "single"}
              onClick={() => setMode("single")}
              icon={Link2}
              label="Single URL"
            />
            <ModeButton
              active={mode === "batch"}
              onClick={() => setMode("batch")}
              icon={List}
              label="Multiple URLs"
            />
            <ModeButton
              active={mode === "text"}
              onClick={() => setMode("text")}
              icon={FileText}
              label="Text / Doc"
            />
          </div>

          {/* Input area */}
          <div className="mt-4">
            {mode === "single" ? (
              <div>
                <input
                  type="url"
                  autoFocus
                  placeholder="https://www.youtube.com/watch?v=…"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  className="w-full rounded-lg border border-input bg-background px-3 py-2.5 font-mono text-sm text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-ring"
                />
                <p className="mt-2 text-xs text-muted-foreground">
                  Supports youtube.com/watch, youtu.be, and /shorts links.
                </p>
              </div>
            ) : mode === "batch" ? (
              <div>
                <textarea
                  autoFocus
                  rows={5}
                  placeholder={"https://www.youtube.com/watch?v=…\nhttps://youtu.be/…\nhttps://www.youtube.com/watch?v=…"}
                  value={batchUrls}
                  onChange={(e) => setBatchUrls(e.target.value)}
                  className="w-full rounded-lg border border-input bg-background px-3 py-2.5 font-mono text-sm leading-relaxed text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-ring"
                />
                <p className="mt-2 text-xs text-muted-foreground">
                  One URL per line, up to 50. Each becomes its own processing job.
                  {urlCount > 0 && (
                    <span className="ml-1 font-medium text-foreground">
                      {urlCount} URL{urlCount !== 1 ? "s" : ""} queued.
                    </span>
                  )}
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                <div>
                  <label className="text-xs font-medium text-muted-foreground">Title (optional)</label>
                  <input
                    type="text"
                    placeholder="e.g. Research Notes, Meeting Transcript"
                    value={textTitle}
                    onChange={(e) => setTextTitle(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-ring"
                  />
                </div>
                <div>
                  <label className="text-xs font-medium text-muted-foreground">Paste your text</label>
                  <textarea
                    rows={8}
                    placeholder="Paste your text content here — articles, notes, transcripts, research material…"
                    value={textContent}
                    onChange={(e) => setTextContent(e.target.value)}
                    className="mt-1 w-full rounded-lg border border-input bg-background px-3 py-2.5 text-sm leading-relaxed text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-ring"
                  />
                  <p className="mt-1 text-xs text-muted-foreground">
                    {textContent.length > 0 && <span className="font-medium text-foreground">{textContent.length.toLocaleString()} chars</span>}
                  </p>
                </div>
                <div className="relative">
                  <label className="text-xs font-medium text-muted-foreground">Or upload a file</label>
                  <div className="mt-1 flex items-center gap-3">
                    <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-dashed border-border px-4 py-2.5 text-sm text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground">
                      <Upload className="h-4 w-4" />
                      {docFile ? docFile.name : "Choose .txt, .md, or .pdf"}
                      <input
                        type="file"
                        accept=".txt,.md,.pdf"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) setDocFile(f);
                          e.target.value = ""; // so picking the same file again still fires
                        }}
                      />
                    </label>
                    {docFile && (
                      <button
                        type="button"
                        onClick={() => setDocFile(null)}
                        className="text-xs text-muted-foreground hover:text-foreground"
                      >
                        Remove
                      </button>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Workspace */}
        <div className="rounded-xl border border-border bg-card p-6 shadow-sm">
          <label htmlFor="ws" className="text-sm font-medium text-foreground">
            Research workspace
          </label>
          <p className="mt-1 text-xs text-muted-foreground">
            Select an existing workspace or type a new name.
          </p>
          <div className="relative mt-3">
            <input
              id="ws"
              type="text"
              placeholder="e.g. ai-agents-2024"
              value={workspaceId}
              onChange={(e) => setWorkspaceId(e.target.value)}
              onFocus={() => setShowWsDropdown(true)}
              onBlur={() => setTimeout(() => setShowWsDropdown(false), 150)}
              autoComplete="off"
              className="w-full rounded-lg border border-input bg-background px-3 py-2.5 font-mono text-sm text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-ring"
            />
            {showWsDropdown && filteredWorkspaces.length > 0 && (
              <div className="absolute z-10 mt-1 max-h-48 w-full overflow-y-auto rounded-lg border border-border bg-card shadow-lg">
                {filteredWorkspaces.map((w) => (
                  <button
                    key={w.id}
                    type="button"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => {
                      setWorkspaceId(w.id);
                      setShowWsDropdown(false);
                    }}
                    className="flex w-full items-center justify-between px-3 py-2 text-left text-sm transition-colors hover:bg-secondary"
                  >
                    <span className="font-mono text-foreground">{w.id}</span>
                    <span className="text-xs text-muted-foreground">
                      {w.videos} video{w.videos !== 1 ? "s" : ""} · {w.claims} claims
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Existing workspace hint */}
          {existing && (
            <div className="mt-3 flex items-center gap-2 rounded-lg bg-primary/5 px-3 py-2">
              <div className="h-1.5 w-1.5 rounded-full bg-primary" />
              <p className="text-xs text-muted-foreground">
                Adding to <span className="font-medium text-foreground">{existing.id}</span> ·{" "}
                {existing.videos} source{existing.videos !== 1 ? "s" : ""}, {existing.claims} claims.
                New material will be compared with existing sources.
              </p>
            </div>
          )}
        </div>

        {/* Engine selection */}
        <div className="rounded-xl border border-border bg-card p-6 shadow-sm">
          <label className="text-sm font-medium text-foreground">
            Transcription engine
          </label>
          <div className="mt-3 flex gap-2">
            <ModeButton
              active={engine === "cloud"}
              onClick={() => setEngine("cloud")}
              icon={Cloud}
              label="Cloud (Gemini)"
              description="Fast and accurate"
            />
            <ModeButton
              active={engine === "local"}
              onClick={() => setEngine("local")}
              icon={HardDrive}
              label="Local (Whisper)"
              description="No API cost, handles long videos"
            />
          </div>
        </div>

        {/* Pipeline preview */}
        <div className="rounded-xl border border-dashed border-border bg-secondary/30 p-4">
          <p className="text-xs font-medium text-muted-foreground">Pipeline steps</p>
          <div className="mt-2 flex flex-wrap items-center gap-1 text-xs text-muted-foreground">
            {(mode === "text"
              ? ["Chunk & Index", "Extract Claims", "Cluster", "Synthesize", "Generate Report"]
              : ["Download", "Transcribe", "Chunk & Index", "Extract Claims", "Cluster", "Synthesize", "Generate Report"]
            ).map((step, i, arr) => (
              <span key={step} className="flex items-center gap-1">
                <span className="rounded bg-secondary px-1.5 py-0.5">{step}</span>
                {i < arr.length - 1 && (
                  <ArrowRight className="h-3 w-3 text-muted-foreground/40" />
                )}
              </span>
            ))}
          </div>
        </div>

        {/* Submit */}
        <div className="flex items-center justify-end gap-3 pt-2">
          <button
            type="button"
            onClick={() => navigate(-1)}
            className="rounded-lg px-4 py-2.5 text-sm text-muted-foreground transition-colors hover:text-foreground"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={isPending}
            className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground shadow-sm transition-opacity hover:opacity-90 disabled:opacity-50"
          >
            {isPending ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Queueing…
              </>
            ) : (
              <>
                <Video className="h-4 w-4" />
                {mode === "text"
                  ? docFile ? "Upload & analyze" : "Analyze text"
                  : mode === "single"
                    ? "Start research"
                    : `Process ${urlCount || ""} sources`.trim()}
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}

function ModeButton({
  active,
  onClick,
  icon: Icon,
  label,
  description,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  description?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "flex flex-1 items-center gap-3 rounded-lg border px-4 py-3 text-left transition-all",
        active
          ? "border-primary bg-primary/5 text-foreground"
          : "border-border bg-background text-muted-foreground hover:border-primary/30 hover:text-foreground"
      )}
    >
      <Icon className={cn("h-4 w-4", active ? "text-primary" : "")} />
      <div>
        <p className="text-sm font-medium">{label}</p>
        {description && <p className="text-[11px] text-muted-foreground">{description}</p>}
      </div>
    </button>
  );
}
