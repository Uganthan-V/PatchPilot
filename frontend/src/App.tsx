import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

type ThemeMode = "orange" | "green";
type NodeStatus = "idle" | "active" | "done" | "skipped" | "error";

interface Preset {
  id: string;
  title: string;
  description: string;
  badge: string;
  expected_category: string;
  incident_text: string;
}

interface HealthStatus {
  fastapi: boolean;
  code_rag_mcp: boolean;
  docker: boolean;
}

interface RetrievedChunk {
  file_path: string;
  start_line: number;
  end_line: number;
  preview: string;
}

interface CompletePayload {
  run_id: string;
  status: string;
  category: string;
  reasoning: string;
  root_cause: string;
  repro_test_file: string;
  unified_diff: string;
  github_url: string;
  publish_note: string;
  report_text: string;
  patch_attempts: number;
  sandbox_stage: string;
  retrieved_chunks: RetrievedChunk[];
  total_prompt_tokens: number;
  total_cached_tokens: number;
  total_output_tokens: number;
  trace_log: string[];
}

type GraphNodeId =
  | "parse_incident"
  | "retrieve_code"
  | "classify_incident"
  | "generate_patch"
  | "validate_and_test"
  | "emit_pr_ready_summary"
  | "emit_ops_report"
  | "emit_human_escalation"
  | "github_publisher";

const ALL_GRAPH_NODES: GraphNodeId[] = [
  "parse_incident",
  "retrieve_code",
  "classify_incident",
  "generate_patch",
  "validate_and_test",
  "emit_pr_ready_summary",
  "emit_ops_report",
  "emit_human_escalation",
  "github_publisher",
];

function buildInitialNodeStates(): Record<GraphNodeId, NodeStatus> {
  return ALL_GRAPH_NODES.reduce(
    (acc, id) => {
      acc[id] = "idle";
      return acc;
    },
    {} as Record<GraphNodeId, NodeStatus>
  );
}

function estimateRunCost(promptTokens: number, cachedTokens: number, outputTokens: number): string {
  const uncachedPrompt = Math.max(0, promptTokens - cachedTokens);
  // Approximate Gemini Flash-Lite pricing per 1M tokens ($0.10/1M in, $0.025/1M cached, $0.40/1M out)
  const cost =
    (uncachedPrompt * 0.10 + cachedTokens * 0.025 + outputTokens * 0.40) / 1_000_000;
  return `$${cost.toFixed(4)}`;
}

function DiffViewer({ diff }: { diff: string }) {
  if (!diff.trim()) return null;
  const lines = diff.split("\n");
  return (
    <div className="rounded border border-[#1C1F24] bg-[#0B0D10] overflow-hidden">
      <div className="max-h-80 overflow-y-auto font-mono text-[11.5px] leading-5">
        {lines.map((line, idx) => {
          let rowCls = "text-slate-300";
          if (line.startsWith("+") && !line.startsWith("+++")) {
            rowCls = "bg-[#22C55E]/12 text-[#86EFAC]";
          } else if (line.startsWith("-") && !line.startsWith("---")) {
            rowCls = "bg-rose-500/12 text-rose-300";
          } else if (line.startsWith("@@")) {
            rowCls = "bg-sky-500/10 text-sky-300";
          } else if (line.startsWith("---") || line.startsWith("+++")) {
            rowCls = "text-slate-500 bg-[#111317]";
          }
          return (
            <div key={idx} className={`flex px-3 py-0.5 whitespace-pre ${rowCls}`}>
              <span className="w-8 shrink-0 select-none text-right pr-3 text-slate-600">
                {idx + 1}
              </span>
              <span className="flex-1 overflow-x-auto">{line || " "}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

interface DagNodeCardProps {
  label: string;
  sublabel?: string;
  status: NodeStatus;
  durationSec?: number;
  badgeText?: string;
}

function DagNodeCard({ label, sublabel, status, durationSec, badgeText }: DagNodeCardProps) {
  const isActive = status === "active";
  const isDone = status === "done";
  const isSkipped = status === "skipped";
  const isError = status === "error";

  let borderStyle: React.CSSProperties = { borderColor: "#1C1F24", backgroundColor: "#111317" };
  let titleCls = "text-slate-200";

  if (isActive) {
    borderStyle = {
      borderColor: "var(--accent)",
      backgroundColor: "var(--accent-soft)",
      boxShadow: "0 0 18px var(--accent-glow)",
    };
    titleCls = "text-white";
  } else if (isDone) {
    borderStyle = {
      borderColor: "rgba(34, 197, 94, 0.45)",
      backgroundColor: "rgba(34, 197, 94, 0.06)",
    };
    titleCls = "text-[#86EFAC]";
  } else if (isError) {
    borderStyle = {
      borderColor: "rgba(244, 63, 94, 0.5)",
      backgroundColor: "rgba(244, 63, 94, 0.08)",
    };
    titleCls = "text-rose-300";
  } else if (isSkipped) {
    borderStyle = {
      borderColor: "#1C1F24",
      backgroundColor: "#0B0D10",
      borderStyle: "dashed",
    };
    titleCls = "text-slate-500";
  }

  return (
    <div
      style={borderStyle}
      className={`relative rounded border px-2.5 py-2 text-center transition-all ${
        isActive ? "animate-pulse" : ""
      }`}
    >
      <div className="flex items-center justify-center gap-1.5 mb-0.5">
        {isDone && (
          <span className="inline-block h-2 w-2 rounded-full bg-[#22C55E]" />
        )}
        {isActive && (
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ backgroundColor: "var(--accent)" }}
          />
        )}
        {isSkipped && <span className="inline-block h-1.5 w-1.5 rounded-full bg-slate-600" />}
        {!isDone && !isActive && !isSkipped && (
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-slate-700" />
        )}
        <span className={`text-[11px] font-medium leading-tight ${titleCls}`}>{label}</span>
      </div>

      <div className="font-mono text-[10px] text-slate-500">
        {durationSec !== undefined
          ? `${durationSec.toFixed(1)}s`
          : isSkipped
          ? "SKIPPED"
          : sublabel || "ready"}
      </div>

      {badgeText && (
        <span
          style={{
            backgroundColor: "var(--accent-soft)",
            borderColor: "var(--accent-border)",
            color: "var(--accent-text)",
          }}
          className="mt-1 inline-block rounded border px-1.5 py-0.5 font-mono text-[9.5px] font-medium"
        >
          {badgeText}
        </span>
      )}
    </div>
  );
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>("orange");
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [incidentText, setIncidentText] = useState<string>("");
  const [health, setHealth] = useState<HealthStatus>({
    fastapi: false,
    code_rag_mcp: false,
    docker: false,
  });

  const [isRunning, setIsRunning] = useState(false);
  const [runId, setRunId] = useState<string>("");
  const [nodeStates, setNodeStates] = useState<Record<GraphNodeId, NodeStatus>>(
    buildInitialNodeStates
  );
  const [nodeDurations, setNodeDurations] = useState<Partial<Record<GraphNodeId, number>>>({});
  const [traceLog, setTraceLog] = useState<string[]>([]);
  const [patchAttempts, setPatchAttempts] = useState(0);
  const [promptTokens, setPromptTokens] = useState(0);
  const [cachedTokens, setCachedTokens] = useState(0);
  const [outputTokens, setOutputTokens] = useState(0);
  const [elapsedSec, setElapsedSec] = useState<number | null>(null);
  const [completeData, setCompleteData] = useState<CompletePayload | null>(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [chunksExpanded, setChunksExpanded] = useState(false);

  const [isPublishing, setIsPublishing] = useState(false);
  const [publishedUrl, setPublishedUrl] = useState("");
  const [publishNote, setPublishNote] = useState("");
  const [publishError, setPublishError] = useState("");

  const eventSourceRef = useRef<EventSource | null>(null);
  const runStartRef = useRef<number>(0);

  async function refreshHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (res.ok) {
        const data = await res.json();
        setHealth({
          fastapi: Boolean(data.fastapi),
          code_rag_mcp: Boolean(data.code_rag_mcp),
          docker: Boolean(data.docker),
        });
      } else {
        setHealth({ fastapi: false, code_rag_mcp: false, docker: false });
      }
    } catch {
      setHealth({ fastapi: false, code_rag_mcp: false, docker: false });
    }
  }

  useEffect(() => {
    refreshHealth();
    fetch(`${API_BASE}/api/presets`)
      .then((r) => r.json())
      .then((data: Preset[]) => {
        setPresets(data);
        if (data.length > 0) {
          setSelectedPresetId(data[0].id);
          setIncidentText(data[0].incident_text);
        }
      })
      .catch(() => {});

    return () => {
      eventSourceRef.current?.close();
    };
  }, []);

  const cachePct = useMemo(() => {
    if (!promptTokens) return "0%";
    return `${((cachedTokens / promptTokens) * 100).toFixed(1)}%`;
  }, [promptTokens, cachedTokens]);

  const estCost = useMemo(
    () => estimateRunCost(promptTokens, cachedTokens, outputTokens),
    [promptTokens, cachedTokens, outputTokens]
  );

  function selectPreset(preset: Preset) {
    setSelectedPresetId(preset.id);
    setIncidentText(preset.incident_text);
  }

  async function handleRun() {
    if (!incidentText.trim() || isRunning) return;
    eventSourceRef.current?.close();

    setIsRunning(true);
    setErrorMsg("");
    setCompleteData(null);
    setPublishedUrl("");
    setPublishNote("");
    setPublishError("");
    setTraceLog([]);
    setPatchAttempts(0);
    setPromptTokens(0);
    setCachedTokens(0);
    setOutputTokens(0);
    setElapsedSec(null);
    setNodeDurations({});
    setChunksExpanded(false);

    const init = buildInitialNodeStates();
    init.parse_incident = "active";
    setNodeStates(init);
    runStartRef.current = performance.now();

    try {
      // Always run safely in dry-run mode first; posting happens explicitly via bottom button
      const res = await fetch(`${API_BASE}/api/triage`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ incident_text: incidentText, publish: false }),
      });
      if (!res.ok) {
        throw new Error(`POST /api/triage failed (${res.status})`);
      }
      const { run_id } = (await res.json()) as { run_id: string };
      setRunId(run_id);

      const es = new EventSource(`${API_BASE}/api/stream/${run_id}`);
      eventSourceRef.current = es;

      es.onmessage = (evt) => {
        const data = JSON.parse(evt.data);
        if (data.type === "node_update") {
          const nodeName = data.node as GraphNodeId;
          setTraceLog(data.trace_log || []);
          setPatchAttempts(data.patch_attempts || 0);
          setPromptTokens(data.total_prompt_tokens || 0);
          setCachedTokens(data.total_cached_tokens || 0);
          setOutputTokens(data.total_output_tokens || 0);

          if (typeof data.node_duration_sec === "number") {
            setNodeDurations((prev) => ({
              ...prev,
              [nodeName]: data.node_duration_sec,
            }));
          }

          setNodeStates((prev) => {
            const next = { ...prev };
            if (nodeName in next) {
              next[nodeName] = "done";
            }
            if (nodeName === "parse_incident") {
              next.retrieve_code = "active";
            } else if (nodeName === "retrieve_code") {
              next.classify_incident = "active";
            } else if (nodeName === "classify_incident") {
              if (next.generate_patch !== "done") {
                next.generate_patch = "active";
              }
            } else if (nodeName === "generate_patch") {
              next.validate_and_test = "active";
            } else if (nodeName === "validate_and_test") {
              if (data.sandbox_stage === "tdd_passed") {
                next.emit_pr_ready_summary = "active";
              } else if (data.patch_attempts >= 3) {
                next.emit_human_escalation = "active";
              } else {
                next.generate_patch = "active";
              }
            }
            return next;
          });
        } else if (data.type === "complete") {
          const payload = data as CompletePayload;
          setCompleteData(payload);
          setTraceLog(payload.trace_log || []);
          setPatchAttempts(payload.patch_attempts || 0);
          setPromptTokens(payload.total_prompt_tokens || 0);
          setCachedTokens(payload.total_cached_tokens || 0);
          setOutputTokens(payload.total_output_tokens || 0);
          setElapsedSec((performance.now() - runStartRef.current) / 1000);

          setNodeStates((prev) => {
            const next = { ...prev };
            const isOps = payload.status.startsWith("ops_report:");
            const isHuman = payload.status === "needs_human_review";

            if (isOps) {
              next.generate_patch = "skipped";
              next.validate_and_test = "skipped";
              next.emit_pr_ready_summary = "skipped";
              next.emit_human_escalation = "skipped";
              next.emit_ops_report = "done";
              next.github_publisher = "skipped";
            } else if (isHuman) {
              next.emit_ops_report = "skipped";
              next.emit_pr_ready_summary = "skipped";
              next.emit_human_escalation = "done";
              next.github_publisher = "skipped";
            } else {
              next.emit_ops_report = "skipped";
              next.emit_human_escalation = "skipped";
              next.emit_pr_ready_summary = "done";
              next.github_publisher = "skipped";
            }
            return next;
          });
          setIsRunning(false);
          es.close();
        } else if (data.type === "error") {
          setErrorMsg(data.detail || "Workflow error");
          setIsRunning(false);
          es.close();
        }
      };

      es.onerror = () => {
        setIsRunning(false);
        es.close();
      };
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setIsRunning(false);
    }
  }

  async function handlePostToGitHub() {
    if (!runId || !completeData || isPublishing || publishedUrl) return;
    setIsPublishing(true);
    setPublishError("");
    try {
      const res = await fetch(`${API_BASE}/api/publish/${runId}`, {
        method: "POST",
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `POST /api/publish failed (${res.status})`);
      }
      const data = (await res.json()) as {
        github_url: string;
        publish_note: string;
      };
      setPublishedUrl(data.github_url);
      setPublishNote(data.publish_note);
      setNodeStates((prev) => ({
        ...prev,
        github_publisher: "done",
      }));
    } catch (err) {
      setPublishError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsPublishing(false);
    }
  }

  const canPostToGitHub =
    !isRunning &&
    completeData !== null &&
    (completeData.status === "pr_ready" || completeData.status.startsWith("ops_report:")) &&
    !publishedUrl;

  const isPrReady = completeData?.status === "pr_ready";
  const isOpsReport = Boolean(completeData?.status.startsWith("ops_report:"));
  const isHumanReview = completeData?.status === "needs_human_review";

  const phaseAPassed =
    completeData?.sandbox_stage === "tdd_passed" ||
    traceLog.some((l) => l.includes("DOCKER TDD PASSED"));
  const phaseBPassed = phaseAPassed;

  const statusPillText = isRunning
    ? "RUNNING"
    : completeData
    ? completeData.status.toUpperCase()
    : "IDLE";

  return (
    <div data-theme={theme} className="min-h-screen bg-[#090A0C] text-[#F3F4F6]">
      {/* Top Header Bar */}
      <header className="border-b border-[#1C1F24] bg-[#0B0D10]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div
              style={{ backgroundColor: "var(--accent)" }}
              className="flex h-9 w-9 items-center justify-center rounded-md text-sm font-bold text-black shadow-sm"
            >
              PP
            </div>
            <div>
              <h1 className="text-[15px] font-semibold tracking-tight text-white">
                PatchPilot Live Triage
              </h1>
              <p className="font-mono text-[11px] text-slate-400">
                LangGraph · Code RAG (MCP) · Offline Docker 2-Phase TDD
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {(
              [
                ["FastAPI", health.fastapi],
                ["Code RAG MCP (8765)", health.code_rag_mcp],
                ["Docker Sandbox", health.docker],
              ] as const
            ).map(([label, ok]) => (
              <span
                key={label}
                className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] ${
                  ok
                    ? "border-[#22C55E]/35 bg-[#22C55E]/10 text-[#86EFAC]"
                    : "border-rose-500/35 bg-rose-500/10 text-rose-300"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    ok ? "bg-[#22C55E]" : "bg-rose-400"
                  }`}
                />
                {label}
              </span>
            ))}

            <button
              onClick={refreshHealth}
              className="rounded border border-[#1C1F24] bg-[#111317] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600 transition"
              title="Refresh service health"
            >
              ↻
            </button>

            {/* Orange / Green Theme Switcher */}
            <div className="flex items-center rounded border border-[#1C1F24] bg-[#111317] p-0.5 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => setTheme("orange")}
                className={`flex items-center gap-1.5 rounded px-2 py-1 transition ${
                  theme === "orange"
                    ? "bg-[#E85D2A]/20 text-[#FF8A5B] border border-[#E85D2A]/45"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                <span className="h-2 w-2 rounded-full bg-[#E85D2A]" />
                Orange
              </button>
              <button
                type="button"
                onClick={() => setTheme("green")}
                className={`flex items-center gap-1.5 rounded px-2 py-1 transition ${
                  theme === "green"
                    ? "bg-[#22C55E]/20 text-[#4ADE80] border border-[#22C55E]/45"
                    : "text-slate-400 hover:text-slate-200 border border-transparent"
                }`}
              >
                <span className="h-2 w-2 rounded-full bg-[#22C55E]" />
                Green
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main 2-Column Layout */}
      <main className="mx-auto grid max-w-[1440px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
        {/* Left Column (~35% = 4 cols) */}
        <section className="space-y-5 lg:col-span-4">
          {/* 01 · SIMULATED CRASH TRIGGERS */}
          <div>
            <div className="mb-2.5 flex items-center justify-between font-mono text-[11px] uppercase tracking-wider text-slate-400">
              <span>01 · SIMULATED CRASH TRIGGERS</span>
              <span className="text-slate-500">{presets.length} loaded</span>
            </div>
            <div className="space-y-2.5">
              {presets.map((preset) => {
                const isSelected = selectedPresetId === preset.id;
                const isCodeBug = preset.expected_category === "code_bug";
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => selectPreset(preset)}
                    style={
                      isSelected
                        ? {
                            borderColor: "var(--accent)",
                            backgroundColor: "var(--accent-soft)",
                          }
                        : undefined
                    }
                    className={`w-full rounded border p-3.5 text-left transition ${
                      isSelected
                        ? ""
                        : "border-[#1C1F24] bg-[#111317] hover:border-[#2C313A]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2.5">
                      <span className="text-[13px] font-medium leading-snug text-slate-100">
                        {preset.title}
                      </span>
                      <span
                        style={
                          isCodeBug
                            ? {
                                backgroundColor: "var(--accent-soft)",
                                borderColor: "var(--accent-border)",
                                color: "var(--accent-text)",
                              }
                            : undefined
                        }
                        className={`shrink-0 rounded border px-2 py-0.5 font-mono text-[10px] ${
                          isCodeBug
                            ? ""
                            : "border-sky-500/35 bg-sky-500/10 text-sky-300"
                        }`}
                      >
                        {preset.badge}
                      </span>
                    </div>
                    <p className="mt-1.5 text-[11.5px] leading-relaxed text-slate-400">
                      {preset.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 02 · CUSTOM STACK TRACE / INCIDENT */}
          <div>
            <div className="mb-2.5 font-mono text-[11px] uppercase tracking-wider text-slate-400">
              02 · CUSTOM STACK TRACE / INCIDENT
            </div>
            <div className="rounded border border-[#1C1F24] bg-[#111317] p-3">
              <textarea
                rows={5}
                value={incidentText}
                onChange={(e) => setIncidentText(e.target.value)}
                placeholder="Paste stack trace, TypeError, or API error..."
                className="w-full rounded border border-[#1C1F24] bg-[#0B0D10] p-3 font-mono text-[12px] leading-relaxed text-slate-200 placeholder-slate-600 focus:outline-none"
                style={{
                  borderColor: incidentText ? "#252932" : "#1C1F24",
                }}
              />
              <button
                type="button"
                disabled={isRunning || !incidentText.trim()}
                onClick={handleRun}
                style={
                  isRunning || !incidentText.trim()
                    ? undefined
                    : { backgroundColor: "var(--accent)" }
                }
                className="mt-3 flex w-full items-center justify-center gap-2 rounded py-2.5 text-[13px] font-semibold text-black transition disabled:cursor-not-allowed disabled:bg-[#1C1F24] disabled:text-slate-500"
              >
                {isRunning ? "Running PatchPilot..." : "▶ Run PatchPilot"}
              </button>
            </div>
          </div>
        </section>

        {/* Right Column (~65% = 8 cols) */}
        <section className="space-y-4 lg:col-span-8">
          {/* Top 5-Cell KPI Strip */}
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
            <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                PROMPT TOKENS
              </div>
              <div className="font-dot mt-1 text-2xl text-white">
                {promptTokens.toLocaleString()}
              </div>
              <div className="font-mono text-[10px] text-slate-500">{cachePct} cached</div>
            </div>

            <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                OUTPUT TOKENS
              </div>
              <div className="font-dot mt-1 text-2xl text-white">
                {outputTokens.toLocaleString()}
              </div>
              <div className="font-mono text-[10px] text-slate-500">gemini-3.5-flash-lite</div>
            </div>

            <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                TDD ATTEMPTS
              </div>
              <div
                className="font-dot mt-1 text-2xl"
                style={{ color: "var(--accent)" }}
              >
                {patchAttempts} / 3
              </div>
              <div className="mt-1 flex items-center gap-1 font-mono text-[10px]">
                {[1, 2, 3].map((slot) => (
                  <span
                    key={slot}
                    className="inline-block h-2.5 w-2.5 rounded-[2px] border"
                    style={
                      slot <= patchAttempts
                        ? {
                            backgroundColor: "var(--accent)",
                            borderColor: "var(--accent)",
                          }
                        : {
                            backgroundColor: "#0B0D10",
                            borderColor: "#2C313A",
                          }
                    }
                  />
                ))}
              </div>
            </div>

            <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                EST. RUN COST
              </div>
              <div className="font-dot mt-1 text-2xl text-white">{estCost}</div>
              <div className="font-mono text-[10px] text-slate-500">API token billing</div>
            </div>

            <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                RUN STATUS
              </div>
              <div className="mt-1.5">
                <span
                  className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${
                    isPrReady
                      ? "border-[#22C55E]/40 bg-[#22C55E]/10 text-[#4ADE80]"
                      : isOpsReport
                      ? "border-sky-500/40 bg-sky-500/10 text-sky-300"
                      : isHumanReview
                      ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                      : isRunning
                      ? "border-amber-500/40 bg-amber-500/10 text-amber-300"
                      : "border-[#1C1F24] bg-[#0B0D10] text-slate-400"
                  }`}
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-current" />
                  {statusPillText}
                </span>
              </div>
              <div className="font-mono mt-1 text-[10px] text-slate-500">
                {elapsedSec !== null ? `${elapsedSec.toFixed(1)}s` : isRunning ? "streaming..." : "—"}
              </div>
            </div>
          </div>

          {/* 03 · LIVE LANGGRAPH EXECUTION STREAM (Non-linear Cyclical DAG) */}
          <div className="rounded border border-[#1C1F24] bg-[#111317] p-4">
            <div className="mb-3 flex items-center justify-between">
              <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                03 · LIVE LANGGRAPH EXECUTION STREAM
              </span>
              <span className="font-mono text-[10px] text-slate-500">
                Cyclical StateGraph · Conditional Routing & Reflexion Loop
              </span>
            </div>

            <div className="relative overflow-x-auto rounded border border-[#1C1F24] bg-[#0B0D10] p-4">
              {/* SVG Connector Layer behind DAG nodes */}
              <div className="min-w-[680px]">
                {/* Loopback arc label above Row 1 */}
                <div className="mb-1.5 grid grid-cols-12 items-center">
                  <div className="col-span-3" />
                  <div className="col-span-6 flex items-center justify-center">
                    <span className="rounded border border-[#1C1F24] bg-[#111317] px-2 py-0.5 font-mono text-[9.5px] text-slate-400">
                      ↺ needs_more_context (&lt; 2 hops)
                    </span>
                  </div>
                  <div className="col-span-3" />
                </div>

                {/* Row 1: Parse -> Retrieve -> Classify -> Ops Branch -> Publisher */}
                <div className="grid grid-cols-12 items-center gap-2">
                  <div className="col-span-2">
                    <DagNodeCard
                      label="Parse Incident"
                      status={nodeStates.parse_incident}
                      durationSec={nodeDurations.parse_incident}
                    />
                  </div>
                  <div className="col-span-1 text-center font-mono text-xs text-slate-600">→</div>
                  <div className="col-span-2">
                    <DagNodeCard
                      label="Retrieve Code RAG"
                      status={nodeStates.retrieve_code}
                      durationSec={nodeDurations.retrieve_code}
                    />
                  </div>
                  <div className="col-span-1 text-center font-mono text-xs text-slate-600">→</div>
                  <div className="col-span-2">
                    <DagNodeCard
                      label="Classify Gate"
                      status={nodeStates.classify_incident}
                      durationSec={nodeDurations.classify_incident}
                    />
                  </div>
                  <div className="col-span-1 text-center font-mono text-[10px] text-sky-400/80">
                    ─ ops ─▶
                  </div>
                  <div className="col-span-3 grid grid-cols-2 gap-2">
                    <DagNodeCard
                      label="Ops Report"
                      status={nodeStates.emit_ops_report}
                      durationSec={nodeDurations.emit_ops_report}
                    />
                    <DagNodeCard
                      label="GitHub Post"
                      sublabel={publishedUrl ? "posted" : "bottom action"}
                      status={nodeStates.github_publisher}
                    />
                  </div>
                </div>

                {/* Branch Connector Row */}
                <div className="my-2 grid grid-cols-12 items-center font-mono text-[10px]">
                  <div className="col-span-6" />
                  <div
                    className="col-span-2 text-center"
                    style={{ color: "var(--accent-text)" }}
                  >
                    ↓ code_bug
                  </div>
                  <div className="col-span-4 text-center text-slate-500">
                    ↺ reflexion retry (&lt; 3) · ↑ publish on approve
                  </div>
                </div>

                {/* Row 2: Cyclical Patch Loop -> Emit Report / Human Review */}
                <div className="grid grid-cols-12 items-center gap-2">
                  <div className="col-span-3 flex items-center justify-end pr-2 font-mono text-[10px] text-slate-500">
                    <span className="rounded border border-[#1C1F24] bg-[#111317] px-2 py-1">
                      TDD Reflexion Loop
                    </span>
                  </div>
                  <div className="col-span-3">
                    <DagNodeCard
                      label="Generate Patch"
                      status={nodeStates.generate_patch}
                      durationSec={nodeDurations.generate_patch}
                    />
                  </div>
                  <div className="col-span-1 text-center font-mono text-xs text-slate-500">
                    ⇄
                  </div>
                  <div className="col-span-3">
                    <DagNodeCard
                      label="Guardrails & Docker TDD"
                      status={nodeStates.validate_and_test}
                      durationSec={nodeDurations.validate_and_test}
                      badgeText={patchAttempts > 0 ? `${patchAttempts} attempt${patchAttempts > 1 ? "s" : ""}` : undefined}
                    />
                  </div>
                  <div className="col-span-2 space-y-1.5">
                    <DagNodeCard
                      label="Emit PR Report"
                      status={nodeStates.emit_pr_ready_summary}
                      durationSec={nodeDurations.emit_pr_ready_summary}
                    />
                    <DagNodeCard
                      label="Human Review"
                      status={nodeStates.emit_human_escalation}
                      durationSec={nodeDurations.emit_human_escalation}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

          {errorMsg && (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
              Error: {errorMsg}
            </div>
          )}

          {/* Result & Unified Diff Card + Bottom Post Action Button */}
          <div className="rounded border border-[#1C1F24] bg-[#111317] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="font-mono text-xs font-semibold uppercase tracking-wide text-white">
                  STATUS:{" "}
                  <span
                    className={
                      isPrReady
                        ? "text-[#4ADE80]"
                        : isOpsReport
                        ? "text-sky-300"
                        : isHumanReview
                        ? "text-rose-300"
                        : "text-slate-400"
                    }
                  >
                    {completeData ? completeData.status : "awaiting run"}
                  </span>
                </span>
                {completeData && isPrReady && (
                  <span className="rounded border border-[#1C1F24] bg-[#0B0D10] px-2 py-0.5 font-mono text-[10.5px] text-slate-300">
                    fix/triage-{completeData.run_id.slice(0, 8)} · Dry-run verified
                  </span>
                )}
              </div>
            </div>

            {completeData ? (
              <>
                {completeData.root_cause && (
                  <div className="rounded border border-[#1C1F24] bg-[#0B0D10] px-3 py-2.5 text-[12.5px] text-slate-200">
                    <span className="font-mono text-[11px] font-semibold text-slate-400">
                      Root Cause:{" "}
                    </span>
                    {completeData.root_cause}
                  </div>
                )}

                {completeData.reasoning && !completeData.root_cause && (
                  <div className="rounded border border-sky-500/25 bg-sky-500/8 px-3 py-2.5 text-[12.5px] text-sky-100">
                    <span className="font-mono text-[11px] font-semibold text-sky-300">
                      Ops Reasoning:{" "}
                    </span>
                    {completeData.reasoning}
                  </div>
                )}

                {completeData.unified_diff ? (
                  <DiffViewer diff={completeData.unified_diff} />
                ) : (
                  <pre className="max-h-60 overflow-y-auto rounded border border-[#1C1F24] bg-[#0B0D10] p-3 font-mono text-[11.5px] text-slate-300 whitespace-pre-wrap">
                    {completeData.report_text}
                  </pre>
                )}
              </>
            ) : (
              <div className="rounded border border-dashed border-[#1C1F24] bg-[#0B0D10] px-4 py-6 text-center font-mono text-xs text-slate-500">
                Select a simulated crash trigger or paste a stack trace, then click{" "}
                <span className="text-slate-300">▶ Run PatchPilot</span>.
              </div>
            )}

            {/* Bottom Post Action Bar (Dimmed until solved & ready) */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#1C1F24] pt-3">
              <div className="font-mono text-[11px] text-slate-400">
                {publishedUrl ? (
                  <span className="text-[#4ADE80]">
                    Posted to GitHub:{" "}
                    <a
                      href={publishedUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="underline hover:text-white"
                    >
                      {publishedUrl}
                    </a>
                  </span>
                ) : publishNote ? (
                  <span className="text-slate-300">{publishNote}</span>
                ) : canPostToGitHub ? (
                  <span>
                    Ready to post {isPrReady ? "Draft PR" : "Ops Issue"} to GitHub.
                  </span>
                ) : (
                  <span className="text-slate-500">
                    Post button enables automatically once triage finishes cleanly.
                  </span>
                )}
                {publishError && (
                  <div className="mt-1 text-rose-400">Publish error: {publishError}</div>
                )}
              </div>

              <button
                type="button"
                disabled={!canPostToGitHub || isPublishing}
                onClick={handlePostToGitHub}
                style={
                  canPostToGitHub && !isPublishing
                    ? { backgroundColor: "var(--accent)" }
                    : undefined
                }
                className={`rounded px-4 py-2 font-mono text-xs font-semibold transition ${
                  canPostToGitHub && !isPublishing
                    ? "text-black hover:opacity-95 shadow-sm"
                    : "cursor-not-allowed border border-[#1C1F24] bg-[#0B0D10] text-slate-500 opacity-45"
                }`}
              >
                {isPublishing
                  ? "Posting to GitHub..."
                  : publishedUrl
                  ? "Posted ✓"
                  : isOpsReport
                  ? "Post Ops Issue"
                  : "Approve & Open Draft PR"}
              </button>
            </div>
          </div>

          {/* 04 · EXECUTION TRACE & DOCKER TDD AUDIT */}
          <div className="rounded border border-[#1C1F24] bg-[#111317] p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                04 · EXECUTION TRACE & DOCKER TDD AUDIT
              </span>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px]">
                <span
                  className={`rounded border px-2 py-0.5 ${
                    phaseAPassed
                      ? "border-[#22C55E]/40 bg-[#22C55E]/10 text-[#4ADE80]"
                      : "border-[#1C1F24] bg-[#0B0D10] text-slate-500"
                  }`}
                >
                  Phase A: Repro Fail {phaseAPassed ? "✓" : "·"}
                </span>
                <span
                  className={`rounded border px-2 py-0.5 ${
                    phaseBPassed
                      ? "border-[#22C55E]/40 bg-[#22C55E]/10 text-[#4ADE80]"
                      : "border-[#1C1F24] bg-[#0B0D10] text-slate-500"
                  }`}
                >
                  Phase B: Patch Pass {phaseBPassed ? "✓" : "·"}
                </span>
              </div>
            </div>

            <div className="max-h-48 overflow-y-auto rounded border border-[#1C1F24] bg-[#0B0D10] p-3 font-mono text-[11.5px] leading-relaxed">
              {traceLog.length === 0 ? (
                <div className="text-slate-600">No execution trace yet.</div>
              ) : (
                traceLog.map((entry, i) => {
                  const isReject = entry.includes("GUARDRAIL REJECT") || entry.includes("FAILED");
                  const isPass = entry.includes("DOCKER TDD PASSED") || entry.includes("DONE");
                  return (
                    <div
                      key={i}
                      style={isReject ? { color: "var(--accent-text)" } : undefined}
                      className={
                        isReject
                          ? "font-medium"
                          : isPass
                          ? "text-[#4ADE80]"
                          : "text-slate-300"
                      }
                    >
                      {entry}
                    </div>
                  );
                })
              )}
            </div>

            {/* Collapsible Code RAG Chunks Preview */}
            {completeData && completeData.retrieved_chunks.length > 0 && (
              <div className="rounded border border-[#1C1F24] bg-[#0B0D10]">
                <button
                  type="button"
                  onClick={() => setChunksExpanded((v) => !v)}
                  className="flex w-full items-center justify-between px-3 py-2 font-mono text-[11px] text-slate-300 hover:text-white"
                >
                  <span>Code RAG Chunks ({completeData.retrieved_chunks.length})</span>
                  <span>{chunksExpanded ? "▾" : "▸"}</span>
                </button>
                {chunksExpanded && (
                  <div className="space-y-2 border-t border-[#1C1F24] p-3">
                    {completeData.retrieved_chunks.map((chunk, idx) => (
                      <div
                        key={idx}
                        className="rounded border border-[#1C1F24] bg-[#111317] p-2.5"
                      >
                        <div className="font-mono text-[10.5px] text-slate-400">
                          {chunk.file_path}:{chunk.start_line}-{chunk.end_line}
                        </div>
                        <pre className="mt-1 overflow-x-auto font-mono text-[10.5px] text-slate-300">
                          {chunk.preview}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
