import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

type WorkflowStage = "intake" | "execution";
type NodeStatus = "idle" | "active" | "retrying" | "done" | "skipped" | "error";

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
  const cost =
    (uncachedPrompt * 0.10 + cachedTokens * 0.025 + outputTokens * 0.40) / 1_000_000;
  return `$${cost.toFixed(4)}`;
}

function DiffViewer({ diff }: { diff: string }) {
  if (!diff.trim()) return null;
  const lines = diff.split("\n");
  return (
    <div className="rounded border border-[#1C1F24] bg-[#0B0D10] overflow-hidden">
      <div className="max-h-[420px] overflow-y-auto font-mono text-[11.5px] leading-5">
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

interface OmaNodeCardProps {
  stepTag: string;
  title: string;
  toolLabel: string;
  status: NodeStatus;
  durationSec?: number;
  retryCount?: number;
}

function OmaNodeCard({
  stepTag,
  title,
  toolLabel,
  status,
  durationSec,
  retryCount = 0,
}: OmaNodeCardProps) {
  const isActive = status === "active";
  const isRetrying = status === "retrying";
  const isDone = status === "done";
  const isSkipped = status === "skipped";
  const isError = status === "error";

  let cardClasses = "border-[#242932] bg-[#111317]";
  if (isActive || isRetrying) {
    cardClasses =
      "border-[#E85D2A] bg-[#151210] shadow-[0_0_20px_rgba(232,93,42,0.22)]";
  } else if (isDone) {
    cardClasses = "border-[#22C55E]/40 bg-[#101613]";
  } else if (isError) {
    cardClasses = "border-rose-500/50 bg-[#171013]";
  } else if (isSkipped) {
    cardClasses = "border-dashed border-[#1C1F24] bg-[#0B0D10]/80 opacity-65";
  }

  return (
    <div
      className={`relative z-10 rounded-md border px-3 py-2.5 transition-all duration-200 ${cardClasses}`}
    >
      {/* Top Row: Step Tag + Status Pill */}
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="font-mono text-[9.5px] font-medium tracking-wider text-slate-400">
          {stepTag}
        </span>

        {isActive && (
          <span className="inline-flex items-center gap-1 rounded border border-[#E85D2A]/50 bg-[#E85D2A]/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#FF8A5B]">
            <svg
              className="h-2.5 w-2.5 animate-spin text-[#E85D2A]"
              viewBox="0 0 24 24"
              fill="none"
            >
              <circle
                className="opacity-25"
                cx="12"
                cy="12"
                r="10"
                stroke="currentColor"
                strokeWidth="3.5"
              />
              <path
                className="opacity-90"
                fill="currentColor"
                d="M4 12a8 8 0 018-8v3a5 5 0 00-5 5H4z"
              />
            </svg>
            RUNNING
          </span>
        )}

        {isRetrying && (
          <span className="inline-flex items-center gap-1 rounded border border-[#E85D2A]/55 bg-[#E85D2A]/20 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#FF8A5B]">
            <span>↻</span>
            RETRY {Math.max(1, retryCount)}/3
          </span>
        )}

        {isDone && (
          <span className="inline-flex items-center gap-1 rounded border border-[#22C55E]/40 bg-[#22C55E]/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[#4ADE80]">
            <span className="flex h-3 w-3 items-center justify-center rounded-full bg-[#22C55E] text-[8px] font-bold text-white">
              ✓
            </span>
            COMPLETED
          </span>
        )}

        {isSkipped && (
          <span className="inline-flex items-center gap-1 rounded border border-[#242932] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[9px] text-slate-500">
            SKIPPED
          </span>
        )}

        {status === "idle" && (
          <span className="inline-flex items-center gap-1 rounded border border-[#242932] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[9px] text-slate-500">
            <span>○</span>
            READY
          </span>
        )}
      </div>

      {/* Middle: Bold White Node Title */}
      <div className="text-[12.5px] font-semibold leading-snug text-white">
        {title}
      </div>

      {/* Bottom: Micro-metadata Footer */}
      <div className="mt-2 flex items-center justify-between font-mono text-[9.5px] text-slate-500">
        <span className="truncate pr-2">{toolLabel}</span>
        <span className="shrink-0 text-slate-400">
          {durationSec !== undefined ? `${durationSec.toFixed(1)}s` : isSkipped ? "—" : "0.0s"}
        </span>
      </div>
    </div>
  );
}

export function App() {
  const [stage, setStage] = useState<WorkflowStage>("intake");
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [incidentText, setIncidentText] = useState<string>("");
  const [health, setHealth] = useState<HealthStatus>({
    fastapi: false,
    code_rag_mcp: false,
    docker: false,
  });

  const [isRunning, setIsRunning] = useState(false);
  const [traceFrozen, setTraceFrozen] = useState(false);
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
  const [copiedDiff, setCopiedDiff] = useState(false);

  const [isPublishing, setIsPublishing] = useState(false);
  const [publishedUrl, setPublishedUrl] = useState("");
  const [publishNote, setPublishNote] = useState("");
  const [publishError, setPublishError] = useState("");

  const eventSourceRef = useRef<EventSource | null>(null);
  const runStartRef = useRef<number>(0);
  const traceContainerRef = useRef<HTMLDivElement | null>(null);
  const resultSectionRef = useRef<HTMLDivElement | null>(null);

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

  // Auto-scroll right trace sidebar only while running & not frozen
  useEffect(() => {
    if (!traceFrozen && isRunning && traceContainerRef.current) {
      traceContainerRef.current.scrollTop = traceContainerRef.current.scrollHeight;
    }
  }, [traceLog, isRunning, traceFrozen]);

  // Smoothly auto-scroll left main column to Result & Diff when complete arrives
  useEffect(() => {
    if (completeData && resultSectionRef.current) {
      const timer = setTimeout(() => {
        resultSectionRef.current?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }, 150);
      return () => clearTimeout(timer);
    }
  }, [completeData]);

  const cachePct = useMemo(() => {
    if (!promptTokens) return "0%";
    return `${((cachedTokens / promptTokens) * 100).toFixed(1)}%`;
  }, [promptTokens, cachedTokens]);

  const estCost = useMemo(
    () => estimateRunCost(promptTokens, cachedTokens, outputTokens),
    [promptTokens, cachedTokens, outputTokens]
  );

  const incidentLines = useMemo(() => {
    const count = Math.max(4, incidentText.split("\n").length);
    return Array.from({ length: count }, (_, i) => i + 1);
  }, [incidentText]);

  function selectPreset(preset: Preset) {
    setSelectedPresetId(preset.id);
    setIncidentText(preset.incident_text);
  }

  function handleBackToTriggers() {
    eventSourceRef.current?.close();
    setIsRunning(false);
    setStage("intake");
  }

  async function handleRun() {
    if (!incidentText.trim() || isRunning) return;
    eventSourceRef.current?.close();

    setStage("execution");
    setIsRunning(true);
    setTraceFrozen(false);
    setErrorMsg("");
    setCompleteData(null);
    setPublishedUrl("");
    setPublishNote("");
    setPublishError("");
    setCopiedDiff(false);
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
                next.validate_and_test = "retrying";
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
          setTraceFrozen(true);

          setNodeStates((prev) => {
            const next = { ...prev };
            const isOps = payload.status.startsWith("ops_report:");
            const isHuman = payload.status === "needs_human_review";

            next.parse_incident = "done";
            next.retrieve_code = "done";
            next.classify_incident = "done";

            if (isOps) {
              next.generate_patch = "skipped";
              next.validate_and_test = "skipped";
              next.emit_pr_ready_summary = "skipped";
              next.emit_human_escalation = "skipped";
              next.emit_ops_report = "done";
              next.github_publisher = "skipped";
            } else if (isHuman) {
              next.generate_patch = "done";
              next.validate_and_test = "done";
              next.emit_ops_report = "skipped";
              next.emit_pr_ready_summary = "skipped";
              next.emit_human_escalation = "done";
              next.github_publisher = "skipped";
            } else {
              next.generate_patch = "done";
              next.validate_and_test = "done";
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
          setTraceFrozen(true);
          setIsRunning(false);
          es.close();
        }
      };

      es.onerror = () => {
        setTraceFrozen(true);
        setIsRunning(false);
        es.close();
      };
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setTraceFrozen(true);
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

  function handleCopyPatch() {
    const textToCopy = completeData?.unified_diff || completeData?.report_text || "";
    if (!textToCopy) return;
    navigator.clipboard.writeText(textToCopy).then(() => {
      setCopiedDiff(true);
      setTimeout(() => setCopiedDiff(false), 1800);
    });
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
    <div className="min-h-screen bg-[#090A0C] text-[#F3F4F6]">
      {/* 1. Persistent Global Top Bar */}
      <header className="border-b border-[#1C1F24] bg-[#0B0D10]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1480px] flex-wrap items-center justify-between gap-4 px-5 py-3">
          {/* Left Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-md bg-[#E85D2A] text-sm font-bold text-black shadow-sm">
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

          {/* Center Stage Breadcrumb Pill */}
          <div className="flex items-center gap-2 rounded-md border border-[#1C1F24] bg-[#111317] p-1 font-mono text-[11px]">
            <button
              type="button"
              onClick={handleBackToTriggers}
              className={`rounded px-2.5 py-1 transition ${
                stage === "intake"
                  ? "bg-[#E85D2A]/15 text-[#FF8A5B] border border-[#E85D2A]/45 font-semibold"
                  : "text-slate-400 hover:text-white border border-transparent"
              }`}
            >
              {stage === "execution" ? "← Back to Triggers" : "[ 01 INCIDENT INTAKE ]"}
            </button>
            <span className="text-slate-600">→</span>
            <button
              type="button"
              disabled={!runId && stage === "intake"}
              onClick={() => {
                if (runId || completeData || isRunning) setStage("execution");
              }}
              className={`rounded px-2.5 py-1 transition ${
                stage === "execution"
                  ? "bg-[#E85D2A]/15 text-[#FF8A5B] border border-[#E85D2A]/45 font-semibold"
                  : "text-slate-500 border border-transparent disabled:opacity-50"
              }`}
            >
              [ 02 LIVE EXECUTION &amp; PATCH ]
            </button>
          </div>

          {/* Right Health Pills */}
          <div className="flex flex-wrap items-center gap-2">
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
              type="button"
              onClick={refreshHealth}
              className="rounded border border-[#1C1F24] bg-[#111317] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600 transition"
              title="Refresh service health"
            >
              ↻
            </button>
          </div>
        </div>
      </header>

      {/* STAGE 1: Centered Spacious Incident Intake */}
      {stage === "intake" && (
        <main className="mx-auto max-w-[1120px] px-6 py-8 space-y-7">
          {/* 01 · SIMULATED CRASH TRIGGERS (2x2 Grid) */}
          <section>
            <div className="mb-3 flex items-center justify-between font-mono text-[11px] uppercase tracking-wider text-slate-400">
              <span>01 · SIMULATED CRASH TRIGGERS</span>
              <span className="text-slate-500">{presets.length} presets ready</span>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {presets.map((preset) => {
                const isSelected = selectedPresetId === preset.id;
                const isCodeBug = preset.expected_category === "code_bug";
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => selectPreset(preset)}
                    className={`rounded-md p-4 text-left transition ${
                      isSelected
                        ? "border-[1.5px] border-[#E85D2A] bg-[#E85D2A]/[0.06]"
                        : "border border-[#1C1F24] bg-[#111317] hover:border-[#2C313A]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <span className="text-[14px] font-semibold leading-snug text-white">
                        {preset.title}
                      </span>
                      <span
                        className={`shrink-0 rounded border px-2 py-0.5 font-mono text-[10px] ${
                          isCodeBug
                            ? "border-[#E85D2A]/45 bg-[#E85D2A]/12 text-[#FF8A5B]"
                            : "border-sky-500/35 bg-sky-500/10 text-sky-300"
                        }`}
                      >
                        {preset.badge}
                      </span>
                    </div>
                    <p className="mt-2 text-[12.5px] leading-relaxed text-slate-400">
                      {preset.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </section>

          {/* 02 · CUSTOM STACK TRACE / INCIDENT */}
          <section>
            <div className="mb-3 font-mono text-[11px] uppercase tracking-wider text-slate-400">
              02 · CUSTOM STACK TRACE / INCIDENT
            </div>
            <div className="rounded-md border border-[#1C1F24] bg-[#111317] p-4">
              <div className="flex rounded border border-[#1C1F24] bg-[#0B0D10] overflow-hidden">
                <div className="select-none border-r border-[#1C1F24] bg-[#090A0C] px-3 py-3 text-right font-mono text-[12px] leading-6 text-slate-600">
                  {incidentLines.map((n) => (
                    <div key={n}>{n}</div>
                  ))}
                </div>
                <textarea
                  value={incidentText}
                  onChange={(e) => setIncidentText(e.target.value)}
                  placeholder="Paste stack trace, TypeError, or API error..."
                  className="min-h-[140px] w-full resize-y bg-transparent p-3 font-mono text-[12.5px] leading-6 text-slate-200 placeholder-slate-600 focus:outline-none"
                />
              </div>

              <div className="mt-4 flex items-center justify-between gap-4">
                <span className="font-mono text-[11px] text-slate-500">
                  Runs safely in offline Docker dry-run mode first. Publish to GitHub only after review.
                </span>
                <button
                  type="button"
                  disabled={!incidentText.trim() || isRunning}
                  onClick={handleRun}
                  className="shrink-0 rounded bg-[#E85D2A] px-7 py-3 text-[13.5px] font-semibold text-black shadow-sm transition hover:bg-[#F06D3D] disabled:cursor-not-allowed disabled:bg-[#1C1F24] disabled:text-slate-500"
                >
                  ▶ Run PatchPilot
                </button>
              </div>
            </div>
          </section>
        </main>
      )}

      {/* STAGE 2: Sticky KPI Ribbon + 65/35 Split Execution Workspace */}
      {stage === "execution" && (
        <>
          {/* Sticky Top Telemetry Bar */}
          <div className="sticky top-0 z-30 border-b border-[#1C1F24] bg-[#090A0C]/95 backdrop-blur">
            <div className="mx-auto grid max-w-[1480px] grid-cols-2 gap-2.5 px-5 py-3 sm:grid-cols-5">
              <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  PROMPT TOKENS
                </div>
                <div className="font-dot mt-0.5 text-2xl text-white">
                  {promptTokens.toLocaleString()}
                </div>
                <div className="font-mono text-[10px] text-slate-500">{cachePct} cached</div>
              </div>

              <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  OUTPUT TOKENS
                </div>
                <div className="font-dot mt-0.5 text-2xl text-white">
                  {outputTokens.toLocaleString()}
                </div>
                <div className="font-mono text-[10px] text-slate-500">
                  gemini-3.5-flash-lite
                </div>
              </div>

              <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  TDD ATTEMPTS
                </div>
                <div className="font-dot mt-0.5 text-2xl text-[#E85D2A]">
                  {patchAttempts} / 3
                </div>
                <div className="mt-1 flex items-center gap-1">
                  {[1, 2, 3].map((slot) => (
                    <span
                      key={slot}
                      className={`inline-block h-2.5 w-2.5 rounded-[2px] border ${
                        slot <= patchAttempts
                          ? "border-[#E85D2A] bg-[#E85D2A]"
                          : "border-[#2C313A] bg-[#0B0D10]"
                      }`}
                    />
                  ))}
                </div>
              </div>

              <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  EST. RUN COST
                </div>
                <div className="font-dot mt-0.5 text-2xl text-white">{estCost}</div>
                <div className="font-mono text-[10px] text-slate-500">API token billing</div>
              </div>

              <div className="rounded border border-[#1C1F24] bg-[#111317] px-3.5 py-2">
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                  RUN STATUS
                </div>
                <div className="mt-1">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${
                      isPrReady
                        ? "border-[#22C55E]/45 bg-[#22C55E]/15 text-[#4ADE80] shadow-[0_0_12px_rgba(34,197,94,0.25)]"
                        : isOpsReport
                        ? "border-sky-500/45 bg-sky-500/15 text-sky-300"
                        : isHumanReview
                        ? "border-rose-500/45 bg-rose-500/15 text-rose-300"
                        : isRunning
                        ? "border-amber-500/45 bg-amber-500/15 text-amber-300 animate-pulse"
                        : "border-[#1C1F24] bg-[#0B0D10] text-slate-400"
                    }`}
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-current" />
                    {statusPillText}
                  </span>
                </div>
                <div className="font-mono mt-1 text-[10px] text-slate-500">
                  {elapsedSec !== null
                    ? `${elapsedSec.toFixed(1)}s`
                    : isRunning
                    ? "streaming..."
                    : "—"}
                </div>
              </div>
            </div>
          </div>

          {/* Main 65/35 Split Workspace */}
          <main className="mx-auto grid max-w-[1480px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
            {/* Left Main Column (65% = 8 cols) */}
            <div className="space-y-5 lg:col-span-8">
              {/* 03 · LIVE LANGGRAPH EXECUTION STREAM (OMA Run Viewer Node Style) */}
              <section className="rounded-md border border-[#1C1F24] bg-[#111317] p-4">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                    03 · LIVE LANGGRAPH EXECUTION STREAM
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">
                    Cyclical StateGraph · Conditional Routing &amp; Reflexion Loop
                  </span>
                </div>

                <div className="dag-dot-grid relative overflow-x-auto rounded-md border border-[#1C1F24] p-5">
                  <div className="relative min-w-[740px]">
                    {/* SVG Curved Connectors Behind Nodes */}
                    <svg
                      className="pointer-events-none absolute inset-0 h-full w-full"
                      viewBox="0 0 1000 320"
                      preserveAspectRatio="none"
                    >
                      <defs>
                        <marker
                          id="arrow-muted"
                          viewBox="0 0 10 10"
                          refX="8"
                          refY="5"
                          markerWidth="6"
                          markerHeight="6"
                          orient="auto-start-reverse"
                        >
                          <path d="M 0 1 L 8 5 L 0 9 z" fill="#475569" />
                        </marker>
                        <marker
                          id="arrow-orange"
                          viewBox="0 0 10 10"
                          refX="8"
                          refY="5"
                          markerWidth="6"
                          markerHeight="6"
                          orient="auto-start-reverse"
                        >
                          <path d="M 0 1 L 8 5 L 0 9 z" fill="#E85D2A" />
                        </marker>
                      </defs>

                      {/* Parse -> Retrieve */}
                      <path
                        d="M 155 72 L 210 72"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      {/* Retrieve -> Classify */}
                      <path
                        d="M 375 72 L 430 72"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      {/* Loopback: Classify -> Retrieve */}
                      <path
                        d="M 510 34 C 480 6, 330 6, 295 34"
                        stroke="#475569"
                        strokeWidth="1.25"
                        strokeDasharray="4 4"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      {/* Classify -> Ops Report */}
                      <path
                        d="M 595 72 L 665 72"
                        stroke="#38BDF8"
                        strokeOpacity="0.6"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      {/* Ops Report -> GitHub Post */}
                      <path
                        d="M 815 72 L 850 72"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      {/* Classify -> Generate Patch (curved down) */}
                      <path
                        d="M 512 114 C 512 155, 305 155, 305 182"
                        stroke="#E85D2A"
                        strokeOpacity="0.7"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-orange)"
                      />
                      {/* Generate Patch <-> Guardrails & Docker TDD */}
                      <path
                        d="M 410 222 L 465 222"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      <path
                        d="M 545 270 C 510 302, 345 302, 310 270"
                        stroke="#E85D2A"
                        strokeOpacity="0.75"
                        strokeWidth="1.25"
                        strokeDasharray="4 4"
                        fill="none"
                        markerEnd="url(#arrow-orange)"
                      />
                      {/* Guardrails -> Emit PR Report & Human Review */}
                      <path
                        d="M 655 215 C 710 215, 730 195, 785 195"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                      <path
                        d="M 655 232 C 710 232, 730 268, 785 268"
                        stroke="#475569"
                        strokeWidth="1.5"
                        fill="none"
                        markerEnd="url(#arrow-muted)"
                      />
                    </svg>

                    {/* Loopback label */}
                    <div className="mb-2 flex justify-center">
                      <span className="rounded border border-[#242932] bg-[#111317] px-2.5 py-0.5 font-mono text-[9.5px] text-slate-400">
                        ↺ needs_more_context (&lt; 2 hops)
                      </span>
                    </div>

                    {/* Row 1: Parse -> Retrieve -> Classify -> Ops -> GitHub */}
                    <div className="grid grid-cols-12 items-center gap-3">
                      <div className="col-span-2">
                        <OmaNodeCard
                          stepTag="NODE 01"
                          title="Parse Incident"
                          toolLabel="gemini-3.5-flash-lite"
                          status={nodeStates.parse_incident}
                          durationSec={nodeDurations.parse_incident}
                        />
                      </div>
                      <div className="col-span-1" />
                      <div className="col-span-2">
                        <OmaNodeCard
                          stepTag="NODE 02"
                          title="Retrieve Code RAG"
                          toolLabel="MCP :8765"
                          status={nodeStates.retrieve_code}
                          durationSec={nodeDurations.retrieve_code}
                        />
                      </div>
                      <div className="col-span-1" />
                      <div className="col-span-2">
                        <OmaNodeCard
                          stepTag="NODE 03"
                          title="Classify Gate"
                          toolLabel="LangGraph Router"
                          status={nodeStates.classify_incident}
                          durationSec={nodeDurations.classify_incident}
                        />
                      </div>
                      <div className="col-span-1 text-center font-mono text-[9.5px] text-sky-400">
                        ops
                      </div>
                      <div className="col-span-3 grid grid-cols-2 gap-2.5">
                        <OmaNodeCard
                          stepTag="NODE 06B"
                          title="Ops Report"
                          toolLabel="Runbook"
                          status={nodeStates.emit_ops_report}
                          durationSec={nodeDurations.emit_ops_report}
                        />
                        <OmaNodeCard
                          stepTag="NODE 07"
                          title="GitHub Post"
                          toolLabel={publishedUrl ? "Published" : "Approve CTA"}
                          status={nodeStates.github_publisher}
                        />
                      </div>
                    </div>

                    {/* Middle Branch Tag */}
                    <div className="my-3 grid grid-cols-12 items-center font-mono text-[10px]">
                      <div className="col-span-4" />
                      <div className="col-span-3 text-center text-[#FF8A5B]">
                        ↓ code_bug
                      </div>
                      <div className="col-span-5 text-center text-slate-500">
                        ↺ reflexion retry (&lt; 3)
                      </div>
                    </div>

                    {/* Row 2: Generate Patch <-> Guardrails & Docker TDD -> Emit PR / Human Review */}
                    <div className="grid grid-cols-12 items-center gap-3">
                      <div className="col-span-2 flex justify-end">
                        <span className="rounded border border-[#242932] bg-[#111317] px-2.5 py-1 font-mono text-[9.5px] text-slate-400">
                          TDD Reflexion
                        </span>
                      </div>
                      <div className="col-span-3">
                        <OmaNodeCard
                          stepTag="NODE 04"
                          title="Generate Patch"
                          toolLabel="Search / Replace"
                          status={nodeStates.generate_patch}
                          durationSec={nodeDurations.generate_patch}
                        />
                      </div>
                      <div className="col-span-1 text-center font-mono text-xs text-slate-500">
                        ⇄
                      </div>
                      <div className="col-span-3">
                        <OmaNodeCard
                          stepTag="NODE 05"
                          title="Guardrails & Docker TDD"
                          toolLabel="node:20-alpine"
                          status={nodeStates.validate_and_test}
                          durationSec={nodeDurations.validate_and_test}
                          retryCount={patchAttempts}
                        />
                      </div>
                      <div className="col-span-3 space-y-2.5">
                        <OmaNodeCard
                          stepTag="NODE 06A"
                          title="Emit PR Report"
                          toolLabel="Unified Diff"
                          status={nodeStates.emit_pr_ready_summary}
                          durationSec={nodeDurations.emit_pr_ready_summary}
                        />
                        <OmaNodeCard
                          stepTag="NODE 06C"
                          title="Human Review"
                          toolLabel="Escalation"
                          status={nodeStates.emit_human_escalation}
                          durationSec={nodeDurations.emit_human_escalation}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {errorMsg && (
                <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
                  Error: {errorMsg}
                </div>
              )}

              {/* Result & Unified Diff Section (Auto-scrolls into view on completion) */}
              <section
                ref={resultSectionRef}
                className="scroll-mt-24 rounded-md border border-[#1C1F24] bg-[#111317] p-4 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold uppercase ${
                        isPrReady
                          ? "border-[#22C55E]/45 bg-[#22C55E]/15 text-[#4ADE80] shadow-[0_0_12px_rgba(34,197,94,0.2)]"
                          : isOpsReport
                          ? "border-sky-500/45 bg-sky-500/15 text-sky-300"
                          : isHumanReview
                          ? "border-rose-500/45 bg-rose-500/15 text-rose-300"
                          : "border-[#1C1F24] bg-[#0B0D10] text-slate-400"
                      }`}
                    >
                      STATUS: {completeData ? completeData.status : "awaiting run"}
                    </span>

                    {completeData && isPrReady && (
                      <span className="rounded border border-[#1C1F24] bg-[#0B0D10] px-2.5 py-1 font-mono text-[11px] text-slate-300">
                        fix/triage-{completeData.run_id.slice(0, 8)} · Dry-run verified
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={!completeData}
                      onClick={handleCopyPatch}
                      className="rounded border border-[#242932] bg-[#0B0D10] px-3 py-1.5 font-mono text-[11px] text-slate-300 transition hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {copiedDiff ? "Copied ✓" : "Copy Patch"}
                    </button>

                    <button
                      type="button"
                      disabled={!canPostToGitHub || isPublishing}
                      onClick={handlePostToGitHub}
                      className={`rounded px-4 py-1.5 font-mono text-[11.5px] font-semibold transition ${
                        canPostToGitHub && !isPublishing
                          ? "bg-[#E85D2A] text-black hover:bg-[#F06D3D] shadow-sm"
                          : "cursor-not-allowed border border-[#1C1F24] bg-[#0B0D10] text-slate-500 opacity-45"
                      }`}
                    >
                      {isPublishing
                        ? "Posting..."
                        : publishedUrl
                        ? "Posted ✓"
                        : isOpsReport
                        ? "Post Ops Issue"
                        : "Approve & Open Draft PR"}
                    </button>
                  </div>
                </div>

                {publishedUrl && (
                  <div className="rounded border border-[#22C55E]/35 bg-[#22C55E]/10 px-3 py-2 font-mono text-xs text-[#86EFAC]">
                    Published to GitHub:{" "}
                    <a
                      href={publishedUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="underline hover:text-white"
                    >
                      {publishedUrl}
                    </a>
                  </div>
                )}

                {publishError && (
                  <div className="rounded border border-rose-500/40 bg-rose-500/10 px-3 py-2 font-mono text-xs text-rose-300">
                    Publish error: {publishError}
                  </div>
                )}

                {completeData ? (
                  <>
                    {completeData.root_cause && (
                      <div className="rounded border border-[#1C1F24] bg-[#0B0D10] px-3.5 py-2.5 text-[12.5px] leading-relaxed text-slate-200">
                        <span className="font-mono text-[11px] font-semibold text-slate-400">
                          Root Cause:{" "}
                        </span>
                        {completeData.root_cause}
                      </div>
                    )}

                    {completeData.reasoning && !completeData.root_cause && (
                      <div className="rounded border border-sky-500/25 bg-sky-500/8 px-3.5 py-2.5 text-[12.5px] leading-relaxed text-sky-100">
                        <span className="font-mono text-[11px] font-semibold text-sky-300">
                          Ops Reasoning:{" "}
                        </span>
                        {completeData.reasoning}
                      </div>
                    )}

                    {completeData.unified_diff ? (
                      <DiffViewer diff={completeData.unified_diff} />
                    ) : (
                      <pre className="max-h-72 overflow-y-auto rounded border border-[#1C1F24] bg-[#0B0D10] p-3 font-mono text-[11.5px] text-slate-300 whitespace-pre-wrap">
                        {completeData.report_text}
                      </pre>
                    )}

                    {completeData.retrieved_chunks.length > 0 && (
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
                  </>
                ) : (
                  <div className="rounded border border-dashed border-[#1C1F24] bg-[#0B0D10] px-4 py-8 text-center font-mono text-xs text-slate-500">
                    {isRunning
                      ? "LangGraph is executing... Result & unified diff will appear here automatically."
                      : "Waiting for run completion."}
                  </div>
                )}

                {publishNote && !publishedUrl && (
                  <div className="font-mono text-[11px] text-slate-500">{publishNote}</div>
                )}
              </section>
            </div>

            {/* Right Sticky Sidebar (35% = 4 cols) */}
            <aside className="lg:col-span-4">
              <div className="flex flex-col rounded-md border border-[#1C1F24] bg-[#111317] p-4 lg:sticky lg:top-[88px] lg:h-[calc(100vh-104px)]">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                    04 · EXECUTION TRACE &amp; DOCKER TDD AUDIT
                  </span>
                </div>

                {/* Header Status Chips */}
                <div className="mb-3 flex flex-wrap items-center gap-2 font-mono text-[10.5px]">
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

                {/* Animated Log Stream */}
                <div
                  ref={traceContainerRef}
                  className="flex-1 overflow-y-auto rounded border border-[#1C1F24] bg-[#0B0D10] p-3 font-mono text-[11.5px] leading-relaxed space-y-1.5"
                >
                  {traceLog.length === 0 ? (
                    <div className="text-slate-600">
                      {isRunning ? "Connecting to SSE stream..." : "No execution trace yet."}
                    </div>
                  ) : (
                    traceLog.map((entry, i) => {
                      const isReject =
                        entry.includes("GUARDRAIL REJECT") || entry.includes("FAILED");
                      const isPass =
                        entry.includes("DOCKER TDD PASSED") || entry.includes("DONE");
                      return (
                        <div
                          key={i}
                          className={`trace-entry-animate rounded-r px-2 py-1 ${
                            isReject
                              ? "border-l-2 border-[#E85D2A] bg-[#E85D2A]/10 text-[#FF8A5B]"
                              : isPass
                              ? "border-l-2 border-[#22C55E] bg-[#22C55E]/10 text-[#4ADE80]"
                              : "border-l-2 border-[#242932] text-slate-300"
                          }`}
                        >
                          {entry}
                        </div>
                      );
                    })
                  )}
                </div>

                {/* Frozen Footer Badge */}
                <div className="mt-3 flex items-center justify-between border-t border-[#1C1F24] pt-2.5 font-mono text-[10px]">
                  {traceFrozen ? (
                    <span className="rounded border border-[#242932] bg-[#0B0D10] px-2 py-0.5 text-slate-400">
                      TRACE FROZEN · RUN COMPLETE
                    </span>
                  ) : (
                    <span className="text-[#FF8A5B]">
                      {isRunning ? "● LIVE STREAMING" : "IDLE"}
                    </span>
                  )}
                  <span className="text-slate-500">{traceLog.length} events</span>
                </div>
              </div>
            </aside>
          </main>
        </>
      )}
    </div>
  );
}

export default App;
