import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Circle,
  ExternalLink,
  GitPullRequest,
  Play,
  RefreshCw,
  ShieldCheck,
  SkipForward,
  Terminal,
} from "lucide-react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

interface HealthState {
  fastapi: boolean;
  code_rag_mcp: boolean;
  docker: boolean;
  mcp_url?: string;
}

interface Preset {
  id: string;
  title: string;
  description: string;
  badge: string;
  expected_category: string;
  incident_text: string;
}

interface CompletePayload {
  status: string;
  category: string;
  reasoning: string;
  root_cause: string;
  repro_test_file: string;
  unified_diff: string;
  github_url: string;
  publish_note: string;
  report_text: string;
  total_prompt_tokens: number;
  total_cached_tokens: number;
  total_output_tokens: number;
  trace_log: string[];
}

const PIPELINE_STEPS = [
  { id: "parse_incident", label: "Parse Incident" },
  { id: "retrieve_code", label: "Retrieve Code RAG" },
  { id: "classify_incident", label: "Classify Gate" },
  { id: "generate_patch", label: "Generate Patch" },
  { id: "validate_and_test", label: "Guardrails & Docker TDD" },
  { id: "emit_outcome", label: "Emit Report" },
  { id: "github_publisher", label: "GitHub Publisher" },
] as const;

type StepStatus = "pending" | "active" | "done" | "skipped";

function mapNodeToStep(node: string): string {
  if (
    node === "emit_pr_ready_summary" ||
    node === "emit_ops_report" ||
    node === "emit_human_escalation"
  ) {
    return "emit_outcome";
  }
  return node;
}

export default function App() {
  const [health, setHealth] = useState<HealthState>({
    fastapi: false,
    code_rag_mcp: false,
    docker: false,
  });
  const [presets, setPresets] = useState<Preset[]>([]);
  const [incidentText, setIncidentText] = useState("");
  const [publish, setPublish] = useState(false);
  const [running, setRunning] = useState(false);
  const [activeStep, setActiveStep] = useState<string>("");
  const [completedSteps, setCompletedSteps] = useState<Set<string>>(new Set());
  const [skippedSteps, setSkippedSteps] = useState<Set<string>>(new Set());
  const [tokens, setTokens] = useState({ prompt: 0, cached: 0, output: 0 });
  const [patchAttempts, setPatchAttempts] = useState(0);
  const [traceLog, setTraceLog] = useState<string[]>([]);
  const [result, setResult] = useState<CompletePayload | null>(null);
  const [errorMsg, setErrorMsg] = useState("");

  const fetchHealth = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error("API unreachable");
      setHealth(await res.json());
    } catch {
      setHealth({ fastapi: false, code_rag_mcp: false, docker: false });
    }
  };

  useEffect(() => {
    fetchHealth();
    fetch(`${API_BASE}/api/presets`)
      .then((r) => r.json())
      .then((data: Preset[]) => {
        setPresets(data);
        if (data.length > 0) setIncidentText(data[0].incident_text);
      })
      .catch(() => {});
  }, []);

  const runTriage = async (textOverride?: string) => {
    const text = (textOverride ?? incidentText).trim();
    if (!text || running) return;
    if (textOverride) setIncidentText(textOverride);

    setRunning(true);
    setResult(null);
    setErrorMsg("");
    setTraceLog([]);
    setPatchAttempts(0);
    setTokens({ prompt: 0, cached: 0, output: 0 });
    setCompletedSteps(new Set());
    setSkippedSteps(new Set());
    setActiveStep("parse_incident");

    try {
      const resp = await fetch(`${API_BASE}/api/triage`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ incident_text: text, publish }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const { run_id } = await resp.json();

      const es = new EventSource(`${API_BASE}/api/stream/${run_id}`);
      es.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        if (data.type === "node_start") {
          setActiveStep(mapNodeToStep(data.node));
        } else if (data.type === "node_update") {
          const mapped = mapNodeToStep(data.node);
          setCompletedSteps((prev) => new Set(prev).add(mapped));
          setActiveStep(mapped);
          setTraceLog(data.trace_log || []);
          setPatchAttempts(data.patch_attempts || 0);
          setTokens({
            prompt: data.total_prompt_tokens || 0,
            cached: data.total_cached_tokens || 0,
            output: data.total_output_tokens || 0,
          });
          if (data.node === "emit_ops_report") {
            setSkippedSteps(new Set(["generate_patch", "validate_and_test"]));
          }
        } else if (data.type === "complete") {
          setCompletedSteps((prev) => {
            const next = new Set(prev);
            next.add("emit_outcome");
            next.add("github_publisher");
            return next;
          });
          setActiveStep("");
          setResult(data);
          setTraceLog(data.trace_log || []);
          setTokens({
            prompt: data.total_prompt_tokens || 0,
            cached: data.total_cached_tokens || 0,
            output: data.total_output_tokens || 0,
          });
          setRunning(false);
          es.close();
        } else if (data.type === "error") {
          setErrorMsg(data.detail || "Triage failed");
          setActiveStep("");
          setRunning(false);
          es.close();
        }
      };
      es.onerror = () => {
        setRunning(false);
        es.close();
      };
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setRunning(false);
    }
  };

  const getStepStatus = (stepId: string): StepStatus => {
    if (skippedSteps.has(stepId)) return "skipped";
    if (completedSteps.has(stepId)) return "done";
    if (activeStep === stepId) return "active";
    return "pending";
  };

  const cachePct =
    tokens.prompt > 0 ? ((tokens.cached / tokens.prompt) * 100).toFixed(1) : "0.0";

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Health Bar */}
      <header className="border-b border-slate-800 bg-slate-900/70 px-6 py-4 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <ShieldCheck className="h-6 w-6 text-emerald-400" />
            <div>
              <h1 className="text-lg font-semibold tracking-tight">PatchPilot Live Triage</h1>
              <p className="text-xs text-slate-400">
                LangGraph + Code RAG (MCP) + Offline Docker 2-Phase TDD
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <StatusBadge label="FastAPI" ok={health.fastapi} />
            <StatusBadge label="Code RAG MCP (8765)" ok={health.code_rag_mcp} />
            <StatusBadge label="Docker Sandbox" ok={health.docker} />
            <button
              onClick={fetchHealth}
              className="rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800"
              title="Refresh health"
            >
              <RefreshCw className="h-4 w-4" />
            </button>

            <label className="ml-2 flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium">
              <input
                type="checkbox"
                checked={publish}
                onChange={(e) => setPublish(e.target.checked)}
                className="accent-emerald-500"
              />
              <span>Publish to GitHub (--publish)</span>
            </label>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 p-6 lg:grid-cols-12">
        {/* Left Panel: Simulated Crash Triggers */}
        <section className="space-y-4 lg:col-span-5">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
            Simulated Crash Triggers
          </h2>

          <div className="space-y-2.5">
            {presets.map((p) => (
              <button
                key={p.id}
                onClick={() => runTriage(p.incident_text)}
                disabled={running}
                className="w-full rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 text-left transition hover:border-emerald-500/50 hover:bg-slate-900 disabled:opacity-50"
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="text-sm font-medium text-slate-100">{p.title}</span>
                  <span className="shrink-0 rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                    {p.badge}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-400">{p.description}</p>
              </button>
            ))}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
              Custom Stack Trace / Incident
            </label>
            <textarea
              rows={4}
              value={incidentText}
              onChange={(e) => setIncidentText(e.target.value)}
              placeholder="Paste an error log or stack trace..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-200 focus:border-emerald-500 focus:outline-none"
            />
            <button
              onClick={() => runTriage()}
              disabled={running || !incidentText.trim()}
              className="mt-3 flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {running ? "Running PatchPilot..." : "Run PatchPilot"}
            </button>
          </div>
        </section>

        {/* Right Panel: Live Agent Execution Stream */}
        <section className="space-y-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              Live Agent Execution Stream
            </h2>
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1">
                Prompt: <strong>{tokens.prompt.toLocaleString()}</strong>
              </span>
              <span className="rounded-full border border-emerald-800/60 bg-emerald-950/50 px-3 py-1 text-emerald-300">
                Cached: <strong>{tokens.cached.toLocaleString()} ({cachePct}%)</strong>
              </span>
              <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1">
                Output: <strong>{tokens.output.toLocaleString()}</strong>
              </span>
              {patchAttempts > 0 && (
                <span className="rounded-full border border-amber-700/60 bg-amber-950/40 px-3 py-1 text-amber-300">
                  Patch Attempts: <strong>{patchAttempts}/3</strong>
                </span>
              )}
            </div>
          </div>

          {/* 7-Step Pipeline Stepper */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
              {PIPELINE_STEPS.map((step) => {
                const st = getStepStatus(step.id);
                return (
                  <div
                    key={step.id}
                    className={`flex flex-col items-center rounded-lg border p-2.5 text-center text-xs transition ${
                      st === "done"
                        ? "border-emerald-700/60 bg-emerald-950/40 text-emerald-300"
                        : st === "active"
                        ? "border-sky-500 bg-sky-950/50 text-sky-300"
                        : st === "skipped"
                        ? "border-slate-800 bg-slate-950/60 text-slate-500"
                        : "border-slate-800 bg-slate-950/40 text-slate-500"
                    }`}
                  >
                    {st === "done" ? (
                      <CheckCircle2 className="mb-1 h-4 w-4 text-emerald-400" />
                    ) : st === "active" ? (
                      <Activity className="mb-1 h-4 w-4 animate-pulse text-sky-400" />
                    ) : st === "skipped" ? (
                      <SkipForward className="mb-1 h-4 w-4 text-slate-600" />
                    ) : (
                      <Circle className="mb-1 h-4 w-4 text-slate-700" />
                    )}
                    <span className="font-medium leading-tight">{step.label}</span>
                  </div>
                );
              })}
            </div>
          </div>

          {errorMsg && (
            <div className="rounded-xl border border-red-800 bg-red-950/40 p-4 text-sm text-red-300">
              {errorMsg}
            </div>
          )}

          {/* Final Outcome Card */}
          {result && (
            <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {result.status === "pr_ready" ? (
                    <GitPullRequest className="h-5 w-5 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="h-5 w-5 text-amber-400" />
                  )}
                  <span className="font-semibold">
                    Status: <code className="text-emerald-300">{result.status}</code>
                  </span>
                </div>
                {result.github_url ? (
                  <a
                    href={result.github_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Open on GitHub <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                ) : result.publish_note ? (
                  <span className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-400">
                    {result.publish_note}
                  </span>
                ) : null}
              </div>

              {result.root_cause && (
                <div className="text-xs text-slate-300">
                  <strong className="text-slate-100">Root Cause:</strong> {result.root_cause}
                </div>
              )}
              {result.reasoning && !result.root_cause && (
                <div className="text-xs text-slate-300">
                  <strong className="text-slate-100">Ops Runbook ({result.category}):</strong>{" "}
                  {result.reasoning}
                </div>
              )}

              {result.unified_diff && (
                <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs">
                  {result.unified_diff.split("\n").map((line, idx) => {
                    const cls = line.startsWith("+") && !line.startsWith("+++")
                      ? "bg-emerald-950/60 text-emerald-300"
                      : line.startsWith("-") && !line.startsWith("---")
                      ? "bg-red-950/60 text-red-300"
                      : line.startsWith("@@")
                      ? "text-sky-400"
                      : "text-slate-400";
                    return (
                      <div key={idx} className={`whitespace-pre px-1 ${cls}`}>
                        {line || " "}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Node Trace Log */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Terminal className="h-4 w-4" />
              Execution Trace
            </div>
            {traceLog.length === 0 ? (
              <p className="text-xs text-slate-500">
                Select a preset or submit a stack trace to stream live node updates.
              </p>
            ) : (
              <ul className="space-y-1.5 font-mono text-xs text-slate-300">
                {traceLog.map((entry, idx) => (
                  <li key={idx} className="rounded bg-slate-950/80 px-2.5 py-1.5">
                    {entry}
                  </li>
                ))}
              </ul>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

function StatusBadge({ label, ok }: { label: string; ok: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
        ok
          ? "border-emerald-700/60 bg-emerald-950/50 text-emerald-300"
          : "border-red-700/60 bg-red-950/50 text-red-300"
      }`}
    >
      <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-red-400"}`} />
      {label}
    </span>
  );
}
