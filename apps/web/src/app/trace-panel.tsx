"use client";

import { useEffect, useRef, useState } from "react";
import { FlowDiagram } from "./flow-diagram";
import { QualityPanel } from "./quality";
import { StepList } from "./step-list";
import { duration, nodeStates, stepsOf, type TraceEvent } from "./trace";

type Pace = "normal" | "slow" | "step";
const PACES: [Pace, string][] = [["normal", "Normal"], ["slow", "Slow"], ["step", "Step by step"]];

export function TracePanel({ events, scripted, pace, onPace, waiting, onNext }: {
  events: TraceEvent[]; scripted?: string | null; pace: Pace; onPace: (pace: Pace) => void;
  waiting: number; onNext: () => void;
}) {
  const steps = stepsOf(events);
  const current = steps.at(-1);
  const sum = (kinds: string[]) =>
    steps.filter((step) => kinds.includes(step.kind)).reduce((total, step) => total + (step.duration_ms ?? 0), 0);
  const count = (kind: string) => steps.filter((step) => step.kind === kind).length;
  const tokens = steps.reduce((total, step) => total + (step.tokens?.input ?? 0) + (step.tokens?.output ?? 0), 0);
  const caught = steps.filter((step) => step.shown === "blocked" || step.shown === "retry").length;
  const problem = current && (current.shown === "blocked" || current.shown === "retry" || current.shown === "error");
  const failedCheck = (current?.guardrails ?? []).find((check) => !check.passed);
  const [tab, setTab] = useState<"trace" | "quality">("trace");
  // The newest step stays in view while a run is in progress; the diagram above is pinned.
  const listRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [events.length]);
  return (
    <aside className="trace glass" aria-label="Engineering view">
      <div className="trace-head">
        <span>ENGINEERING VIEW</span>
      </div>
      <div className="trace-tabs" role="tablist">
        <button type="button" role="tab" aria-selected={tab === "trace"} onClick={() => setTab("trace")}>Live trace</button>
        <button type="button" role="tab" aria-selected={tab === "quality"} onClick={() => setTab("quality")}>Test &amp; eval results</button>
      </div>
      {tab === "quality" ? <QualityPanel /> : (
        <>
        <div className="trace-pace" role="group" aria-label="Playback pace">
          <span>Pace</span>
          {PACES.map(([value, label]) => (
            <button key={value} type="button" aria-pressed={pace === value} onClick={() => onPace(value)}>{label}</button>
          ))}
          {pace === "step" && (
            <button type="button" className="trace-next" disabled={!waiting} onClick={onNext}>
              Next step{waiting ? ` (${waiting})` : ""} ▸
            </button>
          )}
        </div>
        <p className={`trace-now${current?.shown === "running" ? " active" : ""}${problem ? " caught" : ""}`} role="status">
          {!current ? "Send a request on the left. Each step appears here as it runs."
            : problem ? <>
                {current.shown === "retry" ? "Failed, retrying: " : current.shown === "error" ? "Failed: " : "Caught: "}
                <b>{current.title}</b>
                {failedCheck?.detail && <span className="trace-why">{failedCheck.detail}</span>}
              </>
            : current.shown === "running" ? <>Now: <b>{current.title}</b></>
            : current.shown === "waiting" ? <>Paused: <b>{current.title}</b></>
            : current.step === "save_plan_version" && current.shown === "ok" ? <>Done: <b>plan version saved</b></>
            : <>Last: <b>{current.title}</b></>}
        </p>
        {scripted && <p className="trace-scripted"><b>Scripted failure.</b> {scripted}</p>}
        <FlowDiagram nodes={nodeStates(steps)} steps={steps} />
        <ul className="trace-legend" aria-label="Legend">
          <li><span className="kind kind-llm">LLM</span> reads and writes text</li>
          <li><span className="kind kind-code">CODE</span> dates, money, ranking, checks</li>
          <li><span className="kind kind-api">API</span> provider data</li>
          <li><span className="kind kind-human">HUMAN</span> the agent decides</li>
        </ul>
        {steps.length > 0 && (
          <>
            <div className="steps-scroll" ref={listRef}>
              <StepList steps={steps} />
            </div>
            <p className="trace-totals">
              {count("llm")} LLM call{count("llm") === 1 ? "" : "s"} · {duration(sum(["llm"])) || "0 ms"}
              {tokens > 0 && ` · ${tokens.toLocaleString("en-US")} tokens`}
              <br />
              {count("code")} code step{count("code") === 1 ? "" : "s"} · {duration(sum(["code"])) || "0 ms"}
              {" · "}{count("api")} provider call{count("api") === 1 ? "" : "s"} · {duration(sum(["api"])) || "0 ms"}
              {caught > 0 && <><br />{caught} problem{caught === 1 ? "" : "s"} caught before the agent saw a result</>}
            </p>
          </>
        )}
        </>
      )}
    </aside>
  );
}
