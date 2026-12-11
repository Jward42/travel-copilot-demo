"use client";

import { useState } from "react";
import { KIND_LABEL, duration, type Step } from "./trace";

const ICON: Record<Step["shown"], string> = {
  running: "●", waiting: "…", answered: "✓", incomplete: "!", ok: "✓", blocked: "✕", retry: "↻", error: "✕",
};

const WORD: Record<Step["shown"], string> = {
  running: "running", waiting: "paused", answered: "answered", incomplete: "details missing", ok: "",
  blocked: "blocked", retry: "failed, retrying", error: "failed",
};

function Summary({ title, data }: { title: string; data?: Record<string, unknown> }) {
  const entries = Object.entries(data ?? {});
  if (!entries.length) return null;
  return (
    <div className="step-summary">
      <span>{title}</span>
      <dl>
        {entries.map(([key, value]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{value !== null && typeof value === "object"
              ? <pre>{JSON.stringify(value, null, 1)}</pre> : String(value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export function StepList({ steps }: { steps: Step[] }) {
  // A blocked or retried step opens itself: it is the thing worth reading.
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  return (
    <ol className="steps" aria-live="polite">
      {steps.map((step) => {
        const checks = step.guardrails ?? [];
        const passed = checks.filter((check) => check.passed).length;
        const notable = step.shown === "incomplete" || step.shown === "blocked" || step.shown === "retry" || step.shown === "error";
        const open = toggled[step.step_id] ?? notable;
        return (
          <li key={step.step_id} className={`step step-${step.shown}`}>
            <button type="button" aria-expanded={open}
                    onClick={() => setToggled((current) => ({ ...current, [step.step_id]: !open }))}>
              <span className="step-icon" aria-hidden>{ICON[step.shown]}</span>
              <span className="step-title">
                {step.title}
                {WORD[step.shown] && <em> · {WORD[step.shown]}</em>}
              </span>
              <span className={`kind kind-${step.kind}`}>{KIND_LABEL[step.kind]}</span>
              <span className="step-checks">
                {checks.length > 0 && `${passed}/${checks.length} checks`}
              </span>
              <span className="step-time">{duration(step.duration_ms)}</span>
            </button>
            {open && (
              <div className="step-body">
                {checks.length > 0 && (
                  <ul className="guardrails">
                    {checks.map((check) => (
                      <li key={check.name + check.detail} className={check.passed ? "pass-check" : "fail-check"}>
                        <span aria-hidden>{check.passed ? "✓" : "✕"}</span>
                        <code>{check.name}</code>
                        {check.detail && <span>{check.detail}</span>}
                      </li>
                    ))}
                  </ul>
                )}
                <Summary title="IN" data={step.input_summary} />
                <Summary title="OUT" data={step.output_summary} />
                {step.tokens && (step.tokens.input != null || step.tokens.output != null) && (
                  <p className="step-tokens">tokens: {step.tokens.input ?? "?"} in · {step.tokens.output ?? "?"} out</p>
                )}
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );
}
