import type { components } from "../generated/api";

export type TraceEvent = components["schemas"]["TraceEvent"];
export type NodeId = TraceEvent["node"];
export type Kind = TraceEvent["kind"];
/** "answered": a human step that was waiting and has since been answered. */
/** "incomplete": validation found missing details, which is the normal path to a question, not a failure. */
export type Shown = TraceEvent["status"] | "answered" | "incomplete";
export type Step = TraceEvent & { shown: Shown };
export type NodeState = { state: Shown | "idle"; runs: number; issues: number };

export const KIND_LABEL: Record<Kind, string> = { llm: "LLM", code: "CODE", api: "API", human: "HUMAN" };

/** One row per step: the start and end events of a step share a step_id, and the later one wins. */
export function stepsOf(events: TraceEvent[]): Step[] {
  const latest = new Map<string, TraceEvent>();
  for (const event of [...events].sort((a, b) => a.sequence - b.sequence)) latest.set(event.step_id, event);
  const steps = [...latest.values()];
  return steps.map((step, index) => ({
    ...step,
    // The server never closes a pause; whatever ran after it means the person answered.
    shown: step.status === "waiting" && index < steps.length - 1 ? "answered"
      : step.status === "blocked" && step.node === "validate" ? "incomplete" : step.status,
  }));
}

export function nodeStates(steps: Step[]): Partial<Record<NodeId, NodeState>> {
  const nodes: Partial<Record<NodeId, NodeState>> = {};
  for (const step of steps) {
    const node = (nodes[step.node] ??= { state: "idle", runs: 0, issues: 0 });
    node.state = step.shown;
    node.runs += 1;
    if (step.shown === "blocked" || step.shown === "retry" || step.shown === "error") node.issues += 1;
  }
  return nodes;
}

export function duration(ms: number | null | undefined): string {
  if (ms == null) return "";
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}
