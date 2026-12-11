import { KIND_LABEL, type Kind, type NodeId, type NodeState, type Step } from "./trace";

const W = 124;
const H = 46;

const NODES: { id: NodeId; label: string; kind: Kind; x: number; y: number }[] = [
  { id: "extract", label: "Extract request", kind: "llm", x: 8, y: 14 },
  { id: "validate", label: "Validate fields", kind: "code", x: 150, y: 14 },
  { id: "confirm", label: "Confirm trip", kind: "human", x: 292, y: 14 },
  { id: "retrieve", label: "Retrieve prices", kind: "api", x: 434, y: 14 },
  { id: "clarify", label: "Ask what's missing", kind: "human", x: 79, y: 88 },
  { id: "rank", label: "Total + rank", kind: "code", x: 8, y: 172 },
  { id: "explain", label: "Write explanation", kind: "llm", x: 150, y: 172 },
  { id: "check", label: "Check amounts", kind: "code", x: 292, y: 172 },
  { id: "save", label: "Save plan version", kind: "code", x: 434, y: 172 },
];

// Solid edges are the main path. Dashed edges are the loops back: ask for what is missing, and
// rewrite an explanation that failed its check. A loop that this run took is drawn in amber with a count.
type Loop = "missing" | "answer" | "rewrite";
const EDGES: { d: string; loop?: Loop; label?: string; lx?: number; ly?: number }[] = [
  { d: "M132 37 H148" },
  { d: "M274 37 H290" },
  { d: "M416 37 H432" },
  { d: "M212 60 V111 H205", loop: "missing", label: "missing", lx: 218, ly: 84 },
  { d: "M79 111 H70 V62", loop: "answer", label: "answer", lx: 28, ly: 84 },
  { d: "M496 60 V150 H70 V170" },
  { d: "M132 195 H148" },
  { d: "M274 195 H290" },
  // Back from the check to the writer, under both boxes, so it cannot be read as a two-way arrow.
  { d: "M354 218 V236 H212 V220", loop: "rewrite", label: "check failed: rewrite once", lx: 283, ly: 248 },
  { d: "M416 195 H432" },
];

const MARK: Record<string, string> = {
  ok: "✓", answered: "✓", incomplete: "!", blocked: "✕", error: "✕", retry: "↻", waiting: "…", running: "", idle: "",
};

export function FlowDiagram({ nodes, steps }: { nodes: Partial<Record<NodeId, NodeState>>; steps: Step[] }) {
  const count = (name: string) => steps.filter((step) => step.step === name).length;
  const asked = count("wait_for_answer");
  // How many times this run went around each loop.
  const taken: Record<Loop, number> = {
    missing: asked,
    answer: Math.min(asked, count("answer_received")),
    rewrite: Math.max(0, count("write_explanation") - 1),
  };
  const template = count("template_explanation") > 0;
  return (
    <svg className="flow" viewBox="0 0 566 256" role="img"
         aria-label="The nine steps a request passes through, and which one is running">
      <defs>
        <marker id="flow-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0 L8 4 L0 8 z" />
        </marker>
        <marker id="flow-arrow-taken" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0 L8 4 L0 8 z" />
        </marker>
      </defs>
      {EDGES.map((edge) => {
        const times = edge.loop ? taken[edge.loop] : 0;
        return (
          <g key={edge.d} className={`flow-edge${edge.loop ? " loop" : ""}${times ? " taken" : ""}`}>
            <path d={edge.d} markerEnd={`url(#flow-arrow${times ? "-taken" : ""})`} />
            {edge.label && (
              <text x={edge.lx} y={edge.ly} textAnchor="middle">
                {edge.loop === "rewrite" && template ? "rewrite failed too: code-written text used"
                  : edge.loop === "rewrite" && times ? `check failed: rewritten ×${times}`
                  : times ? `${edge.label} ×${times}` : edge.label}
              </text>
            )}
          </g>
        );
      })}
      {NODES.map((node) => {
        const current = nodes[node.id] ?? { state: "idle", runs: 0, issues: 0 };
        return (
          <g key={node.id} className={`flow-node state-${current.state} kind-${node.kind}`}
             transform={`translate(${node.x} ${node.y})`}>
            <rect width={W} height={H} rx="10" />
            <text className="flow-label" x="10" y="19">{node.label}</text>
            <text className="flow-kind" x="10" y="36">{KIND_LABEL[node.kind]}</text>
            <text className="flow-mark" x={W - 10} y="36" textAnchor="end">
              {current.issues > 0 && current.state !== "blocked" && current.state !== "error"
                ? `${current.issues} caught · ` : ""}
              {MARK[current.state]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
