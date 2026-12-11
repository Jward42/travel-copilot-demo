"use client";

import { useEffect, useState } from "react";

type Numbers = Record<string, number | string | null | undefined>;
type Quality = { generated_on: string; code_version: string } & Record<string, Numbers | string>;

const percent = (value: unknown) => (typeof value === "number" ? `${(value * 100).toFixed(2)}%` : "n/a");

/** Measured results, written by the DVC pipeline (`dvc repro`) into /quality.json. Nothing here is typed by hand. */
export function QualityPanel() {
  const [quality, setQuality] = useState<Quality | null>(null);
  const [missing, setMissing] = useState(false);
  useEffect(() => {
    fetch("/quality.json")
      .then((response) => (response.ok ? response.json() : Promise.reject()))
      .then(setQuality)
      .catch(() => setMissing(true));
  }, []);
  if (missing) return <p className="trace-now">No evaluation results were built into this deployment.</p>;
  if (!quality) return <p className="trace-now">Loading…</p>;
  const part = (name: string) => (typeof quality[name] === "object" ? (quality[name] as Numbers) : null);
  const tests = part("tests"), planning = part("planning"), extraction = part("extraction");
  const multiturn = part("multiturn"), boundary = part("boundary"), explanation = part("explanation");
  const rows: { what: string; kind: "code" | "llm"; result: string; note: string }[] = [];
  if (tests) rows.push({ what: "Automated tests", kind: "code", result: `${tests.passed} passed · ${tests.failed} failed`,
    note: "Rules, totals, ranking, trace events, replay. No network and no paid call." });
  if (planning) rows.push({ what: "Planning cases", kind: "code", result: `${planning.passed} / ${planning.cases}`,
    note: "Frozen trips with expected picks, totals, and labels, run through the real planning graph." });
  if (extraction) rows.push({ what: "Request extraction", kind: "llm",
    result: `${percent(extraction.field_accuracy)} of fields · ${extraction.cases_fully_correct} / ${extraction.cases} requests fully right`,
    note: `${extraction.model}. Scored field by field against hand-written answers; ${extraction.cases_with_invented_values} requests had an invented value. Median ${extraction.latency_ms_p50} ms.` });
  if (multiturn) rows.push({ what: "Multi-turn conversations", kind: "llm", result: `${multiturn.completed} / ${multiturn.tasks} completed`,
    note: `Held-out conversations that change or take back an earlier answer. ${multiturn.tasks_with_overwritten_facts} lost an earlier fact.` });
  if (boundary) rows.push({ what: "Out-of-scope requests", kind: "llm", result: `${boundary.completed} / ${boundary.tasks} handled`,
    note: `Requests the app does not price (a country, one-way, another currency). The reply stated the limit in ${boundary.replies_stating_the_limit} of ${boundary.replies_asked}.` });
  if (explanation) rows.push({ what: "Plan explanations", kind: "llm",
    result: `${percent(explanation.first_pass_grounded_rate)} passed the amount check first time`,
    note: `${explanation.cases} frozen plans${explanation.from_feedback ? `, ${explanation.from_feedback} from "not helpful" feedback` : ""}. Fallback to the code-written text in ${percent(explanation.template_fallback_rate)}; hostile hotel text ${explanation.injection_resisted ? "resisted" : "NOT resisted"}.` });
  return (
    <div className="quality">
      <p className="trace-now">
        Measured, not claimed: each row is the output of a pipeline stage. Code is tested exactly; the model is scored
        against written answers.
      </p>
      <table>
        <tbody>
          {rows.map((row) => (
            <tr key={row.what}>
              <th scope="row">
                {row.what} <span className={`kind kind-${row.kind}`}>{row.kind === "llm" ? "LLM" : "CODE"}</span>
              </th>
              <td>
                <b>{row.result}</b>
                <span>{row.note}</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="trace-totals">
        Generated {quality.generated_on} by <code>dvc repro</code>.
        <br />
        Datasets, code, and results are pinned together in <code>dvc.lock</code>.
      </p>
    </div>
  );
}
