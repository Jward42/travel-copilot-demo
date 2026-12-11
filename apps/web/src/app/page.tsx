"use client";

import { useEffect, useRef, useState } from "react";
import type { components } from "../generated/api";
import {
  type TripDefaults,
  defaultsPhrase,
  forgetDefaults,
  loadDefaults,
  originLabel,
  sameDefaults,
  saveDefaults,
} from "./defaults";
import { PlanView, money, type TripFacts } from "./result";
import { RevisionPanel } from "./revision-panel";
import { TracePanel } from "./trace-panel";
import type { TraceEvent } from "./trace";

type ProgressEvent = components["schemas"]["ProgressEvent"];
type PlanResult = components["schemas"]["PlanResult"];
type ConversationState = components["schemas"]["ConversationState"];
type DraftFields = components["schemas"]["DraftFields"];
type DestinationSuggestion = components["schemas"]["DestinationSuggestion"];
type SavedPlan = components["schemas"]["SavedPlan"];
type DraftResponse = components["schemas"]["DraftResponse"];
type Scenario = { id: string; category: string; label: string; description: string; turns: string[]; scripted_failure: string | null };
type Turn = { id: number; role: "traveler" | "planner"; text: string; state?: ConversationState };

// The deployed UI is served by the Planner itself, so its API is same-origin; `next dev` talks to a local Planner.
const plannerUrl =
  process.env.NEXT_PUBLIC_PLANNER_URL ?? (process.env.NODE_ENV === "development" ? "http://127.0.0.1:8000" : "");

// Live model and provider calls need the access code; without it the Planner replays recordings.
function modeHeaders(token: string): HeadersInit {
  return token.trim() ? { "X-Live-Mode-Token": token.trim() } : {};
}

// How long each trace event stays the newest one on screen. A caught problem is held longer: it is
// the point of the engineering view, and at the normal pace it would pass in a quarter of a second.
type Pace = "normal" | "slow" | "step";
const PACE_MS: Record<Exclude<Pace, "step">, { step: number; caught: number }> = {
  normal: { step: 260, caught: 2200 },
  slow: { step: 900, caught: 3500 },
};
const caught = (event: TraceEvent) =>
  event.status === "retry" || event.status === "error" || (event.status === "blocked" && event.node !== "validate");

class PlannerResponseError extends Error {}

function requestError(cause: unknown, fallback: string): string {
  if (cause instanceof PlannerResponseError) return cause.message;
  if (cause instanceof TypeError) return "I couldn't reach the planner. Please check your connection and try again.";
  return fallback;
}

async function responseJson<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null);
  const retry = "The planner couldn't finish this step. Please try again in a moment.";
  if (!response.ok) {
    const detail = payload?.detail;
    const message = typeof detail === "string" ? detail.trim()
      : Array.isArray(detail) && detail.every((item) => typeof item === "string") ? detail.join(" ").trim() : "";
    throw new PlannerResponseError(message || (response.status === 422
      ? "Some trip details are missing or invalid. Please check them and try again." : retry));
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new PlannerResponseError(retry);
  return payload as T;
}

function shortDate(value?: string | null): string | null {
  if (!value) return null;
  // The year matters on the draft: examples and ranges can cross into next year.
  return new Date(`${value}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function nightsBetween(outbound?: string | null, back?: string | null): string | null {
  if (!outbound || !back) return null;
  const nights = Math.round((Date.parse(`${back}T12:00:00Z`) - Date.parse(`${outbound}T12:00:00Z`)) / 86_400_000);
  return nights > 0 ? String(nights) : null;
}

const priorityLabels: Record<string, string> = {
  nonstop_flights: "Nonstop flights first",
  higher_hotel_guest_rating: "Better-rated hotel first",
  lower_total_price: "Lowest total first",
};

function DraftTicket({ draft, status, notes = [] }: { draft: DraftFields; status: ConversationState["status"]; notes?: string[] }) {
  const travelers = (draft.adults ?? 0) + (draft.children ?? 0);
  const budgetLabel = draft.budget_basis === "per_person" && draft.budget_per_person?.length
    ? draft.budget_per_person.map((amount, index) => {
        const original = money(amount).replace(/\.00$/, "");
        const total = draft.budgets?.[index] ? money(draft.budgets[index]).replace(/\.00$/, "") : null;
        return total ? `${original} per person × ${travelers} travelers = ${total} total` : `${original} per person`;
      }).join(" / ")
    : draft.budgets?.length ? draft.budgets.map(money).join(" / ") : null;
  // A nearby-airport group shows every airport searched, and a destination's stay area.
  const place = (code: string) => {
    const group = draft.airport_groups?.[code];
    const area = draft.stay_areas?.[code]?.split(",")[0];
    return group && group.length > 1 ? `${area ? `${area} · ` : ""}${group.join("/")}` : code;
  };
  const destinations = [
    ...(draft.destinations ?? []).map(place),
    ...(draft.destinations_ambiguous ?? []).map((place) => `${place}?`),
  ];
  const fields: [string, string | null][] = [
    ["FROM", draft.origin ? place(draft.origin) : draft.origin_ambiguous ? `${draft.origin_ambiguous}?` : null],
    ["TO", destinations.length ? destinations.join(" · ") : null],
    // Flexible dates bound a range instead of fixing the trip.
    [draft.flexible_dates ? "EARLIEST" : "DEPART", shortDate(draft.outbound_date)],
    [draft.flexible_dates ? "BACK BY" : "RETURN", shortDate(draft.return_date)],
    // The trip length is shown for fixed dates too, so "6 days" read as December 24 to 29 is visible as 5 nights.
    ...(draft.flexible_dates
      ? ([["NIGHTS", draft.nights != null ? `${draft.nights}${draft.weekend_only ? " · weekend" : ""}` : null]] as [
          string,
          string | null,
        ][])
      : ([["NIGHTS", nightsBetween(draft.outbound_date, draft.return_date)]] as [string, string | null][])),
    ["TRAVELERS", draft.adults != null ? String(travelers) : null],
    ["ROOMS", draft.rooms != null ? String(draft.rooms) : null],
    [
      "BUDGET",
      draft.cost_discovery ? "Find the cost" : budgetLabel,
    ],
    // The order options are ranked in within a budget; a stated priority comes first.
    ["PRIORITY", draft.top_priority ? priorityLabels[draft.top_priority] : "Nonstop first (default)"],
  ];
  return (
    <div className={`ticket ticket-${status}`}>
      <div className="ticket-head">
        <span>TRIP DRAFT</span>
        <span>
          {status === "awaiting_confirmation"
            ? "READY TO CONFIRM"
            : status === "suggestions_offered"
              ? "CHOOSE A DESTINATION"
            : status === "clarification_needed"
              ? "A FEW DETAILS MISSING"
              : status === "planning"
                ? "CONFIRMED"
                : "STOPPED"}
        </span>
      </div>
      {Object.keys(draft.airport_groups ?? {}).length > 0 && (
        <p className="ticket-note">
          Nearby airports are searched together in one search. Name an airport, for example &ldquo;only SJC&rdquo;, to
          search just that one.
        </p>
      )}
      {status === "awaiting_confirmation" && notes.map((note) => <p className="ticket-note" key={note}>{note}</p>)}
      {draft.flexible_dates && !notes.some((note) => note.startsWith("Flexible dates:")) && (
        <p className="ticket-note">
          Up to 4 start dates in this range are checked, each with one flight and up to one hotel search. The result is the
          lowest among the dates checked, not every date.
        </p>
      )}
      {status === "awaiting_confirmation" && (
        <p className="ticket-note">
          To change what matters most, say so, for example &ldquo;cheapest matters most&rdquo; or &ldquo;I want a
          nicer hotel&rdquo;.
        </p>
      )}
      <dl>
        {fields.map(([label, value]) => (
          <div key={label} className={value ? "filled" : "missing"}>
            <dt>{label}</dt>
            <dd key={value ?? "none"}>{value ?? "—"}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export default function Home() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [conversation, setConversation] = useState<ConversationState | null>(null);
  const [selectedKeys, setSelectedKeys] = useState<string[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [defaults, setDefaults] = useState<TripDefaults | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [phase, setPhase] = useState<"chatting" | "running" | "finished">("chatting");
  const [progress, setProgress] = useState<ProgressEvent[]>([]);
  const [result, setResult] = useState<PlanResult | null>(null);
  const [saved, setSaved] = useState<SavedPlan | null>(null);
  const [activeTrip, setActiveTrip] = useState<DraftResponse["draft"] | null>(null);
  const [revisionSourceId, setRevisionSourceId] = useState<string | null>(null);
  const [pendingRevision, setPendingRevision] = useState<DraftResponse | null>(null);
  const [reconnecting, setReconnecting] = useState(false);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [demo, setDemo] = useState<{ replay: boolean; scenarios: Scenario[] }>({ replay: true, scenarios: [] });
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [picked, setPicked] = useState<Scenario | null>(null);
  const [pace, setPace] = useState<Pace>("normal");
  const [waitingSteps, setWaitingSteps] = useState(0);
  // The engineering view can be hidden, so the agent's workspace gets the full width.
  const [panelOpen, setPanelOpen] = useState(true);
  const [liveMode, setLiveMode] = useState(false);
  const [liveToken, setLiveToken] = useState("");
  // The access code is checked as soon as it is entered, so a wrong code is not discovered at confirmation.
  const [liveCheck, setLiveCheck] = useState<{ state: "idle" | "checking" | "ready" | "paused" | "refused" | "invalid" | "error"; message: string }>(
    { state: "idle", message: "" },
  );

  // Live prices only when the toggle is on and the code has been checked. The button labels and the
  // token sent on confirmation share this, so a run never differs from what its button said.
  const liveReady = liveMode && liveCheck.state === "ready";
  const liveHeaders = modeHeaders(liveReady ? liveToken : "");

  async function checkLiveAccess() {
    if (!liveToken.trim()) {
      setLiveCheck({ state: "idle", message: "" });
      return;
    }
    setLiveCheck({ state: "checking", message: "Checking the access code…" });
    try {
      const response = await fetch(`${plannerUrl}/live-access`, { method: "POST", headers: modeHeaders(liveToken) });
      if (response.status === 403) {
        setLiveCheck({ state: "invalid", message: "Access code not recognized." });
        return;
      }
      const body = await responseJson<{ status: "ready" | "paused" | "refused"; message: string }>(response);
      setLiveCheck({ state: body.status, message: body.message });
    } catch (cause) {
      setLiveCheck({ state: "error", message: requestError(cause, "The access code could not be checked. Please try again.") });
    }
  }
  const streamRef = useRef<EventSource | null>(null);
  const traceRef = useRef<EventSource | null>(null);
  const queueRef = useRef<TraceEvent[]>([]);
  const paceRef = useRef<number | null>(null);
  const drainedRef = useRef<(() => void) | null>(null);
  const paceModeRef = useRef<Pace>("normal");
  const shownRef = useRef<TraceEvent | null>(null);
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const transcriptRef = useRef<HTMLDivElement | null>(null);
  const resultRef = useRef<HTMLDivElement | null>(null);
  const nextId = useRef(1);

  useEffect(() => () => (streamRef.current?.close(), traceRef.current?.close()), []);
  useEffect(() => {
    if (window.localStorage.getItem("engineering-view") === "hidden") setPanelOpen(false);
  }, []);

  function togglePanel() {
    setPanelOpen((open) => {
      window.localStorage.setItem("engineering-view", open ? "hidden" : "shown");
      return !open;
    });
  }

  function choosePace(next: Pace) {
    paceModeRef.current = next;
    setPace(next);
    // Leaving step-by-step with steps still waiting: play them out at the new pace.
    if (next !== "step" && paceRef.current === null && queueRef.current.length) showNextStep();
  }

  function pickExample(item: Scenario) {
    setPicked(item);
    setChatInput(item.turns[0]);
    composerRef.current?.focus();
  }
  useEffect(() => {
    fetch(`${plannerUrl}/demo/scenarios`)
      .then((response) => responseJson<{ replay: boolean; scenarios: Scenario[] }>(response))
      .then(setDemo)
      .catch(() => setError("I couldn't reach the planner. Please check that it is running."));
  }, []);

  // The engineering view subscribes before the request is sent, so its first step is never missed.
  function openTrace(requestId: string) {
    traceRef.current?.close();
    queueRef.current = [];
    shownRef.current = null;
    setWaitingSteps(0);
    setTrace([]);
    const source = new EventSource(`${plannerUrl}/requests/${requestId}/trace`);
    traceRef.current = source;
    // The server says when the plan is saved; closing here stops the browser from reconnecting.
    source.addEventListener("end", () => source.close());
    source.addEventListener("step", (message) => {
      if (traceRef.current !== source) return;
      const event = JSON.parse((message as MessageEvent).data) as TraceEvent;
      queueRef.current.push(event);
      if (paceModeRef.current === "step") {
        // Step by step: the first step and the end of the step on screen appear by themselves;
        // every other step waits for "Next step".
        const shown = shownRef.current;
        if (queueRef.current.length === 1 && (!shown || (shown.status === "running" && shown.step_id === event.step_id))) {
          showNextStep();
        } else setWaitingSteps(new Set(queueRef.current.map((queued) => queued.step_id)).size);
      } else if (paceRef.current === null) showNextStep();
    });
  }

  // Code steps finish in a millisecond, so events are shown one at a time at a readable pace.
  // Only the display is paced: every duration on screen is the one the server measured.
  function showNextStep() {
    const item = queueRef.current.shift();
    if (!item) {
      paceRef.current = null;
      drainedRef.current?.();
      drainedRef.current = null;
      return;
    }
    // A reconnect resumes from Last-Event-ID; a repeated sequence is dropped.
    setTrace((current) => (current.some((known) => known.sequence === item.sequence) ? current : [...current, item]));
    shownRef.current = item;
    const mode = paceModeRef.current;
    if (mode === "step") {
      // A step's start and end are one click when both have already arrived.
      if (item.status === "running" && queueRef.current[0]?.step_id === item.step_id) return showNextStep();
      paceRef.current = null;
      setWaitingSteps(new Set(queueRef.current.map((queued) => queued.step_id)).size);
      if (!queueRef.current.length) {
        drainedRef.current?.();
        drainedRef.current = null;
      }
      return;
    }
    paceRef.current = window.setTimeout(showNextStep, caught(item) ? PACE_MS[mode].caught : PACE_MS[mode].step);
  }

  /** Runs once the steps already received are on screen, so a result never appears before its checks. */
  function afterTrace(action: () => void) {
    if (paceRef.current === null && !queueRef.current.length) action();
    else drainedRef.current = action;
  }

  function addTurn(turn: Omit<Turn, "id">) {
    setTurns((current) => [...current, { ...turn, id: nextId.current++ }]);
  }

  async function send(message: string) {
    const text = message.trim();
    if (busy || !text) return;
    setBusy(true);
    setError(null);
    addTurn({ role: "traveler", text });
    setChatInput("");
    setPicked(null);
    // A new conversation gets its ID here, so the trace stream is open before the first step runs.
    const requestId = conversation ? null : crypto.randomUUID();
    if (requestId) {
      openTrace(requestId);
      setScenario(demo.scenarios.find((item) => item.turns[0] === text) ?? null);
    }
    try {
      const url = conversation
        ? `${plannerUrl}/conversations/${conversation.request_id}/messages`
        : `${plannerUrl}/conversations`;
      const response = await fetch(url, {
        method: "POST",
        headers: { ...liveHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
          locale: navigator.language, ...(requestId ? { request_id: requestId } : {}) }),
      });
      const state = await responseJson<ConversationState>(response);
      setConversation(state);
      setSelectedKeys([]);
      addTurn({ role: "planner", text: state.message, state });
    } catch (cause) {
      setError(requestError(cause, "The message was not sent. Please try again."));
      setChatInput((current) => current || text);
      if (requestId) traceRef.current?.close();
    } finally {
      setBusy(false);
    }
  }

  function toggleSuggestion(key: string) {
    setSelectedKeys((current) => current.includes(key)
      ? current.filter((item) => item !== key)
      : current.length < 2 ? [...current, key] : current);
  }

  async function chooseSuggestions(suggestions: DestinationSuggestion[]) {
    if (!conversation || busy || !selectedKeys.length) return;
    setBusy(true);
    setError(null);
    addTurn({ role: "traveler", text: `I'd like ${selectedKeys.map((key) => suggestions.find((item) => item.key === key)?.place ?? key).join(" and ")}.` });
    try {
      const response = await fetch(`${plannerUrl}/conversations/${conversation.request_id}/suggestions`, {
        method: "POST",
        headers: { ...liveHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ keys: selectedKeys }),
      });
      const state = await responseJson<ConversationState>(response);
      setConversation(state);
      setSelectedKeys([]);
      addTurn({ role: "planner", text: state.message, state });
    } catch (cause) {
      setError(requestError(cause, "The destinations could not be selected. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  async function confirmTrip() {
    if (!conversation || busy) return;
    setBusy(true);
    setError(null);
    setProgress([]);
    setResult(null);
    try {
      const response = await fetch(`${plannerUrl}/conversations/${conversation.request_id}/confirm`, {
        method: "POST",
        headers: { ...liveHeaders, "Content-Type": "application/json" },
        body: JSON.stringify({ draft_version: conversation.draft_version }),
      });
      if (response.status === 409) {
        const latestResponse = await fetch(`${plannerUrl}/conversations/${conversation.request_id}`);
        const latest = await responseJson<ConversationState>(latestResponse);
        setConversation(latest);
        addTurn({ role: "planner", text: "The trip changed; please check the updated details before confirming.", state: latest });
        return;
      }
      const state = await responseJson<ConversationState>(response);
      setConversation(state);
      addTurn({ role: "planner", text: state.message, state });
      if (state.status === "planning") {
        setPhase("running");
        openStream(state.request_id);
      }
    } catch (cause) {
      setError(requestError(cause, "Confirmation could not finish. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  function openStream(requestId: string) {
    const source = new EventSource(`${plannerUrl}/requests/${requestId}/events`);
    streamRef.current = source;
    source.addEventListener("open", () => setReconnecting(false));
    source.addEventListener("stage", (message) => {
      const item = JSON.parse((message as MessageEvent).data) as ProgressEvent;
      setProgress((current) =>
        current.some((known) => known.sequence === item.sequence) ? current : [...current, item],
      );
    });
    source.addEventListener("result", (message) => {
      const item = JSON.parse((message as MessageEvent).data) as ProgressEvent;
      setProgress((current) => [...current, item]);
      const delivered = item.result;
      source.close();
      afterTrace(() => {
        if (delivered) {
          setResult(delivered);
          // The address now reopens this exact plan, so a refresh or a shared link keeps the result.
          window.history.replaceState(null, "", `?plan=${encodeURIComponent(delivered.plan_version_id)}`);
          fetch(`${plannerUrl}/plans/${encodeURIComponent(delivered.plan_version_id)}`)
            .then((response) => responseJson<SavedPlan>(response))
            .then(setSaved)
            .catch(() => setError("The result was delivered, but its saved version could not be reopened yet."));
        }
        setPhase("finished");
      });
    });
    source.addEventListener("error", (message) => {
      if (message instanceof MessageEvent && message.data) {
        const item = JSON.parse(message.data) as ProgressEvent;
        setProgress((current) => [...current, item]);
        setError(item.message);
      } else if (source.readyState === EventSource.CONNECTING) {
        // The browser retries with Last-Event-ID; the Planner replays only missed events.
        setReconnecting(true);
        return;
      } else {
        setError(
          "Progress for this request is no longer available. Start a new trip, or reopen a delivered plan from its link.",
        );
      }
      setReconnecting(false);
      setPhase("finished");
      source.close();
    });
  }

  async function startRevision(changes: Record<string, unknown>) {
    if (!saved || busy) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${plannerUrl}/plans/${encodeURIComponent(saved.plan_version_id)}/revisions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...changes, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone }),
      });
      setPendingRevision(await responseJson<DraftResponse>(response));
    } catch (cause) {
      setError(requestError(cause, "The revision could not be prepared. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  async function confirmRevision() {
    if (!pendingRevision || busy) return;
    setBusy(true);
    setError(null);
    openTrace(pendingRevision.request_id);
    setScenario(null);
    try {
      const response = await fetch(`${plannerUrl}/requests/${pendingRevision.request_id}/confirm`, {
        method: "POST",
        headers: liveHeaders,
      });
      if (response.status !== 409) await responseJson(response);
      const requestId = pendingRevision.request_id;
      setActiveTrip(pendingRevision.draft);
      setRevisionSourceId(saved?.plan_version_id ?? null);
      setPendingRevision(null);
      setConversation(null);
      setResult(null);
      setSaved(null);
      setProgress([]);
      setPhase("running");
      openStream(requestId);
    } catch (cause) {
      setError(requestError(cause, "The revised trip was not confirmed. Please try again."));
    } finally {
      setBusy(false);
    }
  }

  function startOver() {
    streamRef.current?.close();
    traceRef.current?.close();
    traceRef.current = null;
    queueRef.current = [];
    drainedRef.current = null;
    if (paceRef.current !== null) window.clearTimeout(paceRef.current);
    paceRef.current = null;
    shownRef.current = null;
    setWaitingSteps(0);
    setTrace([]);
    setScenario(null);
    setPicked(null);
    setTurns([]);
    setConversation(null);
    setSelectedKeys([]);
    setChatInput("");
    setProgress([]);
    setResult(null);
    setSaved(null);
    setActiveTrip(null);
    setRevisionSourceId(null);
    setPendingRevision(null);
    setReconnecting(false);
    setError(null);
    setPhase("chatting");
    window.history.replaceState(null, "", window.location.pathname);
  }

  const draft = conversation?.draft;
  const origin = draft?.origin ?? activeTrip?.origin ?? saved?.request.origin ?? null;
  const destinations = draft?.destinations?.length ? draft.destinations : (activeTrip?.destinations ?? saved?.request.destinations ?? []);
  // A flexible-date plan's passes show the dates it chose, not the range it searched.
  const chosenDates = result?.date_options?.find((option) => option.chosen);
  const trip: TripFacts = {
    origin,
    outbound: chosenDates?.outbound_date ?? draft?.outbound_date ?? activeTrip?.outbound_date ?? saved?.request.outbound_date,
    returning: chosenDates?.return_date ?? draft?.return_date ?? activeTrip?.return_date ?? saved?.request.return_date,
    adults: draft?.adults ?? activeTrip?.adults ?? saved?.request.adults,
    rooms: draft?.rooms ?? activeTrip?.rooms ?? saved?.request.rooms,
  };
  const canChat = phase === "chatting" && conversation?.status !== "failed";
  const awaiting = phase === "chatting" && conversation?.status === "awaiting_confirmation";
  // A recorded conversation only knows its recorded turns, so the next one is offered as a button.
  const nextTurn = scenario?.turns[turns.filter((turn) => turn.role === "traveler").length] ?? null;
  const replaying = demo.replay && !liveReady;

  return (
    <main className="app">
      <header className="topbar">
        <a className="brand" href="/" onClick={(event) => (event.preventDefault(), startOver())}>
          <span className="brand-mark" aria-hidden>
            ✈
          </span>
          <span>
            Harbor &amp; Pine Travel
            <small>Trip copilot</small>
          </span>
        </a>
        <button type="button" className="panel-toggle" aria-pressed={panelOpen} onClick={togglePanel}>
          {panelOpen ? "Hide engineering view" : "Show engineering view"}
        </button>
        <div className={`live-switch${liveMode ? " on" : ""}`}>
          <button
            type="button"
            role="switch"
            aria-checked={liveMode}
            onClick={() => setLiveMode((value) => !value)}
          >
            <span className="switch-knob" />
            <span>{liveMode ? "Live" : "Replay"}</span>
          </button>
          {liveMode && (
            <input
              type="password"
              placeholder="Access code, then Enter"
              aria-label="Live-mode access code"
              value={liveToken}
              onChange={(event) => {
                setLiveToken(event.target.value);
                setLiveCheck({ state: "idle", message: "" });
              }}
              onBlur={checkLiveAccess}
              onKeyDown={(event) => {
                if (event.key === "Enter") void checkLiveAccess();
              }}
            />
          )}
          {liveMode && liveCheck.state !== "idle" && (
            <span className={`live-status ${liveCheck.state}`} role="status">
              {liveCheck.state === "ready" ? "✓ " : ""}
              {liveCheck.message}
            </span>
          )}
        </div>
      </header>

      <div className={`workspace${panelOpen ? "" : " solo"}`}>
        <div className="pane-left">
          <h2 className="pane-title">AGENT WORKSPACE</h2>
        <section className="cockpit glass" aria-label="Plan a trip">
          <div className="transcript" ref={transcriptRef}>
            {turns.length === 0 && !saved && (
              <div className="welcome">
                <p><b>Paste or type a client&apos;s request.</b></p>
                {demo.scenarios.length > 0 && (
                  <div className="examples" role="group" aria-label="Example requests">
                    {demo.scenarios.map((item) => (
                      <button key={item.id} type="button" disabled={busy} aria-pressed={picked?.id === item.id}
                        className={`example${item.scripted_failure ? " scripted" : ""}`} onClick={() => pickExample(item)}>
                        {item.category}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
            {saved && turns.length === 0 && (
              <div className="bubble planner">
                Reopened saved plan version {saved.version_number}: {saved.request.origin} →{" "}
                {saved.request.destinations.join(" or ")}, saved {new Date(saved.created_at).toLocaleString()}.
              </div>
            )}
            {turns.map((turn) => (
              <div key={turn.id} className={`bubble ${turn.role}`}>
                <p>{turn.text}</p>
                {turn.state && turn.state.questions.length > 0 && !turn.state.questions_in_message && (
                  <ul className="questions">
                    {turn.state.questions.map((question) => (
                      <li key={question}>{question}</li>
                    ))}
                  </ul>
                )}
                {turn.state?.status === "suggestions_offered" && (turn.state.suggestions?.length ?? 0) > 0 && (
                  <div className="suggestions" aria-label="Unpriced destination ideas">
                    {(turn.state.suggestions ?? []).map((idea) => (
                      <button key={idea.key} type="button" className="suggestion"
                        aria-pressed={selectedKeys.includes(idea.key)}
                        disabled={busy || conversation?.status !== "suggestions_offered" || turn.id !== turns.at(-1)?.id}
                        onClick={() => toggleSuggestion(idea.key)}>
                        <strong>{idea.place}</strong><span>{idea.reason}</span>
                        <small>UNPRICED IDEA · {idea.fixture_price_available
                          ? "SAMPLE PRICES FOR THIS TRIP"
                          : liveReady ? "LIVE SEARCH AFTER CONFIRMATION"
                          : liveMode ? "NO SAMPLE PRICES · ENTER THE ACCESS CODE" : "NO SAMPLE PRICES · ENABLE LIVE MODE"}</small>
                      </button>
                    ))}
                    {turn.id === turns.at(-1)?.id && conversation?.status === "suggestions_offered" && (
                      <button type="button" className="choose-suggestions" disabled={busy || !selectedKeys.length}
                        onClick={() => chooseSuggestions(turn.state?.suggestions ?? [])}>
                        Continue with {selectedKeys.length || "your"} {selectedKeys.length === 1 ? "place" : "places"}
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))}
            {busy && (
              <div className="bubble planner typing" aria-label="Planner is thinking">
                <span />
                <span />
                <span />
              </div>
            )}
          </div>

          {draft && conversation && <DraftTicket draft={draft} status={conversation.status} notes={conversation.notes} />}

          {awaiting && (
            <button className="confirm" onClick={confirmTrip} disabled={busy}>
              <span>Confirm &amp; search</span>
              <span className="confirm-plane" aria-hidden>
                ✈
              </span>
            </button>
          )}

          {canChat && !conversation && defaults && (
            <p className="remembered" role="note">
              Remembered on this device: from {originLabel(defaults)} · {defaults.adults} adult
              {defaults.adults === 1 ? "" : "s"} · {defaults.rooms} room{defaults.rooms === 1 ? "" : "s"}.{" "}
              <button className="chip" type="button" onClick={() => setChatInput(defaultsPhrase(defaults) + chatInput)}>
                Use
              </button>{" "}
              <button
                className="chip"
                type="button"
                onClick={() => {
                  forgetDefaults();
                  setDefaults(null);
                }}
              >
                Forget
              </button>
            </p>
          )}

          {conversation?.status === "planning" && draft?.origin && draft.adults && draft.rooms && (() => {
            const current = {
              origin: draft.origin,
              airports: draft.airport_groups?.[draft.origin] ?? [draft.origin],
              adults: draft.adults,
              rooms: draft.rooms,
            };
            return sameDefaults(defaults, current) ? null : (
              <button className="chip remember" type="button" onClick={() => setDefaults(saveDefaults(current))}>
                Remember {originLabel(current)} · {current.adults} adult{current.adults === 1 ? "" : "s"} ·{" "}
                {current.rooms} room{current.rooms === 1 ? "" : "s"} on this device
              </button>
            );
          })()}

          {canChat && conversation && nextTurn && replaying && (
            <button className="chip next-turn" type="button" disabled={busy} onClick={() => send(nextTurn)}>
              Client {awaiting ? "follow-up" : "reply"}: &ldquo;{nextTurn}&rdquo;
            </button>
          )}

          {canChat ? (
            <form
              className="composer"
              onSubmit={(event) => {
                event.preventDefault();
                send(chatInput);
              }}
            >
              <textarea
                ref={composerRef}
                rows={2}
                maxLength={2000}
                placeholder={
                  conversation?.status === "awaiting_confirmation"
                    ? "Client changed something? Say it here…"
                    : conversation
                      ? "The client's answer…"
                      : "e.g. Two adults from SFO to Seattle in May, about $1,500"
                }
                value={chatInput}
                onChange={(event) => setChatInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    send(chatInput);
                  }
                }}
              />
              <button type="submit" disabled={busy || !chatInput.trim()} aria-label="Send">
                ➤
              </button>
            </form>
          ) : (
            <button className="chip new-trip" onClick={startOver}>
              ↺ Start another request
            </button>
          )}
          {reconnecting && <p className="notice">Connection lost. Reconnecting and resuming from the last event…</p>}
          {error && (
            <p className="notice error" role="alert">
              {error}
            </p>
          )}
        </section>

          <div ref={resultRef}>{result && <PlanView result={result} plannerUrl={plannerUrl} trip={trip} />}</div>

          {revisionSourceId && !saved && (
            <p className="notice revision-source">The previous plan remains unchanged: <a href={`/?plan=${encodeURIComponent(revisionSourceId)}`}>reopen it here</a>.</p>
          )}

          {saved && result && (
            <RevisionPanel key={saved.plan_version_id} saved={saved} pending={pendingRevision} busy={busy}
                           live={liveReady} onPrepare={startRevision} onConfirm={confirmRevision}
                           onDiscard={() => setPendingRevision(null)} />
          )}
        </div>

        {panelOpen && (
          <TracePanel events={trace} scripted={scenario?.scripted_failure} pace={pace} onPace={choosePace}
                      waiting={waitingSteps} onNext={showNextStep} />
        )}
      </div>

    </main>
  );
}
