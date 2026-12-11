"use client";

import { useEffect, useState } from "react";
import type { components } from "../generated/api";
import { cityName } from "./airports";

type PlanResult = components["schemas"]["PlanResult"];
type AlternativeResult = components["schemas"]["AlternativeResult"];
type BudgetResult = components["schemas"]["BudgetResult"];
type Selection = components["schemas"]["Selection"];
type WeatherContext = components["schemas"]["WeatherContext"];

const unavailableReasons: Record<string, string> = {
  FLIGHTS_MISSING: "No flights came back for this destination, so there is no total.",
  LODGING_MISSING: "No hotels came back for this destination, so there is no total.",
  REQUIRED_EVIDENCE_MISSING: "No flights or hotels came back for this destination.",
  PROVIDER_ERROR: "The search didn't respond for this destination, even after a retry. Try again in a minute.",
  PROVIDER_CURRENCY_MISMATCH: "The provider returned prices in another currency, so I didn't use them for this destination.",
  PROVIDER_NO_RESULTS: "The search found no flights or hotels for this destination on these dates.",
  PROVIDER_LIMIT_REACHED: "This destination wasn't searched because the live search limit was reached.",
  FIXTURE_NOT_AVAILABLE: "Sample prices don't cover this destination. Live prices need the access code.",
  NO_COMPLETE_TOTAL: "The flights and hotels found don't add up to a complete trip total.",
};

// Short words for a budget row with no fitting option; codes never reach the page.
const budgetReasons: Record<string, string> = {
  CHEAPEST_COMPLETE_TOTAL_EXCEEDS_BUDGET: "Even the lowest total is over this budget",
  CHEAPEST_ESTIMATED_TOTAL_EXCEEDS_BUDGET: "Even the lowest estimated total is over this budget",
  NO_COMPLETE_TOTAL: "No complete flight + hotel total",
  ...Object.fromEntries(Object.keys(unavailableReasons).map((key) => [key, "No total for this destination"])),
};

const weatherReasons: Record<string, string> = {
  WEATHER_OUTSIDE_FORECAST: "These dates are beyond the 16-day forecast range.",
  WEATHER_LIVE_ONLY: "Forecasts are fetched only for live searches.",
  WEATHER_LOCATION_UNKNOWN: "No forecast location is known for this airport.",
  WEATHER_SOURCE_FAILED: "The weather source could not be reached.",
  WEATHER_NOT_CONFIGURED: "No weather source is configured.",
};

const weatherSources: Record<string, string> = {
  "Open-Meteo": "https://open-meteo.com/",
  OpenWeather: "https://openweathermap.org/",
};

export type TripFacts = {
  origin?: string | null;
  outbound?: string | null;
  returning?: string | null;
  adults?: number | null;
  rooms?: number | null;
};

const unverifiedLabels: Record<Selection["unverified_items"][number], string> = {
  FLIGHT_MANDATORY_FEES: "Flight fees not confirmed",
  FLIGHT_PARTY_COVERAGE: "Fare unit inferred",
  LODGING_MANDATORY_FEES: "Hotel fees not confirmed",
  LODGING_ROOM_CAPACITY: "Room size not confirmed",
  LODGING_ROOM_COUNT: "Room count not confirmed",
};

const otherOptionTitles: Record<string, string> = {
  LOWEST_WITHIN_BUDGET: "lowest total",
  STANDARD_STAY_WITHIN_BUDGET: "with a standard hotel",
  NEAR_AIRPORT_WITHIN_BUDGET: "landing at a nearer airport",
};

const stayFlagLabels: Record<NonNullable<Selection["stay_flags"]>[number], string> = {
  HOSTEL: "Hostel — not a standard hotel",
  MOTEL: "Motel — not a standard hotel",
  VACATION_RENTAL: "Vacation rental — not a hotel",
  ONE_STAR: "One-star property — below a standard hotel",
  UNRATED: "Unrated listing — may not be a standard hotel",
};

export function money(amount: string | undefined | null): string {
  if (amount == null) return "—";
  const [whole, fraction = ""] = amount.split(".");
  return `$${whole.replace(/\B(?=(\d{3})+(?!\d))/g, ",")}.${fraction.padEnd(2, "0")}`;
}

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function CountUp({ amount, delay = 0 }: { amount: string; delay?: number }) {
  const target = Number(amount);
  const [value, setValue] = useState(prefersReducedMotion() ? target : 0);
  useEffect(() => {
    if (prefersReducedMotion()) {
      setValue(target);
      return;
    }
    let frame = 0;
    const start = performance.now() + delay;
    const tick = (now: number) => {
      const t = Math.min(Math.max((now - start) / 1100, 0), 1);
      setValue(target * (1 - Math.pow(1 - t, 3)));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [target, delay]);
  return <>{money(value.toFixed(2))}</>;
}

function Typewriter({ text }: { text: string }) {
  const [count, setCount] = useState(prefersReducedMotion() ? text.length : 0);
  useEffect(() => {
    if (prefersReducedMotion()) {
      setCount(text.length);
      return;
    }
    setCount(0);
    const timer = setInterval(() => {
      setCount((current) => {
        if (current >= text.length) {
          clearInterval(timer);
          return current;
        }
        return current + 3;
      });
    }, 16);
    return () => clearInterval(timer);
  }, [text]);
  return (
    <p className="typewriter">
      {text.slice(0, count)}
      {count < text.length && <span className="caret" aria-hidden />}
    </p>
  );
}

function shortDate(value?: string | null): string {
  if (!value) return "—";
  const date = new Date(`${value}T12:00:00`);
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric" }).toUpperCase();
}

function stayDate(value: string): string {
  return new Date(`${value}T12:00:00`).toLocaleDateString("en-US", { month: "long", day: "numeric" });
}

function Stamp({ selection }: { selection: Selection }) {
  const estimated = selection.total_kind === "estimated";
  return (
    <span className={`stamp ${selection.total_kind}`}
          title={estimated ? "Mandatory fees, fare coverage, or room details were not confirmed by the provider." : undefined}>
      {estimated ? "ESTIMATE" : "VERIFIED"}
    </span>
  );
}

function TransferNote({ transfer }: { transfer: NonNullable<Selection["arrival_transfer"]> }) {
  const area = transfer.stay_area.split(",")[0];
  return transfer.far ? (
    <span className="stay-flag" role="note" title="Typical drive time, not live traffic; not in the total">
      Lands at {transfer.airport}: about {transfer.typical_drive_minutes} min to {area} ({transfer.closest_airport} is
      about {transfer.closest_drive_minutes} min)
    </span>
  ) : (
    <small className="transfer-note" title="Typical drive time, not live traffic; not in the total">
      About {transfer.typical_drive_minutes} min drive to {area}
    </small>
  );
}

/** A provider search for this exact route and dates; it opens a search, not a booking or a saved offer. */
function searchLinks(selection: Selection, trip: TripFacts, place: string): { flight: string; stay: string } {
  const [from, to] = selection.flight.route?.length === 2 ? selection.flight.route : [trip.origin ?? "", ""];
  const dates = trip.outbound && trip.returning ? ` on ${trip.outbound} through ${trip.returning}` : "";
  return {
    flight: `https://www.google.com/travel/flights?q=${encodeURIComponent(`Flights from ${from} to ${to}${dates}`)}`,
    stay: `https://www.google.com/travel/hotels?q=${encodeURIComponent(
      `${selection.lodging.label} ${place}${(selection.check_in ?? trip.outbound) && (selection.check_out ?? trip.returning)
        ? ` ${selection.check_in ?? trip.outbound} to ${selection.check_out ?? trip.returning}` : ""}`,
    )}`,
  };
}

function Segment({ selection, title, trip, place }: { selection: Selection; title: string; trip: TripFacts; place: string }) {
  const links = searchLinks(selection, trip, place);
  return (
    <div className="segment">
      <span className="segment-title">{title}</span>
      <div className="segment-rows">
        <div>
          <span className="segment-icon" aria-hidden>
            ✈
          </span>
          <div>
            <strong>{selection.flight.label}</strong>
            <small>{selection.flight.detail}</small>
            {selection.arrival_transfer && <TransferNote transfer={selection.arrival_transfer} />}
            <a className="search-link" href={links.flight} target="_blank" rel="noreferrer"
               title="Opens a flight search for this route and dates; not a booking">
              Search this route ↗
            </a>
          </div>
          <b>{money(selection.flight.money.amount)}</b>
        </div>
        <div>
          <span className="segment-icon" aria-hidden>
            ⌂
          </span>
          <div>
            <strong>{selection.lodging.label}</strong>
            {selection.lodging.requested && (
              <span className="stay-flag requested" role="note">
                The hotel you asked for
              </span>
            )}
            <small>{selection.lodging.detail}</small>
            <a className="search-link" href={links.stay} target="_blank" rel="noreferrer"
               title="Opens a hotel search for this stay and dates; not a booking">
              Search this stay ↗
            </a>
            {(selection.stay_flags ?? []).map((flag) => (
              <span key={flag} className="stay-flag" role="note">
                {stayFlagLabels[flag]}
              </span>
            ))}
          </div>
          <b>{money(selection.lodging.money.amount)}</b>
        </div>
      </div>
      {selection.arrival_date && selection.check_in && selection.check_out && selection.hotel_nights != null && (
        <p className="notice" role="note">
          Your flight lands {stayDate(selection.arrival_date)}, so the hotel runs {stayDate(selection.check_in)}–
          {stayDate(selection.check_out)}: {selection.hotel_nights} night{selection.hotel_nights === 1 ? "" : "s"}.
        </p>
      )}
      {selection.unverified_items.length > 0 && (
        // One line per selection; the plan-level note explains why. The full list stays one hover away.
        // Tap or click to read, so the details work on phones too.
        <details className="unverified-line">
          <summary>
            Not confirmed by the provider: {selection.unverified_items.length} item
            {selection.unverified_items.length === 1 ? "" : "s"}
          </summary>
          {selection.unverified_items.map((item) => unverifiedLabels[item]).join(" · ")}
        </details>
      )}
    </div>
  );
}

function FareRow({ result }: { result: BudgetResult }) {
  const fits = result.status === "feasible";
  return (
    <div className={`fare-row ${result.status}`}>
      <span className="fare-budget">Budget {money(String(result.budget))}</span>
      <span className="fare-status">
        {fits ? (result.remaining_is_estimate ? "ESTIMATED FIT" : "FITS") : result.status === "infeasible" ? "OVER BUDGET" : "NO TOTAL"}
      </span>
      <span className="fare-detail">
        {fits && result.selection
          ? `${money(result.selection.total.amount)} · ${money(result.remaining?.amount)} left${
              result.remaining_is_estimate ? " (est.)" : ""
            }`
          : budgetReasons[result.reason_code ?? ""] ?? "No total for this budget"}
      </span>
    </div>
  );
}

function LocalLine({ context }: { context?: AlternativeResult["local_context"] }) {
  const events = context?.annual_events ?? [];
  const holidays = context?.holidays ?? [];
  if (!events.length && !holidays.length) return null;
  return (
    <p className="pass-weather">
      <b>THIS TIME OF YEAR</b>{" "}
      {holidays.map((item) => `${item.name} (${shortDate(item.date)})`).join(", ")}
      {holidays.length > 0 && events.length > 0 ? " · " : ""}
      {events.map((item, index) => (
        <span key={item.name}>
          {index > 0 ? ", " : ""}
          <a href={item.source_url} target="_blank" rel="noreferrer">
            {item.name}
          </a>{" "}
          (usually {item.timing})
        </span>
      ))}{" "}
      <small>Typical timing from a curated list; check this year&apos;s dates. Context only, not in the total.</small>
    </p>
  );
}

function WeatherLine({ weather }: { weather?: WeatherContext }) {
  if (weather?.status === "available") {
    const captured = weather.evidence_ref?.captured_at;
    return (
      <p className="pass-weather">
        <b>WEATHER</b> {weather.summary}{" "}
        {weather.evidence_ref?.origin === "synthetic" ? (
          <small>Context only, not in the total.</small>
        ) : (
          <small>
            Weather data by{" "}
            <a href={weatherSources[weather.provider ?? ""] ?? "#"} target="_blank" rel="noreferrer">
              {weather.provider}
            </a>
            {captured ? ` · captured ${new Date(captured).toLocaleString()}` : ""} · context only, not in the total
          </small>
        )}
      </p>
    );
  }
  return (
    <p className="pass-weather muted" role="status">
      <b>WEATHER</b> {weatherReasons[weather?.reason_code ?? ""] ?? "Weather context is unavailable."} Prices are
      unaffected.
    </p>
  );
}

/** "Irvine" for a nearby-airport destination, from its selections' drive notes. */
function stayArea(alternative: AlternativeResult): string | null {
  const picks = [
    ...alternative.budget_results.flatMap((result) => [result.selection, ...(result.other_options ?? []).map((o) => o.selection)]),
    alternative.cost_discovery?.lowest,
    alternative.cost_discovery?.preferred,
  ];
  const transfer = picks.find((pick) => pick?.arrival_transfer)?.arrival_transfer;
  return transfer ? transfer.stay_area.split(",")[0] : null;
}

function headline(alternative: AlternativeResult): Selection | null {
  if (alternative.cost_discovery?.lowest) return alternative.cost_discovery.lowest;
  const picks = alternative.budget_results.flatMap((result) => (result.selection ? [result.selection] : []));
  return picks.sort((a, b) => Number(a.total.amount) - Number(b.total.amount))[0] ?? null;
}

function BoardingPass({
  alternative,
  trip,
  index,
  winner,
}: {
  alternative: AlternativeResult;
  trip: TripFacts;
  index: number;
  winner: boolean;
}) {
  const best = headline(alternative);
  const discovery = alternative.cost_discovery;
  const segments: [string, Selection][] = [];
  if (discovery?.lowest) segments.push(["Lowest complete option", discovery.lowest]);
  if (discovery?.preferred) segments.push(["Best match for your preferences", discovery.preferred]);
  if (discovery?.lowest_standard) segments.push(["Lowest with a standard hotel", discovery.lowest_standard]);
  if (discovery?.lowest_near_airport) segments.push(["Lowest landing at a nearer airport", discovery.lowest_near_airport]);
  if (!discovery) {
    // Each budget's recommendation, plus the other options within it, so the traveler can choose (deduplicated).
    const shown = new Set<string>();
    const add = (title: string, selection: Selection) => {
      const key = `${selection.flight.candidate_id}+${selection.lodging.candidate_id}`;
      if (shown.has(key)) return;
      shown.add(key);
      segments.push([title, selection]);
    };
    for (const result of alternative.budget_results) {
      if (!result.selection) continue;
      const budget = money(String(result.budget));
      add(`Recommended for ${budget}`, result.selection);
      for (const other of result.other_options ?? []) {
        add(`Also within ${budget}: ${otherOptionTitles[other.reason]}`, other.selection);
      }
    }
  }
  return (
    <article
      className={`pass${winner ? " winner" : ""}${alternative.availability === "unavailable" ? " unavailable" : ""}`}
      style={{ animationDelay: `${0.15 + index * 0.2}s` }}
      aria-label={`Boarding pass for ${alternative.destination}`}
    >
      <div className="pass-main">
        <header className="pass-header">
          <span>BOARDING PASS</span>
        </header>
        <div className="pass-route">
          <div>
            <b>{trip.origin ?? "—"}</b>
            <small>{cityName(trip.origin)}</small>
          </div>
          <div className="pass-plane" aria-hidden>
            <span className="dash" />
            <span className="mini-plane">✈</span>
          </div>
          <div>
            <b>{alternative.destination}</b>
            <small>{stayArea(alternative) ?? cityName(alternative.destination)}</small>
          </div>
        </div>
        <dl className="pass-facts">
          <div>
            <dt>DEPART</dt>
            <dd>{shortDate(trip.outbound)}</dd>
          </div>
          <div>
            <dt>RETURN</dt>
            <dd>{shortDate(trip.returning)}</dd>
          </div>
          <div>
            <dt>TRAVELERS</dt>
            <dd>{trip.adults ?? "—"}</dd>
          </div>
          <div>
            <dt>ROOMS</dt>
            <dd>{trip.rooms ?? "—"}</dd>
          </div>
        </dl>
        <WeatherLine weather={alternative.weather} />
        <LocalLine context={alternative.local_context} />
        {segments.map(([title, selection]) => (
          <Segment key={title} title={title} selection={selection} trip={trip}
                   place={stayArea(alternative) ?? cityName(alternative.destination)} />
        ))}
        {alternative.budget_results.length > 0 && (
          <div className="fares">
            {alternative.budget_results.map((result) => (
              <FareRow key={String(result.budget)} result={result} />
            ))}
          </div>
        )}
        {alternative.budgets_same_selection && (
          <p className="pass-note">
            Both budgets pick the same trip: nothing better for your preferences was found at the higher budget.
          </p>
        )}
        {!best && <p className="pass-note unavailable-reason" role="status">
          {unavailableReasons[alternative.reason_code ?? ""] ?? "No complete flight-and-hotel total could be formed from the retrieved options."}
        </p>}
      </div>
      <div className="pass-stub">
        <span className="stub-label">{best?.total_kind === "estimated" ? "ESTIMATED TOTAL" : "TOTAL"}</span>
        <strong className="stub-total">{best ? <CountUp amount={best.total.amount} delay={index * 250} /> : "—"}</strong>
        <span className="stub-sub">flight + stay · {trip.adults ?? "?"} travelers</span>
        {best && <Stamp selection={best} />}
        <span className="barcode" aria-hidden />
      </div>
    </article>
  );
}

function CopyLink({ planVersionId }: { planVersionId: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="chip copy-link"
      type="button"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(`${window.location.origin}/?plan=${encodeURIComponent(planVersionId)}`);
          setCopied(true);
        } catch {
          setCopied(false);
        }
      }}
    >
      {copied ? "Link copied" : "Copy plan link"}
    </button>
  );
}

function Feedback({ plannerUrl, planVersionId }: { plannerUrl: string; planVersionId: string }) {
  const [helpful, setHelpful] = useState<boolean | null>(null);
  const [note, setNote] = useState("");
  const [state, setState] = useState<"idle" | "sending" | "sent" | "unrecorded" | "failed">("idle");

  // One request per rating: "Not quite" opens the note first, so a note never counts a second rating.
  async function send(value: boolean, withNote: string | null) {
    setHelpful(value);
    setState("sending");
    try {
      const response = await fetch(`${plannerUrl}/plans/${planVersionId}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ helpful: value, note: withNote || null }),
      });
      const body = response.ok ? await response.json() : null;
      setState(!response.ok ? "failed" : body?.recorded ? "sent" : "unrecorded");
    } catch {
      setState("failed");
    }
  }

  if (state === "sent") {
    return <p className="feedback-thanks">Thanks for flying with us. Your rating was recorded.</p>;
  }
  if (state === "unrecorded") {
    return <p className="feedback-thanks">Thanks. Ratings cannot be stored right now, so this one was not recorded.</p>;
  }
  return (
    <div className="feedback">
      <span>How was this plan?</span>
      <button className="chip" disabled={state === "sending"} onClick={() => send(true, null)}>
        Helpful
      </button>
      <button className="chip" disabled={state === "sending"} onClick={() => setHelpful(false)}>
        Not quite
      </button>
      {helpful === false && (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            send(false, note.trim());
          }}
        >
          <input
            maxLength={500}
            placeholder="What was missing? (optional)"
            value={note}
            onChange={(event) => setNote(event.target.value)}
          />
          <button className="chip" type="submit">
            Send
          </button>
        </form>
      )}
      {state === "failed" && <span className="feedback-error">The rating could not be sent.</span>}
    </div>
  );
}

function DatesChecked({ options }: { options: NonNullable<PlanResult["date_options"]> }) {
  return (
    <section className="date-strip" aria-label={`${options.length} start dates checked`}>
      <p>
        {options.length} start dates checked, compared on the lowest total with a standard hotel. Other dates in your
        range were not searched.
      </p>
      <ol>
        {options.map((option) => (
          <li key={option.outbound_date} className={option.chosen ? "chosen" : undefined}>
            <span className="date-range">
              {shortDate(option.outbound_date)} – {shortDate(option.return_date)}
            </span>
            <span className="date-total">
              {option.lowest_total ? money(option.lowest_total.amount) : "No complete total"}
              {option.total_kind === "estimated" && <small> est.</small>}
            </span>
            {option.stay_flags?.map((flag) => (
              <span key={flag} className="stay-flag" role="note">
                {stayFlagLabels[flag] ?? flag}
              </span>
            ))}
            {option.chosen && <strong className="date-chosen">PLANNED</strong>}
          </li>
        ))}
      </ol>
    </section>
  );
}

export function PlanView({
  result,
  plannerUrl,
  trip,
}: {
  result: PlanResult;
  plannerUrl: string;
  trip: TripFacts;
}) {
  const comparison = result.comparison;
  return (
    <section className="plan-view" aria-label="Plan result">
      <div className="plan-banner">
        {result.outcome === "partially_delivered" && <strong className="partial-label">PARTIAL RESULT</strong>}
        <CopyLink planVersionId={result.plan_version_id} />
      </div>
      {result.requested_hotel && (
        <p className="notice requested-hotel">
          You asked for: <b>{result.requested_hotel}</b>.{" "}
          {result.requested_hotel_match === "only"
            ? "Only this hotel was priced; other hotels were not compared."
            : "It is ranked first when the hotel search listed it; other hotels are shown too."}
        </p>
      )}
      {result.date_options && result.date_options.length > 0 && <DatesChecked options={result.date_options} />}
      {result.warnings
        // Notes about sample data are for the demo, not for the agent.
        .filter((warning) => !/^(Sample prices|Synthetic)/.test(warning))
        .map((warning) => (
          <p key={warning} className="notice">
            {warning}
          </p>
        ))}
      {comparison && comparison.status === "ranked" && comparison.lower_destination && (
        <div className="compare-banner">
          <span className="compare-plane" aria-hidden>
            ✈
          </span>
          <span>
            <b>{cityName(comparison.lower_destination)}</b> is{" "}
            <b className="compare-amount">
              <CountUp amount={comparison.difference?.amount ?? "0"} />
            </b>{" "}
            cheaper{comparison.basis === "standard_stay" ? " comparing standard hotels" : ""}
            {comparison.uses_estimate ? " (estimated)" : ""}
            {comparison.lower_uses_flagged_stay ? " — its lower total uses a hostel or similar stay" : ""}
          </span>
        </div>
      )}
      {comparison && comparison.status === "not_ranked" && (
        <p className="notice">Not ranked: one destination has no complete total.</p>
      )}
      <div className={`passes count-${result.alternatives.length}`}>
        {result.alternatives.map((alternative, index) => (
          <BoardingPass
            key={alternative.destination}
            alternative={alternative}
            trip={trip}
            index={index}
            winner={comparison?.lower_destination === alternative.destination}
          />
        ))}
      </div>
      {result.explanation && (
        <div className="captain-note">
          <span className="note-head">
            From your planner ·{" "}
            {result.explanation.source === "model" ? "AI-written · amounts, attribution, and labels checked" : "standard summary"}
          </span>
          <Typewriter text={result.explanation.text} />
        </div>
      )}
      <Feedback plannerUrl={plannerUrl} planVersionId={result.plan_version_id} />
    </section>
  );
}
