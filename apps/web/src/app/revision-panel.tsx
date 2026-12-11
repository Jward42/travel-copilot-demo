"use client";

import { useState } from "react";
import type { components } from "../generated/api";
import { money } from "./result";

type SavedPlan = components["schemas"]["SavedPlan"];
type DraftResponse = components["schemas"]["DraftResponse"];

const preferenceLabels: Record<string, string> = {
  nonstop_flights: "Nonstop flights",
  higher_hotel_guest_rating: "Higher hotel guest rating",
  lower_total_price: "Lower total price",
  stable_option_id: "Keep selection stable",
};

function count(value: number, noun: string): string {
  return `${value} ${noun}${value === 1 ? "" : "s"}`;
}

type Props = {
  saved: SavedPlan;
  pending: DraftResponse | null;
  busy: boolean;
  live: boolean;  // live prices will be used: the toggle is on and the access code was checked
  onPrepare: (changes: Record<string, unknown>) => void;
  onConfirm: () => void;
  onDiscard: () => void;
};

export function RevisionPanel({ saved, pending, busy, live, onPrepare, onConfirm, onDiscard }: Props) {
  const [showForm, setShowForm] = useState(false);
  const otherDates = (saved.result.date_options ?? []).filter((option) => !option.chosen && option.lowest_total);
  const flexible = saved.request.nights != null;
  // A plan that priced only the named hotel can be revised to compare every hotel, after confirmation.
  const namedHotel = saved.result.requested_hotel_match === "only" ? saved.result.requested_hotel : null;
  // A preferred hotel the city-wide search may have missed can be priced alone, by name, once confirmed.
  const preferredHotel = saved.result.requested_hotel_can_price_alone ? saved.result.requested_hotel : null;

  function submit(form: HTMLFormElement) {
    const values = new FormData(form);
    const request = saved.request;
    const changes: Record<string, unknown> = {};
    const origin = String(values.get("origin") ?? "").trim().toUpperCase();
    const destinations = String(values.get("destinations") ?? "").split(",").map((item) => item.trim().toUpperCase()).filter(Boolean);
    const budgets = String(values.get("budgets") ?? "").split(",").map((item) => item.trim()).filter(Boolean);
    const preference = String(values.get("preference") ?? "");
    if (origin !== request.origin) changes.origin = origin;
    if (JSON.stringify(destinations) !== JSON.stringify(request.destinations)) changes.destinations = destinations;
    for (const field of ["outbound_date", "return_date"] as const) {
      const value = String(values.get(field) ?? "");
      if (value !== request[field]) changes[field] = value;
    }
    for (const field of ["adults", "rooms"] as const) {
      const value = Number(values.get(field));
      if (value !== request[field]) changes[field] = value;
    }
    if (JSON.stringify(budgets) !== JSON.stringify(request.budgets)) changes.budgets = budgets;
    if (preference !== request.preference_order[0]) {
      changes.preference_order = [preference, ...request.preference_order.filter((item) => item !== preference)];
    }
    onPrepare(changes);
  }

  return (
    <section className="revision-panel glass" aria-label="Revise this plan">
      <h2>Plan version {saved.version_number}</h2>
      {saved.parent_plan_version_id && (
        <p>Previous version: <a href={`/?plan=${encodeURIComponent(saved.parent_plan_version_id)}`}>open the unchanged plan</a>.</p>
      )}
      {saved.result.execution_mode !== "fixture" && saved.is_stale && (
        <p className="notice" role="status">
          These prices are stale{saved.fresh_until ? ` since ${new Date(saved.fresh_until).toLocaleString()}` : " because their capture time is unavailable"}.
          This saved plan is read-only. Enable Live prices and confirm a re-run to search again.
        </p>
      )}
      {pending ? (
        <div>
          <p>Review before searching: {pending.draft.origin} → {pending.draft.destinations.join(" or ")},
            {" "}{pending.draft.nights
              ? `${pending.draft.nights} nights between ${pending.draft.outbound_date} and ${pending.draft.return_date}`
              : `${pending.draft.outbound_date} to ${pending.draft.return_date}`},
            {" "}{count(pending.draft.adults, "adult")}, {count(pending.draft.rooms, "room")},
            {" "}{pending.draft.budgets.length ? pending.draft.budgets.map(money).join(" / ") : "cost discovery"}.
          </p>
          <p>Preference order: {pending.draft.preference_order.map((item) => preferenceLabels[item] ?? item).join(" → ")}.</p>
          <button className="confirm" onClick={onConfirm} disabled={busy}>
            Confirm &amp; search
          </button>
          <button className="chip" onClick={onDiscard} disabled={busy}>Discard draft</button>
        </div>
      ) : (
        <>
          <button className="chip" onClick={() => setShowForm((value) => !value)} disabled={busy}>
            Change trip details
          </button>{" "}
          <button className="chip" onClick={() => onPrepare({ rerun: true })} disabled={busy}>
            Re-run
          </button>
          {preferredHotel && (
            <>
              {" "}
              <button className="chip" onClick={() => onPrepare({ only_named_hotel: true })} disabled={busy}
                      title="Prepares a new draft that searches this hotel by name; nothing is searched until you confirm">
                Price only {preferredHotel}
              </button>
            </>
          )}
          {namedHotel && (
            <>
              {" "}
              <button className="chip" onClick={() => onPrepare({ any_hotel: true })} disabled={busy}
                      title="Prepares a new draft that compares available hotels; nothing is searched until you confirm">
                Compare all hotels instead of {namedHotel}
              </button>
            </>
          )}
          {otherDates.length > 0 && (
            <p className="other-dates">
              Plan another checked date instead:{" "}
              {otherDates.map((option) => (
                <button key={option.outbound_date} className="chip" disabled={busy} onClick={() => onPrepare({
                  // Fixed dates replace the range, so the revision searches just these dates.
                  outbound_date: option.outbound_date, return_date: option.return_date, nights: null,
                  weekend_only: false,
                })}>
                  {option.outbound_date} to {option.return_date}
                </button>
              ))}
            </p>
          )}
          {showForm && (
            <form className="revision-form" onSubmit={(event) => {
              event.preventDefault();
              submit(event.currentTarget);
            }}>
              <label>Origin airport <input name="origin" defaultValue={saved.request.origin} maxLength={3} required /></label>
              <label>Destinations (up to two, comma-separated) <input name="destinations" defaultValue={saved.request.destinations.join(", ")} required /></label>
              <label>{flexible ? "Earliest departure" : "Departure"} <input name="outbound_date" type="date" defaultValue={saved.request.outbound_date} required /></label>
              <label>{flexible ? "Back by" : "Return"} <input name="return_date" type="date" defaultValue={saved.request.return_date} required /></label>
              <label>Adults <input name="adults" type="number" min={1} defaultValue={saved.request.adults} required /></label>
              <label>Rooms <input name="rooms" type="number" min={1} defaultValue={saved.request.rooms} required /></label>
              <label>Budgets in USD (comma-separated; blank asks for the cost) <input name="budgets" defaultValue={saved.request.budgets.join(", ")} /></label>
              <label>Top preference <select name="preference" defaultValue={saved.request.preference_order[0]}>
                {Object.entries(preferenceLabels).map(([value, label]) => (
                  <option key={value} value={value}>{label}</option>
                ))}
              </select></label>
              <button className="chip" type="submit" disabled={busy}>Review changed trip</button>
            </form>
          )}
        </>
      )}
    </section>
  );
}
