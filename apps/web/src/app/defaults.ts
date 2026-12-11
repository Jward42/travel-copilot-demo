// Remembered home airport and party on this device only: no account and no server profile.
// The traveler opts in after a confirmed trip; using the defaults only fills the message, so the
// trip draft still shows them for confirmation every time.

export type TripDefaults = { origin: string; airports: string[]; adults: number; rooms: number; savedAt: string };

const KEY = "travel-planner.trip-defaults.v1";
// Curated nearby-airport groups by their main code, as a traveler would name them.
const GROUP_NAMES: Record<string, string> = {
  SFO: "the Bay Area",
  SJC: "the South Bay",
  JFK: "New York",
  LAX: "Los Angeles",
  SNA: "Irvine",
};

export function loadDefaults(): TripDefaults | null {
  try {
    const raw = window.localStorage.getItem(KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as TripDefaults;
    const valid =
      /^[A-Z]{3}$/.test(value.origin) &&
      Array.isArray(value.airports) &&
      value.airports.every((code) => /^[A-Z]{3}$/.test(code)) &&
      Number.isInteger(value.adults) &&
      value.adults >= 1 &&
      Number.isInteger(value.rooms) &&
      value.rooms >= 1;
    return valid ? value : null;
  } catch {
    return null; // Storage can be blocked or cleared; the page works without it.
  }
}

export function saveDefaults(value: Omit<TripDefaults, "savedAt">): TripDefaults | null {
  const saved = { ...value, savedAt: new Date().toISOString() };
  try {
    window.localStorage.setItem(KEY, JSON.stringify(saved));
    return saved;
  } catch {
    return null;
  }
}

export function forgetDefaults(): void {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // Nothing stored or storage blocked: nothing to forget.
  }
}

export function originLabel(value: Pick<TripDefaults, "origin" | "airports">): string {
  return value.airports.length > 1 ? value.airports.join("/") : value.origin;
}

/** The words the defaults add to a new message; the model extracts them like any traveler text. */
export function defaultsPhrase(value: TripDefaults): string {
  const from = value.airports.length > 1 && GROUP_NAMES[value.origin] ? GROUP_NAMES[value.origin] : value.origin;
  const adults = `${value.adults} adult${value.adults === 1 ? "" : "s"}`;
  const rooms = `${value.rooms} room${value.rooms === 1 ? "" : "s"}`;
  return `From ${from}, ${adults}, ${rooms}. `;
}

export function sameDefaults(a: TripDefaults | null, b: Omit<TripDefaults, "savedAt">): boolean {
  return (
    !!a && a.origin === b.origin && a.airports.join() === b.airports.join() && a.adults === b.adults && a.rooms === b.rooms
  );
}
