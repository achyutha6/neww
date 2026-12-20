// Pure presentation logic (no React), mirroring hbu/app/dashboard.py so both clients agree.
// Every state has an icon and words (never colour alone).

export type Kind = "ok" | "info" | "warn" | "alarm" | "off" | "neutral";
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Json = any;

export interface View {
  kind: Kind;
  icon: string;
  title: string;
  text: string;
  countdown: string;
}

const STATE_VIEW: Record<string, [Kind, string, string, string]> = {
  MONITORING: ["ok", "check", "MONITORING", "Everything looks normal"],
  RECOVERED: ["ok", "check", "MONITORING", "Up again: everything looks normal"],
  CANCELLED_BY_USER: ["ok", "check", "MONITORING", "Cancelled: you said you are OK"],
  POSSIBLE_FALL: ["warn", "alert", "POSSIBLE FALL", "A possible fall was seen: checking"],
  CONFIRMED_DOWN: ["warn", "alert", "POSSIBLE FALL", "Still on the floor"],
  CHECK_IN: ["info", "message", "CHECK-IN", "Are you OK? Press I AM OK or raise both arms for 2 seconds"],
  PRE_ALARM: ["warn", "alert", "PRE-ALARM", "The alarm will sound unless you press I AM OK"],
  PERSON_LOST: ["warn", "alert", "PERSON NOT VISIBLE", "Not visible after a fall: the countdown continues"],
  ALARM: ["alarm", "siren", "ALARM", "Alarm sounding. Get help now, or press I AM OK if you are fine"],
};
const EPISODE = new Set(["POSSIBLE_FALL", "CONFIRMED_DOWN", "CHECK_IN", "PRE_ALARM", "PERSON_LOST", "ALARM"]);
const NEXT: Record<string, string> = { "check-in": "check-in", "pre-alarm": "warning", alarm: "alarm" };

export function view(status: Json | null): View {
  const v = (kind: Kind, icon: string, title: string, text: string, countdown = ""): View => ({
    kind, icon, title, text, countdown,
  });
  if (!status) return v("off", "plug", "NO CONNECTION", "The monitor service is not reachable: start HBU again");
  const state: string = status.state ?? "MONITORING";
  if (EPISODE.has(state)) {
    const [kind, icon, title, text0] = STATE_VIEW[state];
    const cd = status.countdown_s;
    const next = NEXT[status.next_step] ?? status.next_step;
    const countdown = cd !== null && cd !== undefined ? `${next} in ${Math.round(cd)} s` : "";
    return v(kind, icon, title, status.test ? "TEST ALARM (no one has fallen)" : text0, countdown);
  }
  if (status.test) return v("alarm", "bell", "TEST ALARM", "Buzzer test: no one has fallen. Press I AM OK to stop it");
  if (status.siren) {
    // N2: the person got up after the check-in; only "I AM OK" stops the buzzer
    return v("alarm", "siren", "BUZZER ON", "A fall was detected earlier. Press I AM OK or raise both arms to stop the buzzer");
  }
  if (!status.running) {
    return status.wanted
      ? v("off", "camera", "NO CAMERA", "Waiting for the camera to start")
      : v("off", "pause", "PAUSED", "Monitoring is paused: press Resume monitoring");
  }
  const warnings: string[] = status.warnings ?? [];
  if (["reconnecting", "stopped"].includes(status.camera) || warnings.some((w) => w.includes("camera"))) {
    return v("off", "camera", "NO CAMERA", "No picture from the camera: check that it is plugged in and uncovered");
  }
  const [kind, icon, title, text] = STATE_VIEW[state] ?? STATE_VIEW.MONITORING;
  return v(kind, icon, title, text);
}

/** C2, Q4: the large "I AM OK" button is shown while the buzzer sounds and during check-in,
 * warning and alarm; otherwise the fall panel stays compact. */
export function needsOk(status: Json | null): boolean {
  if (!status) return false;
  return Boolean(status.siren || status.test) || ["CHECK_IN", "PRE_ALARM", "PERSON_LOST", "ALARM"].includes(status.state);
}

export function stateKind(state: string): Kind {
  return (STATE_VIEW[state] ?? STATE_VIEW.MONITORING)[0];
}

export const pretty = (s: string | null | undefined): string => (s ? s.replace(/_/g, " ") : "–");

export interface EventRow {
  icon: string;
  time: string;
  text: string;
  kind: Kind;
  label: string;
}

const EVENT_ICON: Record<string, string> = {
  state: "bell", alert: "siren", cancel: "hand", warning: "alert", test: "bell", task: "list",
  info: "info", start: "play", prompt: "message",
};
const EVENT_KIND: Record<string, Kind> = {
  alert: "alarm", warning: "warn", cancel: "ok", state: "info", task: "neutral", prompt: "info",
};

/** Newest first, at most n rows (all when n is null). */
export function eventRows(events: Json[], n: number | null = 8): EventRow[] {
  const rows = [...(events ?? [])].reverse().map((e): EventRow => {
    let kind: Kind = EVENT_KIND[e.kind] ?? "neutral";
    if (e.state === "ALARM") kind = "alarm";
    const text = e.state ? `${pretty(e.state)}: ${e.text ?? ""}` : (e.text ?? "");
    return { icon: EVENT_ICON[e.kind] ?? "info", time: e.time ?? "", text, kind, label: e.kind ?? "" };
  });
  return n === null ? rows : rows.slice(0, n);
}

export const HISTORY_GROUPS: [string, string[]][] = [
  ["Active (walking, standing)", ["walking", "standing", "bending", "waving"]],
  ["Sitting", ["sitting"]],
  ["At the computer", ["working_at_computer"]],
  ["On the phone", ["using_phone"]],
  ["Reading", ["reading"]],
  ["Lying down", ["lying_down", "falling"]],
];
// validated categorical palette (CVD and normal-vision separation pass); shown with a table
export const HISTORY_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"];

export interface HistoryRow {
  day: string;
  groups: number[]; // minutes per HISTORY_GROUPS entry
  monitored: number;
  activeShare: string;
  reminders: number;
  notes: number;
}

const sum = (xs: number[] = []) => xs.reduce((a, b) => a + b, 0);
const round1 = (x: number) => Math.round(x * 10) / 10;

export function historyRows(days: Json[]): HistoryRow[] {
  return (days ?? []).map((d) => {
    const secs: Record<string, number> = d.seconds ?? {};
    const seen = sum(d.seen_by_hour) / 60;
    const events: Json[] = d.events ?? [];
    return {
      day: d.date,
      groups: HISTORY_GROUPS.map(([, labels]) => round1(sum(labels.map((l) => secs[l] ?? 0)) / 60)),
      monitored: round1(seen),
      activeShare: seen ? `${Math.round((100 * sum(d.active_by_hour)) / 60 / seen)}%` : "–",
      reminders: events.filter((e) => e.kind === "prompt").length,
      notes: events.filter((e) => e.kind === "inactivity_concern" || e.kind === "less_active").length,
    };
  });
}

// ---------------------------------------------------------------------- history in words (C3)
// Built from the same rows as the table, so every number in the text is one the table shows.
// Plain observations only: no health judgement.

const GROUP_WORDS = ["active (walking, standing)", "sitting", "at the computer", "on the phone", "reading", "lying down"];

/** Minutes as the table shows them; an hour or more also in hours and minutes. */
export function minutesText(m: number): string {
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60), r = Math.round(m - 60 * h);
  return r ? `${h} h ${r} min (${m} min)` : `${h} h (${m} min)`;
}

const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

function listGroups(groups: number[]): string {
  const parts = groups
    .map((m, i) => [m, i] as const)
    .filter(([m]) => m > 0)
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .map(([m, i]) => `${GROUP_WORDS[i]} ${minutesText(m)}`);
  if (parts.length === 0) return "";
  return parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

function promptsText(reminders: number, notes: number): string {
  if (!reminders && !notes) return "No reminders or notes.";
  const r = reminders ? plural(reminders, "reminder", "reminders") : "no reminders";
  const n = notes ? plural(notes, "note", "notes") : "no notes";
  return `${r[0].toUpperCase()}${r.slice(1)} and ${n}.`;
}

export function dayText(r: HistoryRow): string {
  if (!r.monitored) return `${r.day}: not monitored.`;
  const groups = listGroups(r.groups);
  return [
    `${r.day}: monitored for ${minutesText(r.monitored)}.`,
    groups ? `Time by activity: ${groups}.` : "No activity was recorded.",
    `Active for ${r.activeShare} of the monitored time.`,
    promptsText(r.reminders, r.notes),
  ].join(" ");
}

export function periodText(rows: HistoryRow[], days: number): string {
  const seen = rows.filter((r) => r.monitored > 0);
  if (seen.length === 0) return `No monitoring was recorded in the last ${days} days.`;
  const total = round1(sum(seen.map((r) => r.monitored)));
  const groups = HISTORY_GROUPS.map((_, i) => round1(sum(seen.map((r) => r.groups[i]))));
  const top = [...seen].sort((a, b) => b.monitored - a.monitored || a.day.localeCompare(b.day))[0];
  return [
    `In the last ${days} days, ${plural(seen.length, "day was", "days were")} monitored, ${minutesText(total)} in total` +
      (seen.length > 1 ? ` (longest: ${top.day}, ${minutesText(top.monitored)}).` : "."),
    groups.some((m) => m > 0) ? `Time by activity, all days together: ${listGroups(groups)}.` : "No activity was recorded.",
    promptsText(sum(seen.map((r) => r.reminders)), sum(seen.map((r) => r.notes))),
    "These are observations from the camera, not a diagnosis.",
  ].join(" ");
}

export const ISSUE_TEXT: Record<string, string> = {
  missed: "Skipped", out_of_order: "Out of order", done_late: "Done late", repeated: "Repeated",
};

export function issueText(i: Json): string {
  return `${ISSUE_TEXT[i.type] ?? i.type}: ${i.message ?? i.step ?? ""}`;
}

/** Same rules and messages as hbu.app.settings_store.validate_timers (the API checks again). */
export function validateTimers(c: number, p: number, a: number): string | null {
  if (!(0 < c && c < p && p < a)) return "The times must increase: check-in < warning < alarm (all above 0 s).";
  if (a > 600) return "The alarm must come within 10 minutes of a fall.";
  return null;
}
