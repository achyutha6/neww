import { describe, expect, it } from "vitest";
import { eventRows, historyRows, HISTORY_COLOURS, HISTORY_GROUPS, issueText, validateTimers, view } from "./status";

const base = { state: "MONITORING", running: true, wanted: true, camera: "ok", warnings: [], test: false };

describe("status card", () => {
  it.each([
    [base, "ok", "MONITORING"],
    [{ ...base, state: "CHECK_IN", countdown_s: 18, next_step: "pre-alarm" }, "info", "CHECK-IN"],
    [{ ...base, state: "POSSIBLE_FALL" }, "warn", "POSSIBLE FALL"],
    [{ ...base, state: "ALARM" }, "alarm", "ALARM"],
    [{ ...base, running: false, wanted: false }, "off", "PAUSED"],
    [{ ...base, running: false, wanted: true }, "off", "NO CAMERA"],
    [{ ...base, camera: "reconnecting" }, "off", "NO CAMERA"],
    [null, "off", "NO CONNECTION"],
  ])("%o -> %s %s", (s, kind, title) => {
    const v = view(s);
    expect([v.kind, v.title]).toEqual([kind, title]);
    expect(v.icon).toBeTruthy(); // never colour alone
  });

  it("shows the countdown and lets a fall episode win over camera problems", () => {
    expect(view({ ...base, state: "PRE_ALARM", countdown_s: 12.4, next_step: "alarm" }).countdown).toBe("alarm in 12 s");
    expect(view({ ...base, state: "PERSON_LOST", camera: "reconnecting" }).title).toBe("PERSON NOT VISIBLE");
  });

  it("never promises outside help", () => {
    for (const s of ["ALARM", "PRE_ALARM", "CHECK_IN"]) {
      expect(view({ ...base, state: s }).text.toLowerCase()).not.toMatch(/alerted|call(ing)? for help|email/);
    }
  });

  it("labels a test alarm", () => {
    expect(view({ ...base, test: true }).title).toBe("TEST ALARM");
    expect(view({ ...base, state: "ALARM", test: true }).text).toContain("TEST ALARM");
  });
});

describe("event log", () => {
  const events = Array.from({ length: 12 }, (_, i) => ({ kind: "info", text: `event ${i}`, time: `10:00:${String(i).padStart(2, "0")}` }));
  it("is newest first and limited", () => {
    const rows = eventRows(events, 8);
    expect(rows).toHaveLength(8);
    expect(rows[0]).toMatchObject({ text: "event 11", time: "10:00:11" });
    expect(eventRows(events, null)).toHaveLength(12);
  });
  it("marks the alarm", () => {
    const [r] = eventRows([{ kind: "state", state: "ALARM", text: "alarm", time: "t" }]);
    expect(r.kind).toBe("alarm");
    expect(r.text.startsWith("ALARM")).toBe(true);
  });
});

describe("history rows", () => {
  it("sums minutes per group, active share, reminders and notes", () => {
    const day = {
      date: "2026-12-14",
      seconds: { walking: 600, sitting: 1200, using_phone: 300 },
      seen_by_hour: [...Array(9).fill(0), 2100, ...Array(14).fill(0)],
      active_by_hour: [...Array(9).fill(0), 600, ...Array(14).fill(0)],
      events: [{ kind: "prompt" }, { kind: "less_active" }],
    };
    const [r] = historyRows([day]);
    expect(r.groups).toEqual([10, 20, 0, 5, 0, 0]);
    expect(r.activeShare).toBe("29%");
    expect([r.reminders, r.notes]).toEqual([1, 1]);
    expect(HISTORY_COLOURS).toHaveLength(HISTORY_GROUPS.length);
  });
});

describe("helpers", () => {
  it("validates timers like the API", () => {
    expect(validateTimers(10, 30, 60)).toBeNull();
    expect(validateTimers(30, 10, 60)).toMatch(/increase/);
    expect(validateTimers(10, 30, 700)).toMatch(/10 minutes/);
  });
  it("words routine issues", () => {
    expect(issueText({ type: "missed", message: "stir" })).toBe("Skipped: stir");
  });
});
