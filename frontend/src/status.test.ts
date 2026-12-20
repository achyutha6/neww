import { describe, expect, it } from "vitest";
import {
  dayText, eventRows, historyRows, HISTORY_COLOURS, HISTORY_GROUPS, issueText, minutesText, needsOk, periodText,
  validateTimers, view,
} from "./status";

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

describe("fall panel and buzzer (C2, Q4)", () => {
  const live = { running: true, camera: "ok", warnings: [] };
  it("shows the large I AM OK only while it is needed", () => {
    expect(needsOk({ ...live, state: "MONITORING" })).toBe(false);
    expect(needsOk({ ...live, state: "POSSIBLE_FALL", siren: true })).toBe(true); // the buzzer sounds
    for (const state of ["CHECK_IN", "PRE_ALARM", "PERSON_LOST", "ALARM"]) expect(needsOk({ ...live, state })).toBe(true);
    expect(needsOk({ ...live, state: "MONITORING", test: true })).toBe(true);
    expect(needsOk(null)).toBe(false);
  });
  it("says why the buzzer is still on after the person got up", () => {
    const v = view({ ...live, state: "RECOVERED", siren: true, buzzer_latched: true });
    expect([v.kind, v.title]).toEqual(["alarm", "BUZZER ON"]);
    expect(v.text).toMatch(/I AM OK/);
    expect(view({ ...live, state: "RECOVERED", siren: false }).title).toBe("MONITORING");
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

describe("history in words (C3)", () => {
  const hours = (h: number, secs: number) => [...Array(h).fill(0), secs, ...Array(23 - h).fill(0)];
  const day1 = {
    date: "2026-12-14",
    seconds: { walking: 600, sitting: 1200, using_phone: 300 },
    seen_by_hour: hours(9, 2100), active_by_hour: hours(9, 600),
    events: [{ kind: "prompt" }, { kind: "less_active" }],
  };
  const day2 = {
    date: "2026-12-15",
    seconds: { sitting: 4500, working_at_computer: 900 },
    seen_by_hour: hours(10, 5400), active_by_hour: hours(10, 0), events: [{ kind: "prompt" }, { kind: "prompt" }],
  };
  const empty = { date: "2026-12-16", seconds: {}, seen_by_hour: hours(0, 0), active_by_hour: hours(0, 0), events: [] };
  const rows = historyRows([day1, day2, empty]);

  it("describes a day with the table's numbers", () => {
    expect(dayText(rows[0])).toBe(
      "2026-12-14: monitored for 35 min. Time by activity: sitting 20 min, active (walking, standing) 10 min and " +
        "on the phone 5 min. Active for 29% of the monitored time. 1 reminder and 1 note.",
    );
    expect(dayText(rows[1])).toBe(
      "2026-12-15: monitored for 1 h 30 min (90 min). Time by activity: sitting 1 h 15 min (75 min) and " +
        "at the computer 15 min. Active for 0% of the monitored time. 2 reminders and no notes.",
    );
    expect(dayText(rows[2])).toBe("2026-12-16: not monitored.");
    // every minute value in the text is a cell of the table ("1 h 30 min" is followed by the table's "(90 min)")
    for (const r of rows.slice(0, 2)) {
      for (const n of dayText(r).matchAll(/(?<!h )\b(\d+(?:\.\d+)?) min\b/g)) {
        expect([...r.groups, r.monitored]).toContain(Number(n[1]));
      }
    }
  });

  it("sums the period over monitored days, without health judgements", () => {
    const t = periodText(rows, 7);
    expect(t).toBe(
      "In the last 7 days, 2 days were monitored, 2 h 5 min (125 min) in total (longest: 2026-12-15, 1 h 30 min (90 min)). " +
        "Time by activity, all days together: sitting 1 h 35 min (95 min), at the computer 15 min, " +
        "active (walking, standing) 10 min and on the phone 5 min. 3 reminders and 1 note. " +
        "These are observations from the camera, not a diagnosis.",
    );
    expect(t).not.toMatch(/health|risk|symptom|abnormal|decline/i);
    expect(periodText([rows[2]], 14)).toBe("No monitoring was recorded in the last 14 days.");
    expect(minutesText(12.5)).toBe("12.5 min");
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
