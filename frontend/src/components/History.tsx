// History: in words, minutes per activity per day (stacked bars + table), reminders and notes, saved records.
import { useEffect, useState } from "react";
import { api } from "../api";
import { dayText, HISTORY_COLOURS, HISTORY_GROUPS, historyRows, periodText, pretty, type HistoryRow, type Json } from "../status";
import { Records } from "./Records";
import { Card, Notice } from "./ui";

export function History() {
  const [days, setDays] = useState(7);
  const [data, setData] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.get("/behaviour/history", { days }).then((d) => { setData(d); setErr(null); }, (e: Error) => setErr(e.message));
  }, [days]);
  const rows = historyRows(data?.days ?? []);
  const any = rows.some((r) => r.monitored > 0);
  const events: Json[] = (data?.days ?? []).flatMap((d: Json) => (d.events ?? []).map((e: Json) => ({ day: d.date, ...e })));

  return (
    <>
      <h1 className="page-title">Activity history</h1>
      <p className="page-sub">Minutes per activity per day. Labels and durations only, never pictures. Use it to notice changes, not as a diagnosis.</p>
      <div className="seg" role="group" aria-label="Period" style={{ marginBottom: 16 }}>
        {[7, 14, 30].map((d) => <button key={d} aria-pressed={days === d} onClick={() => setDays(d)}>{d} days</button>)}
      </div>
      {err && <Notice kind="warn">{err}</Notice>}
      {data && !data.saved && <Notice kind="info">Records are saved while the live camera is monitoring (not for sample videos or tests).</Notice>}
      {data && !any ? (
        <Card><p className="muted" style={{ margin: 0 }}>No activity recorded yet.</p></Card>
      ) : data && (
        <div className="stack">
          <Card label="In words" icon="message">
            <p style={{ marginTop: 0, lineHeight: 1.6 }}>{periodText(rows, days)}</p>
            {rows.map((r) => <p key={r.day} className="small" style={{ margin: "6px 0 0", lineHeight: 1.6 }}>{dayText(r)}</p>)}
          </Card>
          <Card label="Minutes per activity" icon="chart"><StackedBars rows={rows} /></Card>
          <Card label="By day" icon="list">
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Day</th>
                    {HISTORY_GROUPS.map(([g]) => <th key={g} className="num">{g}</th>)}
                    <th className="num">Monitored (min)</th><th className="num">Active share</th>
                    <th className="num">Reminders</th><th className="num">Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.day}>
                      <td>{r.day}</td>
                      {r.groups.map((m, i) => <td key={i} className="num">{m}</td>)}
                      <td className="num">{r.monitored}</td><td className="num">{r.activeShare}</td>
                      <td className="num">{r.reminders}</td><td className="num">{r.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          {events.length > 0 && (
            <Card label={`Reminders and notes (${events.length})`} icon="message">
              <ul className="events">
                {[...events].reverse().map((e, i) => (
                  <li key={i} style={{ gridTemplateColumns: "170px 140px 1fr" }}>
                    <span className="ev-time">{e.day} {e.time}</span><span className="small muted">{pretty(e.kind)}</span><span>{e.text}</span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      )}
      <Records />
    </>
  );
}

function StackedBars({ rows }: { rows: HistoryRow[] }) {
  const W = 1000, H = 280, left = 48, bottom = 34, top = 10;
  const totals = rows.map((r) => r.groups.reduce((a, b) => a + b, 0));
  const max = Math.max(60, ...totals);
  const step = max > 600 ? 120 : max > 240 ? 60 : 30;
  const yMax = Math.ceil(max / step) * step;
  const y = (m: number) => top + (H - top - bottom) * (1 - m / yMax);
  const band = (W - left - 10) / Math.max(1, rows.length);
  const bw = Math.min(64, band * 0.6);
  return (
    <>
      <div className="legend">
        {HISTORY_GROUPS.map(([g], i) => <span key={g}><i className="swatch" style={{ background: HISTORY_COLOURS[i] }} />{g}</span>)}
      </div>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Minutes per activity per day">
        {Array.from({ length: yMax / step + 1 }, (_, i) => i * step).map((m) => (
          <g key={m}>
            <line x1={left} x2={W - 10} y1={y(m)} y2={y(m)} stroke="#eef2f7" />
            <text x={left - 8} y={y(m) + 4} textAnchor="end">{m}</text>
          </g>
        ))}
        {rows.map((r, d) => {
          let acc = 0;
          const cx = left + band * d + band / 2;
          return (
            <g key={r.day}>
              {r.groups.map((m, i) => {
                if (m <= 0) return null;
                const y0 = y(acc), y1 = y(acc + m);
                acc += m;
                return (
                  <rect key={i} className="tip-target" x={cx - bw / 2} y={y1} width={bw} height={Math.max(0, y0 - y1 - 2)} rx={3} fill={HISTORY_COLOURS[i]}>
                    <title>{`${r.day} · ${HISTORY_GROUPS[i][0]}: ${m} min`}</title>
                  </rect>
                );
              })}
              <text x={cx} y={H - bottom + 18} textAnchor="middle">{r.day.slice(5)}</text>
            </g>
          );
        })}
      </svg>
    </>
  );
}
