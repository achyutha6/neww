// Saved records (requirement 11): kept video analyses and live event logs, text only, on this PC.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import { pretty, type Json } from "../status";
import { Badge, Card, Notice } from "./ui";

export function Records() {
  const [list, setList] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<Json | null>(null);
  const [day, setDay] = useState<Json | null>(null);
  const [keep, setKeep] = useState("");
  const [saved, setSaved] = useState("");
  const load = () =>
    api.get("/records").then((d) => { setList(d); setKeep(String(d.keep_days)); setErr(null); }, (e: Error) => setErr(e.message));
  useEffect(() => { load(); }, []);

  const show = (id: string) => api.get(`/records/analyses/${id}`).then(setOpen, (e: Error) => setErr(e.message));
  const showDay = (d: string) => api.get(`/records/events/${d}`).then(setDay, (e: Error) => setErr(e.message));
  const saveKeep = async () => {
    const n = Number(keep);
    if (!Number.isInteger(n) || n < 0) { setErr("Enter a whole number of days (0 = keep everything)."); return; }
    try {
      await api.post("/settings", undefined, { keep_days: n });
      setSaved(n === 0 ? "Saved: records are kept until you delete them." : `Saved: records older than ${n} days are deleted.`);
      await load();
    } catch (e) {
      setErr((e as Error).message);
    }
  };
  const analyses: Json[] = list?.analyses ?? [];
  const days: string[] = list?.event_days ?? [];

  return (
    <Card label="Saved records" icon="book" className="mt"
      right={<a className="btn" href="/records/export.csv" download><Icon name="download" />Download CSV</a>}>
      <p className="small muted" style={{ marginTop: 0 }}>
        Each video analysis and the live event log of each day, as text only (activities, observations, prompts). Never
        video or pictures, never sent anywhere. The CSV contains every kept record.
      </p>
      <div className="field" style={{ display: "flex", gap: 8, alignItems: "end", flexWrap: "wrap" }}>
        <div>
          <label htmlFor="keep">Keep records for (days, 0 = keep)</label>
          <input id="keep" type="number" min={0} max={3650} value={keep} style={{ width: 110 }}
            onChange={(e) => { setKeep(e.target.value); setSaved(""); }} />
        </div>
        <button className="btn" onClick={saveKeep}>Save</button>
        {saved && <span className="small muted">{saved}</span>}
      </div>
      {err && <Notice kind="warn">{err}</Notice>}

      <h3 className="small" style={{ margin: "16px 0 8px" }}>Video analyses ({analyses.length})</h3>
      {analyses.length === 0 ? <p className="muted small">No analysis saved yet. Analyse a video on the Photo and video page.</p> : (
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Saved</th><th>Analysis</th><th /></tr></thead>
            <tbody>
              {analyses.map((a) => (
                <tr key={a.id}>
                  <td className="small">{String(a.created).replace("T", " ")}</td>
                  <td>{a.headline} {a.synthetic && <Badge kind="neutral">SYNTHETIC</Badge>}</td>
                  <td><button className="btn" onClick={() => show(a.id)}>Show</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {open && <AnalysisRecord r={open} onClose={() => setOpen(null)} />}

      <h3 className="small" style={{ margin: "16px 0 8px" }}>Live event log ({days.length} days)</h3>
      {days.length === 0 ? <p className="muted small">No live events saved yet (only while the live camera is monitoring).</p> : (
        <div className="seg" role="group" aria-label="Day" style={{ flexWrap: "wrap" }}>
          {days.map((d) => <button key={d} aria-pressed={day?.day === d} onClick={() => showDay(d)}>{d}</button>)}
        </div>
      )}
      {day && (
        <ul className="events" style={{ marginTop: 8 }}>
          {day.events.length === 0 && <li><span className="muted small">No events that day.</span></li>}
          {day.events.map((e: Json, i: number) => (
            <li key={i} style={{ gridTemplateColumns: "90px 120px 1fr" }}>
              <span className="ev-time">{String(e.time).slice(11, 19)}</span><span className="small muted">{pretty(e.kind)}</span><span>{e.text}</span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function AnalysisRecord({ r, onClose }: { r: Json; onClose: () => void }) {
  return (
    <div className="stack" style={{ marginTop: 12, padding: 12, border: "1px solid var(--line, #e2e2e2)", borderRadius: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <strong>{r.headline}</strong>
        <button className="btn" onClick={onClose}>Close</button>
      </div>
      {r.summary && <p style={{ margin: 0, lineHeight: 1.6 }}>{r.summary}</p>}
      <div className="table-wrap">
        <table className="data">
          <thead><tr><th>Activity</th><th className="num">Start (s)</th><th className="num">End (s)</th><th className="num">Confidence</th><th>Objects</th></tr></thead>
          <tbody>
            {(r.activities ?? []).map((a: Json, i: number) => (
              <tr key={i}>
                <td>{pretty(a.label)}</td><td className="num">{a.start_s}</td><td className="num">{a.end_s}</td>
                <td className="num">{Number(a.confidence).toFixed(2)}</td><td className="small">{(a.objects ?? []).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(r.prompts ?? []).length > 0 && (
        <ul className="events">
          {r.prompts.map((p: Json, i: number) => (
            <li key={i}><span className="ev-time">{p.time_s} s</span><Badge kind="neutral">{p.category}</Badge><span>{p.text}</span></li>
          ))}
        </ul>
      )}
    </div>
  );
}
