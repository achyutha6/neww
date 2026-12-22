// Photo and video analysis: one photo (people, objects, relations), or a clip / a bundled SYNTHETIC session.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import { runJob, samplePretty } from "../jobs";
import { pretty, type Json } from "../status";
import { Badge, Card, Checklist, Metric, Notice } from "./ui";

// fixed colour per activity (validated categorical palette; idle neutral grey, unclear lighter grey)
const ACTIVITY_ORDER = ["pouring", "adding_ingredient", "stirring", "drinking", "taking_pill", "brushing_teeth",
  "picking_up_object", "placing_object"];
const ACTIVITY_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const NEUTRAL: Record<string, string> = { idle: "#b3b3b3", unclear: "#dcdcdc" };
const colourOf = (a: string) => NEUTRAL[a] ?? ACTIVITY_COLOURS[ACTIVITY_ORDER.indexOf(a)] ?? "#94a3b8";

/** Requirement 1, Q11: one photo -> people with IDs, skeleton, posture, objects, relations, description. */
function PhotoCard() {
  const [photo, setPhoto] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [out, setOut] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const analyse = async () => {
    if (!photo) return;
    const fd = new FormData();
    fd.append("file", photo);
    setBusy(true);
    setErr(null);
    try {
      setOut(await api.post("/analyze/photo", undefined, fd));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <Card label="Your photo" icon="camera">
      <div className="field">
        <label htmlFor="photo">Photo (jpg, png)</label>
        <input id="photo" type="file" accept="image/*" onChange={(e) => setPhoto(e.target.files?.[0] ?? null)} />
      </div>
      <button className="btn btn-primary" disabled={!photo || busy} onClick={analyse}><Icon name="upload" />{busy ? "Analysing..." : "Analyse photo"}</button>
      {err && <Notice kind="warn">{err}</Notice>}
      {out && (
        <div style={{ marginTop: 10 }}>
          {out.image && <img src={`data:image/jpeg;base64,${out.image}`} alt="Photo with people, skeletons and labelled objects" style={{ width: "100%", borderRadius: 8 }} />}
          <p className="small" style={{ margin: "8px 0 0" }} aria-live="polite">{out.description}</p>
          {(out.people ?? []).filter((p: Json) => p.visibility).map((p: Json) => (
            <p key={p.id} className="small muted" style={{ margin: "4px 0 0" }}>Person #{p.id}: {p.visibility}</p>
          ))}
          {(out.people ?? []).filter((p: Json) => (p.around ?? []).length).map((p: Json) => (
            <p key={`a${p.id}`} className="small" style={{ margin: "4px 0 0" }}>
              <b>Around person #{p.id}:</b> {p.around.map((o: Json) => o.where === "near" ? o.label : `${o.label} (${o.where})`).join(", ")}
            </p>
          ))}
          <p className="small muted" style={{ margin: "6px 0 0" }}>Analysed on this PC; the photo is not saved.</p>
        </div>
      )}
    </Card>
  );
}

export function Analyze() {
  const [samples, setSamples] = useState<Json[]>([]);
  const [sample, setSample] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [progress, setProgress] = useState<[number, string] | null>(null);
  const [res, setRes] = useState<{ jobId: string; data: Json } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api.get("/samples").then((s) => { setSamples(s); setSample(s[0]?.name ?? ""); }, () => setSamples([]));
  }, []);

  const run = async (start: () => Promise<Json>) => {
    setErr(null);
    setRes(null);
    try {
      setRes(await runJob(start, (p, t) => setProgress([p, t])));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setProgress(null);
    }
  };
  const upload = () => {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    run(() => api.post("/analyze/video", undefined, fd));
  };
  const runSample = () => {
    const s = samples.find((x) => x.name === sample);
    if (s) run(() => api.post("/analyze/sample", { scenario: s.scenario, variant: s.variant }));
  };

  return (
    <>
      <h1 className="page-title">Photo and video analysis</h1>
      <p className="page-sub">Analyse a photo or a recorded clip on this PC: people, objects, activities and prompts.</p>
      <div className="grid-2">
        <PhotoCard />
        <Card label="Your video" icon="upload">
          <div className="field">
            <label htmlFor="vid">Video file (mp4, avi, mov, mkv)</label>
            <input id="vid" type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </div>
          <button className="btn btn-primary" disabled={!file || !!progress} onClick={upload}><Icon name="upload" />Analyse video</button>
        </Card>
        <Card label="Sample session" icon="play" right={<Badge kind="neutral">SYNTHETIC</Badge>}>
          <p className="small muted" style={{ marginTop: 0 }}>
            Simulated scene with simulated perception (runs without models). Variants include skipped, out-of-order and
            repeated steps.
          </p>
          <div className="field">
            <label htmlFor="smp">Session</label>
            <select id="smp" value={sample} onChange={(e) => setSample(e.target.value)}>
              {samples.map((s) => <option key={s.name} value={s.name}>{samplePretty(s.name)}</option>)}
            </select>
          </div>
          <button className="btn btn-primary" disabled={!sample || !!progress} onClick={runSample}><Icon name="play" />Analyse sample</button>
        </Card>
      </div>
      {progress && (
        <Card label="Processing" icon="clock" className="mt">
          <div className="progress"><div style={{ width: `${Math.round(progress[0] * 100)}%` }} /></div>
          <p className="small muted" style={{ margin: 0 }}>{progress[1]}</p>
        </Card>
      )}
      {err && <div style={{ marginTop: 16 }}><Notice kind="warn">{err}</Notice></div>}
      {res && <Results jobId={res.jobId} data={res.data} />}
    </>
  );
}

function Results({ jobId, data }: { jobId: string; data: Json }) {
  const meta = data.meta ?? {};
  const fps = Number(meta.fps_processed) || 15;
  const events: Json[] = data.activity_events ?? [];
  const feedback: Json[] = data.feedback ?? [];
  return (
    <div className="stack" style={{ marginTop: 20 }}>
      {meta.synthetic_perception && <Notice kind="info">Perception for this run was simulated from the synthetic scene's ground truth.</Notice>}
      {data.record_id && <Notice kind="info">Saved as a text record (no video): see History, Saved records.</Notice>}
      {data.video_summary?.text && (
        <Card label="Summary" icon="message">
          <p style={{ margin: 0, lineHeight: 1.6 }}>{data.video_summary.text}</p>
          {(data.video_summary.flow ?? []).length >= 2 && (
            <p className="small" style={{ margin: "8px 0 0" }} aria-label="Activity flow">
              <b>Activity flow:</b> {data.video_summary.flow.join(" → ")}
            </p>
          )}
        </Card>
      )}
      <div className="metrics">
        <Metric label="Frames" value={meta.frames ?? 0} />
        <Metric label="Processing speed" value={data.timing?.fps ?? 0} unit="fps" />
        <Metric label="VLM calls" value={data.vlm?.calls ?? 0} />
        <Metric label="Prompts given" value={data.feedback_stats?.emitted ?? feedback.length} />
      </div>
      <Card label="Activity timeline" icon="chart">
        <Timeline events={events} fps={fps} />
      </Card>
      <div className="grid-2">
        <Card label="Routine" icon="list">
          {data.task ? <Checklist task={data.task} /> : <p className="muted small">No routine was active for this run.</p>}
          {(data.task?.issues ?? []).map((i: Json, n: number) => <Notice key={n} kind="warn">{i.message}</Notice>)}
        </Card>
        <Card label="Prompts" icon="message">
          {feedback.length === 0 ? <p className="muted small">No prompts.</p> : (
            <ul className="events">
              {feedback.map((f, i) => (
                <li key={i}><span className="ev-time">{Number(f.timestamp).toFixed(1)} s</span><Badge kind="neutral">{f.category}</Badge><span>{f.text}</span></li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <Card label="Activities" icon="activity">
        <div className="table-wrap">
          <table className="data">
            <thead><tr><th>Activity</th><th className="num">Start (s)</th><th className="num">End (s)</th><th className="num">Confidence</th><th>Evidence</th></tr></thead>
            <tbody>
              {events.map((e, i) => (
                <tr key={i}>
                  <td><span className="swatch" style={{ background: colourOf(e.activity_label), marginRight: 8 }} />{pretty(e.activity_label)}</td>
                  <td className="num">{(e.start_frame / fps).toFixed(1)}</td>
                  <td className="num">{(e.end_frame / fps).toFixed(1)}</td>
                  <td className="num">{Number(e.confidence).toFixed(2)}</td>
                  <td className="small">{(e.evidence ?? []).join("; ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <Card label="Annotated video" icon="camera">
        <video src={`/jobs/${jobId}/video`} controls style={{ width: "100%", maxWidth: 860, borderRadius: 10, background: "#0b1220" }} />
      </Card>
    </div>
  );
}

function Timeline({ events, fps }: { events: Json[]; fps: number }) {
  if (events.length === 0) return <p className="muted small">No activities recognised.</p>;
  const end = Math.max(...events.map((e) => e.end_frame)) / fps;
  const W = 1000, H = 64, pad = 30;
  const x = (t: number) => pad + ((W - 2 * pad) * t) / end;
  const labels = [...new Set(events.map((e) => e.activity_label as string))];
  const ticks = Array.from({ length: 6 }, (_, i) => (end * i) / 5);
  return (
    <>
      <svg className="chart" viewBox={`0 0 ${W} ${H + 24}`} width="100%" role="img" aria-label="Recognised activities over time">
        {events.map((e, i) => {
          const x0 = x(e.start_frame / fps), x1 = x(e.end_frame / fps);
          return (
            <rect key={i} className="tip-target" x={x0} y={8} width={Math.max(1, x1 - x0 - 2)} height={H - 16} rx={4}
              fill={colourOf(e.activity_label)}>
              <title>{`${pretty(e.activity_label)}: ${(e.start_frame / fps).toFixed(1)}–${(e.end_frame / fps).toFixed(1)} s`}</title>
            </rect>
          );
        })}
        <line x1={pad} x2={W - pad} y1={H} y2={H} stroke="#cbd5e1" />
        {ticks.map((t) => <text key={t} x={x(t)} y={H + 16} textAnchor="middle">{t.toFixed(0)} s</text>)}
      </svg>
      <div className="legend">
        {labels.map((l) => <span key={l}><i className="swatch" style={{ background: colourOf(l) }} />{pretty(l)}</span>)}
      </div>
    </>
  );
}
