// Routines: start a daily-living routine on the live camera, follow it, or try it on a sample video.
import { useEffect, useState } from "react";
import { api, usePoll } from "../api";
import { Icon } from "../icons";
import { runJob, samplePretty } from "../jobs";
import { issueText, type Json } from "../status";
import { Badge, Card, Checklist, Notice } from "./ui";

const ORDER = ["make_tea", "brush_teeth", "take_medicine_reminder"];

export function Tasks() {
  const [routines, setRoutines] = useState<Record<string, Json>>({});
  const [samples, setSamples] = useState<Json[]>([]);
  const [choice, setChoice] = useState<string>("make_tea");
  const [err, setErr] = useState<string | null>(null);
  const { data: status } = usePoll("/task/status", 1000);
  useEffect(() => {
    api.get("/task/routines").then(setRoutines, (e: Error) => setErr(e.message));
    api.get("/samples").then(setSamples, () => setSamples([]));
  }, []);
  const ids = [...ORDER.filter((r) => r in routines), ...Object.keys(routines).filter((r) => !ORDER.includes(r))];
  const running = Boolean(status?.running);
  const run = (p: Promise<unknown>) => p.catch((e: Error) => setErr(e.message));

  return (
    <>
      <h1 className="page-title">Routines</h1>
      <p className="page-sub">Step-by-step guidance for daily-living routines on the live camera. Guidance pauses during any fall check.</p>
      {err && <Notice kind="warn">{err}</Notice>}
      <div className="grid-2">
        <div className="stack">
          <Card label="Choose a routine" icon="list">
            <div className="stack" style={{ gap: 10 }}>
              {ids.map((id) => (
                <label key={id} className="tag" style={{ cursor: "pointer", borderColor: choice === id ? "var(--accent)" : undefined }}>
                  <input type="radio" name="routine" checked={choice === id} onChange={() => setChoice(id)} />
                  <div>
                    <div style={{ fontWeight: 700 }}>{routines[id].title}</div>
                    <div className="small muted">
                      {(routines[id].steps ?? []).map((s: Json) => s.title + (s.optional ? " (optional)" : "")).join(" → ")}
                    </div>
                  </div>
                </label>
              ))}
            </div>
            <div className="row" style={{ marginTop: 14 }}>
              <button className="btn btn-primary" style={{ flex: 1 }} onClick={() => run(api.post("/task/start", { routine: choice }))}>
                <Icon name="play" />Start on the live camera
              </button>
              <button className="btn" style={{ flex: 1 }} disabled={!running} onClick={() => run(api.post("/task/stop"))}>
                <Icon name="stop" />Stop
              </button>
            </div>
          </Card>
          <SampleRunner routine={choice} samples={samples.filter((s) => s.routine === choice)} />
        </div>
        <Progress status={status} />
      </div>
    </>
  );
}

function Progress({ status }: { status: Json | null }) {
  if (!status?.running) {
    return (
      <Card label="Live progress" icon="activity">
        <p className="muted" style={{ margin: 0 }}>No routine is running on the live camera.</p>
      </Card>
    );
  }
  return (
    <Card label="Live progress" icon="activity" right={<Badge kind="info" icon="gauge">{status.fps ?? 0} fps</Badge>}>
      <Checklist task={status.task} />
      {status.next_instruction && !status.finished && (
        <div className="caption"><Icon name="message" size={20} />{status.next_instruction}</div>
      )}
      {status.paused && <Notice kind="info">{status.pause_reason || "Paused while the fall check is running."}</Notice>}
      {(status.issues ?? []).map((i: Json, n: number) => <Notice key={n} kind="warn">{issueText(i)}</Notice>)}
      {(status.messages ?? []).length > 0 && (
        <>
          <div className="card-label" style={{ marginTop: 16 }}>Guidance (newest first)</div>
          <ul className="events">
            {[...status.messages].reverse().map((m: Json, i: number) => (
              <li key={i}><span className="ev-time">{Number(m.t).toFixed(1)} s</span><Badge kind="neutral">{m.category}</Badge><span>{m.text}</span></li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}

function SampleRunner({ routine, samples }: { routine: string; samples: Json[] }) {
  const [sample, setSample] = useState<string>("");
  const [progress, setProgress] = useState<[number, string] | null>(null);
  const [result, setResult] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setSample(samples[0]?.name ?? "");
    setResult(null);
  }, [routine, samples.length]);
  const go = async () => {
    const s = samples.find((x) => x.name === sample);
    if (!s) return;
    setErr(null);
    setResult(null);
    try {
      const r = await runJob(
        () => api.post("/analyze/sample", { scenario: s.scenario, variant: s.variant, task: routine }),
        (p, t) => setProgress([p, t]),
      );
      setResult(r.data);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setProgress(null);
    }
  };
  return (
    <Card label="Try it on a sample video" icon="play" right={<Badge kind="neutral">SYNTHETIC</Badge>}>
      <p className="small muted" style={{ marginTop: 0 }}>A simulated scene with simulated perception: no camera needed.</p>
      {samples.length === 0 ? <p className="muted small">No sample for this routine.</p> : (
        <div className="row">
          <select className="btn" style={{ flex: 1 }} value={sample} onChange={(e) => setSample(e.target.value)} aria-label="Sample">
            {samples.map((s) => <option key={s.name} value={s.name}>{samplePretty(s.name)}</option>)}
          </select>
          <button className="btn btn-primary" onClick={go} disabled={!!progress}><Icon name="play" />Run</button>
        </div>
      )}
      {progress && <><div className="progress"><div style={{ width: `${Math.round(progress[0] * 100)}%` }} /></div><p className="small muted">{progress[1]}</p></>}
      {err && <Notice kind="warn">{err}</Notice>}
      {result && (
        <div style={{ marginTop: 14 }}>
          <Checklist task={result.task} />
          {(result.task?.issues ?? []).map((i: Json, n: number) => <Notice key={n} kind="warn">{i.message}</Notice>)}
          {(result.feedback ?? []).length > 0 && (
            <>
              <div className="card-label" style={{ marginTop: 16 }}>What the assistant said</div>
              <ul className="events">
                {result.feedback.map((f: Json, i: number) => (
                  <li key={i}><span className="ev-time">{Number(f.timestamp).toFixed(1)} s</span><Badge kind="neutral">{f.category}</Badge><span>{f.text}</span></li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </Card>
  );
}
