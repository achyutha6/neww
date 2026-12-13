// Setup wizard: camera (with a whole-body check), sound, person and timers, system check and finish.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import { validateTimers, type Json } from "../status";
import { Badge, Card, Notice } from "./ui";
import { CheckResult } from "./SystemCheck";

const STEPS = ["Camera", "Sound", "Person and timers", "Check and start"];

export function Setup({ settings, onSaved, onDone }: { settings: Json | null; onSaved: () => Promise<unknown>; onDone: () => void }) {
  const [step, setStep] = useState(0);
  const next = () => setStep((s) => Math.min(STEPS.length - 1, s + 1));
  return (
    <>
      <h1 className="page-title">Setup</h1>
      <p className="page-sub">Four short steps. Settings stay on this PC; you can come back to any step later.</p>
      <div className="stepper" role="list" aria-label="Setup steps">
        {STEPS.map((label, i) => (
          <button key={label} role="listitem" aria-current={step === i ? "step" : undefined} className={i < step ? "done" : ""} onClick={() => setStep(i)}>
            <span className="num">{i < step ? "✓" : i + 1}</span>{label}
          </button>
        ))}
      </div>
      {!settings ? <Notice kind="warn">The HBU service is not reachable.</Notice> : (
        <>
          {step === 0 && <CameraStep settings={settings} onSaved={onSaved} next={next} />}
          {step === 1 && <SoundStep next={next} />}
          {step === 2 && <PersonStep settings={settings} onSaved={onSaved} next={next} />}
          {step === 3 && <FinishStep settings={settings} onSaved={onSaved} onDone={onDone} />}
        </>
      )}
    </>
  );
}

function CameraStep({ settings, onSaved, next }: { settings: Json; onSaved: () => Promise<unknown>; next: () => void }) {
  const [cams, setCams] = useState<number[] | null>(null);
  const [idx, setIdx] = useState<number>(settings.camera_index ?? 0);
  const [prev, setPrev] = useState<Json | null>(null);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const wrap = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setErr(null);
    try { await fn(); } catch (e) { setErr((e as Error).message); } finally { setBusy(""); }
  };
  const find = () => wrap("find", async () => { const r = await api.get("/setup/cameras"); setCams(r.cameras); if (r.cameras.length) setIdx(r.cameras.includes(idx) ? idx : r.cameras[0]); });
  const preview = () => wrap("preview", async () => setPrev(await api.get("/setup/preview", { index: idx })));
  const use = () => wrap("use", async () => {
    await api.post("/settings", undefined, { camera_index: idx });
    await api.post("/setup/release");
    if (settings.setup_done) await api.post("/setup/reload", { start: "true" });
    await onSaved();
    next();
  });
  useEffect(() => () => { api.post("/setup/release").catch(() => undefined); }, []);
  return (
    <Card label="Step 1 · Camera" icon="camera">
      <p className="muted" style={{ marginTop: 0 }}>
        Place the camera high, covering the room, with the whole body visible where the person usually is. Finding
        cameras pauses monitoring for a moment.
      </p>
      <div className="row">
        <button className="btn" onClick={find} disabled={!!busy}><Icon name="camera" />{busy === "find" ? "Searching…" : "Find cameras"}</button>
        {cams && (cams.length ? (
          <select className="btn" value={idx} onChange={(e) => setIdx(Number(e.target.value))} aria-label="Camera">
            {cams.map((c) => <option key={c} value={c}>Camera {c}</option>)}
          </select>
        ) : <Badge kind="warn" icon="alert">No camera found</Badge>)}
        <button className="btn" onClick={preview} disabled={!!busy}><Icon name="eye" />{busy === "preview" ? "Checking…" : "Show preview"}</button>
      </div>
      {cams && cams.length === 0 && (
        <Notice kind="warn">No camera found. Plug in the webcam, close other apps using it (another HBU window, Teams, Zoom, the Camera app), and check Windows Settings › Privacy › Camera.</Notice>
      )}
      {err && <Notice kind="warn">{err}</Notice>}
      {prev && (
        <div style={{ marginTop: 14 }}>
          {prev.image && <img className="preview" src={`data:image/jpeg;base64,${prev.image}`} alt="Camera preview with detected skeleton" />}
          <div className="row" style={{ marginTop: 10 }}>
            {prev.whole_body ? <Badge kind="ok" icon="check">Whole body visible</Badge>
              : <Badge kind="warn" icon="alert">{prev.people ? `Not fully visible: ${(prev.missing ?? []).join(", ")}` : "No person in view"}</Badge>}
            {prev.quality && <Badge kind="warn" icon="alert">{prev.quality}</Badge>}
          </div>
          <p className="small muted">Stand where you usually are and check again; lie down in view only if you can do so safely.</p>
        </div>
      )}
      <div className="row" style={{ marginTop: 14 }}>
        <button className="btn btn-primary" onClick={use} disabled={!!busy}><Icon name="check" />Use camera {idx}</button>
        <button className="btn" onClick={next}>Skip</button>
      </div>
    </Card>
  );
}

function SoundStep({ next }: { next: () => void }) {
  const [busy, setBusy] = useState(false);
  const [res, setRes] = useState<Json | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const play = async () => {
    setBusy(true); setErr(null);
    try { setRes(await api.post("/setup/test-sound")); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const audio = res?.audio ?? {};
  return (
    <Card label="Step 2 · Sound" icon="volume">
      <p className="muted" style={{ marginTop: 0 }}>The alarm is a siren and a voice on this PC: it must be clearly audible where help is.</p>
      <button className="btn" onClick={play} disabled={busy}><Icon name="volume" />{busy ? "Playing…" : "Play test sound"}</button>
      {res && (audio.muted ? <Notice kind="warn">The speakers are muted: unmute them and play again.</Notice>
        : audio.volume !== undefined && audio.volume < 0.5 ? <Notice kind="warn">The volume is low ({Math.round(audio.volume * 100)}%): turn it up.</Notice>
        : <Notice kind="ok">Did you hear a siren and then a voice? If not, check the speakers.</Notice>)}
      {err && <Notice kind="warn">{err}</Notice>}
      <div className="row" style={{ marginTop: 14 }}><button className="btn btn-primary" onClick={next}>Next</button></div>
    </Card>
  );
}

function PersonStep({ settings, onSaved, next }: { settings: Json; onSaved: () => Promise<unknown>; next: () => void }) {
  const [f, setF] = useState({
    person_name: settings.person_name, camera_name: settings.camera_name,
    check_in_s: settings.check_in_s, pre_alarm_s: settings.pre_alarm_s, alarm_s: settings.alarm_s,
  });
  const [err, setErr] = useState<string | null>(null);
  const timerErr = validateTimers(Number(f.check_in_s), Number(f.pre_alarm_s), Number(f.alarm_s));
  const save = async () => {
    setErr(null);
    try {
      await api.post("/settings", undefined, { ...f, check_in_s: Number(f.check_in_s), pre_alarm_s: Number(f.pre_alarm_s), alarm_s: Number(f.alarm_s) });
      await onSaved();
      next();
    } catch (e) { setErr((e as Error).message); }
  };
  const num = (k: "check_in_s" | "pre_alarm_s" | "alarm_s", label: string) => (
    <div className="field">
      <label htmlFor={k}>{label}</label>
      <input id={k} type="number" min={1} max={600} value={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.value })} />
    </div>
  );
  return (
    <Card label="Step 3 · Person and timers" icon="user">
      <div className="grid-2">
        <div className="field"><label htmlFor="pn">Person's name (used in the alert log)</label>
          <input id="pn" value={f.person_name} onChange={(e) => setF({ ...f, person_name: e.target.value })} /></div>
        <div className="field"><label htmlFor="rn">Room / camera name</label>
          <input id="rn" value={f.camera_name} onChange={(e) => setF({ ...f, camera_name: e.target.value })} /></div>
      </div>
      <div className="grid-3">
        {num("check_in_s", "Check-in after (s)")}
        {num("pre_alarm_s", "Warning after (s)")}
        {num("alarm_s", "Alarm after (s)")}
      </div>
      <p className="small muted" style={{ marginTop: 0 }}>Measured from the fall. Defaults 10 / 30 / 60 s. An observed possible injury sign halves them.</p>
      {timerErr && <Notice kind="warn">{timerErr}</Notice>}
      {err && <Notice kind="warn">{err}</Notice>}
      <div className="row" style={{ marginTop: 14 }}><button className="btn btn-primary" disabled={!!timerErr} onClick={save}><Icon name="check" />Save and next</button></div>
    </Card>
  );
}

function FinishStep({ settings, onSaved, onDone }: { settings: Json; onSaved: () => Promise<unknown>; onDone: () => void }) {
  const [check, setCheck] = useState<Json | null>(null);
  const [busy, setBusy] = useState("");
  const [auto, setAuto] = useState<boolean>(settings.autostart);
  const [err, setErr] = useState<string | null>(null);
  const runCheck = async () => {
    setBusy("check"); setErr(null);
    try { setCheck(await api.post("/setup/system-check", { index: settings.camera_index })); } catch (e) { setErr((e as Error).message); } finally { setBusy(""); }
  };
  const finish = async () => {
    setBusy("finish"); setErr(null);
    try { await api.post("/setup/finish", undefined, { autostart: auto }); await onSaved(); onDone(); } catch (e) { setErr((e as Error).message); } finally { setBusy(""); }
  };
  return (
    <Card label="Step 4 · Check and start" icon="stethoscope">
      <p className="muted" style={{ marginTop: 0 }}>Measures the speed of this PC with your camera and picks a safe setting; checks light, sound, sleep and camera privacy (about 30 s).</p>
      <button className="btn" onClick={runCheck} disabled={!!busy}><Icon name="stethoscope" />{busy === "check" ? "Checking…" : "Run system check"}</button>
      {check && <div style={{ marginTop: 12 }}><CheckResult r={check} /></div>}
      <label className="check" style={{ marginTop: 16 }}>
        <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
        Start HBU automatically when I log in to Windows
      </label>
      {err && <Notice kind="warn">{err}</Notice>}
      <div className="row" style={{ marginTop: 16 }}>
        <button className="btn btn-primary" onClick={finish} disabled={!!busy}><Icon name="play" />{busy === "finish" ? "Starting…" : "Finish and start monitoring"}</button>
      </div>
    </Card>
  );
}
