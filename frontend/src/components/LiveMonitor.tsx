// Live monitor: camera, fall-monitor status and actions, current observation, live analysis, behaviour, events.
import { useEffect, useState } from "react";
import { api, usePoll } from "../api";
import { Icon } from "../icons";
import { eventRows, needsOk, pretty, view, type Json } from "../status";
import { Badge, Card, Hero, Metric, Notice, Pill } from "./ui";

export function LiveMonitor({ settings, onSetup }: { settings: Json | null; onSetup: () => void }) {
  const { data: s, error } = usePoll("/live/status", 1000);
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const v = view(s);

  const act = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label);
    setMsg(null);
    try {
      await fn();
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy("");
    }
  };
  const cancel = () => act("ok", () => api.post("/live/cancel", { source: "dashboard button" }));

  useEffect(() => {
    // Space = I am OK (not while typing in a field)
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(t.tagName)) {
        e.preventDefault();
        cancel();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const task = s?.task ?? {}; // the live analysis lane (no routine, C1)
  const urgent = needsOk(s); // buzzer, check-in, warning or alarm: large I AM OK; otherwise a compact panel
  // the live analysis description when it runs, else the light description (activity and objects in view)
  let caption: string | null = (task.running && task.description) || s?.description || null;
  if (task.paused) caption = task.pause_reason || "Live analysis paused.";
  // e.g. "Live analysis paused: keeping the fall monitor fast" (the fall lane always comes first)

  return (
    <>
      {settings && !settings.setup_done && (
        <div className="banner k-info">
          <Icon name="info" />Finish Setup first: monitoring starts when setup is done.
          <button className="link-btn" onClick={onSetup}>Open Setup</button>
        </div>
      )}
      {error && <div className="banner k-warn"><Icon name="plug" />{error}</div>}
      <div className="grid-live">
        <div className="stack">
          <Card label="Live camera" icon="camera" right={<span className="muted small">Not recorded</span>}>
            <div className="camera">
              {s?.running ? (
                <img src="/live/stream" alt="Live camera with skeleton and labels (not recorded)" />
              ) : (
                <div className="camera-empty"><Icon name="camera" size={34} />{s ? "Camera not running" : "Not connected"}</div>
              )}
            </div>
            <ObservationRow s={s} />
            {s?.camera === "reconnecting" && s?.camera_error && (
              <p className="small muted" style={{ margin: "6px 0 0" }}>Camera check: {s.camera_error}. Close other apps that use the camera, check the camera switch or privacy shutter.</p>
            )}
            {s?.running && s?.behaviour?.scan?.paused && (
              <p className="small muted" style={{ margin: "6px 0 0" }}>Object boxes paused: keeping the fall monitor fast.</p>
            )}
            {s?.behaviour?.open_vocab_scan?.error && (
              <p className="small muted" style={{ margin: "6px 0 0" }}>Extra objects (keys, wallet, pan): {s.behaviour.open_vocab_scan.error}. See Help, Limitations.</p>
            )}
            {caption && <div className="caption" aria-live="polite"><Icon name="message" size={20} />{caption}</div>}
            <div className="health">
              <Pill kind={s?.camera === "ok" ? "ok" : s?.camera === "reconnecting" ? "warn" : "off"} icon="camera">
                Camera: {s?.camera ?? "not connected"}{s?.camera === "ok" && s?.camera_backend ? ` (${String(s.camera_backend).toUpperCase()})` : ""}
              </Pill>
              <Pill kind={(s?.fps?.processed ?? 0) >= 4 ? "ok" : "warn"} icon="gauge">
                Speed: {s?.fps?.processed ?? 0} fps
              </Pill>
              {s?.time_scale && s.time_scale !== 1 && <Pill kind="warn" icon="clock">Test clock ×{s.time_scale}</Pill>}
            </div>
          </Card>
          <EventLog events={s?.events ?? []} />
        </div>

        <div className="stack">
          <Hero v={v} compact={!urgent} />
          {urgent && (
            <button className="btn btn-danger btn-ok-big" onClick={cancel} disabled={busy === "ok"}>
              I AM OK <span className="kbd">Space</span>
            </button>
          )}
          {s?.siren && <p className="small" style={{ margin: 0 }}><Icon name="siren" size={16} /> The buzzer sounds until I AM OK is pressed (or both arms are raised for 2 s).</p>}
          <div className="row">
            {!urgent && (
              <button className="btn btn-danger btn-ok" onClick={cancel} disabled={busy === "ok"}>
                <Icon name="hand" size={20} />I am OK <span className="kbd">Space</span>
              </button>
            )}
            <button className="btn" style={{ flex: 1 }} onClick={() => act("test", () => api.post("/live/test-alarm"))} disabled={busy === "test"}>
              <Icon name="bell" />Test alarm
            </button>
          </div>
          {s && !s.running && (
            <button className="btn btn-primary btn-block" onClick={() => act("resume", () => api.post("/setup/reload", { start: "true" }))}>
              <Icon name="play" />Resume monitoring
            </button>
          )}
          {msg && <Notice kind="warn">{msg}</Notice>}
          <AnalysisCard task={task} />
          <BehaviourCard b={s?.behaviour} />
          {s?.running && <FinderCard f={s?.finder} />}
        </div>
      </div>
    </>
  );
}

/** One compact row under the camera: body, activity, hands, and any observed injury sign. */
function ObservationRow({ s }: { s: Json | null }) {
  const person = s?.persons?.[0] ?? {};
  const activity = person.activity && person.activity !== person.action ? person.activity : null;
  const indicators: string[] = (s?.persons ?? []).flatMap((p: Json) => p.indicators ?? []);
  return (
    <div className="health" aria-label="Current observation">
      <Pill kind="neutral" icon="user">Body: {pretty(person.action)}</Pill>
      {person.visibility && <Pill kind="neutral" icon="eye">{person.visibility}</Pill>}
      {(s?.around ?? []).length > 0
        ? (s?.around ?? []).slice(0, 6).map((o: Json) => (  // objects around the person, nearest first
          <Pill key={o.label} kind="info" icon="pin">{o.label}{o.where !== "near" ? ` · ${o.where}` : ""}</Pill>
        ))
        : (s?.relations ?? []).slice(0, 4).map((r: Json) => (
          <Pill key={r.text} kind="info" icon="pin">{r.text}</Pill>
        ))}
      {(s?.possibly ?? []).length > 0 && (  // seen in only one recent scan: not clear yet
        <Pill kind="neutral" icon="eye">Possibly: {(s?.possibly ?? []).slice(0, 4).join(", ")}?</Pill>
      )}
      {activity && <Pill kind="info" icon="laptop">Activity: {pretty(activity)}</Pill>}
      {s?.task?.hand_object && <Pill kind="info" icon="hand">Hands: {s.task.hand_object}</Pill>}
      {(s?.hands ?? []).map((h: Json) => (  // from the pose key points: position, movement, held object
        <Pill key={h.side} kind="neutral" icon="hand">
          {h.side === "left" ? "Left" : "Right"} hand: {h.position}{h.moving ? ", moving" : ""}{h.holding ? `, holding ${h.holding}` : ""}
        </Pill>
      ))}
      {indicators.map((i) => <Badge key={i} kind="warn" icon="heart">Possible injury sign: {i}</Badge>)}
    </div>
  );
}

/** C1, Q12: continuous live analysis, no routine to choose. */
function AnalysisCard({ task }: { task: Json }) {
  const objects: string[] = task.objects ?? [];
  const right = !task.running ? <Badge kind="neutral">Off</Badge>
    : task.paused ? <Badge kind="warn" icon="pause">Paused</Badge> : <Badge kind="info" icon="activity">Running</Badge>;
  return (
    <Card label="Live analysis" icon="eye" right={right}>
      {!task.running ? (
        <p className="small muted" style={{ margin: 0 }}>Off: on this computer it would slow the fall monitor. It can be switched on in configs/safety.yaml (tasks.analysis).</p>
      ) : (
        <>
          <div className="metrics">
            <Metric label="Activity" value={task.activity ? pretty(task.activity) : "–"} />
            <Metric label="Hands" value={task.hand_object ?? "–"} />
            <Metric label="Analysis speed" value={task.fps ?? 0} unit="fps" />
          </div>
          <p className="small" style={{ margin: "10px 0 0" }}>
            <b>Objects in view:</b> {objects.length ? objects.join(", ") : "none seen yet"}
          </p>
          {task.pause_reason && <p className="small muted" style={{ margin: "6px 0 0" }}>{task.pause_reason}</p>}
          {task.slow_warning && <p className="small muted" style={{ margin: "6px 0 0" }}>{task.slow_warning}</p>}
        </>
      )}
    </Card>
  );
}

/** Addition B, N3: "Where are my keys?" buttons; a location only from recent relations, else "I can't find". */
function FinderCard({ f }: { f: Json }) {
  const [answer, setAnswer] = useState<string>("");
  if (!f?.enabled) return null;
  const ask = async (name: string) => {
    try {
      const r = await api.post(`/live/where/${encodeURIComponent(name)}`);
      setAnswer(r.text);
    } catch (e) {
      setAnswer((e as Error).message);
    }
  };
  const last = (f.messages ?? []).slice(-1)[0];
  return (
    <Card label="Find my things" icon="pin" right={f.searching ? <Badge kind="info" icon="eye">Searching</Badge> : null}>
      <div className="health">
        {(f.objects ?? []).map((name: string) => (
          <button key={name} className="btn" onClick={() => ask(name)}>Where {name.endsWith("s") ? "are" : "is"} my {name}?</button>
        ))}
      </div>
      {(answer || last) && <p className="small" style={{ margin: "8px 0 0" }} aria-live="polite">{answer || last.text}</p>}
      <p className="small muted" style={{ margin: "6px 0 0" }}>
        Phone and keys work; a wallet is not in the detectors' lists yet. Answers are {f.output === "both" ? "spoken and shown" : f.output === "speech" ? "spoken" : "shown"}.
      </p>
    </Card>
  );
}

function BehaviourCard({ b }: { b: Json }) {
  if (!b?.enabled) return null;
  const today = b.today ?? {};
  const prompt = (b.prompts ?? []).slice(-1)[0];
  return (
    <Card label="Behaviour" icon="activity" right={b.quiet_hours ? <Badge kind="neutral" icon="moon">Quiet hours</Badge> : null}>
      <div className="metrics">
        <Metric label="Sitting" value={Math.round(b.sitting_min ?? 0)} unit="min" />
        <Metric label="Computer" value={Math.round(b.working_min ?? 0)} unit="min" />
        <Metric label="Phone" value={Math.round(b.phone_min ?? 0)} unit="min" />
        <Metric label="Still" value={Math.round(b.still_min ?? 0)} unit="min" />
      </div>
      <p className="small muted" style={{ marginBottom: 0 }}>Today: active {Math.round(today.active_min ?? 0)} of {Math.round(today.monitored_min ?? 0)} monitored minutes</p>
      {prompt && <Notice kind="info" icon="message"><b>{prompt.time}</b> {prompt.text}</Notice>}
      {(b.notes ?? []).slice(-2).map((n: Json, i: number) => <Notice key={i} kind="warn"><b>{n.time}</b> {n.text}</Notice>)}
    </Card>
  );
}

function EventLog({ events }: { events: Json[] }) {
  const [all, setAll] = useState(false);
  const rows = eventRows(events, all ? null : 8);
  return (
    <Card label="Event log" icon="clock" right={events.length > 8 ? (
      <button className="link-btn" onClick={() => setAll(!all)}>{all ? "Show latest" : `Show all ${events.length}`}</button>
    ) : null}>
      {rows.length === 0 ? <p className="muted small" style={{ margin: 0 }}>No events yet.</p> : (
        <ul className="events">
          {rows.map((r, i) => (
            <li key={i}>
              <span className="ev-time">{r.time}</span>
              <Badge kind={r.kind} icon={r.icon}>{r.label}</Badge>
              <span>{r.text}</span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
