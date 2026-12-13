// System check: camera speed, light, sound, sleep and camera-privacy settings.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import type { Json } from "../status";
import { Card, Notice } from "./ui";

export function CheckResult({ r }: { r: Json | null }) {
  if (!r || !r.time) return <p className="muted small" style={{ margin: 0 }}>No check has been run yet.</p>;
  const rec = r.camera?.recommended;
  return (
    <div className="stack" style={{ gap: 8 }}>
      {(r.warnings ?? []).map((w: string, i: number) => <Notice key={i} kind="warn">{w}</Notice>)}
      {rec && (
        <Notice kind="info" icon="gauge">
          Camera {r.camera?.resolution}: pose model {rec.measured_fps} fps → input {rec.pose_imgsz} px, processing up to{" "}
          {rec.max_process_fps} frames/s{r.applied ? " (saved)" : ""}.
        </Notice>
      )}
      {(r.warnings ?? []).length === 0 && <Notice kind="ok">No problems found.</Notice>}
      <p className="small muted" style={{ margin: 0 }}>Checked {String(r.time).replace("T", " ").slice(0, 19)}</p>
    </div>
  );
}

export function SystemCheck({ settings }: { settings: Json | null }) {
  const [r, setR] = useState<Json | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.get("/setup/system-check").then(setR, () => setR(null)); }, []);
  const run = async () => {
    setBusy(true); setErr(null);
    try { setR(await api.post("/setup/system-check", { index: settings?.camera_index ?? 0 })); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  return (
    <>
      <h1 className="page-title">System check</h1>
      <p className="page-sub">Run it while nobody needs monitoring: the camera test pauses the monitor for about 30 seconds.</p>
      <Card label="Last check" icon="stethoscope" right={
        <button className="btn btn-primary" onClick={run} disabled={busy}><Icon name="stethoscope" />{busy ? "Checking…" : "Run system check now"}</button>
      }>
        {err && <Notice kind="warn">{err}</Notice>}
        <CheckResult r={r} />
      </Card>
    </>
  );
}
