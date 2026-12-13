// Help: how to cancel an alarm, the routines, and the bundled client guides.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import { Markdown } from "../markdown";
import type { Json } from "../status";
import { Card } from "./ui";

export function Help() {
  const [routines, setRoutines] = useState<Record<string, Json>>({});
  const [guides, setGuides] = useState<string[]>([]);
  const [pick, setPick] = useState<string>("USER_GUIDE");
  const [doc, setDoc] = useState<string>("");
  useEffect(() => {
    api.get("/task/routines").then(setRoutines, () => setRoutines({}));
    api.get("/guides").then((g: string[]) => { setGuides(g); if (!g.includes("USER_GUIDE") && g[0]) setPick(g[0]); }, () => setGuides([]));
  }, []);
  useEffect(() => {
    if (guides.includes(pick)) api.get(`/guides/${pick}`).then((d) => setDoc(d.markdown), () => setDoc(""));
  }, [pick, guides]);

  return (
    <>
      <h1 className="page-title">Help</h1>
      <div className="grid-2">
        <Card label="How to cancel an alarm" icon="hand">
          <ul style={{ marginTop: 0 }}>
            <li>Press <b>I AM OK</b> (the big red button), or</li>
            <li>raise <b>both arms above your head for about 2 seconds</b> (works lying on the floor too), or</li>
            <li>press <b>Space</b> on the live monitor.</li>
          </ul>
          <p className="small muted" style={{ marginBottom: 0 }}>
            Standing up steadily for 3 seconds also ends a check-in. The fall alarm always has priority: during a check-in
            or an alarm the routine assistant pauses and stays silent. HBU does not contact anyone outside the room:
            someone must be able to hear the siren.
          </p>
        </Card>
        <Card label="Routines" icon="list">
          {Object.entries(routines).map(([id, r]) => (
            <div key={id} style={{ marginBottom: 10 }}>
              <div style={{ fontWeight: 700 }}>{r.title}</div>
              <div className="small muted">{(r.steps ?? []).map((s: Json) => s.title + (s.optional ? " (optional)" : "")).join(" → ")}</div>
            </div>
          ))}
          <p className="small muted" style={{ marginBottom: 0 }}>
            The routine assistant needs your hands and the objects visible and good light. A kettle or a pill bottle is not a
            standard detector object; see Limitations.
          </p>
        </Card>
      </div>
      <div style={{ marginTop: 16 }}>
        <Card label="Sound in this browser" icon="volume">
          <p className="small muted" style={{ marginTop: 0 }}>
            This computer plays the siren and the voice. Enable sound here to also hear them in this browser.
          </p>
          <iframe title="Sound in this browser" src="/live/page?mode=sound" style={{ width: "100%", height: 70, border: 0 }} />
        </Card>
      </div>
      <div style={{ marginTop: 16 }}>
        <Card label="Guides" icon="book" right={
          <select className="btn" value={pick} onChange={(e) => setPick(e.target.value)} aria-label="Guide">
            {guides.map((g) => <option key={g} value={g}>{g.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase())}</option>)}
          </select>
        }>
          {doc ? <Markdown source={doc} /> : <p className="muted small"><Icon name="info" /> The client guides are in the docs folder of the installation.</p>}
        </Card>
      </div>
    </>
  );
}
