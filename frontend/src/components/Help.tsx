// Help: how to cancel an alarm, what the live analysis does, and the bundled client guides.
import { useEffect, useState } from "react";
import { api } from "../api";
import { Icon } from "../icons";
import { Markdown } from "../markdown";
import { Card } from "./ui";

export function Help() {
  const [guides, setGuides] = useState<string[]>([]);
  const [pick, setPick] = useState<string>("USER_GUIDE");
  const [doc, setDoc] = useState<string>("");
  useEffect(() => {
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
            The buzzer starts as soon as a fall is detected. Standing up steadily for 3 seconds before the check-in ends it;
            from the check-in on, only I AM OK stops it. The fall alarm always has priority: during a fall check the live
            analysis pauses and stays silent. HBU does not contact anyone outside the room: someone must be able to hear
            the buzzer.
          </p>
        </Card>
        <Card label="Find my things" icon="pin">
          <p style={{ marginTop: 0 }}>
            On the Live page, press "Where are my keys?" (or wallet, phone). HBU says where it last saw the object, for
            example "Your keys are on the table, next to the wallet.", but only from what it saw recently and clearly;
            otherwise it says "I can't find your keys." When it recognises that someone is searching, it says the known
            places by itself.
          </p>
          <p className="small muted" style={{ marginBottom: 0 }}>
            Keys and wallet need the optional extra-object scan (best effort); the phone works without it. The
            "searching" rule is a proposal to be agreed with you. Spoken, shown or both: assist.output in the settings.
          </p>
        </Card>
        <Card label="Live analysis" icon="activity">
          <p style={{ marginTop: 0 }}>
            When switched on (it is off by default, to keep the fall monitor fast), HBU also describes what it sees: the objects in view, what the hands hold, and
            the activity (for example pouring, stirring, drinking). Nothing has to be chosen first.
          </p>
          <p className="small muted" style={{ marginBottom: 0 }}>
            It needs the hands and the objects visible and good light. When it cannot tell, it says the activity is unclear.
            A kettle or a pill bottle is not a standard detector object; see Limitations. The fall monitor always comes
            first: if it slows down, the analysis pauses until the fall monitor is fast again.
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
