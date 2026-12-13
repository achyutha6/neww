import { useEffect, useState } from "react";
import { api } from "./api";
import { Analyze } from "./components/Analyze";
import { Help } from "./components/Help";
import { History } from "./components/History";
import { LiveMonitor } from "./components/LiveMonitor";
import { Setup } from "./components/Setup";
import { SystemCheck } from "./components/SystemCheck";
import { Tasks } from "./components/Tasks";
import { Icon } from "./icons";
import type { Json } from "./status";

export const TABS: [string, string, string][] = [
  ["live", "Live monitor", "activity"],
  ["tasks", "Routines", "list"],
  ["history", "History", "chart"],
  ["analyze", "Video analysis", "upload"],
  ["setup", "Setup", "settings"],
  ["check", "System check", "stethoscope"],
  ["help", "Help", "book"],
];

function tabFromUrl(): string | null {
  const t = new URLSearchParams(window.location.search).get("tab");
  return TABS.some(([id]) => id === t) ? t : null;
}

export default function App() {
  const [settings, setSettings] = useState<Json | null>(null);
  const [tab, setTab] = useState<string>(tabFromUrl() ?? "live");

  const loadSettings = () => api.get("/settings").then(setSettings, () => setSettings(null));
  useEffect(() => {
    loadSettings().then(() => undefined);
  }, []);
  useEffect(() => {
    // first run: open Setup unless a tab was asked for in the URL
    if (settings && !settings.setup_done && !tabFromUrl()) setTab("setup");
  }, [settings?.setup_done]);
  const go = (id: string) => {
    setTab(id);
    const url = new URL(window.location.href);
    url.searchParams.set("tab", id);
    window.history.replaceState(null, "", url);
  };

  return (
    <>
      <header className="header">
        <div className="header-inner">
          <div className="brand">
            <span className="logo"><Icon name="eye" size={22} /></span>
            <div>
              <div className="brand-name">HBU Assistive Monitor</div>
              <div className="brand-sub">
                Human behaviour understanding{settings ? ` · ${settings.camera_name} · ${settings.person_name}` : ""}
              </div>
            </div>
          </div>
          <div className="header-right">
            <span className="pill pill-dark"><Icon name="shield" size={14} />On this PC · nothing recorded</span>
          </div>
        </div>
      </header>
      <nav className="nav" aria-label="Sections">
        <div className="nav-inner" role="tablist">
          {TABS.map(([id, label, icon]) => (
            <button key={id} role="tab" aria-selected={tab === id} onClick={() => go(id)}>
              <Icon name={icon} size={17} />{label}
            </button>
          ))}
        </div>
      </nav>
      <main className="main">
        {tab === "live" && <LiveMonitor settings={settings} onSetup={() => go("setup")} />}
        {tab === "tasks" && <Tasks />}
        {tab === "history" && <History />}
        {tab === "analyze" && <Analyze />}
        {tab === "setup" && <Setup settings={settings} onSaved={loadSettings} onDone={() => go("live")} />}
        {tab === "check" && <SystemCheck settings={settings} />}
        {tab === "help" && <Help />}
      </main>
      <footer className="footer">
        {settings?.disclaimer ??
          "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the whole body in view, and needs the consent of anyone filmed."}
      </footer>
    </>
  );
}
