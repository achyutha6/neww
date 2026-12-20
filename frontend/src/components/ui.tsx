// Shared building blocks: cards, status card, badges, metrics, notices, step list.
import type { ReactNode } from "react";
import { Icon } from "../icons";
import type { Json, Kind, View } from "../status";

export function Card({ label, icon, right, children, className = "" }:
  { label?: string; icon?: string; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`} aria-label={label}>
      {(label || right) && (
        <div className="card-head">
          {label && <span className="card-label">{icon && <Icon name={icon} size={15} />}{label}</span>}
          {right && <span className="spacer">{right}</span>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Hero({ v, compact = false }: { v: View; compact?: boolean }) {
  return (
    <div className={`hero hero-${v.kind} k-${v.kind}${v.kind === "alarm" ? " pulse" : ""}${compact ? " hero-compact" : ""}`}
      role="status" aria-live="assertive">
      <div className="hero-icon"><Icon name={v.icon} size={compact ? 20 : 30} /></div>
      <div>
        <div className="hero-label">Fall monitor</div>
        <div className="hero-title">{v.title}</div>
        <div className="hero-text">{v.text}</div>
        {v.countdown && <div className="hero-cd"><Icon name="clock" size={20} />Next: {v.countdown}</div>}
      </div>
    </div>
  );
}

export function Badge({ kind, icon, children }: { kind: Kind; icon?: string; children: ReactNode }) {
  return <span className={`badge k-${kind}`}>{icon && <Icon name={icon} size={12} />}{children}</span>;
}

export function Pill({ kind, icon, children }: { kind: Kind; icon?: string; children: ReactNode }) {
  return <span className={`pill k-${kind}`}>{icon && <Icon name={icon} size={14} />}{children}</span>;
}

export function Metric({ label, value, unit }: { label: string; value: ReactNode; unit?: string }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}{unit && <span className="metric-unit">{unit}</span>}</div>
    </div>
  );
}

export function Notice({ kind, icon, children }: { kind: Kind; icon?: string; children: ReactNode }) {
  return (
    <div className={`notice k-${kind}`} role={kind === "warn" || kind === "alarm" ? "alert" : undefined}>
      <Icon name={icon ?? (kind === "warn" ? "alert" : kind === "ok" ? "check" : "info")} size={18} />
      <div>{children}</div>
    </div>
  );
}

const STEP: Record<string, [string, string, string]> = {
  done: ["s-done", "✓", "done"],
  done_late: ["s-done", "✓", "done late"],
  current: ["s-current", "▶", "now"],
  upcoming: ["s-upcoming", "", "next"],
  missed: ["s-missed", "!", "skipped"],
  skipped_optional: ["s-upcoming", "–", "left out (optional)"],
};

export function Checklist({ task }: { task: Json }) {
  if (!task) return null;
  return (
    <div>
      <div className="row" style={{ fontWeight: 700 }}>
        {task.title}
        {task.finished && <span className="done-badge"><Badge kind="ok" icon="check">Routine complete</Badge></span>}
      </div>
      <ol className="checklist">
        {(task.steps ?? []).map((s: Json, i: number) => {
          const [cls, mark, word] = STEP[s.status] ?? STEP.upcoming;
          return (
            <li key={s.step_id ?? i} className={cls}>
              <span className="step-dot" aria-hidden="true">{mark || i + 1}</span>
              <span>{s.title}{s.optional && <span className="opt"> (optional)</span>}</span>
              <span className="sr">({word})</span>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

export function Spinner({ text }: { text: string }) {
  return <p className="muted small" role="status">{text}</p>;
}
