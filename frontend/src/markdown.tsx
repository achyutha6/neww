// Minimal, safe Markdown renderer for the bundled client guides: builds React elements (never
// raw HTML). Supports headings, paragraphs, lists, tables, bold, italic, inline code and links.
import type { ReactNode } from "react";

function inline(text: string, key = 0): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*\s][^*]*\*)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let n = key * 1000;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const t = m[0];
    if (t.startsWith("**")) out.push(<strong key={n++}>{inline(t.slice(2, -2), n)}</strong>);
    else if (t.startsWith("`")) out.push(<code key={n++}>{t.slice(1, -1)}</code>);
    else if (t.startsWith("[")) {
      const [, label, href] = /\[([^\]]+)\]\(([^)]+)\)/.exec(t)!;
      const safe = /^https?:\/\//.test(href) ? href : undefined; // relative doc links are shown as text
      out.push(safe ? <a key={n++} href={safe} target="_blank" rel="noreferrer">{label}</a> : <span key={n++}>{label}</span>);
    } else out.push(<em key={n++}>{inline(t.slice(1, -1), n)}</em>);
    last = m.index + t.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

const cells = (row: string) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

export function Markdown({ source }: { source: string }) {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  const blocks: ReactNode[] = [];
  let i = 0;
  let k = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    if (h) {
      const level = Math.min(3, h[1].length);
      const content = inline(h[2], k);
      blocks.push(level === 1 ? <h1 key={k++}>{content}</h1> : level === 2 ? <h2 key={k++}>{content}</h2> : <h3 key={k++}>{content}</h3>);
      i++;
      continue;
    }
    if (line.trim().startsWith("|") && lines[i + 1]?.trim().match(/^\|?[\s:-]+\|/)) {
      const head = cells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(cells(lines[i++]));
      blocks.push(
        <div className="table-wrap" key={k++}>
          <table>
            <thead><tr>{head.map((c, j) => <th key={j}>{inline(c, j)}</th>)}</tr></thead>
            <tbody>{rows.map((r, a) => <tr key={a}>{r.map((c, j) => <td key={j}>{inline(c, j)}</td>)}</tr>)}</tbody>
          </table>
        </div>,
      );
      continue;
    }
    const isBullet = (l: string) => /^\s*[-*]\s+/.test(l);
    const isNum = (l: string) => /^\s*\d+\.\s+/.test(l);
    if (isBullet(line) || isNum(line)) {
      const ordered = isNum(line);
      const items: string[] = [];
      while (i < lines.length && (isBullet(lines[i]) || isNum(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && items.length))) {
        if (isBullet(lines[i]) || isNum(lines[i])) items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""));
        else items[items.length - 1] += " " + lines[i].trim();
        i++;
      }
      const lis = items.map((t, j) => <li key={j}>{inline(t, j)}</li>);
      blocks.push(ordered ? <ol key={k++}>{lis}</ol> : <ul key={k++}>{lis}</ul>);
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|\s*[-*]\s|\s*\d+\.\s|\|)/.test(lines[i])) para.push(lines[i++].trim());
    if (para.length === 0) { i++; continue; }
    blocks.push(<p key={k++}>{inline(para.join(" "), k)}</p>);
  }
  return <div className="md">{blocks}</div>;
}
