// Calls to the local HBU API (same origin: the API serves this app at /app/).
import { useEffect, useState } from "react";
import type { Json } from "./status";

export class ApiError extends Error {}

async function call(method: string, path: string, params?: Record<string, unknown>, body?: unknown): Promise<Json> {
  const qs = params
    ? "?" + new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined).map(([k, v]) => [k, String(v)]))
    : "";
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  let r: Response;
  try {
    r = await fetch(path + qs, init);
  } catch {
    throw new ApiError("The HBU service is not reachable. Start HBU again from the desktop icon.");
  }
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail);
  }
  return r.headers.get("content-type")?.includes("application/json") ? r.json() : r.text();
}

export const api = {
  get: (path: string, params?: Record<string, unknown>) => call("GET", path, params),
  post: (path: string, params?: Record<string, unknown>, body?: unknown) => call("POST", path, params, body),
};

/** Poll a GET endpoint every `ms` while `active`; returns the latest data (null if unreachable). */
export function usePoll(path: string, ms: number, active = true) {
  const [data, setData] = useState<Json | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    if (!active) return;
    let alive = true;
    const load = () =>
      api.get(path).then(
        (d) => {
          if (alive) {
            setData(d);
            setError(null);
          }
        },
        (e: Error) => {
          if (alive) {
            setData(null);
            setError(e.message);
          }
        },
      );
    load();
    const id = window.setInterval(load, ms);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [path, ms, active, nonce]);
  return { data, error, refresh: () => setNonce((x) => x + 1) };
}
