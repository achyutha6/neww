// Offline analysis jobs (/analyze/* -> /jobs/{id}): start, poll progress, fetch the result.
import { api } from "./api";
import type { Json } from "./status";

export interface JobResult {
  jobId: string;
  data: Json;
}

export async function runJob(start: () => Promise<Json>, onProgress: (p: number, text: string) => void): Promise<JobResult> {
  const { job_id: jobId } = await start();
  for (;;) {
    const s = await api.get(`/jobs/${jobId}`);
    onProgress(Number(s.progress ?? 0), `${s.status} (${s.frames ?? 0} frames)`);
    if (s.status === "failed") throw new Error(s.error ?? "The analysis failed");
    if (s.status === "done") break;
    await new Promise((r) => setTimeout(r, 1000));
  }
  return { jobId, data: await api.get(`/jobs/${jobId}/result`) };
}

export const samplePretty = (name: string) => name.replace("_", ": ").replace(/_/g, " ");
