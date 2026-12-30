import type { DiskAlert } from "./DiskAlerts";
import { createConnection } from "./connection";
import { leaving } from "./leave";

const TOKEN_KEY = "badamoa.token";

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable: session lasts until reload */
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const PROBE_MS = 4000; // a Hub that says nothing for this long does not answer
const SLOW_MS = 10000; // a request open for this long: is the Hub still there?
const TRIES = 3; // of one reading, while the Hub itself answers

/** Whether the Hub answers, for the bar that says so and for what waits for it. */
export const hub = createConnection({
  probe: async () => {
    const resp = await fetch("/api/setup/status", { cache: "no-store", signal: AbortSignal.timeout(PROBE_MS) });
    return !GATEWAY.includes(resp.status);
  },
  now: Date.now,
  wait: (run, ms) => setTimeout(run, ms),
});
const GATEWAY = [502, 503, 504]; // also what stands in front of a Hub says while the Hub is not there

export const NO_ANSWER = "Hub에 연결하지 못했습니다. 적은 것은 이 창에 그대로 있으니, 연결되면 다시 누르세요.";

/** One request to its end: the status and the body's text. Rejects with status 0 when the Hub did not answer. */
async function request(path: string, init: RequestInit): Promise<{ resp: Response; text: string }> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string>) };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const slow = setTimeout(hub.silent, SLOW_MS);
  try {
    const resp = await fetch(`/api${path}`, { ...init, headers });
    const text = await resp.text();
    if (GATEWAY.includes(resp.status) && detailOf(text) === null) throw new Error("no Hub behind the gateway");
    hub.answered();
    return { resp, text };
  } catch {
    hub.silent();
    throw new ApiError(0, NO_ANSWER);
  } finally {
    clearTimeout(slow);
  }
}

/** The Hub's own words about an error, or null when the body is not from it. */
function detailOf(text: string): string | null {
  try {
    const data = JSON.parse(text);
    return typeof data?.detail === "string" ? data.detail : "";
  } catch {
    return null;
  }
}

function answerOf<T>({ resp, text }: { resp: Response; text: string }): T {
  if (!resp.ok) throw new ApiError(resp.status, detailOf(text) || resp.statusText || `HTTP ${resp.status}`);
  return JSON.parse(text) as T;
}

/** A reading waits while the Hub does not answer and is asked again when it does, so no screen is left half read. */
async function read<T>(path: string): Promise<T> {
  for (let tries = 1; ; tries++) {
    const stop = new AbortController(); // one hanging in a dead connection is given up once the Hub is known to be away
    const off = hub.away(() => stop.abort());
    try {
      return answerOf<T>(await request(path, { signal: stop.signal }));
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 0) throw e;
      if (stop.signal.aborted) tries = 0;
      if (tries >= TRIES) throw e;
      await hub.ready();
    } finally {
      off();
    }
  }
}
const reading = new Map<string, Promise<unknown>>();

export async function api<T>(path: string, init: { method?: string; body?: unknown } = {}): Promise<T> {
  const method = init.method ?? (init.body !== undefined ? "POST" : "GET");
  if (method === "GET") {
    // what screens ask again every few seconds waits once, not once a turn
    const same = hub.quiet() ? reading.get(path) : undefined;
    if (same) return same as Promise<T>;
    const mine = read<T>(path);
    reading.set(path, mine);
    const done = () => void (reading.get(path) === mine && reading.delete(path));
    mine.then(done, done);
    return mine;
  }
  const body = init.body !== undefined ? JSON.stringify(init.body) : undefined;
  const answer = answerOf<T>(await request(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body }));
  leaving.saved();
  return answer;
}

/** Send a file as the raw request body (template bundles, sample images). */
export async function apiUpload<T>(path: string, file: Blob, contentType = "application/zip"): Promise<T> {
  const headers = { "Content-Type": contentType || "application/octet-stream" };
  return answerOf<T>(await request(path, { method: "POST", headers, body: file }));
}

/** Send a multipart form (several files with fields), reporting how much of it went up: big uploads take minutes. */
export const apiForm = <T>(path: string, form: FormData, onProgress?: (sent: number, total: number) => void) => sendBody<T>(path, form, onProgress);

/** Send one big file as the raw request body, reporting how much of it went up. */
export const apiFile = <T>(path: string, file: Blob, onProgress?: (sent: number, total: number) => void) =>
  sendBody<T>(path, file.slice(0, file.size, "application/octet-stream"), onProgress);

function sendBody<T>(path: string, body: FormData | Blob, onProgress?: (sent: number, total: number) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api${path}`);
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    if (onProgress) xhr.upload.onprogress = (e) => onProgress(e.loaded, e.lengthComputable ? e.total : 0);
    xhr.onload = () => {
      hub.answered();
      let data: unknown = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON body */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data as T);
      else {
        const detail = (data as { detail?: unknown } | null)?.detail;
        reject(new ApiError(xhr.status, typeof detail === "string" ? detail : xhr.statusText || `HTTP ${xhr.status}`));
      }
    };
    xhr.onerror = () => {
      hub.silent();
      reject(new ApiError(0, "Hub에 연결하지 못했습니다. 연결되면 다시 올리세요."));
    };
    xhr.send(body);
  });
}

export interface User {
  id: string;
  username: string;
  role: "admin" | "member";
  template_upload?: boolean; // a member an admin lets upload model kinds (as drafts)
  can_upload_templates?: boolean;
}

export interface Gpu {
  index: number;
  name: string;
  memory_total_mb: number | null;
  driver_version?: string;
}

export interface GpuMetric {
  index: number;
  memory_used_mb: number | null;
  memory_total_mb: number | null;
  utilization_pct: number | null;
  temperature_c: number | null;
  power_w?: number | null;
  power_limit_w?: number | null;
  users?: string[];
}

export interface GpuState {
  index: number;
  state: "job" | "busy" | "free" | "reserved";
  job_id: string | null;
  users: string[];
  reserved?: boolean; // kept for people: no job is sent to it
}

export interface DiskMetric {
  mount: string;
  device: string;
  fstype: string;
  total_gb: number;
  used_gb: number;
  free_gb: number;
  pct: number;
}

export interface PhysicalDisk {
  name: string;
  model: string | null;
  kind: string | null;
  read_mbps: number | null;
  write_mbps: number | null;
  busy_pct: number | null;
}

export interface UserUsage {
  user: string;
  cpu_cores: number;
  memory_mb: number;
  processes: number;
  gpus: number[];
  gpu_memory_mb: number;
  active: boolean;
}

export interface LoginSession {
  user: string | null;
  terminal: string | null;
  host: string | null;
  started: number;
}

export interface DiskForecast {
  mount: string;
  history_days: number;
  delta_7d_gb: number | null;
  days_until_full: number | null;
}

export interface MetricHistory {
  range: string;
  resolution: string;
  step_s: number;
  from: string;
  to: string;
  timestamps: string[];
  series: Record<string, { avg: (number | null)[]; max: (number | null)[] }>;
}

export interface NodeInfo {
  id: string;
  name: string;
  status: "online" | "offline" | "disabled";
  os: string;
  roles: string[];
  is_local: boolean;
  enabled: boolean;
  connected: boolean; // it answers, also while it takes no new jobs (status "disabled")
  agent_version: string;
  last_seen_at: string | null;
  info: {
    hostname?: string;
    os_release?: string;
    cpu_model?: string | null;
    cpu_count?: number;
    memory_total_mb?: number;
    gpus: Gpu[];
  };
  metrics: {
    cpu_pct?: number;
    load?: number[] | null;
    cpu_temp_c?: number | null;
    cpu_power_w?: number | null;
    memory_used_mb?: number;
    memory_total_mb?: number;
    uptime_s?: number;
    disk_free_gb?: number;
    disk_total_gb?: number;
    gpus?: GpuMetric[];
    disks?: DiskMetric[];
    physical_disks?: PhysicalDisk[];
    users?: UserUsage[];
    sessions?: LoginSession[];
  };
  gpu_states: GpuState[];
}

export interface NodeDetailInfo extends NodeInfo {
  disk_forecast: DiskForecast[];
  recent_jobs: Job[];
  disk_alerts?: DiskAlert[]; // disks BADAMOA writes to there that are nearly full
  docker_target?: string; // where Docker's data-root could go, when Docker's disk is nearly full
}

export interface Job {
  id: string;
  type: string;
  title: string;
  params: Record<string, unknown>;
  status: "queued" | "running" | "succeeded" | "failed" | "canceled";
  node_id: string | null;
  node_name: string | null;
  created_via: string;
  created_at: string;
  duration_s: number | null;
  cancel_requested: boolean;
  result: unknown;
  error: string | null;
  lost?: string; // "away": failed only because its server is out of touch
  note?: string; // what happened on the way
  log_count: number;
  gpus_requested: number;
  gpu_indices: number[];
  wait_reason?: string | null;
  // what it is, from the Hub's lists and a job by itself (not from what a job's start answers)
  kind?: string; // a group of the 작업 filter: train · eval · import …
  label?: string; // 평가
  subject?: string; // 모델 v3 · 데이터셋 v2
  project?: string;
}

/** What a job is, in one line: "평가 · 모델 v3 · 데이터셋 v2". */
export const jobName = (job: Job): string => [job.label ?? job.title, job.subject].filter(Boolean).join(" · ");

/** A page of every job there is (`/jobs/page`); the rows leave out `params` and `result`. */
export interface JobPage {
  total: number;
  page: number;
  page_size: number;
  statuses: Record<Job["status"], number>; // of the kind picked
  kinds: { kind: string; label: string; jobs: number }[]; // of the state picked
  all: Record<Job["status"], number>;
  jobs: Job[];
}

export interface JobType {
  type: string;
  title: string;
  description: string;
  gpus: number;
  params_schema: { properties?: Record<string, { type: string; default?: unknown }> };
}

export interface LogLine {
  seq: number;
  ts: string;
  stream: string;
  text: string;
}

/** The address nodes are told to reach the Hub at, and where it came from. */
export interface HubAddress {
  url: string;
  source: "saved" | "launch" | "browser" | "detected" | "local-only";
  candidates: string[];
  launch: string | null;
  listens_locally_only: boolean;
}

export interface JoinToken {
  token: string;
  roles: string[];
  name: string; // the server's name once it joins ("": its hostname)
  expires_at: string;
  hub_url: string;
  address: HubAddress;
  node_package: { version: string; ready: boolean };
  commands: { linux: string; linux_user: string; windows: string; dev: string };
}

export interface ApiTokenInfo {
  id: string;
  name: string;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
}

/** Fetch a file the Hub makes (signed in) and hand it to the browser to save as ``name``. */
export async function downloadFile(path: string, name: string): Promise<void> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let file: Blob;
  try {
    const resp = await fetch(`/api${path}`, { headers });
    if (!resp.ok) throw new ApiError(resp.status, detailOf(await resp.text()) || resp.statusText || `HTTP ${resp.status}`);
    file = await resp.blob();
  } catch (e) {
    if (e instanceof ApiError) throw e;
    hub.silent();
    throw new ApiError(0, "Hub에 연결하지 못했습니다. 연결되면 다시 받으세요.");
  }
  const url = URL.createObjectURL(file);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
