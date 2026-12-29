/**
 * Files on their way to the Hub for 추론. They go up one after the other and belong to the page, not to the screen:
 * leaving 추론 for another menu does not stop them, and coming back shows how far they are. What arrived waits here
 * until the screen takes it: nothing is looked at behind someone's back.
 */
import { useSyncExternalStore } from "react";
import { getToken } from "./api";
import { bytesLabel } from "./catalogTypes";
import type { InferLimits, Upload } from "./inferTypes";

export interface Uploads {
  now: { name: string; size: number; sent: number } | null;
  left: number; // files after this one
  errors: string[];
  arrived: { up: Upload; first: boolean }[]; // not yet taken by the screen; first: of the files put in together
}

let state: Uploads = { now: null, left: 0, errors: [], arrived: [] };
const listeners = new Set<() => void>();
const queue: { file: File; first: boolean }[] = [];
let request: XMLHttpRequest | null = null;
let running = false;
let limits: InferLimits | null = null;

function set(part: Partial<Uploads>) {
  state = { ...state, ...part };
  for (const tell of listeners) tell();
}

/** Reloading or closing the page would throw away what is on its way: the browser asks first. */
const ask = (e: BeforeUnloadEvent) => e.preventDefault();

async function run() {
  if (running) return;
  running = true;
  window.addEventListener("beforeunload", ask);
  while (queue.length) {
    const { file, first } = queue.shift() as (typeof queue)[number];
    const name = file.name.normalize("NFC");
    try {
      const video = limits?.video_suffixes.some((s) => name.toLowerCase().endsWith(s));
      const most = video ? limits?.video_bytes : limits?.image_bytes;
      if (most && file.size > most) throw new Error(`${name}: ${video ? "영상은" : "이미지는"} ${bytesLabel(most)}까지 올릴 수 있습니다 (${bytesLabel(file.size)}).`);
      if (limits && file.size > limits.free_bytes) throw new Error(`${name}: Hub에 남은 공간이 모자랍니다 (${bytesLabel(limits.free_bytes)} 남음).`);
      set({ now: { name, size: file.size, sent: 0 }, left: queue.length });
      const up = await send(name, file);
      set({ arrived: [...state.arrived, { up, first }] });
    } catch (e) {
      const text = e instanceof Error ? e.message : String(e);
      if (text) set({ errors: [...state.errors, text.includes(name) ? text : `${name}: ${text}`] });
      if (first && queue.length) queue[0].first = true;
    }
  }
  running = false;
  window.removeEventListener("beforeunload", ask);
  set({ now: null, left: 0 });
}

function send(name: string, file: File): Promise<Upload> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    request = xhr;
    xhr.open("POST", `/api/infer/uploads?name=${encodeURIComponent(name)}`);
    xhr.setRequestHeader("Authorization", `Bearer ${getToken() ?? ""}`);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => set({ now: { name, size: file.size, sent: e.loaded } });
    xhr.onload = () => {
      let data: { detail?: unknown } | null = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        /* not JSON */
      }
      if (xhr.status === 200) resolve(data as unknown as Upload);
      else reject(new Error(typeof data?.detail === "string" ? data.detail : `올리지 못했습니다 (${xhr.status}).`));
    };
    xhr.onabort = () => reject(new Error("")); // the person stopped it
    xhr.onerror = () => reject(new Error("Hub에 연결하지 못했습니다. 네트워크를 확인하고 다시 올리세요."));
    xhr.send(file.slice(0, file.size, "application/octet-stream"));
  });
}

export const uploader = {
  /** ``room``: how many more the look can take; files past it are not sent at all, and that is said. */
  send(files: File[], rule: InferLimits | null, room: number) {
    limits = rule;
    const free = Math.max(0, room - queue.length - state.arrived.length - (state.now ? 1 : 0));
    const taken = files.slice(0, free);
    const errors = files.length > taken.length ? [tooMany(files.length, taken.length, rule?.max_inputs ?? 200, "올리지")] : [];
    set({ errors, left: queue.length + taken.length });
    taken.forEach((file, i) => queue.push({ file, first: i === 0 }));
    void run();
  },
  stop() {
    queue.length = 0;
    set({ left: 0 });
    request?.abort();
  },
  clear: () => set({ errors: [] }),
  take(): Uploads["arrived"] {
    const { arrived } = state;
    if (arrived.length) set({ arrived: [] });
    return arrived;
  },
};

export function tooMany(all: number, taken: number, most: number, verb: string): string {
  return `한 번에 ${most}개까지 볼 수 있어 ${all}개 가운데 ${all - taken}개는 ${verb} 않았습니다. 목록에서 빼거나 "새로 보기"를 누른 뒤 넣으세요.`;
}

export const useUploads = () =>
  useSyncExternalStore(
    (tell) => {
      listeners.add(tell);
      return () => listeners.delete(tell);
    },
    () => state,
  );
