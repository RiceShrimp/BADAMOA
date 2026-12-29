/**
 * The copy of a video that 추론 plays (badamoa.video.watch): two-second parts of VP8, appended to one <video> as they
 * are made, whatever codec the original has. With each part comes which sample every picture in it shows, so the boxes
 * drawn are those of the very picture on screen.
 */
import { getToken } from "./api";
import type { VideoInfo } from "./inferTypes";

const TYPE = 'video/webm; codecs="vp8"';
const AHEAD = 4; // parts fetched before they are played
const KEPT = 30; // parts kept in the browser at once

export const canPlay = () => typeof MediaSource !== "undefined" && MediaSource.isTypeSupported(TYPE);

export class Copy {
  readonly video = document.createElement("video");
  private source = new MediaSource();
  private buffer: SourceBuffer | null = null;
  private samples = new Map<number, number[]>(); // part → the sample of each picture
  private have = new Set<number>(); // parts in the browser
  private asked = new Set<number>();
  private info: VideoInfo;
  private waiting: { number: number; data: ArrayBuffer }[] = [];
  private address: string;
  private ended = false;
  private closed = false;
  onReady: () => void = () => undefined;

  constructor(task: number, info: VideoInfo) {
    this.info = info;
    this.address = `/api/infer/tasks/${task}/parts/`;
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.preload = "auto";
    const url = URL.createObjectURL(this.source);
    this.source.addEventListener(
      "sourceopen",
      () => {
        URL.revokeObjectURL(url);
        if (this.closed) return;
        this.buffer = this.source.addSourceBuffer(TYPE);
        this.buffer.addEventListener("updateend", () => this.pump());
        this.stretch();
        this.want(0);
      },
      { once: true },
    );
    this.video.src = url;
  }

  close() {
    this.closed = true;
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.load();
  }

  update(info: VideoInfo) {
    this.info = info;
    this.stretch();
    this.want(this.video.currentTime);
  }

  /** Seconds that can be played: the parts made so far. */
  get made(): number {
    return Math.min(this.info.parts * this.info.segment, this.info.duration || Infinity);
  }

  /** The sample the picture at this moment shows, or -1 when its part is not here. */
  sampleAt(time: number): number {
    const tick = Math.round(time * this.info.tick);
    const size = Math.round(this.info.segment * this.info.tick);
    const rows = this.samples.get(Math.floor(tick / size));
    return rows?.length ? rows[Math.min(tick % size, rows.length - 1)] : -1;
  }

  /** Have the parts around a moment. */
  want(time: number) {
    const now = Math.floor((time + 1e-6) / this.info.segment);
    for (let n = Math.max(0, now); n < Math.min(this.info.parts, now + AHEAD); n++) void this.fetch(n);
    if (this.have.size > KEPT) {
      const far = [...this.have].sort((a, b) => Math.abs(b - now) - Math.abs(a - now))[0];
      if (this.buffer && !this.buffer.updating && Math.abs(far - now) > AHEAD) {
        this.have.delete(far);
        this.buffer.remove(far * this.info.segment, (far + 1) * this.info.segment);
      }
    }
  }

  private async fetch(number: number) {
    if (this.have.has(number) || this.asked.has(number) || !this.buffer) return;
    this.asked.add(number);
    try {
      const resp = await fetch(this.address + number, { headers: { Authorization: `Bearer ${getToken() ?? ""}` } });
      if (resp.status !== 200 && resp.status !== 204) return;
      const rows: number[] = [];
      for (const run of (resp.headers.get("X-Samples") ?? "").split(" ").filter(Boolean)) {
        const [sample, count] = run.split("x").map(Number);
        for (let i = 0; i < count; i++) rows.push(sample);
      }
      this.samples.set(number, rows);
      if (resp.status === 200) this.waiting.push({ number, data: await resp.arrayBuffer() });
      this.pump();
    } catch {
      /* asked again when it is wanted next */
    } finally {
      this.asked.delete(number);
    }
  }

  private pump(): void {
    const sb = this.buffer;
    if (this.closed || !sb || sb.updating || this.source.readyState === "closed") return;
    const next = this.waiting.shift();
    if (!next) {
      this.stretch();
      this.onReady();
      return;
    }
    if (this.have.has(next.number)) return this.pump();
    try {
      sb.timestampOffset = next.number * this.info.segment;
      sb.appendBuffer(next.data);
      this.have.add(next.number);
    } catch {
      this.waiting.unshift(next); // no room: what is far from here goes, then again
      const now = this.video.currentTime;
      const far = [...this.have].sort((a, b) => Math.abs(b * this.info.segment - now) - Math.abs(a * this.info.segment - now))[0];
      if (far === undefined) return;
      this.have.delete(far);
      sb.remove(far * this.info.segment, (far + 1) * this.info.segment);
    }
  }

  /** The length the player knows: what the file says, then what it turned out to be. */
  private stretch() {
    const sb = this.buffer;
    if (!sb || sb.updating || this.source.readyState !== "open") return;
    const end = sb.buffered.length ? sb.buffered.end(sb.buffered.length - 1) : 0;
    const length = Math.max(this.info.duration || this.made, end, 0.1);
    if (!(Math.abs(this.source.duration - length) < 1e-3)) this.source.duration = length;
    if (this.info.whole && !this.ended && this.have.has(this.info.parts - 1)) this.ended = true;
  }
}
