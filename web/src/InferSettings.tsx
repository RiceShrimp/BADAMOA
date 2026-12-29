import { type FormEvent, useEffect, useState } from "react";
import { api } from "./api";
import { bytesLabel } from "./catalogTypes";
import { usePolling } from "./ui";

interface Usage {
  policy: { keep_days: number; idle_s: number; image_mb: number; video_gb: number };
  bytes: number;
  people: { username: string; files: number; bytes: number }[];
}

/** 추론: how long uploads are kept, how large they may be, how long an unused model stays on; how much people's take. */
export function InferSettings() {
  const { data, refresh } = usePolling(() => api<Usage>("/infer/usage"), 0);
  const [draft, setDraft] = useState({ days: "", idle: "", image: "", video: "" });
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  useEffect(() => {
    if (!data) return;
    const p = data.policy;
    setDraft({ days: String(p.keep_days), idle: String(p.idle_s / 60), image: String(p.image_mb), video: String(p.video_gb) });
  }, [data]);
  const save = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const body = { keep_days: Number(draft.days), idle_s: Number(draft.idle) * 60, image_mb: Number(draft.image), video_gb: Number(draft.video) };
      await api("/infer/policy", { method: "PUT", body });
      setMessage({ kind: "ok", text: "저장했습니다." });
      void refresh();
    } catch (err) {
      setMessage({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    }
  };
  const field = (key: keyof typeof draft, label: string, min: number, max: number, step: number | "any") => (
    <label>
      {label}
      <input type="number" required min={min} max={max} step={step} value={draft[key]} onChange={(e) => setDraft({ ...draft, [key]: e.target.value })} />
    </label>
  );
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h3>추론에 올린 파일</h3>
          <div className="muted small">
            지금 {bytesLabel(data?.bytes)}. 올린 사람만 볼 수 있고, 여기에는 크기만 나옵니다.
          </div>
        </div>
      </div>
      <form onSubmit={(e) => void save(e)}>
        <div className="form-row">
          {field("days", "올린 파일을 두는 기간 (일)", 1, 90, 1)}
          {field("idle", "쓰지 않는 모델을 켜 두는 시간 (분)", 0.5, 60, "any")}
        </div>
        <div className="form-row">
          {field("image", "이미지 한 장의 한도 (MB)", 1, 2000, 1)}
          {field("video", "영상 하나의 한도 (GB)", 0.1, 100, "any")}
        </div>
        {(data?.people.length ?? 0) > 0 && (
          <p className="muted small">{data?.people.map((p) => `${p.username} ${bytesLabel(p.bytes)} (${p.files}개)`).join(" · ")}</p>
        )}
        {message && <div className={message.kind === "ok" ? "notice" : "error"}>{message.text}</div>}
        <button>저장</button>
      </form>
    </section>
  );
}
