import { useEffect, useState } from "react";
import { api } from "./api";
import type { TemplateParam } from "./trainTypes";
import { Icon } from "./ui";

/** A model kind's settings kept under a name (Hub-wide): picked when starting a training, saved from one. */
export interface Preset {
  id: string;
  name: string;
  note: string;
  params: Record<string, unknown>; // only those that are not the kind's default
  dropped: string[]; // settings this version of the kind no longer has or takes
  by: string;
  created_by: string | null;
  updated_at: string;
}

export function usePresets(template: string, task: string) {
  const [presets, setPresets] = useState<Preset[]>([]);
  const refresh = async () => {
    if (!template) return setPresets([]);
    setPresets(await api<Preset[]>(`/training-presets?template=${encodeURIComponent(template)}&task=${encodeURIComponent(task)}`));
  };
  useEffect(() => {
    let live = true;
    setPresets([]);
    if (template)
      api<Preset[]>(`/training-presets?template=${encodeURIComponent(template)}&task=${encodeURIComponent(task)}`)
        .then((found) => live && setPresets(found))
        .catch(() => live && setPresets([]));
    return () => {
      live = false;
    };
  }, [template, task]);
  return { presets, refresh };
}

const said = (spec: TemplateParam | undefined, value: unknown) =>
  typeof value === "boolean" ? (value ? "켬" : "끔") : (spec?.names?.[String(value)] ?? String(value));

export function PresetBar({
  template,
  task,
  fields,
  presets,
  picked,
  params,
  changed,
  onPick,
  onSaved,
}: {
  template: string;
  task: string;
  fields: TemplateParam[];
  presets: Preset[];
  picked: string; // "" = the kind's own values
  params: () => Record<string, unknown>; // the form's settings as they are now
  changed: boolean; // … and whether they are still what was picked
  onPick: (preset: Preset | null) => void;
  onSaved: (preset: Preset | null) => Promise<void>; // saved or deleted (null): the list is read again
}) {
  const [form, setForm] = useState<{ name: string; note: string; of: string } | null>(null); // ``of``: renamed, else a new one
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    setForm(null);
    setError("");
  }, [template, task]);
  const now = presets.find((p) => p.id === picked) ?? null;
  const labelOf = (name: string) => fields.find((f) => f.name === name)?.label || name;
  const differs = now ? Object.entries(now.params).map(([k, v]) => `${labelOf(k)} ${said(fields.find((f) => f.name === k), v)}`) : [];
  const doing = async (work: () => Promise<Preset | null>) => {
    setBusy(true);
    setError("");
    try {
      await onSaved(await work());
      setForm(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  const save = () =>
    form &&
    doing(() =>
      form.of
        ? api<Preset>(`/training-presets/${form.of}`, { method: "PATCH", body: { name: form.name, note: form.note } })
        : api<Preset>("/training-presets", { body: { template, task, name: form.name, note: form.note, params: params() } }),
    );
  return (
    <div className="preset-bar">
      <div className="preset-label">프리셋</div>
      <div className="preset-chips" role="radiogroup" aria-label="프리셋">
        <button type="button" className={`chip ${picked ? "" : "active"}`} role="radio" aria-checked={!picked} onClick={() => onPick(null)}>
          기본값
        </button>
        {presets.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`chip ${picked === p.id ? "active" : ""}`}
            role="radio"
            aria-checked={picked === p.id}
            title={p.note || `${p.by || "?"}이(가) 저장함`}
            onClick={() => onPick(p)}
          >
            {p.name}
          </button>
        ))}
        {!form && (
          <button type="button" className="link small" onClick={() => setForm({ name: "", note: "", of: "" })} title="아래 세부 설정까지 지금 값 그대로 저장해 다음 학습에서 고릅니다">
            <Icon name="plus" size={12} /> 지금 설정을 프리셋으로 저장
          </button>
        )}
      </div>
      {now && (
        <div className="small preset-about">
          {now.note && <div>{now.note}</div>}
          <div className="muted preset-differs" title={differs.join("\n")}>
            {differs.length ? `기본값과 다른 설정 ${differs.length}개: ${differs.join(" · ")}` : "모두 기본값입니다."}
          </div>
          {now.dropped.length > 0 && <div className="warn-text">지금 버전의 모델 종류에 없어 뺀 설정: {now.dropped.join(", ")}</div>}
          <div className="preset-actions">
            {changed && (
              <button type="button" className="link small" disabled={busy} onClick={() => void doing(() => api<Preset>(`/training-presets/${now.id}`, { method: "PATCH", body: { params: params() } }))}>
                바꾼 설정을 "{now.name}"에 덮어쓰기
              </button>
            )}
            <button type="button" className="link small" disabled={busy} onClick={() => setForm({ name: now.name, note: now.note, of: now.id })}>
              이름 · 메모 바꾸기
            </button>
            <button
              type="button"
              className="link small"
              disabled={busy}
              onClick={() => {
                if (window.confirm(`"${now.name}" 프리셋을 지울까요? 이 프리셋으로 한 학습은 그대로 남습니다.`))
                  void doing(async () => {
                    await api(`/training-presets/${now.id}`, { method: "DELETE" });
                    return null;
                  });
              }}
            >
              지우기
            </button>
          </div>
        </div>
      )}
      {form && (
        <div className="preset-form">
          <input
            value={form.name}
            maxLength={80}
            autoFocus
            placeholder="프리셋 이름 (예: 야간 CCTV)"
            aria-label="프리셋 이름"
            onChange={(e) => setForm({ ...form, name: e.target.value })}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.nativeEvent.isComposing) {
                e.preventDefault(); // not the training's form
                if (form.name.trim()) void save();
              }
            }}
          />
          <input value={form.note} placeholder="메모 (선택)" aria-label="프리셋 메모" onChange={(e) => setForm({ ...form, note: e.target.value })} onKeyDown={(e) => e.key === "Enter" && e.preventDefault()} />
          <button type="button" className="small" disabled={busy || !form.name.trim()} onClick={() => void save()}>
            {form.of ? "바꾸기" : "저장"}
          </button>
          <button type="button" className="link small" onClick={() => setForm(null)}>
            취소
          </button>
        </div>
      )}
      {error && <div className="small err-text">{error}</div>}
    </div>
  );
}
