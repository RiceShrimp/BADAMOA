import { CheckPicture } from "./CheckPicture";
import { useEffect, useRef, useState } from "react";
import { TrustTag } from "./TrustTag";
import { api } from "./api";
import { Icon, Modal, timeAgo, usePolling } from "./ui";
import "./fitCheck.css";

/**
 * 검수의 "모델 박스가 더 맞는 라벨": labels whose box is off, side by side, the one several models draw alike (the Hub's
 * ``fit``). How sure that is goes by how many kinds of model agree. The card, what is above its images, the gear's
 * dialog, and what the picture view says of one such label.
 */
export const FIT = {
  group: "boxes",
  title: "모델 박스가 더 맞는 라벨",
  short: "모델 박스가 맞음",
  hint: "여러 모델이 같게 그린 박스보다 느슨하거나, 물체를 자른 라벨",
} as const;

const LEVELS: Record<number, { name: string; about: string }> = {
  3: { name: "확실", about: "세 종류의 모델이 같은 박스를 그렸습니다" },
  2: { name: "유력", about: "두 종류의 모델이, 또는 같은 종류의 두 모델이 확신하며 같은 박스를 그렸습니다" },
  1: { name: "참고", about: "모델 하나만 확신하며 그렸습니다. 모델이 틀렸을 때도 많습니다" },
};
export type FitApart = "covered" | "hidden" | "edge" | "neighbour";
const APART: Record<FitApart, { name: string; about: string }> = {
  covered: { name: "다른 라벨과 겹친 물체", about: "가려진 부분까지 그리는지, 보이는 부분만 그리는지의 차이일 수 있음" },
  hidden: { name: "가릴 곳에 걸친 물체", about: "가린 데까지가 물체의 어디인지 알 수 없음" },
  edge: { name: "이미지 가장자리의 물체", about: "이미지 밖으로 이어져 끝을 알 수 없음" },
  neighbour: { name: "모델 박스가 옆 물체까지 덮음", about: "둘을 하나로 본 것일 수 있음" },
};

interface Opinion {
  id: string;
  source: "eval" | "autolabel" | "labeler";
  name: string;
  kinds: string[]; // of model: YOLO, RF-DETR …
  created_at: string;
  images: number;
  share: number;
}
type Counts = { images: number; labels: number };
interface FitView {
  op: string;
  opinions: Opinion[]; // whose boxes are compared, the basis first
  choices: Opinion[]; // the others there are
  chosen: boolean;
  judging: { done: number; total: number } | null;
  images: number | null; // (null while the images are first looked at)
  labels: number | null;
  let_be: number | null;
  apart: (Counts & Record<FitApart, number>) | null;
  sure: (Counts & { level: number; name: string })[] | null;
  levels: [number, number][] | null;
  rule: { fit_conf: number; fit_same: number; fit_off: number; fit_levels: string; fit_apart: boolean; others: string };
  defaults: { fit_conf: number; fit_same: number; fit_off: number };
}
type Asked = Partial<FitView["rule"]>;

/** The check of one evaluation on a version, and what is asked of it here. ``nudge``: read again (labels were saved). */
export function useFit(releaseId: string, op: string, on: boolean, nudge: unknown, onReady: () => void) {
  const [asked, setAsked] = useState<Asked>({});
  // who else is asked and the levels are another basis's: they go with it, the thresholds stay
  useEffect(() => setAsked(({ fit_conf, fit_same, fit_off }) => clean({ fit_conf, fit_same, fit_off })), [op]);
  const params = (into: URLSearchParams) => {
    for (const [key, value] of Object.entries(asked)) if (value !== undefined && value !== "" && value !== false) into.set(key, String(value));
  };
  const query = (() => {
    const text = new URLSearchParams({ suspect: op });
    params(text);
    return text.toString();
  })();
  const [waiting, setWaiting] = useState(false);
  const { data, error } = usePolling(
    () => (on && op ? api<FitView>(`/releases/${releaseId}/qa/fit?${query}`) : Promise.resolve(null)),
    waiting ? 2000 : 0,
    [releaseId, query, on, nudge],
  );
  const judging = Boolean(data?.judging);
  const was = useRef(false);
  useEffect(() => {
    setWaiting(judging);
    if (was.current && !judging) onReady(); // the list was of what had been looked at so far
    was.current = judging;
  }, [judging]);
  return { view: data && data.op === op ? data : null, error, asked, ask: (more: Asked) => setAsked((a) => clean({ ...a, ...more })), params, key: JSON.stringify(asked) };
}
export type Fit = ReturnType<typeof useFit>;

const clean = (a: Asked): Asked => Object.fromEntries(Object.entries(a).filter(([, v]) => v !== undefined && v !== "" && v !== false));
const percent = (v: number) => `${+(v * 100).toFixed(1)}%`;
const kindsOf = (view: FitView) => new Set(view.opinions.flatMap((o) => o.kinds)).size;

function trust(view: FitView) {
  const least = Math.min(...[...view.rule.fit_levels].map(Number));
  if (least >= 3) return { level: "high" as const, why: "세 종류의 모델이 같은 박스를 그린 것만 셉니다" };
  if (least === 2) return { level: "mid" as const, why: "두 종류의 모델이(또는 같은 종류 둘이 확신하며) 같은 박스를 그린 것부터 셉니다" };
  return { level: "low" as const, why: "모델 하나만 그린 것도 셉니다: 모델이 틀렸을 때도 많으니 보고 판단하세요" };
}

/** Among 검수's cards. ``waiting``: no model has checked the version yet. */
export function FitCard({ fit, active, waiting, going, onPick, onGear }: { fit: Fit; active: boolean; waiting: boolean; going: string; onPick: (e: React.MouseEvent) => void; onGear: () => void }) {
  const { view } = fit;
  const count = view?.images ?? null;
  const moved = Boolean(view && (Object.keys(view.defaults) as (keyof FitView["defaults"])[]).some((k) => view.rule[k] !== view.defaults[k])) || Object.keys(fit.asked).length > 0;
  const words = waiting
    ? going || "모델이 있어야 셉니다. 눌러서 모델로 검사"
    : view?.judging
      ? `모델들의 박스와 맞춰 보는 중 ${view.judging.done.toLocaleString()} / ${view.judging.total.toLocaleString()}장`
      : view && view.opinions.length < 2
        ? `${FIT.hint}. 지금은 모델 하나만 보고 셈: 다른 모델로도 검사하면 확실해짐`
        : FIT.hint;
  const button = (
    <button className={`check-card model-check ${active ? "active" : ""} ${count ? "" : "zero"} ${waiting ? "waiting" : ""}`} onClick={onPick} title={FIT.hint}>
      <span className="check-count">{waiting ? <Icon name={going ? "clock" : "box"} size={18} /> : (count?.toLocaleString() ?? "…")}</span>
      <span className="check-body">
        <span className="check-title">{FIT.title}</span>
        <span className="muted small">{words}</span>
        <span className="check-meta">
          {view && !waiting && <TrustTag {...trust(view)} />}
          {view?.sure?.map((s) =>
            s.images > 0 ? (
              <span key={s.level} className={`tag fit-level level-${s.level}`} title={`${LEVELS[s.level].about}: 이미지 ${s.images.toLocaleString()}장`}>
                {s.name} {s.images.toLocaleString()}
              </span>
            ) : null,
          )}
        </span>
      </span>
    </button>
  );
  if (waiting || !view) return button;
  return (
    <div className="check-card-wrap">
      {button}
      <button className={`icon-btn card-gear ${moved ? "moved" : ""}`} onClick={onGear} title="비교할 모델과 기준 설정" aria-label={`${FIT.title} 설정`}>
        <Icon name="settings" size={14} />
      </button>
    </div>
  );
}

/** Above the images: whose boxes the labels are held against, how sure they are to be, and what is set apart. */
export function FitBar({ fit, onGear }: { fit: Fit; onGear: () => void }) {
  const { view, ask } = fit;
  if (!view) return null;
  const on = view.rule.fit_levels;
  const toggle = (level: string) => {
    const next = [..."321"].filter((n) => (n === level ? !on.includes(n) : on.includes(n))).join("");
    if (next) ask({ fit_levels: next }); // at least one stays
  };
  const apart = view.apart;
  const why = apart ? (Object.keys(APART) as FitApart[]).filter((k) => apart[k] > 0) : [];
  return (
    <div className="fit-bar small">
      <span className="fit-who">
        <strong>{view.opinions.map((o) => o.name).join(" · ")}</strong>
        <span className="muted">{view.opinions.length > 1 ? `의 박스를 함께 봄 (모델 ${kindsOf(view) || 1}종류)` : " 하나만 보고 찾음"}</span>{" "}
        <button className="link small" onClick={onGear}>
          바꾸기
        </button>
      </span>
      {view.sure && (
        <span className="fit-levels" role="group" aria-label="얼마나 확실한 것을 볼지">
          {view.sure.map((s) => (
            <button key={s.level} className={`chip ${on.includes(String(s.level)) ? "active" : ""}`} aria-pressed={on.includes(String(s.level))} onClick={() => toggle(String(s.level))} title={LEVELS[s.level].about}>
              {on.includes(String(s.level)) && <Icon name="check" size={12} />} {s.name} <span className="num">{s.images.toLocaleString()}</span>
            </button>
          ))}
        </span>
      )}
      {apart && (apart.images > 0 || view.rule.fit_apart) && (
        <label className="check inline-check" title={why.map((k) => `${APART[k].name} 라벨 ${apart[k].toLocaleString()}개: ${APART[k].about}`).join("\n")}>
          <input type="checkbox" checked={view.rule.fit_apart} onChange={(e) => ask({ fit_apart: e.target.checked })} />
          <span>
            따로 둔 것도 <span className="muted">{apart.images.toLocaleString()}장 · {why.map((k) => APART[k].name).join(", ")}</span>
          </span>
        </label>
      )}
    </div>
  );
}

/** A threshold's slider; what it says follows once it rests. */
function Threshold({ label, about, value, min, max, step, shown, onChange }: { label: string; about: string; value: number; min: number; max: number; step: number; shown: string; onChange: (v: number) => void }) {
  return (
    <label className="rule-threshold fit-threshold">
      <span className="small" title={about}>
        {label}
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} aria-label={label} />
      <strong className="num">{shown}</strong>
    </label>
  );
}

const SOURCE: Record<Opinion["source"], string> = { eval: "평가", autolabel: "오토라벨", labeler: "오토라벨" };

/** The gear: whose boxes are compared, how far off a side counts, and when boxes are the same. */
export function FitSettings({ fit, onClose }: { fit: Fit; onClose: () => void }) {
  const view = fit.view;
  const rule = view?.rule;
  const [now, setNow] = useState({ fit_off: rule?.fit_off ?? 0.06, fit_same: rule?.fit_same ?? 0.05, fit_conf: rule?.fit_conf ?? 0.9 });
  useEffect(() => {
    if (!rule || (now.fit_off === rule.fit_off && now.fit_same === rule.fit_same && now.fit_conf === rule.fit_conf)) return;
    const timer = window.setTimeout(() => {
      const moved = (k: keyof typeof now) => (now[k] === view.defaults[k] ? undefined : now[k]);
      fit.ask({ fit_off: moved("fit_off"), fit_same: moved("fit_same"), fit_conf: moved("fit_conf") });
    }, 350);
    return () => window.clearTimeout(timer);
  }, [now]);
  if (!view || !rule) return null;
  const with_ = new Set(view.opinions.map((o) => o.id));
  const pickOther = (id: string) => {
    const next = view.choices.filter((o) => (o.id === id ? !with_.has(id) : with_.has(o.id))).map((o) => o.id);
    fit.ask({ others: next.join(",") || "none", fit_levels: undefined });
  };
  const line = (o: Opinion) => (
    <>
      <strong className="ellipsis" title={o.name}>
        {o.name}
      </strong>
      <span className="tag">{o.kinds.join(" + ") || "종류 모름"}</span>
      <span className="muted small">
        {SOURCE[o.source]}
        {o === view.opinions[0] ? ` · 이미지 ${o.images.toLocaleString()}장` : ` · 같은 이미지 ${o.images.toLocaleString()}장`} · {timeAgo(o.created_at)}
      </span>
    </>
  );
  const isDefault = (Object.keys(view.defaults) as (keyof typeof now)[]).every((k) => now[k] === view.defaults[k]);
  return (
    <Modal title={`${FIT.title} · 설정`} onClose={onClose}>
      <p className="muted small">
        모델들이 그린 박스의 변마다 가운데 값을 기준으로, 라벨의 네 변을 하나씩 견줍니다. 한 변만 어긋나도 셉니다. 바꾸면 카드와 이미지 목록이 바로 다시
        세어집니다(이 화면에서만).
      </p>
      <h4 className="fit-head">함께 볼 모델</h4>
      <div className="fit-opinions">
        <div>
          <Icon name="check" size={13} /> {line(view.opinions[0])} <span className="muted small">기준</span>
        </div>
        {view.choices.map((o) => (
          <label key={o.id} className="check">
            <input type="checkbox" checked={with_.has(o.id)} onChange={() => pickOther(o.id)} />
            {line(o)}
          </label>
        ))}
      </div>
      <p className="muted small">
        {view.choices.length === 0
          ? "이 이미지들을 본 다른 모델이 없습니다. 다른 종류의 모델로도 검사하거나 오토라벨을 돌리면 여기에 나옵니다. "
          : "모델의 수보다 종류가 중요합니다: 같은 종류의 모델은 같은 실수를 합니다. "}
        <strong>확실</strong>은 세 종류, <strong>유력</strong>은 두 종류(또는 확신하는 같은 종류 둘)가 같은 박스를 그린 것, <strong>참고</strong>는 확신하는 모델
        하나뿐인 것입니다.{" "}
        {view.chosen && (
          <button type="button" className="link small" onClick={() => fit.ask({ others: undefined, fit_levels: undefined })}>
            알아서 고르기
          </button>
        )}
      </p>
      <h4 className="fit-head">기준</h4>
      <CheckPicture check="fit" value={now.fit_off} />
      <Threshold label="변이 이만큼 넘게 어긋나면 셈" about="물체의 가로나 세로에 대한 비율입니다. 3픽셀까지는 봐줍니다" value={now.fit_off} min={0.04} max={0.3} step={0.01} shown={percent(now.fit_off)} onChange={(v) => setNow({ ...now, fit_off: v })} />
      {view.levels && (
        <table className="threshold-levels small">
          <tbody>
            <tr>
              <th>기준별 이미지 수</th>
              {view.levels.map(([level, count]) => (
                <td key={level}>
                  <button className={`level ${level === rule.fit_off ? "on" : ""}`} onClick={() => setNow({ ...now, fit_off: level })}>
                    <span className="muted">{percent(level)}</span>
                    <strong className="num">{count.toLocaleString()}</strong>
                  </button>
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      )}
      <Threshold label="모델들이 이만큼 안에서 그리면 같은 박스" about="물체의 가로나 세로에 대한 비율입니다. 2픽셀까지는 봐줍니다" value={now.fit_same} min={0.01} max={0.1} step={0.01} shown={percent(now.fit_same)} onChange={(v) => setNow({ ...now, fit_same: v })} />
      <Threshold label="모델 하나만 있을 때 이 신뢰도 이상만 셈" about="한 종류의 모델만 있을 때 씁니다" value={now.fit_conf} min={0.5} max={0.99} step={0.01} shown={`${now.fit_conf.toFixed(2)} 이상`} onChange={(v) => setNow({ ...now, fit_conf: v })} />
      {view.judging && (
        <p className="muted small num">
          맞춰 보는 중 {view.judging.done.toLocaleString()} / {view.judging.total.toLocaleString()}장
        </p>
      )}
      <div className="modal-actions">
        {!isDefault && (
          <button type="button" className="push-left" onClick={() => setNow({ ...view.defaults })}>
            기본값으로
          </button>
        )}
        <button type="button" className="primary" onClick={onClose}>
          닫기
        </button>
      </div>
    </Modal>
  );
}

// ---- in the picture view -----------------------------------------------------------------------------------------

/** What the check says of one label (``Flagged``'s lists, at its place). */
export interface FitFound {
  level: number;
  off: number; // how far its worst side is off, a share of the object's width or height
  who: string[]; // the models that draw the box alike
  apart: FitApart[];
}
export function fitFound(f: { level?: number[]; off?: number[]; who?: number[][]; names?: string[]; apart?: string[][] }, j: number): FitFound | undefined {
  if (!f.level) return undefined;
  return { level: f.level[j], off: f.off?.[j] ?? 0, who: (f.who?.[j] ?? []).map((n) => f.names?.[n] ?? ""), apart: (f.apart?.[j] ?? []) as FitApart[] };
}

export function FitTag({ found }: { found: FitFound }) {
  return (
    <span className={`tag fit-level level-${found.level}`} title={`${LEVELS[found.level]?.about ?? ""}\n${found.who.join(" · ")}`}>
      {LEVELS[found.level]?.name}
    </span>
  );
}

export function FitLines({ found, sides }: { found: FitFound; sides: string[] }) {
  return (
    <>
      <span className="muted small qa-inside num">라벨이 {sides.join(" · ") || "모델 박스와 같음"}</span>
      {found.apart.map((k) => (
        <span key={k} className="small qa-inside qa-covers">
          {APART[k].name}: {APART[k].about}
        </span>
      ))}
    </>
  );
}
