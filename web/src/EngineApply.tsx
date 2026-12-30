import { type ReactNode, useState } from "react";
import { postClasses } from "./AddClasses";
import { type Applied, type EngineRunInfo, callModule, count, message } from "./engine";
import { Icon, timeAgo } from "./ui";

const NAME_MAX = 64; // letters in a version's name (the Hub's limit)

/** Labels that were there and nobody could name: what becomes of them on each way into the dataset. */
const unnamedSays = (n: number | undefined, as: "draft" | "version") =>
  n ? `이름을 정하지 못한 기존 라벨 ${count(n)}개는 ${as === "version" ? "가릴 곳으로" : "원래 이름 그대로"} 둡니다.` : "";
const paintedSays = (n: number | undefined) => (n ? `${count(n)}장은 애매한 곳을 회색으로 칠해 학습합니다. 원본 이미지는 그대로입니다.` : "");

/** What went into the dataset, with the way there. */
export function AppliedNote({ done, onClose }: { done: Applied; onClose: () => void }) {
  const left = done.version
    ? ` 결과가 없는 이미지 ${count(done.skipped)}장은 라벨 안 함으로 두었습니다.`
    : ` 사람이 고쳤거나 결과가 없는 이미지 ${count(done.skipped)}장은 건드리지 않았습니다.`;
  return (
    <div className="notice ok module-applied" role="status">
      <span>
        {done.version ? `새 버전 ${done.version}을(를) 만들었습니다` : "작업 중에 넣었습니다"}: 이미지 {count(done.images)}장 · 라벨 {count(done.labels)}개.
        {done.unchanged ? ` 그대로인 이미지 ${count(done.unchanged)}장.` : ""}
        {done.skipped ? left : ""} {unnamedSays(done.unnamed, done.version ? "version" : "draft")} {paintedSays(done.painted)}
      </span>
      <a className="btn small" href={`#/datasets/${done.release}`}>
        데이터셋에서 보기
      </a>
      <button className="icon-btn" onClick={onClose} aria-label="닫기">
        <Icon name="x" size={13} />
      </button>
    </div>
  );
}

export interface Missing {
  run: string;
  release: string; // where the classes are added: the work in progress, or the version it will be made of
  classes: string[];
}

export function missingOf(run: EngineRunInfo): Missing | null {
  const found = run.blocked?.missing;
  return found ? { run: run.id, ...found } : null;
}

/** A result with labels the dataset has no class for: they can be added right here (``AddClasses``), and then it
 * goes into the work in progress. */
export function MissingClasses({ missing, onAdded }: { missing: Missing; onAdded: () => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const add = async () => {
    setBusy(true);
    setError("");
    try {
      await postClasses(missing.release, missing.classes);
      await onAdded();
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="notice compact module-missing">
      <span>
        이 결과의 라벨 <strong>{missing.classes.join(", ")}</strong>이(가) 데이터셋의 클래스에 없습니다. 작업 중에 클래스를 더하면 결과를 작업
        중에 넣을 수 있습니다. 이 실행이 보지 않은 이미지는 새 클래스를 함께 쓰는 학습에서 빠집니다.
      </span>
      <button type="button" className="small" disabled={busy} onClick={() => void add()}>
        {busy ? "더하는 중…" : "클래스 더하기"}
      </button>
      {error && <span className="small bad-text">{error}</span>}
    </div>
  );
}

/**
 * Putting a finished run into its dataset: into the work in progress, or as a new version, with what will happen and
 * why it cannot be done said before. ``saved``: resolves once every decision made so far is kept.
 */
export function EngineApply({
  module,
  run,
  saved,
  onChanged,
}: {
  module: string;
  run: EngineRunInfo;
  saved: () => Promise<void>;
  onChanged: () => Promise<void>;
}) {
  const [name, setName] = useState(run.name.slice(0, NAME_MAX));
  const [busy, setBusy] = useState<"" | "draft" | "version">("");
  const [done, setDone] = useState<Applied | null>(null);
  const [error, setError] = useState("");
  const why = run.blocked ?? { draft: "", version: "" };
  const missing = missingOf(run);
  const apply = async (as: "draft" | "version") => {
    setBusy(as);
    setError("");
    setDone(null);
    try {
      await saved();
      setDone(await callModule<Applied>(module, "runs.apply", { id: run.id, as, name: name.trim() || run.name.slice(0, NAME_MAX) }));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy("");
      await onChanged();
    }
  };
  const both = why.draft !== "" && why.draft === why.version;
  const way = (as: "draft" | "version", title: string, about: string, note: ReactNode, button: string, extra?: ReactNode) => (
    <div className="engine-way">
      <strong>{title}</strong>
      <span className="muted small">{about}</span>
      {extra}
      {note && <span className="small muted">{note}</span>}
      {!both && why[as] && !(as === "draft" && missing) && <span className="small bad-text">{why[as]}</span>}
      <div>
        <button className={as === "draft" ? "primary" : ""} disabled={busy !== "" || why[as] !== ""} title={why[as] || undefined} onClick={() => void apply(as)}>
          {busy === as ? (as === "draft" ? "넣는 중…" : "만드는 중…") : button}
        </button>
      </div>
    </div>
  );
  return (
    <section className="board-section">
      <h2>
        데이터셋에 넣기 <span className="muted small">아래에서 정한 것까지 함께 들어갑니다</span>
      </h2>
      {done && <AppliedNote done={done} onClose={() => setDone(null)} />}
      {error && <div className="error">넣지 못했습니다. {error}</div>}
      {both && <div className="error">{why.draft}</div>}
      {missing && <MissingClasses missing={missing} onAdded={onChanged} />}
      <div className="card engine-ways">
        {way(
          "draft",
          "작업 중에 넣기",
          "데이터셋의 작업 중 라벨이 바뀝니다. 그 뒤에 사람이 고친 이미지와 이번에 찾지 않은 클래스는 그대로입니다.",
          unnamedSays(run.unnamed, "draft"),
          "작업 중에 넣기",
        )}
        {way(
          "version",
          "새 버전으로 만들기",
          "지금 데이터는 그대로 두고, 이 실행의 라벨 목록이 클래스인 새 버전을 만듭니다.",
          unnamedSays(run.unnamed, "version"),
          "새 버전 만들기",
          <label className="engine-version">
            버전 이름
            <input value={name} maxLength={NAME_MAX} onChange={(e) => setName(e.target.value)} />
            <span className="muted small num">
              {name.length} / {NAME_MAX}자
            </span>
          </label>,
        )}
        {run.painted ? <p className="muted small engine-ways-foot">{paintedSays(run.painted)}</p> : null}
        {(run.applied?.length ?? 0) > 0 && (
          <div className="engine-ways-foot small">
            <span className="eyebrow">넣은 기록</span>
            {[...run.applied!].reverse().map((a, i) => (
              <div key={i} className="muted">
                <a href={`#/datasets/${a.release}`}>{a.as === "version" ? `새 버전 ${a.version ?? ""}` : "작업 중"}</a> · 이미지 {count(a.images)}장 · 라벨{" "}
                {count(a.labels)}개 · {a.by ?? "?"} · {timeAgo(a.at ?? null)}
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
