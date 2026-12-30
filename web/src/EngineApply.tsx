import { useState } from "react";
import { postClasses } from "./AddClasses";
import { type Applied, type EngineRunInfo, count, message } from "./engine";
import { Icon } from "./ui";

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
