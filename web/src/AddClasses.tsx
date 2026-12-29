import { type FormEvent, useState } from "react";
import { api } from "./api";
import type { LabelClass, ReleaseInfo } from "./catalogTypes";
import { Modal } from "./ui";
import "./addClasses.css";

/** What the Hub says of classes added: they are in the dataset's work in progress. */
export interface AddedClasses {
  release_id: string; // the work in progress
  added: string[];
  classes: LabelClass[];
}

export const classNames = (text: string) => [...new Set(text.split(/[,\n]/).map((c) => c.trim()).filter(Boolean))];

export const postClasses = (releaseId: string, names: string[]) =>
  api<AddedClasses>(`/releases/${releaseId}/classes`, { body: { names } });

/** Names of new classes and a button, on one line: in the label editor and the window below. */
export function AddClassesLine({ first, start = "", onAdd }: { first: boolean; start?: string; onAdd: (names: string[]) => Promise<void> }) {
  const [text, setText] = useState(start);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const names = classNames(text);
  const add = async () => {
    if (!names.length || busy) return;
    setBusy(true);
    setError("");
    try {
      await onAdd(names);
      setText("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="add-classes">
      <div className="input-with-button">
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            e.stopPropagation(); // the editor's own keys (1–9, H …)
            if (e.key !== "Enter" || e.nativeEvent.isComposing) return;
            e.preventDefault();
            void add();
          }}
          placeholder={first ? "예: car, person" : "더할 클래스 이름"}
          aria-label="더할 클래스 이름"
        />
        <button type="button" className="small" disabled={!names.length || busy} onClick={() => void add()}>
          {busy ? "더하는 중…" : "더하기"}
        </button>
      </div>
      {error && <div className="small bad-text">{error}</div>}
    </div>
  );
}

/** Adding classes to a dataset, from its version screen: they go into the work in progress, which opens. */
export function AddClassesDialog({ release, onClose }: { release: ReleaseInfo; onClose: () => void }) {
  const done = (release.stats.states?.labelled ?? 0) + (release.stats.states?.background ?? 0);
  const first = release.label_space.classes.length === 0;
  return (
    <Modal title="클래스 더하기" onClose={onClose}>
      <form onSubmit={(e: FormEvent) => e.preventDefault()}>
        <p className="muted">
          {release.dataset.name}의 <strong>작업 중</strong>에 더합니다. 이 버전은 바뀌지 않고, 확정하면 새 버전에 들어갑니다. 여러 개는 쉼표로
          나눕니다.
        </p>
        {!first && done > 0 && (
          <div className="notice compact">
            이미 본 이미지 {done.toLocaleString()}장은 새 클래스를 찾아본 적이 없습니다. 그 이미지를 다시 보고 저장할 때까지, 새 클래스를 함께 쓰는
            학습에서는 빠집니다. 예전 클래스만 고른 학습에는 그대로 들어갑니다.
          </div>
        )}
        <AddClassesLine
          first={first}
          onAdd={async (names) => {
            const made = await postClasses(release.id, names);
            onClose();
            window.location.hash = `#/datasets/${made.release_id}/classes`;
          }}
        />
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            닫기
          </button>
        </div>
      </form>
    </Modal>
  );
}

/** On a version without a class: nothing can be labelled yet, and where to put that right. */
export function NoClasses({ release, onAdd }: { release: ReleaseInfo; onAdd: () => void }) {
  if (release.label_space.classes.length > 0 || release.status === "building") return null;
  return (
    <div className="notice no-classes">
      <span>
        <strong>클래스가 없어 아직 라벨을 달 수 없습니다.</strong>{" "}
        {release.fixable
          ? "찾을 것의 이름을 더하세요. 오토라벨 모듈의 결과를 새 버전으로 만들면 그 라벨 이름이 클래스가 됩니다."
          : "클래스는 최신 버전이나 작업 중에서 더합니다."}
      </span>
      {release.fixable && (
        <button type="button" className="small" onClick={onAdd}>
          클래스 더하기
        </button>
      )}
    </div>
  );
}
