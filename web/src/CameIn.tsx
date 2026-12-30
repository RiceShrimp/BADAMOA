import { useState } from "react";
import { api, downloadFile } from "./api";
import { SPLIT_LABEL } from "./catalogTypes";
import { Icon, usePolling } from "./ui";
import "./cameIn.css";

/** Something of an import a person should know, with the first files it is about ([path in the folder, what is wrong]). */
export interface CameInLine {
  kind: string; // unread · lines · class · list · split · broken · missing · outside · twice · carried · not_told
  text: string;
  files?: [string, string][];
}

/** How an import came in: the same in its list, its version, the API and MCP. */
export interface CameInSaid {
  items: number;
  states: Record<string, number>;
  splits: Record<string, number>; // "none": not split
  no_label: Record<string, number>; // images whose folder had no label file, by what they are now
  lines: CameInLine[];
  files: number; // how many files the list has
  turned?: { images: number; by: string; at: string }; // those without a label file were made images to label here
}

export interface CameInView extends CameInSaid {
  imported: boolean;
  /** Where changing what those images are goes: this version while nothing uses it, else the work in progress. */
  place?: { where: "here" | "draft" | ""; why: string; users: string[]; turned?: number; draft_id?: string };
}

/** A long path with its middle left out: names of one folder differ at their end. */
const short = (file: string) => (file.length > 52 ? `${file.slice(0, 18)}…${file.slice(-33)}` : file);

const n = (v: number | undefined) => (v ?? 0).toLocaleString();

/** 라벨 있음 30 · 배경 6 · 아직 안 함 3 */
export const stateWords = (said: CameInSaid) =>
  `라벨 있음 ${n(said.states.labelled)} · 배경 ${n(said.states.background)} · 아직 안 함 ${n(said.states.unlabelled)}`;

/** In a list of imports: the counts, and what to know of it under a fold. */
export function CameInShort({ said }: { said?: CameInSaid | null }) {
  if (!said) return null;
  return (
    <div className="small came-in-short">
      <span className="muted">
        {stateWords(said)}
        {(said.no_label.background ?? 0) > 0 && ` (배경 중 ${n(said.no_label.background)}장은 라벨 파일이 없음)`}
      </span>
      {said.lines.length > 0 && (
        <details>
          <summary>알릴 것 {said.lines.length}가지</summary>
          <Lines lines={said.lines} />
        </details>
      )}
    </div>
  );
}

function Lines({ lines, onClasses, onSplit }: { lines: CameInLine[]; onClasses?: () => void; onSplit?: () => void }) {
  return (
    <ul className="came-in-lines">
      {lines.map((line) => (
        <li key={line.text}>
          {line.text}
          {line.kind === "class" && onClasses && (
            <button type="button" className="link small" onClick={onClasses}>
              클래스 고치기
            </button>
          )}
          {line.kind === "split" && onSplit && (
            <button type="button" className="link small" onClick={onSplit}>
              split 나누기
            </button>
          )}
          {line.files && (
            <div className="came-in-files">
              {line.files.slice(0, 3).map(([file, detail]) => (
                <div key={file} title={`${file}\n${detail}`}>
                  <span className="mono">{short(file)}</span>
                  {detail && <span className="muted">{detail}</span>}
                </div>
              ))}
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}

/** What came in, on the import's last page and on the version it made: label states, splits, what could not be read,
 * and the images whose folder had no label file, to be made images to label. ``counts``: also the numbers (the version's
 * screen has them already). */
export function CameIn({
  releaseId,
  name,
  counts = false,
  onChanged,
  onClasses,
  onSplit,
}: {
  releaseId: string;
  name: string; // the dataset and version, for the file's name
  counts?: boolean;
  onChanged?: () => void;
  onClasses?: () => void;
  onSplit?: () => void;
}) {
  const { data: said, refresh } = usePolling(() => api<CameInView>(`/releases/${releaseId}/came-in`), 0, [releaseId]);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  if (!said?.imported) return null;

  const turn = async (to: "unlabelled" | "background") => {
    setBusy("turn");
    setError("");
    try {
      await api(`/releases/${releaseId}/no-label`, { body: { to } });
      await refresh();
      onChanged?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };
  const list = async () => {
    setBusy("list");
    setError("");
    try {
      await downloadFile(`/releases/${releaseId}/import-notes?format=csv`, `${name}-가져오기-알림.csv`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };

  const background = said.no_label.background ?? 0;
  const place = said.place;
  const inDraft = place?.turned ?? 0;
  const body = (
    <>
      {counts && (
        <div className="came-in-counts">
          {(["labelled", "background", "unlabelled"] as const).map((state) => (
            <span key={state}>
              <span className="muted small">{{ labelled: "라벨 있음", background: "배경", unlabelled: "아직 안 함" }[state]}</span>
              <strong>{n(said.states[state])}</strong>
            </span>
          ))}
          <i aria-hidden />
          {["train", "val", "test", "none"].map((split) => (
            <span key={split} className={said.splits[split] ? "" : "zero"}>
              <span className="muted small">{split === "none" ? SPLIT_LABEL[""] : split}</span>
              <strong>{n(said.splits[split])}</strong>
            </span>
          ))}
        </div>
      )}
      {said.turned ? (
        <div className="notice compact came-in-empty">
          <span>라벨 파일이 없던 이미지 {n(said.turned.images)}장을 배경에서 &quot;아직 안 함&quot;(라벨할 이미지)으로 바꿨습니다.</span>
          {place?.where === "here" && (
            <button type="button" className="small" disabled={Boolean(busy)} onClick={() => void turn("background")}>
              배경으로 되돌리기
            </button>
          )}
        </div>
      ) : inDraft > 0 ? (
        <div className="notice compact came-in-empty">
          <span>
            라벨 파일이 없던 이미지 {n(inDraft)}장을 작업 중에서 &quot;아직 안 함&quot;(라벨할 이미지)으로 바꿨습니다. 이 버전은 그대로입니다.
          </span>
          <span className="came-in-actions">
            <a className="btn small" href={`#/datasets/${place?.draft_id}`}>
              작업 중 열기
            </a>
            <button type="button" className="small" disabled={Boolean(busy)} onClick={() => void turn("background")}>
              배경으로 되돌리기
            </button>
          </span>
        </div>
      ) : (
        background > 0 && (
          <div className="notice compact came-in-empty">
            <span>
              배경 {n(said.states.background)}장 중 {n(background)}장은 <strong>라벨 파일이 없어서</strong> 배경(찾을 물체 없음)으로 넣었습니다. 모델은 이
              이미지에 아무것도 없다고 배웁니다.
              {place?.where === "draft" && (
                <span className="muted small">
                  {" "}
                  이 버전은 이미 쓰여({place.users.join(" · ")}) 바뀌지 않습니다. 누르면 작업 중에 넣습니다.
                </span>
              )}
              {place?.where === "" && <span className="muted small"> {place.why}</span>}
            </span>
            {place?.where !== "" && (
              <button type="button" className="small" disabled={Boolean(busy)} onClick={() => void turn("unlabelled")}>
                {busy === "turn" ? "바꾸는 중…" : "배경이 아니라 라벨할 이미지예요"}
              </button>
            )}
          </div>
        )
      )}
      {error && <div className="error">{error}</div>}
      {said.lines.length > 0 && <Lines lines={said.lines} onClasses={onClasses} onSplit={onSplit} />}
      {said.files > 0 && (
        <button type="button" className="ghost-btn" disabled={Boolean(busy)} onClick={() => void list()}>
          <Icon name="download" size={13} /> {busy === "list" ? "목록 만드는 중…" : `파일 ${n(said.files)}개 목록 받기 (CSV)`}
        </button>
      )}
    </>
  );
  if (counts) return <div className="came-in">{body}</div>;
  if (!said.lines.length && !background && !said.turned && !inDraft) return null; // the numbers above say it all
  return (
    <details className="card fold came-in-card" open>
      <summary>
        가져온 결과{said.lines.length > 0 && <span className="muted"> · 알릴 것 {said.lines.length}가지</span>}
      </summary>
      <div className="came-in">{body}</div>
    </details>
  );
}
