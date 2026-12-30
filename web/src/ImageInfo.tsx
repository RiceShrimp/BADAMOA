import { useState } from "react";
import { apiUpload } from "./api";
import type { InfoListed, ReleaseInfo, ReleaseStats } from "./catalogTypes";
import { Modal } from "./ui";

const n = (v: number | undefined) => (v ?? 0).toLocaleString();
const FIELD: Record<string, string> = { camera: "카메라", site: "사이트", taken_at: "찍은 때", label_source: "라벨 출처", frame_ms: "영상 속 시각" };
const fieldWords = (fields: string[]) => fields.map((f) => FIELD[f] ?? f).join(" · ");

function problems(said: InfoListed | null | undefined): string[] {
  if (said?.not_read)
    return [
      `서버의 MOA(${said.not_read})가 이미지 정보 목록(image_info.csv)을 읽을 줄 모릅니다. 폴더에 그 파일이 있으면 서버의 MOA를 업데이트하고 다시 가져오거나, 이미지 탭의 "이미지 정보 넣기"로 넣으세요.`,
    ];
  return said?.words ?? [];
}

const Lines = ({ lines }: { lines: string[] }) => (
  <ul className="small">
    {lines.map((line) => (
      <li key={line}>{line}</li>
    ))}
  </ul>
);

/** Under an import that ended: what of the folder's list did not go in. */
export function InfoProblems({ said }: { said: InfoListed | null | undefined }) {
  const lines = said?.not_read ? [] : problems(said); // (an old node is told of on the version)
  if (lines.length === 0) return null;
  return (
    <details className="video-bad small" open>
      <summary>이미지 정보 목록에서 알릴 것</summary>
      <Lines lines={lines} />
    </details>
  );
}

export const infoProblems = (stats: ReleaseStats): boolean => problems(stats.info_list).length > 0;

/** On a version imported from a folder: what its list of cameras, sites … gave. */
export function InfoRecord({ stats }: { stats: ReleaseStats }) {
  const said = stats.info_list;
  if (!said) return null;
  const lines = problems(said);
  const head = said.not_read ? "이미지 정보 목록을 읽지 못함" : `image_info.csv에서 이미지 ${n(said.images)}장의 정보`;
  return (
    <details className="card fold" open={lines.length > 0 && !said.not_read}>
      <summary>
        {head}
        {lines.length > 0 && !said.not_read ? " · 알릴 것 있음" : ""}
      </summary>
      {lines.length > 0 ? <Lines lines={lines} /> : <p className="muted small">폴더의 목록이 모두 들어갔습니다.</p>}
    </details>
  );
}

/** In the import window: the list a folder comes with, before anything is imported. */
export function InfoSurvey({
  found,
  skip,
  onSkip,
}: {
  found?: { images?: number; fields?: string[]; bad?: number; error?: string };
  skip: boolean;
  onSkip: (skip: boolean) => void;
}) {
  if (!found) return null;
  return (
    <>
      {found.error && !skip ? (
        <div className="error">{found.error}</div>
      ) : (
        <span className="muted small field-hint">
          {skip
            ? "이미지 정보 목록(image_info.csv)은 넣지 않습니다. 등록한 뒤 이미지 탭의 \"이미지 정보 넣기\"로 넣을 수 있습니다."
            : `이미지 정보 목록(image_info.csv)이 있습니다: ${n(found.images)}줄, ${fieldWords(found.fields ?? [])}. 라벨과 함께 넣습니다.${
                found.bad ? ` 읽지 못하는 값 ${n(found.bad)}개는 넣지 못합니다.` : ""
              }`}
        </span>
      )}
      <label className="check inline-check small">
        <input type="checkbox" checked={skip} onChange={(e) => onSkip(e.target.checked)} />
        이미지 정보 목록은 빼고 가져오기
      </label>
    </>
  );
}

interface PutInfo extends InfoListed {
  changed: number; // images something is new for
  fields: Record<string, number>; // how many images get each
}

/** Cameras, sites … of a version's images from a file, onto the images registered before. */
export function PutInfoDialog({ release, onClose, onDone }: { release: ReleaseInfo; onClose: () => void; onDone: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [seen, setSeen] = useState<PutInfo | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [done, setDone] = useState(false);
  const send = async (picked: File, dry: boolean) => {
    setBusy(dry ? "목록을 이미지와 맞춰 보는 중…" : "넣는 중…");
    setError("");
    try {
      const got = await apiUpload<PutInfo>(`/releases/${release.id}/info?dry_run=${dry}`, picked, "application/octet-stream");
      setSeen(got);
      if (!dry) {
        setDone(true);
        onDone();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  };
  const fields = Object.entries(seen?.fields ?? {}).map(([f, count]) => `${FIELD[f] ?? f} ${n(count)}장`);
  return (
    <Modal title="이미지 정보 넣기" onClose={onClose} plain={done}>
      <p className="muted">
        이미지마다의 카메라 · 사이트 · 찍은 때 · 라벨 출처를 CSV 파일로 넣습니다. 라벨과 버전은 바뀌지 않고, 같은 이미지가 있는 다른 버전에도 함께
        보입니다.
      </p>
      <ol className="small put-info-steps">
        <li>
          이미지 탭의 <strong>목록 받기 → CSV</strong>를 받아 엑셀에서 camera · site · taken_at · label_source 열을 채웁니다. 직접 만든다면 첫 줄을{" "}
          <code className="mono">file,camera,site,taken_at,label_source</code>로 적습니다(필요한 열만).
        </li>
        <li>빈 칸은 지금 값을 그대로 두고, 값을 지우려면 - 하나만 적습니다. 찍은 때는 2026-05-01 13:20:00처럼 적습니다.</li>
        <li>CSV로 저장해 여기서 고릅니다. 넣기 전에 몇 장이 맞는지 먼저 보여 줍니다.</li>
      </ol>
      <label>
        파일
        <input
          type="file"
          accept=".csv,.json,.txt,.tsv"
          disabled={Boolean(busy)}
          onChange={(e) => {
            const picked = e.target.files?.[0] ?? null;
            setFile(picked);
            setSeen(null);
            setDone(false);
            setError("");
            if (picked) void send(picked, true);
          }}
        />
      </label>
      {busy && <div className="notice">{busy}</div>}
      {seen && !busy && (
        <div className={`notice ${done ? "ok" : ""}`}>
          {done
            ? `이미지 ${n(seen.changed)}장에 넣었습니다.`
            : seen.changed
              ? `${n(seen.rows)}줄 가운데 이미지 ${n(seen.images)}장과 맞았고, ${n(seen.changed)}장이 새로워집니다.`
              : `이미지 ${n(seen.images)}장과 맞았지만 새로운 것이 없습니다.`}
          {fields.length > 0 && <div className="small">{fields.join(" · ")}</div>}
          {(seen.words?.length ?? 0) > 0 && <Lines lines={seen.words ?? []} />}
        </div>
      )}
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button type="button" onClick={onClose}>
          {done ? "닫기" : "취소"}
        </button>
        {!done && (
          <button type="button" className="primary" disabled={!file || !seen?.changed || Boolean(busy)} onClick={() => file && void send(file, false)}>
            넣기
          </button>
        )}
      </div>
    </Modal>
  );
}
