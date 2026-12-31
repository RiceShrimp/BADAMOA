import { useState } from "react";
import { api } from "./api";
import type { ReleaseInfo } from "./catalogTypes";
import { n } from "./PickData";
import { Badge, Icon, Modal, usePolling } from "./ui";
import "./mixes.css";

/*
 * 원본에서 라벨 가져오기: a dataset put together from others follows their labels, one way. What was fixed, added or removed
 * there since (and made a version) comes into this one's work in progress when asked for; what was fixed here stays its
 * own, and goes into the originals only on purpose.
 */

interface Origin {
  id: string;
  name: string;
  release: string;
  version: string;
  changed: number;
  overlap: number;
  own: number;
}

interface OriginsInfo {
  rule: boolean; // the originals are those of its rule, not to be named by hand
  origins: Origin[];
  images: number; // images whose labels changed there, to take in
  overlap?: number; // … and were fixed here as well
  overlap_examples?: string[];
  own?: number; // images fixed here
  cannot?: number;
  waiting?: { name: string; draft: string; images: number }[]; // fixed there, not a version yet
  blocked?: string;
}

interface PutInto {
  dataset: string;
  name: string;
  images: number;
  draft: string | null;
}

const useOrigins = (releaseId: string) => usePolling(() => api<OriginsInfo>(`/releases/${releaseId}/origins`), 30000, [releaseId]);

const by = (origins: Origin[], kind: "changed" | "own") =>
  origins
    .filter((o) => o[kind] > 0)
    .map((o) => `${o.name} ${n(o[kind])}장`)
    .join(" · ");

/** Over a dataset's images and its checks: the originals' labels changed since. Nothing when there is nothing to take. */
export function OriginsNotice({ release, onTaken }: { release: ReleaseInfo; onTaken?: () => void }) {
  const { data, refresh } = useOrigins(release.id);
  const [taking, setTaking] = useState(false);
  if (release.status === "ready" && !release.fixable) return null; // (an older version: told of on the newest)
  if (!data?.origins) return null;
  const coming = data.images + (data.overlap ?? 0);
  return (
    <>
      {coming > 0 && (
        <div className="notice small origins-notice">
          <span>
            <strong>원본에서 라벨이 바뀐 이미지 {n(coming)}장</strong>
            {by(data.origins, "changed") && ` · ${by(data.origins, "changed")}`}
          </span>
          <button type="button" className="small" onClick={() => setTaking(true)}>
            가져오기
          </button>
        </div>
      )}
      {taking && ( // (it stays to say what came in, when nothing is left to take)
        <TakeDialog
          release={release}
          info={data}
          onClose={() => setTaking(false)}
          onTaken={() => {
            void refresh();
            onTaken?.();
          }}
        />
      )}
    </>
  );
}

function TakeDialog({ release, info, onClose, onTaken }: { release: ReleaseInfo; info: OriginsInfo; onClose: () => void; onTaken: () => void }) {
  const [overlaps, setOverlaps] = useState<"here" | "sources">("here");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [done, setDone] = useState<{ images: number; kept: number; draft: string | null } | null>(null);
  const both = info.overlap ?? 0;
  const coming = info.images + (overlaps === "sources" ? both : 0);
  const take = async () => {
    setSaving(true);
    setError("");
    try {
      setDone(await api(`/releases/${release.id}/origins/take`, { body: { overlaps } }));
      onTaken();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };
  if (done)
    return (
      <Modal title="원본에서 라벨 가져오기" onClose={onClose}>
        <p>
          {done.images > 0
            ? `이미지 ${n(done.images)}장의 라벨을 ${release.dataset.name}의 작업 중에 넣었습니다. 확인한 뒤 버전으로 확정하면 학습에 쓸 수 있습니다.`
            : "새로 넣은 라벨은 없습니다."}
          {done.kept > 0 && ` 겹친 ${n(done.kept)}장은 이 데이터셋에서 고친 라벨을 지켰습니다. 원본이 또 바뀌면 다시 알려 드립니다.`}
        </p>
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            닫기
          </button>
          {done.draft && (
            <a className="btn primary" href={`#/datasets/${done.draft}`} onClick={onClose}>
              작업 중 보기
            </a>
          )}
        </div>
      </Modal>
    );
  return (
    <Modal title="원본에서 라벨 가져오기" onClose={onClose}>
      <p className="muted">
        원본에서 추가 · 삭제 · 수정한 라벨을 {release.dataset.name}의 작업 중에 넣습니다. 이 데이터셋에서 고친 라벨은 그대로 두고, 확정한 버전도 바뀌지 않습니다.
      </p>
      <table className="plain">
        <thead>
          <tr>
            <th>원본</th>
            <th className="right">바뀐 이미지</th>
            <th className="right">겹친 이미지</th>
          </tr>
        </thead>
        <tbody>
          {info.origins
            .filter((o) => o.changed + o.overlap > 0)
            .map((o) => (
              <tr key={o.id}>
                <td>
                  <a href={`#/datasets/${o.release}`}>
                    {o.name} {o.version}
                  </a>
                </td>
                <td className="right num">{n(o.changed)}장</td>
                <td className="right num">{o.overlap ? `${n(o.overlap)}장` : "–"}</td>
              </tr>
            ))}
        </tbody>
      </table>
      {both > 0 && (
        <div className="notice compact mix-fixes">
          <strong>겹친 이미지 {n(both)}장: 원본에서도, 이 데이터셋에서도 고쳤습니다</strong>
          <label className="inline-select">
            <span>어느 쪽</span>
            <select value={overlaps} onChange={(e) => setOverlaps(e.target.value as "here" | "sources")} aria-label="겹친 이미지를 어떻게 할지">
              <option value="here">이 데이터셋에서 고친 라벨 지키기</option>
              <option value="sources">원본의 라벨로 바꾸기</option>
            </select>
          </label>
          {(info.overlap_examples?.length ?? 0) > 0 && <div className="small muted">예: {info.overlap_examples!.join(", ")}</div>}
        </div>
      )}
      {(info.cannot ?? 0) > 0 && <p className="small">이 데이터셋에 없는 클래스가 있어 못 가져오는 이미지가 {n(info.cannot)}장 있습니다. 같은 클래스를 더하면 가져옵니다.</p>}
      <Waiting info={info} />
      {info.blocked && <div className="error">{info.blocked}</div>}
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button type="button" onClick={onClose}>
          취소
        </button>
        <button type="button" className="primary" onClick={() => void take()} disabled={saving || Boolean(info.blocked)}>
          {saving ? "넣는 중…" : coming > 0 ? `작업 중에 가져오기 · ${n(coming)}장` : "이 데이터셋의 라벨 지키기"}
        </button>
      </div>
    </Modal>
  );
}

const Waiting = ({ info }: { info: OriginsInfo }) =>
  info.waiting?.length ? (
    <p className="small">
      아직 확정하지 않은 것:{" "}
      {info.waiting.map((w, at) => (
        <span key={w.draft}>
          {at > 0 && " · "}
          <a href={`#/datasets/${w.draft}`}>{w.name}의 작업 중</a> {n(w.images)}장
        </span>
      ))}
      . 원본에서 버전으로 확정하면 가져올 수 있습니다.
    </p>
  ) : null;

/** On a dataset's 정보: its originals, how the labels stand, taking theirs in, and giving its own back on purpose. */
export function OriginsCard({ release, onTaken }: { release: ReleaseInfo; onTaken?: () => void }) {
  const { data, refresh } = useOrigins(release.id);
  const { data: offers, refresh: again } = usePolling(
    () => api<{ origins: string[]; offered: Offered[] }>(`/datasets/${release.dataset.id}/origins`),
    0,
    [release.dataset.id],
  );
  const [open, setOpen] = useState<"name" | "take" | "give" | null>(null);
  if (!data?.origins || !offers?.offered || (release.status === "ready" && !release.fixable)) return null;
  if (data.origins.length === 0 && offers.offered.length === 0) return null; // it shares no image with any
  const coming = data.images + (data.overlap ?? 0);
  const own = data.own ?? 0;
  return (
    <details className="card fold origins-card" open={coming > 0}>
      <summary>
        원본 데이터셋 {data.origins.length > 0 ? <span className="muted">{data.origins.length}개</span> : <span className="muted">정하지 않음</span>}
        {coming > 0 && <Badge kind="queued">원본에서 바뀐 이미지 {n(coming)}장</Badge>}
      </summary>
      {data.origins.length === 0 ? (
        <p className="muted small">
          이 데이터셋의 이미지가 다른 데이터셋 {offers.offered.length}개에도 있습니다. 여러 데이터셋을 모아 만든 것이면 원본을 정하세요. 그 뒤로 원본에서
          고친 라벨을 여기로 가져올 수 있습니다.
        </p>
      ) : (
        <>
          <p className="muted small">
            원본에서 고친 라벨은 여기로 가져옵니다. 여기서 고친 라벨은 이 데이터셋에만 있고, 원본에는 저절로 들어가지 않습니다.
          </p>
          <ul className="small origins-list">
            {data.origins.map((o) => (
              <li key={o.id}>
                <a href={`#/datasets/${o.release}`}>
                  {o.name} {o.version}
                </a>
                <span className="muted">
                  {[o.changed && `바뀐 이미지 ${n(o.changed)}`, o.overlap && `겹친 이미지 ${n(o.overlap)}`, o.own && `여기서 고친 이미지 ${n(o.own)}`].filter(Boolean).join(" · ") ||
                    "라벨이 같음"}
                </span>
              </li>
            ))}
          </ul>
          <Waiting info={data} />
        </>
      )}
      <div className="recipe-actions">
        {coming > 0 && (
          <button type="button" className="primary" onClick={() => setOpen("take")}>
            <Icon name="download" size={14} /> 원본에서 가져오기
          </button>
        )}
        {!data.rule && (
          <button type="button" className={data.origins.length === 0 ? "primary" : ""} onClick={() => setOpen("name")}>
            {data.origins.length === 0 ? "원본 정하기" : "원본 바꾸기"}
          </button>
        )}
        {own > 0 && (
          <button type="button" className="link small" onClick={() => setOpen("give")} title="이 데이터셋에서 고친 라벨을 원본의 작업 중에도 넣습니다">
            여기서 고친 {n(own)}장을 원본에도 넣기…
          </button>
        )}
      </div>
      {open === "take" && (
        <TakeDialog
          release={release}
          info={data}
          onClose={() => setOpen(null)}
          onTaken={() => {
            void refresh();
            onTaken?.();
          }}
        />
      )}
      {open === "give" && <GiveDialog release={release} onClose={() => setOpen(null)} />}
      {open === "name" && (
        <NameDialog
          release={release}
          named={offers.origins}
          offered={offers.offered}
          onClose={() => setOpen(null)}
          onSaved={() => {
            setOpen(null);
            void refresh();
            void again();
          }}
        />
      )}
    </details>
  );
}

interface Offered {
  id: string;
  name: string;
  version: string;
  shared: number;
  likely: boolean;
}

function NameDialog({ release, named, offered, onClose, onSaved }: { release: ReleaseInfo; named: string[]; offered: Offered[]; onClose: () => void; onSaved: () => void }) {
  const [picked, setPicked] = useState<Set<string>>(() => new Set(named.length ? named : offered.filter((o) => o.likely).map((o) => o.id)));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const save = async () => {
    setSaving(true);
    try {
      await api(`/datasets/${release.dataset.id}/origins`, { method: "PUT", body: { origins: offered.filter((o) => picked.has(o.id)).map((o) => o.id) } });
      onSaved();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setSaving(false);
    }
  };
  return (
    <Modal title="원본 데이터셋 정하기" onClose={onClose}>
      <p className="muted">{release.dataset.name}을 만들 때 이미지를 가져온 데이터셋을 고르세요. 같은 이미지가 있는 데이터셋만 나옵니다. 라벨은 바뀌지 않습니다.</p>
      <ul className="origins-pick">
        {offered.map((o) => (
          <li key={o.id}>
            <label className="check">
              <input
                type="checkbox"
                checked={picked.has(o.id)}
                onChange={() =>
                  setPicked((was) => {
                    const next = new Set(was);
                    if (!next.delete(o.id)) next.add(o.id);
                    return next;
                  })
                }
              />
              <span className="ellipsis">
                {o.name} <span className="muted">{o.version}</span>
              </span>
              <span className="muted small num">같은 이미지 {n(o.shared)}장</span>
            </label>
          </li>
        ))}
      </ul>
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button type="button" onClick={onClose}>
          취소
        </button>
        <button type="button" className="primary" onClick={() => void save()} disabled={saving || (picked.size === 0 && named.length === 0)}>
          {picked.size === 0 && named.length > 0 ? "원본 없음으로 두기" : `원본으로 정하기 · ${picked.size}개`}
        </button>
      </div>
    </Modal>
  );
}

function GiveDialog({ release, onClose }: { release: ReleaseInfo; onClose: () => void }) {
  const path = `/releases/${release.id}/origins/give`;
  const { data: seen } = usePolling(() => api<{ images: number; put_into: PutInto[]; left_out: number; words: string[] }>(path, { body: { dry_run: true } }), 0, [path]);
  const [done, setDone] = useState<PutInto[] | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const give = async () => {
    setSaving(true);
    try {
      setDone((await api<{ put_into: PutInto[] }>(path, { body: {} })).put_into);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };
  const shown = done ?? seen?.put_into ?? [];
  return (
    <Modal title="여기서 고친 라벨을 원본에도 넣기" onClose={onClose}>
      <p className="muted">
        {done
          ? "원본의 작업 중에 넣었습니다. 거기서 확인하고 버전으로 확정하면 원본의 라벨이 됩니다."
          : "원본으로 만든 다른 데이터셋에도 영향을 줍니다. 이 학습에만 맞춘 라벨이면 넣지 마세요. 한 장씩 넣으려면 이미지 보기에서 \"원본에도 넣기\"를 누르세요."}
      </p>
      {!seen && !done && <div className="notice">세는 중…</div>}
      <ul>
        {shown.map((d) => (
          <li key={d.dataset}>
            {d.draft && done ? (
              <a href={`#/datasets/${d.draft}`} onClick={onClose}>
                {d.name}의 작업 중
              </a>
            ) : (
              d.name
            )}{" "}
            · 이미지 {n(d.images)}장
          </li>
        ))}
      </ul>
      {!done && (seen?.left_out ?? 0) > 0 && <p className="small">{n(seen!.left_out)}장은 원본에서도 고쳤거나 고치는 중이라 넣지 않습니다.</p>}
      {!done && seen?.words.map((line) => <div key={line} className="notice compact">{line}</div>)}
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button type="button" onClick={onClose}>
          {done ? "닫기" : "취소"}
        </button>
        {!done && (
          <button type="button" className="primary" onClick={() => void give()} disabled={saving || !seen?.images}>
            {saving ? "넣는 중…" : `원본의 작업 중에 넣기 · ${n(seen?.images ?? 0)}장`}
          </button>
        )}
      </div>
    </Modal>
  );
}
