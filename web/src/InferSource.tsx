import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { type GridItem, type ItemPage, type ReleaseInfo, SPLIT_LABEL, STATE_LABEL, type TreeDataset, bytesLabel, taskLabel } from "./catalogTypes";
import { ClassFilter } from "./ClassFilter";
import type { InferLimits, InputSpec } from "./inferTypes";
import { type Uploads, uploader } from "./inferUploads";
import { useProject } from "./ProjectPicker";
import { Icon, usePolling } from "./ui";

const TAB_KEY = "badamoa.infer.source";
const PAGE = 48;

function rememberedTab(): "up" | "ds" {
  try {
    return localStorage.getItem(TAB_KEY) === "ds" ? "ds" : "up";
  } catch {
    return "up";
  }
}

/** Where the images come from: files put in here, or a dataset version's own. */
export function InferSource({
  release,
  limits,
  uploads,
  onSend,
  most,
  started,
  fromDataset,
  onAdd,
  onFiles,
}: {
  release: string; // came from this version's screen
  limits: InferLimits | null;
  uploads: Uploads;
  onSend: (files: File[]) => void;
  most: number;
  started: boolean;
  fromDataset: boolean;
  onAdd: (specs: InputSpec[], replace: boolean) => void;
  onFiles: () => void;
}) {
  const [tab, setTab] = useState<"up" | "ds">(() => (release ? "ds" : rememberedTab()));
  useEffect(() => {
    if (release) setTab("ds");
  }, [release]);
  const open = (t: "up" | "ds") => {
    setTab(t);
    try {
      localStorage.setItem(TAB_KEY, t);
    } catch {
      /* not remembered */
    }
  };
  return (
    <section className="card infer-source">
      <div className="infer-row">
        <strong>입력</strong>
        <div className="infer-choice" role="group" aria-label="입력">
          <button className={tab === "up" ? "on" : ""} aria-pressed={tab === "up"} onClick={() => open("up")}>
            올리기
          </button>
          <button className={tab === "ds" ? "on" : ""} aria-pressed={tab === "ds"} onClick={() => open("ds")}>
            등록된 데이터셋
          </button>
        </div>
        <span className="spacer" />
        {(limits?.mine_bytes ?? 0) > 0 && tab === "up" && (
          <button className="link small" onClick={onFiles}>
            내가 올린 파일 ({bytesLabel(limits?.mine_bytes)})
          </button>
        )}
      </div>
      {tab === "up" ? <Drop limits={limits} uploads={uploads} onSend={onSend} small={started} /> : <FromDataset start={release} most={most} replaces={fromDataset} onAdd={onAdd} />}
    </section>
  );
}

function Drop({ limits, uploads, onSend, small }: { limits: InferLimits | null; uploads: Uploads; onSend: (files: File[]) => void; small: boolean }) {
  const { now, left, errors } = uploads;
  return (
    <>
      <div className={`infer-drop ${small ? "small" : ""}`}>
        <div>
          이미지나 영상을 여기에 끌어다 놓거나{" "}
          <label className="btn infer-files-button">
            파일 고르기
            <input
              type="file"
              multiple
              accept={["image/*", ...(limits?.video_suffixes ?? []), "video/*"].join(",")}
              onChange={(e) => {
                onSend(Array.from(e.target.files ?? []));
                e.target.value = "";
              }}
            />
          </label>
        </div>
        <div className="muted small">
          여러 개를 한꺼번에 올리거나 붙여 넣을 수(Ctrl+V) 있습니다.
          {limits &&
            ` 이미지 ${bytesLabel(limits.image_bytes)}, 영상 ${bytesLabel(limits.video_bytes)}까지 · 남은 공간 ${bytesLabel(limits.free_bytes)} · ${limits.keep_days}일 뒤 지워집니다. 나만 볼 수 있습니다.`}
        </div>
      </div>
      {now && (
        <div className="infer-sending" role="status">
          <span className="infer-bar">
            <i style={{ width: `${now.size ? (now.sent / now.size) * 100 : 0}%` }} />
          </span>
          <span className="small" title={now.name}>
            {now.name} {now.size > 1024 ** 2 * 5 ? `${bytesLabel(now.sent)} / ${bytesLabel(now.size)}` : ""}
            {left > 0 && ` · ${left}개 남음`}
          </span>
          <button className="link small" onClick={uploader.stop}>
            그만 올리기
          </button>
        </div>
      )}
      {errors.length > 0 && (
        <div className="error infer-errors">
          {errors.slice(0, 5).map((e) => (
            <div key={e}>{e}</div>
          ))}
          {errors.length > 5 && <div>그 밖에 {errors.length - 5}개</div>}
          <button className="link small" onClick={uploader.clear}>
            닫기
          </button>
        </div>
      )}
    </>
  );
}

interface Videos {
  cameras: { camera: string; images: number; video: boolean }[];
  videos: { path: string; location: string; node: string; images: number }[];
}

function FromDataset({
  start,
  most,
  replaces,
  onAdd,
}: {
  start: string;
  most: number;
  replaces: boolean;
  onAdd: (specs: InputSpec[], replace: boolean) => void;
}) {
  const { projects, projectId, choose } = useProject();
  const [release, setRelease] = useState(start);
  const [split, setSplit] = useState<string | null>(null);
  const [state, setState] = useState("");
  const [classes, setClasses] = useState<number[]>([]);
  const [camera, setCamera] = useState("");
  const [count, setCount] = useState(20);
  const [picking, setPicking] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  // a version came in the address: its project is the current one from here on
  const [coming, setComing] = useState(start); // until its project's list is here
  useEffect(() => {
    if (!start) return;
    setComing(start);
    void api<ReleaseInfo>(`/releases/${start}`).then((info) => choose(info.project_id), () => setComing(""));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [start]);
  const { data: tree } = usePolling(() => (projectId ? api<TreeDataset[]>(`/projects/${projectId}/datasets`) : Promise.resolve([])), 0, [projectId]);
  const sets = useMemo(() => (tree ?? []).filter((d) => d.releases.some((r) => !r.deleted_at && r.status !== "building")), [tree]);
  useEffect(() => {
    if (!tree || !projectId) return;
    const all = sets.flatMap((d) => d.releases.filter((r) => !r.deleted_at && r.status !== "building"));
    if (coming) {
      if (!all.some((r) => r.id === coming)) return;
      setRelease(coming);
      setComing("");
      return;
    }
    if (!all.some((r) => r.id === release)) setRelease((all.find((r) => r.status === "ready") ?? all[0])?.id ?? "");
  }, [tree, sets, release, projectId, coming]);
  const { data: info } = usePolling(() => (release ? api<ReleaseInfo>(`/releases/${release}`) : Promise.resolve(null)), 0, [release]);
  const { data: videos } = usePolling(
    () => (release ? api<Videos>(`/infer/releases/${release}/videos`) : Promise.resolve({ cameras: [], videos: [] })),
    0,
    [release],
  );
  useEffect(() => {
    setSplit(null);
    setState("");
    setClasses([]);
    setCamera("");
    setPicking(false);
    setError("");
  }, [release]);

  const splits = Object.entries(info?.stats.splits ?? {});
  const states = Object.entries(info?.stats.states ?? {}).filter(([, n]) => n > 0);
  const take = async () => {
    setBusy(true);
    setError("");
    try {
      const { ids } = await api<{ ids: number[] }>("/infer/pick", { body: { release_id: release, n: count, split, state, class_id: classes, camera } });
      if (!ids.length) setError("이 조건에 맞는 이미지가 없습니다.");
      else onAdd(ids.map((id) => ({ kind: "item", release, id })), true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  if (projects && projects.length === 0) return <p className="muted infer-note">아직 데이터셋이 없습니다.</p>;
  return (
    <>
      <div className="infer-row wrap">
        {(projects?.length ?? 0) > 1 && (
          <select value={projectId} onChange={(e) => choose(e.target.value)} aria-label="프로젝트">
            {projects?.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        )}
        <select value={release} onChange={(e) => setRelease(e.target.value)} aria-label="데이터셋과 버전" className="infer-release">
          {sets.map((d) => (
            <optgroup key={d.id} label={`${d.name} (${taskLabel(d.task)})`}>
              {d.releases
                .filter((r) => !r.deleted_at && r.status !== "building")
                .map((r) => (
                  <option key={r.id} value={r.id}>
                    {d.name} · {r.status === "draft" ? "작업 중" : r.version} (이미지 {r.items.toLocaleString()}장)
                  </option>
                ))}
            </optgroup>
          ))}
          {sets.length === 0 && <option value="">버전이 없습니다</option>}
        </select>
        <select value={split ?? "*"} onChange={(e) => setSplit(e.target.value === "*" ? null : e.target.value)} aria-label="split">
          <option value="*">모든 split</option>
          {splits.map(([name, s]) => (
            <option key={name} value={name}>
              {SPLIT_LABEL[name] ?? name} {s.items.toLocaleString()}
            </option>
          ))}
        </select>
        {states.length > 1 && (
          <select value={state} onChange={(e) => setState(e.target.value)} aria-label="라벨 상태">
            <option value="">모든 상태</option>
            {states.map(([name, n]) => (
              <option key={name} value={name}>
                {STATE_LABEL[name] ?? name} {n.toLocaleString()}
              </option>
            ))}
          </select>
        )}
        {(info?.label_space.classes.length ?? 0) > 0 && <ClassFilter classes={info?.label_space.classes ?? []} picked={classes} onChange={setClasses} />}
        {(videos?.cameras.length ?? 0) > 1 && (
          <select value={camera} onChange={(e) => setCamera(e.target.value)} aria-label="영상 · 카메라">
            <option value="">{videos?.cameras.some((c) => c.video) ? "모든 영상" : "모든 카메라"}</option>
            {videos?.cameras.map((c) => (
              <option key={c.camera} value={c.camera}>
                {c.camera} {c.images.toLocaleString()}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="infer-row wrap">
        <span className="infer-any">
          <button onClick={() => void take()} disabled={!release || busy}>
            아무거나 {count}장
          </button>
          <select value={count} onChange={(e) => setCount(Number(e.target.value))} aria-label="장수">
            {[5, 10, 20, 50, 100, 200].filter((n) => n <= most).map((n) => (
              <option key={n} value={n}>
                {n}
              </option>
            ))}
          </select>
        </span>
        <button onClick={() => setPicking(!picking)} aria-expanded={picking} disabled={!release}>
          직접 고르기
        </button>
        {(videos?.videos.length ?? 0) > 0 && (
          <select
            value=""
            onChange={(e) => e.target.value && onAdd([{ kind: "source", release, path: e.target.value }], false)}
            aria-label="원본 영상"
            title="이 버전의 이미지를 뽑은 원본 영상"
          >
            <option value="">원본 영상 보기…</option>
            {videos?.videos.map((v) => (
              <option key={v.location + v.path} value={v.path}>
                {v.path} ({v.node}, 뽑은 이미지 {v.images.toLocaleString()}장)
              </option>
            ))}
          </select>
        )}
        {error && <span className="bad-text small">{error}</span>}
      </div>
      {picking && release && (
        <Picker
          key={[release, split, state, classes, camera].join("|")}
          release={release}
          query={new URLSearchParams([
            ...(split === null ? [] : [["split", split]]),
            ...(state ? [["state", state]] : []),
            ...(camera ? [["camera", camera]] : []),
            ...classes.map((c) => ["class_id", String(c)]),
          ]).toString()}
          most={most}
          onTake={(ids, replace) => {
            setPicking(false);
            onAdd(ids.map((id) => ({ kind: "item", release, id })), replace);
          }}
          replaces={replaces}
        />
      )}
    </>
  );
}

function Picker({
  release,
  query,
  most,
  replaces,
  onTake,
}: {
  release: string;
  query: string;
  most: number;
  replaces: boolean;
  onTake: (ids: number[], replace: boolean) => void;
}) {
  const [page, setPage] = useState(0);
  const [find, setFind] = useState("");
  const [picked, setPicked] = useState<number[]>([]);
  const { data } = usePolling<ItemPage>(
    () => api<ItemPage>(`/releases/${release}/items?${query}${find ? `&q=${encodeURIComponent(find)}` : ""}&offset=${page * PAGE}&limit=${PAGE}`),
    0,
    [release, query, find, page],
  );
  const items: GridItem[] = data?.items ?? [];
  const pages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE));
  const toggle = (id: number) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : p.length < most ? [...p, id] : p));
  return (
    <div className="infer-picker">
      <div className="infer-row wrap">
        <input
          value={find}
          onChange={(e) => {
            setFind(e.target.value);
            setPage(0);
          }}
          placeholder="파일 이름으로 찾기"
          aria-label="파일 이름으로 찾기"
        />
        <span className="muted small">{(data?.total ?? 0).toLocaleString()}장</span>
        <span className="spacer" />
        <button className="icon-btn" onClick={() => setPage(page - 1)} disabled={page === 0} aria-label="앞 쪽">
          <span className="infer-back">
            <Icon name="arrow" size={14} />
          </span>
        </button>
        <span className="small">
          {page + 1} / {pages}
        </span>
        <button className="icon-btn" onClick={() => setPage(page + 1)} disabled={page + 1 >= pages} aria-label="뒤 쪽">
          <Icon name="arrow" size={14} />
        </button>
        <button className="primary" disabled={!picked.length} onClick={() => onTake(picked, replaces)}>
          고른 {picked.length}장 보기
        </button>
      </div>
      <div className="infer-grid">
        {items.map((item) => {
          const n = picked.indexOf(item.id);
          return (
            <button key={item.id} className={n >= 0 ? "on" : ""} aria-pressed={n >= 0} onClick={() => toggle(item.id)} title={item.file_name}>
              {item.thumb_url && <img src={item.thumb_url} alt={item.file_name} loading="lazy" />}
              {n >= 0 && <b>{n + 1}</b>}
            </button>
          );
        })}
      </div>
    </div>
  );
}
