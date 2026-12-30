import { type FormEvent, useEffect, useMemo, useState } from "react";
import { ClassFilter } from "./ClassFilter";
import { MixNotice } from "./Mixes";
import { ProjectPicker, useProject } from "./ProjectPicker";
import type { ItemFilter } from "./ReleaseMaker";
import { api } from "./api";
import { type ItemPage, type LabelSetView, type ReleaseInfo, SPLIT_LABEL, STATE_LABEL, type TreeDataset } from "./catalogTypes";
import { Modal } from "./ui";

type Which = "given" | "unlabelled" | "background" | "all" | "pick";
type SetFilter = ItemFilter & { edited?: boolean; suspect?: string; mistake?: string; check?: string; picks?: string[] };

const n = (v: number | null | undefined) => (v == null ? "…" : v.toLocaleString());

/** Where a dataset's labels are fixed: its work in progress, else its newest version. */
const openVersion = (d: TreeDataset) =>
  d.releases.find((r) => r.status === "draft" && !r.deleted_at) ?? d.releases.find((r) => r.status === "ready" && !r.deleted_at);

function useCount(releaseId: string | undefined, filter: ItemFilter | null): number | null {
  const [count, setCount] = useState<number | null>(null);
  const query = filter
    ? new URLSearchParams(Object.entries(filter).filter(([, v]) => v !== undefined) as [string, string][]).toString()
    : null;
  useEffect(() => {
    setCount(null);
    if (!releaseId || query === null) return;
    let live = true;
    const timer = window.setTimeout(
      () =>
        void api<ItemPage>(`/releases/${releaseId}/items?${query}&limit=1`).then(
          (page) => live && setCount(page.total),
          () => undefined,
        ),
      query.includes("q=") ? 300 : 0, // while a file name is being typed
    );
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [releaseId, query]);
  return count;
}

/**
 * A new labeling set, the same dialog wherever it is opened: which images, how many to a part, to whom. From a
 * version's images or 검수 with what is filtered there (``release`` · ``filter`` · ``filtered`` · ``describe``); from 라벨링
 * the dataset is picked here.
 */
export function NewSetDialog({
  release: given,
  filter,
  filtered = 0,
  describe = "",
  projectId = "",
  onClose,
}: {
  release?: ReleaseInfo;
  filter?: SetFilter;
  filtered?: number;
  describe?: string;
  projectId?: string;
  onClose: () => void;
}) {
  // ---- the dataset
  const project = useProject();
  const withData = project.projects?.filter((p) => p.releases > 0) ?? []; // one without a version has nothing to label
  const [pickedProject, setPickedProject] = useState("");
  const inProject =
    given?.project_id ?? (projectId || (project.chosen ? project.projectId : pickedProject || withData[0]?.id || project.projectId));
  const [tree, setTree] = useState<TreeDataset[] | null>(null);
  const [picked, setPicked] = useState("");
  const [loaded, setLoaded] = useState<ReleaseInfo | null>(null);
  useEffect(() => {
    if (given || !inProject) return;
    let live = true;
    setTree(null);
    setPicked("");
    void api<TreeDataset[]>(`/projects/${inProject}/datasets`).then((found) => live && setTree(found), () => undefined);
    return () => {
      live = false;
    };
  }, [given, inProject]);
  const datasets = (tree ?? []).filter(openVersion);
  const dataset = datasets.find((d) => d.id === picked) ?? datasets[0];
  const at = dataset && openVersion(dataset);
  useEffect(() => {
    setLoaded(null);
    if (!at) return;
    let live = true;
    void api<ReleaseInfo>(`/releases/${at.id}`).then((found) => live && setLoaded(found), () => undefined);
    return () => {
      live = false;
    };
  }, [at?.id]);
  const release = given ?? loaded;

  // ---- the images
  const narrowed = Boolean(filter && Object.keys(filter).length > 0);
  const [chosen, setWhich] = useState<Which | null>(narrowed ? "given" : null); // null: what fits the dataset
  const unlabelled = useCount(release?.id, { state: "unlabelled" });
  const background = useCount(release?.id, { state: "background" });
  const which = chosen ?? (unlabelled ? "unlabelled" : "all");
  const [own, setOwn] = useState<ItemFilter>({});
  const ownCount = useCount(release?.id, which === "pick" ? own : null);
  const count =
    which === "given" ? filtered : which === "unlabelled" ? unlabelled : which === "background" ? background : which === "all" ? (release?.stats.items ?? null) : ownCount;
  const wanted: SetFilter =
    which === "given" ? (filter ?? {}) : which === "unlabelled" || which === "background" ? { state: which } : which === "pick" ? own : {};
  const setFilter = (key: "split" | "state" | "class_id" | "q", value: string | undefined) => {
    const next = { ...own };
    if (value === undefined || (key !== "split" && value === "")) delete next[key];
    else next[key] = value;
    setOwn(next);
  };

  // ---- name, parts, people
  const [typed, setName] = useState<string | null>(null);
  const name = typed ?? (release ? `${release.dataset.name} 라벨링` : "");
  const [instructions, setInstructions] = useState("");
  const most = Math.max(1, count ?? 1); // up to every image of the set (one part, one person); a number over it reads as it
  const [partText, setPartText] = useState("50");
  const partSize = Math.min(most, Math.max(1, Math.floor(Number(partText)) || 1));
  const parts = Math.ceil((count ?? 0) / partSize);
  const [review, setReview] = useState(false); // approving · sending back: asked for, not by default
  const [people, setPeople] = useState<{ people: { id: string; name: string }[]; me: string } | null>(null);
  useEffect(() => {
    void api<{ people: { id: string; name: string }[]; me: string }>("/label-sets/people").then(setPeople, () => undefined);
  }, []);
  const [assignees, setAssignees] = useState<string[]>([]);
  const [reviewer, setReviewer] = useState("");
  const shares = useMemo(
    () =>
      assignees
        .map((id, k) => ({ id, parts: Math.floor(parts / assignees.length) + (k < parts % assignees.length ? 1 : 0) }))
        .map(({ id, parts: some }) => `${people?.people.find((p) => p.id === id)?.name ?? "?"} ${some}개`)
        .join(" · "),
    [assignees, parts, people],
  );

  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!release) return;
    setSaving(true);
    setError(null);
    try {
      const body = { release_id: release.id, name, instructions, filter: wanted, part_size: partSize, review, assignees, reviewer: review ? reviewer : "" };
      const made = await api<LabelSetView>("/label-sets", { body });
      window.location.hash = `#/labeling/${made.id}`;
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  };

  const choice = (id: Which, label: string, images: number | null, hint = "") => (
    <label className={`check set-which ${images === 0 ? "none" : ""}`} key={id}>
      <input type="radio" name="which" checked={which === id} disabled={images === 0} onChange={() => setWhich(id)} />
      <span>
        {label} {id !== "pick" && <strong>{n(images)}장</strong>}
        {hint && <span className="muted small"> — {hint}</span>}
      </span>
    </label>
  );
  const nothing = !given && tree !== null && datasets.length === 0;

  return (
    <Modal title="새 라벨링 묶음" onClose={onClose}>
      <form onSubmit={submit} className="new-set">
        <p className="muted">
          이미지를 일감으로 나눠 사람에게 맡깁니다. 라벨은 데이터셋의 작업 중에 모이고, "버전으로 확정"하면 새 버전이 됩니다.
        </p>
        {!given && (
          <div className="form-row">
            {!projectId && !project.chosen && <ProjectPicker projects={withData.length ? withData : project.projects} projectId={inProject} onChange={setPickedProject} />}
            <label>
              데이터셋
              <select value={dataset?.id ?? ""} onChange={(e) => setPicked(e.target.value)} disabled={datasets.length === 0}>
                {tree === null && <option value="">불러오는 중…</option>}
                {nothing && <option value="">데이터셋이 없습니다</option>}
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {openVersion(d)?.version} · 이미지 {n(openVersion(d)?.items)}장
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}
        {nothing ? (
          <p className="notice">
            이 프로젝트에는 등록이 끝난 데이터셋이 없습니다. <a href={`#/datasets/project/${inProject}`}>데이터셋</a>에서 먼저 가져오세요.
          </p>
        ) : (
          <>
            <MixNotice release={release} />
            <fieldset className="set-images">
              <legend>라벨할 이미지</legend>
              {narrowed && choice("given", `지금 거른 이미지${describe ? ` (${describe})` : ""}`, filtered)}
              {choice("unlabelled", "아직 라벨 안 한 이미지", unlabelled)}
              {choice("background", "배경", background, "찾을 물체가 없다고 한 이미지를 다시 봅니다")}
              {choice("all", "모든 이미지", release?.stats.items ?? null)}
              {choice("pick", "조건으로 고르기", null)}
              {which === "pick" && release && (
                <div className="filters">
                  <select
                    value={own.split === undefined ? "all" : own.split}
                    onChange={(e) => setFilter("split", e.target.value === "all" ? undefined : e.target.value)}
                    aria-label="split"
                  >
                    <option value="all">모든 split</option>
                    {Object.keys(release.stats.splits ?? {})
                      .sort()
                      .map((s) => (
                        <option key={s} value={s}>
                          {SPLIT_LABEL[s] ?? s}
                        </option>
                      ))}
                  </select>
                  <select value={own.state ?? ""} onChange={(e) => setFilter("state", e.target.value)} aria-label="라벨 상태">
                    <option value="">모든 라벨 상태</option>
                    {Object.entries(STATE_LABEL).map(([id, label]) => (
                      <option key={id} value={id}>
                        {label}
                      </option>
                    ))}
                  </select>
                  <ClassFilter
                    classes={release.label_space.classes}
                    picked={(own.class_id ?? "").split(",").filter(Boolean).map(Number)}
                    onChange={(ids) => setFilter("class_id", ids.join(","))}
                  />
                  <input value={own.q ?? ""} onChange={(e) => setFilter("q", e.target.value)} placeholder="파일 이름에 포함…" aria-label="파일 이름" />
                  <strong className="count">{n(ownCount)}장</strong>
                </div>
              )}
            </fieldset>
            <label>
              이름
              <input value={name} onChange={(e) => setName(e.target.value)} required maxLength={128} />
            </label>
            <label>
              지시문 <span className="muted small">(선택 · 라벨링하는 사람에게 보임)</span>
              <textarea
                value={instructions}
                onChange={(e) => setInstructions(e.target.value)}
                rows={2}
                placeholder="예: 고양이와 개를 박스로, 30픽셀보다 작은 것은 빼기"
              />
            </label>
            <div className="form-row">
              <label>
                일감 하나에 이미지
                <input
                  type="number"
                  min={1}
                  max={most}
                  value={count && Number(partText) > most ? String(most) : partText}
                  onChange={(e) => setPartText(e.target.value !== "" && Number(e.target.value) > most ? String(most) : e.target.value)}
                  onBlur={() => setPartText(String(partSize))}
                />
              </label>
              <p className="muted small set-parts">
                {count ? (parts === 1 ? "일감 1개가 생깁니다." : `일감 ${n(parts)}개가 생깁니다.`) : ""}
                {parts > 1 && (
                  <button type="button" className="link small" data-edits onClick={() => setPartText(String(most))}>
                    나누지 않고 일감 1개로
                  </button>
                )}
              </p>
            </div>
            <fieldset className="set-people">
              <legend>
                라벨링할 사람 <span className="muted small">(여럿이면 일감을 차례로 나눠 줌)</span>
              </legend>
              <div className="checks">
                {people?.people.map((p) => (
                  <label key={p.id}>
                    <input
                      type="checkbox"
                      checked={assignees.includes(p.id)}
                      onChange={(e) => setAssignees(e.target.checked ? [...assignees, p.id] : assignees.filter((id) => id !== p.id))}
                    />
                    {p.name}
                    {p.id === people.me && " (나)"}
                  </label>
                ))}
              </div>
              <p className="muted small">{assignees.length === 0 ? "고르지 않으면 만든 뒤 보드에서 정합니다." : count ? shares : ""}</p>
              <label className="check">
                <input type="checkbox" checked={review} onChange={(e) => setReview(e.target.checked)} /> 다른 사람이 확인하기{" "}
                <span className="muted small">(승인 · 돌려보내기)</span>
              </label>
              {review && (
                <label>
                  확인할 사람
                  <select value={reviewer} onChange={(e) => setReviewer(e.target.value)}>
                    <option value="">나중에 보드에서 정함</option>
                    {people?.people.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                        {p.id === people.me ? " (나)" : ""}
                      </option>
                    ))}
                  </select>
                </label>
              )}
            </fieldset>
          </>
        )}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button className="primary" disabled={saving || !release || !count || !name.trim()}>
            만들기
          </button>
        </div>
      </form>
    </Modal>
  );
}
