import { type ReactNode, useEffect, useRef, useState } from "react";
import type { AutolabelRun } from "./AutolabelRuns";
import { Pager, usePaging } from "./Pager";
import { Boxes, drawnOf } from "./RunBoxes";
import { api } from "./api";
import { type Applied, type EngineRunInfo, FINDING, type ResultItem, count, message } from "./engine";
import { keyOf } from "./keys";
import { Icon, Stat, duration, timeAgo, usePolling } from "./ui";
import "./runFound.css";

/** Where a finished run stands (the Hub's ``module_put.state``). */
export interface RunStands {
  in_draft: (Applied & { added_classes?: string[] }) | null; // in the work in progress there is now
  partial: number; // putting it in was broken off: this many images hold its labels
  putting: { done: number; total: number; error: string } | null;
  dropped_at: string | null;
  only_checked: boolean; // 점검만: it changes no label
  decided: number; // images a person decided about in the run itself (as was done before 검수 took runs)
  newer: boolean; // the dataset went on to another version since it ran
  review: string | null; // the version 검수 opens it on
  missing_classes: string[]; // the dataset has not: added on the way in
  classes: number; // how many the dataset has
  blocked: string; // why it cannot go in
  versions: { release: string; version: string; images: number }[]; // its labels are in these
}

const reviewHref = (stands: RunStands, run: string) => `#/review/${stands.review}/${run}`;
const fileName = (name: string) => name.split(/[\\/]/).pop() ?? name;

/** What a finished run found, told before it touches anything; then into the work in progress and to 검수, or away. */
export function RunDone({ row, run, stands, names, onChanged }: { row: AutolabelRun; run: EngineRunInfo; stands: RunStands; names: string[]; onChanged: () => Promise<void> }) {
  const summary = run.summary ?? {};
  const compare = run.request.compare;
  const leftOut = Object.values(summary.excluded ?? {}).reduce((a, b) => a + b, 0);
  const unread = (summary.errors ?? 0) + (summary.unanswered ?? 0);
  return (
    <>
      <div className={`stats ${compare ? "" : "three"}`}>
        <Stat icon="images" label="본 이미지" value={count(summary.images)} sub={unread ? `읽지 못한 이미지 ${count(unread)}장` : `걸린 시간 ${duration(row.duration_s)}`} />
        <Stat icon="tag" label="라벨" value={count(summary.labels)} sub={`새로 찾은 것 ${count(summary.added)}개${leftOut ? ` · 제외 ${count(leftOut)}개` : ""}`} />
        <Stat icon="alert" label="애매한 박스" value={count(summary.unsure)} sub={run.unnamed ? `이 중 ${count(run.unnamed)}개는 이름을 골라야 하는 기존 라벨` : "라벨에 넣지 않은 것"} />
        {compare && <Stat icon="review" label="있는 라벨과 다른 곳" value={summary.findings == null ? "–" : count(summary.findings)} sub="검수에서 하나씩 봅니다" />}
      </div>
      <WhatNow run={run} stands={stands} onChanged={onChanged} />
      <Samples run={run} names={names} compared={compare !== null} />
    </>
  );
}

/** The two ways from here, and what each does; afterwards what it did and the way back. */
function WhatNow({ run, stands, onChanged }: { run: EngineRunInfo; stands: RunStands; onChanged: () => Promise<void> }) {
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [told, setTold] = useState("");
  const going = useRef(false); // put in from here: on to 검수 when it is in
  const act = async (what: "put" | "undo" | "drop" | "back") => {
    setBusy(what);
    setError("");
    setTold("");
    try {
      if (what === "put") {
        going.current = !stands.only_checked;
        await api(`/autolabel/runs/${run.id}/put`, { method: "POST" });
      } else if (what === "undo") {
        const done = await api<{ images: number; kept: number; classes: string[] }>(`/autolabel/runs/${run.id}/undo`, { method: "POST" });
        setTold(
          `이미지 ${count(done.images)}장을 넣기 전 라벨로 되돌렸습니다.` +
            (done.kept ? ` 그 뒤에 고친 ${count(done.kept)}장은 그대로 두었습니다.` : "") +
            (done.classes.length ? ` 함께 추가했던 클래스 ${done.classes.join(", ")}도 뺐습니다.` : ""),
        );
      } else await api(`/autolabel/runs/${run.id}/drop`, { body: { back: what === "back" } });
      await onChanged();
    } catch (e) {
      going.current = false;
      setError(message(e));
    } finally {
      setBusy("");
    }
  };
  const inDraft = stands.in_draft;
  const putting = stands.putting && !stands.putting.error ? stands.putting : null;
  useEffect(() => {
    if (going.current && inDraft && stands.review) window.location.hash = reviewHref(stands, run.id);
  }, [inDraft]); // eslint-disable-line react-hooks/exhaustive-deps
  const undo = () => {
    const more = inDraft?.added_classes?.length ? ` 함께 추가한 클래스 ${inDraft.added_classes.join(", ")}도 쓰는 라벨이 없으면 뺍니다.` : "";
    if (window.confirm(`이 오토라벨이 작업 중에 넣은 것을 모두 되돌릴까요?\n이미지 ${count(inDraft?.images ?? stands.partial)}장이 넣기 전 라벨로 돌아갑니다. 그 뒤에 사람이 고친 이미지는 그대로 둡니다.${more}`)) void act("undo");
  };
  const drop = () => {
    if (window.confirm("이 결과를 버릴까요?\n데이터셋의 라벨은 그대로입니다. 기록은 남고, 나중에 되살릴 수 있습니다.")) void act("drop");
  };
  const toReview = (text: string, primary: boolean) =>
    stands.review && (
      <a className={`btn ${primary ? "primary" : ""}`} href={reviewHref(stands, run.id)}>
        <Icon name="review" size={14} /> {text}
      </a>
    );
  const version = stands.versions[stands.versions.length - 1];
  const box = (title: ReactNode, about: ReactNode, buttons: ReactNode, tone = "") => (
    <section className={`card run-now ${tone}`} aria-label="이 결과로 할 일">
      <div>
        <strong>{title}</strong>
        {about}
      </div>
      <div className="run-now-acts">{buttons}</div>
      {told && (
        <div className="notice ok" role="status">
          {told}
        </div>
      )}
      {(error || stands.putting?.error) && <div className="error">{error || stands.putting?.error}</div>}
    </section>
  );
  const line = (text: ReactNode) => <p className="muted small">{text}</p>;

  if (putting)
    return box(
      "작업 중에 넣는 중입니다",
      <>
        {line(`${count(putting.done)} / ${count(putting.total)}장. 이 화면을 닫아도 계속 넣습니다.`)}
        <progress value={putting.done} max={putting.total || 1} />
      </>,
      null,
    );
  if (stands.dropped_at)
    return box(
      "버린 결과입니다",
      line("데이터셋의 라벨은 바뀌지 않았습니다. 쓰려면 되살리세요."),
      <button disabled={busy !== ""} onClick={() => void act("back")}>
        되살리기
      </button>,
    );
  if (inDraft)
    return box(
      `작업 중에 넣었습니다: 이미지 ${count(inDraft.images)}장 · 라벨 ${count(inDraft.labels)}개`,
      <>
        {line(
          [
            `${inDraft.by ?? "?"} · ${timeAgo(inDraft.at ?? null)}`,
            inDraft.added_classes?.length ? `추가한 클래스 ${inDraft.added_classes.join(", ")}` : "",
            inDraft.unchanged ? `그대로인 이미지 ${count(inDraft.unchanged)}장` : "",
            inDraft.skipped ? `사람이 고쳤거나 결과가 없어 건드리지 않은 이미지 ${count(inDraft.skipped)}장` : "",
          ]
            .filter(Boolean)
            .join(" · "),
        )}
        {line("아직 버전이 아닙니다. 검수에서 확인하고 버전으로 확정하세요.")}
      </>,
      <>
        {toReview("검수하기", true)}
        <button className="danger" disabled={busy !== ""} onClick={undo}>
          {busy === "undo" ? "되돌리는 중…" : "이 오토라벨 되돌리기"}
        </button>
      </>,
      "ok",
    );
  if (stands.only_checked)
    return box(
      "점검만 한 결과라 라벨은 바뀌지 않습니다",
      <>
        {line("있는 라벨과 다른 곳을 검수에서 하나씩 보고 고칩니다.")}
        {stands.decided > 0 && !version && line(`전에 이 화면에서 정한 이미지 ${count(stands.decided)}장이 아직 데이터셋에 들어가지 않았습니다.`)}
        {stands.decided > 0 && !version && stands.blocked && <p className="small bad-text">{stands.blocked}</p>}
      </>,
      <>
        {toReview("검수에서 보기", true)}
        {stands.decided > 0 && !version && (
          <button disabled={busy !== "" || stands.blocked !== ""} title={stands.blocked || undefined} onClick={() => void act("put")}>
            정한 {count(stands.decided)}장 작업 중에 넣기
          </button>
        )}
        <button className="danger" disabled={busy !== ""} onClick={drop}>
          버리기
        </button>
      </>,
    );
  if (stands.partial > 0)
    return box(
      `넣다가 멈췄습니다: 이미지 ${count(stands.partial)}장까지 들어갔습니다`,
      line("남은 이미지를 이어서 넣거나, 들어간 것을 모두 되돌리세요."),
      <>
        <button className="primary" disabled={busy !== "" || stands.blocked !== ""} title={stands.blocked || undefined} onClick={() => void act("put")}>
          이어서 넣기
        </button>
        <button className="danger" disabled={busy !== ""} onClick={undo}>
          {busy === "undo" ? "되돌리는 중…" : "이 오토라벨 되돌리기"}
        </button>
      </>,
    );
  const adds = stands.missing_classes;
  return box(
    version ? `버전 ${version.version}에 들어 있습니다` : "아래 이미지에서 제대로 찾았는지 보고 정하세요",
    <>
      {version && line("작업 중에 넣은 뒤 버전으로 확정한 결과입니다. 그 버전을 이 오토라벨 기준으로 검수할 수 있습니다.")}
      {adds.length > 0 && (
        <p className="small run-adds">
          <Icon name="tag" size={13} />{" "}
          {stands.classes === 0 ? (
            <>
              이 데이터셋에는 아직 클래스가 없습니다. 넣으면 <strong>{adds.join(", ")}</strong>이(가) 첫 클래스가 됩니다.
            </>
          ) : (
            <>
              데이터셋에 없는 클래스 <strong>{adds.join(", ")}</strong>이(가) 함께 추가됩니다.
            </>
          )}
        </p>
      )}
      {!version && line("넣으면 라벨은 작업 중에서만 바뀌고, 버전으로 확정하기 전에는 통째로 되돌릴 수 있습니다. 사람이 고친 이미지와 이번에 찾지 않은 클래스는 그대로입니다.")}
      {stands.newer && line("오토라벨을 돌린 뒤에 새 버전이 나왔습니다. 그 사이에 라벨이 바뀐 이미지는 건드리지 않습니다.")}
      {stands.decided > 0 && line(`전에 이 화면에서 정한 이미지 ${count(stands.decided)}장은 정한 대로 들어갑니다.`)}
      {run.unnamed ? line(`이름을 정하지 못한 기존 라벨 ${count(run.unnamed)}개는 원래 이름 그대로 두고, 검수에서 고릅니다.`) : null}
      {run.painted ? line(`${count(run.painted)}장은 애매한 곳을 회색으로 칠해 학습합니다. 원본 이미지는 그대로입니다.`) : null}
      {stands.blocked && <p className="small bad-text">{stands.blocked}</p>}
    </>,
    <>
      {(version || stands.blocked) && toReview("검수에서 보기", true)}
      <button className={version ? "" : "primary"} disabled={busy !== "" || stands.blocked !== ""} title={stands.blocked || undefined} onClick={() => void act("put")}>
        {busy === "put" ? "넣는 중…" : version ? "작업 중에 다시 넣기" : "작업 중에 넣고 검수하기"}
      </button>
      {!version && (
        <button className="danger" disabled={busy !== ""} onClick={drop}>
          버리기
        </button>
      )}
    </>,
  );
}

type Page = { total: number; items: ResultItem[] };

/** Some of its pictures: those it found the most on and those it was least sure of; all of them when asked. */
function Samples({ run, names, compared }: { run: EngineRunInfo; names: string[]; compared: boolean }) {
  const { data, error } = usePolling(() => api<{ most: ResultItem[]; doubt: ResultItem[] }>(`/autolabel/runs/${run.id}/samples`), 0, [run.id]);
  const [open, setOpen] = useState<ResultItem | null>(null);
  const [all, setAll] = useState(false);
  const shown = data ? [...data.most, ...data.doubt] : [];
  const part = (title: string, about: string, items: ResultItem[]) =>
    items.length > 0 && (
      <div className="run-sample">
        <h3>
          {title} <span className="muted small">{about}</span>
        </h3>
        <div className="thumb-grid engine-grid">
          {items.map((item) => (
            <Card key={item.id} item={item} onOpen={() => setOpen(item)} />
          ))}
        </div>
      </div>
    );
  return (
    <section className="board-section">
      <div className="run-samples-head">
        <h2>찾은 것 보기</h2>
        <button className="link small" onClick={() => setAll(!all)} aria-expanded={all}>
          {all ? "몇 장만 보기" : `이미지 ${count(run.summary?.images)}장 모두 보기`}
        </button>
      </div>
      {error && !data && <div className="error">{error}</div>}
      {data && shown.length === 0 && !all && <div className="card empty">찾은 것이 없습니다. 라벨 이름이나 찾을 말을 바꿔 다시 돌려 보세요.</div>}
      {!all && data && (
        <>
          {part("많이 찾은 이미지", "엉뚱한 것을 찾지 않았는지 보세요", data.most)}
          {part("가장 애매한 이미지", "점선은 확신이 낮아 라벨로 넣지 않은 박스입니다", data.doubt)}
        </>
      )}
      {all && <Every run={run} names={names} compared={compared} />}
      {open && !all && (
        <Large
          item={open}
          names={names}
          at={shown.findIndex((i) => i.id === open.id)}
          total={shown.length}
          onStep={(to) => setOpen(shown[to] ?? open)}
          onClose={() => setOpen(null)}
        />
      )}
    </section>
  );
}

/** Every image of the run, narrowed by what was found. Only to look at: what is put right is put right in 검수. */
function Every({ run, names, compared }: { run: EngineRunInfo; names: string[]; compared: boolean }) {
  const [filter, setFilter] = useState("all");
  const { page, setPage, pageSize, setPageSize } = usePaging();
  const ask = (offset: number, limit: number) => api<Page>(`/autolabel/runs/${run.id}/images?${new URLSearchParams({ filter, offset: String(offset), limit: String(limit) })}`);
  const { data, error } = usePolling(() => ask(page * pageSize, pageSize), 0, [run.id, filter, page, pageSize]);
  const [open, setOpen] = useState<{ at: number; item: ResultItem } | null>(null);
  const top = useRef<HTMLDivElement>(null);
  const total = data?.total ?? 0;
  const step = async (at: number) => {
    const here = data?.items[at - page * pageSize];
    const item = here ?? (await ask(at, 1).catch(() => null))?.items[0];
    if (item) setOpen({ at, item });
  };
  return (
    <div ref={top}>
      <div className="engine-filters">
        <select
          value={filter}
          onChange={(e) => {
            setFilter(e.target.value);
            setPage(0);
          }}
          aria-label="이미지 거르기"
        >
          <option value="all">모든 이미지</option>
          <option value="unsure">애매한 박스가 있는 이미지</option>
          <option value="empty">라벨이 없는 이미지</option>
          {(run.request.labels ?? []).map((l, i) => (
            <option key={l.name} value={`label:${i}`}>
              {l.name}이(가) 있는 이미지
            </option>
          ))}
          {compared && (
            <optgroup label="있는 라벨과 다른 곳">
              <option value="findings">다른 곳이 있는 이미지</option>
              {Object.entries(FINDING).map(([kind, f]) => (
                <option key={kind} value={`findings:${kind}`}>
                  {f.title}
                </option>
              ))}
            </optgroup>
          )}
          <option value="decided">전에 정한 이미지</option>
        </select>
        <span className="muted small num">{data ? `${count(total)}장` : "세는 중…"}</span>
      </div>
      {error && !data && <div className="error">{error}</div>}
      {data && total === 0 && <div className="card empty">해당하는 이미지가 없습니다.</div>}
      <div className="thumb-grid engine-grid">
        {data?.items.map((item, i) => (
          <Card key={item.id} item={item} onOpen={() => setOpen({ at: page * pageSize + i, item })} />
        ))}
      </div>
      {total > 30 && <Pager page={page} pages={Math.max(1, Math.ceil(total / pageSize))} onGo={setPage} pageSize={pageSize} onPageSize={setPageSize} bottom top={top} />}
      {open && <Large item={open.item} names={names} at={open.at} total={total} onStep={(at) => void step(at)} onClose={() => setOpen(null)} />}
    </div>
  );
}

function Card({ item, onOpen }: { item: ResultItem; onOpen: () => void }) {
  const labels = (item.decision?.labels ?? item.row.labels ?? []).length;
  const drawn = drawnOf(item);
  const open = drawn.length - labels;
  const name = fileName(item.name);
  return (
    <button type="button" className="thumb" onClick={onOpen} aria-label={`${name} 크게 보기`}>
      <span className="thumb-image">
        {item.thumb ? <img src={item.thumb} alt="" loading="lazy" /> : "그림 없음"}
        <Boxes cover width={item.w} height={item.h} line={item.w / 170} boxes={drawn} />
      </span>
      <span className="thumb-name" title={item.name}>
        {name}
      </span>
      <span className="thumb-meta">
        {item.row.error ? <span className="bad-text">읽지 못함</span> : <span className={labels ? "boxes" : "muted"}>{labels ? `라벨 ${labels}` : "라벨 없음"}</span>}
        {open > 0 && <span className="tag">애매 {open}</span>}
        {item.decision && <span className="tag ok">정함</span>}
      </span>
    </button>
  );
}

/** One picture large, with the name on every box: to see whether the run found what was meant. */
function Large({ item, names, at, total, onStep, onClose }: { item: ResultItem; names: string[]; at: number; total: number; onStep: (at: number) => void; onClose: () => void }) {
  const [size, setSize] = useState({ w: item.w || 16, h: item.h || 9 });
  useEffect(() => setSize({ w: item.w || 16, h: item.h || 9 }), [item.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const step = (by: number) => at + by >= 0 && at + by < total && onStep(at + by);
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    const key = keyOf(e);
    if (key === "Escape") onClose();
    else if (key === "ArrowRight") step(1);
    else if (key === "ArrowLeft") step(-1);
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const heard = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", heard);
    return () => window.removeEventListener("keydown", heard);
  }, []);
  const drawn = drawnOf(item, names);
  return (
    <div className="viewer run-large" role="dialog" aria-modal="true" aria-label="찾은 것 크게 보기">
      <div className="viewer-stage">
        <div className="viewer-frame" style={{ aspectRatio: `${size.w} / ${size.h}`, width: `min(100%, calc((100vh - 150px) * ${size.w / size.h}))` }}>
          {item.url && <img key={item.url} src={item.url} alt={fileName(item.name)} onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />}
          <Boxes width={size.w} height={size.h} line={Math.max(size.w, size.h) / 480} boxes={drawn} />
        </div>
        <div className="viewer-nav">
          <button className="icon-btn" onClick={() => step(-1)} disabled={at <= 0} aria-label="이전 이미지">
            ‹
          </button>
          <span className="num">
            {count(at + 1)} / {count(total)}
          </span>
          <button className="icon-btn" onClick={() => step(1)} disabled={at >= total - 1} aria-label="다음 이미지">
            ›
          </button>
          <span className="muted small ellipsis">{fileName(item.name)}</span>
        </div>
      </div>
      <button className="icon-btn run-large-close" onClick={onClose} aria-label="닫기" title="닫기 (Esc)" autoFocus>
        <Icon name="x" />
      </button>
    </div>
  );
}
