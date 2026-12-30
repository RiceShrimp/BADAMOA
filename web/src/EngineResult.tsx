import { type MutableRefObject, useEffect, useRef, useState } from "react";
import { ASK, Boxes, EngineViewer } from "./EngineViewer";
import { Pager, usePaging } from "./Pager";
import { type Decision, type EngineRunInfo, FINDING, type ResultItem, callModule, count, message } from "./engine";
import { marksOf, needsName } from "./engineMarks";
import { usePolling } from "./ui";

type Page = { total: number; items: ResultItem[] };

/** 결과: the images of a finished run, filtered; what differs from the labels that were there, by kind; one image opened
 * to decide about it. Decisions are kept on the Hub as they are made, one after the other. */
export function EngineResult({
  module,
  run,
  names,
  hides,
  saved,
  onDecided,
}: {
  module: string;
  run: EngineRunInfo;
  names: string[];
  hides: boolean;
  saved: MutableRefObject<() => Promise<void>>; // resolves once every decision so far is kept
  onDecided: () => Promise<void>;
}) {
  const compared = run.request.compare !== null;
  const [filter, setFilter] = useState("all");
  const { page, setPage, pageSize, setPageSize } = usePaging();
  const [items, setItems] = useState<Record<number, ResultItem>>({}); // by place in the filtered list
  const [total, setTotal] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<number | null>(null);
  const top = useRef<HTMLElement>(null);
  const asked = useRef(0); // the newest list: answers for an earlier one are let go

  /** The page of the list that ``at`` is on, unless it is here. */
  const need = async (at: number, again = false): Promise<ResultItem | undefined> => {
    if (!again && items[at]) return items[at];
    const mine = asked.current;
    const offset = Math.floor(at / pageSize) * pageSize;
    const got = await callModule<Page>(module, "runs.images", { id: run.id, offset, limit: pageSize, filter });
    if (mine !== asked.current) return undefined;
    setTotal(got.total);
    setItems((now) => ({ ...now, ...Object.fromEntries(got.items.map((item, i) => [offset + i, item])) }));
    return got.items[at - offset];
  };
  const load = () => {
    asked.current += 1;
    setItems({});
    need(page * pageSize, true).then(
      () => setError(""),
      (e) => setError(message(e)),
    );
  };
  useEffect(load, [filter, page, pageSize, run.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- decisions: sent one after the other; one that is refused goes back
  const queue = useRef<Promise<void>>(Promise.resolve());
  saved.current = () => queue.current;
  const later = useRef<number | undefined>(undefined);
  const decided = useRef(false);
  const decide = (at: number, decision: Decision | null) => {
    const was = items[at];
    if (!was) return;
    decided.current = true;
    setItems((now) => ({ ...now, [at]: { ...was, decision } }));
    queue.current = queue.current
      .then(() => callModule(module, "runs.decide", { id: run.id, image: was.id, decision }))
      .then(
        () => undefined,
        (e) => {
          setError(`정한 것을 보관하지 못했습니다. ${message(e)}`);
          setItems((now) => (now[at]?.id === was.id ? { ...now, [at]: was } : now));
        },
      );
    window.clearTimeout(later.current);
    later.current = window.setTimeout(() => void queue.current.then(onDecided), 800);
  };
  useEffect(() => () => window.clearTimeout(later.current), []);

  const pick = (next: string) => {
    setFilter(next);
    setPage(0);
  };
  const FILTERS: [string, string][] = [
    ["all", "전체"],
    ["unsure", "애매한 박스"],
    ...(compared ? ([["findings", "점검할 것"]] as [string, string][]) : []),
    ["decided", "정한 것"],
    ["empty", "라벨 없음"],
  ];
  const [what, which] = filter.split(":");
  const pages = Math.max(1, Math.ceil((total ?? 0) / pageSize));
  const shown = Array.from({ length: Math.min(pageSize, Math.max(0, (total ?? 0) - page * pageSize)) }, (_, i) => page * pageSize + i);
  return (
    <>
      {compared && <Kinds module={module} run={run.id} picked={which && what === "findings" ? which : ""} onPick={(kind) => (pick(`findings:${kind}`), top.current?.scrollIntoView({ block: "start" }))} />}
      <section className="board-section" ref={top}>
        <h2>
          결과 <span className="muted">{total === null ? "" : count(total)}</span>
          <span className="muted small">이미지를 누르면 크게 보고 하나씩 정합니다</span>
        </h2>
        <div className="engine-filters">
          <span className="segmented" role="radiogroup" aria-label="이미지 거르기">
            {FILTERS.map(([id, title]) => (
              <button key={id} type="button" className={what === id && !which ? "active" : ""} aria-pressed={what === id && !which} onClick={() => pick(id)}>
                {title}
              </button>
            ))}
            {which && (
              <button type="button" className="active" aria-pressed onClick={() => pick("all")} title="거르기 풀기">
                {what === "label" ? names[Number(which)] : (FINDING[which]?.title ?? which)} ×
              </button>
            )}
          </span>
          <select value={what === "label" ? which : ""} onChange={(e) => pick(e.target.value ? `label:${e.target.value}` : "all")} aria-label="라벨로 거르기">
            <option value="">모든 라벨</option>
            {names.map((name, i) => (
              <option key={name} value={i}>
                {name}이(가) 있는 이미지
              </option>
            ))}
          </select>
        </div>
        {error && <div className="error">{error}</div>}
        {total === 0 && <div className="card empty">해당하는 이미지가 없습니다.</div>}
        <div className="thumb-grid engine-grid">
          {shown.map((at) => (items[at] ? <Card key={items[at].id} item={items[at]} hides={hides} onOpen={() => setOpen(at)} /> : <div key={at} className="thumb engine-wait" />))}
        </div>
        {(total ?? 0) > 30 && <Pager page={page} pages={pages} onGo={setPage} pageSize={pageSize} onPageSize={setPageSize} bottom top={top} />}
      </section>
      {open !== null && total !== null && (
        <EngineViewer
          at={open}
          total={total}
          items={items}
          names={names}
          hides={hides}
          need={need}
          onAt={setOpen}
          onDecide={decide}
          problem={error}
          onClose={() => {
            setOpen(null);
            setError("");
            const now = Math.floor(open / pageSize);
            if (now !== page) setPage(now); // the page looked at last; the list is asked again with it
            else if (decided.current && filter !== "all") void queue.current.then(load); // what was decided may not belong here now
            decided.current = false;
          }}
        />
      )}
    </>
  );
}

function Card({ item, hides, onOpen }: { item: ResultItem; hides: boolean; onOpen: () => void }) {
  const marks = marksOf(item, hides);
  const ask = marks.filter(needsName).length;
  const unsure = marks.filter((m) => m.open).length - ask;
  const n = marks.filter((m) => m.state === "in").length;
  const name = item.name.split(/[\\/]/).pop();
  return (
    <button type="button" className="thumb" onClick={onOpen} aria-label={`${name} 크게 보기`}>
      <span className="thumb-image">
        {item.thumb ? <img src={item.thumb} alt="" loading="lazy" /> : "그림 없음"}
        <Boxes
          cover
          width={item.w}
          height={item.h}
          line={item.w / 170}
          boxes={marks.filter((m) => m.state === "in" || m.open).map((m) => ({ key: m.key, box: m.box, label: m.label, dashed: m.open, colour: needsName(m) ? ASK : undefined }))}
        />
      </span>
      <span className="thumb-name" title={item.name}>
        {name}
      </span>
      <span className="thumb-meta">
        {item.row.error ? (
          <span className="bad-text">읽지 못함</span>
        ) : (
          <span className={n ? "boxes" : "muted"}>{n ? `라벨 ${n}` : "라벨 없음"}</span>
        )}
        {ask > 0 && <span className="tag engine-ask">이름 고르기 {ask}</span>}
        {unsure > 0 && <span className="tag">애매 {unsure}</span>}
        {item.decision && <span className="tag ok">정함</span>}
      </span>
    </button>
  );
}

/** What differs from the labels that were there, kind by kind; a press shows its images. */
function Kinds({ module, run, picked, onPick }: { module: string; run: string; picked: string; onPick: (kind: string) => void }) {
  const { data } = usePolling(
    () => Promise.all(Object.keys(FINDING).map(async (kind) => ({ kind, images: (await callModule<Page>(module, "runs.images", { id: run, offset: 0, limit: 1, filter: `findings:${kind}` })).total }))),
    0,
    [run],
  );
  const found = data?.filter((k) => k.images > 0);
  return (
    <section className="board-section">
      <h2>
        있는 라벨과 다른 곳 <span className="muted small">누르면 그 이미지가 나옵니다</span>
      </h2>
      {!data && <p className="muted small">세는 중…</p>}
      {found?.length === 0 && <div className="card empty">다른 곳이 없습니다.</div>}
      {found && found.length > 0 && (
        <div className="engine-kinds">
          {found.map(({ kind, images }) => (
            <button key={kind} type="button" className={`check-card ${picked === kind ? "active" : ""}`} onClick={() => onPick(kind)}>
              <span className="check-body">
                <span className="check-title">{FINDING[kind].title}</span>
                <span className="muted small">{FINDING[kind].about}</span>
              </span>
              <span className="engine-kind-count num">{count(images)}장</span>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
