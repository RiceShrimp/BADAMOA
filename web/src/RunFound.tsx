import { useEffect, useRef, useState } from "react";
import type { LabelClass } from "./catalogTypes";
import { type Answer, type RunCheck, type RunFinding, doubt } from "./runFindings";
import { Icon } from "./ui";
import "./runFound.css";

/** What an 오토라벨 run is asked about in 검수, and how: the cards picked, and how doubtful a finding must be. */
export interface RunBasis {
  id: string;
  name: string;
  picks: RunCheck[]; // the cards picked: theirs come first
  least: Partial<Record<RunCheck, number>>;
}

/** The checks as a run answers them: the title of its card, and what its findings mean. */
export const RUN_CHECKS: Record<RunCheck, { title: string; short: string; hint: string }> = {
  fresh: { title: "새로 단 라벨", short: "새 라벨", hint: "오토라벨이 달았고 아직 아무도 보지 않은 라벨" },
  unsure: { title: "애매한 박스", short: "애매", hint: "확신이 낮아 라벨로 넣지 않은 박스와 이름을 정하지 못한 라벨" },
  extra: { title: "라벨이 없는 물체", short: "라벨 없는 물체", hint: "오토라벨이 찾았는데 라벨이 없는 곳" },
  reclass: { title: "클래스가 다를 수 있는 라벨", short: "클래스 다름", hint: "오토라벨은 다른 클래스로 봄" },
  missed: { title: "물체가 없거나 아닐 수 있는 라벨", short: "못 찾은 라벨", hint: "라벨은 있는데 오토라벨은 그 자리에서 물체를 찾지 못함" },
  shifted: { title: "박스가 어긋난 라벨", short: "박스 어긋남", hint: "여러 모델이 똑같이 그린 박스와 크게 다름" },
  boxes: { title: "겹치거나 크기가 이상한 라벨", short: "박스 이상", hint: "같은 물체에 라벨 둘이거나 점처럼 작거나 화면을 덮음. 규칙 검사가 이미 센 것은 빼고 셈" },
};
export const RUN_ORDER: RunCheck[] = ["fresh", "unsure", "extra", "reclass", "missed", "shifted", "boxes"];

export interface FoundRow {
  f: RunFinding;
  n: number; // its number on the image
  open: boolean;
  hidden: boolean; // a place without a label that is painted grey for trainings
}

const percent = (v: number) => `${Math.round(v * 100)}%`;

/** What was found, in a line. */
function about({ f, hidden }: FoundRow): string {
  const sure = f.p != null ? `신뢰도 ${f.p.toFixed(2)}` : "";
  switch (f.kind) {
    case "fresh":
      return sure;
    case "unsure":
      return [sure, hidden ? "학습할 때 가림" : ""].filter(Boolean).join(" · ");
    case "name":
      return "어느 클래스인지 정하지 못함";
    case "class":
      return f.to ? `모델은 ${f.to}(으)로 봄` : f.word ? `모델은 ${f.word}(으)로 봄` : "모델은 다른 것으로 봄";
    case "ghost":
      return "모델은 찾지 못함";
    case "shift":
      return "모델이 그린 박스와 다름";
    case "double":
      return "같은 물체에 라벨 둘";
    case "size":
      return "크기가 이상함";
    default:
      return f.word ? `모델은 ${f.word}(으)로 봄` : sure || "모델이 찾음";
  }
}

/**
 * The run's findings on the image in view, to answer one by one or together: what it put in, what it is not sure of,
 * what it found missing or wrong. Every answer is a change of the labels being fixed, or a word that there is nothing to do.
 */
export function RunFound({
  basis,
  rows,
  total,
  allowed,
  classes,
  colorOf,
  hot,
  asking,
  looked,
  note,
  onHot,
  onAsk,
  onAnswer,
  onAddClass,
  onAll,
  onBack,
  onLetBe,
  letBeWord = "문제 없음",
}: {
  basis: RunBasis;
  rows: FoundRow[];
  total: number; // how many there were when the image was opened
  allowed: boolean; // whether the labels can be fixed here
  classes: LabelClass[];
  colorOf: (id: number) => string;
  hot: string;
  asking: string; // the finding whose class is being picked
  looked: boolean; // the run answered about this image
  note: string;
  onHot: (key: string) => void;
  onAsk: (key: string) => void;
  onAnswer: (f: RunFinding, answer: Answer) => void;
  onAddClass: (name: string) => void;
  onAll: (to: "in" | "out") => void;
  onBack: () => void;
  onLetBe?: (check: RunCheck) => void; // several cards picked: each let be by itself
  letBeWord?: string; // what the button says: with unsaved fixes it saves them first
}) {
  const [every, setEvery] = useState(false); // also those less doubtful than asked for
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (hot) list.current?.querySelector(".hot")?.scrollIntoView({ block: "nearest" });
  }, [hot]);
  const open = rows.filter((r) => r.open);
  const enough = (r: FoundRow) => r.f.s >= (basis.least[r.f.check] ?? 0);
  const shown = every ? open : open.filter(enough);
  const less = open.length - open.filter(enough).length;
  const loose = open.filter((r) => r.f.at === null);
  const order = [...basis.picks, ...RUN_ORDER.filter((c) => !basis.picks.includes(c))];
  const nameOf = (id: number | null, name?: string | null) => classes.find((c) => c.id === id)?.name ?? name ?? "";

  const line = (r: FoundRow) => {
    const { f } = r;
    const say = (answer: Answer) => onAnswer(f, answer);
    const button = (text: string, answer: Answer, title: string, main = false) => (
      <button className={`small ${main ? "" : "quiet"}`} onClick={() => say(answer)} title={title}>
        {text}
      </button>
    );
    const choices = f.kind === "name" ? f.among_cls.filter((c): c is number => c !== null) : classes.map((c) => c.id);
    const lacks = f.at === null && f.cls === null ? f.name : f.check === "reclass" && f.to && f.to_cls === null ? f.to : null;
    const choosing = allowed && (f.kind === "name" || asking === f.key || (f.at === null && f.cls === null && !lacks));
    const title = f.kind === "name" ? (f.was ?? "") : nameOf(f.cls, f.name) || f.word || "물체";
    return (
      <li key={f.key} className={`run-row ${hot === f.key ? "hot" : ""}`} onMouseEnter={() => onHot(f.key)}>
        <span className="qa-number">{r.n}</span>
        <div>
          <div className="run-what">
            <i className="class-dot" style={{ background: f.cls !== null ? colorOf(f.cls) : "var(--muted)" }} />
            <strong>{title}</strong>
            <span className="muted small">{about(r)}</span>
            {f.check !== "fresh" && f.kind !== "name" && f.kind !== "unsure" && (
              <span className="muted small run-doubt" title={`의심 ${percent(f.s)}`}>
                의심 {doubt(f.s)}
              </span>
            )}
          </div>
          {choosing &&
            (choices.length <= 5 ? (
              <div className="run-names" role="group" aria-label="클래스 고르기">
                {choices.map((c) => (
                  <button key={c} className="small" onClick={() => say({ act: "in", cls: c })}>
                    {nameOf(c)}
                  </button>
                ))}
              </div>
            ) : (
              <select value="" onChange={(e) => e.target.value !== "" && say({ act: "in", cls: Number(e.target.value) })} aria-label="클래스 고르기">
                <option value="">클래스 고르기</option>
                {choices.map((c) => (
                  <option key={c} value={c}>
                    {nameOf(c)}
                  </option>
                ))}
              </select>
            ))}
          <div className="run-acts">
            {allowed && lacks && (
              <button className="small" onClick={() => onAddClass(lacks)} title="작업 중에 이 클래스를 더한 뒤 고를 수 있습니다">
                클래스 {lacks} 더하기
              </button>
            )}
            {allowed && f.at === null && f.cls !== null && button("넣기", { act: "in", cls: f.cls }, "이 자리에 라벨을 넣습니다", true)}
            {allowed && f.check === "reclass" && f.to_cls !== null && button(`${nameOf(f.to_cls, f.to)}(으)로`, { act: "in", cls: f.to_cls }, "라벨의 클래스를 바꿉니다", true)}
            {allowed && f.check === "shifted" && button("모델 박스로", { act: "box" }, "라벨의 박스를 모델이 그린 박스로 바꿉니다. 클래스는 그대로입니다", true)}
            {f.kind === "unsure" || f.check === "extra"
              ? button("라벨 아님", { act: "out" }, r.hidden ? "가릴 곳에서도 빼고, 라벨 없이 둡니다" : "라벨 없이 두고 다시 묻지 않습니다")
              : button(f.kind === "name" ? "그대로" : "맞음", { act: "keep" }, "지금 라벨이 맞습니다. 다음 버전에서도 다시 묻지 않습니다", f.check === "fresh")}
            {allowed && f.at !== null && button(f.kind === "double" ? "하나 빼기" : "빼기", { act: "out" }, "이 라벨을 지웁니다", f.check === "missed" || f.check === "boxes")}
            {allowed && !choosing && classes.length > 0 && (
              <button className="small quiet" onClick={() => onAsk(f.key)} title={f.at === null ? "다른 클래스로 넣습니다" : "라벨의 클래스를 바꿉니다"}>
                클래스…
              </button>
            )}
            {(allowed || r.hidden) &&
              button(r.hidden ? "가린 채로" : "가리기", { act: "hide" }, r.hidden ? "가릴 곳으로 둡니다" : "학습할 때 이 자리를 회색으로 칠합니다")}
          </div>
        </div>
      </li>
    );
  };

  return (
    <div className="run-found">
      <div className="run-head small">
        <span className="ellipsis" title={basis.name}>
          <Icon name="wand" size={12} /> {basis.name}
        </span>
        <span className="num">{!looked ? "보지 않은 이미지" : open.length ? `남은 것 ${open.length}개` : total ? "모두 봤습니다" : "찾은 것 없음"}</span>
      </div>
      {!looked && <p className="muted small">이 오토라벨은 이 이미지를 보지 않았거나 읽지 못했습니다.</p>}
      {(open.length > 0 || total > 0) && (
        <div className="run-keys">
          <button className="small" onClick={() => onAll("in")} disabled={!allowed || !loose.some((r) => r.f.cls !== null)} title="라벨이 없는 곳을 모두 제안한 클래스로 넣습니다">
            모두 넣기 <kbd>A</kbd>
          </button>
          <button className="small" onClick={() => onAll("out")} disabled={loose.length === 0} title="라벨이 없는 곳을 모두 라벨 없이 둡니다. 박스를 가리킨 채 누르면 그것만 뺍니다">
            모두 빼기 <kbd>X</kbd>
          </button>
          <button className="small" onClick={onBack} title="마지막으로 한 일을 되돌립니다. 앞 이미지에서 한 일까지 되돌립니다">
            되돌리기 <kbd>Z</kbd>
          </button>
        </div>
      )}
      {note && (
        <div className="notice compact small" role="status">
          {note}
        </div>
      )}
      <div ref={list} onMouseLeave={() => onHot("")}>
        {order.map((check) => {
          const mine = shown.filter((r) => r.f.check === check);
          if (mine.length === 0) return null;
          return (
            <div key={check} className="run-group">
              <div className="qa-group-head">
                <span title={RUN_CHECKS[check].hint}>
                  <strong>{RUN_CHECKS[check].title}</strong> <span className="muted num">{mine.length}</span>
                </span>
                {onLetBe && basis.picks.includes(check) && (
                  <button className="small" onClick={() => onLetBe(check)} title="이 검사에 대해서는 이 이미지의 라벨이 맞습니다">
                    <Icon name="check" size={12} /> {letBeWord}
                  </button>
                )}
              </div>
              <ol className="run-rows">{mine.map(line)}</ol>
            </div>
          );
        })}
      </div>
      {less > 0 && (
        <button className="link small" onClick={() => setEvery(!every)}>
          {every ? "의심이 낮은 것 접기" : `의심이 더 낮은 것 ${less}개 보기`}
        </button>
      )}
      {allowed && open.length > 0 && (
        <p className="muted small">
          {loose.length > 0 && "라벨이 없는 곳은 이미지에서 눌러 넣고, 오른쪽 버튼으로 뺍니다. "}저장하면 이 이미지의 새로 단 라벨과 애매한 박스는 모두 본 것으로 셉니다.
        </p>
      )}
      {looked && open.length === 0 && total > 0 && <p className="muted small">→ 를 누르면 다음 이미지로 갑니다. 고친 것은 그때 저장됩니다.</p>}
    </div>
  );
}
