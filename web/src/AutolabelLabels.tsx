import { type ReactNode, useMemo, useState } from "react";
import { Step } from "./AutolabelStep";
import type { AutolabelRun } from "./AutolabelRuns";
import { api } from "./api";
import { type EngineModel, type EngineRunInfo, callModule, message } from "./engine";
import { type Label, asWord, familiesOf, freeName, fromClasses, fromRequest, isEnglish, newLabel, picksOf, sameName } from "./engineLabels";
import { Icon, Modal, timeAgo, usePolling } from "./ui";

const FEW = 12; // classes of a model shown before "더 보기"
const MANY = 10; // labels from which a shorter list is offered
const RECENT = 30; // earlier runs looked through for their labels

const titleOf = (m: EngineModel, name: string) => m.classes.find((c) => c.name === name)?.title || name;

/** 찾을 라벨: the dataset's classes to begin with; each with the words and the models' classes that mean it. */
export function LabelsStep({
  n,
  labels,
  onChange,
  models,
  known,
  classes,
  used,
  module,
  project,
  onEarlier,
  children,
}: {
  n: number;
  labels: Label[];
  onChange: (labels: Label[]) => void;
  models: EngineModel[]; // the ones ticked
  known: EngineModel[]; // every one there is: links are made for all, so ticking another later finds them
  classes: string[]; // the dataset's
  used: string[]; // of these, the ones with boxes in it
  module: string;
  project: string;
  onEarlier: (labels: Label[], models: string[]) => void;
  children?: ReactNode; // settings that belong to what is searched for
}) {
  const [editing, setEditing] = useState<Label | "new" | null>(null);
  const [earlier, setEarlier] = useState(false);
  const lacking = classes.filter((c) => !labels.some((l) => sameName(l.name, c)));
  const inUse = labels.filter((l) => used.some((c) => sameName(l.name, c)));
  const move = (at: number, by: number) => {
    const next = [...labels];
    [next[at], next[at + by]] = [next[at + by], next[at]];
    onChange(next);
  };
  return (
    <Step
      n={n}
      title="찾을 라벨"
      hint="데이터셋에 없는 라벨은 이 순서로 클래스가 추가됩니다"
      actions={
        <>
          <button type="button" className="small" onClick={() => setEarlier(true)}>
            전에 쓴 구성 불러오기
          </button>
          {lacking.length > 0 && (
            <button type="button" className="small" onClick={() => onChange(fromClasses(lacking, labels, known))} title={lacking.join(", ")}>
              데이터셋의 클래스 {lacking.length}종 추가
            </button>
          )}
          {labels.length > MANY && inUse.length > 0 && inUse.length < labels.length && (
            <button type="button" className="small" onClick={() => onChange(inUse)} title="이 데이터셋에 박스가 있는 클래스만 남깁니다. 찾을 것이 적을수록 빠릅니다">
              박스가 있는 {inUse.length}종만
            </button>
          )}
          {labels.length > 1 && (
            <button type="button" className="small" onClick={() => onChange([])}>
              모두 빼기
            </button>
          )}
          <button type="button" className="small" onClick={() => setEditing("new")}>
            <Icon name="plus" size={12} /> 라벨 추가
          </button>
        </>
      }
    >
      {labels.length === 0 && (
        <p className="small al-plain">
          {classes.length === 0 ? "이 데이터셋에는 클래스가 없습니다. " : ""}
          <strong>라벨 추가</strong>를 눌러 찾을 것의 이름을 적으세요.
        </p>
      )}
      {labels.length > 0 && (
        <ol className="al-labels">
          {labels.map((l, at) => {
            const families = familiesOf(l, models);
            return (
              <li key={l.id}>
                <span className="al-label-n num" title="순서">
                  {at + 1}
                </span>
                <div className="al-label-body">
                  <strong>{l.name}</strong>
                  {(models.length > 1 || families === 0) && (
                    <span className={`tag ${families > 1 ? "ok" : families === 0 ? "warn" : ""}`}>
                      {families > 1 ? `${families}계열이 서로 확인` : families === 1 ? "한 계열만 찾음" : "찾을 모델 없음"}
                    </span>
                  )}
                  <span className="muted small al-label-picks">
                    {models
                      .filter((m) => picksOf(l, m).length > 0)
                      .map((m) => `${m.name}: ${(m.kind === "text" ? l.words : l.from[m.id].map((c) => titleOf(m, c))).join(", ")}`)
                      .join(" · ") || "단어나 클래스를 넣으면 찾습니다. 비워 두면 이번에는 뺍니다."}
                  </span>
                </div>
                <span className="al-order">
                  <button type="button" className="icon-btn" disabled={at === 0} onClick={() => move(at, -1)} aria-label={`${l.name} 앞으로`}>
                    ▲
                  </button>
                  <button type="button" className="icon-btn" disabled={at === labels.length - 1} onClick={() => move(at, 1)} aria-label={`${l.name} 뒤로`}>
                    ▼
                  </button>
                </span>
                <button type="button" className="small" onClick={() => setEditing(l)} aria-label={`${l.name} 고치기`}>
                  고치기
                </button>
                <button type="button" className="icon-btn" onClick={() => onChange(labels.filter((x) => x !== l))} aria-label={`${l.name} 빼기`} title="빼기">
                  <Icon name="x" size={13} />
                </button>
              </li>
            );
          })}
        </ol>
      )}
      {children}
      {editing && <LabelDialog label={editing === "new" ? null : editing} labels={labels} models={models} onClose={() => setEditing(null)} onSave={(next) => (setEditing(null), onChange(next))} />}
      {earlier && <EarlierDialog module={module} project={project} onClose={() => setEarlier(false)} onPick={(found, ids) => (setEarlier(false), onEarlier(found, ids))} />}
    </Step>
  );
}

/** Every class of a model; those a label takes are marked. */
export function ClassList({ model, labels, onClose }: { model: EngineModel; labels: Label[]; onClose: () => void }) {
  const [find, setFind] = useState("");
  const wanted = find.trim().toLowerCase();
  const shown = model.classes.filter((c) => !wanted || `${c.title ?? ""} ${c.name}`.toLowerCase().includes(wanted));
  const used = (name: string) => labels.find((l) => l.from[model.id]?.includes(name));
  return (
    <Modal title={`${model.name}의 클래스 ${model.classes.length}종`} onClose={onClose}>
      {model.classes.length > 40 && <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="클래스 찾기" aria-label="클래스 찾기" />}
      <div className="al-chips al-class-list">
        {shown.map((c) => (
          <span key={c.id} className={`al-chip ${used(c.name) ? "on" : ""}`} title={used(c.name) ? `'${used(c.name)!.name}' 라벨에 넣음` : undefined}>
            <i>{c.id}</i>
            {c.title || c.name}
          </span>
        ))}
        {shown.length === 0 && <span className="muted small">없습니다</span>}
      </div>
      {model.classes.some((c) => used(c.name)) && <p className="muted small">색이 있는 것은 찾을 라벨에 넣은 클래스입니다.</p>}
    </Modal>
  );
}

/** One label: its name, the words a model is told, and the classes of the others. */
function LabelDialog({
  label,
  labels,
  models,
  onClose,
  onSave,
}: {
  label: Label | null;
  labels: Label[];
  models: EngineModel[];
  onClose: () => void;
  onSave: (labels: Label[]) => void;
}) {
  const fixed = models.filter((m) => m.kind === "fixed");
  const texts = models.filter((m) => m.kind === "text");
  const others = useMemo(() => labels.filter((l) => l !== label), [labels, label]);
  const [name, setName] = useState(label?.name ?? "");
  const [words, setWords] = useState<string[]>(label?.words ?? []);
  const [from, setFrom] = useState<Record<string, string[]>>(label?.from ?? {});
  const [typing, setTyping] = useState("");
  const [find, setFind] = useState("");
  const [open, setOpen] = useState<string[]>([]); // models whose classes are all shown
  const [error, setError] = useState("");

  /** Words typed so far as chips; what another label has already stays in the field, with why. */
  const takeWords = (typed: string): { words: string[]; left: string; why: string } => {
    const next = [...words];
    const left: string[] = [];
    let why = "";
    for (const part of typed.split(/[,\n]/)) {
      const word = asWord(part);
      if (!word || next.includes(word)) continue;
      const owner = others.find((l) => l.words.includes(word));
      if (owner) {
        left.push(part.trim());
        why = `'${word}'은(는) '${owner.name}' 라벨에 이미 있습니다. 한 단어는 라벨 하나에만 넣습니다.`;
      } else next.push(word);
    }
    return { words: next, left: left.join(", "), why };
  };
  const commit = (typed: string) => {
    const got = takeWords(typed);
    setWords(got.words);
    setTyping(got.left);
    setError(got.why);
    return got;
  };
  const toggle = (m: EngineModel, c: string) => {
    const now = from[m.id] ?? [];
    setFrom({ ...from, [m.id]: now.includes(c) ? now.filter((x) => x !== c) : [...now, c] });
  };
  const picked: { key: string; of: string; name: string; remove: () => void }[] = [
    ...(texts.length ? words.map((w) => ({ key: `w${w}`, of: "단어", name: w, remove: () => setWords(words.filter((x) => x !== w)) })) : []),
    ...fixed.flatMap((m) => (from[m.id] ?? []).map((c) => ({ key: `${m.id}/${c}`, of: m.name, name: titleOf(m, c), remove: () => toggle(m, c) }))),
  ];
  const first = picked[0]?.name ?? asWord(typing.split(",")[0] ?? "");
  const save = () => {
    const got = typing.trim() ? commit(typing) : { words, why: "" };
    if (got.why) return;
    const called = name.trim() || (first ? freeName(first, others) : "");
    if (!called) return setError("이름을 적거나 찾을 것을 고르세요.");
    if (others.some((l) => l.name === called || sameName(l.name, called))) return setError(`'${called}' 라벨이 이미 있습니다. 다른 이름을 적으세요.`);
    const made: Label = { ...(label ?? newLabel(called)), name: called, words: got.words, from };
    onSave(label ? labels.map((l) => (l === label ? made : l)) : [...labels, made]);
  };
  /** Each thing picked becomes a label of its own; the same name in several models is one. */
  const each = () => {
    const got = typing.trim() ? commit(typing) : { words, why: "" };
    if (got.why) return;
    const next = labels.map((l) => ({ ...l, words: [...l.words], from: { ...l.from } }));
    const into = (called: string) => {
      let found = next.find((l) => sameName(l.name, called));
      if (!found) next.push((found = newLabel(called)));
      return found;
    };
    for (const m of fixed) {
      for (const c of from[m.id] ?? []) {
        const l = into(titleOf(m, c));
        l.from[m.id] = [...(l.from[m.id] ?? []), c];
      }
    }
    if (texts.length) for (const w of got.words) into(w).words.push(w);
    onSave(next);
  };
  const foreign = words.filter((w) => !isEnglish(w));
  const wanted = find.trim().toLowerCase();
  const section = (title: ReactNode, body: ReactNode, key?: string) => (
    <div className="al-dialog-part" key={key}>
      <div className="al-field">{title}</div>
      {body}
    </div>
  );
  return (
    <Modal title={label ? "라벨 고치기" : "라벨 추가"} onClose={onClose}>
      <form
        className="al-label-form"
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        <label>
          라벨 이름
          <input value={name} maxLength={128} autoFocus spellCheck={false} onChange={(e) => (setName(e.target.value), setError(""))} placeholder={first ? `비우면 ${first}` : "데이터셋에 들어갈 이름"} />
        </label>
        {models.length === 0 && <p className="muted small">모델을 고르면 여기서 찾을 것을 넣습니다.</p>}
        {picked.length > 0 &&
          section(
            <>이 라벨에 넣은 것 {picked.length}</>,
            <div className="al-chips">
              {picked.map((p) => (
                <button key={p.key} type="button" className="al-chip on" onClick={p.remove} title="빼기" aria-label={`${p.name} 빼기`}>
                  <i>{p.of}</i>
                  {p.name} <span aria-hidden="true">×</span>
                </button>
              ))}
            </div>,
          )}
        {texts.length > 0 &&
          section(
            <>
              찾을 단어 <span className="muted small">{texts.map((m) => m.name).join(", ")}</span>
            </>,
            <>
              <input
                value={typing}
                spellCheck={false}
                autoCapitalize="off"
                aria-label="찾을 단어"
                placeholder="영어 단어, 쉼표로 여러 개 (예: dog, puppy)"
                onChange={(e) => (/[,\n]/.test(e.target.value) && !(e.nativeEvent as InputEvent).isComposing ? commit(e.target.value) : (setTyping(e.target.value), setError("")))}
                onKeyDown={(e) => {
                  if (e.key !== "Enter" || e.nativeEvent.isComposing || !typing.trim()) return;
                  e.preventDefault();
                  commit(typing);
                }}
              />
              <span className="muted small">Enter나 쉼표로 하나씩 들어갑니다. 여러 단어를 넣으면 그중 하나만 맞아도 이 라벨입니다.</span>
              {foreign.length > 0 && <span className="small al-warn">글로 찾는 모델은 대개 영어로 배웠습니다. 영어로 적으면 더 잘 찾습니다: {foreign.join(", ")}</span>}
            </>,
          )}
        {fixed.length > 0 && fixed.some((m) => m.classes.length > FEW) && (
          <input value={find} onChange={(e) => setFind(e.target.value)} placeholder="클래스 찾기" aria-label="클래스 찾기" spellCheck={false} />
        )}
        {fixed.map((m) => {
          const hit = m.classes.filter((c) => !wanted || `${c.title ?? ""} ${c.name}`.toLowerCase().includes(wanted) || String(c.id) === wanted);
          const all = wanted !== "" || open.includes(m.id) || hit.length <= FEW;
          return section(
            <>
              {m.name}의 클래스 <span className="muted small">{m.classes.length}종</span>
            </>,
            <div className="al-chips">
              {(all ? hit : hit.slice(0, FEW)).map((c) => {
                const owner = others.find((l) => l.from[m.id]?.includes(c.name));
                const on = (from[m.id] ?? []).includes(c.name);
                return (
                  <button key={c.id} type="button" className={`al-chip ${on ? "on" : ""}`} aria-pressed={on} disabled={Boolean(owner)} title={owner ? `'${owner.name}' 라벨에 넣은 클래스입니다` : undefined} onClick={() => toggle(m, c.name)}>
                    <i>{c.id}</i>
                    {c.title || c.name}
                    {owner && <small> → {owner.name}</small>}
                  </button>
                );
              })}
              {hit.length === 0 && <span className="muted small">없습니다</span>}
              {!all && (
                <button type="button" className="link small" onClick={() => setOpen([...open, m.id])}>
                  {hit.length - FEW}종 더 보기
                </button>
              )}
            </div>,
            m.id,
          );
        })}
        {error && <div className="error">{error}</div>}
        <div className="modal-actions">
          {!label && picked.length > 1 && (
            <button type="button" className="push-left" onClick={each}>
              고른 것마다 라벨 하나씩
            </button>
          )}
          <button type="button" onClick={onClose}>
            취소
          </button>
          <button className="primary">{label ? "저장" : "추가"}</button>
        </div>
      </form>
    </Modal>
  );
}

/** The labels put together for earlier runs of the project, each once, to begin from. */
function EarlierDialog({ module, project, onClose, onPick }: { module: string; project: string; onClose: () => void; onPick: (labels: Label[], models: string[]) => void }) {
  const { data, error } = usePolling(
    async () => {
      const runs = (await api<AutolabelRun[]>(`/autolabel/runs?engines=true&project_id=${project}`)).filter((r) => r.module?.name === module).slice(0, RECENT);
      const got = await Promise.all(
        runs.map((r) =>
          callModule<EngineRunInfo>(module, "runs.get", { id: r.id }).then(
            (run) => ({ name: r.name ?? "", at: r.created_at, request: run.request }),
            () => null,
          ),
        ),
      );
      const seen = new Set<string>();
      return got.filter((g) => {
        const key = JSON.stringify(g?.request.labels ?? null);
        return g !== null && g.request.labels.length > 0 && !seen.has(key) && Boolean(seen.add(key));
      }) as { name: string; at: string; request: EngineRunInfo["request"] }[];
    },
    0,
    [module, project],
  );
  return (
    <Modal title="전에 쓴 구성 불러오기" onClose={onClose}>
      <p className="muted small">이 프로젝트의 지난 실행에서 쓴 라벨과 모델입니다. 불러오면 지금의 라벨을 대신합니다.</p>
      {error && <div className="error">{message(error)}</div>}
      {!data && !error && <p className="muted small">불러오는 중…</p>}
      {data?.length === 0 && <p className="muted small">아직 없습니다.</p>}
      {data?.map((g, i) => (
        <div key={i} className="al-earlier">
          <div>
            <div className="al-chips">
              {g.request.labels.map((l, k) => (
                <span key={k} className="al-chip" title={l.words?.join(", ")}>
                  <i>{k}</i>
                  {l.name}
                </span>
              ))}
            </div>
            <span className="muted small">
              {g.name} · {timeAgo(g.at)}
            </span>
          </div>
          <button type="button" className="small" onClick={() => onPick(fromRequest(g.request.labels), g.request.models)}>
            불러오기
          </button>
        </div>
      ))}
    </Modal>
  );
}
