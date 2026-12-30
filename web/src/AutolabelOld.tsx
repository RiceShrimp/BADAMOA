import { useState } from "react";
import { Step } from "./AutolabelStep";
import { count } from "./engine";
import { type Label, type Old, type OldPick, pickOf } from "./engineLabels";

const MODES: [Old["mode"], string, string][] = [
  ["add", "빠진 것만 더하기", "있는 라벨은 그대로 두고, 모델이 찾았는데 라벨이 없는 것을 더합니다."],
  ["check", "점검만 하기", "라벨을 바꾸지 않고, 빠진 것과 틀린 것 같은 라벨을 알려 줍니다."],
  ["", "쓰지 않기", "있는 라벨을 보지 않고 이미지에서 새로 찾습니다. 넣으면 찾은 클래스의 라벨이 이번 결과로 바뀝니다."],
];

/** 이미 있는 라벨: what the run does with them, and which label each of the dataset's classes is compared with. */
export function OldLabelsStep({
  n,
  classes,
  labels,
  labelled,
  images,
  old,
  onChange,
}: {
  n: number;
  classes: { name: string; boxes: number }[];
  labels: Label[];
  labelled: number;
  images: number;
  old: Old;
  onChange: (old: Old) => void;
}) {
  const [open, setOpen] = useState(false);
  const [several, setSeveral] = useState<string[]>([]); // classes being linked to more than one label
  const pick = (name: string) => pickOf(old, name, labels);
  const set = (name: string, to: OldPick) => onChange({ ...old, picks: { ...old.picks, [name]: to } });
  const linked = classes.filter((c) => pick(c.name) !== "hide" && pick(c.name).length > 0);
  const hidden = classes.filter((c) => pick(c.name) === "hide");
  const rest = classes.filter((c) => c.boxes > 0 && pick(c.name) !== "hide" && pick(c.name).length === 0);
  const listed = [...classes].sort((a, b) => Number(b.boxes > 0) - Number(a.boxes > 0)); // those with boxes first
  const chosen = Object.keys(old.picks).length > 0;
  return (
    <Step n={n} title="이미 있는 라벨" hint={`이미지 ${count(images)}장 중 ${count(labelled)}장에 라벨이 있습니다`}>
      <div className="al-modes" role="radiogroup" aria-label="이미 있는 라벨">
        {MODES.map(([mode, title, about]) => (
          <label key={mode} className={`al-pick ${old.mode === mode ? "on" : ""}`}>
            <input type="radio" name="old" checked={old.mode === mode} onChange={() => onChange({ ...old, mode })} />
            <span>
              <strong>{title}</strong>
              <span className="muted small al-pick-about">{about}</span>
            </span>
          </label>
        ))}
      </div>
      {old.mode && (
        <>
          <p className="small al-plain">
            {linked.length === classes.length && !chosen
              ? "클래스마다 같은 이름의 라벨과 견줍니다."
              : `클래스 ${classes.length}종 중 ${linked.length}종을 견줍니다${hidden.length ? ` · ${hidden.length}종은 가립니다` : ""}.`}
            {rest.length > 0 && (
              <span className="muted">
                {" "}
                견주지 않는 것({rest
                  .slice(0, 6)
                  .map((c) => c.name)
                  .join(", ")}
                {rest.length > 6 ? ` 외 ${rest.length - 6}종` : ""})은 작업 중에 넣으면 그대로 남고, 새 버전에는 들어가지 않습니다.
              </span>
            )}{" "}
            <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
              {open ? "접기" : "클래스 잇기"}
            </button>
          </p>
          {open && (
            <div className="al-old">
              <div>
              <table>
                <thead>
                  <tr>
                    <th>있는 클래스</th>
                    <th className="right">박스</th>
                    <th>견줄 라벨</th>
                  </tr>
                </thead>
                <tbody>
                  {listed.map((c) => {
                    const now = pick(c.name);
                    const many = several.includes(c.name) || (now !== "hide" && now.length > 1);
                    return (
                      <tr key={c.name}>
                        <td>{c.name}</td>
                        <td className="right num muted">{count(c.boxes)}</td>
                        <td>
                          <select
                            aria-label={`${c.name}과(와) 견줄 라벨`}
                            value={many ? "many" : now === "hide" ? "hide" : (now[0] ?? "")}
                            onChange={(e) => {
                              const to = e.target.value;
                              setSeveral(to === "many" ? [...several, c.name] : several.filter((x) => x !== c.name));
                              if (to !== "many") set(c.name, to === "hide" ? "hide" : to ? [to] : []);
                              else if (now === "hide") set(c.name, []);
                            }}
                          >
                            <option value="">견주지 않기</option>
                            {labels.map((l) => (
                              <option key={l.id} value={l.id}>
                                {l.name}
                              </option>
                            ))}
                            {labels.length > 1 && <option value="many">여러 라벨 중 하나 (이름은 모델이 정함)</option>}
                            <option value="hide">학습할 때 가리기</option>
                          </select>
                          {many && now !== "hide" && (
                            <div className="al-many">
                              {labels.map((l) => (
                                <label key={l.id} className="check">
                                  <input type="checkbox" checked={now.includes(l.id)} onChange={(e) => set(c.name, e.target.checked ? [...now, l.id] : now.filter((x) => x !== l.id))} /> {l.name}
                                </label>
                              ))}
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              </div>
              {chosen && (
                <button type="button" className="link small" onClick={() => (setSeveral([]), onChange({ ...old, picks: {} }))}>
                  같은 이름끼리 다시 잇기
                </button>
              )}
            </div>
          )}
        </>
      )}
    </Step>
  );
}
