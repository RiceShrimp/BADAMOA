import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { LabelSetPart, LabelSetView } from "./catalogTypes";

/** Why an image goes back: whoever labelled it has to know what to put right. "" when it is not sent back after all. */
export function askReason(): string {
  let question = "돌려보내는 이유 (라벨링한 사람에게 보입니다)";
  for (;;) {
    const said = window.prompt(question, "");
    if (said === null) return "";
    if (said.trim()) return said.trim();
    question = "이유를 적어 주세요. 라벨링한 사람이 무엇을 고칠지 알아야 합니다. (취소하면 돌려보내지 않습니다)";
  }
}

/** Which part to go on with: mine first, then one nobody has. */
export function nextPart(set: Pick<LabelSetView, "part_list" | "me">, part: number, mode: "label" | "review"): LabelSetPart | null {
  const left = (p: LabelSetPart) => (mode === "label" ? p.next_label : p.next_review) != null;
  const who = (p: LabelSetPart) => (mode === "label" ? p.assignee : p.reviewer)?.id;
  const others = [...set.part_list.filter((p) => p.part > part), ...set.part_list.filter((p) => p.part < part)].filter(left);
  return others.find((p) => who(p) === set.me) ?? others.find((p) => !who(p)) ?? null;
}

/** After the last image of a part: what is left in it, the next part, or back to the board. */
export function PartEnd({ setId, part, mode, onGo }: { setId: string; part: number; mode: "label" | "review"; onGo: (index: number) => void }) {
  const [set, setSet] = useState<LabelSetView | null>(null);
  useEffect(() => {
    let live = true;
    void api<LabelSetView>(`/label-sets/${setId}`).then((found) => live && setSet(found), () => undefined);
    return () => {
      live = false;
    };
  }, [setId]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.querySelector<HTMLElement>(".primary")?.focus(), [set]); // one more Enter goes on
  const here = set?.part_list.find((p) => p.part === part);
  const first = here ? (mode === "label" ? here.next_label : here.next_review) : null;
  const left = here ? (mode === "label" ? here.states.todo + here.states.rejected : here.states.labelled) : 0;
  const next = set && nextPart(set, part, mode);
  return (
    <div className="part-end" role="status" ref={box}>
      <strong>{left > 0 ? "이 일감의 마지막 이미지입니다." : `일감 ${part + 1}의 이미지를 다 ${mode === "label" ? "라벨링" : "확인"}했습니다.`}</strong>
      <div className="row-actions">
        {first != null && left > 0 && (
          <button className="primary" onClick={() => onGo(first)}>
            남은 이미지 {left}장으로
          </button>
        )}
        {next && (
          <a className={`btn ${left > 0 ? "" : "primary"}`} href={`#/labeling/${setId}/${mode}-${next.part}`}>
            다음 일감 ({next.part + 1} · {next.size}장)
          </a>
        )}
        <a className={`btn ${!next && left === 0 ? "primary" : ""}`} href={`#/labeling/${setId}/board`}>
          보드로
        </a>
      </div>
      {set && !next && left === 0 && <span className="muted small">내가 이어서 할 일감이 없습니다.</span>}
    </div>
  );
}
