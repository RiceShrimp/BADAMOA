import { useMemo } from "react";
import { useKept } from "./Order";
import { Icon } from "./ui";

/*
 * 즐겨찾기: the datasets a person starred. Kept on the Hub per person as their order of cards is, so it is the same on any
 * PC and changes nothing for anyone else. Starred datasets come first of their project on every screen: the Hub sends
 * the lists to pick from so; the screens with cards put them first themselves, as the star is clicked there.
 */

const KEY = "datasets.starred";

export function useStars() {
  const [kept, keep, loaded] = useKept(KEY);
  const starred = useMemo(() => new Set(kept ?? []), [kept]);
  return {
    has: (id: string) => starred.has(id),
    loaded,
    toggle: (id: string) => keep(starred.has(id) ? (kept ?? []).filter((x) => x !== id) : [...(kept ?? []), id]),
    /** The starred ones before the others, each part in the order it came in. */
    first: <T,>(items: T[], idOf: (item: T) => string): T[] =>
      starred.size === 0 ? items : [...items.filter((x) => starred.has(idOf(x))), ...items.filter((x) => !starred.has(idOf(x)))],
  };
}

/** The star of a dataset, on its card (a link: a click on the star does not open it) and its page. */
export function StarButton({ id, name, size = 15 }: { id: string; name: string; size?: number }) {
  const stars = useStars();
  const on = stars.has(id);
  return (
    <button
      type="button"
      className={`icon-btn star-btn${on ? " on" : ""}`}
      aria-pressed={on}
      disabled={!stars.loaded}
      title={on ? "즐겨찾기에서 빼기" : "즐겨찾기: 프로젝트의 데이터셋 목록에서 맨 앞에 옵니다"}
      aria-label={`${name} 즐겨찾기`}
      onClick={(e) => {
        e.preventDefault();
        e.stopPropagation();
        stars.toggle(id);
      }}
    >
      <Icon name="star" size={size} />
    </button>
  );
}
