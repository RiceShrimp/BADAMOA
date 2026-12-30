import type { HiddenListed, ReleaseStats } from "./catalogTypes";

const n = (v: number | undefined) => (v ?? 0).toLocaleString();

/** What an import did not put in as the folder's hidden.json has it: a line each, with examples. */
function problems(said: HiddenListed): string[] {
  const out: string[] = [];
  const some = (names: string[] | undefined) => (names?.length ? ` 예: ${names.join(", ")}` : "");
  if (said.unmatched) out.push(`폴더에 없는 이미지 ${n(said.unmatched)}장의 ${n(said.unmatched_places)}곳은 넣지 못했습니다.${some(said.unmatched_examples)}`);
  if (said.bad) out.push(`형식이 다른 ${n(said.bad)}곳은 넣지 못했습니다.${some(said.bad_examples)}`);
  if (said.unread) out.push(`읽지 못한 이미지의 ${n(said.unread)}곳은 넣지 못했습니다.`);
  if (said.twice) out.push(`같은 이미지가 폴더에 두 번 있어, 쓰지 않은 쪽의 ${n(said.twice)}곳은 넣지 않았습니다.`);
  if (said.unnamed) out.push(`클래스 목록에 없는 이름의 ${n(said.unnamed)}곳은 이름 없이 넣었습니다.${some(said.unnamed_examples)}`);
  if (said.not_read) out.push(`서버의 MOA(${said.not_read})가 가릴 곳 목록(hidden.json)을 읽을 줄 모릅니다. 폴더에 그 파일이 있으면 서버의 MOA를 업데이트하고 다시 가져오세요.`);
  return out;
}

/** "가릴 곳 1,234곳 (이미지 900장)", or those carried on from the version before. */
export function hiddenWords(said: HiddenListed | null | undefined): string {
  if (!said) return "";
  if (said.put != null) return `가릴 곳 ${n(said.put)}곳 (이미지 ${n(said.put_images)}장)`;
  return said.kept ? `앞 버전의 가릴 곳 ${n(said.kept)}곳을 이어 감` : "";
}

export function HiddenProblems({ said }: { said: HiddenListed | null | undefined }) {
  const lines = said ? problems(said) : [];
  if (lines.length === 0) return null;
  return (
    <details className="video-bad small" open>
      <summary>가릴 곳 목록에서 알릴 것</summary>
      <ul>
        {lines.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </details>
  );
}

export const hiddenProblems = (stats: ReleaseStats): boolean => Boolean(stats.hidden_list && problems(stats.hidden_list).length);

/** On a version imported from a folder: what its list of places to hide gave. */
export function HiddenRecord({ stats }: { stats: ReleaseStats }) {
  const said = stats.hidden_list;
  if (!said) return null;
  const lines = problems(said);
  const words = hiddenWords(said);
  return (
    <details className="card fold" open={lines.length > 0}>
      <summary>
        {said.put != null ? `hidden.json에서 ${words}` : words || "가릴 곳 목록을 읽지 못함"}
        {lines.length > 0 && words ? " · 알릴 것 있음" : ""}
      </summary>
      {lines.length > 0 ? (
        <ul className="small">
          {lines.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      ) : (
        <p className="muted small">
          {said.put != null
            ? "폴더의 목록이 모두 들어갔습니다."
            : "폴더에 가릴 곳 목록(hidden.json)이 없어, 같은 이미지에 있던 앞 버전의 가릴 곳을 그대로 두었습니다. 모두 없애려면 images가 빈 hidden.json을 폴더에 두고 가져오세요."}
        </p>
      )}
    </details>
  );
}

/** In the import window: the list a folder comes with, before anything is imported. */
export function HiddenSurvey({ found, version }: { found?: { images?: number; places?: number; bad?: number; error?: string }; version: string }) {
  const [major, minor] = version.split(".").map(Number);
  if (version && major === 0 && minor < 124)
    return (
      <span className="muted small field-hint">
        이 서버의 MOA({version})는 가릴 곳 목록(hidden.json)을 읽지 못합니다. 폴더에 그 파일이 있으면 서버의 MOA를 0.124.0 이상으로 업데이트한 뒤 가져오세요.
      </span>
    );
  if (!found) return null;
  if (found.error) return <div className="error">{found.error}</div>;
  return (
    <span className="muted small field-hint">
      가릴 곳 목록(hidden.json)이 있습니다: 이미지 {n(found.images)}장에 {n(found.places)}곳. 라벨과 함께 넣습니다.
      {found.bad ? ` 형식이 다른 ${n(found.bad)}곳은 넣지 못합니다.` : ""}
    </span>
  );
}
