import type { ReactNode } from "react";
import { CameIn, type CameInView } from "./CameIn";
import { EmbedHistory } from "./Explore";
import { HiddenRecord, hiddenProblems } from "./HiddenList";
import { InfoRecord, infoProblems } from "./ImageInfo";
import { MixNotice, RecipeCard } from "./Mixes";
import { OriginsCard } from "./Origins";
import { Fingerprint, ReleaseCopies } from "./NodeCopies";
import { ReviewRecordCard } from "./ReviewRecord";
import { VideoRecord } from "./VideoImport";
import { SPLIT_COLOR } from "./DataBoard";
import { api } from "./api";
import { type ReleaseInfo, SPLIT_LABEL, bytesLabel } from "./catalogTypes";
import { Icon, Stat, usePolling } from "./ui";

const n = (v: number | undefined) => (v ?? 0).toLocaleString();

/** A version's numbers in one line over its images; 정보 has each with what it means. */
export function VersionNumbers({ release, unit }: { release: ReleaseInfo; unit: string }) {
  const stats = release.stats;
  const one = (label: string, value: number | undefined, more = "", title = "", mark?: ReactNode) => (
    <span key={label} title={title || undefined}>
      {mark}
      {label} <strong>{n(value)}</strong>
      {more && <span className="muted"> {more}</span>}
    </span>
  );
  return (
    <div className="version-numbers">
      {one("이미지", stats.items, bytesLabel(stats.bytes))}
      {Object.entries(stats.splits ?? {})
        .sort()
        .map(([name, s]) =>
          one(SPLIT_LABEL[name] ?? name, s.items, "", bytesLabel(s.bytes), <i className="split-dot" style={{ background: SPLIT_COLOR[name] }} />),
        )}
      <i className="sep" aria-hidden />
      {one("라벨 있음", stats.states?.labelled, `${unit} ${n(stats.boxes)}`)}
      {one("배경", stats.states?.background, "", "라벨 없음 · 찾을 물체 없음")}
      {(stats.states?.unlabelled ?? 0) > 0 && one("아직 안 함", stats.states?.unlabelled, "", "라벨할 이미지 · 학습에서 빠짐")}
      {(stats.partial ?? 0) > 0 && one("일부만 라벨", stats.partial, "", "일부 클래스만 라벨함 · 학습에서 빠짐")}
      {(stats.hidden?.items ?? 0) > 0 && one("가릴 곳", stats.hidden?.items, "", `${n(stats.hidden?.places)}곳 · 학습할 때 회색으로 칠함`)}
    </div>
  );
}

/** What a person should know at once about where a version came from: one line, each part leading to 정보. */
export function VersionAlerts({ release }: { release: ReleaseInfo }) {
  const stats = release.stats;
  const asks = release.status === "ready" && Boolean(stats.came_in);
  const { data: came } = usePolling(
    () => (asks ? api<CameInView>(`/releases/${release.id}/came-in`) : Promise.resolve(null)),
    0,
    [release.id, asks, JSON.stringify([stats.states, stats.no_label])],
  );
  const newer = release.recipe?.sources.filter((s) => s.newer).length ?? 0;
  const left = stats.video?.left_out ?? 0;
  const said: string[] = [];
  if (release.status === "draft" && release.recipe) said.push("여러 데이터셋에서 골라 만든 버전: 라벨은 원래 데이터셋에서 고치는 것이 좋습니다");
  if (release.status === "ready") {
    const turnable = came?.turned || came?.place?.turned ? 0 : (came?.no_label.background ?? 0);
    if (turnable > 0) said.push(`배경 ${n(turnable)}장은 라벨 파일이 없어서 배경이 됨`);
    said.push(...(came?.lines ?? []).map((line) => line.text));
    if (newer) said.push(`원래 데이터셋의 새 버전 ${newer}개`);
    if (hiddenProblems(stats)) said.push("가릴 곳 목록에 알릴 것 있음");
    if (infoProblems(stats)) said.push("이미지 정보 목록에 알릴 것 있음");
    if (left) said.push(`뺀 영상 ${n(left)}개`);
  }
  if (said.length === 0) return null;
  return (
    <a className="version-alerts" href={`#/datasets/${release.id}/info`} title={said.join("\n")}>
      <Icon name="alert" size={14} />
      <strong>알릴 것 {said.length}가지</strong>
      <span className="ellipsis">{said.join(" · ")}</span>
      <span className="link">보기</span>
    </a>
  );
}

/** 정보: the numbers with what they mean, the note, 검수's record, where the images are and where they came from. */
export function VersionInfo({
  release,
  unit,
  vectors,
  picked,
  onCamera,
  onChanged,
  onClasses,
  onSplit,
}: {
  release: ReleaseInfo;
  unit: string;
  vectors: { total: number; done: number } | null;
  picked: string[];
  onCamera: (names: string[]) => void;
  onChanged: () => void;
  onClasses: () => void;
  onSplit: () => void;
}) {
  const stats = release.stats;
  const ready = release.status === "ready";
  return (
    <div className="version-info">
      <div className="stats five">
        <Stat icon="images" label="전체 이미지" value={n(stats.items)} sub={bytesLabel(stats.bytes)} />
        {Object.entries(stats.splits ?? {})
          .sort()
          .map(([name, s]) => (
            <Stat key={name} icon="database" label={SPLIT_LABEL[name] ?? name} value={n(s.items)} sub={bytesLabel(s.bytes)} />
          ))}
        <Stat icon="check" label="라벨 있음" value={n(stats.states?.labelled)} sub={`${unit} ${n(stats.boxes)}개`} />
        <Stat
          icon="review"
          label="배경"
          value={n(stats.states?.background)}
          sub={
            (stats.no_label?.background ?? 0) > 0 ? `그중 ${n(stats.no_label?.background)}장은 라벨 파일이 없음` : "라벨 없음 · 찾을 물체 없음"
          }
        />
        {(stats.states?.unlabelled ?? 0) > 0 && (
          <Stat icon="edit" label="아직 안 함" value={n(stats.states?.unlabelled)} sub="라벨할 이미지 · 학습에서 빠짐" />
        )}
        {(stats.partial ?? 0) > 0 && (
          <Stat icon="review" label="일부만 라벨" value={n(stats.partial)} sub="일부 클래스만 라벨함 · 학습에서 빠짐" />
        )}
        {(stats.hidden?.items ?? 0) > 0 && (
          <Stat icon="eye" label="가릴 곳 있는 이미지" value={n(stats.hidden?.items)} sub={`${n(stats.hidden?.places)}곳 · 학습할 때 회색으로 칠함`} />
        )}
      </div>
      {ready && stats.came_in && (
        <CameIn
          key={release.id}
          releaseId={release.id}
          name={`${release.dataset.name}-${release.version}`}
          onChanged={onChanged}
          onClasses={onClasses}
          onSplit={onSplit}
        />
      )}
      {release.note && (
        <section className="card">
          <h3>메모</h3>
          <p className="note">{release.note}</p>
        </section>
      )}
      {ready && <ReviewRecordCard releaseId={release.id} />}
      {release.status === "draft" && <MixNotice release={release} />}
      <OriginsCard release={release} onTaken={onChanged} />
      <RecipeCard release={release} />
      {ready && <ReleaseCopies releaseId={release.id} />}
      <VideoRecord stats={stats} picked={picked} onPick={onCamera} />
      {ready && <HiddenRecord stats={stats} />}
      {ready && <InfoRecord stats={stats} />}
      {ready && <EmbedHistory releaseId={release.id} fold />}
      <section className="card version-facts">
        <h3>자세히</h3>
        <dl className="info">
          <dt>클래스 목록</dt>
          <dd>
            {release.label_space.name} <span className="muted small">— Hub가 붙인 이름입니다. 클래스가 같은 버전은 같은 목록을 씁니다</span>
          </dd>
          {release.digest && (
            <>
              <dt>지문</dt>
              <dd>
                <Fingerprint digest={release.digest} /> <span className="muted small">— 이미지와 라벨이 완전히 같은 버전이면 지문도 같습니다</span>
              </dd>
            </>
          )}
          {vectors && vectors.total > 0 && (
            <>
              <dt>임베딩</dt>
              <dd>
                <a href={`#/explore/project/${release.project_id}`}>
                  {n(vectors.done)} / {n(vectors.total)}장
                </a>{" "}
                <span className="muted small">— 이미지 탐색에서 글 · 비슷한 이미지로 찾는 데 씁니다</span>
              </dd>
            </>
          )}
          <dt>등록</dt>
          <dd>{new Date(release.created_at).toLocaleString("ko-KR", { hour12: false })}</dd>
        </dl>
      </section>
    </div>
  );
}
