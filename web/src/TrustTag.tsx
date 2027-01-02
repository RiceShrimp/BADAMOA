export type Trust = "high" | "mid" | "low";
const TRUST_WORDS: Record<Trust, string> = { high: "오류 가능성 높음", mid: "오류 가능성 보통", low: "오류 가능성 낮음" };

/** 오류 가능성 높음 · 보통 · 낮음 on a 검수 card: how likely what it found are label mistakes. */
export function TrustTag({ level, why }: { level: Trust; why: string }) {
  return (
    <span className={`tag trust-tag trust-${level}`} title={why}>
      {TRUST_WORDS[level]}
    </span>
  );
}
