export type Trust = "high" | "mid" | "low";
const TRUST_WORDS: Record<Trust, string> = { high: "신뢰도 높음", mid: "신뢰도 보통", low: "신뢰도 낮음" };

/** 신뢰도 높음 · 보통 · 낮음 on a 검수 card: how likely what it found are label mistakes. */
export function TrustTag({ level, why }: { level: Trust; why: string }) {
  return (
    <span className={`tag trust-tag trust-${level}`} title={why}>
      {TRUST_WORDS[level]}
    </span>
  );
}
