/** Whether a word ends in a consonant as it is read in Korean: hangul by its last letter, digits and Latin letters as
 * they are said (2 → 이, 3 → 삼, v → 브이, m → 엠). */
function closed(word: string): boolean {
  const last = word.trim().slice(-1).toLowerCase();
  const code = last.charCodeAt(0) - 0xac00;
  if (code >= 0 && code <= 11171) return code % 28 > 0;
  return "0136780lmnr".includes(last);
}

/** v2 → "v2와", v3 → "v3과". */
export const withWa = (word: string) => `${word}${closed(word) ? "과" : "와"}`;
