/** Which key was pressed, whatever the input method is set to. No React here, so it can be tried alone. */

export interface KeyLike {
  key: string;
  code: string;
  keyCode?: number;
  isComposing?: boolean;
}

const SIGNS: Record<string, string> = {
  Minus: "-", Equal: "=", Slash: "/", Period: ".", Comma: ",", Space: " ",
  NumpadAdd: "+", NumpadSubtract: "-", NumpadDivide: "/", NumpadMultiply: "*", NumpadDecimal: ".", NumpadEnter: "Enter",
}; // prettier-ignore

/**
 * The key as a shortcut names it: a small letter, a digit, a sign, or a named key ("Enter", "ArrowLeft").
 * With Korean (or any other script) switched on, E gives "ㄷ" or "Process", so then the place on the keyboard tells.
 * A Latin letter, a digit or a sign is taken as it is: other layouts have theirs in other places.
 */
export function keyOf(e: KeyLike): string {
  const { key, code } = e;
  const own = e.isComposing || e.keyCode === 229 || key === "Process" || key === "Unidentified" || key === "Dead";
  if (!own && key.length > 1) return key;
  if (!own && key >= " " && key <= "~") return key.toLowerCase();
  const letter = /^Key([A-Z])$/.exec(code);
  if (letter) return letter[1].toLowerCase();
  const digit = /^(?:Digit|Numpad)([0-9])$/.exec(code);
  if (digit) return digit[1];
  return SIGNS[code] ?? (/^[A-Z][A-Za-z]+$/.test(code) ? code : key);
}

/** A key that belongs to the text being put together (its Enter picks the syllable, its Esc drops it). */
export const composing = (e: KeyLike): boolean => Boolean(e.isComposing) || e.keyCode === 229;

const TEXTLESS = ["checkbox", "radio", "range", "button", "submit", "reset", "file", "image", "color"];

/** Whether a key pressed there writes into a field (then it is no shortcut). */
export function typingIn(target: EventTarget | null): boolean {
  const at = target as { tagName?: string; type?: string; isContentEditable?: boolean } | null;
  if (!at?.tagName) return false;
  if (at.isContentEditable || at.tagName === "TEXTAREA" || at.tagName === "SELECT") return true;
  return at.tagName === "INPUT" && !TEXTLESS.includes((at.type ?? "text").toLowerCase());
}

const HELD_KEYS = [" ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"];

/** Whether the switch or slider the focus is on uses the key itself (space ticks a box, arrows move a slider). */
export function heldBy(target: EventTarget | null, key: string): boolean {
  const at = target as { tagName?: string; type?: string } | null;
  if (at?.tagName !== "INPUT") return false;
  if (at.type === "checkbox") return key === " ";
  return (at.type === "radio" || at.type === "range") && HELD_KEYS.includes(key);
}
