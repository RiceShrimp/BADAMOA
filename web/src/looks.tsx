import { useEffect, useRef, useState } from "react";
import { Icon } from "./ui";

/**
 * The look of the screens, apart from light and dark: the design BADAMOA has always had, and three more.
 * A look is only ``data-look`` on <html> and the rules under it in looks.css; the usual design has no
 * attribute, so none of those rules reach it.
 */
const LOOK_KEY = "badamoa.look";
const LOOKS = [
  { id: "classic", name: "기본", text: "지금까지의 디자인" },
  { id: "clear", name: "맑은 물", text: "흰 면과 여백 중심, 가장 담백함" },
  { id: "glass", name: "리퀴드 글라스", text: "옅은 물빛 배경에 메뉴만 유리" },
  { id: "liquid", name: "리퀴드 글라스 풀", text: "바다 물결 배경에 카드까지 유리" },
] as const;
type Look = (typeof LOOKS)[number]["id"];

const lookNow = (): Look => LOOKS.find((l) => l.id === document.documentElement.dataset.look)?.id ?? "classic";

/** Remembered per browser, like the light and dark choice; index.html sets it before the first paint. */
export function LookPicker() {
  const [look, setLook] = useState<Look>(lookNow);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useLens(look === "liquid");

  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => !box.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", key);
    };
  }, [open]);

  const pick = (next: Look) => {
    if (next === "classic") delete document.documentElement.dataset.look;
    else document.documentElement.dataset.look = next;
    setLook(next);
    try {
      localStorage.setItem(LOOK_KEY, next);
    } catch {
      /* storage unavailable: the choice lasts until reload */
    }
  };

  return (
    <div className="look-picker" ref={box}>
      <button className="icon-btn" onClick={() => setOpen(!open)} aria-label="디자인 고르기" aria-expanded={open} title="디자인 고르기">
        <Icon name="drop" />
      </button>
      {open && (
        <div className="look-menu" role="group" aria-label="디자인">
          {LOOKS.map((l) => (
            <button key={l.id} aria-pressed={look === l.id} onClick={() => pick(l.id)}>
              <i className={`look-sample ${l.id}`} />
              <span>
                <strong>{l.name}</strong>
                <small>{l.text}</small>
              </span>
              {look === l.id && <Icon name="check" size={14} />}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

const LENSED = ".sidebar, .head-actions > button, .head-actions > .btn, .refresh-now > button";
const SVG = "http://www.w3.org/2000/svg";

/**
 * The bend of the sea at the edge of a glass pane. Only Chromium runs an SVG filter over what lies behind
 * an element; other browsers keep the plain blur in looks.css. Kept to the menu and the page's buttons:
 * every pane costs a filter, and a dialog opened inside one would be placed against it, not the window.
 */
function useLens(on: boolean) {
  useEffect(() => {
    if (!on || !navigator.userAgent.includes("Chrome/")) return;
    const defs = document.createElementNS(SVG, "svg");
    defs.setAttribute("aria-hidden", "true");
    defs.style.cssText = "position:absolute;width:0;height:0";
    document.body.append(defs);
    const made = new Set<string>(); // one filter per size
    const sized = new ResizeObserver((entries) => entries.forEach((e) => fit(e.target as HTMLElement)));
    const seen = new Set<HTMLElement>();

    const fit = (el: HTMLElement) => {
      const w = el.offsetWidth;
      const h = el.offsetHeight;
      if (!w || !h) return;
      const id = `lens-${w}x${h}`;
      if (!made.has(id)) {
        made.add(id);
        defs.insertAdjacentHTML("beforeend", lensFilter(id, w, h, Math.min(parseFloat(getComputedStyle(el).borderTopLeftRadius) || 0, h / 2)));
      }
      el.style.setProperty("--lens", `url(#${id})`);
    };
    const find = () => {
      for (const el of seen) {
        if (el.isConnected) continue;
        sized.unobserve(el);
        seen.delete(el);
      }
      document.querySelectorAll<HTMLElement>(LENSED).forEach((el) => {
        if (seen.has(el)) return;
        seen.add(el);
        sized.observe(el); // reports once at the start too
      });
    };
    let queued = 0;
    const added = new MutationObserver(() => {
      cancelAnimationFrame(queued);
      queued = requestAnimationFrame(find);
    });
    added.observe(document.getElementById("root")!, { childList: true, subtree: true });
    find();
    return () => {
      cancelAnimationFrame(queued);
      added.disconnect();
      sized.disconnect();
      seen.forEach((el) => el.style.removeProperty("--lens"));
      defs.remove();
    };
  }, [on]);
}

/** Red and green say how far each point is taken from further in: nothing in the middle, most at the rim. */
function lensFilter(id: string, w: number, h: number, radius: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  const map = ctx.createImageData(w, h);
  const edge = Math.min(30, h / 2.1);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const px = x + 0.5 - w / 2;
      const py = y + 0.5 - h / 2;
      const qx = Math.abs(px) - w / 2 + radius;
      const qy = Math.abs(py) - h / 2 + radius;
      const corner = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
      const inside = radius - corner - Math.min(Math.max(qx, qy), 0);
      const nx = corner > 0 ? Math.max(qx, 0) / corner : qx > qy ? 1 : 0;
      const ny = corner > 0 ? Math.max(qy, 0) / corner : qx > qy ? 0 : 1;
      const bend = inside < edge ? (1 - Math.max(inside, 0) / edge) ** 2 : 0;
      const at = (y * w + x) * 4;
      map.data[at] = 128 - Math.sign(px) * nx * bend * 127;
      map.data[at + 1] = 128 - Math.sign(py) * ny * bend * 127;
      map.data[at + 2] = 128;
      map.data[at + 3] = 255;
    }
  }
  ctx.putImageData(map, 0, 0);
  const size = `x="0" y="0" width="${w}" height="${h}"`;
  return (
    `<filter id="${id}" filterUnits="userSpaceOnUse" ${size} color-interpolation-filters="sRGB">` +
    `<feGaussianBlur in="SourceGraphic" stdDeviation="6" result="soft"/>` +
    `<feImage href="${canvas.toDataURL()}" ${size} preserveAspectRatio="none" result="map"/>` +
    `<feDisplacementMap in="soft" in2="map" scale="${Math.min(110, h * 1.1)}" xChannelSelector="R" yChannelSelector="G"/></filter>`
  );
}
