import type { ReactNode } from "react";

/** A part of the page, numbered in the order things are decided. */
export function Step({ n, title, hint, actions, children }: { n: number; title: string; hint?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className="card al-step" aria-label={title}>
      <header>
        <span className="al-step-n" aria-hidden="true">
          {n}
        </span>
        <h2>{title}</h2>
        {hint && <span className="muted small">{hint}</span>}
        {actions && <span className="al-step-actions">{actions}</span>}
      </header>
      {children}
    </section>
  );
}
