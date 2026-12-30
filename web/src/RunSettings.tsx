import type { ReactNode } from "react";
import type { AutolabelRun } from "./AutolabelRuns";
import { Fact } from "./AutolabelRuns";
import { type EngineRunInfo, type EngineSetting, settingSays, useEngines } from "./engine";

/** What a run was told to do, there from its start to its end: what each label is searched by in every model, what is
 * left out, and every setting with its value. */
export function RunSettings({ row, run, title }: { row: AutolabelRun; run: EngineRunInfo | null | undefined; title: string }) {
  const { engines } = useEngines(60000);
  const engine = engines?.find((e) => e.name === row.module?.name);
  const request = run?.request;
  const models = (request?.models ?? []).map((id, i) => ({ id, name: engine?.models.find((m) => m.id === id)?.name ?? row.models?.[i] ?? id, known: engine?.models.find((m) => m.id === id) }));
  // a labeler taken out no longer says its settings' names: the values are shown under the keys they were sent by
  const settings: EngineSetting[] = engine?.settings ?? Object.keys(request?.settings ?? {}).map((key) => ({ key, title: key, type: "text" }));
  const sent = settings.filter((s) => request && s.key in request.settings);
  const beside = sent.filter((s) => s.place === "labels");
  const others = sent.filter((s) => s.place !== "labels");
  const byText = models.filter((m) => (m.known ? m.known.kind === "text" : true)).map((m) => m.name);
  return (
    <section className="board-section run-settings">
      <h2>설정</h2>
      <div className="card al-facts">
        {request && (
          <dl className="run-asked">
            {request.labels.map((l) => (
              <Asked key={l.name} name={l.name}>
                {l.words.length > 0 && (
                  <Way who={byText.join(" · ") || "글로 찾는 모델"} what={l.words} />
                )}
                {Object.entries(l.from)
                  .filter(([, classes]) => classes.length > 0)
                  .map(([id, classes]) => {
                    const m = models.find((x) => x.id === id);
                    return <Way key={id} who={m?.name ?? id} what={classes.map((c) => m?.known?.classes.find((k) => k.name === c)?.title ?? c)} />;
                  })}
              </Asked>
            ))}
            {beside.map((s) => (
              <Asked key={s.key} name={s.title} plain>
                {settingSays(s, request.settings[s.key]) === "없음" ? (
                  <span className="muted small">없음</span>
                ) : (
                  <Way who="" what={settingSays(s, request.settings[s.key]).split(",").map((w) => w.trim())} out />
                )}
              </Asked>
            ))}
          </dl>
        )}
        <div className="facts">
          <Fact label="모델">{models.map((m) => m.name).join(", ") || (row.models ?? []).join(", ") || "–"}</Fact>
          <Fact label="이미 있는 라벨">{row.compare === "check" ? "점검만" : row.compare === "add" ? "빠진 것만 더함" : "쓰지 않음"}</Fact>
          {request &&
            others.map((s) => (
              <Fact key={s.key} label={s.title}>
                <span title={s.help}>{settingSays(s, request.settings[s.key])}</span>
              </Fact>
            ))}
          <Fact label="서버">
            {row.node_name ?? "–"} · {row.gpus ? `GPU${row.gpu_indices?.length ? ` ${row.gpu_indices.join(", ")}` : ""}` : "CPU"}
          </Fact>
          <Fact label="프로그램">
            {title} {run?.module_version ?? ""}
          </Fact>
        </div>
      </div>
    </section>
  );
}

function Asked({ name, plain, children }: { name: string; plain?: boolean; children: ReactNode }) {
  return (
    <div>
      <dt>{plain ? name : <strong>{name}</strong>}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function Way({ who, what, out }: { who: string; what: string[]; out?: boolean }) {
  return (
    <span className="run-way">
      {who && <span className="muted small">{who}</span>}
      {what.map((w) => (
        <span key={w} className={`al-chip ${out ? "run-out" : ""}`}>
          {w}
        </span>
      ))}
    </span>
  );
}
