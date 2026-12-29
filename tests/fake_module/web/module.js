// Says what the page around it answers, and tries what a module's screen must not be able to do.
const said = document.getElementById("said");
const say = (text) => (said.textContent += `${text}\n`);
const waiting = new Map();
let next = 0;

function call(name, args = {}, extra = {}) {
  const id = String(++next);
  parent.postMessage({ moa: 1, id, call: name, args, ...extra }, "*");
  return new Promise((resolve, reject) => waiting.set(id, { resolve, reject }));
}

window.addEventListener("message", (e) => {
  if (e.source !== parent || e.data?.moa !== 1) return;
  if (e.data.push) {
    if (e.data.push === "theme") document.body.className = e.data.data;
    say(`push ${e.data.push}: ${e.data.push === "run" ? e.data.data.state : e.data.data}`);
    return;
  }
  const { resolve, reject } = waiting.get(e.data.id) ?? {};
  waiting.delete(e.data.id);
  if ("error" in e.data) reject?.(new Error(e.data.error));
  else resolve?.(e.data.result);
});

async function attempt(what, work) {
  try {
    say(`${what}: 됨 ${JSON.stringify(await work())}`);
  } catch (e) {
    say(`${what}: 막힘 (${e.message || e})`);
  }
}

(async () => {
  const hello = await call("hello");
  document.body.className = hello.theme;
  say(`hello: ${JSON.stringify(hello)}`);
  await attempt("부모 화면 읽기", () => parent.document.title);
  await attempt("저장소 읽기", () => localStorage.length);
  await attempt("fetch", async () => (await fetch("/api/health")).status);
  await attempt("표에 없는 호출", () => call("users.list"));
  const projects = await call("projects.list");
  say(`projects: ${projects.map((p) => p.name).join(", ")}`);
  const project = hello.project ?? projects[0];
  if (project) {
    const datasets = await call("datasets.list", { project: project.id });
    say(`datasets: ${datasets.map((d) => `${d.name} ${d.version} ${d.images}장`).join(", ")}`);
    const runs = await call("runs.list", { project: project.id });
    say(`runs: ${runs.map((r) => `${r.name} ${r.state}`).join(", ")}`);
    const done = runs.find((r) => r.state === "done");
    if (done) {
      const page = await call("runs.images", { id: done.id, offset: 0, limit: 4, filter: "all" });
      say(`images: ${page.total}`);
      for (const image of page.items) {
        const img = document.createElement("img");
        img.src = image.url;
        document.getElementById("images").append(img);
      }
    }
  }
  say("끝");
  await new Promise((r) => setTimeout(r, 300));
  if (location.hash === "#leave") location.href = "http://example.com/";
})();
