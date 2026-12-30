/** How the address says which project a screen is in. No React here, so it can be tried alone. */

/** The pages about projects' things. The others (홈 · 서버 · 작업 · 설정 …) are the Hub's own. */
export const PROJECT_PAGES = ["explore", "datasets", "labeling", "review", "autolabel", "training", "models", "infer", "pipelines"];

/** Where a page opens: a project's, or with "" the board of every project. 추론 has one screen for both. */
export function projectHref(page: string, projectId: string): string {
  return projectId && page !== "infer" && PROJECT_PAGES.includes(page) ? `#/${page}/project/${projectId}` : `#/${page}`;
}

/**
 * The project an address itself names: its id, "" for a page's board of every project, null when only what it opens
 * can tell (a run, a model, a version …) or it is about none.
 */
export function routeProject(hash: string): string | null {
  const [, page = "", sub = "", arg = ""] = hash.split("?")[0].split("/");
  if (!PROJECT_PAGES.includes(page) || page === "infer") return null;
  if (!sub) return "";
  if ((sub === "project" || (page === "datasets" && sub === "mix")) && arg) return arg;
  return null;
}

/**
 * Where to go when another project is chosen in the top bar while ``hash`` is open: that project's page (what is open
 * belongs to another), or null to stay: 추론, 새 오토라벨 and a pipeline being made just follow. 새 오토라벨 opened for a
 * set, a version or an earlier run of another project begins anew.
 */
export function hrefOnChoice(hash: string, projectId: string): string | null {
  const [, page = "", sub = "", , named = ""] = hash.split("?")[0].split("/");
  if (page === "autolabel" && sub === "new") return named ? "#/autolabel/new" : null;
  if (page === "infer" || (page === "pipelines" && sub === "new" && projectId)) return null;
  return projectHref(page, projectId);
}
