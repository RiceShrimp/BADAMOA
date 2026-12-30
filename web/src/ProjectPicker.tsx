import { type ReactNode, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { api } from "./api";
import type { Project } from "./catalogTypes";
import { projectHref } from "./projectRoute";
import { Icon, usePolling } from "./ui";

// ---- the project chosen in the top bar, for every screen -------------------------------

/**
 * Kept for this browser (a new tab begins with it) and for this tab (another tab may be in another project, and a
 * reload stays in this one's). "" or nothing: 모든 프로젝트.
 */
const PROJECT_KEY = "badamoa.project";

function kept(): string {
  try {
    return sessionStorage.getItem(PROJECT_KEY) ?? localStorage.getItem(PROJECT_KEY) ?? "";
  } catch {
    return "";
  }
}

let chosen = kept();
const watching = new Set<() => void>();

/**
 * The project being worked in from here on: the menus open in it. Called when something of a project is opened
 * ("" goes back to 모든 프로젝트).
 */
export function rememberProject(id: string) {
  if (id === chosen) return;
  chosen = id;
  try {
    sessionStorage.setItem(PROJECT_KEY, id);
    localStorage.setItem(PROJECT_KEY, id);
  } catch {
    /* not remembered across reloads */
  }
  watching.forEach((tell) => tell());
}

/** The choice as it is now, outside of a screen's drawing (where to go after something was saved). */
export const rememberedProject = (): string => chosen;

const watch = (tell: () => void) => {
  watching.add(tell);
  return () => void watching.delete(tell);
};

/** The project chosen in the top bar: its id, "" for 모든 프로젝트. A screen's list shows only its things. */
export function useChosenProject(): string {
  return useSyncExternalStore(watch, () => chosen);
}

/** A screen that shows something of a project says whose it is, once known: the choice in the top bar follows. */
export function useInProject(projectId: string | null | undefined) {
  useEffect(() => {
    if (projectId) rememberProject(projectId);
  }, [projectId]);
}

/**
 * For a dialog or form that needs one project: the chosen one, with 모든 프로젝트 the one picked here (``choose``),
 * the first until then. ``chosen`` false: show a ``ProjectPicker``, as the top bar does not say which.
 */
export function useProject() {
  const { data: projects } = usePolling(() => api<Project[]>("/projects"), 30000);
  const current = useChosenProject();
  const [picked, setPicked] = useState("");
  const there = (id: string) => (projects?.some((p) => p.id === id) ? id : "");
  const projectId = there(current) || there(picked) || (projects?.[0]?.id ?? "");
  const choose = (id: string) => {
    setPicked(id);
    if (current) rememberProject(id);
  };
  return { projects, projectId, choose, chosen: current !== "" };
}

export function ProjectPicker({
  projects,
  projectId,
  onChange,
  blank,
}: {
  projects: Project[] | null;
  projectId: string;
  onChange: (id: string) => void;
  blank?: string; // what stands there while none is picked
}) {
  return (
    <label className="project-picker">
      <span className="eyebrow">프로젝트</span>
      <select value={projectId} onChange={(e) => onChange(e.target.value)} aria-label="프로젝트">
        {blank && !projectId && <option value="">{blank}</option>}
        <ProjectOptions projects={projects} />
      </select>
    </label>
  );
}

/** The projects of a select, folder by folder. */
function ProjectOptions({ projects }: { projects: Project[] | null }) {
  const folders = useMemo(() => {
    const out = new Map<string, Project[]>();
    for (const p of projects ?? []) out.set(p.folder, [...(out.get(p.folder) ?? []), p]);
    return [...out.entries()].sort(([a], [b]) => Number(!a) - Number(!b) || a.localeCompare(b, "ko"));
  }, [projects]);
  const option = (p: Project) => (
    <option key={p.id} value={p.id}>
      {p.name}
    </option>
  );
  if (folders.length === 1 && !folders[0][0]) return folders[0][1].map(option);
  return folders.map(([folder, inside]) => (
    <optgroup key={folder || "-"} label={folder || "폴더 없음"}>
      {inside.map(option)}
    </optgroup>
  ));
}

// ---- the top bar's choice ----------------------------------------------------------------

/** Which project the screens are in, on the pages that are about a project's things. */
export function ProjectChoice({ projects, value, onChoose }: { projects: Project[] | null; value: string; onChoose: (id: string) => void }) {
  const now = projects?.find((p) => p.id === value);
  const none = projects?.length === 0;
  return (
    <label className={`project-choice${now ? " one" : ""}`} title={now ? `프로젝트: ${now.folder ? `${now.folder} / ` : ""}${now.name}` : "모든 프로젝트를 봅니다"}>
      <Icon name="folder" size={14} />
      {now?.folder && <span className="muted">{now.folder} /</span>}
      <select value={now ? value : ""} onChange={(e) => onChoose(e.target.value)} disabled={none} aria-label="프로젝트">
        <option value="">{none ? "프로젝트 없음" : "모든 프로젝트"}</option>
        <ProjectOptions projects={projects} />
      </select>
    </label>
  );
}

/** The first crumb of a project's page: the page of 모든 프로젝트. */
export function AllProjects({ page, children }: { page: string; children: ReactNode }) {
  return (
    <a href={projectHref(page, "")} title="모든 프로젝트를 봅니다">
      {children}
    </a>
  );
}
