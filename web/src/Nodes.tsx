import { useEffect, useState } from "react";
import "./nodes.css";
import { OrderReset, SortHandle, SortItem, Sortable, useOrder } from "./Order";
import { DiskAlertLine, type DiskAlert } from "./DiskAlerts";
import { type HubAddress, type JoinToken, api } from "./api";
import { bytesLabel } from "./catalogTypes";
import { KIND, type Kind, type StorageInfo, type StorageKind } from "./NodeStorage";
import { CopyBlock, Icon, Modal, RefreshButton, gb, timeAgo, usePolling, useUpdatedAt } from "./ui";

const ROLES = [
  { id: "compute", label: "학습용" },
  { id: "autolabel", label: "오토라벨용" },
  { id: "inference", label: "추론용" },
  { id: "storage", label: "데이터 서버용" },
  { id: "embedding", label: "임베딩용" },
];

// ---- what the Hub sends (/api/gpu-board) ----------------------------------------------------

interface Occupant {
  kind: "job" | "person";
  job_id?: string;
  label?: string;
  href?: string;
  epoch?: number;
  epochs?: number;
  eta_s?: number;
  who?: string;
  programs?: string;
  light?: boolean; // a person's light use beside which a job can still run
}

interface BoardGpu {
  index: number;
  name: string | null;
  memory_total_mb: number | null;
  memory_used_mb: number | null;
  utilization_pct: number | null;
  temperature_c: number | null;
  power_w: number | null;
  state: "free" | "job" | "busy" | "reserved" | "resting" | "offline"; // resting: idle, on a server that takes no new jobs
  reserved: boolean;
  occupant: Occupant | null;
}

export interface BoardNode {
  id: string;
  name: string;
  status: "online" | "offline" | "disabled";
  enabled: boolean;
  connected: boolean; // it answers, whether or not it takes new jobs
  running: number; // jobs on it now, with a GPU or without
  is_local: boolean;
  agent_version: string;
  roles: string[];
  gpu_name: string | null;
  cpu_pct: number | null;
  memory_pct: number | null;
  disk: { mount: string; pct: number; free_gb: number } | null;
  cpu?: { pct: number | null; cores: number | null; model: string | null };
  memory?: { used_gb: number; total_gb: number } | null;
  disks?: { mount: string; total_gb: number; free_gb: number; pct: number }[];
  cache_dir?: string; // as an admin set it ("" = the node picks)
  cache?: { dir: string; auto: boolean; free_gb: number | null; bytes: number | null; files: number | null } | null;
  work_dir?: string; // as an admin set it ("" = the node picks)
  // environments, work folders and fetched files: the folder in use (nodes from 0.74.0)
  work?: { dir: string; auto: boolean; free_gb: number | null; error?: string; moving?: boolean } | null;
  data_dir?: string; // as an admin set it ("" = the node picks)
  // pictures taken from videos: the folder in use (nodes from 0.124.0)
  data?: { dir: string; auto: boolean; free_gb: number | null; error?: string } | null;
  disk_alerts?: DiskAlert[]; // disks BADAMOA writes to there that are nearly full
  serve?: { port: number; addresses?: string[]; error?: string } | null;
  os?: string;
  account?: { name: string; admin: boolean } | null; // the account the node runs as (admin: installed with sudo)
  last_seen_at: string | null;
  gpus: BoardGpu[];
}

/** A Linux node installed without sudo: it runs as one account and cannot change the server's settings. */
export function withoutSudo(node: { os?: string; account?: { name: string; admin: boolean } | null }): boolean {
  return node.os === "linux" && !!node.account && !node.account.admin;
}

export const WITHOUT_SUDO_HINT =
  "sudo 없이 설치되어 이 계정으로만 돕니다. 부팅 때는 이 계정의 crontab으로 켜지고, 방화벽(이미지 전송 포트 8475)과 " +
  "Docker의 사내 레지스트리 허용 같은 서버 설정은 스스로 하지 못합니다. sudo로 쓰려면 서버 추가의 Linux 명령(sudo)을 " +
  "이 서버에서 다시 실행하세요: 같은 서버로 이어받고, 이 계정의 서버는 멈춥니다(학습이 돌 때는 끝난 뒤에).";

/** The Hub PC's node runs inside the Hub, as the account that started it: nothing to reinstall, only root's setup. */
export const HUB_WITHOUT_SUDO_HINT =
  "Hub를 이 계정으로(sudo 없이) 띄워서, Hub 안에서 도는 이 PC의 서버도 이 계정으로 돕니다. 학습 · 오토라벨 · 임베딩은 " +
  "그대로 되고, 재부팅 자동 실행(설정 → Hub 실행)은 이 계정의 crontab으로 켜집니다. 방화벽(8470 · 이미지 전송 8475)을 " +
  "열거나 Docker의 사내 레지스트리를 허용하는 것 같은 서버 설정은 스스로 하지 못하니, 필요하면 관리자가 한 번 직접 합니다. " +
  "Hub를 sudo로 띄우지는 마세요: 데이터 폴더가 root의 것이 됩니다.";

interface Board {
  hub_version: string;
  nodes: BoardNode[];
  counts: { free: number; job: number; busy: number; reserved: number; resting: number; offline: number; waiting: number };
  waiting: { job_id: string; label: string; href: string; gpus: number; min_vram_mb: number; reason: string }[];
  next_free: { node: string; label: string; eta_s: number; gpus: number[] } | null;
}

export function duration(seconds: number): string {
  if (seconds < 90) return "1분 안에";
  if (seconds < 3600) return `약 ${Math.round(seconds / 60)}분 뒤`;
  const hours = seconds / 3600;
  return hours < 24 ? `약 ${hours.toFixed(hours < 10 ? 1 : 0)}시간 뒤` : `약 ${Math.round(hours / 24)}일 뒤`;
}

/** "13분 남음": short enough for a GPU tile. */
function left(seconds: number): string {
  if (seconds < 90) return "곧 끝";
  if (seconds < 3600) return `${Math.round(seconds / 60)}분 남음`;
  const hours = seconds / 3600;
  return hours < 24 ? `${hours.toFixed(hours < 10 ? 1 : 0)}시간 남음` : `${Math.round(hours / 24)}일 남음`;
}

/** A server switched off for new jobs (비활성화). */
export const RESTING = "쉬는 중 · 새 작업 안 받음";

const nodeId = (node: { id: string }) => node.id;

/**
 * Every GPU of every server on one board: what holds it (a BADAMOA run, a person, nobody, kept for
 * people) and how full its memory is, the height of the fill. Above it, the jobs waiting for a GPU.
 */
export function Nodes({ isAdmin }: { isAdmin: boolean }) {
  const { data: board, error, refresh } = usePolling(() => api<Board>("/gpu-board"), 5000);
  const updated = useUpdatedAt(board);
  const order = useOrder("nodes", board?.nodes, nodeId);
  const [adding, setAdding] = useState(false);
  const [editing, setEditing] = useState<BoardNode | null>(null);
  const [updating, setUpdating] = useState<BoardNode | null>(null);
  const c = board?.counts;
  const total = c ? c.free + c.job + c.busy + c.reserved : 0;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>노드</h1>
          <p className="muted">
            MOA에 연결한 서버를 노드라고 합니다. 서버마다 GPU를 한 판에 보여 줍니다. 칸이 차오른 높이는 GPU 메모리이고, 사람이 쓰는 GPU와 사람 전용으로 둔
            GPU에는 작업을 보내지 않습니다.
          </p>
        </div>
        <div className="head-actions">
          <OrderReset order={order} />
          <RefreshButton onRefresh={refresh} updated={updated} />
          {isAdmin && (
            <button className="primary" onClick={() => setAdding(true)}>
              <Icon name="plus" />
              서버 추가
            </button>
          )}
        </div>
      </div>

      {c && (
        <div className="board-counts">
          <span className="board-count">
            빈 GPU <strong>{c.free}</strong> / {total}
          </span>
          <span className="board-count">
            <i className="swatch job" />
            MOA {c.job}
          </span>
          <span className="board-count">
            <i className="swatch busy" />
            사람 {c.busy}
          </span>
          {c.reserved > 0 && (
            <span className="board-count">
              <i className="swatch reserved" />
              사람 전용 {c.reserved}
            </span>
          )}
          {c.resting > 0 && (
            <span className="board-count" title="비활성화한 서버의 GPU입니다. 새 작업을 보내지 않습니다">
              <i className="swatch resting" />
              쉬는 중 {c.resting}
            </span>
          )}
          {c.offline > 0 && <span className="board-count">연결 끊김 {c.offline}</span>}
          <span className="board-count">대기 {c.waiting}</span>
        </div>
      )}

      {board && board.waiting.length > 0 && (
        <div className="board-queue">
          {board.waiting.slice(0, 3).map((w) => (
            <div key={w.job_id} className="queue-row">
              <Icon name="clock" size={14} />
              <span>
                대기 · <a href={w.href}>{w.label}</a> · GPU {w.gpus}개
                {w.min_vram_mb ? ` · ${gb(w.min_vram_mb)} 이상` : ""}
              </span>
              <span className="muted">{w.reason}</span>
            </div>
          ))}
          {board.waiting.length > 3 && <div className="muted small">외 {board.waiting.length - 3}개 · 작업 화면에서 확인</div>}
          {board.next_free && (
            <div className="muted small">
              가장 먼저 끝날 학습: {board.next_free.label} ({board.next_free.node} GPU {board.next_free.gpus.join(", ")}){" "}
              {duration(board.next_free.eta_s)}
            </div>
          )}
        </div>
      )}

      {error && <div className="error">{error}</div>}
      {board && board.nodes.length === 0 && <div className="card empty">연결된 서버가 없습니다.</div>}
      {board && board.nodes.length > 0 && (
        <section className="card board sort-list">
          <Sortable ids={order.ordered.map(nodeId)} onMove={order.move} list>
            {order.ordered.map((node) => (
              <SortItem key={node.id} id={node.id}>
                <ServerRow
                  node={node}
                  hubVersion={board.hub_version}
                  isAdmin={isAdmin}
                  onEdit={() => setEditing(node)}
                  onUpdate={() => setUpdating(node)}
                  onChanged={() => void refresh()}
                />
              </SortItem>
            ))}
          </Sortable>
          {isAdmin && (
            <button className="board-add" onClick={() => setAdding(true)}>
              <Icon name="plus" size={14} />
              서버 추가 <span className="muted small">Ubuntu · Windows — 한 줄 명령으로 연결</span>
            </button>
          )}
        </section>
      )}
      {board && board.nodes.length > 0 && (
        <div className="board-legend muted small">
          <span>
            <i className="swatch job" /> MOA 실행
          </span>
          <span>
            <i className="swatch busy" /> 사람이 쓰는 중 (<a href="#/settings/gpu">기준</a>)
          </span>
          <span>
            <i className="swatch free" /> 비어 있음
          </span>
          <span>
            <i className="swatch reserved" /> 사람 전용 (작업을 보내지 않음)
          </span>
          <span>
            <i className="swatch cpu" /> CPU · <i className="swatch memory" /> 메모리 · <i className="swatch disk" /> 디스크
          </span>
          <span>
            <i className="swatch full" /> 90% 넘음
          </span>
          <span>칸이 차오른 높이 = GPU 메모리</span>
        </div>
      )}

      {adding && <AddNode onClose={() => setAdding(false)} />}
      {updating && <UpdateNode node={updating} onClose={() => setUpdating(null)} />}
      {editing && (
        <EditNode
          node={editing}
          onClose={() => {
            setEditing(null);
            void refresh();
          }}
        />
      )}
    </>
  );
}

/** x.y.z later than another; anything else is not compared. */
function later(a: string, b: string): boolean {
  const pa = a.split(".").map(Number);
  const pb = b.split(".").map(Number);
  if ([...pa, ...pb].some(Number.isNaN)) return false;
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    if ((pa[i] ?? 0) !== (pb[i] ?? 0)) return (pa[i] ?? 0) > (pb[i] ?? 0);
  }
  return false;
}
const SELF_UPDATE_SINCE = "0.31.0"; // nodes from this version update themselves

function ServerRow({
  node,
  hubVersion,
  isAdmin,
  onEdit,
  onUpdate,
  onChanged,
}: {
  node: BoardNode;
  hubVersion: string;
  isAdmin: boolean;
  onEdit: () => void;
  onUpdate: () => void;
  onChanged: () => void;
}) {
  const behind = Boolean(node.agent_version) && later(hubVersion, node.agent_version);
  const updatesItself = behind && !later(SELF_UPDATE_SINCE, node.agent_version);
  const toggle = async () => {
    const stop = node.enabled;
    if (stop && !window.confirm(`${node.name}을(를) 비활성화할까요?\n새 작업을 보내지 않습니다. 실행 중인 작업은 끝까지 갑니다. 언제든 "다시 사용"으로 되돌릴 수 있습니다.`)) return;
    await api(`/nodes/${node.id}`, { method: "PATCH", body: { enabled: !stop } });
    onChanged();
  };
  const online = node.connected;
  const sys = systemBars(node);
  return (
    <div className={`board-row ${online ? "" : "away"}`}>
      <div className="board-server">
        <span className="with-grip">
          <SortHandle />
          <a className="board-name" href={`#/nodes/${node.id}`}>
            <i className={`dot ${online && !node.enabled ? "resting" : online ? "online" : "offline"}`} />
            {node.name}
          </a>
        </span>
        <div className="muted small">
          {node.gpus.length > 0 ? `${node.gpu_name ?? "GPU"} × ${node.gpus.length}` : "GPU 없음"}
          {node.is_local ? " · Hub" : ""}
        </div>
        <RoleChips roles={node.roles} />
        {withoutSudo(node) &&
          (node.is_local ? (
            <div className="small muted" title={HUB_WITHOUT_SUDO_HINT}>
              sudo 없이 실행 · Hub와 같은 {node.account?.name} 계정
            </div>
          ) : (
            <div className="small warn-text" title={WITHOUT_SUDO_HINT}>
              sudo 없이 설치 · {node.account?.name} 계정으로 실행
            </div>
          ))}
        {sys.length > 0 && <SysBars bars={sys} />}
        {online && <DiskAlertLine alerts={node.disk_alerts} />}
        {!online && <div className="small bad-text">응답 없음 · {timeAgo(node.last_seen_at)}</div>}
        {!node.enabled && (
          <div className="small rest-text">
            {RESTING}
            {online && node.running > 0 && <div>실행 중인 작업 {node.running}개는 끝까지 갑니다</div>}
          </div>
        )}
        {behind && (
          <div className="small warn-text">
            MOA {node.agent_version} · Hub {hubVersion}
            {updatesItself ? (
              " — 작업이 없을 때 스스로 업데이트"
            ) : isAdmin ? (
              <>
                {" — "}
                <button className="link small" onClick={onUpdate}>
                  업데이트 방법
                </button>
              </>
            ) : (
              " — 업데이트 필요"
            )}
          </div>
        )}
        {isAdmin && (
          <div className="row-links">
            <button className="link small" onClick={onEdit}>
              설정
            </button>
            <button className="link small" onClick={() => void toggle()}>
              {node.enabled ? "비활성화" : "다시 사용"}
            </button>
          </div>
        )}
      </div>
      <div className="board-gpus">
        {node.gpus.length === 0 && <div className="muted small board-nogpu">이 서버는 CPU 작업만 받습니다.</div>}
        {node.gpus.map((gpu) => (
          <GpuTile key={gpu.index} gpu={gpu} />
        ))}
      </div>
    </div>
  );
}

/** "931 GB" / "2.7 TB" */
function capacity(gbValue: number): string {
  return gbValue >= 1000 ? `${(gbValue / 1024).toFixed(1)} TB` : `${Math.round(gbValue)} GB`;
}

const FULL_PCT = 90; // from here a processor, memory or disk bar turns red

interface SysInfo {
  kind: "cpu" | "memory" | "disk";
  label: string;
  value: string;
  pct: number | null;
  title?: string;
  alert?: string; // a disk over 90%: a red dot beside the label; the line itself stays the total
}

/** Processor, memory and disks (added up): always the same three lines under a server's name. */
function systemBars(node: BoardNode): SysInfo[] {
  const bars: SysInfo[] = [];
  const cpu = node.cpu;
  if (cpu && (cpu.pct != null || cpu.cores)) {
    bars.push({
      kind: "cpu",
      label: "CPU",
      value: [cpu.pct != null ? `${Math.round(cpu.pct)}%` : null, cpu.cores ? `${cpu.cores}코어` : null].filter(Boolean).join(" · "),
      pct: cpu.pct,
      title: cpu.model ?? undefined,
    });
  }
  if (node.memory) {
    const { used_gb, total_gb } = node.memory;
    const pct = total_gb ? (used_gb / total_gb) * 100 : null;
    bars.push({
      kind: "memory",
      label: "메모리",
      value: `${Math.round(used_gb)} / ${Math.round(total_gb)} GB`,
      pct,
      title: pct != null ? `${Math.round(pct)}% 사용` : undefined,
    });
  }
  const disks = node.disks ?? [];
  if (disks.length > 0) {
    const total = disks.reduce((n, d) => n + d.total_gb, 0);
    const free = disks.reduce((n, d) => n + d.free_gb, 0);
    const full = disks.filter((d) => d.pct >= FULL_PCT);
    const each = disks.map((d) => `${d.mount} ${capacity(d.free_gb)} 남음 / ${capacity(d.total_gb)} (${Math.round(d.pct)}%)`);
    const alert = full.length
      ? `90% 넘은 디스크: ${full.map((d) => `${d.mount} ${Math.round(d.pct)}% (${capacity(d.free_gb)} 남음)`).join(", ")}`
      : undefined;
    bars.push({
      kind: "disk",
      // Always the disks added up; one nearly full only adds a red dot (each disk: hover, or the server's page).
      label: disks.length > 1 ? `디스크 ${disks.length}개` : "디스크",
      value: `${capacity(free)} 남음`,
      pct: total ? ((total - free) / total) * 100 : null,
      title: [alert, `전체 ${capacity(free)} 남음 / ${capacity(total)}`, ...each].filter(Boolean).join("\n"),
      alert,
    });
  }
  return bars;
}

function SysBars({ bars }: { bars: SysInfo[] }) {
  return (
    <div className="sys-bars">
      {bars.map((b) => {
        const full = b.pct != null && b.pct >= FULL_PCT;
        return (
          <div key={b.kind} className={`sys-item ${b.kind}${full ? " full" : ""}`} title={b.title}>
            <div className="sys-line">
              <span>
                {b.label}
                {b.alert && <i className="sys-alert" role="img" aria-label={b.alert} />}
              </span>
              <strong>{b.value}</strong>
            </div>
            <div className="sys-bar">
              <i style={{ width: `${Math.min(100, Math.max(0, b.pct ?? 0))}%` }} />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function GpuTile({ gpu }: { gpu: BoardGpu }) {
  const used = gpu.memory_used_mb ?? 0;
  const level = gpu.memory_total_mb ? Math.min(100, (used / gpu.memory_total_mb) * 100) : 0;
  const o = gpu.occupant;
  const kind = gpu.state === "job" ? "job" : gpu.state === "busy" ? "busy" : gpu.state === "reserved" || gpu.state === "resting" || gpu.state === "offline" ? gpu.state : "free";
  const temp = gpu.temperature_c;
  // always shown; amber from 75 °C, red from 83 °C (where GPUs start slowing themselves down)
  const heat = temp == null ? "" : temp >= 83 ? "bad-text" : temp >= 75 ? "warn-text" : "";
  // how hard it computes, and how much of its memory is taken: two different things, both as numbers
  const util = gpu.utilization_pct != null ? `${Math.round(gpu.utilization_pct)}%` : null;
  const vram = gpu.memory_total_mb ? `${(used / 1024).toFixed(1)} / ${Math.round(gpu.memory_total_mb / 1024)} GB` : null;
  const detail = [
    gpu.utilization_pct != null ? `사용률 ${Math.round(gpu.utilization_pct)}%` : null,
    gpu.memory_total_mb ? `메모리 ${(used / 1024).toFixed(1)} / ${gb(gpu.memory_total_mb)}` : null,
    gpu.temperature_c != null ? `${gpu.temperature_c}°C` : null,
    gpu.power_w != null ? `${Math.round(gpu.power_w)} W` : null,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <div className={`gpu-tile ${kind}`} title={detail}>
      {kind !== "offline" && <div className="gpu-level" style={{ height: `${level}%` }} />}
      <div className="gpu-body">
        <div className="gpu-head">
          <span>{gpu.index}</span>
          {temp != null && kind !== "offline" && (
            <span className={`gpu-temp ${heat}`} title="GPU 온도">
              {temp}°C
            </span>
          )}
        </div>
        {kind === "job" && o && (
          <>
            <a className="gpu-who" href={o.href}>
              {o.label}
            </a>
            <div className="gpu-what">
              {o.epochs ? `epoch ${o.epoch ?? 0}/${o.epochs}` : "실행 중"}
              {o.eta_s != null ? ` · ${left(o.eta_s)}` : ""}
            </div>
          </>
        )}
        {kind === "busy" && (
          <>
            <div className="gpu-who">{o?.who || "알 수 없는 사용자"}</div>
            <div className="gpu-what">{o?.programs || "다른 프로세스"}</div>
          </>
        )}
        {(kind === "free" || kind === "reserved" || kind === "resting") && (
          <>
            <div className="gpu-who quiet">{kind === "reserved" ? "사람 전용" : kind === "resting" ? "쉬는 중" : "비어 있음"}</div>
            {kind === "resting" && <div className="gpu-what quiet">새 작업 안 받음</div>}
            {o?.light && <div className="gpu-what">{`${o.who || "누군가"} 사용 중`}</div>}
          </>
        )}
        {kind === "offline" && <div className="gpu-who quiet">연결 끊김</div>}
        {kind !== "offline" && (util || vram) && (
          <dl className="gpu-stats">
            {util && (
              <>
                <dt>사용률</dt>
                <dd>{util}</dd>
              </>
            )}
            {vram && (
              <>
                <dt>VRAM</dt>
                <dd>{vram}</dd>
              </>
            )}
          </dl>
        )}
      </div>
    </div>
  );
}

/** "/data" → "/data/badamoa-cache", "D:\\" → "D:\\badamoa-cache" */
function folderIn(mount: string, name: string): string {
  const windows = /^[A-Za-z]:/.test(mount);
  const sep = windows ? "\\" : "/";
  return mount.endsWith("/") || mount.endsWith("\\") ? `${mount}${name}` : `${mount}${sep}${name}`;
}

/** A folder on the node: one on each disk, a typed one, or the node's own pick (the disk with the most room). */
function FolderPick({
  node,
  title,
  folder,
  current,
  value,
  onChange,
}: {
  node: BoardNode;
  title: string;
  folder: string; // the folder's name on a disk ("badamoa-cache")
  current?: { dir: string; auto: boolean } | null; // the folder in use now
  value: string;
  onChange: (dir: string) => void;
}) {
  const disks = (node.disks ?? []).filter((d) => d.total_gb >= 2);
  const options = disks.map((d) => ({ dir: folderIn(d.mount, folder), disk: d }));
  const [typing, setTyping] = useState(value !== "" && !options.some((o) => o.dir === value));
  const choice = typing ? "\u0000typed" : value;
  return (
    <div className={typing ? "pick-or-type two" : "pick-or-type"}>
      <select
        value={choice}
        onChange={(e) => {
          const v = e.target.value;
          setTyping(v === "\u0000typed");
          onChange(v === "\u0000typed" ? "" : v);
        }}
        aria-label={title}
      >
        <option value="">
          자동 — 남은 공간이 가장 많은 디스크{current?.auto && current.dir ? ` (지금: ${current.dir})` : ""}
        </option>
        {options.map((o) => (
          <option key={o.dir} value={o.dir}>
            {o.dir} · 남은 {Math.round(o.disk.free_gb).toLocaleString()} / {Math.round(o.disk.total_gb).toLocaleString()} GB
          </option>
        ))}
        <option value={"\u0000typed"}>직접 입력…</option>
      </select>
      {typing && (
        <input value={value} onChange={(e) => onChange(e.target.value)} placeholder={`/data/${folder}`} aria-label={`${title} 폴더`} autoFocus />
      )}
    </div>
  );
}

/** Where environments, work folders of jobs and fetched weights and code go on the node. */
function WorkPlace({ node, value, onChange }: { node: BoardNode; value: string; onChange: (dir: string) => void }) {
  const work = node.work;
  return (
    <>
      <div className="field-label">작업 폴더 위치</div>
      <p className="muted small">
        가상환경 · 학습이 쓰는 폴더 · 받아 둔 가중치와 코드를 두는 곳입니다. 수십 GB가 될 수 있으니 여유 있는 디스크를 고르세요. 바꾸면 그동안의
        것은 작업이 없을 때 옮기고, 이미 만든 가상환경은 있던 곳에서 계속 씁니다.
      </p>
      <FolderPick node={node} title="작업 폴더 위치" folder="badamoa-work" current={work} value={value} onChange={onChange} />
      {work ? (
        <div className="muted small">
          지금 {work.dir}
          {work.free_gb != null ? ` · 그 디스크 남은 공간 ${work.free_gb.toLocaleString()} GB` : ""}
          {work.moving ? " · 옮기는 중" : ""}
        </div>
      ) : (
        <div className="muted small">이 서버의 MOA는 0.74.0부터 작업 폴더를 따로 둡니다(지금은 MOA 폴더 안).</div>
      )}
      {work?.error && <div className="small bad-text">{work.error}</div>}
    </>
  );
}

/** Where pictures taken from videos go: datasets' originals, never emptied with the rest. */
function DataPlace({ node, value, onChange }: { node: BoardNode; value: string; onChange: (dir: string) => void }) {
  const data = node.data;
  return (
    <>
      <div className="field-label">영상에서 뽑은 이미지 위치</div>
      <p className="muted small">
        영상을 데이터셋으로 가져올 때 뽑은 이미지를 두는 곳입니다. 데이터셋의 원본이라 저장 공간 비우기나 서버 삭제로 지워지지 않습니다. 바꾸면
        새 영상 폴더부터 새 위치에 두고, 이미 뽑은 것은 있던 곳에 남습니다.
      </p>
      <FolderPick node={node} title="영상에서 뽑은 이미지 위치" folder="badamoa-data" current={data} value={value} onChange={onChange} />
      {data ? (
        <div className="muted small">
          지금 {data.dir}
          {data.free_gb != null ? ` · 그 디스크 남은 공간 ${data.free_gb.toLocaleString()} GB` : ""}
        </div>
      ) : (
        <div className="muted small">이 서버의 MOA는 0.124.0부터 영상을 가져올 수 있습니다.</div>
      )}
      {data?.error && <div className="small bad-text">{data.error}</div>}
    </>
  );
}

/** Where images received from other nodes are kept on this one: a disk, a typed folder, or the node's own pick. */
function CachePlace({ node, value, onChange }: { node: BoardNode; value: string; onChange: (dir: string) => void }) {
  const cache = node.cache;
  return (
    <>
      <div className="field-label">받은 이미지 보관 위치</div>
      <p className="muted small">
        다른 서버에 있는 이미지로 이 서버에서 학습할 때, 그 이미지를 받아 두는 곳입니다(같은 이미지는 한 번만). 수백 GB가 될 수 있으니
        여유 있는 디스크를 고르세요.
      </p>
      <FolderPick node={node} title="받은 이미지 보관 위치" folder="badamoa-cache" current={cache} value={value} onChange={onChange} />
      <div className="muted small">
        {cache?.files ? `받아 둔 이미지 ${cache.files.toLocaleString()}장 · ${fileSizeGb(cache.bytes ?? 0)}` : "아직 받아 둔 이미지가 없습니다"}
        {cache?.free_gb != null ? ` · 그 디스크 남은 공간 ${cache.free_gb.toLocaleString()} GB` : ""}
        {node.serve?.port ? ` · 이미지 전송 포트 ${node.serve.port}` : ""}
      </div>
      {node.serve && !node.serve.port && (
        <div className="small bad-text">다른 서버가 이 서버의 이미지를 받을 수 없습니다: {node.serve.error || "이미지 전송 포트가 닫혀 있습니다"}</div>
      )}
    </>
  );
}

function fileSizeGb(bytes: number): string {
  return bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`;
}

/** What the server is for, as chips in the order of the role list (what a job can be sent to it for). */
function RoleChips({ roles }: { roles: string[] }) {
  const known = ROLES.filter((r) => roles.includes(r.id));
  const other = roles.filter((r) => !ROLES.some((k) => k.id === r));
  if (known.length + other.length === 0) return <div className="small warn-text">역할 없음 — 작업을 받지 않습니다</div>;
  return (
    <div className="role-chips" aria-label="역할">
      {known.map((r) => (
        <span key={r.id} className={`role-chip role-${r.id}`}>
          {r.label}
        </span>
      ))}
      {other.map((r) => (
        <span key={r} className="role-chip">
          {r}
        </span>
      ))}
    </div>
  );
}

function RolePicker({ roles, onChange }: { roles: string[]; onChange: (roles: string[]) => void }) {
  return (
    <div className="checks">
      {ROLES.map((r) => (
        <label key={r.id}>
          <input
            type="checkbox"
            checked={roles.includes(r.id)}
            onChange={(e) => onChange(e.target.checked ? [...roles, r.id] : roles.filter((x) => x !== r.id))}
          />
          {r.label}
        </label>
      ))}
    </div>
  );
}

export function AddNode({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState(""); // "": the server's hostname
  const [roles, setRoles] = useState(ROLES.map((r) => r.id));
  const [join, setJoin] = useState<JoinToken | null>(null);
  const [error, setError] = useState<string | null>(null);

  const create = async (): Promise<void> => {
    try {
      setJoin(await api<JoinToken>("/nodes/join-tokens", { body: { roles, ttl_minutes: 60, name: name.trim() } }));
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <Modal title="서버 추가" onClose={onClose}>
      {!join ? (
        <>
          <p>추가할 서버의 이름과 맡을 역할을 정하세요. 둘 다 나중에 서버 설정에서 바꿀 수 있습니다.</p>
          <label>
            이름 <span className="muted small">(선택)</span>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="비우면 그 서버의 이름(hostname)"
              maxLength={128}
            />
          </label>
          <div className="field-label">역할</div>
          <RolePicker roles={roles} onChange={setRoles} />
          {error && <div className="error">{error}</div>}
          <div className="modal-actions">
            <button className="primary" onClick={create} disabled={roles.length === 0}>
              설치 명령 만들기
            </button>
          </div>
        </>
      ) : (
        <>
          <p>
            추가할 서버의 터미널에서 아래 명령을 실행하세요. 명령은 <strong>1회용</strong>이고 1시간 뒤 만료됩니다.
          </p>
          <AddressNote where={join.address} onChange={create} />
          {!join.node_package.ready && (
            <div className="error">
              서버 설치 파일(badamoa {join.node_package.version})이 Hub에 아직 없어 설치가 중간에 멈춥니다. Hub를 소스에서 실행하면 시작할 때
              자동으로 만들어지니 잠시 뒤 다시 여세요. 설치본이라면 <code>badamoa hub publish-wheel &lt;wheel 파일&gt;</code>로 올리세요.
            </div>
          )}
          <p className="muted small">
            {join.name ? (
              <>
                이 명령으로 설치한 서버는 <strong>{join.name}</strong>(이)라는 이름으로 붙습니다.
              </>
            ) : (
              "이름은 그 서버의 이름(hostname)으로 정해집니다."
            )}
          </p>
          <CopyBlock label="Ubuntu / Linux" text={join.commands.linux} />
          <CopyBlock label="Ubuntu / Linux — sudo 권한이 없을 때 (그 계정에만 설치)" text={join.commands.linux_user} />
          <CopyBlock label="Windows (관리자 PowerShell)" text={join.commands.windows} />
          <p className="muted small">설치가 끝나면 서버 목록에 자동으로 나타나고, 서버를 재부팅해도 자동으로 다시 연결됩니다.</p>
          <div className="modal-actions">
            <button onClick={onClose}>닫기</button>
          </div>
        </>
      )}
    </Modal>
  );
}

const ADDRESS_SOURCE: Record<HubAddress["source"], string> = {
  detected: "이 PC의 네트워크 주소를 자동으로 넣었습니다 (브라우저는 localhost로 열려 있음)",
  browser: "지금 브라우저가 연 주소입니다",
  saved: "설정해 둔 Hub 주소입니다",
  launch: "Hub 실행 옵션(--public-url)의 주소입니다",
  "local-only": "다른 서버가 닿을 수 있는 주소가 없습니다",
};
const TYPED = "\u0000typed";

/** Which address the commands carry and why; change it when the new server cannot reach it. */
function AddressNote({ where, onChange }: { where: HubAddress; onChange: () => Promise<void> }) {
  const [editing, setEditing] = useState(false);
  const [picked, setPicked] = useState(where.url);
  const [typed, setTyped] = useState("");
  const [error, setError] = useState<string | null>(null);
  const others = where.candidates.filter((c) => c !== where.url);
  const save = async (url: string | null) => {
    try {
      setError(null);
      await api("/settings/hub-address", { method: "PUT", body: url === null ? {} : { url } });
      await onChange(); // new commands with the new address (the earlier ones simply expire)
      setEditing(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <div className={`address-note ${where.source === "local-only" ? "warn" : ""}`}>
      <div>
        Hub 주소 <code>{where.url}</code> <span className="muted small">— {ADDRESS_SOURCE[where.source]}</span>
        {!editing && (
          <button className="link small" onClick={() => setEditing(true)}>
            바꾸기
          </button>
        )}
      </div>
      {where.listens_locally_only ? (
        <div className="small">
          이 Hub는 이 PC 안에서만 접속을 받도록 실행되어 있습니다(--host 127.0.0.1). 다른 서버를 붙이려면 Hub를 --host 0.0.0.0으로 다시
          실행하세요.
        </div>
      ) : (
        <div className="muted small">
          추가할 서버가 이 주소로 Hub에 닿아야 합니다. 닿지 않으면 그 서버에서 보이는 주소(사내 DNS 이름, VPN 주소 등)로 바꾸세요.
        </div>
      )}
      {editing && (
        <div className="address-edit">
          <select value={picked} onChange={(e) => setPicked(e.target.value)} aria-label="Hub 주소">
            <option value={where.url}>{where.url} (지금)</option>
            {others.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
            <option value={TYPED}>직접 입력…</option>
          </select>
          {picked === TYPED && (
            <input value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="http://서버이름:8470" autoFocus />
          )}
          <div className="row-buttons">
            <button
              className="small primary"
              disabled={picked === TYPED ? !typed.trim() : picked === where.url && where.source === "saved"}
              onClick={() => void save(picked === TYPED ? typed : picked)}
            >
              이 주소로 다시 만들기
            </button>
            {where.source === "saved" && (
              <button className="small" onClick={() => void save(null)}>
                자동으로
              </button>
            )}
            <button className="small" onClick={() => setEditing(false)}>
              취소
            </button>
          </div>
          <div className="muted small">고른 주소는 저장되어 다음 서버 추가에도 쓰입니다.</div>
        </div>
      )}
      {error && <div className="error">{error}</div>}
    </div>
  );
}

/** For a node from before self-update: the one-time update command (the registration stays). */
function UpdateNode({ node, onClose }: { node: BoardNode; onClose: () => void }) {
  const [info, setInfo] = useState<{ version: string; commands: { linux: string; windows: string } } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api<{ version: string; commands: { linux: string; windows: string } }>("/node-update-commands")
      .then(setInfo)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);
  return (
    <Modal title={`${node.name} 업데이트`} onClose={onClose}>
      <p>
        이 서버의 프로그램({node.agent_version})은 스스로 업데이트하는 기능이 생기기 전 버전입니다. 그 서버에서 아래 명령을 <strong>한 번만</strong>{" "}
        실행하세요. 등록은 그대로라 같은 서버로 이어지고, 다음부터는 Hub를 올리면 서버가 스스로 따라 올라갑니다.
      </p>
      {error && <div className="error">{error}</div>}
      {info && (
        <>
          <CopyBlock label="Ubuntu / Linux" text={info.commands.linux} />
          <CopyBlock label="Windows (관리자 PowerShell)" text={info.commands.windows} />
          <p className="muted small">설치 명령(서버 추가)을 다시 실행해도 됩니다. 이미 등록된 서버는 새로 등록하지 않고 업데이트만 합니다({info.version}부터).</p>
        </>
      )}
      <div className="modal-actions">
        <button onClick={onClose}>닫기</button>
      </div>
    </Modal>
  );
}

interface Deleted {
  removed_on_server: boolean;
  reason: string;
  commands: { linux: string; linux_user: string; windows: string };
}

/** What deleting a node may leave on the server (the program, its settings and service always go). */
const KEEPABLE: Kind[] = ["images", "envs", "containers", "models", "templates", "template_data", "runs", "uv"];

/** What removing a kind frees: for Docker images only those BADAMOA pulled (the others are only forgotten). */
function freed(entry: StorageKind | undefined): number {
  if (!entry) return 0;
  if (entry.kind === "containers") return (entry.items ?? []).filter((i) => i.pulled).reduce((s, i) => s + i.bytes, 0);
  return entry.bytes ?? 0;
}

/** Deleting a node: what it means, whether BADAMOA leaves the server too (and what of it), and the command when it could not. */
function DeleteNode({ node, onBack, onDone }: { node: BoardNode; onBack: () => void; onDone: () => void }) {
  const [cleanup, setCleanup] = useState(true);
  const [keep, setKeep] = useState<Kind[]>([]); // kinds left on the server
  const [storage, setStorage] = useState<StorageInfo | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [left, setLeft] = useState<Deleted | null>(null); // deleted, but BADAMOA is still on the server
  const online = node.connected;

  useEffect(() => {
    if (!online) return;
    api<StorageInfo>(`/nodes/${node.id}/storage`)
      .then(setStorage)
      .catch(() => setStorage(null));
  }, [node.id, online]);

  const measured = !!storage?.measured_at;
  const entryOf = (kind: Kind) => storage?.kinds.find((k) => k.kind === kind);
  const shown = measured ? KEEPABLE.filter((k) => freed(entryOf(k)) > 0) : KEEPABLE;
  const total = shown.filter((k) => !keep.includes(k)).reduce((s, k) => s + freed(entryOf(k)), 0);

  const remove = async () => {
    setBusy(true);
    try {
      setError(null);
      const kept = cleanup ? keep.map((k) => `&keep=${k}`).join("") : "";
      const done = await api<Deleted>(`/nodes/${node.id}?cleanup=${cleanup}${kept}`, { method: "DELETE" });
      if (cleanup && !done.removed_on_server) setLeft(done);
      else onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  if (left) {
    return (
      <Modal title={`${node.name} 삭제됨`} onClose={onDone}>
        <p>Hub에서 서버를 지웠습니다. {left.reason} 그 서버에서 아래 명령을 실행하면 MOA가 지워집니다(데이터 폴더는 그대로).</p>
        <CopyBlock label="Ubuntu / Linux" text={left.commands.linux} />
        <CopyBlock label="Ubuntu / Linux — sudo 없이 설치한 서버 (그 계정으로)" text={left.commands.linux_user} />
        <CopyBlock label="Windows (관리자 PowerShell)" text={left.commands.windows} />
        <p className="muted small">그냥 두어도 해는 없습니다. 지워진 서버는 5분에 한 번만 Hub를 확인하고 작업을 받지 않습니다.</p>
        <div className="modal-actions">
          <button onClick={onDone}>닫기</button>
        </div>
      </Modal>
    );
  }
  return (
    <Modal title={`${node.name} 삭제`} onClose={onBack}>
      <ul className="consequences">
        <li>Hub의 서버 목록에서 사라지고 이 서버로 작업을 보내지 않습니다.</li>
        <li>이 서버에서 실행 중인 작업은 실패로 끝납니다.</li>
        <li>이 서버의 이미지로 등록한 데이터셋은 학습 · 내려받기를 할 수 없게 됩니다(등록 기록은 남음).</li>
      </ul>
      <label className="check">
        <input type="checkbox" checked={cleanup} onChange={(e) => setCleanup(e.target.checked)} />
        서버에서도 MOA 지우기 <span className="muted small">— 서비스 등록 · 프로그램 · 설정. 데이터 폴더와 영상에서 뽑은 이미지는 그대로</span>
      </label>
      {cleanup && online && (
        <div className="remove-pick">
          <p className="muted small">
            MOA가 이 서버에 둔 것 중 함께 지울 것을 고르세요. 체크를 풀면 그 서버에 남깁니다.
            {measured ? ` (${timeAgo(storage!.measured_at!)}에 잰 크기)` : " 크기는 아직 재지 않았습니다."}
          </p>
          {shown.length === 0 && <p className="muted small">프로그램 · 설정 말고는 지울 것이 없습니다.</p>}
          {shown.map((kind) => (
            <label key={kind} className="check">
              <input
                type="checkbox"
                checked={!keep.includes(kind)}
                onChange={(e) => setKeep(e.target.checked ? keep.filter((k) => k !== kind) : [...keep, kind])}
              />
              {KIND[kind].name}{" "}
              <span className="muted small">
                {measured ? bytesLabel(freed(entryOf(kind))) : ""}
                {kind === "containers" ? " · MOA가 받은 이미지만 지움" : ""}
              </span>
            </label>
          ))}
          {measured && shown.length > 0 && <p className="small">지울 크기: {bytesLabel(total)}</p>}
        </div>
      )}
      {cleanup && !online && (
        <p className="muted small">
          서버가 꺼져 있어 지금은 정리할 수 없습니다. 삭제한 뒤 그 서버에서 실행할 명령을 알려 드립니다(그 명령은 골라 남기지
          않고 모두 지웁니다).
        </p>
      )}
      <p className="muted small">잠시 쉬게 하려는 것이면 삭제 대신 비활성화하세요.</p>
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        <button onClick={onBack} disabled={busy}>
          취소
        </button>
        <button className="danger" onClick={() => void remove()} disabled={busy}>
          {busy ? "지우는 중…" : "삭제"}
        </button>
      </div>
    </Modal>
  );
}

function EditNode({ node, onClose }: { node: BoardNode; onClose: () => void }) {
  const [name, setName] = useState(node.name);
  const [roles, setRoles] = useState(node.roles);
  const [enabled, setEnabled] = useState(node.enabled);
  const [kept, setKept] = useState<number[]>(node.gpus.filter((g) => g.reserved).map((g) => g.index));
  const [cacheDir, setCacheDir] = useState(node.cache_dir ?? "");
  const [workDir, setWorkDir] = useState(node.work_dir ?? "");
  const [dataDir, setDataDir] = useState(node.data_dir ?? "");
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const run = async (action: () => Promise<unknown>) => {
    try {
      await action();
      onClose();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    deleting ? (
      <DeleteNode node={node} onBack={() => setDeleting(false)} onDone={onClose} />
    ) : (
    <Modal title={`${node.name} 설정`} onClose={onClose}>
      <label>
        이름
        <input value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <div className="field-label">역할</div>
      <RolePicker roles={roles} onChange={setRoles} />
      <div className="checks">
        <label>
          <input type="checkbox" checked={!enabled} onChange={(e) => setEnabled(!e.target.checked)} />
          비활성화 <span className="muted small">— 새 작업을 보내지 않습니다. 실행 중인 작업은 끝까지 갑니다</span>
        </label>
      </div>
      {node.gpus.length > 0 && (
        <>
          <div className="field-label">사람 전용 GPU</div>
          <p className="muted small">고른 GPU에는 MOA가 작업을 보내지 않습니다. 사람이 직접 쓰는 자리로 남겨 둘 때 씁니다.</p>
          <div className="checks">
            {node.gpus.map((g) => (
              <label key={g.index}>
                <input
                  type="checkbox"
                  checked={kept.includes(g.index)}
                  onChange={(e) => setKept(e.target.checked ? [...kept, g.index] : kept.filter((i) => i !== g.index))}
                />
                GPU {g.index} · {g.name ?? ""}
              </label>
            ))}
          </div>
        </>
      )}
      <CachePlace node={node} value={cacheDir} onChange={setCacheDir} />
      <WorkPlace node={node} value={workDir} onChange={setWorkDir} />
      <DataPlace node={node} value={dataDir} onChange={setDataDir} />
      {node.is_local && <p className="muted small">Hub가 있는 이 PC의 서버는 삭제할 수 없습니다. 쓰지 않으려면 비활성화하세요.</p>}
      {error && <div className="error">{error}</div>}
      <div className="modal-actions">
        {!node.is_local && (
          <button className="danger" onClick={() => setDeleting(true)}>
            서버 삭제
          </button>
        )}
        <span className="spacer" />
        <button onClick={onClose}>취소</button>
        <button
          className="primary"
          disabled={roles.length === 0}
          onClick={() =>
            run(() =>
              api(`/nodes/${node.id}`, {
                method: "PATCH",
                body: {
                  ...{ name, roles, enabled, reserved_gpus: kept, cache_dir: cacheDir.trim(), work_dir: workDir.trim() },
                  data_dir: dataDir.trim(),
                },
              }),
            )
          }
        >
          저장
        </button>
      </div>
    </Modal>
    )
  );
}
