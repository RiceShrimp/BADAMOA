"""MCP server (``/mcp``, Streamable HTTP).

The Hub *is* the MCP server: the built-in agent runtime and external agents
(Claude Code, …) are all clients of this one surface, and every tool goes
through the same ``services`` layer and RBAC as the REST API.

Auth: ``Authorization: Bearer <API token>``. An ASGI guard rejects anonymous
requests; each tool re-authenticates from the request headers so calls are
attributed to the right user.
"""

from __future__ import annotations

import functools
import json
import time
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from badamoa.core.protocol import TERMINAL_STATUSES

from . import (
    autolabel,
    came_in,
    catalog,
    checks,
    division,
    drafts,
    findings,
    fit,
    gpus,
    infer,
    labeling,
    lineage,
    mixes,
    module_put,
    node_data,
    origins,
    pipelines,
    presets,
    qa,
    registry,
    resources,
    review,
    services,
    sweeps,
    tidy,
    training,
    versions,
)
from .deps import Hub
from .install import join_commands
from .models import User

INSTRUCTIONS = """\
BADAMOA는 설치형 비전 MLOps 플랫폼입니다. 이 MCP로 Hub에 연결된 서버(학습 · 저장 · 추론)를
조회하고 작업(Job)을 실행·추적할 수 있습니다.

- 먼저 list_nodes로 온라인 서버를 확인하세요.
- run_job은 작업을 큐에 넣고 즉시 반환합니다. wait_for_job으로 완료를 기다린 뒤 get_job_logs로 로그를 봅니다.
- 실패한 작업은 get_job의 error와 로그 끝부분을 함께 확인하세요.
- 학습: list_projects → list_datasets로 릴리스를 고르고 start_training으로 시작합니다.
  어떤 모델로 학습할지는 list_model_templates의 템플릿 이름과 설정 항목에서 고릅니다. 반환된 job_id를
  wait_for_job으로 기다린 뒤 get_training_run(지표 이력)과 list_models(등록된 모델)로 결과를 봅니다.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)


def _looked(view: dict[str, Any], confidence: float) -> dict[str, Any]:
    """A look as an agent reads it: class names instead of numbers, the sure ones only."""
    model = view["models"][0]
    session = model["session"] or {}
    names, tasks = model["classes"], {t["input"]: t for t in view["tasks"]}

    def name(number: int) -> str:
        return names[number] if 0 <= number < len(names) else f"#{number}"

    images = []
    for item in view["inputs"]:
        task = tasks.get(item["key"]) or {}
        found = task.get("result") or {}
        one: dict[str, Any] = {"item_id": item["spec"].get("id"), "file_name": item["name"], "state": task.get("state")}
        if task.get("error"):
            one["error"] = task["error"]
        if "top" in found:
            one["top"] = [{"class": name(c), "confidence": p} for c, p in found["top"]]
        elif "labels" in found:
            one["predictions"] = [
                {"class": name(b[0]), "confidence": s, "box": b[1:5]}
                for b, s in zip(found["labels"], found["scores"], strict=False)
                if (1 if s is None else s) >= confidence
            ]
        if item.get("truth"):
            one["labels"] = len(item["truth"]["labels"])
        images.append(one)
    return {
        "look_id": view["id"],
        "finished": not view["active"],
        "model": f"{model['name']} v{model['version']}",
        "server": (session.get("node") or {}).get("name"),
        "device": session.get("device"),
        "waiting": session.get("wait_reason") or session.get("note") or "",
        "images": images,
    }


class BearerGuard:
    """Reject requests without a valid user token before they reach the MCP transport."""

    def __init__(self, app: ASGIApp, hub: Hub) -> None:
        self.app = app
        self.hub = hub

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            if _user_from_header(self.hub, headers.get("authorization")) is None:
                response = JSONResponse(
                    {"error": "unauthorized", "detail": "Authorization: Bearer <BADAMOA API token> 헤더가 필요합니다."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _user_from_header(hub: Hub, header: str | None) -> User | None:
    scheme, _, token = (header or "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    with hub.db.session() as db:
        user = services.authenticate(db, token.strip())
        if user is not None:
            db.expunge(user)
        return user


def build_mcp(hub: Hub) -> tuple[MCPServer, ASGIApp]:
    mcp = MCPServer(
        name="badamoa",
        title="BADAMOA",
        instructions=INSTRUCTIONS,
        version=services.HUB_VERSION,
        log_level="WARNING",
    )

    def user_of(ctx: Context) -> User:
        headers = ctx.headers or {}
        user = _user_from_header(hub, headers.get("authorization"))
        if user is None:
            raise ToolError("인증되지 않은 요청입니다.")
        return user

    def guarded(fn):
        """Surface ServiceError to the model as an anticipated tool failure (its message is shown)."""

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except services.ServiceError as e:
                raise ToolError(e.message) from e

        return wrapper

    # ---- tools: nodes --------------------------------------------------------

    @mcp.tool(title="서버 목록", annotations=READ_ONLY)
    @guarded
    def list_nodes(ctx: Context) -> list[dict[str, Any]]:
        """Hub에 연결된 모든 서버와 상태(online/offline), OS, 역할, GPU, 현재 사용률을 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return services.list_nodes(db, hub.settings)

    @mcp.tool(title="서버 상세", annotations=READ_ONLY)
    @guarded
    def get_node(node_id: str, ctx: Context) -> dict[str, Any]:
        """서버 하나의 상세 정보(하드웨어, 드라이버, 최근 지표)를 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return services.node_view(db, hub.settings, services.get_node(db, node_id))

    @mcp.tool(title="GPU 자리표", annotations=READ_ONLY)
    @guarded
    def get_gpu_board(ctx: Context) -> dict[str, Any]:
        """모든 서버의 GPU를 한 번에: GPU마다 state(free · job · busy · reserved · offline,
        비활성화해 새 작업을 받지 않는 서버의 빈 GPU는 resting)와 주인
        (BADAMOA 실행의 이름 · epoch · 남은 초 eta_s / 사람의 사용자 · 프로그램), 메모리 · 사용률.
        대기 중인 작업과 그 이유, 가장 먼저 끝날 학습(next_free)도 함께. "지금 어디서 돌릴 수 있나"를 볼 때 씁니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return gpus.board(db, hub.settings)

    @mcp.tool(title="서버 자원 이력", annotations=READ_ONLY)
    @guarded
    def get_node_metrics(node_id: str, ctx: Context, range: str = "1h") -> dict[str, Any]:
        """서버의 자원 사용 이력을 요약합니다(시리즈별 평균·최대·최근값).

        range: 1h | 6h | 24h | 7d | 30d. 시리즈 예: cpu, mem, gpu0_util, gpu0_mem, gpu0_temp, power,
        disk_pct:<마운트>. 디스크 증가 추세와 가득 차는 예상 시점도 함께 반환합니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            node = services.get_node(db, node_id)
            try:
                data = resources.summarize(db, node_id, range)
            except ValueError as e:
                raise ToolError(str(e)) from e
            data["disk_forecast"] = resources.disk_forecast(db, node)
            return data

    @mcp.tool(title="서버 추가 명령 생성", annotations=WRITE)
    @guarded
    def create_node_join_command(
        ctx: Context, roles: list[str] | None = None, ttl_minutes: int = 60, name: str = ""
    ) -> dict[str, Any]:
        """원격 머신을 서버로 추가하는 1회용 설치 명령(Linux/Windows)을 만듭니다. 관리자 전용.

        roles: compute(학습용) | autolabel(오토라벨용) | inference(추론용) | storage(데이터 서버용) 중 선택 (기본: 전부).
        반환된 명령을 원격 머신의 터미널에서 실행하면 서버가 Hub에 등록되고, 재부팅 뒤에도 자동으로 켜집니다.
        commands.linux_user: sudo 권한이 없는 Linux 계정용(그 계정의 홈에 설치, 그 계정의 crontab으로 부팅 시 실행).
        name: 붙었을 때의 서버 이름 (비우면 그 서버의 hostname). 나중에 화면의 서버 설정에서 바꿀 수 있습니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            token, row = services.create_join_token(db, user, roles, ttl_minutes, name)
            services.audit(db, user.id, "mcp", "node.join_token", row.id, roles=row.roles, name=row.name)
            hub_url = (hub.settings.public_url or _origin(ctx) or "").rstrip("/")
            return {
                "roles": row.roles,
                "name": row.name,
                "expires_at": row.expires_at.isoformat() + "Z",
                "commands": join_commands(hub_url, token),
            }

    # ---- tools: jobs ---------------------------------------------------------

    @mcp.tool(title="작업 유형 목록", annotations=READ_ONLY)
    @guarded
    def list_job_types(ctx: Context) -> list[dict[str, Any]]:
        """실행할 수 있는 작업 유형과 각 유형의 파라미터 스키마를 반환합니다."""
        user_of(ctx)
        return services.list_job_types()

    @mcp.tool(title="작업 실행", annotations=WRITE)
    @guarded
    def run_job(
        type: str,
        ctx: Context,
        params: dict[str, Any] | None = None,
        node_id: str | None = None,
        gpus: int | None = None,
        min_vram_mb: int = 0,
    ) -> dict[str, Any]:
        """작업을 큐에 넣습니다. node_id를 생략하면 조건에 맞는 아무 온라인 서버가 실행합니다.

        gpus: 필요한 GPU 수(생략하면 작업 유형의 기본값). 다른 사람이 쓰고 있는 GPU에는 배정되지 않으며,
        빈 GPU가 없으면 대기합니다. 이때 반환값의 wait_reason에 이유가 나옵니다.
        즉시 반환하므로 wait_for_job으로 완료를 기다리세요.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            job = services.create_job(db, user, type, params, node_id, via="mcp", gpus=gpus, min_vram_mb=min_vram_mb)
            return services.job_view(db, hub.settings, job)

    @mcp.tool(title="작업 조회", annotations=READ_ONLY)
    @guarded
    def get_job(job_id: str, ctx: Context) -> dict[str, Any]:
        """작업의 상태, 실행 서버, 결과 또는 오류를 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return services.job_views(db, hub.settings, [services.get_job(db, job_id)])[0]

    @mcp.tool(title="작업 완료 대기", annotations=READ_ONLY)
    @guarded
    def wait_for_job(job_id: str, ctx: Context, timeout_seconds: int = 30) -> dict[str, Any]:
        """작업이 끝날 때까지(최대 timeout_seconds, 상한 120초) 기다린 뒤 상태를 반환합니다.

        시간 안에 끝나지 않으면 현재 상태(running 등)를 그대로 반환하니 다시 호출하세요.
        """
        user_of(ctx)
        deadline = time.monotonic() + max(0, min(timeout_seconds, 120))
        while True:
            with hub.db.session() as db:
                job = services.get_job(db, job_id)
                data = services.job_view(db, hub.settings, job)
            if data["status"] in TERMINAL_STATUSES or time.monotonic() >= deadline:
                return data
            time.sleep(0.5)

    @mcp.tool(title="작업 목록", annotations=READ_ONLY)
    @guarded
    def list_jobs(
        ctx: Context, status: str | None = None, node_id: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """최근 작업 목록. status(queued|running|succeeded|failed|canceled)와 node_id로 거를 수 있습니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return services.job_views(db, hub.settings, services.list_jobs(db, status, node_id, limit))

    @mcp.tool(title="작업 로그", annotations=READ_ONLY)
    @guarded
    def get_job_logs(job_id: str, ctx: Context, tail: int = 200) -> str:
        """작업 로그의 마지막 tail줄(상한 2000)을 텍스트로 반환합니다."""
        user_of(ctx)
        tail = max(1, min(tail, 2000))
        with hub.db.session() as db:
            job = services.get_job(db, job_id)
            lines = services.get_logs(db, job_id, after=max(0, job.log_count - tail), limit=tail)
        return "\n".join(f"[{line['stream']}] {line['text']}" for line in lines) or "(로그 없음)"

    @mcp.tool(title="작업 취소", annotations=DESTRUCTIVE)
    @guarded
    def cancel_job(job_id: str, ctx: Context) -> dict[str, Any]:
        """대기 중이거나 실행 중인 작업을 취소합니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            job = services.cancel_job(db, user, job_id, via="mcp")
            return services.job_view(db, hub.settings, job)

    # ---- tools: datasets -----------------------------------------------------

    @mcp.tool(title="프로젝트 목록", annotations=READ_ONLY)
    @guarded
    def list_projects(ctx: Context) -> list[dict[str, Any]]:
        """프로젝트 목록과 각 프로젝트의 릴리스 수·항목 수를 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.list_projects(db)

    @mcp.tool(title="데이터셋 목록", annotations=READ_ONLY)
    @guarded
    def list_datasets(project_id: str, ctx: Context) -> list[dict[str, Any]]:
        """프로젝트의 데이터셋 계열과 각 계열의 릴리스(버전, 항목 수, 라벨 공간)를 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.tree(db, project_id)

    @mcp.tool(title="릴리스 조회", annotations=READ_ONLY)
    @guarded
    def get_release(release_id: str, ctx: Context) -> dict[str, Any]:
        """릴리스의 통계(항목 수, split, 라벨 상태, 클래스별 박스 수), 라벨 공간, base 릴리스, 지문(digest)을 반환합니다.

        release_id 자리에 id 대신 지문의 앞부분(7자 이상, 커밋 해시처럼)이나 "데이터셋@버전"(예: "street@v3")을 줘도 됩니다.
        same_as: 내용이 똑같은(지문이 같은) 같은 프로젝트의 다른 버전.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.release_view(db, catalog.find_release(db, release_id).id)

    @mcp.tool(title="버전이 있는 서버", annotations=READ_ONLY)
    @guarded
    def list_version_copies(release_id: str, ctx: Context) -> dict[str, Any]:
        """버전의 이미지가 있는 서버: 등록한 곳(origin)과, 학습하려고 받아 둔 서버들(copies).

        copies마다 크기 · 받은 때 · 그 서버에서 한 학습 수(runs) · 마지막으로 쓴 때 · 지금 쓰는 작업(in_use) ·
        상태(kept · remove · held · removing)와 지울 수 있는지(removable, 아니면 why_not).
        release_id는 지문이나 "데이터셋@버전"도 됩니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return node_data.release_copies(db, hub.settings, catalog.find_release(db, release_id))

    @mcp.tool(title="받아 둔 버전 지우기", annotations=DESTRUCTIVE)
    @guarded
    def remove_version_copy(release_id: str, node_id: str, ctx: Context) -> dict[str, Any]:
        """서버가 학습하려고 받아 둔 버전의 사본을 지웁니다. 원본(등록한 폴더)은 건드리지 않고,
        그 서버의 다른 버전과 함께 쓰는 이미지는 남깁니다. 그 서버에서 이 버전을 쓰는 작업이 있으면 거부됩니다.
        다시 학습하면 다시 받습니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            release = catalog.find_release(db, release_id)
            node_data.remove_copy(db, user, release.id, node_id, via="mcp")
            db.flush()
            return node_data.release_copies(db, hub.settings, release)

    @mcp.tool(title="서버에 받아 둔 버전", annotations=READ_ONLY)
    @guarded
    def list_node_copies(node_id: str, ctx: Context) -> dict[str, Any]:
        """서버가 다른 서버에서 받아 둔 버전들과 마지막 확인 결과(check: unknown = Hub 기록에 없는 파일)."""
        user_of(ctx)
        with hub.db.session() as db:
            return node_data.node_copies(db, hub.settings, services.get_node(db, node_id))

    @mcp.tool(title="받아 둔 이미지 맞춰 보기", annotations=WRITE)
    @guarded
    def check_node_copies(node_id: str, ctx: Context, clean: bool = False) -> dict[str, Any]:
        """서버가 받아 둔 이미지를 Hub의 기록과 맞춰 봅니다(버전마다 실제로 있는 수). clean=True면
        남길 버전 어느 것도 쓰지 않는 파일을 지웁니다. 작업을 반환하므로 wait_for_job 뒤 list_node_copies로 확인하세요."""
        user = user_of(ctx)
        with hub.db.session() as db:
            job = node_data.check_node(db, user, node_id, clean=clean, via="mcp")
            db.flush()
            return services.job_view(db, hub.settings, job)

    @mcp.tool(title="릴리스 비교", annotations=READ_ONLY)
    @guarded
    def compare_releases(release_id: str, other_release_id: str, ctx: Context) -> dict[str, Any]:
        """other_release_id에서 release_id로 가면서 바뀐 것: 추가·제거된 항목, 라벨이 바뀐 항목, 클래스별 박스 수 증감,
        changes(더하고 지우고 옮기고 클래스를 바꾼 라벨 수). 어느 이미지인지는 list_release_items의 versus로 봅니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.compare(db, release_id, other_release_id)

    @mcp.tool(title="릴리스 만들기", annotations=WRITE)
    @guarded
    def create_release(
        sources: list[str],
        version: str,
        ctx: Context,
        dataset: str = "",
        note: str = "",
        filter: dict[str, Any] | None = None,
        exclude: bool = False,
        split: dict[str, float] | None = None,
        group_by: str | None = None,
        classes: dict[str, str] | None = None,
        dry_run: bool = False,
        divide: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """기존 릴리스의 항목으로 새 릴리스를 만듭니다. 이미지는 옮기지 않습니다. 화면에서는 릴리스를 "버전"이라고 부릅니다.

        sources: 담을 릴리스 id들(여러 개면 합침, 같은 항목은 앞의 것의 split · 라벨). 클래스 목록이 같아야 합니다.
        dataset: 비우면 첫 릴리스의 데이터셋에 새 버전으로. filter: {"split", "state", "class_id", "site", "camera",
        "q"} 중 일부 — 맞는 항목만(exclude=true면 맞는 항목을 뺀 나머지). split: {"train": 80, "val": 10, "test": 10}처럼
        주면 그 비율로 다시 나눔. group_by: "camera" · "site" · "folder"면 같은 카메라 · 사이트 · 폴더는 같은 split으로,
        ""이면 이미지마다. 비우면 영상에서 뽑은 이미지는 영상째로("camera"), 나머지는 이미지마다. 묶음을 직접 고르거나
        이미 나뉜 이미지는 두고 나머지만 나누려면 divide를 씁니다(look_at_division 참고).
        classes: {"원래 클래스 번호": "새 이름"} — 이름 바꾸기, 같은 새 이름이면 합치기, ""이면 빼기(분류는 그 클래스의
        이미지를 뺌). 라벨은 새 개정으로 기록되고 원래 릴리스는 그대로입니다. dry_run=true면 만들지 않고 split별 항목 수와
        클래스 수만 반환합니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            return catalog.new_release(
                db,
                user,
                sources=sources,
                version=version,
                dataset=dataset,
                note=note,
                match=filter,
                exclude=exclude,
                split=split,
                group_by=group_by,
                divide=divide,
                classes=classes,
                dry_run=dry_run,
                via="mcp",
            )

    @mcp.tool(title="학습 데이터 고르기", annotations=WRITE)
    @guarded
    def mix_datasets(
        ctx: Context,
        project_id: str = "",
        recipe: dict[str, Any] | None = None,
        dataset: str = "",
        again: str = "",
        version: str = "",
        note: str = "",
        edits: str = "keep",
        overlaps: str = "here",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """여러 데이터셋에서 정한 만큼 골라 학습할 새 릴리스 하나를 만듭니다. 규칙은 릴리스에 남습니다(get_release의 recipe).

        다시 만들 때(원래 데이터셋의 라벨을 고쳐 새 버전이 생긴 뒤): again에 규칙으로 만든 릴리스 id를 넣으면 같은 규칙을
        원래 데이터셋의 지금 최신 버전에 적용합니다. version을 비우면 다음 번호입니다. project_id · recipe · dataset은 쓰지
        않습니다.
        처음 만들 때: recipe = {"seed": 0, "sources": [{"dataset": 데이터셋 id, "release": ""(최신) 또는 릴리스 id,
        "pick": "random", "limits": {"train": {"images": 최대 장수 또는 "share": 비율(0.3은 30%), "per_group": 묶음마다
        최대}, "val": {...}}, "background": train의 배경 비율 최대(0~1), "filter": {"camera": [...], "site": [...],
        "label_source": [...], "class_id", "state", "q"}, "takes": {"train": "train", "val": "val"}}]}.
        pick은 뽑는 방법입니다: "random"(무작위) 또는 고르게 나눌 묶음 "camera"(카메라 · 영상) | "site" | "folder" |
        "label_source". 비우면 예전 규칙처럼 카메라마다 고르게 뽑으니, 무작위면 "random"을 적으세요. per_group은 묶음으로
        뽑을 때만 씁니다(카메라는 per_camera도 됨). share는 비율로 남아, 늘어난 데이터셋에서 다시 만들어도 같은 비율입니다.
        한도를 비우면 모두입니다. 있는 것보다 많이 적으면 있는 만큼만 뽑고 결과의 notes로 알립니다.
        같은 seed와 같은 릴리스면 늘 같은 이미지입니다. takes를 비우면 train · val은 그대로, test는 넣지 않습니다. 고른
        데이터셋 어디서든 val · test인 이미지는 train에 넣지 않습니다. dataset은 담을 데이터셋의 이름입니다(고른 데이터셋과
        달라야 함). dry_run=true면 만들지 않고 데이터셋마다 몇 장을 고르는지, 앞 버전과 무엇이 다른지, 알아 둘 것(notes)만
        반환합니다. 먼저 dry_run으로 보여 주고 만드세요.
        고른 데이터셋의 버전에서 사람이 라벨을 고쳤으면 결과의 edits에 몇 장인지와 어떻게 되는지(words)가 있습니다.
        꼭 사용자에게 알리세요. edits: "keep"(기본: 새 버전에만 쓰고 원래 데이터셋은 그대로) |
        "sources"(원래 데이터셋의 작업 중에도 넣음) | "drop"(쓰지 않음). overlaps(원래 데이터셋에서도 그 뒤에 바뀐 이미지):
        "here"(기본: 새 버전에만 고친 라벨, 원래 것은 그대로) | "sources"(원래 데이터셋의 라벨) |
        "put"(고친 라벨을 둘 다에). 기본이 아닌 것은 사용자가 정했을 때만 쓰세요.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            if again:
                return mixes.again(
                    db, user, again, version=version, note=note, edits=edits, overlaps=overlaps, dry_run=dry_run, via="mcp"
                )
            return mixes.make(
                db, user, project_id, recipe or {}, dataset=dataset, version=version, note=note, edits=edits,
                overlaps=overlaps, dry_run=dry_run, via="mcp",
            )  # fmt: skip

    @mcp.tool(title="원본에서 라벨 가져오기", annotations=WRITE)
    @guarded
    def take_origin_labels(
        ctx: Context,
        release_id: str,
        overlaps: str = "here",
        origins_of: list[str] | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """여러 원본 데이터셋으로 만든 데이터셋에, 그 뒤 원본에서 바뀐 라벨(추가 · 삭제 · 고침)을 가져옵니다. 한 방향입니다:
        이 데이터셋에서 고친 라벨은 원본에 넣지 않고, 덮어쓰지도 않습니다. 가져온 라벨은 이 데이터셋의 작업 중에 들어가며,
        confirm_draft로 확정해야 버전이 됩니다. 원본에서 확정한 버전의 라벨만 가져옵니다.

        dry_run=true(기본)면 가져오지 않고 알려만 줍니다. 먼저 이것을 사용자에게 보여 주세요: images(가져올 이미지),
        overlap(원본에서도 이 데이터셋에서도 고친 이미지), own(이 데이터셋에서 고친 이미지), origins(원본마다의 수),
        waiting(원본의 작업 중이라 아직 못 가져오는 것), blocked(지금 못 넣는 이유).
        overlaps: "here"(기본: 겹친 이미지는 이 데이터셋의 라벨을 지킴) | "sources"(원본의 라벨로). "sources"는
        사용자가 정했을 때만 쓰세요.
        origins_of: 원본이 정해지지 않은 데이터셋(규칙 없이 만든 것)의 원본 데이터셋 id 목록. 사용자가 알려 준 것만
        적으세요.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            if origins_of is not None:
                release = catalog.get_release(db, release_id)
                origins.name(db, user, release.dataset_id, origins_of, via="mcp")
            if dry_run:
                return origins.view(db, release_id)
            return origins.take(db, user, release_id, overlaps, via="mcp")

    @mcp.tool(title="데이터셋 가져오기", annotations=WRITE)
    @guarded
    def import_dataset(
        project_id: str,
        node_id: str,
        path: str,
        dataset: str,
        version: str,
        ctx: Context,
        format: str = "auto",
        note: str = "",
        task: str = "",
        unlabelled: str = "auto",
        classes: list[str] | None = None,
        video: dict[str, Any] | None = None,
        skip_info: bool = False,
    ) -> dict[str, Any]:
        """서버에 있는 YOLO/COCO 형식 폴더를 복사 없이 새 릴리스로 등록합니다. 영상 폴더는 이미지를 뽑아 등록합니다.

        node_id는 데이터가 있는 서버, path는 그 서버에서의 폴더 경로입니다. format: auto | yolo | coco | imagefolder |
        video. auto는 이미지 없이 영상만 있는 폴더를 video로 봅니다.
        video: 영상에서 뽑는 방법 {"every": 몇 초마다(기본 2), "skip_same": 직전과 거의 같으면 건너뜀(기본 true),
        "max_frames": 영상 하나에서 최대 몇 장(기본 200, 0 = 제한 없음), "start" · "end": 시각(초 또는 "1:30")}.
        뽑은 이미지는 "아직 라벨 안 함"입니다. 같은 폴더를 같은 설정으로 다시 가져오면 새 영상의 이미지만 더해지고 라벨은
        이어집니다.
        task: 데이터셋의 태스크 — Det · Seg · Kpt · Cls 또는 팀이 정한 이름(예: OCR). 비우면 폴더를 보고 정합니다.
        이미 있는 데이터셋의 새 버전이면 그 데이터셋의 태스크를 따릅니다.
        unlabelled: 라벨 파일이 없는 이미지 — "background"(배경), "unlabelled"(아직 라벨 안 함), "auto"(폴더에 라벨
        파일이 하나도 없으면 아직 안 함, 아니면 배경). classes: 클래스 이름이 없는 폴더(라벨할 이미지)에 쓸 클래스 목록.
        폴더 맨 위에 hidden.json이 있으면 가릴 곳으로 넣습니다: {"images": {"images/train/a.jpg": [{"class": "car" 또는 null,
        "box": [cx, cy, w, h](0~1)}]}}. 넣은 수와 넣지 못한 것은 작업의 result.hidden에 있습니다.
        image_info.csv가 있으면 이미지마다의 카메라 · 사이트 · 찍은 때 · 라벨 출처도 넣습니다(result.info).
        그 파일이 잘못되어 가져오기가 멈추는데 폴더를 고칠 수 없으면 skip_info=true로 빼고 가져옵니다.
        작업을 반환하므로 wait_for_job으로 완료를 기다린 뒤 result.release_id를 get_release로 확인하세요.
        result.came_in에 어떻게 들어왔는지가 있습니다: states(라벨 있음 · 배경 · 아직 안 함), splits,
        no_label(라벨 파일이 없던 이미지가 무엇으로 들어갔는지),
        lines(읽지 못한 라벨, 목록에 없는 클래스 번호, 열 수 없는 이미지 … 와 파일 예).
        파일 전체는 list_import_notes로 봅니다. 라벨 파일이 없어 배경이 된 이미지가 사실은 라벨할 이미지면
        set_no_label_images를 쓰세요.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            job = catalog.start_import(
                db,
                user,
                project_id=project_id,
                node_id=node_id,
                path=path,
                dataset=dataset,
                version=version,
                fmt=format,
                note=note,
                task=task,
                unlabelled=unlabelled,
                classes=classes,
                video=video,
                skip_info=skip_info,
                via="mcp",
            )
            return services.job_view(db, hub.settings, job)

    @mcp.tool(title="가져오기에서 알릴 파일 목록", annotations=READ_ONLY)
    @guarded
    def list_import_notes(
        release_id: str, ctx: Context, kind: str = "", offset: int = 0, limit: int = 100
    ) -> dict[str, Any]:
        """가져온 버전에서 읽지 못했거나 알릴 것이 있는 파일을 페이지로 봅니다: {"total", "files": [{kind, file, detail}]}.

        kind(비우면 모두): unread(라벨 파일을 읽지 못함, 이미지는 "아직 안 함") | lines(일부 라벨만 읽음) |
        class(목록에 없는 클래스 번호) | broken(열 수 없는 이미지) | missing(라벨 목록에만 있는 이미지) | list(읽지 못한 라벨
        목록) | outside(클래스 폴더 밖의 이미지). limit은 500까지.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return came_in.listed(db, catalog.get_release(db, release_id), kind, offset, limit)

    @mcp.tool(title="라벨 파일이 없던 이미지를 라벨할 이미지로", annotations=WRITE)
    @guarded
    def set_no_label_images(release_id: str, ctx: Context, to: str = "unlabelled") -> dict[str, Any]:
        """가져온 폴더에 라벨 파일이 없어 배경이 된 이미지를 모두 "아직 안 함"(라벨할 이미지)으로 바꿉니다. to="background"면
        되돌립니다. 아무것도 쓰지 않은 버전이면 그 버전에서 바로 바꾸고(where: "here"), 학습 · 라벨링 등에 이미 쓰인 버전이면
        그 버전은 그대로 두고 데이터셋의 작업 중에 넣습니다(where: "draft", confirm_draft로 새 버전이 됨).
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            return came_in.turn(db, user, release_id, to, via="mcp")

    @mcp.tool(title="릴리스 이미지 목록", annotations=READ_ONLY)
    @guarded
    def list_release_items(
        release_id: str,
        ctx: Context,
        split: str | None = None,
        state: str = "",
        class_id: int | None = None,
        q: str = "",
        edited: bool = False,
        suspect: str = "",
        label_set: str = "",
        part: int | None = None,
        check: str = "",
        mistake: str = "",
        let_be: bool = False,
        offset: int = 0,
        limit: int = 50,
        hidden: str = "",
        versus: str = "",
        changed: str = "",
        conf: float | None = None,
        reclass_conf: float | None = None,
        missed_iou: float | None = None,
        box_iou: float | None = None,
        box_inside: bool = True,
        box_conf: float | None = None,
        class_iou: float | None = None,
        fit_levels: str = "",
        fit_apart: bool = False,
        others: str = "",
        least: str = "",
        only_run: bool = False,
    ) -> dict[str, Any]:
        """릴리스의 이미지와 라벨(박스는 [클래스, cx, cy, w, h] — 이미지 크기에 대한 비율)을 페이지로 반환합니다.

        state: labelled(라벨 있음) | background(배경) | unlabelled(아직 라벨 안 함). edited=true면 데이터셋의
        "작업 중"에서 고친 이미지만. suspect: 평가 id(list_release_checks) — 그 평가가 잰 이미지만, 모델 예측과 라벨이
        어긋난 것(놓친 라벨 + 라벨에 없는 예측)이 많은 순서로, 이미지마다 check {found, missed, extra}. 이미지 하나의 전체
        라벨과 고칠 수 있는지는 get_release_item으로 봅니다. check(또는 suspect + mistake)로 볼 때 "문제 없음"으로 둔
        이미지는 빠지고, let_be=true면 그것만 나옵니다. hidden: yes면 가릴 곳(학습에서 회색으로 칠할 자리)이 있는 이미지만,
        no면 없는 이미지만. 이미지의 hidden이 그 자리입니다. versus: 다른 버전의 id — 그 버전과 다른 이미지만(changed:
        added · removed · moved · reclassed · hidden 라벨이 그렇게 바뀐 것, in 그 버전에 없는 이미지, split 나눔이 다른 것).
        edited와 함께 쓰는 changed도 같습니다. mistake로 볼 때의 기준: conf(extra) · reclass_conf · class_iou(reclass) ·
        missed_iou(missed) · box_iou · box_conf(shifted), 안 주면 기본값. shifted는 모델이 확신한 것부터 나오고, qa에는 라벨
        번호(boxes)마다 같은 물체의 예측 박스(predicted)와 IoU(ious), 한쪽이 다른 쪽 안에 있는지(inside: 1 예측이
        라벨 안, 2 라벨이 예측 안)가
        있습니다. inside는 가려진 물체를 그리는 기준이 다른 것일 수 있고, box_inside=false면 빼고 봅니다.
        mistake=fit(모델 박스가 더 맞는 라벨)은 여러 모델이 같게 그린 박스와 변이 어긋난 라벨이고, 확실한 것부터 나옵니다.
        fit_levels: 볼 등급 3(확실) · 2(유력) · 1(참고), 예: "32". fit_apart=true면 따로 둔 것(다른 라벨과 겹친 물체 등)도.
        others: 같이 볼 다른 평가 · 오토라벨 id(쉼표로). qa에는 라벨마다 모델들의 박스(predicted), 등급(level), 가장
        어긋난 변(off, 물체 크기에 대한 비율), 따로 둔 이유(apart)가 있습니다.
        suspect에는 오토라벨 id(get_label_checks의 runs)도 됩니다: mistake는 extra | missed | reclass | shifted |
        boxes(박스 오류) | fresh(새로 단 라벨) | unsure(애매한 박스), least는 얼마나 의심스러운 것부터인지("extra:0.5,
        unsure:0.8", 0~1), only_run=true면 그 오토라벨이 라벨을 달았거나 찾은 것이 있는 이미지만.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.list_items(
                db, hub.settings, release_id, split=split, state=state, class_id=class_id, q=q, edited=edited,
                suspect=suspect, label_set=label_set, part=part, check=check, mistake=mistake, let_be=let_be,
                offset=offset, limit=limit, hidden=hidden, versus=versus, changed=changed,
                counting=checks.rule(
                    conf, None, reclass_conf, missed_iou, box_iou, box_inside,
                    fit_levels=fit_levels, fit_apart=fit_apart, others=others, box_conf=box_conf,
                    class_iou=class_iou,
                ),
                least=findings.floors(least), only_run=only_run,
            )

    @mcp.tool(title="검수: 미라벨 · 오라벨 찾기", annotations=READ_ONLY)
    @guarded
    def get_label_checks(
        release_id: str,
        ctx: Context,
        conf: float | None = None,
        reclass_conf: float | None = None,
        missed_iou: float | None = None,
        box_iou: float | None = None,
        box_inside: bool = True,
        box_conf: float | None = None,
        class_iou: float | None = None,
        basis: str = "",
        least: str = "",
        only_run: bool = False,
    ) -> dict[str, Any]:
        """릴리스의 라벨 검사 결과: 규칙 검사(unlabelled 라벨 안 한 이미지, duplicate 같은 물체에 박스 둘, class_overlap 한
        물체에 클래스 둘, rare_class 드문 클래스, tiny 아주 작은 박스, huge 이미지를 거의 덮는 박스)마다 이미지 수, 그리고
        평가한 모델마다 extra(라벨이 없는 물체) · missed(물체가 없거나 아닐 수 있는 라벨) · reclass(클래스가 다를 수 있는
        라벨) · shifted(박스가 어긋난 라벨: 라벨과 예측이 같은 물체인데 위치나 크기가 다름) 이미지 수. 이미지는
        list_release_items의 check=<검사 id>, 또는 suspect=<평가 id> + mistake=extra|missed|reclass|shifted로 봅니다.
        "문제 없음"으로 둔 이미지는
        세지 않고 따로 let_be(규칙) · extra_let_be 등(모델)으로 셉니다. 기준은 conf(extra) · reclass_conf · class_iou
        (reclass: 라벨과 예측의 IoU가 이 값 이상이어야 같은 물체로 봄, 값마다의 수는 class_ious) · missed_iou ·
        box_iou(shifted: 두 박스의 IoU가 이 값 미만) · box_conf(shifted: 모델 신뢰도가 이 값 이상. 높을수록 라벨이
        틀렸을 가능성이 큼. 값마다의 수는 box_confs)로 바꿉니다. 모두 0.01 단위입니다. 신뢰도의 뜻은 모델마다
        다릅니다: 평가마다 precision.best가 이 모델에 맞는 신뢰도 추천값
        {conf, precision(그 값 이상인 예측이 라벨과 맞은 비율), recall(찾은 라벨의 비율)}이니 conf · reclass_conf에 쓰세요.
        라벨이 덜 달린 데이터에서는 precision이 실제보다 낮게 나옵니다(sparse=true면 그럴 가능성이 큼).
        fit(모델 박스가 더 맞는 라벨)은 가장 최근 평가를 기준으로, 다른 모델의 평가 · 오토라벨(opinions)과 같게 그린 박스에
        비해 변이 어긋난 라벨입니다. sure: 등급별 수 — 확실(세 종류의 모델이 같음), 유력(두 종류, 또는 같은 종류 둘이 확신),
        참고(확신하는 모델 하나). judging이 있으면 아직 세는 중입니다(done/total). 이미지는 suspect=<fit.op> + mistake=fit,
        한 번에 바꾸기는 refit_boxes.

        평가 대신 오토라벨이 찾은 것을 기준으로 볼 수도 있습니다: runs가 고를 수 있는 오토라벨이고, 그 id를 basis로 주면
        run.checks에 extra · missed · reclass · shifted · boxes(박스 오류) · fresh(달았고 아직 아무도 안 본 라벨) ·
        unsure(애매한 박스) 이미지 수가 나옵니다. least: 얼마나 의심스러운 것부터 셀지("extra:0.5,unsure:0.8", 0~1).
        only_run=true면 규칙 검사도 그 오토라벨의 이미지에서만 셉니다. run.judging이 있으면 아직 맞춰 보는 중이니
        잠시 뒤에 부르세요. 작업 중이면 draft에 바뀐 이미지 수(edited)와 아무도 안 본 이미지 수(left)가 있습니다."""
        user_of(ctx)
        with hub.db.session() as db:
            counting = checks.rule(
                conf, None, reclass_conf, missed_iou, box_iou, box_inside, box_conf=box_conf, class_iou=class_iou
            )
            release = catalog.get_release(db, release_id)
            checks.ready(db, release, wait=counting["box_conf"] > checks.BOX_CONF)
            found = qa.summary(db, release, counting, None, basis, findings.floors(least), only_run)
            if found["evaluations"] and fit.offered(db, release):
                found["fit"] = fit.summary(db, release, found["evaluations"][0]["id"], counting)
            for evaluation in found["evaluations"]:
                evaluation["precision"].pop("points")  # the whole curve: for the screen's slider
            return found

    @mcp.tool(title="검수: 문제 없음으로 두기", annotations=WRITE)
    @guarded
    def let_be_label_check(
        release_id: str, item_id: int, check: str, ctx: Context, note: str = "", undo: bool = False
    ) -> dict[str, Any]:
        """검사에 걸린 이미지의 라벨이 맞다고(문제 없음) 남깁니다. check: 규칙 검사 id 또는
        extra | missed | reclass | shifted | fit(모델) | boxes | fresh | unsure(오토라벨).
        그 이미지의 라벨이 그대로인 동안 다음 버전에서도 세지 않고, 라벨이 바뀌면 다시 셉니다. undo=true면 되돌립니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return qa.let_be(db, user, catalog.get_release(db, release_id), item_id, check, note, undo=undo)

    @mcp.tool(title="검수: 오토라벨이 이미지에서 찾은 것", annotations=READ_ONLY)
    @guarded
    def get_release_item_findings(release_id: str, item_id: int, run_id: str, ctx: Context) -> dict[str, Any]:
        """오토라벨 하나(run_id: get_label_checks의 runs)가 이 이미지에서 찾은 것 중 지금 라벨로 풀리지 않은 것 전부.
        각각 key · check · s(의심 정도 0~1) · at(지금 라벨 번호, 라벨이 없는 자리면 null) · box · cls(클래스 번호) ·
        to_cls(바꿀 클래스) · among_cls(고를 수 있는 클래스). 라벨을 고치면(fix_labels) 풀린 것은 저절로 빠지고, 고칠 것이
        없는 것은 settle_release_item_findings로 끝냅니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return findings.of_item(db, catalog.get_release(db, release_id), run_id, item_id)

    @mcp.tool(title="검수: 오토라벨이 찾은 것 넘기기", annotations=WRITE)
    @guarded
    def settle_release_item_findings(
        release_id: str, item_id: int, run_id: str, keys: list[str], ctx: Context, undo: bool = False
    ) -> dict[str, Any]:
        """오토라벨이 이 이미지에서 찾은 것(keys: get_release_item_findings의 key)을 고칠 것 없음으로 끝냅니다. 라벨은
        그대로고 다음 버전에서도 세지 않습니다. undo=true면 다시 셉니다. 남은 것을 돌려줍니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return findings.settle(db, user, catalog.get_release(db, release_id), run_id, item_id, keys, undo)

    @mcp.tool(title="오토라벨 결과 넣기 · 되돌리기", annotations=WRITE)
    @guarded
    def use_autolabel_run(run_id: str, ctx: Context, action: str = "look") -> dict[str, Any]:
        """설치한 라벨러로 돌린 오토라벨 결과를 어떻게 할지.

        - look(기본): 어디까지 왔는지. in_draft 작업 중에 넣었는지, missing_classes 넣을 때 데이터셋에 새로 추가될 클래스,
          blocked 못 넣는 까닭, versions 그 라벨이 든 버전
        - put: 작업 중에 넣기. 데이터셋에 없는 클래스는 추가되고, 다 넣을 때까지 기다립니다. 먼저 missing_classes를
          사용자에게 보여 주세요. 넣은 뒤 확인은 get_label_checks의 basis로 합니다
        - undo: 이 오토라벨이 작업 중에 넣은 것을 모두 되돌림(버전으로 확정하기 전까지). 그 뒤에 고친 이미지는 그대로 두고
          kept로 셉니다
        - drop: 버리기. 라벨은 그대로이고 기록은 남습니다 | take_back: 버린 것 되살리기
        - delete: 기록을 아주 지움(되돌릴 수 없음). 작업 중에 넣은 것은 되돌리거나 버전으로 확정한 뒤에만"""
        user = user_of(ctx)
        if action == "put":
            return module_put.put(hub.db, user.id, run_id, via="mcp", wait=True)
        with hub.db.session() as db:
            if action == "undo":
                return module_put.undo(db, user, run_id, via="mcp")
            if action in ("drop", "take_back"):
                return module_put.drop(db, user, run_id, back=action == "take_back", via="mcp")
            if action == "delete":
                autolabel.delete_run(db, user, run_id, via="mcp")
                return {"ok": True}
            if action != "look":
                raise services.ServiceError(400, "action은 look, put, undo, drop, take_back, delete 중 하나여야 합니다.")
            return module_put.state(db, module_put.run_of(db, run_id))

    @mcp.tool(title="검수: 겹친 박스 한 번에 정리", annotations=WRITE)
    @guarded
    def tidy_duplicate_boxes(
        release_id: str,
        ctx: Context,
        overlap: float = 0.95,
        keep: str = "large",
        skip: list[int] | None = None,
        dry_run: bool = True,
        undo: str = "",
    ) -> dict[str, Any]:
        """같은 물체에 겹친 같은 클래스 박스(검사 duplicate)를 하나만 남기고 지웁니다. 결과는 데이터셋의 작업 중에 들어가고
        버전은 그대로입니다. overlap: 이만큼(IoU, 0.5~0.99) 넘게 겹친 것만. 0.9 아래로 낮추면 붙어 있는 다른 물체가 섞일 수
        있습니다. keep: large(큰 박스를 남김) | small. skip: 건드리지 않을 이미지 id들. 기본은 dry_run=true: 바꾸지 않고
        이미지 · 박스 수와 덜 겹친 것부터의 예(samples)만 보여 줍니다. 사용자에게 보여 준 뒤 dry_run=false로 하세요.
        undo: 결과의 run을 주면 그때 정리한 이미지를 정리 전으로 되돌립니다(그 뒤에 고친 이미지는 그대로)."""
        user = user_of(ctx)
        with hub.db.session() as db:
            if undo:
                return tidy.undo(db, user, release_id, undo, via="mcp")
            filters = {"at": qa.limits(f"duplicate:{overlap}")}
            if dry_run:
                return tidy.preview(db, hub.settings, release_id, filters, keep)
            return tidy.run(db, hub.settings, user, release_id, filters, keep, skip, via="mcp")

    @mcp.tool(title="검수: 모델 박스로 한 번에 바꾸기", annotations=WRITE)
    @guarded
    def refit_boxes(
        release_id: str,
        suspect: str,
        ctx: Context,
        level: str = "3",
        others: str = "",
        apart: bool = False,
        skip: list[int] | None = None,
        dry_run: bool = True,
        undo: str = "",
    ) -> dict[str, Any]:
        """여러 모델이 같게 그린 박스와 변이 어긋난 라벨(검사 fit)의 박스를 그 박스(변마다 가운데 값)로 바꿉니다. 클래스는
        그대로이고, 결과는 데이터셋의 작업 중에 들어갑니다. suspect: 기준 평가 id(get_label_checks의 fit.op). level: 3(확실:
        세 종류의 모델이 같게 그림) | 32(유력도) | 2. 모델 하나만 본 것(참고)은 바꾸지 않습니다. others: 같이 볼 평가 ·
        오토라벨 id(쉼표로, 비우면 알아서). apart=true면 따로 둔 것(다른 라벨과 겹친 물체, 가릴 곳, 가장자리)도 바꿉니다.
        그 사이 사람이 고친 이미지는 두고(fixed), skip의 이미지도 둡니다. 기본은 dry_run=true: 바꾸지 않고 이미지 · 박스
        수와 덜 확실한 것부터의 예(samples)만 보여 줍니다. 사용자에게 보여 준 뒤 dry_run=false로 하세요.
        undo: 결과의 run을 주면 그때 바꾼 이미지를 전으로 되돌립니다(그 뒤에 고친 이미지는 그대로)."""
        user = user_of(ctx)
        with hub.db.session() as db:
            if undo:
                return tidy.undo(db, user, release_id, undo, via="mcp")
            filters = {"suspect": suspect, "counting": checks.rule(others=others)}
            of = {"kind": "fit", "level": level, "apart": apart}
            if dry_run:
                return tidy.preview(db, hub.settings, release_id, filters, **of)
            return tidy.run(db, hub.settings, user, release_id, filters, skip=skip, via="mcp", **of)

    @mcp.tool(title="검수: 걸린 것 한 번에 고치기", annotations=WRITE)
    @guarded
    def fix_found(
        release_id: str,
        suspect: str,
        picks: list[str],
        ctx: Context,
        conf: float | None = None,
        reclass_conf: float | None = None,
        class_iou: float | None = None,
        missed_iou: float | None = None,
        box_iou: float | None = None,
        box_conf: float | None = None,
        by_hand: bool = False,
        hide: bool = True,
        skip: list[int] | None = None,
        dry_run: bool = True,
        undo: str = "",
    ) -> dict[str, Any]:
        """검사에 걸린 라벨을 한 번에 고쳐 데이터셋의 작업 중에 넣습니다. picks에 하나 또는 여럿을 줍니다: model:extra(라벨이
        없는 물체 → 모델 박스를 라벨로 넣음) · model:missed(물체가 없거나 아닐 수 있는 라벨 → 지움) · model:reclass(→ 모델의
        클래스로) · model:shifted(박스가 어긋난 라벨 → 모델 박스로) · model:fit(여러 모델이 같게 그린 박스로) ·
        rule:duplicate(겹친 박스 중 큰 것만 남김) · rule:tiny(아주 작은 박스를 지움). suspect: 기준 평가 id. 기준은
        get_label_checks와 같습니다. 모델이 틀린 것도 섞여 있으니 신뢰도를 높게 잡으세요. 특히 model:missed는 모델이 놓친
        진짜 물체가 많습니다. model:missed와 rule:tiny로 없앤 자리는 가릴 곳으로 둡니다(hide=false면 그냥 지움).
        사람이 고친 이미지는 두고(fixed), by_hand=true면 그것도 고칩니다. 문제 없음으로 둔 것도 둡니다. 기본은
        dry_run=true: 고치지 않고 이미지 · 라벨 수(by: 검사별)와 덜 확실한 것부터의 예(samples)만 보여 줍니다. 사용자에게
        보여 주고 허락을 받은 뒤 dry_run=false로 하세요. undo: 결과의 run을 주면 그때 고친 이미지를 전으로 되돌립니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            if undo:
                return tidy.undo(db, user, release_id, undo, via="mcp")
            counting = checks.rule(
                conf, None, reclass_conf, missed_iou, box_iou, box_conf=box_conf, class_iou=class_iou
            )
            filters = {"suspect": suspect, "picks": picks, "counting": counting}
            if dry_run:
                return tidy.preview(db, hub.settings, release_id, filters, kind="checks", by_hand=by_hand, hide=hide)
            of = {"kind": "checks", "by_hand": by_hand, "hide": hide}
            return tidy.run(db, hub.settings, user, release_id, filters, skip=skip, via="mcp", **of)

    @mcp.tool(title="검수 기록", annotations=READ_ONLY)
    @guarded
    def get_release_review(release_id: str, ctx: Context) -> dict[str, Any]:
        """버전의 검수 기록: 작업 중을 확정할 때 남은 것 — 바탕 버전과 이 버전의 걸린 이미지 수(미라벨 · 오라벨 ·
        박스 오류, 검사별), 사람이 고친 이미지 수(fixed), 모듈이 라벨을 달고 사람이 정하지 않은 수(modules), 문제 없음으로
        둔 수, 모델 기준으로 걸린 이미지의 결과, 사람(fixed_by 고친 사람 · approved_by 라벨링 묶음에서 확인한 사람 ·
        judged_by 검수에서 문제 없음으로 둔 사람), 확인이 끝나지 않은 채 들어간 이미지(unapproved: images와
        묶음별 labelled 확인 대기 · rejected 돌려보냄). 작업 중이면 지금 확정할 때 남을 기록(preview),
        가져온 버전이면 지금 걸린 수(now)."""
        user_of(ctx)
        with hub.db.session() as db:
            return review.view(db, catalog.get_release(db, release_id))

    @mcp.tool(title="라벨링 묶음 목록", annotations=READ_ONLY)
    @guarded
    def list_label_sets(ctx: Context, project_id: str = "") -> list[dict[str, Any]]:
        """라벨링 묶음들: 이미지 수, 상태별 수(todo · labelled · approved · rejected), 일감 수와 보드 칸별 수."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return labeling.list_sets(db, user, project_id)

    @mcp.tool(title="라벨링 묶음 조회", annotations=READ_ONLY)
    @guarded
    def get_label_set(set_id: str, ctx: Context) -> dict[str, Any]:
        """라벨링 묶음의 일감마다 라벨링할 사람 · 확인할 사람 · 상태별 수 · 보드 칸(unassigned · labeling · review · done)과
        라벨링할 곳(open_release_id). 일감의 이미지는 list_release_items(open_release_id, label_set=…)로 봅니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return labeling.set_view(db, user, set_id)

    @mcp.tool(title="라벨링 묶음 만들기", annotations=WRITE)
    @guarded
    def create_label_set(
        release_id: str,
        name: str,
        ctx: Context,
        filter: dict[str, Any] | None = None,
        part_size: int = 50,
        review: bool = True,
        instructions: str = "",
    ) -> dict[str, Any]:
        """최신 버전(또는 작업 중)의 이미지로 라벨링 묶음을 만들어 part_size장씩 일감으로 나눕니다. filter: 버전 화면의
        필터 {"split", "state"(예: "unlabelled"), "class_id", "site", "camera", "q"}와 "edited"(작업 중에서 고친 것),
        "suspect"(평가 id: 그 평가에서 어긋난 이미지, 많이 어긋난 순. 오토라벨 id면 "mistake"와 함께, "least" · "only_run"은
        list_release_items와 같음). review: 다른 사람이 확인(승인 · 돌려보내기)할지.
        라벨은 데이터셋의 작업 중에 모입니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            found = labeling.create_set(
                db, user, release_id=release_id, name=name, instructions=instructions, match=filter,
                part_size=part_size, review=review, via="mcp",
            )
            return labeling.set_view(db, user, found.id)

    @mcp.tool(title="라벨링 묶음 오토라벨", annotations=WRITE)
    @guarded
    def autolabel_label_set(
        set_id: str,
        ctx: Context,
        model_id: str = "",
        keep: float = autolabel.KEEP,
        accept: float | None = None,
        node_id: str = "",
    ) -> dict[str, Any]:
        """등록한 모델로 라벨링 묶음의 "아직 안 함" 이미지에 라벨을 먼저 그립니다(오토라벨). model_id를 비우면 쓸 수 있는
        모델 목록(problem이 비어 있는 것이 쓸 수 있는 것)을 돌려줍니다. keep: 이보다 낮은 신뢰도의 예측은 버림(기본 0.25).
        accept: 주면 예측이 모두 이 신뢰도 이상인 이미지는 바로 작업 중에 저장하고 확인(확인 없는 묶음은 완료)으로 보냅니다.
        나머지는 라벨링하는 사람이 그 이미지를 열 때 모델이 그린 것에서 시작합니다. 사람이 라벨링한 이미지는 건드리지
        않습니다. node_id: 돌릴 서버(servers.nodes 중 fits인 것, 비우면 이미지가 있는 서버). 이미지가 없는 서버면 묶음의
        아직 안 한 이미지를 먼저 받은 뒤 돕니다. 진행은 get_label_set의 autolabel(status · result)로 봅니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            if not model_id:
                return autolabel.offer(db, hub.settings, set_id=set_id)
            autolabel.start(db, user, set_id, model_id, keep=keep, accept=accept, via="mcp", node_id=node_id)
            return labeling.set_view(db, user, set_id)

    @mcp.tool(title="라벨 의심 평가 목록", annotations=READ_ONLY)
    @guarded
    def list_release_checks(release_id: str, ctx: Context) -> list[dict[str, Any]]:
        """이 릴리스의 이미지를 "라벨 의심 순"으로 볼 수 있는 모델 평가들: 모델, 평가한 릴리스 · split, 잰 이미지 수, 어긋난
        이미지 수. id를 list_release_items의 suspect로 주면 틀렸을 법한 라벨부터 보고, get_release_item_predictions로
        그 이미지의 예측을 봅니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return checks.release_checks(db, catalog.get_release(db, release_id))

    @mcp.tool(title="이미지의 모델 예측", annotations=READ_ONLY)
    @guarded
    def get_release_item_predictions(release_id: str, item_id: int, check_id: str, ctx: Context) -> dict[str, Any]:
        """평가(check_id)의 모델이 이 이미지에 예측한 라벨(릴리스의 라벨 형식, 신뢰도와 함께)과 평가할 때의 맞춤 · 놓침 ·
        더 찾음. 예측을 라벨로 넣으려면 fix_labels에 지금 라벨과 합쳐서 줍니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return checks.item_predictions(db, catalog.get_release(db, release_id), item_id, check_id)

    @mcp.tool(title="릴리스 이미지 조회", annotations=READ_ONLY)
    @guarded
    def get_release_item(release_id: str, item_id: int, ctx: Context) -> dict[str, Any]:
        """이미지 하나의 라벨 개정 전부(박스 boxes, 학습에서 회색으로 칠할 가릴 곳 hidden 포함), 들어 있는 버전들, 그리고
        edit — 여기서 고칠 수 있는지(allowed ·
        reason)와 고칠 때 바탕이 되는 라벨(revision_id)을 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return catalog.item_detail(db, hub.settings, release_id, item_id)

    @mcp.tool(title="라벨 고치기", annotations=WRITE)
    @guarded
    def fix_labels(
        release_id: str,
        item_id: int,
        boxes: list[list[float]],
        ctx: Context,
        parent_revision_id: int | None = None,
        hidden: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        """이미지 하나의 라벨을 고쳐 데이터셋의 "작업 중"에 저장합니다. 버전(릴리스)은 바뀌지 않습니다.

        최신 버전이나 작업 중에서만 고칠 수 있습니다. boxes: 이 이미지의 라벨 전부 — [[클래스, cx, cy, w, h], …]
        (비율 0~1), 분류는 [[클래스]], 빈 목록이면 배경(찾을 물체 없음). parent_revision_id: 고치기 시작한 라벨
        (get_release_item의 edit.revision_id) — 그 사이 다른 사람이 고쳤으면 거부됩니다. 반환의 release_id가 작업 중이고,
        confirm_draft로 새 버전이 됩니다.

        hidden: 가릴 곳 전부 — [[클래스 또는 -1, cx, cy, w, h], …]. 무엇인지 정할 수 없어 학습 이미지에서 회색으로 칠할
        자리입니다. 비워 두면(null) 지금 있는 가릴 곳이 그대로 남고, []를 주면 모두 없앱니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            return drafts.save_labels(
                db, user, release_id, item_id, boxes, parent_id=parent_revision_id, hidden=hidden, via="mcp"
            )

    @mcp.tool(title="작업 중을 버전으로 확정", annotations=WRITE)
    @guarded
    def confirm_draft(
        draft_id: str, version: str, ctx: Context, note: str = "", divide: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """데이터셋의 "작업 중"(고친 라벨)을 새 버전으로 확정합니다. 확정한 버전은 바뀌지 않고 학습에 쓸 수 있습니다.

        draft_id: 작업 중의 id(fix_labels가 반환한 release_id, 또는 get_release의 draft.id). note를 비우면 "이미지 N장의
        라벨을 고침"이 들어갑니다. 라벨링 묶음에서 확인이 끝나지 않은 이미지도 들어갑니다: 몇 장인지는 반환의 unapproved에
        있고, 확정하기 전에는 get_release_review(draft_id)로 봅니다. divide를 주면 train · val · test도 함께 나눕니다
        (look_at_division과 같은 값, 비우면 지금 그대로).
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            return drafts.confirm(db, user, draft_id, version, note, via="mcp", divide=divide)

    @mcp.tool(title="train · val · test로 나눠 보기", annotations=READ_ONLY)
    @guarded
    def look_at_division(release_id: str, ctx: Context, divide: dict[str, Any] | None = None) -> dict[str, Any]:
        """버전이나 작업 중을 이렇게 나누면 어떻게 되는지 봅니다. 바꾸지는 않습니다. 실제로 나누려면 같은 divide를
        confirm_draft나 create_release에 주세요.

        divide: {"ratios": {"train": 80, "val": 10, "test": 10}, "by": "camera"(영상에서 뽑은 이미지면 영상) | "site" |
        "folder" | ""(이미지마다), "groups": {"묶음 이름": "train" | "val" | "test" | ""}, "keep": true면 이미 나뉜 이미지는
        두고 나머지만}. 비율과 직접 고른 묶음을 함께 쓸 수 있습니다. 비우면 지금 나뉜 모습과 고를 수 있는 묶음(kinds,
        groups: 이미지 수와 라벨한 수)을 봅니다. 한 묶음은 둘로 나뉘지 않아 비율이 조금 다를 수 있습니다: shares가 실제
        비율, notes가 알릴 것, held_out은 val이나 test였다가 train으로 가는 이미지 수입니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return division.of_release(db, catalog.get_release(db, release_id), divide).view

    @mcp.tool(title="데이터셋의 버전 이야기", annotations=READ_ONLY)
    @guarded
    def list_versions(dataset_id: str, ctx: Context) -> dict[str, Any]:
        """데이터셋의 버전을 최신부터: 어떻게 생겼는지(how), 바로 앞 버전(before)과 비교해 바뀐 라벨과 이미지(changes, 아직
        세지 않았으면 null — get_version_changes로 셈), 만든 사람과 때, 메모, 쓴 학습과 모델(used), 학습용으로 이미지만
        모은 버전인지(for_training). 작업 중은 draft에 있습니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return versions.story(db, dataset_id)

    @mcp.tool(title="버전에서 바뀐 것", annotations=READ_ONLY)
    @guarded
    def get_version_changes(release_id: str, ctx: Context) -> dict[str, Any]:
        """버전이 앞 버전과 비교해 바꾼 것(작업 중이면 바탕 버전과): 더하고 지우고 옮기고 클래스를 바꾼 라벨 수, 들어오고
        빠진 이미지, split이 바뀐 이미지. 다른 버전과 비교하려면 compare_releases를 쓰세요."""
        user_of(ctx)
        with hub.db.session() as db:
            return versions.changes_of(db, catalog.get_release(db, release_id))

    @mcp.tool(title="예전 버전에서 다시 시작", annotations=WRITE)
    @guarded
    def restart_from_version(
        release_id: str, ctx: Context, version: str = "", note: str = "", dry_run: bool = False
    ) -> dict[str, Any]:
        """예전 버전과 이미지 · 라벨 · 클래스 · split이 똑같은 새 버전을 만들어 최신으로 삼습니다. 그 뒤로는 거기서 이어
        갑니다. 다른 버전과 작업 중은 그대로 남습니다. version을 비우면 다음 번호. dry_run=true면 만들지 않고 최신 버전과
        무엇이 다른지(changes), 작업 중(draft)을 새 버전으로 옮길 수 있는지(fits)를 봅니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return versions.going_on(db, user, release_id, version, note, dry_run, via="mcp")

    # ---- tools: training and models --------------------------------------------

    @mcp.tool(title="학습 시작", annotations=WRITE)
    @guarded
    def start_training(
        release_id: str,
        ctx: Context,
        template: str = "",
        params: dict[str, Any] | None = None,
        environment: str = "",
        name: str = "",
        model_name: str = "",
        classes: list[int] | None = None,
        unlabelled: str = "exclude",
        gpus: int | None = None,
        base_model_id: str = "",
        tags: list[str] | None = None,
        note: str = "",
        nodes: list[str] | None = None,
        data_after: str = "",
        preset: str = "",
    ) -> dict[str, Any]:
        """릴리스로 학습을 시작합니다. 학습은 그 릴리스의 이미지가 있는 서버에서 실행됩니다.

        release_id 자리에 지문의 앞부분이나 "데이터셋@버전"을 줘도 됩니다.
        nodes: 학습할 수 있는 서버 id들(비우면 이미지가 있는 서버). 이미지가 없는 서버면 먼저 이미지를 받은 뒤 학습합니다.
        data_after: 그렇게 받은 이미지를 학습이 끝난 뒤 keep(남겨 두기, 다음 학습이 바로 시작) 또는
        delete(학습이 성공하면 지움). 남긴 것은 list_version_copies · remove_version_copy로 보고 지웁니다.

        tags · note: 나중에 찾고 묶어 보기 위한 태그와 메모 (예: tags=["baseline", "lr-높임"]).

        base_model_id: 등록된 모델에서 이어서 학습할 때 그 모델의 id (비우면 사전학습 가중치에서 시작).

        template: 모델 템플릿 이름(list_model_templates로 확인, 비우면 프로젝트 기본값 — 보통 yolo).
        params: 그 템플릿의 설정. yolo라면 {"model": "yolo11n.pt", "epochs": 50, "imgsz": 640, "batch": 16}.
        preset: 저장해 둔 설정의 이름이나 id(list_training_presets). 그 값에서 시작하고 params에 적은 것만 바꿉니다.
        여러 데이터셋으로 학습하려면 먼저 combine_for_training으로 릴리스 하나를 받아 release_id에 넣으세요.
        environment: 등록된 환경 이름(비우면 템플릿의 기본 환경, 없으면 자동 설치).
        classes: 학습할 클래스 id(비우면 전체). unlabelled: 라벨 안 된 이미지를 exclude(제외) 또는 background(배경).
        gpus: 쓸 GPU 수(비우면 서버에 GPU가 있을 때 1, 0이면 CPU). GPU가 모두 사용 중이면 대기합니다.
        반환값의 job_id로 wait_for_job / get_job_logs를 쓰고, get_training_run으로 지표를 확인하세요.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            run = training.start_run(
                db,
                user,
                release_id=catalog.find_release(db, release_id).id,
                template=template,
                environment=environment,
                params=params,
                name=name,
                model_name=model_name,
                classes=classes,
                unlabelled=unlabelled,
                gpus=gpus,
                base_model_id=base_model_id,
                tags=tags,
                note=note,
                nodes=nodes,
                data_after=data_after,
                preset=preset,
                via="mcp",
            )
            db.flush()
            return training.run_view(db, hub.settings, run)

    @mcp.tool(title="학습 프리셋 목록", annotations=READ_ONLY)
    @guarded
    def list_training_presets(template: str, ctx: Context, task: str = "") -> list[dict[str, Any]]:
        """모델 종류(template 이름)에 저장해 둔 설정들: 이름, 기본값과 다른 설정(params), 메모, 만든 사람."""
        user_of(ctx)
        with hub.db.session() as db:
            return presets.listed(db, template, task)

    @mcp.tool(title="학습 프리셋 저장", annotations=WRITE)
    @guarded
    def save_training_preset(
        template: str, name: str, params: dict[str, Any], ctx: Context, task: str = "", note: str = "", preset_id: str = ""
    ) -> dict[str, Any]:
        """모델 종류의 설정을 이름을 붙여 저장합니다. 기본값과 같은 것은 빼고 저장합니다. preset_id를 주면 그 프리셋을
        이 이름 · 설정 · 메모로 바꿉니다(만든 사람이나 관리자만). 사용자가 원할 때만 바꾸세요."""
        user = user_of(ctx)
        with hub.db.session() as db:
            if preset_id:
                made = presets.update(db, user, preset_id, name=name, params=params, note=note, via="mcp")
            else:
                made = presets.create(db, user, template, task, name, params, note, via="mcp")
            return presets.view(db, made)

    @mcp.tool(title="학습할 데이터셋 합치기", annotations=WRITE)
    @guarded
    def combine_for_training(
        project_id: str, picks: list[dict[str, Any]], ctx: Context, dry_run: bool = False, seed: int = 0
    ) -> dict[str, Any]:
        """여러 릴리스를 한꺼번에 학습할 릴리스 하나로 합칩니다(release_id). 이미지는 복사하지 않습니다.
        picks: [{"release": 릴리스 id, "images": train 최대 장수 또는 "share": 비율(0.3은 30%, 둘 다 비우면 모두),
        "pick": "random" | "camera" | "site" | "folder" | "label_source"(비우면 카메라마다 고르게), "per_group": 묶음마다
        최대}]. mix_datasets의 limits · background · filter · takes도 적을 수 있습니다. 있는 것보다 많이 적으면 있는 만큼만
        뽑고 notes로 알립니다. 같은 조합과 같은 seed를 전에 합쳤으면 그것을 그대로 씁니다(again=true). seed가 다르면 다른
        이미지를 뽑아 새 릴리스를 만듭니다. test는 넣지 않습니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            return mixes.together(db, user, project_id, picks, seed=seed, dry_run=dry_run, via="mcp")

    @mcp.tool(title="모델 템플릿 목록", annotations=READ_ONLY)
    @guarded
    def list_model_templates(ctx: Context, task: str = "") -> list[dict[str, Any]]:
        """학습에 쓸 수 있는 모델 템플릿과 각 템플릿의 설정 항목(params)을 반환합니다.

        기본 제공: yolo · torchvision(검출 · 분할 · 분류 · 키포인트), rfdetr(검출 · 분할 · 키포인트).
        사내에서 등록한 것도 함께 나옵니다.
        task로 detect 또는 classify만 볼 수 있습니다. 프로젝트의 task와 같은 템플릿만 그 프로젝트에서 쓸 수 있습니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            return registry.list_templates(db, task=task, admin=user.role == "admin")

    @mcp.tool(title="모델 종류의 환경 미리 준비", annotations=WRITE)
    @guarded
    def prepare_environment(template: str, ctx: Context, node_ids: list[str] | None = None) -> dict[str, Any]:
        """모델 종류(템플릿)의 학습 환경을 첫 학습 전에 서버에 미리 설치합니다 (관리자).

        node_ids를 비우면 켜져 있는 모든 서버에. 준비된 서버는 list_model_templates의 environment.ready에 나옵니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            jobs = registry.prepare_environment(db, user, template, node_ids, via="mcp")
            return {"jobs": [services.job_view(db, hub.settings, j) for j in jobs]}

    @mcp.tool(title="학습 실행 목록", annotations=READ_ONLY)
    @guarded
    def list_training_runs(
        project_id: str, ctx: Context, limit: int = 30, tag: str = "", query: str = ""
    ) -> list[dict[str, Any]]:
        """프로젝트의 학습 실행을 최신순으로 반환합니다: 상태, epoch, 지표(mAP 등), 릴리스, 만들어진 모델, 메모, 태그.

        tag: 이 태그가 붙은 실행만. query: 이름 · 메모 · 태그에서 찾을 글자.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return training.list_runs(db, hub.settings, project_id, limit=limit, tag=tag, q=query)

    @mcp.tool(title="하이퍼파라미터 탐색 시작", annotations=WRITE)
    @guarded
    def start_sweep(
        release_id: str,
        space: dict[str, Any],
        ctx: Context,
        template: str = "",
        params: dict[str, Any] | None = None,
        method: str = "grid",
        metric: str = "",
        goal: str = "",
        max_runs: int = 10,
        parallel: int = 1,
        name: str = "",
        gpus: int | None = None,
        tags: list[str] | None = None,
        nodes: list[str] | None = None,
        data_after: str = "",
    ) -> dict[str, Any]:
        """여러 설정으로 학습을 돌려 가장 좋은 설정을 찾습니다 (W&B Sweeps).

        nodes · data_after: start_training과 같음. data_after=delete면 탐색이 다 끝난 뒤 받은 이미지를 지웁니다.

        space: 시험할 설정. 값 목록 {"lr0": {"values": [0.01, 0.001]}}
        또는 범위 {"lr0": {"min": 0.0001, "max": 0.01, "log": true}}.
        method: grid(값 목록의 모든 조합), random(max_runs번 무작위로 뽑음) 또는 bayes(처음 몇 번은 무작위,
        그다음은 앞선 결과를 보고 고름 — 같은 횟수로 더 좋은 설정을 찾기 쉬움). 범위는 random · bayes에서만.
        params: 모든 실행이 같이 쓰는 설정 (예: {"model": "yolo11n.pt", "epochs": 30}).
        metric · goal: 무엇이 좋은지 (비우면 과제의 주 지표, 손실이면 minimize). parallel: 동시에 돌릴 실행 수.
        실행은 Hub가 차례로 시작합니다. get_sweep으로 진행과 최고 설정을 확인하세요.
        """
        user = user_of(ctx)
        with sweeps.lock, hub.db.session() as db:
            sweep = sweeps.start_sweep(
                db,
                user,
                release_id=catalog.find_release(db, release_id).id,
                space=space,
                template=template,
                params=params,
                method=method,
                metric=metric,
                goal=goal,
                max_runs=max_runs,
                parallel=parallel,
                name=name,
                gpus=gpus,
                tags=tags,
                nodes=nodes,
                data_after=data_after,
                via="mcp",
            )
            return sweeps.sweep_view(db, hub.settings, sweep)

    @mcp.tool(title="하이퍼파라미터 탐색 조회", annotations=READ_ONLY)
    @guarded
    def get_sweep(sweep_id: str, ctx: Context) -> dict[str, Any]:
        """탐색의 진행(시작 · 완료 · 실패 수), 가장 좋은 실행과 그 설정, 실행마다의 설정과 결과(points)를 반환합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return sweeps.sweep_view(db, hub.settings, sweeps.get_sweep(db, sweep_id), detail=True)

    @mcp.tool(title="하이퍼파라미터 탐색 중단", annotations=WRITE)
    @guarded
    def stop_sweep(sweep_id: str, ctx: Context) -> dict[str, Any]:
        """탐색을 멈춥니다: 더 시작하지 않고, 도는 실행은 중단합니다. 끝난 실행과 모델은 남습니다."""
        user = user_of(ctx)
        with sweeps.lock, hub.db.session() as db:
            sweep = sweeps.stop_sweep(db, user, sweep_id, via="mcp")
            return sweeps.sweep_view(db, hub.settings, sweep)

    @mcp.tool(title="파이프라인 목록", annotations=READ_ONLY)
    @guarded
    def list_pipelines(project_id: str, ctx: Context) -> dict[str, Any]:
        """프로젝트의 저장한 파이프라인(단계 · 언제 도는지 · 마지막 실행)과 최근 실행(단계마다 상태 · 메시지)을
        반환합니다. 단계는 train(학습) → eval(평가, review면 학습한 버전 전체를 함께 평가해 검수에도) →
        promote(같은 데이터로 지금 alias 모델보다 나을 때만 alias를 옮기는 게이트) → export(내보내기) 순서이고,
        앞 단계가 성공하면 Hub가 다음을 시작합니다."""
        user_of(ctx)
        with hub.db.session() as db:
            return pipelines.board(db, hub.settings, project_id)

    @mcp.tool(title="파이프라인 실행", annotations=WRITE)
    @guarded
    def run_pipeline(
        ctx: Context,
        pipeline_id: str = "",
        release_id: str = "",
        steps: list[dict[str, Any]] | None = None,
        follow_run_id: str = "",
    ) -> dict[str, Any]:
        """저장한 파이프라인을 돌리거나(pipeline_id; release_id를 비우면 그 데이터셋의 최신 버전), 저장하지 않은
        단계를 버전에서 돌립니다(release_id + steps). follow_run_id: 이미 있는 학습 실행 뒤에 steps(평가 · 승격 ·
        내보내기)를 붙입니다.
        steps 예: [{"kind": "train", "config": {"template": "yolo", "params": {"epochs": 30}}},
        {"kind": "eval", "config": {"split": "auto", "review": true}}, {"kind": "promote", "config": {"alias": "SOTA"}},
        {"kind": "export", "config": {"format": "onnx"}}]. eval의 split auto는 test가 있으면 test, 없으면 val입니다.
        첫 단계는 바로 시작하고, 나머지는 Hub가 차례로 시작합니다. 진행은 get_pipeline_run으로 봅니다."""
        user = user_of(ctx)
        with pipelines.lock, hub.db.session() as db:
            release = catalog.find_release(db, release_id).id if release_id else ""
            if pipeline_id:
                run = pipelines.run_pipeline(db, user, pipeline_id, release, settings=hub.settings, via="mcp")
            else:
                run = pipelines.start_run(
                    db, user, steps=steps or [], release_id=release, follow_run_id=follow_run_id,
                    trigger="training" if follow_run_id else "manual", settings=hub.settings, via="mcp",
                )  # fmt: skip
            return pipelines.run_view(db, hub.settings, run)

    @mcp.tool(title="파이프라인 실행 조회", annotations=READ_ONLY)
    @guarded
    def get_pipeline_run(run_id: str, ctx: Context) -> dict[str, Any]:
        """파이프라인 실행의 단계마다 상태(pending · running · succeeded · failed · skipped · stopped · held)와
        메시지, 만든 것(학습 실행 · 모델 · 평가 op_id · 승격 결과)을 반환합니다. held: 게이트에서 지금 모델보다
        낫지 않아 그대로 둠."""
        user_of(ctx)
        with hub.db.session() as db:
            return pipelines.run_view(db, hub.settings, pipelines.get_run(db, run_id))

    @mcp.tool(title="학습 실행 메모 · 태그", annotations=WRITE)
    @guarded
    def update_training_run(
        run_id: str, ctx: Context, name: str | None = None, note: str | None = None, tags: list[str] | None = None
    ) -> dict[str, Any]:
        """학습 실행의 이름을 바꾸거나 메모를 쓰거나 태그를 정합니다. 넘긴 것만 바뀌고, tags는 목록 전체를 바꿉니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            run = training.update_run(db, user, run_id, name=name, note=note, tags=tags, via="mcp")
            return training.run_view(db, hub.settings, run)

    @mcp.tool(title="학습 실행 조회", annotations=READ_ONLY)
    @guarded
    def get_training_run(run_id: str, ctx: Context) -> dict[str, Any]:
        """학습 실행 하나의 설정, epoch별 지표 이력(history), 클래스별 지표를 반환합니다.

        export에는 학습에 쓴 이미지 수와 제외된 이미지 수가 들어 있습니다.
        진행 중이면 그때까지의 이력을 반환하므로 학습 곡선을 중간에 확인할 수 있습니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return training.run_view(db, hub.settings, training.get_run(db, run_id), detail=True)

    @mcp.tool(title="모델 목록", annotations=READ_ONLY)
    @guarded
    def list_models(
        project_id: str, ctx: Context, name: str = "", alias: str = "", tag: str = "", query: str = ""
    ) -> list[dict[str, Any]]:
        """프로젝트에 등록된 모델 버전과 지표, alias, 태그, 설명, 계보(학습 실행·릴리스)를 반환합니다.

        name과 alias를 함께 주면 그 alias가 가리키는 버전만 돌려줍니다 (예: name="street-yolo11n", alias="production").
        tag: 이 태그가 붙은 버전만. query: 이름 · 설명 · 태그에서 찾을 글자.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return training.list_models(db, hub.settings, project_id, tag=tag, q=query, name=name, alias=alias)

    @mcp.tool(title="모델 설명 · 태그", annotations=WRITE)
    @guarded
    def update_model(model_id: str, ctx: Context, note: str | None = None, tags: list[str] | None = None) -> dict[str, Any]:
        """모델 버전의 설명을 쓰거나 태그를 정합니다. 넘긴 것만 바뀌고, tags는 목록 전체를 바꿉니다."""
        user = user_of(ctx)
        with hub.db.session() as db:
            model = training.update_model(db, user, model_id, note=note, tags=tags, via="mcp")
            return training.model_view(db, hub.settings, model)

    @mcp.tool(title="모델 조회", annotations=READ_ONLY)
    @guarded
    def get_model(model_id: str, ctx: Context) -> dict[str, Any]:
        """모델 버전 하나의 지표, 클래스별 지표, 학습 설정, 계보를 반환합니다. 두 모델을 비교하려면 각각 조회하세요."""
        user_of(ctx)
        with hub.db.session() as db:
            view = training.model_view(db, hub.settings, training.get_model(db, model_id), detail=True)
            view.pop("download_url", None)  # a signed browser link, not useful to an agent
            return view

    @mcp.tool(title="이 모델로 이미지 추론", annotations=WRITE)
    @guarded
    def infer_images(
        model_id: str,
        release_id: str,
        ctx: Context,
        item_ids: list[int] | None = None,
        count: int = 5,
        split: str = "",
        confidence: float = 0.25,
        device: str = "",
        look_id: str = "",
        wait_seconds: int = 60,
    ) -> dict[str, Any]:
        """등록된 모델에 데이터셋 버전의 이미지를 넣어 무엇을 찾는지 봅니다 (추론 화면과 같음). 라벨은 바뀌지 않습니다.

        item_ids: list_release_items의 이미지 id들(200개까지). 비우면 그 버전(split을 주면 그 split)에서 아무거나 count장.
        모델은 서버에 켜 두었다가 5분 동안 쓰지 않으면 꺼지므로, 이어서 부르면 바로 답합니다. GPU가 차 있으면 기다리고
        waiting에 이유가 나옵니다. 기다리지 않으려면 device="cpu".
        wait_seconds 안에 다 끝나지 않으면 finished가 false입니다. 받은 look_id를 넣어 다시 부르면 이어서 기다립니다.
        images: 이미지마다 predictions(class, confidence, box = [가운데 x, 가운데 y, 폭, 높이] 0~1 비율)와 정답 라벨 수
        labels. 분류 모델은 top(클래스와 신뢰도 다섯 개). confidence보다 낮은 것은 빼고 돌려줍니다(5%까지 찾아 둠).
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            if not look_id:
                n = max(1, min(int(count), infer.MAX_INPUTS))
                ids = item_ids or infer.pick(db, release_id, n, split or None, "", None, "")
                if not ids:
                    raise ToolError("이 조건에 맞는 이미지가 없습니다.")
                inputs = [{"kind": "item", "release": release_id, "id": i} for i in ids]
                options = {"device": device}
                look_id = infer.look_at(db, hub.settings, user, [{"what": f"model:{model_id}"}], inputs, options).id
        deadline = time.monotonic() + max(0, min(int(wait_seconds), 120))
        while True:
            with hub.db.session() as db:
                infer.settle(db, hub.settings)
                view = infer.look_view(db, hub.settings, user, infer.get_look(db, user, look_id))
            if not view["active"] or time.monotonic() >= deadline:
                return _looked(view, confidence)
            time.sleep(0.3)

    @mcp.tool(title="모델 계보", annotations=READ_ONLY)
    @guarded
    def get_model_lineage(model_id: str, ctx: Context) -> dict[str, Any]:
        """모델이 어디서 왔고 무엇이 되었는지 (계보).

        릴리스 → 학습 실행(이어서 학습한 모델, 이어서 실행한 실행, 탐색) → 모델 → 평가 · 내보내기 · 테스트,
        그리고 이 모델에서 이어서 학습한 실행과 모델. nodes(kind, label, column)와 edges(from, to)로 반환합니다.
        """
        user_of(ctx)
        with hub.db.session() as db:
            return lineage.for_model(db, training.get_model(db, model_id))

    @mcp.tool(title="모델 alias 지정", annotations=WRITE)
    @guarded
    def set_model_alias(model_id: str, alias: str, ctx: Context, remove: bool = False) -> dict[str, Any]:
        """모델 버전에 alias를 붙입니다 (예: SOTA, challenger, production, staging — 다른 이름도 됨).

        같은 이름의 다른 버전에 있던 같은 alias는 이 버전으로 옮겨집니다. 한 버전에 여러 alias를 붙일 수 있습니다.
        remove=True면 그 alias만 떼고, alias=""이면 이 버전의 alias를 모두 뗍니다.
        """
        user = user_of(ctx)
        with hub.db.session() as db:
            model = training.set_alias(db, user, model_id, alias, via="mcp", remove=remove)
            return training.model_view(db, hub.settings, model)

    # ---- resources -----------------------------------------------------------

    @mcp.resource("badamoa://nodes", name="nodes", title="서버 현황", mime_type="application/json")
    def nodes_resource() -> str:
        """연결된 서버와 현재 상태."""
        with hub.db.session() as db:
            return json.dumps(services.list_nodes(db, hub.settings), ensure_ascii=False, indent=2)

    @mcp.resource("badamoa://jobs/{job_id}", name="job", title="작업", mime_type="application/json")
    def job_resource(job_id: str) -> str:
        """작업 하나의 상태와 결과."""
        with hub.db.session() as db:
            try:
                job = services.get_job(db, job_id)
            except services.ServiceError as e:
                raise ResourceNotFoundError(e.message) from e
            data = services.job_view(db, hub.settings, job)
        return json.dumps(data, ensure_ascii=False, indent=2)

    @mcp.resource("badamoa://jobs/{job_id}/logs", name="job-logs", title="작업 로그", mime_type="text/plain")
    def job_logs_resource(job_id: str) -> str:
        """작업의 전체 로그(최대 5000줄)."""
        with hub.db.session() as db:
            try:
                lines = services.get_logs(db, job_id, limit=5000)
            except services.ServiceError as e:
                raise ResourceNotFoundError(e.message) from e
        return "\n".join(line["text"] for line in lines)

    # ---- prompts -------------------------------------------------------------

    @mcp.prompt(name="diagnose-failed-job", title="실패한 작업 진단")
    def diagnose_failed_job(job_id: str) -> str:
        """실패한 작업의 원인을 찾습니다."""
        return (
            f"BADAMOA 작업 {job_id}가 실패했습니다. get_job으로 상태와 error를 확인하고, "
            "get_job_logs로 로그 끝부분을 읽은 뒤, 실행된 서버를 get_node로 조회해 "
            "원인(환경·드라이버·메모리·파라미터 등)과 해결 방법을 한국어로 정리해 주세요."
        )

    @mcp.prompt(name="node-health-report", title="서버 상태 점검")
    def node_health_report() -> str:
        """모든 서버의 상태를 점검합니다."""
        return (
            "list_nodes로 BADAMOA의 모든 서버를 조회하고, 오프라인 서버, 디스크 여유가 10% 미만인 서버, "
            "GPU 메모리가 거의 찬 서버를 찾아 표로 정리해 주세요. 온라인 서버마다 system.info 작업을 "
            "실행해(run_job → wait_for_job) 드라이버·GPU 정보도 함께 확인해 주세요."
        )

    # Building the app creates the session manager; we mount only the transport endpoint.
    mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        # The Hub is reached by LAN address and every request needs a bearer token,
        # so Host-header pinning (meant for unauthenticated localhost servers) is off.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    return mcp, BearerGuard(StreamableHTTPASGIApp(mcp.session_manager), hub)


def _origin(ctx: Context) -> str | None:
    headers = ctx.headers or {}
    host = headers.get("host")
    if not host:
        return None
    scheme = headers.get("x-forwarded-proto", "http")
    return f"{scheme}://{host}"
