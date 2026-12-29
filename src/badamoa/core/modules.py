"""Modules: programs made elsewhere that a Hub installs from one file and runs on its servers.

A module file (``<name>-<version>.moamod``) is a zip with ``module.toml`` on top. BADAMOA and a module never
import each other: what passes between them is the files, the ``@@module `` lines on standard output and the
messages of the module's screen, as the module contract says (docs/MODULES.md). The Hub reads the declaration
and the screen's files; the module's code runs only on the servers, in its own environment.
"""

from __future__ import annotations

import re
import stat
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

from pydantic import BaseModel, Field, ValidationError

from badamoa.core import templates

MANIFEST = "module.toml"
CONTRACT = 1  # the contract this BADAMOA knows; a module written for another one is not switched on
KINDS = ("labeler",)
ENTRYPOINTS = ("describe", "run")
SUFFIX = ".moamod"
MAX_FILE_BYTES = 8 * 1024**3  # the file as uploaded
MAX_UNPACKED_BYTES = 16 * 1024**3
MAX_ENTRIES = 200_000
MAX_MANIFEST_BYTES = 1024**2
_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{1,30}$")


class ModuleError(ValueError):
    """The file cannot be installed; the message is shown to whoever uploads it."""


class ModuleEnvironment(BaseModel):
    requirements: list[str] = Field(default_factory=list)
    python: str = "3.12"
    torch: bool = False


class ModuleScreen(BaseModel):
    entry: str = ""  # the page's path in the file; empty: BADAMOA's own simple screen


class ModuleManifest(BaseModel):
    contract: int
    name: str
    title: str = ""
    version: str
    description: str = ""
    kind: str = "labeler"
    license: str = ""
    environment: ModuleEnvironment = Field(default_factory=ModuleEnvironment)
    entrypoints: dict[str, str] = Field(default_factory=dict)
    screen: ModuleScreen = Field(default_factory=ModuleScreen)


def why_not(contract: Any, kind: str = "labeler") -> str:
    """Why a module cannot be switched on here, or "" when it can."""
    if contract != CONTRACT:
        return (
            f"이 모듈은 모듈 규격 {contract}번으로 만들어졌고, 이 MOA는 {CONTRACT}번만 압니다. "
            "규격이 맞는 모듈을 올리거나 MOA를 업데이트하세요."
        )
    if kind not in KINDS:
        return f"이 MOA가 모르는 종류({kind})의 모듈입니다. MOA를 업데이트하세요."
    return ""


def _plain(name: str) -> str:
    return PurePosixPath(name).as_posix()


def _check_entries(archive: zipfile.ZipFile) -> list[str]:
    """The file names of an archive that is safe to unpack: nothing outside the folder, no links, not endless."""
    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES:
        raise ModuleError(f"압축 파일에 든 파일이 너무 많습니다 ({len(infos):,}개).")
    if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
        raise ModuleError(f"압축을 풀면 {MAX_UNPACKED_BYTES // 1024**3} GB를 넘습니다.")
    seen: set[str] = set()
    names = []
    for info in infos:
        name = info.filename
        parts = PurePosixPath(name).parts
        if not name or name.startswith("/") or "\\" in name or ":" in name or ".." in parts or "\0" in name:
            raise ModuleError(f"압축 파일에 허용되지 않는 경로가 있습니다: {name!r}")
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ModuleError(f"압축 파일에 링크나 특수 파일이 있습니다: {name}")
        if info.flag_bits & 0x1:
            raise ModuleError("암호가 걸린 압축 파일은 쓸 수 없습니다.")
        if info.is_dir():
            continue
        if _plain(name) in seen:
            raise ModuleError(f"압축 파일에 같은 이름의 파일이 두 번 있습니다: {name}")
        seen.add(_plain(name))
        names.append(_plain(name))
    return names


def parse_manifest(text: str, names: list[str] | None = None) -> ModuleManifest:
    """The declaration, checked. ``names``: the files beside it, which its entry points and screen must be among.

    A module for another contract is read only as far as what it is called: the rest may mean something else there."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ModuleError(f"{MANIFEST}을 읽을 수 없습니다: {e}") from e
    if not isinstance(data.get("contract"), int) or isinstance(data.get("contract"), bool):
        raise ModuleError(f"{MANIFEST}에 contract 번호가 없습니다 (예: contract = {CONTRACT}).")
    known = not why_not(data["contract"], str(data.get("kind") or "labeler"))
    if not known:
        data = {k: data[k] for k in ("contract", "name", "title", "version", "description", "kind") if k in data}
    try:
        manifest = ModuleManifest(**data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:5])
        raise ModuleError(f"{MANIFEST}의 형식이 맞지 않습니다: {problems}") from e
    if not _NAME_RE.match(manifest.name):
        raise ModuleError("name은 영문 소문자로 시작하고 소문자 · 숫자 · `-`로 2~31자여야 합니다 (예: my-labeler).")
    manifest.version = manifest.version.strip()
    if not manifest.version or len(manifest.version) > 32:
        raise ModuleError("version을 32자 이내로 적어 주세요 (예: 1.0.0).")
    manifest.title = manifest.title.strip()[:64] or manifest.name
    if not known:
        return manifest
    try:
        templates._check_requirements(manifest.environment.requirements)
    except templates.TemplateError as e:
        raise ModuleError(str(e)) from e
    for kind in ENTRYPOINTS:
        command = manifest.entrypoints.get(kind, "")
        if not command.strip():
            raise ModuleError(f"[entrypoints]에 {kind} 명령이 필요합니다.")
        if "{config}" not in command:
            raise ModuleError(f"{kind} 명령에 설정 파일이 들어갈 자리 {{config}}가 없습니다.")
        script = templates.entry_script(command)
        if names is not None and script and _plain(script.replace("\\", "/")) not in names:
            raise ModuleError(f"{kind} 명령이 실행하는 {script}이(가) 모듈 파일에 없습니다.")
    entry = manifest.screen.entry.strip()
    if entry:
        entry = _plain(entry)
        if entry.startswith("/") or ".." in PurePosixPath(entry).parts or not entry.lower().endswith((".html", ".htm")):
            raise ModuleError(f"screen.entry '{entry}'은 모듈 파일 안의 html 경로여야 합니다.")
        if names is not None and entry not in names:
            raise ModuleError(f"screen.entry가 가리키는 {entry}이(가) 모듈 파일에 없습니다.")
    manifest.screen.entry = entry
    return manifest


def read(source: Path | IO[bytes]) -> ModuleManifest:
    """The declaration inside a module file; refuses one that is not safe to unpack. Reads only the list of
    files and ``module.toml``: the file may be hundreds of MB."""
    try:
        with zipfile.ZipFile(source) as archive:
            names = _check_entries(archive)
            if MANIFEST not in names:
                raise ModuleError(f"압축 파일의 맨 위에 {MANIFEST}이 없습니다. 모듈 파일({SUFFIX})이 맞는지 확인하세요.")
            if archive.getinfo(MANIFEST).file_size > MAX_MANIFEST_BYTES:
                raise ModuleError(f"{MANIFEST}이 너무 큽니다.")
            return parse_manifest(archive.read(MANIFEST).decode("utf-8"), names)
    except zipfile.BadZipFile as e:
        raise ModuleError(f"모듈 파일({SUFFIX})이 아니거나 파일이 깨졌습니다.") from e
    except (UnicodeDecodeError, KeyError) as e:
        raise ModuleError(f"{MANIFEST}을 읽을 수 없습니다. UTF-8로 저장했는지 확인하세요.") from e


def unpack(source: Path, target: Path) -> None:
    """Unpack a module file into an empty folder (checked again: the node trusts no file it was sent)."""
    read(source)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for info in archive.infolist():
            path = Path(archive.extract(info, target))
            mode = info.external_attr >> 16
            if path.is_file() and mode & 0o100:  # programs the module brings along stay runnable
                path.chmod(0o755)
