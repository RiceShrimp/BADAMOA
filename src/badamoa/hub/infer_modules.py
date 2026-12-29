"""추론 with the models of 오토라벨 modules (docs/MODULES.md): what a module said it has (``describe``) is offered beside
the trained models, and each look is one ``run`` of it over the inputs. The contract is used as it is: a module knows
nothing of being kept on, so it is started for every look, and that is said on the screen.

``what``: ``module:<module>:<its model's id>``. A model that finds what is written (``text``) is given the words
separated by commas; each is a class.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from . import modules, registry, services
from .config import HubSettings
from .models import Node, User
from .module_models import Module, ModuleDescription
from .services import ServiceError

MAX_WORDS = 50


def _split(what: str) -> tuple[str, str]:
    _, _, rest = what.partition(":")
    name, _, model = rest.partition(":")
    return name, model


def words_of(text: str) -> list[str]:
    return list(dict.fromkeys(w for w in (" ".join(p.split()) for p in text.split(",")) if w))[:MAX_WORDS]


def _on(db: Session) -> list[Module]:
    return [m for m in db.scalars(select(Module).where(Module.enabled.is_(True))) if not modules.problem(m)]


def _said(db: Session, row: Module) -> list[tuple[str, dict[str, Any]]]:
    """What this file of the module said on each server: (server, its description)."""
    query = select(ModuleDescription).where(ModuleDescription.module == row.name, ModuleDescription.blob == row.blob)
    return [(d.node_id, d.description) for d in db.scalars(query) if d.description]


def list_models(db: Session, settings: HubSettings, user: User) -> list[dict[str, Any]]:
    """The models of the modules that are on. One no server was asked about yet is asked now, and listed next time."""
    out = []
    for row in _on(db):
        said = _said(db, row)
        if not said:
            _ask(db, settings, user, row)
        seen: set[str] = set()
        for _, description in said:
            for model in description.get("models") or []:
                if isinstance(model, dict) and str(model.get("id")) not in seen:
                    seen.add(str(model.get("id")))
                    out.append(_ref(row, model, ""))
    return out


def _ask(db: Session, settings: HubSettings, user: User, row: Module) -> None:
    for node in db.scalars(select(Node).where(Node.enabled.is_(True)).order_by(Node.name)):
        if services.node_status(node, settings) == "online" and not modules._why_not_there(node, settings):
            try:
                modules._call_describe(db, settings, user, row, {"server": node.id})
            except ServiceError:
                continue
            return


def _ref(row: Module, model: dict[str, Any], words: str) -> dict[str, Any]:
    text = model.get("kind") == "text"
    classes = sorted(model.get("classes") or [], key=lambda c: c.get("id", 0))
    name = str(model.get("name") or model.get("id"))
    return {
        "what": f"module:{row.name}:{model.get('id')}",
        "id": str(model.get("id")),
        "name": name + ("" if model.get("ready", True) else " (처음 쓸 때 받음)"),
        "version": 0,
        "task": "detect",
        "arch": "",
        "library": row.title,
        "aliases": [],
        "project": None,
        "classes": words_of(words) if text else [str(c.get("name")) for c in classes],
        "mode": "module",
        "why": "",
        "text": text,
        "deleted": False,
    }


def model_ref(db: Session, spec: dict[str, Any]) -> dict[str, Any]:
    """A look's model as the screen shows it, also when its module was turned off or taken out since."""
    name, wanted = _split(spec["what"])
    row = db.scalar(select(Module).where(Module.name == name))
    words = str(spec.get("words") or "")
    model = _model(db, row, wanted) if row is not None else None
    if row is None or model is None:
        gone = _ref(row, {"id": wanted}, words) if row is not None else None
        nothing = {"arch": "", "library": "", "aliases": [], "project": None, "classes": words_of(words), "text": False}
        base = gone or {"what": spec["what"], "id": wanted, "name": wanted, "version": 0, "task": "detect", **nothing}
        return {**base, "mode": "", "why": "모듈이 빠졌거나 이 모델이 없습니다.", "deleted": True}
    ref = _ref(row, model, words)
    off = not row.enabled or modules.problem(row)
    return {**ref, "mode": "", "why": "모듈이 꺼져 있습니다."} if off else ref


def _model(db: Session, row: Module, wanted: str, node_id: str = "") -> dict[str, Any] | None:
    for where, description in _said(db, row):
        if node_id and where != node_id:
            continue
        for model in description.get("models") or []:
            if isinstance(model, dict) and str(model.get("id")) == wanted:
                return model
    return None


def clean(db: Session, what: str, words: str) -> dict[str, Any]:
    name, wanted = _split(what)
    row = modules._usable(db, name)
    model = _model(db, row, wanted)
    if model is None:
        raise ServiceError(404, "모듈에 그런 모델이 없습니다. 목록을 새로 고친 뒤 다시 고르세요.")
    if model.get("kind") != "text":
        return {"what": what}
    if not words_of(words):
        raise ServiceError(400, "이 모델은 단어로 찾습니다. 찾을 것을 적으세요 (예: car, person).")
    return {"what": what, "words": ", ".join(words_of(words))}


def why_not(db: Session, settings: HubSettings, what: str, node: Node) -> str:
    name, wanted = _split(what)
    row = db.scalar(select(Module).where(Module.name == name))
    if row is None or not row.enabled:
        return "모듈이 꺼져 있습니다"
    why = modules._why_not_there(node, settings)
    if why:
        return why
    return "" if _model(db, row, wanted, node.id) else "이 서버에 모듈의 모델을 아직 물어보지 않았습니다"


def memory_for(db: Session, what: str, node: Node) -> float:
    """MB of GPU memory its model takes, as the module says (``gb``)."""
    name, wanted = _split(what)
    row = db.scalar(select(Module).where(Module.name == name))
    model = (_model(db, row, wanted, node.id) if row is not None else None) or {}
    size = model.get("gb")
    return 1024 * (float(size) if isinstance(size, int | float) and size > 0 else 2.0) + 1024


def plan(db: Session, what: str, node: Node, gpus: int) -> tuple[dict[str, Any], str, str]:
    """The session's parameters, why it cannot be, and the role its server needs."""
    name, wanted = _split(what)
    row = modules._usable(db, name)
    model = _model(db, row, wanted, node.id)
    if model is None:
        return {}, "이 서버에는 모듈의 그 모델이 없습니다.", registry.AUTOLABELS
    said = next(description for where, description in _said(db, row) if where == node.id)
    settings = {s["key"]: s.get("default") for s in said.get("settings") or [] if isinstance(s, dict) and s.get("key")}
    params = {
        "mode": "module",
        "module": {
            "name": row.name,
            "title": row.title,
            "version": row.version,
            "sha256": row.blob,
            "entrypoint": modules._manifest(row).entrypoints["run"],
            "model": wanted,
            "text": model.get("kind") == "text",
            "settings": settings,
        },
        "classes": _ref(row, model, "")["classes"],
        "environment": modules._environment(db, row),
    }
    return params, "", registry.AUTOLABELS
