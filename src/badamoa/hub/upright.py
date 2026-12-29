"""Photos stored on their side. A camera held upright often writes the picture lying down with a note (EXIF) how to
turn it; people, and the labels they draw, see it turned. Nodes from 0.124 on register width, height and thumbnail
that way. Images registered before have them as stored: this pass asks their servers which of them are turned and puts
these right, in the background, so nothing has to be registered again. ``Item.thumb_v`` 2 says an image was looked at.
"""

from __future__ import annotations

import base64
import logging
import posixpath
import threading
import time
from typing import Any

from sqlalchemy import func, or_, select, update

from . import asks, hub_storage, services
from .catalog_models import Item, StorageLocation
from .config import HubSettings
from .models import Node

log = logging.getLogger("badamoa.hub")

SINCE = (0, 124, 0)  # nodes from here on can say it
BATCH = 500  # photos asked about at once: their heads are read in well under a second
WAIT_S = 60.0  # a disk that was asleep, or a network folder
_going: dict[str, threading.Thread] = {}


def look(database: Any, settings: HubSettings, node_id: str) -> int:
    """Ask one server about its photos not looked at yet. Returns how many were turned."""
    from .catalog import storage_for

    storage = storage_for(str(settings.storage_dir))
    after = turned = 0
    while True:
        with database.session() as db:  # a read: writers are not held off by it
            if hub_storage.importing(db):
                break  # it needs the Hub and the disk more; the next pass goes on
            name = func.lower(Item.rel_path)
            rows = db.execute(
                select(Item.id, Item.rel_path, StorageLocation.root)
                .join(StorageLocation, StorageLocation.id == Item.location_id)
                .where(StorageLocation.node_id == node_id, Item.id > after, Item.thumb_v == 1)
                .where(or_(name.like("%.jpg"), name.like("%.jpeg")))
                .order_by(Item.id)
                .limit(BATCH)
            ).all()
        if not rows:
            break
        after = rows[-1][0]
        at = {item_id: posixpath.join(root, rel) for item_id, rel, root in rows}
        said = asks.ask(node_id, "upright", {"paths": sorted(set(at.values()))}, wait=WAIT_S) or {}
        unreadable = set(said.get("unreadable") or [])  # a disk not there now: asked again another time
        changes = []
        for item_id, path in at.items():
            found = (said.get("turned") or {}).get(path)
            if found:
                thumb = base64.b64decode(found[2])
                key = storage.put_blob(thumb)
                values = {"width": int(found[0]), "height": int(found[1]), "thumb_key": key, "thumb_bytes": len(thumb)}
                changes.append((item_id, values))
        with database.session() as db:
            for item_id, values in changes:
                db.execute(update(Item).where(Item.id == item_id).values(**values))
            fine = [item_id for item_id, path in at.items() if path not in unreadable]
            db.execute(update(Item).where(Item.id.in_(fine)).values(thumb_v=2))
        turned += len(changes)
        time.sleep(0.05)  # let the requests in between batches
    if turned:
        hub_storage.mark_changed()
        log.info("photos stored on their side: %d put upright", turned)
    return turned


def start(database: Any, settings: HubSettings) -> int:
    """Look at every server that is there, each in a thread of its own. Returns how many were started."""
    with database.session() as db:
        nodes = [
            node.id
            for node in db.scalars(select(Node).where(Node.enabled.is_(True)))
            if services.node_status(node, settings) == "online" and asks.answers_questions(node.agent_version or "", SINCE)
        ]

    def run(node_id: str) -> None:
        try:
            look(database, settings, node_id)
        except services.ServiceError as e:  # it went away: the next pass asks again
            log.info("photos of %s not looked at: %s", node_id, e.message)
        except Exception:  # noqa: BLE001 - likewise
            log.exception("looking at photos")

    started = 0
    for node_id in nodes:
        before = _going.get(node_id)
        if before is None or not before.is_alive():
            _going[node_id] = threading.Thread(target=run, args=(node_id,), name="upright", daemon=True)
            _going[node_id].start()
            started += 1
    return started
