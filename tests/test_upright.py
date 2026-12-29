"""Photos stored on their side (EXIF) are shown, measured and labelled the way people see them, also those registered
before the Hub knew."""

from __future__ import annotations

import io
import shutil

import pytest
from PIL import Image
from sqlalchemy import update
from test_modules import call, ended, install, start, until
from test_training import _wait, hub  # noqa: F401 (fixture)

from badamoa.hub import upright
from badamoa.hub.catalog_models import Item
from badamoa.hub.config import HubSettings
from badamoa.hub.db import Database
from badamoa.node import importer


def _photo(path, orientation=None, size=(320, 180), quality=95):
    """Red on top and blue below as people see it, stored as ``orientation`` says."""
    seen = Image.new("RGB", size, (220, 20, 20))
    seen.paste((20, 20, 220), (0, size[1] // 2, *size))
    back = {6: Image.Transpose.ROTATE_90, 8: Image.Transpose.ROTATE_270, 3: Image.Transpose.ROTATE_180}
    stored = seen.transpose(back[orientation]) if orientation else seen
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    path.parent.mkdir(parents=True, exist_ok=True)
    stored.save(path, quality=quality, exif=exif)
    return path


def _is_right_way_up(data: bytes, size) -> bool:
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        top, below = rgb.getpixel((rgb.width // 2, 5)), rgb.getpixel((rgb.width // 2, rgb.height - 5))
        return (rgb.width > rgb.height) == (size[0] > size[1]) and top[0] > 150 > top[2] and below[2] > 150 > below[0]


@pytest.mark.parametrize("orientation", [None, 3, 6, 8])
def test_as_people_see_it(tmp_path, orientation):
    path = _photo(tmp_path / "a.jpg", orientation)
    with Image.open(path) as image:
        assert image.size == ((180, 320) if orientation in (6, 8) else (320, 180))
        width, height, thumb = importer.seen(image)
    assert (width, height) == (320, 180) and _is_right_way_up(thumb, (320, 180))
    said = importer.look_again([str(path), str(tmp_path / "gone.jpg")])
    assert list(said["turned"]) == ([str(path)] if orientation else [])
    assert said["unreadable"] == [str(tmp_path / "gone.jpg")]


def _import(hub, root):  # noqa: F811
    project = hub.post("/api/projects", json={"name": "사진"}).json()["id"]
    body = {"node_id": hub.node_id, "path": str(root), "dataset": "photos", "version": "v1", "classes": ["car", "person"]}
    return _wait(hub, hub.post(f"/api/projects/{project}/imports", json=body).json()["id"])["result"]["release_id"]


def _shown(hub, release_id):  # noqa: F811
    items = hub.get(f"/api/releases/{release_id}/items").json()["items"]
    upright = lambda i: _is_right_way_up(hub.get(i["thumb_url"]).content, (320, 180))  # noqa: E731
    return {i["file_name"]: (i["width"], i["height"], upright(i)) for i in items}


def test_old_and_new_ones_are_shown_upright_everywhere(hub, tmp_path):  # noqa: F811
    root = tmp_path / "photos"
    for name, orientation in (("plain", None), ("side", 6), ("other", 8), ("over", 3), ("gone", 6)):
        _photo(root / f"{name}.jpg", orientation, quality=80 if name == "gone" else 95)  # each a file of its own
    release_id = _import(hub, root)
    right = {f"{n}.jpg": (320, 180, True) for n in ("plain", "side", "other", "over", "gone")}
    assert _shown(hub, release_id) == right

    # ---- as a Hub before had them registered: as they lie on the disk
    settings = HubSettings(home=hub.hub_home)
    database = Database(f"sqlite:///{hub.hub_home / 'hub.db'}")
    from badamoa.hub.catalog import storage_for

    storage = storage_for(str(settings.storage_dir))
    with database.session() as db:
        for name, size in (("side", (180, 320)), ("other", (180, 320)), ("over", (320, 180)), ("gone", (180, 320))):
            with Image.open(root / f"{name}.jpg") as image:
                raw = io.BytesIO()
                image.thumbnail((256, 256))
                Image.frombytes("RGB", image.size, image.convert("RGB").tobytes()).save(raw, "WEBP")
            values = {"width": size[0], "height": size[1], "thumb_key": storage.put_blob(raw.getvalue())}
            db.execute(update(Item).where(Item.file_name == f"{name}.jpg").values(**values))
        db.execute(update(Item).values(thumb_v=1))
    away = tmp_path / "away.jpg"
    shutil.move(root / "gone.jpg", away)
    assert _shown(hub, release_id)["side.jpg"] == (180, 320, False)
    assert upright.look(database, settings, hub.node_id) == 3
    now = _shown(hub, release_id)
    assert {k: v for k, v in now.items() if k != "gone.jpg"} == {k: v for k, v in right.items() if k != "gone.jpg"}
    assert now["gone.jpg"][:2] == (180, 320)  # its disk is not there: asked again another time
    shutil.move(away, root / "gone.jpg")
    assert upright.start(database, settings) == 1
    until(lambda: _shown(hub, release_id), lambda found: found == right)
    assert upright.look(database, settings, hub.node_id) == 0  # nothing left to look at

    # ---- a module is given, and its screen shown, the same
    install(hub)
    sizes = tmp_path / "sizes"
    run_id = start(hub, release_id, sizes=str(sizes))
    assert ended(hub, run_id)["state"] == "done"
    assert set(sizes.read_text().split()) == {"320x180"}
    assert {(i["w"], i["h"]) for i in call(hub, "runs.images", id=run_id)["items"]} == {(320, 180)}
