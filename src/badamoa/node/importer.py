"""Register a dataset that already sits on this node, without copying it.

The node walks a YOLO or COCO detection dataset, or a classification dataset laid
out as one folder per class, hashes every image, makes a small thumbnail, and
sends the *index* (hash, size, split, labels, thumbnail) to the Hub in chunks.
The images themselves stay where they are.

Datasets of hundreds of thousands of images often sit on a network folder, where
every call per file is a round trip. Folders are listed with ``os.scandir`` (the
file type comes with the listing, so no call per image), label files are read
many at a time, and how far each step got goes to the Hub as it goes:
finding the images, reading their labels, then reading and sending the images.

A file the project holds already — the same path in the folder, size and modification time as when an earlier
import read it (a new version copied with ``rsync -a`` or ``cp -p``, the same folder again) — is not read again:
the Hub says which, and only its labels are taken anew. ``full_read`` reads every file all the same.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import queue
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from badamoa.core import image_info
from badamoa.core import tasks as task_names

from . import hidden_list

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
CHUNK = 200


def _workers() -> int:
    """Images read at once. On a network folder each read mostly waits on its round trip, so many more than the
    cores (decoding and hashing let go of the GIL); BADAMOA_IMPORT_READERS sets it on a node."""
    try:
        wanted = int(os.environ.get("BADAMOA_IMPORT_READERS") or 0)
    except ValueError:
        wanted = 0
    if wanted > 0:
        return min(wanted, 256)
    return min(64, max(16, (os.cpu_count() or 4) * 2))


WORKERS = _workers()
REPORT_EVERY_S = 5.0
# The thumbnail kept on the Hub for each image (a preview in lists; opening an image reads the original):
# 256 px WebP at quality 60 since 0.61.0, about 4 KB (320 px JPEG at 75 before, about 11 KB)
THUMB_SIDE = 256
THUMB_QUALITY = 60
# Label files read (and files looked at) at once: each is a small read, so on a network folder the round trip is
# most of the time.
LABEL_READERS = 64
SAME_PAGE = 2000  # files the Hub is asked about at once: which it holds unchanged
PROGRESS_EVERY_S = 2.0  # how often the Hub hears how far finding images and reading labels got
LOG_EVERY_S = 30.0  # and the job's log

# A step's progress: (step, done, total). Steps: "find" (images found so far, total 0), "labels" (label files read).
Report = Callable[[str, int, int], None]


def _quiet(step: str, done: int, total: int) -> None:
    """No one to tell (tests, scans outside a job)."""


@dataclass
class Entry:
    """One image found in the dataset, before it is read."""

    path: Path
    split: str = ""
    # labelled | background (nothing to find in it) | unlabelled (nobody has labelled it yet)
    state: str = "background"
    boxes: list[list[float]] = field(default_factory=list)
    # a picture taken from a video (``video``): which one, and when in it (milliseconds)
    camera: str = ""
    frame_ms: int | None = None
    info: dict[str, Any] = field(default_factory=dict)  # what the folder's list says of it (``image_info``)
    # places to hide the folder's list has for it (``hidden_list``): [class name or None, cx, cy, w, h] each
    hidden: list[list[Any]] | None = None


@dataclass
class Scan:
    format: str
    classes: list[str]
    entries: list[Entry]
    # Keypoint (pose) datasets: {"count": K, "names": [...], "skeleton": [[a, b], ...]} (0-based pairs)
    keypoints: dict[str, Any] | None = None
    # split folders as the folder itself writes them, for images reached through a link: (where it is, "images/train")
    folders: list[tuple[Path, str]] = field(default_factory=list)


# COCO's 17 body keypoints: the names and limbs used when a dataset gives none for 17 points.
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip
COCO_SKELETON = [
    [15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7],
    [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6],
]  # fmt: skip


def keypoint_info(count: int, names: list[str] | None = None, skeleton: list[list[int]] | None = None) -> dict[str, Any]:
    names = [str(n) for n in names or []][:count]
    if not names and count == 17:
        names, skeleton = COCO_KEYPOINTS, skeleton or COCO_SKELETON
    names += [str(i + 1) for i in range(len(names), count)]
    pairs = [[int(a), int(b)] for a, b in skeleton or [] if 0 <= int(a) < count and 0 <= int(b) < count]
    return {"count": count, "names": names, "skeleton": pairs}


# ---- YOLO ----------------------------------------------------------------------


def parse_yolo_yaml(text: str) -> dict[str, Any]:
    """Read the handful of keys a YOLO data.yaml uses (no YAML dependency on nodes)."""
    data: dict[str, Any] = {}
    names: dict[int, str] | list[str] | None = None
    in_names = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if in_names and (line.startswith((" ", "\t", "-"))):
            item = line.strip()
            if item.startswith("-"):
                assert isinstance(names, list)
                names.append(item[1:].strip().strip("'\""))
            elif ":" in item:
                key, value = item.split(":", 1)
                if not isinstance(names, dict):
                    names = {}
                names[int(key.strip())] = value.strip().strip("'\"")
            continue
        in_names = False
        if ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if key == "names":
            if value.startswith("["):
                names = [v.strip().strip("'\"") for v in value.strip("[]").split(",") if v.strip()]
            elif value.startswith("{"):
                pairs = [p.split(":", 1) for p in value.strip("{}").split(",") if ":" in p]
                names = {int(k.strip()): v.strip().strip("'\"") for k, v in pairs}
            else:
                names, in_names = [], True
        elif key in ("path", "train", "val", "test"):
            data[key] = value.strip("'\"")
        elif key == "kpt_shape" and value.startswith("["):
            try:
                data["kpt_shape"] = [int(v) for v in value.strip("[]").split(",") if v.strip()]
            except ValueError:
                pass
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    data["names"] = names or []
    return data


def _is_image(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_SUFFIXES


def _images_under(directory: Path, report: Report = _quiet, found_before: int = 0) -> list[Path]:
    """Every image under ``directory``, in order. Listed with ``os.scandir``: no call per file, which on a
    network folder of hundreds of thousands of images is the difference between minutes and an hour.
    Linked folders are followed, each folder once. ``found_before``: images other folders gave, for the count."""
    found: list[str] = []
    folders, visited = [str(directory)], set()
    while folders:
        folder = folders.pop()
        try:
            st = os.stat(folder)
            if (st.st_dev, st.st_ino) in visited:
                continue
            visited.add((st.st_dev, st.st_ino))
            with os.scandir(folder) as listing:
                entries = list(listing)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir():
                    folders.append(entry.path)
                elif _is_image(entry.name):
                    found.append(entry.path)
            except OSError:
                continue
        report("find", found_before + len(found), 0)
    return sorted(Path(f) for f in found)


def _yolo_label_path(image: Path, tops: tuple[Path, ...] = ()) -> Path:
    """Where an image's label file is: in the ``labels`` folder that mirrors its ``images`` folder
    (images/train/a.jpg → labels/train/a.txt, train/images/a.jpg → train/labels/a.txt), else beside it
    (train/a.jpg → train/a.txt). Only an ``images`` folder inside the dataset (under one of ``tops``) counts:
    one above it (D:/images/my-set/train/a.jpg) is not the dataset's."""
    parts = list(image.parts)
    # the folder chosen may itself be the images folder (labels beside it: data/images + data/labels)
    inside = next((len(top.parts) - (top.name == "images") for top in tops if image.is_relative_to(top)), 0)
    for i in range(len(parts) - 2, inside - 1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


DIGITS = 5  # places a label's numbers are kept to


def _digits(root: Path) -> int:
    """Six for a download of MOA's own (its ``files.csv`` says so): a module's labels are kept to six places, and the
    same labels have to come back from it. Any other folder is read as ever, or its fingerprints would change."""
    try:
        with (root / "files.csv").open(encoding="utf-8-sig") as f:
            return 6 if f.readline().strip() == "split,file,sha256,registered_path" else DIGITS
    except (OSError, ValueError):
        return DIGITS


def _clamp(v: float, digits: int = DIGITS) -> float:
    return round(min(1.0, max(0.0, v)), digits)


def _read_yolo_label(
    path: Path, kpt_shape: list[int] | None = None, as_is: bool = False, digits: int = DIGITS
) -> tuple[str, list[list[float]]]:
    """Boxes of a YOLO label file: [class, cx, cy, w, h], then an outline (segmentation) or keypoints (pose).

    ``as_is`` (a task a team named): the box, then every value after it exactly as written —
    nothing is taken for an outline, cut off or moved into 0..1.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return "unlabelled", []  # no label file: background or not labelled yet, by the import's rule (settle)
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            raw = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if as_is:
            boxes.append([cls, *(_clamp(v, digits) for v in raw[:4]), *raw[4:]])
            continue
        if kpt_shape:  # pose: box, then K points of (x, y) or (x, y, visibility)
            count, dims = kpt_shape[0], (kpt_shape[1] if len(kpt_shape) > 1 else 3)
            points = raw[4:]
            keypoints: list[float] = []
            for k in range(count):
                x, y = (points[k * dims], points[k * dims + 1]) if len(points) >= (k + 1) * dims else (0.0, 0.0)
                seen = points[k * dims + 2] if dims >= 3 and len(points) >= (k + 1) * dims else (2.0 if x or y else 0.0)
                keypoints += [_clamp(x), _clamp(y), float(int(seen))]
            boxes.append([cls, *(_clamp(v, digits) for v in raw[:4]), *keypoints])
            continue
        values = [_clamp(v) for v in raw]
        if len(values) >= 6 and len(values) % 2 == 0:
            # A segmentation label: the outline as x1 y1 x2 y2 …. Stored as its box followed by the outline.
            xs, ys = values[0::2], values[1::2]
            box = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
            boxes.append([cls, *(round(v, 5) for v in box), *values])
        else:
            boxes.append([cls, *(_clamp(v, digits) for v in raw[:4])])
    return ("labelled" if boxes else "background"), boxes


def scan_yolo(root: Path, as_is: bool = False, report: Report = _quiet) -> Scan:
    """``as_is``: label values kept as written (see ``_read_yolo_label``)."""
    yaml_files = [p for p in (root / "data.yaml", root / "dataset.yaml") if p.is_file()] or sorted(root.glob("*.yaml"))
    config = parse_yolo_yaml(yaml_files[0].read_text(encoding="utf-8", errors="replace")) if yaml_files else {}
    base = root / config["path"] if config.get("path") and not Path(config["path"]).is_absolute() else root
    if config.get("path") and Path(config["path"]).is_absolute() and Path(config["path"]).is_dir():
        base = Path(config["path"])

    split_dirs: list[tuple[str, Path]] = []
    folders: list[tuple[Path, str]] = []
    for key in ("train", "val", "test"):
        if config.get(key):
            # (a linked folder is not followed: the labels beside it here are this dataset's, not those where it leads)
            candidate = Path(os.path.normpath(base / config[key]))
            if not candidate.is_dir():
                candidate = Path(os.path.normpath(root / config[key]))
            if candidate.is_dir():
                split_dirs.append((key, candidate))
                if not Path(config[key]).is_absolute():
                    folders.append((candidate, Path(config[key]).as_posix()))
    if not split_dirs:
        images = root / "images" if (root / "images").is_dir() else root
        # Folder names decide the split; COCO-style names such as "train2017" count too.
        named = [(_split_from_name(d.name), d) for d in sorted(images.iterdir()) if d.is_dir() and _split_from_name(d.name)]
        nested = [
            (_split_from_name(d.name), d / "images")
            for d in sorted(root.iterdir())
            if d.is_dir() and _split_from_name(d.name) and (d / "images").is_dir()
        ]
        split_dirs = named or nested or [("", images)]

    kpt_shape = config.get("kpt_shape") or None
    images: list[tuple[str, Path]] = []
    for split, directory in split_dirs:
        images += [(split, image) for image in _images_under(directory, report, len(images))]
    report("find", len(images), 0)
    # the dataset's own folders: an "images" folder above them is not where its labels are
    tops = tuple(dict.fromkeys((root, root.resolve(), base.resolve())))
    listings = _Listings()
    digits = _digits(root)
    # A folder of images that is a link, with no labels for it in this dataset: those where it leads are read
    elsewhere = [
        (os.path.join(folder, ""), folder.resolve())
        for _, folder in split_dirs
        if folder.resolve() != folder and not _yolo_label_path(folder / "x.jpg", tops).parent.is_dir()
    ]

    def read(pair: tuple[str, Path]) -> Entry:
        split, image = pair
        label = _yolo_label_path(image, tops)
        for here, there in elsewhere:
            if str(image).startswith(here):
                label = _yolo_label_path(there / str(image)[len(here) :])
        state, boxes = _read_yolo_label(label, kpt_shape, as_is, digits)
        beside = image.with_suffix(".txt")
        if state == "unlabelled" and label != beside and listings.has(beside):
            # no labels folder for it, but a label file next to it (images/train/a.jpg + images/train/a.txt)
            state, boxes = _read_yolo_label(beside, kpt_shape, as_is, digits)
        return Entry(path=image, split=split, state=state, boxes=boxes)

    entries = []
    with ThreadPoolExecutor(LABEL_READERS) as pool:
        for entry in _ordered(pool, read, images, LABEL_READERS * 8):
            entries.append(entry)
            if len(entries) % 500 == 0:
                report("labels", len(entries), len(images))
    report("labels", len(entries), len(images))

    classes = list(config.get("names") or [])
    if not classes and (root / "classes.txt").is_file():
        classes = [line.strip() for line in (root / "classes.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    top = max((int(b[0]) for e in entries for b in e.boxes), default=-1)
    classes += [f"class_{i}" for i in range(len(classes), top + 1)]
    keypoints = keypoint_info(kpt_shape[0]) if kpt_shape else None
    return Scan(format="yolo", classes=classes, entries=entries, keypoints=keypoints, folders=folders)


# ---- COCO ----------------------------------------------------------------------


def _coco_files(root: Path) -> list[Path]:
    found = []
    for path in sorted([*root.glob("*.json"), *(root / "annotations").glob("*.json")]):
        if path.name in (hidden_list.NAME, *image_info.NAMES):  # lists any layout may come with
            continue
        try:
            with path.open(encoding="utf-8") as f:
                head = f.read(4096)
        except OSError:
            continue
        if '"images"' in head or '"annotations"' in head or '"categories"' in head or path.stat().st_size > 4096:
            found.append(path)
    return found


def _split_from_name(name: str) -> str:
    low = name.lower()
    for alias, split in SPLIT_ALIASES.items():
        if re.search(rf"(^|[^a-z]){alias}([^a-z]|$)", low):
            return split
    return ""


def _polygon_area(points: list[float]) -> float:
    xs, ys = points[0::2], points[1::2]
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs)))) / 2


def _coco_outline(segmentation: Any, width: float, height: float) -> list[float]:
    """The outline of a COCO annotation as normalised x1, y1, x2, y2, …; empty when there is none.

    An object drawn as several polygons keeps its largest one; RLE masks are not read.
    """
    if not isinstance(segmentation, list):
        return []
    polygons = [p for p in segmentation if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0]
    if not polygons:
        return []
    largest = max(polygons, key=_polygon_area)
    return [round(min(1.0, max(0.0, float(v) / (width if n % 2 == 0 else height))), 5) for n, v in enumerate(largest)]


class _Listings:
    """Which files a folder holds, listed once: looking a name up costs nothing after that."""

    def __init__(self) -> None:
        self.folders: dict[Path, set[str]] = {}
        self.lock = threading.Lock()  # asked from many threads at once: a big folder is listed once, not by each

    def has(self, path: Path) -> bool:
        names = self.folders.get(path.parent)
        if names is None:
            with self.lock:
                names = self.folders.get(path.parent)
                if names is None:
                    try:
                        with os.scandir(path.parent) as listing:
                            names = {e.name for e in listing if not e.is_dir()}
                    except OSError:
                        names = set()
                    self.folders[path.parent] = names
        return path.name in names


def scan_coco(root: Path, report: Report = _quiet) -> Scan:
    categories: dict[int, str] = {}
    keypoints: dict[str, Any] | None = None
    parsed = []
    for path in _coco_files(root):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(data, dict) or "images" not in data:
            continue
        for cat in data.get("categories", []):
            categories[int(cat["id"])] = str(cat.get("name", cat["id"]))
            if cat.get("keypoints") and keypoints is None:  # 1-based limbs in COCO
                pairs = [[int(a) - 1, int(b) - 1] for a, b in cat.get("skeleton") or []]
                keypoints = keypoint_info(len(cat["keypoints"]), list(cat["keypoints"]), pairs)
        parsed.append((path, data))
    class_ids = sorted(categories)
    index = {cid: i for i, cid in enumerate(class_ids)}

    entries = []
    listings = _Listings()
    digits = _digits(root)
    total = sum(len(data["images"]) for _, data in parsed)
    looked = 0
    for path, data in parsed:
        split = _split_from_name(path.stem)
        boxes_by_image: dict[Any, list[list[float]]] = {}
        sizes = {img["id"]: (img.get("width") or 0, img.get("height") or 0) for img in data["images"]}
        for ann in data.get("annotations", []):
            w, h = sizes.get(ann.get("image_id"), (0, 0))
            bbox = ann.get("bbox")
            if not w or not h or not bbox or ann.get("category_id") not in index:
                continue
            x, y, bw, bh = (float(v) for v in bbox[:4])
            box = [index[ann["category_id"]], (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
            row = [box[0], *(_clamp(v, digits) for v in box[1:])]
            if keypoints:  # pose: the points (x, y, visibility), as fractions of the image
                points = list(ann.get("keypoints") or [])
                extra: list[float] = []
                for k in range(keypoints["count"]):
                    x, y, seen = (points[k * 3 : k * 3 + 3] + [0, 0, 0])[:3]
                    extra += [_clamp(float(x) / w), _clamp(float(y) / h), float(int(seen))]
            else:  # kept only in segmentation projects; a detection project uses the box
                extra = _coco_outline(ann.get("segmentation"), w, h)
            boxes_by_image.setdefault(ann["image_id"], []).append([*row, *extra])
        for img in data["images"]:
            name = img["file_name"]
            candidates = [root / name, root / "images" / name, root / "images" / split / name, root / split / name]
            candidates += [root / f"{split}2017" / name, path.parent / name, root / Path(name).name]
            image = next((c for c in candidates if listings.has(c)), None)
            looked += 1
            if looked % 500 == 0:
                report("labels", looked, total)
            if image is None:
                continue
            boxes = boxes_by_image.get(img["id"], [])
            state = "labelled" if boxes else "background"
            entries.append(Entry(path=image, split=split, state=state, boxes=boxes))
    report("labels", total, total)
    return Scan(format="coco", classes=[categories[c] for c in class_ids], entries=entries, keypoints=keypoints)


# ---- classification: one folder per class ----------------------------------------


def _class_dirs(directory: Path) -> list[Path]:
    """Sub-folders that hold images directly: the classes of an image-folder dataset."""
    return [d for d in sorted(directory.iterdir()) if d.is_dir() and _holds_images(d)]


def _holds_images(folder: Path) -> bool:
    with os.scandir(folder) as listing:
        return any(_is_image(e.name) and not e.is_dir() for e in listing)


def _images_in(folder: Path) -> list[Path]:
    """The images right in ``folder`` (not below it), in order."""
    with os.scandir(folder) as listing:
        return sorted(Path(e.path) for e in listing if _is_image(e.name) and not e.is_dir())


def _imagefolder_splits(root: Path) -> list[tuple[str, Path]]:
    """``train/<class>/…`` + ``val/<class>/…`` (split folders), or ``<class>/…`` right under the root."""
    splits = [
        (_split_from_name(d.name), d)
        for d in sorted(root.iterdir())
        if d.is_dir() and _split_from_name(d.name) and _class_dirs(d)
    ]
    if splits:
        return splits
    return [("", root)] if _class_dirs(root) else []


def scan_imagefolder(root: Path, report: Report = _quiet) -> Scan:
    """A classification dataset. Each image carries one label, written as ``[[class_id]]``."""
    splits = [(split, _class_dirs(base)) for split, base in _imagefolder_splits(root)]
    classes = sorted({d.name for _, folders in splits for d in folders})
    index = {name: i for i, name in enumerate(classes)}
    entries = []
    for split, folders in splits:
        for folder in folders:
            entries += [
                Entry(path=image, split=split, state="labelled", boxes=[[index[folder.name]]])
                for image in _images_in(folder)
            ]
            report("find", len(entries), 0)
    return Scan(format="imagefolder", classes=classes, entries=entries)


def settle(found: Scan, rule: str = "auto") -> Scan:
    """Images without a label file are background (the YOLO custom), or not labelled yet: with the rule
    "unlabelled", or "auto" when no image of the folder has a label file (a folder of images to label)."""
    missing = [e for e in found.entries if e.state == "unlabelled"]
    if missing and not (rule == "unlabelled" or (rule == "auto" and len(missing) == len(found.entries))):
        for entry in missing:
            entry.state = "background"
    return found


def _names_in(found: Scan, root: Path) -> Callable[[Entry], list[str]]:
    """How a list that comes with the folder may call an image: by its path in it."""
    # as text: asking ``Path`` for every one of some hundred thousand images takes many seconds
    tops = [(os.path.join(top, ""), before) for top, before in [(root, ""), *((t, f"{s}/") for t, s in found.folders)]]

    def names(entry: Entry) -> list[str]:
        path = str(entry.path)
        return [before + path[len(top) :].replace(os.sep, "/") for top, before in tops if path.startswith(top)]

    return names


def inform(found: Scan, root: Path) -> dict[str, Any] | None:
    """Give the images what the folder's list says of them (``image_info.csv``: camera, site …). Returns what to tell
    of the list, or None when the folder has none."""
    listed = image_info.read(root)
    if listed is None:
        return None
    names = _names_in(found, root)
    return image_info.give(listed, found.entries, lambda e: [*names(e), str(e.path).replace(os.sep, "/")])


def hide(found: Scan, root: Path) -> dict[str, Any] | None:
    """Give the images the places to hide the folder lists (``hidden.json``). Returns what to tell of the list, or
    None when the folder has none."""
    listed = hidden_list.read(root)
    if listed is None:
        return None
    return hidden_list.give(listed, found.entries, _names_in(found, root))


def scan(root: Path, fmt: str = "auto", unlabelled: str = "auto", task: str = "", report: Report = _quiet) -> Scan:
    """The images and labels of a dataset folder. ``unlabelled``: see ``settle``.

    ``task``: what the dataset is labelled for. A task a team named (not Det · Seg · Kpt · Cls) keeps
    the values of its YOLO labels as written. ``report``: told how far finding images and reading labels got.
    """
    try:
        named = bool(task_names.normalize(task)) and task_names.normalize(task) not in task_names.BUILTIN
    except ValueError:
        named = False
    return settle(_scan(root, fmt, as_is=named, report=report), unlabelled)


def _entries(folder: Path) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(folder) as listing:
            return list(listing)
    except OSError:
        return []


def _labels_beside(entries: list[os.DirEntry[str]]) -> bool:
    """A YOLO label file next to an image of the same name (a.jpg + a.txt)."""
    stems = {os.path.splitext(e.name)[0] for e in entries if _is_image(e.name)}
    return any(e.name.lower().endswith(".txt") and e.name[:-4] in stems for e in entries)


def _yolo_signs(root: Path) -> bool:
    """A YOLO folder, data.yaml or not: an ``images`` or ``labels`` folder under the root or under a split folder
    (images/train, train/images), or label files next to the images (train/a.jpg + train/a.txt). Told apart
    from a classification folder (train/<class>/a.jpg), whose split folders hold class folders of images only."""
    if list(root.glob("*.yaml")):
        return True
    top = _entries(root)
    if _labels_beside(top):
        return True
    for entry in top:
        if not entry.is_dir():
            continue
        if entry.name in ("images", "labels"):
            return True
        if _split_from_name(entry.name):
            inner = _entries(Path(entry.path))
            if any(i.name in ("images", "labels") and i.is_dir() for i in inner) or _labels_beside(inner):
                return True
    return False


def _scan(root: Path, fmt: str = "auto", as_is: bool = False, report: Report = _quiet) -> Scan:
    if not root.is_dir():
        raise FileNotFoundError(f"폴더를 찾을 수 없습니다: {root}")
    looks_like_classes = not _yolo_signs(root) and not _coco_files(root) and _imagefolder_splits(root)
    if fmt == "imagefolder" or (fmt == "auto" and looks_like_classes):
        return scan_imagefolder(root, report)
    if fmt == "coco" or (fmt == "auto" and not list(root.glob("*.yaml")) and _coco_files(root)):
        result = scan_coco(root, report)
        if result.entries or fmt == "coco":
            return result
    return scan_yolo(root, as_is=as_is, report=report)


# ---- reading images and uploading ------------------------------------------------


def seen(image: Any) -> tuple[int, int, bytes]:
    """An opened image's width, height and thumbnail the way people see it: a photo stored on its side or upside down
    is turned as its EXIF says (its labels are drawn that way too)."""
    from PIL import ImageOps

    turned = image.getexif().get(0x0112, 1) if image.format == "JPEG" else 1
    width, height = image.size if turned not in (5, 6, 7, 8) else image.size[::-1]
    # JPEG: decode at 1/2 … 1/8 scale straight away, enough for a thumbnail and many times faster
    image.draft("RGB", (THUMB_SIDE, THUMB_SIDE))
    image.thumbnail((THUMB_SIDE, THUMB_SIDE))
    if turned not in (0, 1):
        image = ImageOps.exif_transpose(image) or image
    out = io.BytesIO()
    image.convert("RGB").save(out, format="WEBP", quality=THUMB_QUALITY, method=4)
    return width, height, out.getvalue()


def look_again(paths: list[str]) -> dict[str, Any]:
    """Of these registered photos, those their EXIF turns: ``path → [width, height, thumbnail]`` as people see them,
    and those that could not be read. For images registered before nodes looked at this; only the head of a photo
    that is upright is read."""
    from PIL import Image

    def look(path: str) -> list[Any] | str:
        try:
            with Image.open(path) as image:
                if image.format != "JPEG" or image.getexif().get(0x0112, 1) in (0, 1):
                    return ""
                width, height, thumb = seen(image)
        except (OSError, ValueError):
            return "unreadable"  # not there now, or not a picture any more
        return [width, height, base64.b64encode(thumb).decode()]

    with ThreadPoolExecutor(max_workers=4) as pool:
        found = dict(zip(paths, pool.map(look, paths), strict=True))
    return {
        "turned": {path: said for path, said in found.items() if isinstance(said, list)},
        "unreadable": [path for path, said in found.items() if said == "unreadable"],
    }


def describe(entry: Entry, root: Path) -> dict[str, Any] | None:
    """Hash the file, read its size, and build a thumbnail. None if it is not a readable image."""
    from PIL import Image, UnidentifiedImageError

    try:
        with open(entry.path, "rb") as f:  # its time from the open file: no second round trip on a network folder
            mtime_ns = os.fstat(f.fileno()).st_mtime_ns
            raw = f.read()
        with Image.open(io.BytesIO(raw)) as image:
            width, height, thumb = seen(image)
    except (OSError, UnidentifiedImageError, ValueError):
        return None
    try:  # as ``_relative`` has it: a link in the folder is the folder's
        rel = entry.path.relative_to(root).as_posix()
    except ValueError:
        try:
            rel = entry.path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = entry.path.as_posix()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "file_name": entry.path.name,
        "rel_path": rel,
        "width": width,
        "height": height,
        "bytes": len(raw),
        "split": entry.split,
        "state": entry.state,
        "boxes": entry.boxes,
        "thumb_b64": base64.b64encode(thumb).decode(),
        "upright": True,
        "mtime_ns": mtime_ns,
        **_more(entry),
    }


def _more(entry: Entry) -> dict[str, Any]:
    """What only some images have: the video they are from, places to hide, what a list says of them."""
    film = {"camera": entry.camera, "frame_ms": entry.frame_ms} if entry.frame_ms is not None else {}
    more = {**({"hidden": entry.hidden} if entry.hidden else {}), **({"info": entry.info} if entry.info else {})}
    return {**film, **more}


def as_registered(entry: Entry, rel: str, known: dict[str, Any]) -> dict[str, Any]:
    """A file the project holds unchanged, described from what the Hub has (no read): its labels are this scan's."""
    return {
        "sha256": known["sha256"],
        "file_name": entry.path.name,
        "rel_path": rel,
        "width": known["width"],
        "height": known["height"],
        "bytes": known["bytes"],
        "split": entry.split,
        "state": entry.state,
        "boxes": entry.boxes,
        "thumb_b64": None,  # the Hub has its thumbnail
        "mtime_ns": known["mtime_ns"],
        **_more(entry),
    }


def reader(root: Path, same: dict[str, dict[str, Any]]) -> Callable[[Entry], dict[str, Any] | None]:
    """How an entry becomes what the Hub is sent: read, or taken as registered when ``same`` holds it."""

    def read(entry: Entry) -> dict[str, Any] | None:
        if same:
            rel = _relative(entry.path, root)
            if rel in same:
                return as_registered(entry, rel, same[rel])
        return describe(entry, root)

    return read


def chunks(
    scan_result: Scan, root: Path, workers: int = WORKERS, unchanged: dict[str, dict[str, Any]] | None = None
) -> Iterator[tuple[list[dict[str, Any]], int]]:
    """Yield (items, skipped) batches of CHUNK described images, read ``workers`` at a time, in order. Files in
    ``unchanged`` ({path in the folder: what the Hub has}) are not read."""
    with ThreadPoolExecutor(max(1, workers)) as pool:
        yield from _batches(_ordered(pool, reader(root, unchanged or {}), scan_result.entries, workers * 4))


def _ordered(pool: ThreadPoolExecutor, fn: Any, items: list[Any], ahead: int) -> Iterator[Any]:
    """``pool.map`` that reads only ``ahead`` items ahead: a slow Hub must not pile thumbnails up in memory."""
    pending: deque[Any] = deque()
    for item in items:
        pending.append(pool.submit(fn, item))
        if len(pending) >= ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _batches(described: Iterator[dict[str, Any] | None]) -> Iterator[tuple[list[dict[str, Any]], int]]:
    batch: list[dict[str, Any]] = []
    skipped = 0
    for item in described:
        if item is None:
            skipped += 1
            continue
        batch.append(item)
        if len(batch) >= CHUNK:
            yield batch, skipped
            batch, skipped = [], 0
    if batch or skipped:
        yield batch, skipped


class Progress:
    """Tells the Hub how far finding images and reading labels got (every few seconds), and the log now and then.

    Reading and sending the images needs none of this: the Hub counts what it is sent."""

    WORDS = {
        "find": "이미지 찾는 중: {done:,}장",
        "labels": "라벨 읽는 중: {done:,} / {total:,}",
        "same": "바뀌지 않은 파일 찾는 중: {done:,} / {total:,}",
        "probe": "영상 살펴보는 중: {done:,} / {total:,}",
        "video": "영상 {done:,} / {total:,}",
    }

    def __init__(self, client: httpx.Client, url: str) -> None:
        self.client, self.url = client, url
        self.step, self.sent, self.logged = "", 0.0, time.monotonic()

    def __call__(self, step: str, done: int, total: int, **more: Any) -> None:
        """``more``: of a folder of videos, ``part`` (how far the videos under way are) and ``frames`` registered."""
        now = time.monotonic()
        if step == self.step and now - self.sent < PROGRESS_EVERY_S:
            return
        self.step, self.sent = step, now
        try:
            self.client.post(self.url, json={"step": step, "done": done, "total": total, **more}, timeout=15)
        except httpx.HTTPError:
            pass  # a Hub older than this, or a moment's trouble: the import goes on
        if now - self.logged >= LOG_EVERY_S:
            self.logged = now
            print(self.WORDS.get(step, step).format(done=done, total=total), flush=True)


def _relative(path: Path, root: Path) -> str:
    """A file's path in the folder as the Hub keeps it (``describe``), without asking the disk again."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _stat(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_size, st.st_mtime_ns


def _unchanged(
    client: httpx.Client, base: str, entries: list[Entry], root: Path, report: Report = _quiet
) -> dict[str, dict[str, Any]]:
    """The files the project holds unchanged — the same path in the folder, size and modification time as when an
    earlier import read them: {path: what the Hub has}. Empty when it can hold none (nothing registered with its
    time yet, "모든 파일 다시 읽기", or a Hub older than this): then every file is read."""
    try:
        first = client.post(base + "/same", json={"files": []})
    except httpx.HTTPError:
        return {}
    if first.status_code != 200 or not first.json().get("may_know"):
        return {}
    found: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(LABEL_READERS) as pool:
        for start in range(0, len(entries), SAME_PAGE):
            page = entries[start : start + SAME_PAGE]
            files: dict[str, tuple[int, int]] = {}
            for entry, st in zip(page, pool.map(lambda e: _stat(e.path), page), strict=True):
                if st is not None:
                    files[_relative(entry.path, root)] = st
            resp = client.post(base + "/same", json={"files": [[rel, size, t] for rel, (size, t) in files.items()]})
            if resp.status_code != 200:
                raise RuntimeError(f"바뀌지 않은 파일을 묻지 못했습니다 ({resp.status_code}): {resp.text[:200]}")
            for rel, (sha, width, height) in (resp.json().get("found") or {}).items():
                if rel in files:
                    size, t = files[rel]
                    found[rel] = {"sha256": sha, "width": width, "height": height, "bytes": size, "mtime_ns": t}
            report("same", start + len(page), len(entries))
    return found


def _known_paths(client: httpx.Client, base: str) -> set[str]:
    """The files the version of a resumed import holds already, page by page."""
    known: set[str] = set()
    after = ""
    while True:
        resp = client.get(base + "/known", params={"after": after})
        if resp.status_code != 200:
            raise RuntimeError(f"이미 등록된 파일 목록을 받지 못했습니다 ({resp.status_code}): {resp.text[:200]}")
        page = resp.json()
        known.update(page.get("paths") or [])
        if not page.get("next"):
            return known
        after = page["next"]


def told(hidden: dict[str, Any] | None) -> list[str]:
    """What became of the places to hide, for the job's log (what did not match was said before)."""
    said = hidden or {}
    out = []
    if said.get("put") is not None:
        out.append(f"가릴 곳 {said['put']:,}곳을 이미지 {said.get('put_images', 0):,}장에 넣었습니다.")
    if said.get("twice"):
        out.append(f"같은 이미지가 폴더에 두 번 있어 넣지 않은 가릴 곳: {said['twice']:,}곳")
    if said.get("unread"):
        out.append(f"읽지 못한 이미지의 가릴 곳: {said['unread']:,}곳")
    if said.get("unnamed"):
        names = ", ".join(said.get("unnamed_examples") or [])
        out.append(f"클래스 목록에 없는 이름({names})의 가릴 곳 {said['unnamed']:,}곳은 이름 없이 넣었습니다.")
    if said.get("kept"):
        kept = f"{said['kept']:,}곳(이미지 {said['kept_images']:,}장)"
        out.append(f"폴더에 가릴 곳 목록이 없어, 앞 버전의 가릴 곳 {kept}을 이어 갑니다.")
    return out


def run(params: dict[str, Any]) -> dict[str, Any]:
    """Job entry point (``data.import``)."""
    hub, token, job_id = (os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID"))
    if not (hub and token and job_id):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    root = Path(params["path"]).expanduser()
    print(f"폴더 확인: {root}", flush=True)
    base = f"/api/agent/jobs/{job_id}/import"
    with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        report = Progress(client, base + "/progress")
        began = time.monotonic()
        fmt = params.get("format") or "auto"
        if fmt == "video":
            from badamoa.node import video

            return video.run(client, base, params, root, report)
        found = scan(
            root,
            fmt,
            params.get("unlabelled") or "auto",
            params.get("task") or "",
            report=report,
        )
        total = len(found.entries)
        if fmt == "auto":
            from badamoa.node import video

            films = len(video.find(root)) if total == 0 else 0
            if films:  # a folder of videos and nothing else
                print(f"이미지는 없고 영상이 {films:,}개 있어, 영상에서 이미지를 뽑아 등록합니다.", flush=True)
                return video.run(client, base, params, root, report)
        print(
            f"형식 {found.format} · 클래스 {len(found.classes)}개 · 이미지 {total:,}장"
            f" (찾고 라벨 읽는 데 {time.monotonic() - began:,.0f}초)",
            flush=True,
        )
        waiting = sum(1 for e in found.entries if e.state == "unlabelled")
        if waiting:
            print(f"라벨 파일이 없는 이미지 {waiting:,}장은 '아직 라벨 안 함'으로 등록합니다.")
        if total == 0:
            raise RuntimeError("이미지를 찾지 못했습니다. 경로와 형식을 확인하세요.")
        if found.format == "imagefolder":
            hidden = None
            if (root / hidden_list.NAME).is_file():
                print(f"분류 데이터셋에는 가릴 곳이 없어 {hidden_list.NAME}은 넣지 않습니다.", flush=True)
        else:
            hidden = hide(found, root)
        if hidden is not None:
            print(f"가릴 곳({hidden_list.NAME}): 이미지 {hidden['images']:,}장에 {hidden['places']:,}곳", flush=True)
            if hidden["unmatched"]:
                gone = f"폴더에 없는 이미지 {hidden['unmatched']:,}장의 가릴 곳 {hidden['unmatched_places']:,}곳"
                print(f"{gone}은 넣지 못합니다. 예: {', '.join(hidden['unmatched_examples'])}", flush=True)
            if hidden["bad"]:
                gone = f"형식이 다른 가릴 곳 {hidden['bad']:,}곳"
                print(f"{gone}은 넣지 못합니다. 예: {' / '.join(hidden['bad_examples'])}", flush=True)
        info = None if params.get("skip_info") else inform(found, root)
        if params.get("skip_info"):
            print(f"이미지 정보 목록({image_info.CSV})은 빼고 가져옵니다.", flush=True)
        if info is not None:
            print(f"이미지 정보({image_info.CSV}): 이미지 {info['images']:,}장", flush=True)
            for line in image_info.in_words(info):
                print(line, flush=True)
        # Files the project holds unchanged are not read again (before the version exists: its own step)
        unchanged: dict[str, dict[str, Any]] = {}
        if params.get("full_read"):
            print("모든 파일을 다시 읽습니다 (바뀌지 않은 파일도).", flush=True)
        else:
            looked = time.monotonic()
            unchanged = _unchanged(client, base, found.entries, root, report)
            if unchanged:
                print(
                    f"바뀌지 않은 파일 {len(unchanged):,}장은 다시 읽지 않습니다"
                    f" (예전에 등록한 것과 경로 · 크기 · 수정 시각이 같음, 확인 {time.monotonic() - looked:,.0f}초).",
                    flush=True,
                )

        def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            resp = client.post(base + path, json=body)
            if resp.status_code != 200:
                raise RuntimeError(f"Hub가 거부했습니다 ({resp.status_code}): {resp.text[:300]}")
            return resp.json()

        # Outlines (segmentation data) are told apart here, so "자동" on the Hub can pick Seg.
        outlines = not found.keypoints and any(len(b) >= 11 and len(b) % 2 == 1 for e in found.entries for b in e.boxes)
        began_import = post(
            "/begin",
            {
                "classes": found.classes,
                "total": total,
                "format": found.format,
                "keypoints": found.keypoints,
                "outlines": outlines,
                "hidden": hidden,
                "info": info,
            },
        )
        if began_import.get("hub_bytes"):  # Hub 0.61+: what the thumbnails and records will take there
            need, free = began_import["hub_bytes"] / 1024**3, (began_import.get("hub_free") or 0) / 1024**3
            print(f"Hub에 썸네일 · 기록으로 약 {need:,.1f} GB가 쌓입니다 (Hub 남은 공간 {free:,.0f} GB).", flush=True)
        if found.keypoints:
            print(f"키포인트 {found.keypoints['count']}개 (연결선 {len(found.keypoints['skeleton'])}개)", flush=True)
        held = 0
        if began_import.get("resume"):  # going on from a paused import: the files it holds are not read again
            known = _known_paths(client, base)
            rest = [e for e in found.entries if _relative(e.path, root) not in known]
            held = total - len(rest)
            print(f"이어서 등록: 이미 등록된 {held:,}장은 건너뛰고 {len(rest):,}장을 읽습니다.", flush=True)
            found = replace(found, entries=rest)
        # Reading the next batch goes on while the Hub stores the last one.
        outbox: queue.Queue[tuple[list[dict[str, Any]], int] | None] = queue.Queue(maxsize=2)
        failure: list[BaseException] = []
        sent = skipped = 0
        started = last = time.monotonic()

        def send() -> None:
            nonlocal sent, skipped, last
            while (piece := outbox.get()) is not None:
                if failure:
                    continue  # drain: the reader stops on its own
                batch, bad = piece
                try:
                    post("/items", {"items": batch, "skipped": bad})
                except BaseException as e:  # noqa: BLE001 - raised again in the main thread
                    failure.append(e)
                    continue
                sent, skipped = sent + len(batch), skipped + bad
                now = time.monotonic()
                if now - last >= REPORT_EVERY_S or held + sent + skipped >= total:
                    last = now
                    rate = sent / max(now - started, 1e-6)
                    left = (total - held - sent - skipped) / rate if rate else 0
                    print(
                        f"등록 {held + sent:,} / {total:,} · 초당 {rate:,.0f}장 · 남은 시간 약 {left / 60:.0f}분", flush=True
                    )

        sender = threading.Thread(target=send, name="import-send", daemon=True)
        sender.start()
        to_read = len(found.entries)
        if unchanged:
            to_read -= sum(1 for e in found.entries if _relative(e.path, root) in unchanged)
        print(f"이미지 {to_read:,}장을 {WORKERS}장씩 동시에 읽습니다.", flush=True)
        for piece in chunks(found, root, unchanged=unchanged):
            if failure:
                break
            outbox.put(piece)
        outbox.put(None)
        sender.join()
        if failure:
            raise failure[0]
        seconds = time.monotonic() - started
        print(f"읽기 · 보내기 {seconds:,.0f}초 (초당 {sent / max(seconds, 1e-6):,.0f}장)", flush=True)
        result = post("/finish", {})
    if skipped:
        print(f"읽을 수 없는 파일 {skipped}개는 건너뛰었습니다.")
    for line in told(result.get("hidden")):
        print(line)
    print(f"완료: 버전 {result.get('version')} · 항목 {result.get('items'):,}개")
    return {**result, "skipped": skipped, "format": found.format, "unchanged": len(unchanged)}
