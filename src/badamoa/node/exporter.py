"""Write a release in the format a template's code reads: YOLO (detection) or one folder per class (classification).

The release lives in the Hub's catalog (which images, which split, which label
revision); the image files live on this node. The export links the images into
``images/<split>/`` (no copy when the filesystem allows it) and writes the
pinned labels to ``labels/<split>/``, so training always sees the labels the
release recorded — not whatever label files sit next to the images today.

An image with places to hide goes in as a copy with those painted grey (``paint``); the
registered file is never written to.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from badamoa.core import image_info
from badamoa.node import paint

SPLITS = ("train", "val", "test")


@dataclass
class ExportOptions:
    classes: list[int] = field(default_factory=list)  # class ids to keep; empty = all
    unlabelled: str = "exclude"  # exclude | background
    val_fraction: float = 0.2  # held out of train when the release has no val split
    # Evaluation wants the release's splits exactly as they are: no stand-in for a missing val split.
    keep_splits: bool = False
    masks: bool = False  # write outlines (segmentation) instead of boxes where a label has one
    points: bool = False  # write each box with its keypoints (YOLO pose)
    symlinks: bool = True  # False: hard links or copies only (code in a container that cannot follow a link)
    # ``classes`` in the order given, not the release's: an evaluation numbers them as the model does (a model of
    # another dataset may know the same classes in another order)
    ordered: bool = False
    painted: Path | None = None  # where copies with places to hide painted are kept (none: beside ``out``)


def _chosen(all_ids: list[int], options: ExportOptions) -> list[int]:
    """The class ids written, in the order they are numbered 0..n-1."""
    if not options.classes:
        return all_ids
    if options.ordered:
        present = set(all_ids)
        return [cid for cid in options.classes if cid in present]
    wanted = set(options.classes)
    return [cid for cid in all_ids if cid in wanted]


def select_boxes(item: dict[str, Any], keep: dict[int, int], options: ExportOptions) -> tuple[list[list[float]] | None, str]:
    """Boxes to train on (class ids remapped to 0..n-1), or None to leave the image out.

    The second value says why an image was left out or downgraded: ``unlabelled``
    (nobody labelled it) or ``partial`` (labelled, but not for every class being trained).
    """
    state = item["state"]
    whole = options.masks or options.points
    boxes = [[keep[int(b[0])], *(b[1:] if whole else b[1:5])] for b in item.get("boxes", []) if int(b[0]) in keep]
    looked = item.get("labelled_class_ids")
    if state == "background" and (not looked or set(keep) <= set(looked)):
        return [], ""  # (none noted: from before it was, looked at for all of them)
    if state == "unlabelled":
        return ([], "unlabelled") if options.unlabelled == "background" else (None, "unlabelled")
    covered = set(keep if looked is None else looked)  # an empty list: labels are there, but no class was looked for
    if not set(keep) <= covered:  # a missing box of an uncovered class does not mean "not there"
        return (boxes, "partial") if options.unlabelled == "background" else (None, "partial")
    return boxes, ""


def _held_out(sha256: str, fraction: float) -> bool:
    """Deterministic per image, so the same release always gives the same val set."""
    return int(sha256[:8], 16) / 0xFFFFFFFF < fraction


def _may_be_rewritten(source: Path) -> bool:
    """A JPEG without its end marker: Ultralytics "restores" such a file by saving over it.

    Through a link that would change the registered original, so these are copied instead.
    """
    try:
        with source.open("rb") as f:
            if f.read(2) != b"\xff\xd8":
                return False
            f.seek(-2, os.SEEK_END)
            return f.read(2) != b"\xff\xd9"
    except OSError:
        return False


def _place(source: Path, target: Path, symlinks: bool = True) -> str:
    """Hard link, else symlink, else copy. Returns which one worked.

    Registered images are never modified: a file the trainer might write to gets its own copy.
    ``symlinks=False``: no symbolic links (code in a container that cannot follow them).
    """
    if target.exists():
        target.unlink()
    links: tuple = () if _may_be_rewritten(source) else (("hardlink", os.link), ("symlink", os.symlink))
    if not symlinks:
        links = tuple(link for link in links if link[0] != "symlink")
    for name, make in links:
        try:
            make(source, target)
            return name
        except OSError:
            continue
    shutil.copy2(source, target)
    return "copy"


def _paint(item: dict[str, Any], locations: dict[str, str], kept: Path) -> paint.Painted | None:
    """The copy of an image to train on when some of it is to be hidden (None: nothing is). Every label of the image
    keeps its place visible, also one of a class left out of this training."""
    source = _registered(item, locations) if item.get("hidden") else None
    if source is None:
        return None
    return paint.painted(source, item["sha256"], item["hidden"], item.get("boxes") or [], kept)


def _label_line(row: list[float], masks: bool, points: int = 0) -> str:
    """One YOLO label line: the box; for segmentation the outline that follows it in the stored label; for pose
    the box and its ``points`` keypoints (x, y, visibility), those a label lacks written as not there (0 0 0)."""
    if points:
        kpts = [*row[5 : 5 + points * 3], *[0.0] * max(0, points * 3 - len(row[5:]))]
        cells = [f"{v:.6f}" for v in row[1:5]] + [f"{v:.6f}" if i % 3 != 2 else str(int(v)) for i, v in enumerate(kpts)]
        return f"{int(row[0])} " + " ".join(cells) + "\n"
    values = row[5:] if masks and len(row) > 5 else row[1:5]
    return f"{int(row[0])} " + " ".join(f"{v:.6f}" for v in values) + "\n"


def _flip_pairs(names: list[str]) -> list[int] | None:
    """For a horizontal flip: each point's mirror image by name (left_eye ↔ right_eye, l_hand ↔ r_hand), itself
    when it has none. None when no point has a pair: then the trainer does not flip the images."""
    swaps = (("left", "right"), ("right", "left"), ("l_", "r_"), ("r_", "l_"))
    low = [n.lower() for n in names]
    flip = []
    for name in low:
        mirror = next((name.replace(a, b, 1) for a, b in swaps if a in name and name.replace(a, b, 1) in low), name)
        flip.append(low.index(mirror))
    return flip if any(i != j for i, j in enumerate(flip)) else None


def build(
    items: Iterable[dict[str, Any]],
    classes: list[dict[str, Any]],
    locations: dict[str, str],
    out: Path,
    options: ExportOptions,
) -> dict[str, Any]:
    """Write ``out`` as a YOLO dataset. ``items`` come from the Hub's training manifest.

    Returns a summary: image counts per split, what was left out and why, the
    class names in training order, and how the val split was obtained.
    """
    all_ids = [int(c["id"]) for c in classes]
    chosen = _chosen(all_ids, options)
    if not chosen:
        raise ValueError("학습할 클래스가 없습니다.")
    keep = {cid: i for i, cid in enumerate(chosen)}
    names = {int(c["id"]): str(c["name"]) for c in classes}
    # Pose: the points every object has, named by the classes (the same for all of them in a version)
    point_names = next((list(c.get("keypoints") or []) for c in classes if int(c["id"]) in keep and c.get("keypoints")), [])

    selected: list[tuple[dict[str, Any], str, list[list[float]]]] = []
    excluded = {"unlabelled": 0, "partial": 0, "missing": 0}
    as_background = 0
    for item in items:
        boxes, reason = select_boxes(item, keep, options)
        if boxes is None:
            excluded[reason] += 1
            continue
        if reason:
            as_background += 1
        split = item.get("split") if item.get("split") in SPLITS else "train"
        selected.append((item, split, boxes))
    points = 0
    if options.points:  # how many points each object has: the classes say, else the labels
        points = len(point_names) or max((len(b[5:]) // 3 for _, _, boxes in selected for b in boxes), default=0)
        if not points:
            raise ValueError("키포인트가 있는 라벨이 없습니다. Kpt 데이터셋인지 확인하세요.")

    val_source = "release"
    if not options.keep_splits and not any(split == "val" for _, split, _ in selected):
        if options.val_fraction > 0:
            val_source = "holdout"
            selected = [
                (item, "val" if split == "train" and _held_out(item["sha256"], options.val_fraction) else split, boxes)
                for item, split, boxes in selected
            ]
        if not any(split == "val" for _, split, _ in selected):
            val_source = "train"  # too few images to hold any out: validate on train

    counts = {split: 0 for split in SPLITS}
    methods: dict[str, int] = {}
    box_total = 0
    registered: dict[str, str] = {}  # exported file stem → the registered path, to name images in results
    kept = options.painted or out.with_name(f"{out.name}-painted")
    painted = 0

    def look(entry: tuple[dict[str, Any], str, list[list[float]]]) -> paint.Painted | None:
        return _paint(entry[0], locations, kept)

    hiding = any(item.get("hidden") for item, _, _ in selected)
    stream = paint.each(selected, look, _say_painted) if hiding else ((entry, None) for entry in selected)
    for (item, split, boxes), copy in stream:
        source = _registered(item, locations)
        if source is None:  # moved, deleted or replaced since it was registered
            excluded["missing"] += 1
            continue
        if copy is not None and copy.why:
            excluded[copy.why] = excluded.get(copy.why, 0) + 1
            continue
        if copy is not None and copy.path is not None:
            source = copy.path
            painted += 1
        stem = item["sha256"]
        image = out / "images" / split / f"{stem}{source.suffix.lower()}"
        label = out / "labels" / split / f"{stem}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        # a painted copy is never linked by its path: the kept one may go while the training still reads
        method = _place(source, image, options.symlinks and not (copy is not None and copy.path))
        methods[method] = methods.get(method, 0) + 1
        label.write_text("".join(_label_line(row, options.masks, points) for row in boxes), encoding="utf-8")
        registered[stem] = item["rel_path"]
        counts[split] += 1
        box_total += len(boxes)

    if counts["train"] == 0 and not options.keep_splits:
        raise ValueError("학습에 쓸 이미지가 없습니다. 버전의 라벨 상태와 파일 위치를 확인하세요.")

    # (an evaluation has the splits it measures only: what is not there points at one that is)
    there = [split for split in SPLITS if counts[split]] or ["train"]
    lines = [f"path: {json.dumps(out.resolve().as_posix(), ensure_ascii=False)}", f"train: images/{there[0]}"]
    lines.append(f"val: images/{'val' if counts['val'] else there[0]}")
    if counts["test"]:
        lines.append("test: images/test")
    if points:
        lines.append(f"kpt_shape: [{points}, 3]")
        flip = _flip_pairs(point_names) if len(point_names) == points else None
        if flip:
            lines.append(f"flip_idx: {json.dumps(flip)}")
    lines.append("names:")
    lines += [f"  {i}: {json.dumps(names[cid], ensure_ascii=False)}" for cid, i in keep.items()]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "files.json").write_text(json.dumps(registered, ensure_ascii=False), encoding="utf-8")

    return {
        "items": counts,
        "boxes": box_total,
        "excluded": excluded,
        "as_background": as_background,
        "classes": [names[cid] for cid in chosen],
        "class_ids": chosen,
        "val_source": val_source,
        "files": methods,
        "data_yaml": str(out / "data.yaml"),
        **({"painted": painted} if hiding else {}),  # images that go in with places painted grey
    }


def _say_painted(done: int) -> None:
    print(f"애매한 곳을 회색으로 칠하는 중: {done:,}장", flush=True)


def build_imagefolder(
    items: Iterable[dict[str, Any]],
    classes: list[dict[str, Any]],
    locations: dict[str, str],
    out: Path,
    options: ExportOptions,
) -> dict[str, Any]:
    """Write ``out`` as ``<split>/<class>/<image>`` for classification (torchvision ``ImageFolder``).

    Class folders are named ``0000_<name>``, ``0001_<name>`` … so that their alphabetical
    order is the class order. A release without a val split is validated on its test
    split when it has one (the usual shape of classification datasets), else on a
    held-out share of train.
    """
    all_ids = [int(c["id"]) for c in classes]
    chosen = _chosen(all_ids, options)
    if not chosen:
        raise ValueError("학습할 클래스가 없습니다.")
    keep = {cid: i for i, cid in enumerate(chosen)}
    names = {int(c["id"]): str(c["name"]) for c in classes}
    safe = {cid: "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in names[cid]) for cid in keep}
    folders = {cid: f"{i:04d}_{safe[cid]}" for cid, i in keep.items()}

    selected: list[tuple[dict[str, Any], str, int]] = []
    excluded = {"unlabelled": 0, "partial": 0, "missing": 0}
    for item in items:
        label = int(item["boxes"][0][0]) if item["state"] == "labelled" and item.get("boxes") else None
        if label is None:
            excluded["unlabelled"] += 1  # nobody said which class it is
        elif label in keep:
            selected.append((item, item.get("split") if item.get("split") in SPLITS else "train", label))

    val_source = "release"
    if not options.keep_splits and not any(split == "val" for _, split, _ in selected):
        if any(split == "test" for _, split, _ in selected):
            val_source = "test"
            selected = [(item, "val" if split == "test" else split, label) for item, split, label in selected]
        elif options.val_fraction > 0:
            val_source = "holdout"
            selected = [
                (item, "val" if split == "train" and _held_out(item["sha256"], options.val_fraction) else split, label)
                for item, split, label in selected
            ]
        if not any(split == "val" for _, split, _ in selected):
            val_source = "train"

    counts = {split: 0 for split in SPLITS}
    methods: dict[str, int] = {}
    registered: dict[str, str] = {}  # exported file stem → the registered path, to name images in results
    for item, split, label in selected:
        root = Path(locations.get(str(item.get("location_id")), "")).expanduser()
        source = root / item["rel_path"]
        try:
            ok = source.is_file() and source.stat().st_size == item["bytes"]
        except OSError:
            ok = False
        if not ok:
            excluded["missing"] += 1
            continue
        target = out / split / folders[label] / f"{item['sha256']}{source.suffix.lower()}"
        target.parent.mkdir(parents=True, exist_ok=True)
        method = _place(source, target, options.symlinks)
        methods[method] = methods.get(method, 0) + 1
        registered[item["sha256"]] = item["rel_path"]
        counts[split] += 1
    if counts["train"] == 0 and not options.keep_splits:
        raise ValueError("학습에 쓸 이미지가 없습니다. 버전의 라벨 상태와 파일 위치를 확인하세요.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "files.json").write_text(json.dumps(registered, ensure_ascii=False), encoding="utf-8")
    # every class folder exists in each, so class indices line up (of an evaluation also where nothing is measured:
    # some code counts the classes of the train folder)
    for split in SPLITS if options.keep_splits else ("train", "val"):
        if counts[split] or options.keep_splits:
            for folder in folders.values():
                (out / split / folder).mkdir(parents=True, exist_ok=True)

    return {
        "items": counts,
        "boxes": sum(counts.values()),  # one label per image
        "excluded": excluded,
        "as_background": 0,
        "classes": [names[cid] for cid in chosen],
        "class_ids": chosen,
        "val_source": val_source,
        "files": methods,
        "data_yaml": str(out),  # the dataset path handed to the code
    }


def build_segmentation(
    items: Iterable[dict[str, Any]],
    classes: list[dict[str, Any]],
    locations: dict[str, str],
    out: Path,
    options: ExportOptions,
) -> dict[str, Any]:
    """The YOLO layout with outlines instead of boxes (YOLO segmentation format)."""
    options.masks = True
    return build(items, classes, locations, out, options)


def build_pose(
    items: Iterable[dict[str, Any]],
    classes: list[dict[str, Any]],
    locations: dict[str, str],
    out: Path,
    options: ExportOptions,
) -> dict[str, Any]:
    """The YOLO layout with each box's keypoints after it, and ``kpt_shape`` (and ``flip_idx`` when the points'
    names pair up left and right) in data.yaml (YOLO pose format)."""
    options.points = True
    return build(items, classes, locations, out, options)


BUILDERS = {"yolo": build, "yolo-seg": build_segmentation, "imagefolder": build_imagefolder, "yolo-pose": build_pose}


# ---- downloads: a release as one zip in a common format ------------------------------------
#
# Unlike the training layouts above, a download keeps what the release recorded as it is:
# every labelled and background image (only the unlabelled ones stay out), the original file
# names, and every class.


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text)).strip("._") or "release"


def _registered(item: dict[str, Any], locations: dict[str, str]) -> Path | None:
    """The image file, if it is still the one that was registered."""
    source = Path(locations.get(str(item.get("location_id")), "")).expanduser() / item["rel_path"]
    try:
        return source if source.is_file() and source.stat().st_size == item["bytes"] else None
    except OSError:
        return None


def _outline(row: list[float]) -> list[float]:
    """A label's outline; a box without one becomes its four corners (segmentation formats take polygons)."""
    if len(row) > 5:
        return [float(v) for v in row[5:]]
    cx, cy, w, h = (float(v) for v in row[1:5])
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy - h / 2, cx + w / 2, cy + h / 2, cx - w / 2, cy + h / 2]


def _area(points: list[float]) -> float:
    xs, ys = points[0::2], points[1::2]
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs)))) / 2


def _pixels(centre: float, size: float, side: int) -> tuple[float, float]:
    """Where a box starts and how long it is, in pixels of a side: to two places, or as many more as it takes for the
    very same label to come back from them (on a small image two places say less than the label does)."""
    start = length = 0.0
    for places in range(2, 7):
        start, length = round((centre - size / 2) * side, places), round(size * side, places)
        if not side:
            break
        if (round((start + length / 2) / side, 6), round(length / side, 6)) == (round(centre, 6), round(size, 6)):
            break
    return start, length


def write_archive(
    items: Iterable[dict[str, Any]],
    header: dict[str, Any],
    target: Path,
    fmt: str,
    task: str = "detect",
    images: bool = True,
    progress: Any = None,
    painting: Path | None = None,
) -> dict[str, Any]:
    """Write a release as a zip: ``yolo``, ``coco`` or ``imagefolder``; with ``images=False`` the labels only.

    ``painting``: images with places to hide go in painted (as a training gets them), their copies kept in this
    folder. Without it the images are as registered, and ``hidden.json`` says which places of each are to be hidden.

    Every zip has ``files.csv`` (split, path in the zip, sha256, the registered path) to match
    labels to images, and a ``README.txt``. Items without a split go to train.
    """
    import csv
    import io
    import zipfile

    names = {int(c["id"]): str(c["name"]) for c in header["classes"]}
    number = {cid: i for i, cid in enumerate(sorted(names))}  # YOLO class numbers, 0..n-1 in id order
    segments = task == "segment"
    counts: dict[str, int] = {}
    skipped = {"unlabelled": 0, "missing": 0}
    unsplit = 0
    taken: dict[str, set[str]] = {}
    coco: dict[str, dict[str, list[dict[str, Any]]]] = {}
    listing = io.StringIO()
    rows = csv.writer(listing)
    rows.writerow(["split", "file", "sha256", "registered_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    painted = 0
    covered: dict[str, list[dict[str, Any]]] = {}  # path in the zip → places to hide, when they are not painted
    known: list[tuple[str, dict[str, Any]]] = []  # path in the zip → its camera, site …

    def look(item: dict[str, Any]) -> paint.Painted | None:
        if painting is None or not images or item["state"] == "unlabelled":
            return None
        return _paint(item, header["locations"], painting)

    with zipfile.ZipFile(target, "w", allowZip64=True) as bundle:
        for n, (item, copy) in enumerate(paint.each(items, look), 1):
            if progress and n % 500 == 0:
                progress(n)
            boxes = [r for r in item.get("boxes") or [] if int(r[0]) in number]
            if item["state"] == "unlabelled" or (fmt == "imagefolder" and not boxes):
                skipped["unlabelled"] += 1  # nobody said what is in it
                continue
            source = _registered(item, header["locations"]) if images else None
            if images and source is None:
                skipped["missing"] += 1
                continue
            if copy is not None and copy.why:
                skipped[copy.why] = skipped.get(copy.why, 0) + 1
                continue
            split = item.get("split") if item.get("split") in SPLITS else "train"
            unsplit += item.get("split") not in SPLITS
            original = Path(item["rel_path"]).name
            if copy is not None and copy.path is not None:
                source, painted = copy.path, painted + 1
                original = f"{Path(original).stem}.jpg"
            name = original
            if name.lower() in taken.setdefault(split, set()):  # the same name in another folder
                name = f"{Path(original).stem}-{item['sha256'][:8]}{Path(original).suffix}"
            taken[split].add(name.lower())

            if fmt == "imagefolder":
                path = f"{split}/{_safe(names[int(boxes[0][0])])}/{name}"
            else:
                path = f"images/{split}/{name}"
            if fmt == "yolo":
                lines = "".join(
                    f"{number[int(r[0])]} " + " ".join(f"{v:.6f}" for v in (_outline(r) if segments else r[1:5])) + "\n"
                    for r in boxes
                )
                bundle.writestr(f"labels/{split}/{Path(name).stem}.txt", lines, compress_type=zipfile.ZIP_DEFLATED)
            elif fmt == "coco":
                w, h = int(item.get("width") or 0), int(item.get("height") or 0)
                if copy is not None and copy.path is not None:
                    w, h = copy.size  # a photo stored on its side is upright in its painted copy
                bucket = coco.setdefault(split, {"images": [], "annotations": []})
                image_id = len(bucket["images"]) + 1
                bucket["images"].append({"id": image_id, "file_name": name, "width": w, "height": h})
                for r in boxes:
                    cx, cy, bw, bh = (float(v) for v in r[1:5])
                    (x, across), (y, down) = _pixels(cx, bw, w), _pixels(cy, bh, h)
                    box = [x, y, across, down]
                    note: dict[str, Any] = {
                        "id": len(bucket["annotations"]) + 1,
                        "image_id": image_id,
                        "category_id": number[int(r[0])] + 1,
                        "bbox": box,
                        "area": round(box[2] * box[3], 2),
                        "iscrowd": 0,
                    }
                    if segments:
                        polygon = [round(v * (w if i % 2 == 0 else h), 2) for i, v in enumerate(_outline(r))]
                        note["segmentation"], note["area"] = [polygon], round(_area(polygon), 2)
                    bucket["annotations"].append(note)
            if images:
                bundle.write(source, path, compress_type=zipfile.ZIP_STORED)  # images are compressed already
            rows.writerow([split, path, item["sha256"], item["rel_path"]])
            if item.get("info"):
                known.append((path, item["info"]))
            if item.get("hidden") and not (images and painting is not None):
                covered[path] = [{"class": names.get(int(b[0])), "box": b[1:5]} for b in item["hidden"]]
            counts[split] = counts.get(split, 0) + 1

        if not counts:
            raise ValueError("담을 이미지가 없습니다. 버전의 라벨 상태와 이미지 파일 위치를 확인하세요.")
        ordered = [names[cid] for cid in sorted(names)]
        if fmt == "yolo":
            lines = [f"{s}: images/{s}" for s in SPLITS if counts.get(s)]
            if not counts.get("val"):
                lines.append("val: images/train")
            lines += ["names:"] + [f"  {i}: {json.dumps(n, ensure_ascii=False)}" for i, n in enumerate(ordered)]
            bundle.writestr("data.yaml", "\n".join(lines) + "\n", compress_type=zipfile.ZIP_DEFLATED)
        elif fmt == "coco":
            categories = [{"id": i + 1, "name": n} for i, n in enumerate(ordered)]
            for split, bucket in coco.items():
                text = json.dumps({**bucket, "categories": categories}, ensure_ascii=False)
                bundle.writestr(f"annotations/instances_{split}.json", text, compress_type=zipfile.ZIP_DEFLATED)
        if covered:
            said = {"box": "cx, cy, w, h (이미지 크기에 대한 비율, 보이는 방향)", "images": covered}
            text = json.dumps(said, ensure_ascii=False)
            bundle.writestr("hidden.json", text, compress_type=zipfile.ZIP_DEFLATED)
        info = image_info.write(known)
        if info:  # with a BOM: a spreadsheet reads its Korean
            bundle.writestr(image_info.CSV, "\ufeff" + info, compress_type=zipfile.ZIP_DEFLATED)
        bundle.writestr("files.csv", listing.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
        what = "" if images else " (라벨만 — 이미지는 files.csv의 registered_path)"
        readme = [
            f"{header['dataset']} {header['version']} — MOA에서 내보냄",
            f"형식: {fmt}{what}",
            "이미지: " + ", ".join(f"{s} {counts[s]}" for s in SPLITS if counts.get(s)),
            f"클래스 {len(ordered)}개: " + ", ".join(ordered),
            f"빠진 이미지: 아직 안 함 {skipped['unlabelled']}장, 파일이 바뀌었거나 없음 {skipped['missing']}개",
        ]
        if painted:
            readme.append(f"애매한 곳을 회색으로 칠한 이미지: {painted}개 (파일은 .jpg, files.csv의 sha256은 원본의 것)")
        if skipped.get("over_half") or skipped.get("unreadable"):
            over, bad = skipped.get("over_half", 0), skipped.get("unreadable", 0)
            readme.append(f"칠할 곳 때문에 뺀 이미지: 절반 넘게 가려야 함 {over}개, 읽지 못함 {bad}개")
        if covered:
            readme.append(f"가릴 곳이 있는 이미지 {len(covered)}개는 칠하지 않았습니다. 그 자리는 hidden.json에 있습니다.")
        if info:
            what = "이미지마다의 카메라 · 사이트 · 찍은 때 · 라벨 출처"
            readme.append(f"{what}는 {image_info.CSV}에 있습니다. 다시 가져오면 함께 들어갑니다.")
        if unsplit:
            readme.append(f"split이 없던 {unsplit}개는 train에 넣었습니다.")
        if header.get("videos") and (unsplit or not counts.get("val")):
            readme.append(
                f"영상 {header['videos']}개에서 뽑은 이미지입니다. 같은 영상의 화면은 서로 거의 같으므로, train과 val은 "
                "이미지마다가 아니라 영상 단위로 나누세요. 어느 영상인지는 files.csv의 registered_path 맨 앞 폴더로 압니다. "
                "MOA에서는 새 버전을 만들 때 '같은 영상끼리'로 나눕니다."
            )
        bundle.writestr("README.txt", "\n".join(readme) + "\n", compress_type=zipfile.ZIP_DEFLATED)
    more = {k: v for k, v in (("painted", painted), ("covered", len(covered))) if v}
    return {"counts": counts, "skipped": skipped, "unsplit": unsplit, "classes": ordered, **more}


def run_download(params: dict[str, Any]) -> dict[str, Any]:
    """The ``data.export`` job: the release as a zip, uploaded to the Hub for downloading."""
    import httpx

    from badamoa.node import places, trainer

    hub, token, job_id, home = (
        os.environ.get(k) for k in ("BADAMOA_HUB_URL", "BADAMOA_NODE_TOKEN", "BADAMOA_JOB_ID", "BADAMOA_NODE_HOME")
    )
    if not (hub and token and job_id and home):
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    fmt, images, task = params.get("format", "yolo"), bool(params.get("images", True)), params.get("task", "detect")
    where = places.of(Path(home).resolve())
    work = where.runs / job_id
    painting = where.painted if params.get("paint", True) else None
    shutil.rmtree(work, ignore_errors=True)
    base = f"/api/agent/jobs/{job_id}/export"
    with httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120) as client:
        header, items = trainer.manifest_stream(client, base)
        suffix = "" if images else "-labels"
        archive = work / f"{_safe(header['dataset'])}-{_safe(header['version'])}-{fmt}{suffix}.zip"
        kind = "이미지 포함" if images else "라벨만"
        print(f"{header['dataset']} {header['version']} → {fmt} ({kind})", flush=True)
        summary = write_archive(
            items, header, archive, fmt, task, images, progress=lambda n: print(f"{n:,}개 담음", flush=True),
            painting=painting,
        )  # fmt: skip
        size = archive.stat().st_size
        split_text = ", ".join(f"{s} {n}" for s, n in summary["counts"].items())
        print(f"zip {size / 1024**2:.1f} MB · {split_text}", flush=True)
        with archive.open("rb") as stream:
            resp = client.put(f"{base}/file", params={"name": archive.name}, content=stream, timeout=None)
        if resp.status_code != 200:
            raise RuntimeError(f"Hub에 올리지 못했습니다 ({resp.status_code}): {resp.text[:300]}")
        stored = resp.json()
    shutil.rmtree(work, ignore_errors=True)
    print("Hub에 올렸습니다. 버전 화면에서 내려받을 수 있습니다.", flush=True)
    return {**summary, **stored}
