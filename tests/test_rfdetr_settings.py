"""RF-DETR's settings worked out without the library (a real training: ``test_rfdetr``)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import badamoa
from badamoa.core.templates import TemplateError, parse_manifest, resolve_params

FOLDER = Path(badamoa.__file__).parent / "templates" / "rfdetr"


@pytest.fixture
def code(monkeypatch):
    """The kind's own files, imported as they are when a training runs."""
    monkeypatch.setitem(sys.modules, "badamoa_sdk", SimpleNamespace())
    names = {1: "person", 3: "car", 8: "truck"}
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rfdetr.assets", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rfdetr.assets.coco_classes", SimpleNamespace(COCO_CLASSES=names))
    out = {}
    for name in ("common", "mixing", "ratio", "train"):
        spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        out[name] = module
    return SimpleNamespace(**out)


def test_what_changes_the_pictures_is_said_one_by_one(code):
    of = code.train.augmented
    assert of({}) is None and of({"flip": True}) is None  # rfdetr's own: a horizontal flip
    assert of({"flip": False}) == {}
    every = of({"brightness": 0.25, "color": 0.3, "gray": 0.05, "noise": 0.1, "blur": 0.1})
    assert list(every) == [
        "HorizontalFlip", "RandomBrightnessContrast", "ColorJitter", "ToGray", "GaussNoise", "GaussianBlur",
    ]  # fmt: skip
    assert every["ColorJitter"] == {"brightness": 0.0, "contrast": 0.0, "saturation": 0.3, "hue": 0.02, "p": 0.3}
    assert of({"flip": False, "gray": 0.2}) == {"ToGray": {"p": 0.2}}


def test_classes_start_as_the_coco_class_of_the_same_name(code):
    rows = code.common.coco_rows
    assert rows(["Car", "forklift"], "") == [3, None]
    assert rows(["man", "forklift"], "man = person") == [1, None]
    assert rows(["car"], "car=truck") == [8]  # what is said goes first
    for wrong in ("bus=car", "man=tractor", "man"):
        with pytest.raises(SystemExit):
            rows(["man"], wrong)


def test_the_share_of_the_trained_weights(code):
    m = code.mixing
    assert [m.wanted(v) for v in ("1", 0.8, "", None, "auto", "자동")] == [1, 0.8, 1, 1, "auto", "auto"]
    for wrong in ("2", "-0.1", "half"):
        with pytest.raises(SystemExit):
            m.wanted(wrong)
    assert m.choose({0.5: 0.30, 0.7: 0.4085, 0.8: 0.41, 1.0: 0.4095}) == 0.7  # as good as the best, nearest the start


def test_the_shape_pictures_go_in_at(code, tmp_path):
    from PIL import Image

    model = SimpleNamespace(model_config=SimpleNamespace(resolution=576, patch_size=16, num_windows=2))

    def of(params, size=(1920, 1080), task="detect"):
        folder = tmp_path / f"{size[0]}x{size[1]}"
        if not folder.is_dir():
            folder.mkdir()
            for n in range(3):
                Image.new("RGB", size).save(folder / f"{n}.jpg")
            Image.new("RGB", (100, 100)).save(folder / "odd.png")  # one unlike the others does not count
        return code.common.shape_for(model, params, task, folder)

    ratio = {"keep_ratio": True}
    assert of({}) is None and of(ratio, task="segment") is None
    # nothing said: the shorter side as the model is made for, the other by the pictures, wide or tall
    assert of(ratio) == (576, 1024) and of(ratio, (1080, 1920)) == (1024, 576) and of(ratio, (640, 640)) == (576, 576)
    assert of(ratio, (4000, 400)) == (576, 1344)  # no longer than RF-DETR trains at
    assert of({**ratio, "height": 416}) == (416, 736) and of({**ratio, "width": 640}, (640, 480)) == (480, 640)
    assert of({**ratio, "height": 410, "width": 1000}) == (416, 992)  # to multiples of 32
    turned = tmp_path / "turned"  # stored on its side, as phones do
    turned.mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (1600, 1200)).save(turned / "a.jpg", exif=exif)
    assert code.common.aspect_of(turned) == 0.75 and code.common.aspect_of(tmp_path / "none") == 1.0
    assert code.common.eval_batch_of({"batch": 4}, None) == 4 and code.common.eval_batch_of({"batch": 4}, (576, 1024)) == 8
    assert code.common.eval_batch_of({"batch": 4, "eval_batch": 2}, (576, 1024)) == 2


def test_precision_and_recall_where_their_f1_is_best(code):
    """Three objects; the sure predictions are right, then a wrong one, then a right one of low score."""
    entry = {
        "dtScores": np.array([0.9, 0.8, 0.6, 0.3]),
        "dtMatches": np.array([[True, True, False, True]]),
        "dtIgnore": np.array([[False] * 4]),
        "gtIgnore": np.array([False] * 3),
    }
    params = SimpleNamespace(imgIds=[0, 1], areaRng=[0, 1], catIds=[1])
    said = code.ratio._best_f1(SimpleNamespace(params=params, evalImgs=[entry, None, entry, None]))
    assert (said["precision"], said["recall"]) == (0.75, 1.0) and said["f1"] == pytest.approx(0.857, abs=1e-3)
    nothing = SimpleNamespace(params=params, evalImgs=[None] * 4)
    assert code.ratio._best_f1(nothing) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_the_form_has_them_where_they_apply():
    manifest = parse_manifest((FOLDER / "badamoa.toml").read_text(encoding="utf-8"))
    detect, segment, pose = (manifest.for_task(t).params for t in ("detect", "segment", "pose"))
    assert {"keep_ratio", "width", "height", "wise_ft"} <= set(detect)
    assert "keep_ratio" not in segment and "wise_ft" in segment
    # one size, or a width and a height: never both; where there is no such choice the one size is always there
    assert (detect["imgsz"].only_when, detect["width"].only_when) == ({"keep_ratio": [False]}, {"keep_ratio": [True]})
    assert segment["imgsz"].only_when == {} and detect["keep_ratio"].names["true"] == "비율 그대로 넣기"
    assert not {"keep_ratio", "wise_ft", "coco_classes"} & set(pose)
    assert detect["wise_ft"].names["1"] == "섞지 않음" and set(detect["wise_ft"].names) == set(detect["wise_ft"].choices)
    assert resolve_params(manifest.for_task("detect"), {"wise_ft": "0.85"})["wise_ft"] == "0.85"  # typed by hand
    with pytest.raises(TemplateError, match="names"):
        parse_manifest('name = "kind"\nversion = "1"\n[entrypoints]\ntrain = "python t.py --config {config}"\n'
                       '[params.a]\nchoices = ["b"]\nnames = { c = "없음" }\n')  # fmt: skip
