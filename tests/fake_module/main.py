"""A module for tests, on the standard library alone: it draws the same boxes on every image.

``settings.act`` makes it misbehave (die, silent, bad-number, bad-place, bad-image, bad-finding, bad-json, twice, slow)
or leave something undecided (open), change some images only (some), or find something wrong with each (finds).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def say(event, **data):
    print("@@module " + json.dumps({"event": event, **data}, ensure_ascii=False), flush=True)


def describe():
    say(
        "describe",
        contract=1,
        module={"name": "fake-labeler", "version": "1.0.0"},
        models=[
            {
                "id": "boxes", "name": "Boxes", "kind": "fixed", "family": "a", "ready": True,
                "classes": [{"id": 0, "name": "person"}, {"id": 1, "name": "car"}, {"id": 2, "name": "small_car"}],
                "about": "늘 같은 자리에 그립니다", "seconds": 0.01, "gb": 0,
            },
            {
                "id": "words", "name": "Words", "kind": "text", "family": "b", "ready": True,
                "classes": [], "about": "말로 찾습니다", "seconds": None, "gb": 1,
            },
        ],
        settings=[
            {
                "key": "act", "title": "행동", "type": "text", "default": "", "help": "시험용", "when": "",
            }
        ],
        something_new="모르는 필드는 무시합니다",
    )  # fmt: skip


def run(config):
    act = config["settings"].get("act", "")
    out = Path(config["out"])
    numbers = {entry["name"]: n for n, entry in enumerate(config["labels"])}
    compare = config["compare"]
    images = [json.loads(line) for line in open(config["images"], encoding="utf-8")]
    gpus, token = os.environ.get("CUDA_VISIBLE_DEVICES"), "BADAMOA_NODE_TOKEN" in os.environ
    print(f"device={config['device']} token={token} gpus={gpus!r}")
    if config["settings"].get("sizes"):
        Path(config["settings"]["sizes"]).write_text(" ".join(f"{i['w']}x{i['h']}" for i in images))
    kept = Path(config["cache"]) / "times.txt"  # stays between runs
    kept.write_text(str(int(kept.read_text()) + 1 if kept.exists() else 1))
    if act == "slow":  # with a worker of its own, which must not outlive it
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        Path(config["settings"]["pids"]).write_text(f"{os.getpid()} {child.pid}")
        for n in range(0 if config["settings"].get("quiet") else 3000):
            say("progress", stage="detect", model="boxes", done=n, total=3000)
            say("live", image=images[0]["id"], model="boxes", boxes=[[0, 0.5, 0.5, 0.2, 0.2, 0.9]])
            time.sleep(0.1)
        time.sleep(300)
    if act == "download":
        say("progress", stage="detect", model="boxes", done=70, total=3277, download=True)
        time.sleep(4)
    if act == "killed":
        print("모델을 불러오는 중", flush=True)
        os.kill(os.getpid(), 9)
    if act == "die":
        print("Traceback: 메모리가 모자랍니다")
        say("error", message="가중치를 읽지 못했습니다: 파일이 없습니다")
        sys.exit(3)
    if act == "silent":
        return
    rows, findings = [], []
    for n, image in enumerate(images):
        say("progress", stage="detect", model="boxes", done=n + 1, total=len(images))
        assert os.path.getsize(image["path"]) > 0 and image["w"] > 0 and image["h"] > 0
        labels, by, scores, open_ = [], [], [], []
        for name, *box in (image["labels"] or []) if compare else []:
            to = compare["map"].get(name)
            if act == "unnamed" and to and to != "hide" and len(to) > 1:  # which of them it is nobody can say
                open_.append(([numbers[to[0]], *box, 0], [numbers[t] for t in to], name))
            elif act == "forgets" and n % 2:
                continue
            elif to and to != "hide":
                labels.append([numbers[to[0]], *box])
                by.append("original")
                scores.append(None)
        if not compare or compare["mode"] == "add":
            labels.append([0, 0.5, 0.5, 0.25, 0.25])
            by.append("model")
            scores.append(0.9)
            found = {"kind": "new", "score": 0.9, "box": [0.5, 0.5, 0.25, 0.25], "label": 0, "to": 0}
            findings.append({"id": image["id"], **found})
        row = {"id": image["id"], "labels": labels, "scores": scores, "by": by, "hide": [], "seen": list(numbers.values())}
        row["unsure"] = [[0, 0.1, 0.1, 0.1, 0.1, 0.4]] if n % 2 else []
        if open_ or act == "unnamed":
            loose = row["unsure"]
            row["unsure"] = [box for box, _, _ in open_] + loose
            row["among"] = [names for _, names, _ in open_] + [None] * len(loose)
            row["was"] = [name for _, _, name in open_] + [None] * len(loose)
            row["mood"] = "좋음"  # not in the contract
            if findings and findings[-1]["id"] == image["id"]:
                findings[-1].update(word="cart", colour="red")
        if act.startswith("open"):  # settled, an unsure person, a place to hide, both, then settled ones
            row["unsure"] = [[1, 0.1, 0.1, 0.1, 0.1, 0.4]] if n in (1, 3) else []
            row["hide"] = [[0.8, 0.8, 0.1, 0.1]] if n in (2, 3) else []
            if act == "open-leave-one" and n == 3:
                row["paint_unsure"] = False
        if act == "some":  # adds to image 1, moves a label of image 3 if it has one, leaves the others as they are
            row["unsure"], added = [], labels.pop() if labels and by[-1] == "model" else None
            del by[len(labels) :], scores[len(labels) :]
            findings = [f for f in findings if f["id"] != image["id"]]
            if n == 1 and added:
                labels.append(added)
                by.append("model")
                scores.append(0.9)
            if n == 3 and labels:
                labels[0] = [labels[0][0], *[round(v * 0.9, 5) for v in labels[0][1:]]]
        if act == "finds":  # changes nothing; something is wrong with the first label of each image, or one is missing
            row["unsure"], findings = [], [f for f in findings if f["id"] != image["id"]]
            had = sum(1 for f in findings if f["label"] is not None)
            kind = ("class", "shift", "ghost", "size")[had % 4] if labels else "missing"
            found = {"id": image["id"], "kind": kind, "score": (0.9, 0.6, 0.3)[n % 3], "label": 0, "to": None}
            found["box"] = labels[0][1:] if labels else [0.3, 0.3, 0.2, 0.2]
            if kind == "missing":
                found.update(label=None, to=0)
            if kind == "class":
                found["to"] = 1 - labels[0][0]
            if kind == "shift":
                found["box"] = [round(v * 0.9, 5) for v in found["box"]]
            findings.append(found)
        if act == "partly":  # only the first label was looked for everywhere
            row["seen"] = [0]
        if act == "unread-empty":
            row.update(labels=[], scores=[], by=[], unsure=[])
            findings = []
        if act.startswith("unread") and n == 0:
            row = {"id": image["id"], "error": "이미지를 읽지 못했습니다"}
            findings = []
        if act == "empty":
            row.update(labels=[], scores=[], by=[], unsure=[])
            findings = []
        rows.append(row)
    if act == "bad-number":
        rows[1]["labels"][0][0] = 99
    if act == "bad-was":
        rows[1]["was"] = ["person"] * 9
    if act == "bad-among":
        rows[1].update(unsure=[[0, 0.1, 0.1, 0.1, 0.1, 0.4]], among=[[99]])
    if act == "bad-place":
        rows[1]["labels"][0][1] = 1.7
    if act == "bad-image":
        rows[1]["id"] = "987654321"
        findings = []
    if act == "bad-finding":
        findings[0]["label"] = 7
    if act == "twice":
        rows.append(rows[0])
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (out / "labels.jsonl").write_text(text + ("{not json\n" if act == "bad-json" else ""), encoding="utf-8")
    (out / "findings.jsonl").write_text("".join(json.dumps(f) + "\n" for f in findings), encoding="utf-8")
    say("something-new", hello=1)
    say(
        "result",
        files={"labels": "labels.jsonl", "findings": "findings.jsonl" if act != "outside" else "../config.json"},
        paint_unsure=act != "open-leave",
        summary={
            "images": len(rows), "labels": sum(len(r.get("labels", [])) for r in rows), "added": len(findings),
            "unsure": sum(len(r.get("unsure", [])) for r in rows), "findings": len(findings), "seconds": 0.1,
        },
    )  # fmt: skip


if __name__ == "__main__":
    settings = json.loads(Path(sys.argv[sys.argv.index("--config") + 1]).read_text(encoding="utf-8"))
    assert settings["contract"] == 1 and settings["action"] == sys.argv[2]
    describe() if settings["action"] == "describe" else run(settings)
