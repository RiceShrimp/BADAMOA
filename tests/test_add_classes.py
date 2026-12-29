"""Classes added to a dataset that is there already: into the work in progress, after the ones it has. No label is
rewritten and no version changes; an image nobody has looked at for the new ones since is not trained as empty of them."""

from __future__ import annotations

from test_import_same import _end, _node, _start

from badamoa.node.exporter import ExportOptions, select_boxes


def _import(client, admin, node_id, node, project, version, items, classes, asked=(), **more):
    job, base = _start(client, admin, node, project, node_id, version, classes=list(asked))
    begin = {"classes": classes, "total": len(items), "format": "yolo", **more}
    resp = client.post(base + "/begin", json=begin, headers=node)
    assert resp.status_code == 200, resp.text
    assert client.post(base + "/items", json={"items": items}, headers=node).status_code == 200
    _end(client, node, job, base)
    found = client.get(f"/api/projects/{project}/datasets", headers=admin).json()[0]["releases"]
    return next(r["id"] for r in found if r["version"] == version)


def _image(n, state, boxes=()):
    return {
        "sha256": f"{n:064x}", "file_name": f"{n}.jpg", "rel_path": f"{n}.jpg", "width": 64, "height": 48, "bytes": 100 + n,
        "split": "", "state": state, "boxes": [list(b) for b in boxes], "mtime_ns": 0,
    }  # fmt: skip


BOX = [0, 0.5, 0.5, 0.2, 0.2]


class Screen:
    """What a person does on the version screen and in the label editor."""

    def __init__(self, client, headers):
        self.client, self.headers = client, headers

    def ask(self, method, url, expect=200, **body):
        resp = self.client.request(method, f"/api{url}", headers=self.headers, **({"json": body} if body else {}))
        assert resp.status_code == expect, resp.text
        return resp.json()

    def item(self, release, name):
        listed = self.ask("GET", f"/releases/{release}/items")["items"]
        return self.ask("GET", f"/releases/{release}/items/{next(i['id'] for i in listed if i['file_name'] == name)}")

    def save(self, release, name, boxes, expect=200, **more):
        item = self.item(release, name)
        body = {"boxes": boxes, "parent_revision_id": item["edit"]["revision_id"], **more}
        return self.ask("PUT", f"/releases/{release}/items/{item['id']}/labels", expect, **body)

    def add(self, release, *names, expect=200):
        return self.ask("POST", f"/releases/{release}/classes", expect, names=list(names))

    def confirm(self, draft, version):
        return self.ask("POST", f"/releases/{draft}/confirm", version=version)["release_id"]

    def view(self, release):
        return self.ask("GET", f"/releases/{release}")


def _manifest(client, release_id):
    """The version as a training gets it: file name → item."""
    from badamoa.hub import training
    from badamoa.hub.catalog_models import Release
    from badamoa.hub.models import Node

    with client.app.state.hub.db.session() as db:
        page = training.release_manifest(db, db.query(Node).first(), db.get(Release, release_id))
    return {i["rel_path"]: i for i in page["items"]}


def _trains(client, release_id, classes):
    """What a training of these classes makes of each image: its labels, or why it is left out."""
    keep = {c: n for n, c in enumerate(classes)}
    out = {}
    for name, item in _manifest(client, release_id).items():
        boxes, why = select_boxes(item, keep, ExportOptions())
        out[name] = why if boxes is None else [b[0] for b in boxes]
    return out


def test_a_version_without_classes_gets_some(client, admin):
    node_id, node = _node(client, admin)
    screen = Screen(client, admin)
    project = screen.ask("POST", "/projects", name="빈 클래스")["id"]
    images = [_image(1, "unlabelled"), _image(2, "unlabelled"), _image(3, "background")]
    v1 = _import(client, admin, node_id, node, project, "v1", images, [])
    assert screen.view(v1)["label_space"]["classes"] == []
    # nothing can be said of an image yet: not even that there is nothing in it
    assert "클래스가 없어" in screen.save(v1, "1.jpg", [], expect=400)["detail"]
    assert screen.view(v1)["draft"] is None

    for wrong in ([], ["  "], ["x" * 129]):
        screen.add(v1, *wrong, expect=400)
    made = screen.add(v1, " car ", "person", "car")
    assert made["added"] == ["car", "person"]
    assert [(c["id"], c["name"]) for c in made["classes"]] == [(0, "car"), (1, "person")]
    draft = made["release_id"]
    assert screen.view(v1)["draft"]["added_classes"] == ["car", "person"] and screen.view(v1)["draft"]["id"] == draft
    assert screen.view(v1)["label_space"]["classes"] == []  # the version itself is as it was
    # labelled while looking at the version (the editor opened there) as well as in the work in progress
    assert [c["name"] for c in screen.item(v1, "1.jpg")["edit"]["classes"]] == ["car", "person"]
    screen.save(v1, "1.jpg", [BOX])
    screen.save(draft, "2.jpg", [])
    # "background" said where there was no class to look for: nobody has labelled it
    assert screen.item(draft, "3.jpg")["edit"]["revision_id"] != screen.item(v1, "3.jpg")["revision_id"]
    assert screen.add(draft, "car", expect=400)["detail"] == "이미 있는 클래스입니다: car"
    v2 = screen.confirm(draft, "v2")
    view = screen.view(v2)
    assert view["stats"]["states"] == {"labelled": 1, "background": 1, "unlabelled": 1} and view["stats"]["partial"] == 0
    assert view["note"] == "클래스를 더함: car, person · 이미지 3장의 라벨을 고침"
    assert _trains(client, v2, [0, 1]) == {"1.jpg": [0], "2.jpg": [], "3.jpg": "unlabelled"}
    screen.add(v1, "bus", expect=409)  # only on the newest version


def test_images_seen_before_are_not_empty_of_a_new_class(client, admin):
    node_id, node = _node(client, admin)
    screen = Screen(client, admin)
    project = screen.ask("POST", "/projects", name="클래스 하나 더")["id"]
    images = [_image(1, "labelled", [BOX]), _image(2, "background"), _image(3, "unlabelled"), _image(4, "background")]
    v1 = _import(client, admin, node_id, node, project, "v1", images, ["car"])
    # an image from before backgrounds said what was looked for
    from badamoa.hub.catalog_models import LabelRevision

    old = screen.item(v1, "4.jpg")["revision_id"]
    with client.app.state.hub.db.session() as db:
        db.get(LabelRevision, old).labelled_class_ids = []
    assert _trains(client, v1, [0]) == {"1.jpg": [0], "2.jpg": [], "3.jpg": "unlabelled", "4.jpg": []}
    assert screen.view(v1)["stats"]["partial"] == 0
    before = screen.view(v1)["digest"]

    draft = screen.add(v1, "truck")["release_id"]
    # put back to the version's labels, which do not say what was looked for: still not empty of the class added
    screen.save(draft, "4.jpg", [[1, 0.5, 0.5, 0.1, 0.1]])
    screen.ask("POST", f"/releases/{draft}/items/{screen.item(draft, '4.jpg')['id']}/revert")
    v2 = screen.confirm(draft, "v2")  # nothing labelled yet: the class alone makes a version
    assert screen.view(v2)["stats"]["partial"] == 3 and "클래스를 더함: truck" in screen.view(v2)["note"]
    left_out = {"1.jpg": "partial", "2.jpg": "partial", "3.jpg": "unlabelled", "4.jpg": "partial"}
    assert _trains(client, v2, [0, 1]) == left_out
    # car alone: as before
    assert _trains(client, v2, [0]) == {"1.jpg": [0], "2.jpg": [], "3.jpg": "unlabelled", "4.jpg": []}
    assert screen.view(v1)["digest"] == before and screen.view(v2)["digest"] != before

    # looked at again: saved as it is, it is known to have no truck
    screen.save(v2, "1.jpg", [BOX])
    draft = screen.save(v2, "2.jpg", [])["release_id"]
    v3 = screen.confirm(draft, "v3")
    assert _trains(client, v3, [0, 1]) == {**left_out, "1.jpg": [0], "2.jpg": []}
    # thrown away, the classes go too
    draft = screen.add(v3, "bus")["release_id"]
    screen.ask("POST", f"/releases/{draft}/discard")
    assert [c["name"] for c in screen.view(v3)["label_space"]["classes"]] == ["car", "truck"]


def test_classes_added_meanwhile_go_along_onto_a_newer_version(client, admin):
    node_id, node = _node(client, admin)
    screen = Screen(client, admin)
    project = screen.ask("POST", "/projects", name="옮기기")["id"]
    first = [_image(1, "labelled", [BOX]), _image(2, "unlabelled")]
    v1 = _import(client, admin, node_id, node, project, "v1", first, ["car"])
    draft = screen.add(v1, "truck")["release_id"]
    screen.save(draft, "2.jpg", [[1, 0.5, 0.5, 0.1, 0.1]])
    v2 = _import(client, admin, node_id, node, project, "v2", [*first, _image(3, "background")], ["car"])
    assert screen.view(draft)["draft"]["behind"]["id"] == v2
    assert screen.ask("POST", f"/releases/{draft}/rebase")["kept"] == 1
    assert [c["name"] for c in screen.view(draft)["label_space"]["classes"]] == ["car", "truck"]
    v3 = screen.confirm(draft, "v3")
    assert _trains(client, v3, [0, 1]) == {"1.jpg": "partial", "2.jpg": [1], "3.jpg": "partial"}
    # and a newer version that has more classes than the work in progress: those are taken over
    draft = screen.save(v3, "1.jpg", [BOX])["release_id"]
    v4 = _import(client, admin, node_id, node, project, "v4", [*first, _image(4, "unlabelled")], ["car", "truck", "bus"])
    screen.ask("POST", f"/releases/{draft}/rebase")
    assert [c["name"] for c in screen.view(draft)["label_space"]["classes"]] == ["car", "truck", "bus"]
    assert screen.view(draft)["draft"]["added_classes"] == [] and screen.view(draft)["draft"]["base"]["id"] == v4
    # other classes under the same numbers: not
    draft = screen.confirm(draft, "v5")
    draft = screen.save(draft, "4.jpg", [BOX])["release_id"]
    _import(client, admin, node_id, node, project, "v6", first, ["bus", "car"])
    assert "클래스 목록이 달라" in screen.ask("POST", f"/releases/{draft}/rebase", expect=409)["detail"]


def test_a_keypoint_class_has_the_points_of_the_others(client, admin):
    node_id, node = _node(client, admin)
    screen = Screen(client, admin)
    project = screen.ask("POST", "/projects", name="점")["id"]
    points = {"count": 2, "names": ["head", "tail"], "skeleton": [[0, 1]]}
    images = [_image(1, "labelled", [[*BOX, 0.4, 0.4, 2, 0.6, 0.6, 2]])]
    v1 = _import(client, admin, node_id, node, project, "v1", images, ["cat"], keypoints=points)
    dog = screen.add(v1, "dog")["classes"][1]
    assert (dog["name"], dog["keypoints"], dog["skeleton"]) == ("dog", ["head", "tail"], [[0, 1]])
