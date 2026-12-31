"""Each person's own order of cards and lists: kept on the Hub per person, one screen at a time."""

from __future__ import annotations

from test_catalog import hub  # noqa: F401  (the fixture)


def test_orders_are_per_person_and_per_screen(client, admin):
    assert client.get("/api/me/orders", headers=admin).json() == {}

    saved = client.put("/api/me/orders/review.projects", json={"ids": ["b", "a", "b", "c"]}, headers=admin).json()
    assert saved == {"review.projects": ["b", "a", "c"]}  # an id twice keeps its first place
    client.put("/api/me/orders/nodes", json={"ids": ["n2", "n1"]}, headers=admin)
    assert client.get("/api/me/orders", headers=admin).json() == {"review.projects": ["b", "a", "c"], "nodes": ["n2", "n1"]}

    # another person has none of them
    client.post("/api/users", json={"username": "kim", "password": "kim-orders-pw"}, headers=admin)
    token = client.post("/api/auth/login", json={"username": "kim", "password": "kim-orders-pw"}).json()["token"]
    kim = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/me/orders", headers=kim).json() == {}

    # an empty order: back to the screen's own
    assert client.put("/api/me/orders/nodes", json={"ids": []}, headers=admin).json() == {"review.projects": ["b", "a", "c"]}
    assert client.get("/api/me/orders").status_code == 401


def test_starred_datasets_come_first_for_whoever_starred_them(hub, tmp_path):  # noqa: F811
    from sample_data import make_yolo
    from test_catalog import _import

    project = hub.post("/api/projects", json={"name": "별"}).json()["id"]
    root = make_yolo(tmp_path / "ds")
    for name in ("a", "b", "c"):
        _import(hub, project, root, "v1", dataset=name)
    lists = {
        "tree": lambda c: [d["name"] for d in c.get(f"/api/projects/{project}/datasets").json()],
        "vectors": lambda c: [r["release"]["dataset"] for r in c.get(f"/api/projects/{project}/explore/versions").json()],
        "card": lambda c: [
            d["name"] for p in c.get("/api/project-cards").json() if p["id"] == project for d in p["recent"]
        ],
    }
    assert lists["tree"](hub) == lists["vectors"](hub) == ["a", "b", "c"] and lists["card"](hub) == ["c", "b", "a"]
    ids = {d["name"]: d["id"] for d in hub.get(f"/api/projects/{project}/datasets").json()}
    hub.put("/api/me/orders/datasets.starred", json={"ids": [ids["b"]]}).raise_for_status()
    assert lists["tree"](hub) == lists["vectors"](hub) == ["b", "a", "c"] and lists["card"](hub) == ["b", "c", "a"]
    home = next(p for p in hub.get("/api/home").json()["projects"] if p["id"] == project)
    assert home["recent"][0]["name"] == "b"

    # nobody else's lists change, and arranging any number of screens does not let the stars go
    hub.post("/api/users", json={"username": "lee", "password": "lee-stars-pw"}).raise_for_status()
    token = hub.post("/api/auth/login", json={"username": "lee", "password": "lee-stars-pw"}).json()["token"]
    other = hub.get(f"/api/projects/{project}/datasets", headers={"Authorization": f"Bearer {token}"}).json()
    assert [d["name"] for d in other] == ["a", "b", "c"]
    for n in range(205):
        kept = hub.put(f"/api/me/orders/screen.{n}", json={"ids": ["x"]}).json()
    assert len(kept) == 200 and kept["datasets.starred"] == [ids["b"]]
    hub.put("/api/me/orders/datasets.starred", json={"ids": []}).raise_for_status()
    assert lists["tree"](hub) == ["a", "b", "c"]
