"""Built-in job implementations, run as a subprocess:

    python -m badamoa.node.builtin <type> <params.json> <result.json>

stdout/stderr are streamed to the Hub as the job log; the JSON written to
``result.json`` becomes the job result. Plugin jobs (trainers, labelers, …)
will follow the same contract from their own virtual environments.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from badamoa.core import sysinfo


def system_info(_: dict[str, Any]) -> dict[str, Any]:
    info = sysinfo.static_info()
    print(f"host    : {info['hostname']}")
    print(f"os      : {info['os_release']} ({info['arch']})")
    print(f"cpu     : {info['cpu_count']} logical cores")
    print(f"memory  : {info['memory_total_mb']} MB")
    if not info["gpus"]:
        print("gpu     : (NVIDIA GPU를 찾지 못했습니다)")
    for gpu in info["gpus"]:
        print(f"gpu {gpu['index']}   : {gpu['name']} {gpu['memory_total_mb']} MB, driver {gpu['driver_version']}")
    metrics = sysinfo.metrics()
    print(f"disk    : {metrics['disk_free_gb']} GB free / {metrics['disk_total_gb']} GB")
    return {"info": info, "metrics": metrics}


def debug_sleep(params: dict[str, Any]) -> dict[str, Any]:
    seconds = int(params.get("seconds", 10))
    message = str(params.get("message", "tick"))
    for i in range(1, seconds + 1):
        print(f"{message} {i}/{seconds}", flush=True)
        time.sleep(1)
    if params.get("fail"):
        raise RuntimeError("fail=true 로 요청된 의도적 실패")
    return {"slept_seconds": seconds}


def system_gpu(_: dict[str, Any]) -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"CUDA_VISIBLE_DEVICES={visible or '(설정 안 됨)'}")
    assigned = [int(x) for x in visible.split(",") if x.strip().isdigit()]
    found = [g for g in sysinfo.gpus() if g["index"] in assigned]
    for gpu in found:
        print(
            f"gpu {gpu['index']}: {gpu['name']} · {gpu['memory_used_mb']}/{gpu['memory_total_mb']} MB · "
            f"{gpu['utilization_pct']}% · {gpu['temperature_c']}°C · {gpu['power_w']} W"
        )
    if len(found) != len(assigned) or not assigned:
        raise RuntimeError("배정받은 GPU를 찾지 못했습니다.")
    return {"assigned": assigned, "gpus": found}


def data_import(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import importer

    return importer.run(params)


def data_export(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import exporter

    return exporter.run_download(params)


def data_sync(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import sync

    return sync.run(params)


def data_videos(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import video

    return video.look(params)


def data_frames(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import frames

    return frames.sweep(params)


def data_check(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import sync

    return sync.check(params)


def train_run(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import trainer

    return trainer.run(params)


def template_check(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import checker

    return checker.run(params)


def model_run(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import modelops

    return modelops.run(params)


def model_embed(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import embedder

    return embedder.run(params)


def model_serve(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import serving

    return serving.run(params)


def model_draw(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import serving_video

    return serving_video.draw(params)


def module_run(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import modules

    return modules.run(params)


def env_check(params: dict[str, Any]) -> dict[str, Any]:
    from badamoa.node import containers, envs

    if params.get("kind") == "docker":  # a registered Docker image: have it here, then run Python in it
        home = os.environ.get("BADAMOA_NODE_HOME")
        if not home:
            raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
        image = str(params.get("image", ""))
        image_id = containers.ensure(Path(home).resolve(), image)
        gpus = bool((containers.capability() or {}).get("gpu"))
        done = containers.run_python(image, envs.PROBE, gpus=gpus)
        if done.returncode != 0:
            raise RuntimeError(f"이미지 안의 Python이 오류로 끝났습니다: {done.stderr.strip()[-400:]}")
        found = {"ok": True, "image": image, "image_id": image_id, **json.loads(done.stdout.strip().splitlines()[-1])}
    else:
        found = envs.check(str(params.get("python", "")))
    print(f"python  : {found.get('python')} ({found.get('executable')})")
    for name, version in found.get("packages", {}).items():
        print(f"{name:<8}: {version}")
    if "cuda" in found:
        gpus = ", ".join(found.get("gpus") or []) if found["cuda"] else "PyTorch가 GPU를 쓰지 못합니다 (CPU만)"
        print(f"GPU     : {gpus}")
    return found


def env_prepare(params: dict[str, Any]) -> dict[str, Any]:
    """Build a template's environment ahead of its first training, so that one does not wait for the install."""
    from badamoa.node import containers, envs

    home = os.environ.get("BADAMOA_NODE_HOME")
    if not home:
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    started = time.monotonic()
    spec = params.get("environment") or {}
    if spec.get("kind") == "docker":  # an image: pull it now
        image_id = containers.ensure(Path(home).resolve(), str(spec.get("image", "")))
        took = time.monotonic() - started
        print(f"{params.get('template', '')} Docker 이미지 준비됨: {spec.get('image')} ({image_id[:19]}, {took:.0f}초)")
        return {"image": spec.get("image"), "image_id": image_id}
    get = None
    if spec.get("wheels") and os.environ.get("BADAMOA_HUB_URL"):  # in-house wheels come from the Hub
        import httpx

        from badamoa.node import trainer

        hub, token = os.environ["BADAMOA_HUB_URL"], os.environ.get("BADAMOA_NODE_TOKEN", "")
        client = httpx.Client(base_url=hub, headers={"Authorization": f"Bearer {token}"}, timeout=120)
        get = trainer.package_getter(client)
    python = envs.resolve(Path(home).resolve(), spec, print, get)
    installed = envs.packages(python)
    took = time.monotonic() - started
    print(f"{params.get('template', '')} 환경 준비됨: {python} (패키지 {len(installed)}개, {took:.0f}초)")
    return {"python": str(python), "packages": len(installed)}


def env_remove(params: dict[str, Any]) -> dict[str, Any]:
    """Take a template's installed environment off this node (a virtual environment, or an image BADAMOA pulled)."""
    from badamoa.node import containers, envs

    home = os.environ.get("BADAMOA_NODE_HOME")
    if not home:
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    spec = params.get("environment") or {}
    if spec.get("kind") == "docker":
        return containers.remove(Path(home).resolve(), str(spec.get("image", "")))
    return envs.remove(Path(home).resolve(), spec)


def env_push(params: dict[str, Any]) -> dict[str, Any]:
    """Push an image this machine has to its registry (the Hub's own node does this for the Hub's registry: ``via``
    is the same image as ``localhost:<port>/…``, which Docker pushes to without HTTPS)."""
    from badamoa.node import containers, registries

    image = str(params.get("image") or "")
    via = str(params.get("via") or image)
    command = containers.docker()
    if not command:
        raise RuntimeError("이 PC에 Docker가 없습니다.")
    if containers.image_id(image) is None:
        raise RuntimeError(f"이 PC의 Docker에 이미지가 없습니다: {image}. 이미지를 만든 PC에서 docker push 하세요.")
    if via != image:
        tagged = subprocess.run([command, "tag", image, via], capture_output=True, text=True, check=False)
        if tagged.returncode != 0:
            raise RuntimeError(f"이미지에 {via} 이름을 붙이지 못했습니다: {tagged.stderr.strip()[-300:]}")
    print(f"레지스트리에 올립니다: {image}" + (f" (이 PC에서는 {via})" if via != image else ""), flush=True)
    try:
        ok, said = containers.stream([command, "push", via], lambda line: print(line, flush=True))
    finally:
        if via != image:
            subprocess.run([command, "rmi", via], capture_output=True, check=False)  # only that extra name
    if not ok:
        hint = " 레지스트리가 HTTPS 없이 열려 있으면 이 PC의 Docker가 허용해야 합니다." if registries.refused(said) else ""
        raise RuntimeError(f"올리지 못했습니다: {said.splitlines()[-1] if said else image}.{hint}")
    print(f"올렸습니다: {image}", flush=True)
    return {"image": image, "pushed": True}


def node_clean(params: dict[str, Any]) -> dict[str, Any]:
    """Remove what BADAMOA kept here, of one kind: the items named, or all (the Hub checked no job uses them)."""
    from badamoa.node import storage

    home = os.environ.get("BADAMOA_NODE_HOME")
    if not home:
        raise RuntimeError("이 작업은 Node Agent가 실행해야 합니다.")
    kind = str(params.get("kind") or "")
    if not kind:  # only measure again (the agent measures after this job)
        print("저장한 것을 다시 잽니다.")
        return {"removed": 0, "bytes": 0}
    running = {j for j in os.environ.get("BADAMOA_RUNNING", "").split(",") if j}
    items = list(params.get("items") or [])
    return storage.clean(Path(home).resolve(), kind, items, bool(params.get("all")), running=running)


def node_docker_move(params: dict[str, Any]) -> dict[str, Any]:
    """Move Docker's images to another disk (an admin asked; ``docker_root``). No other job runs meanwhile."""
    from badamoa.node import docker_root

    running = [j for j in os.environ.get("BADAMOA_RUNNING", "").split(",") if j]
    return docker_root.move(
        str(params.get("target") or ""),
        remove_old=bool(params.get("remove_old", True)),
        stop_containers=bool(params.get("stop_containers", False)),
        running_jobs=running,
    )


HANDLERS = {
    "system.info": system_info,
    "system.gpu": system_gpu,
    "debug.sleep": debug_sleep,
    "data.import": data_import,
    "data.export": data_export,
    "data.sync": data_sync,
    "data.check": data_check,
    "data.videos": data_videos,
    "data.frames": data_frames,
    "train.run": train_run,
    "model.run": model_run,
    "model.serve": model_serve,
    "model.draw": model_draw,
    "model.embed": model_embed,
    "module.run": module_run,
    "template.check": template_check,
    "env.check": env_check,
    "env.prepare": env_prepare,
    "env.remove": env_remove,
    "env.push": env_push,
    "node.clean": node_clean,
    "node.docker_move": node_docker_move,
}


def main(argv: list[str]) -> int:
    job_type, params_path, result_path = argv
    handler = HANDLERS.get(job_type)
    if handler is None:
        print(f"이 노드는 작업 유형 {job_type!r} 을 지원하지 않습니다.", file=sys.stderr)
        return 2
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    try:
        result = handler(params)
    except (RuntimeError, ValueError, FileNotFoundError) as e:  # anticipated: one clear line, no traceback
        print(f"실패: {e}", file=sys.stderr)
        return 1
    Path(result_path).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
