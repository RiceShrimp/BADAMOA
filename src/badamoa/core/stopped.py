"""What is said of a job that stopped because the program running it did: nothing was wrong with the job itself."""

from __future__ import annotations

HUB = "Hub가 꺼지면서 이 PC에서 돌던"
NODE = "서버가 꺼지거나 MOA 프로그램이 다시 켜지면서"
AWAY = "서버와 연결이 끊긴 사이"


def why(job_type: str, with_hub: bool) -> str:
    """``with_hub``: the server is the Hub's own PC, whose node runs inside the Hub's program and stops with it."""
    who = HUB if with_hub else NODE
    # (how a training goes on from its checkpoint is said beside it: ``hub.training``)
    return f"{who} 학습이 멈췄습니다." if job_type == "train.run" else f"{who} 작업이 멈췄습니다. 다시 시작하세요."


def interrupted(error: str | None) -> bool:
    """The job was stopped from outside: its log holds no cause to look for."""
    return bool(error) and error.startswith((HUB, NODE, AWAY))
