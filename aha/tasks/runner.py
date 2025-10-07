from __future__ import annotations

from .attention_task_base import TaskConfig
from .sequence_imitation import SequenceImitationTask
from .mirror_task import MirrorTask
from .hold_task import HoldTask


def run_task(mode: str, duration_seconds: int, camera_index: int) -> None:
    mapping = {
        "sequence": SequenceImitationTask(),
        "mirror": MirrorTask(),
        "hold": HoldTask(),
    }
    task = mapping[mode]
    score = task.run(TaskConfig(duration_seconds=duration_seconds, camera_index=camera_index))
    print(f"Task {task.name()} finished. Score={score:.3f}")


