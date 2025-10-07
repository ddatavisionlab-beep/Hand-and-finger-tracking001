from __future__ import annotations

from .attention_task_base import AttentionTask


class HoldTask(AttentionTask):
    def __init__(self) -> None:
        self.target = (1, 1, 0, 0, 0)  # e.g., two-finger hold

    def name(self) -> str:
        return "hold"

    def step(self, fv) -> float:
        same = sum(1 for i in range(5) if fv.is_open[i] == self.target[i])
        return (same / 5.0 - 0.5) * 2.0


