from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

from .attention_task_base import AttentionTask


Gesture = Tuple[int, int, int, int, int]  # open bits thumb->pinky


def random_gesture() -> Gesture:
    return tuple(random.randint(0, 1) for _ in range(5))  # type: ignore[return-value]


def gesture_similarity(a: Gesture, b: Gesture) -> float:
    same = sum(1 for i in range(5) if a[i] == b[i])
    return same / 5.0


class SequenceImitationTask(AttentionTask):
    def __init__(self, seed: int = 42) -> None:
        random.seed(seed)
        self.sequence: List[Gesture] = [random_gesture() for _ in range(4)]
        self.idx = 0

    def name(self) -> str:
        return "sequence"

    def step(self, fv) -> float:
        target = self.sequence[self.idx]
        sim = gesture_similarity(target, fv.is_open)  # fv.is_open is a 5-tuple
        # advance slowly to force stability
        if sim > 0.9:
            self.idx = (self.idx + 1) % len(self.sequence)
        # score centered at 0
        return (sim - 0.5) * 2.0


