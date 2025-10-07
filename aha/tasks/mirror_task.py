from __future__ import annotations

from .attention_task_base import AttentionTask


class MirrorTask(AttentionTask):
    def name(self) -> str:
        return "mirror"

    def step(self, fv) -> float:
        # Encourage alternating symmetry patterns: 10101 or 01010
        pattern_a = (1, 0, 1, 0, 1)
        pattern_b = (0, 1, 0, 1, 0)
        score = 0
        score += sum(1 for i in range(5) if fv.is_open[i] == pattern_a[i])
        score = max(score, sum(1 for i in range(5) if fv.is_open[i] == pattern_b[i]))
        return (score / 5.0 - 0.5) * 2.0


