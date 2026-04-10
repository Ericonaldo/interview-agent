"""
Round: Focus Pack 01 / Q8
Title: Build a Pipeline Parallel Fill-Drain Schedule
Suggested time: 40 min
Difficulty: Medium

Problem:
Implement a simple schedule builder for pipeline-parallel training with
fill-drain execution.

Return a time-major table. Each row is one time step, and each column is one stage.
Each cell is either:
- `None`
- `("fwd", microbatch_id)`
- `("bwd", microbatch_id)`

Rules:
- Forward pass uses standard pipeline fill:
  stage `s` processes microbatch `m` at time `t = s + m`
- Backward pass starts after all forward work finishes
- Backward drains in reverse:
  stage `s` processes microbatch `m` after the last forward wave reaches the end
- Each stage can process at most one action per time step

Implement:
1. `build_fill_drain_schedule`
2. `count_stage_bubbles`

Requirements:
- Every forward and backward action must appear exactly once
- Output should be easy to inspect by printing
- `count_stage_bubbles` should return the number of `None` cells per stage

Stretch discussion:
- How would a 1F1B schedule reduce bubble time?
- What extra state is needed when multiple virtual pipeline stages share one device?
"""

from __future__ import annotations

from collections.abc import Sequence


Action = tuple[str, int] | None


def build_fill_drain_schedule(
    num_stages: int,
    num_microbatches: int,
) -> list[list[Action]]:
    """
    Returns:
        schedule[time_step][stage_id] -> Action
    """
    # TODO:
    # 1. Allocate enough time steps for forward fill plus backward drain.
    # 2. Place all forward actions.
    # 3. Place all backward actions.
    # 4. Leave idle cells as `None`.
    raise NotImplementedError("Implement build_fill_drain_schedule")


def count_stage_bubbles(schedule: Sequence[Sequence[Action]]) -> list[int]:
    """
    Returns:
        per-stage idle slot counts
    """
    # TODO:
    raise NotImplementedError("Implement count_stage_bubbles")


if __name__ == "__main__":
    try:
        schedule = build_fill_drain_schedule(num_stages=4, num_microbatches=3)
        bubbles = count_stage_bubbles(schedule)
    except NotImplementedError as exc:
        print(exc)
    else:
        for time_step, row in enumerate(schedule):
            print(time_step, row)
        print("bubbles:", bubbles)
