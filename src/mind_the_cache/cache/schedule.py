"""LPD decoding schedules: which cache rows exist, arrive and are queried at each step.

A step sees ``past`` committed rows, writes ``added`` context rows (the class row or the
tokens sampled at the previous step) and ``queries`` temporary position-query rows.
Context rows can read ``live = past + added`` keys; queries read all ``end`` keys.
"""
from dataclasses import dataclass
from importlib import resources
import json
from pathlib import Path


@dataclass(frozen=True)
class Step:
    past: int
    added: int
    queries: int

    @property
    def live(self):
        return self.past + self.added

    @property
    def end(self):
        return self.live + self.queries


def group_size_table(path=None):
    """The released group-size lookup, or a compatible JSON file at ``path``."""
    if path:
        return json.loads(Path(path).read_text())
    text = resources.files("mind_the_cache.cache").joinpath("group_sizes_lookup.json").read_text()
    return json.loads(text)


def load_groups(resolution, count, path=None):
    lookup = group_size_table(path)
    key = f"{count} steps"
    groups = lookup[f"{resolution} resolution"][key]
    if len(groups) != count or sum(groups) != (resolution // 16) ** 2:
        raise ValueError("The schedule and the image grid disagree")
    return groups


def matched_schedules(path=None):
    group = load_groups(256, 20, path)
    if group[0] != 1 or group.count(20) != 3:
        raise ValueError("The matched schedules require the 20-step, 256-token LPD group sizes")
    remaining = group[1:]
    for _ in range(3):
        remaining.remove(20)
    remaining.sort()
    low, high = remaining[:8], remaining[8:]
    return dict(small_first=[1, 20, *low, 20, *high, 20], large_first=[1, 20, *high, 20, *low, 20])


GROUP_ORDERS = ("released", "small_first", "large_first")


def run_groups(resolution, count, path, group_order="released"):
    if group_order == "released":
        return load_groups(resolution, count, path)
    if (resolution, count) != (256, 20) or group_order not in GROUP_ORDERS:
        raise ValueError("Matched group orders require the 256-pixel, 20-step schedule")
    return matched_schedules(path)[group_order]


def steps(groups):
    if not groups or any(type(n) is not int or n <= 0 for n in groups):
        raise ValueError("Expected a nonempty sequence of positive integer group sizes")
    plan = []
    past, added = 0, 1  # First the class embedding, then the preceding sampled group.
    for queries in groups:
        plan.append(Step(past, added, queries))
        past += added
        added = queries
    return plan


def schedule_summary(groups):
    plan = steps(groups)
    future = sum(s.added * (len(plan) - i - 1) for i, s in enumerate(plan))
    committed = sum(s.added for s in plan)
    assert future == sum(s.past for s in plan)
    return dict(steps=len(plan), image_tokens=sum(groups), context_entries=committed,
                later_context_visits=future, mean_later_steps=future / committed,
                current_and_later_visits=sum(s.live for s in plan),
                max_query_group=max(groups), temporary_query_entries=sum(groups))
