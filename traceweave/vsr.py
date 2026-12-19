"""TraceWeave | VSR. Rank suspect decisions and verify isolated repairs."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from typing import Callable, Iterable


@dataclass(frozen=True)
class Decision:
    """An action and its diagnosis, with dependencies in execution order."""

    decision_id: str
    module: str
    action: dict
    depends_on: tuple[str, ...]
    suspected_error: bool
    progress_score: float
    severity: float
    confidence: float
    upstream_errors: tuple[str, ...]


@dataclass(frozen=True)
class Trace:
    trace_id: str
    decisions: tuple[Decision, ...]
    reward: float


@dataclass(frozen=True)
class Candidate:
    trace: Trace
    ordinal: int
    priority: float

    @property
    def point(self) -> Decision:
        return self.trace.decisions[self.ordinal]


def _influence(trace):
    ancestors = {}
    descendants, reports = Counter(), Counter()
    for point in trace.decisions:
        if point.decision_id in ancestors or not set(point.depends_on) <= ancestors.keys():
            raise ValueError("Decisions must be unique and follow their dependencies")
        upstream = set(point.depends_on)
        for dependency in point.depends_on:
            upstream.update(ancestors[dependency])
        errors = set(point.upstream_errors)
        if len(errors) != len(point.upstream_errors) or not errors <= upstream:
            raise ValueError("Reported upstream errors must reference distinct ancestors")
        ancestors[point.decision_id] = upstream
        descendants.update(upstream)
        reports.update(errors)
    return descendants, reports


def rank_candidates(traces: Iterable[Trace], *, upstream_weight: float,
                    top_k: int) -> list[Candidate]:
    """Rank diagnosed errors by impact, confidence and downstream influence."""
    if top_k < 0 or not math.isfinite(upstream_weight):
        raise ValueError("Invalid ranking arguments")
    ranked = []
    for trace in traces:
        descendants, reports = _influence(trace)
        scale = max(1, 2 * (len(trace.decisions) - 1))
        for ordinal, point in enumerate(trace.decisions):
            scores = (point.progress_score, point.severity, point.confidence)
            if type(point.suspected_error) is not bool or any(
                type(s) not in (int, float) or not 0 <= s <= 1 for s in scores
            ):
                raise ValueError("Expected a boolean diagnosis and scores in [0, 1]")
            if not point.suspected_error:
                continue
            key = point.decision_id
            upstream = (descendants[key] + reports[key]) / scale
            priority = ((1 - point.progress_score) * point.severity * point.confidence
                        * (1 + upstream_weight * upstream))
            if priority > 0:
                ranked.append(Candidate(trace, ordinal, priority))
    ranked.sort(key=lambda c: (-c.priority, c.ordinal, c.trace.trace_id))
    return ranked[:top_k]


@dataclass(frozen=True)
class Repair:
    candidate: Candidate
    alternative: dict
    reward_gain: float
    gain_over_control: float
    verified: bool


def _canonical(action):
    return json.dumps(action, sort_keys=True, allow_nan=False)


def verify(candidate: Candidate, alternative: dict, *, minimum_gain: float,
           restore: Callable[[Trace, int], object],
           resume: Callable[[object, dict], float]) -> Repair:
    """Compare a replacement against the recorded outcome and a fresh control.

    restore must return an independent copy of the same pre-action state
    with the original policy. resume applies one action and returns a reward.
    """
    original = candidate.point.action
    if not isinstance(alternative, dict) or alternative.keys() != original.keys():
        raise ValueError("Replacement must preserve action fields")
    if _canonical(original) == _canonical(alternative):
        raise ValueError("Replacement must change the action")

    def branch(action):
        state = restore(candidate.trace, candidate.ordinal)
        return resume(state, deepcopy(action))

    control = branch(original)
    repaired = branch(alternative)
    gain = repaired - candidate.trace.reward
    control_gain = repaired - control
    if not all(map(math.isfinite, (gain, control_gain, minimum_gain))):
        raise ValueError("Repair gains and margin must be finite")
    verified = gain > minimum_gain and control_gain > minimum_gain
    return Repair(candidate, deepcopy(alternative), gain, control_gain, verified)


def select_repairs(repairs: Iterable[Repair]) -> list[Repair]:
    """Keep verified evidence for the module with the best worst-case gain."""
    valid = [r for r in repairs if r.verified]
    if not valid:
        return []
    best = max(valid, key=lambda r: (min(r.reward_gain, r.gain_over_control),
                                     r.candidate.priority))
    return [r for r in valid if r.candidate.point.module == best.candidate.point.module]
