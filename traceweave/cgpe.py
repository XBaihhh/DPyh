"""TraceWeave | CGPE. Preserve complementary policies and recombine their edits."""

from dataclasses import dataclass
from itertools import combinations
from math import fsum, isfinite
from random import Random
from types import MappingProxyType
from typing import Callable, Mapping


@dataclass(frozen=True)
class Candidate:
    modules: Mapping[str, str]
    rewards: tuple[float, ...]
    depth: int

    @property
    def mean(self):
        return sum(self.rewards) / len(self.rewards)

    @property
    def content(self):
        return frozenset(self.modules.items())


@dataclass(frozen=True)
class Benefit:
    value: float
    complement: float
    improvements: int


def benefit(base: Candidate, donor: Candidate) -> Benefit:
    """Measure directional improvement and the smaller of the two gains."""
    n = len(base.rewards)
    if not n or n != len(donor.rewards):
        raise ValueError("Reward vectors must be nonempty and aligned")
    gains = [b - a for a, b in zip(base.rewards, donor.rewards)]
    forward = fsum(max(0.0, x) for x in gains) / n
    reverse = fsum(max(0.0, -x) for x in gains) / n
    return Benefit(forward, min(forward, reverse), sum(x > 0 for x in gains))


@dataclass(frozen=True)
class Pair:
    base: str
    donor: str
    direct: tuple[str, ...]
    merge: tuple[str, ...]
    depth: int
    complement: float


class Population:
    """Maintain high performers, complementary specialists and remaining winners."""

    def __init__(self, initial: Mapping[str, str], *, high_capacity: int,
                 specialist_capacity: int, min_improvements: int,
                 min_complement: float):
        if not initial or high_capacity < 1 or specialist_capacity < 0:
            raise ValueError("Expected initial modules and valid group capacities")
        if min_improvements < 1 or not 0 <= min_complement <= 1:
            raise ValueError("Invalid complement criteria")
        self.initial = dict(initial)
        self.high_capacity = high_capacity
        self.specialist_capacity = specialist_capacity
        self.min_improvements = min_improvements
        self.min_complement = min_complement
        self.records: dict[str, Candidate] = {}
        self.active: list[str] = []
        self.groups = {"H": [], "S": [], "M": []}
        self.wins = {}
        self.seen = set()
        self.attempted = set()

    def register(self, key: str, modules: Mapping[str, str], rewards, *, depth: int):
        """Use aligned rewards. A single-module edit inherits its parent's depth."""
        if key in self.records or modules.keys() != self.initial.keys():
            raise ValueError("Expected a new key and a complete set of modules")
        vector = tuple(map(float, rewards))
        if not vector or not all(map(isfinite, vector)) or depth < 0:
            raise ValueError("Expected finite rewards and nonnegative depth")
        if self.records and len(vector) != len(next(iter(self.records.values())).rewards):
            raise ValueError("Reward vector length changed")
        record = Candidate(MappingProxyType(dict(modules)), vector, depth)
        self.seen.add(record.content)
        self.records[key] = record

    def _eligible(self, gain):
        return (gain.improvements >= self.min_improvements
                and gain.complement > self.min_complement)

    def update(self, key: str, rng: Random) -> list[str]:
        """Recompute group membership and return the evicted candidate keys."""
        pool = list(self.active)
        if key not in pool:
            pool.append(key)
        self.wins = dict.fromkeys(pool, 0)
        for column in zip(*(self.records[k].rewards for k in pool)):
            best = max(column)
            tied = [k for k, value in zip(pool, column) if value == best]
            self.wins[rng.choice(tied)] += 1

        high = sorted(pool, key=lambda k: -self.records[k].mean)[:self.high_capacity]
        remaining = [k for k in pool if k not in high]
        ranks = {}
        for k in remaining:
            gains = [benefit(self.records[h], self.records[k]) for h in high]
            if any(self._eligible(g) for g in gains):
                ranks[k] = (-max(g.value for g in gains), -max(g.complement for g in gains),
                            -self.records[k].mean)
        special = sorted(ranks, key=ranks.get)[:self.specialist_capacity]
        middle = [k for k in remaining if k not in special and self.wins[k]]
        self.groups = {"H": high, "S": special, "M": middle}
        keep = set(high + special + middle)
        self.active = [k for k in pool if k in keep]
        return [k for k in pool if k not in keep]

    def sample_parent(self, rng: Random, weights: Mapping[str, float]) -> tuple[str, str]:
        """Draw a nonempty group by weight, then a member uniformly."""
        groups = [g for g in ("H", "M", "S") if self.groups[g] and weights[g] > 0]
        if not groups:
            raise ValueError("No active group has positive weight")
        group = rng.choices(groups, weights=[weights[g] for g in groups])[0]
        return group, rng.choice(self.groups[group])

    def _signature(self, a, b):
        return frozenset((self.records[a].content, self.records[b].content))

    def _layout(self, base, donor, depth):
        a, b = self.records[base], self.records[donor]
        gain = benefit(a, b)
        if not self._eligible(gain):
            return None
        direct, merge = [], []
        for name, original in self.initial.items():
            if b.modules[name] in (original, a.modules[name]):
                continue
            target = direct if a.modules[name] == original else merge
            target.append(name)
        if not merge:
            preview = dict(a.modules)
            preview.update({m: b.modules[m] for m in direct})
            if frozenset(preview.items()) in self.seen:
                return None
        return Pair(base, donor, tuple(direct), tuple(merge), depth, gain.complement)

    def choose_pair(self, rng: Random, *, max_depth: int) -> Pair | None:
        """Prefer a stronger base, reversing direction if only the reverse works."""
        members = [k for g in ("H", "S", "M") for k in self.groups[g]]
        choices = []
        for a, b in combinations(members, 2):
            first, second = self.records[a], self.records[b]
            depth = max(first.depth, second.depth) + 1
            if depth > max_depth or self._signature(a, b) in self.attempted:
                continue
            if second.mean > first.mean:
                a, b = b, a
            pair = self._layout(a, b, depth) or self._layout(b, a, depth)
            if pair is None:
                continue
            if not choices or pair.complement > choices[0].complement:
                choices = [pair]
            elif pair.complement == choices[0].complement:
                choices.append(pair)
        return rng.choice(choices) if choices else None

    def combine(self, pair: Pair, merge: Callable[[str, str, str, str], str]) -> dict | None:
        """Copy independent changes and delegate only overlapping edits to merge."""
        signature = self._signature(pair.base, pair.donor)
        if signature in self.attempted:
            return None
        self.attempted.add(signature)
        a = self.records[pair.base].modules
        b = self.records[pair.donor].modules
        child = dict(a)
        for m in pair.direct:
            child[m] = b[m]
        for m in pair.merge:
            value = merge(m, self.initial[m], a[m], b[m])
            if not isinstance(value, str) or not value.strip():
                return None
            child[m] = value.strip()
        content = frozenset(child.items())
        if content in self.seen:
            return None
        self.seen.add(content)
        return child
