"""Offline tool replay and generic, externally selected scoring criteria."""

from dataclasses import dataclass

from . import vtp
from .inputs import call_key


@dataclass(frozen=True)
class Outcome:
    success: bool
    coverage: float
    reward: float


class Replay:
    def __init__(self, task):
        self.responses = {
            call_key(row["tool"], row["args"]): row["observation"] for row in task["responses"]
        }

    def execute(self, tool, args):
        key = call_key(tool, args)
        return dict(
            tool=tool, args=args, matched=key in self.responses, observation=self.responses.get(key)
        )


def grade(task, steps, answer, rules):
    """Count only replayed calls, preserving their order and multiplicity."""
    goals = task["goals"]
    valid = [s for s in steps if s["matched"]]
    hits = len(vtp.alignment(goals, valid))
    calls_ok = bool(goals) and hits == len(goals)
    answer_ok = answer.strip() in {a.strip() for a in task["answers"]}
    success = {"answer": answer_ok, "calls": calls_ok, "both": calls_ok and answer_ok}[
        rules["success"]
    ]
    count = len(goals)
    if rules["coverage"] == "calls_and_outcome":
        count += 1
        hits += int(success)
    coverage = hits / count if count else 0.0
    return Outcome(success, coverage, vtp.score(coverage, success, goal_count=count))
