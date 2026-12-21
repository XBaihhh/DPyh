"""Modular tool agent with replayable decision boundaries."""

from dataclasses import dataclass

from .client import InvalidOutput
from .environment import Replay, grade, Outcome
from .inputs import text
from .vtp import canonical


@dataclass(frozen=True)
class Point:
    module: str
    context: dict
    action: dict
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class Episode:
    task: dict
    points: list[Point]
    steps: list[dict]
    answer: str
    outcome: Outcome


def validate(module, action, tools):
    field = {"planner": "plan", "selector": "tool", "caller": "arguments", "synthesizer": "answer"}[
        module
    ]
    if not isinstance(action, dict) or set(action) != {field}:
        raise InvalidOutput(f"Expected one {field} field")
    value = action[field]
    if module == "planner":
        valid = isinstance(value, list) and all(map(text, value))
    elif module == "selector":
        valid = value is None or (text(value) and value in tools)
    elif module == "caller":
        valid = isinstance(value, dict)
    else:
        valid = text(value)
    if not valid:
        raise InvalidOutput(f"Invalid {module} action")
    return value


class Agent:
    def __init__(self, client, max_steps, rules, *, environment=Replay, scorer=grade):
        self.client = client
        self.max_steps = max_steps
        self.rules = rules
        self.environment = environment
        self.scorer = scorer

    def run(self, modules, task, *, source=None, ordinal=None, replacement=None):
        """Rebuild a prefix from recorded actions, then generate only its suffix."""
        env = self.environment(task)
        tools = {card["name"]: card for card in task["tools"]}
        points, steps, producers = [], [], []
        if source is not None:
            if task is not source.task or not 0 <= ordinal < len(source.points):
                raise ValueError("Invalid replay boundary")

        def decide(module, dependencies, **context):
            index = len(points)
            context.update(query=task["query"], steps=list(steps))
            if source is not None and index <= ordinal:
                original = source.points[index]
                if original.module != module or canonical(original.context) != canonical(context):
                    raise RuntimeError("Replay diverged from the recorded prefix")
                action = original.action if index < ordinal else replacement
            else:
                action = self.client.ask(modules[module], context)
            result = validate(module, action, tools)
            points.append(Point(module, context, action, tuple(dependencies)))
            return str(index), result

        root, plan = decide("planner", (), tools=task["tools"], max_steps=self.max_steps)
        for index, subgoal in enumerate(plan[: self.max_steps]):
            deps = [root, *producers]
            focus = dict(plan=plan, index=index, subgoal=subgoal)
            selector, tool = decide("selector", deps, **focus, tools=task["tools"])
            if tool is None:
                continue
            caller, args = decide("caller", [*deps, selector], **focus, tool=tools[tool])
            steps.append(env.execute(tool, args))
            producers.append(caller)
        _, answer = decide("synthesizer", [root, *producers])
        if source is not None and len(points) <= ordinal:
            raise RuntimeError("Replay did not reach the selected decision")
        outcome = self.scorer(task, steps, answer, self.rules)
        return Episode(task, points, steps, answer, outcome)
