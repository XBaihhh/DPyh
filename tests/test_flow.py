"""Exercise the agent and search with opaque, in-memory test doubles."""

import unittest
from uuid import uuid4

from traceweave.agent import Agent
from traceweave.environment import Replay, grade
from traceweave.inputs import MODULES, STAGES
from traceweave.search import evolve


def symbol():
    return uuid4().hex


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.names = {k: symbol() for k in STAGES}
        self.modules = {m: self.names[m] for m in MODULES}
        self.tool, self.value, self.edit = symbol(), symbol(), symbol()
        self.seen = []
        self.agent = Agent(self, 1, dict(success="calls", coverage="calls"))

    def task(self):
        goal = dict(tool=self.tool, args={"v": self.value})
        return dict(
            id=symbol(),
            query=symbol(),
            tools=[dict(name=self.tool)],
            goals=[goal],
            answers=[],
            responses=[dict(**goal, observation=symbol())],
        )

    def usage(self):
        return {"calls": len(self.seen)}

    def ask(self, instruction, context):
        self.seen.append(instruction)
        self.assertFalse({"goals", "responses", "answers"} & context.keys())
        if instruction == self.edit:
            return {"arguments": {"v": self.value}}
        stage = next(k for k, v in self.names.items() if instruction == v)
        if stage == "planner":
            return {"plan": [symbol()]}
        if stage == "selector":
            return {"tool": self.tool}
        if stage == "caller":
            return {"arguments": {}}
        if stage == "synthesizer":
            return {"answer": symbol()}
        if stage == "diagnose":
            return dict(
                steps=[
                    dict(
                        decision_id=d["decision_id"],
                        module=d["module"],
                        suspected_error=d["module"] == "caller",
                        progress_score=0,
                        severity=1,
                        confidence=1,
                        upstream_errors=[],
                    )
                    for d in context["decisions"]
                ]
            )
        if stage == "repair":
            self.assertEqual(context["before"]["steps"], [])
            self.assertNotIn("answer", context)
            return {"arguments": {"v": self.value}}
        if stage == "mutate":
            self.assertTrue(context["verified_repairs"])
            return dict(
                target_module=context["target_module"],
                revised_spec=self.edit,
                general_rule=symbol(),
            )
        self.fail("Unexpected operator")

    def test_unmatched_calls_do_not_count(self):
        task = self.task()
        task["responses"].clear()
        step = Replay(task).execute(**task["goals"][0])
        outcome = grade(task, [step], symbol(), self.agent.rules)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.reward, 0)

    def test_replay_skips_prefix_model_calls(self):
        task = self.task()
        original = self.agent.run(self.modules, task)
        self.seen.clear()
        result = self.agent.run(
            self.modules,
            task,
            source=original,
            ordinal=2,
            replacement={"arguments": task["goals"][0]["args"]},
        )
        self.assertEqual(self.seen, [self.names["synthesizer"]])
        self.assertTrue(result.outcome.success)
        self.assertFalse(original.outcome.success)

    def test_replay_detects_changed_observation(self):
        task = self.task()
        policy = {**self.modules, "caller": self.edit}
        episode = self.agent.run(policy, task)
        task["responses"][0]["observation"] = symbol()
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            self.agent.run(
                policy, task, source=episode, ordinal=3, replacement={"answer": symbol()}
            )

    def test_verified_mutation_reaches_selection(self):
        events = []
        cfg = dict(
            seed=uuid4().int,
            generations=1,
            batch_size=1,
            top_k=1,
            upstream_weight=0,
            minimum_gain=0,
            high_capacity=1,
            specialist_capacity=1,
            min_improvements=1,
            min_complement=0,
            weights=dict(H=1, S=0, M=0),
            combination_probability=0,
            max_depth=1,
        )
        key, policy = evolve(
            self.agent, self.names, self.modules, [self.task()], [self.task()], cfg, events.append
        )
        self.assertTrue(events[-1]["accepted"])
        self.assertEqual(events[-1]["verified"], 1)
        self.assertEqual(events[-1]["means"][key], 1)
        self.assertEqual(policy, {**self.modules, "caller": self.edit})
        self.assertTrue(self.agent.run(policy, self.task()).outcome.success)
