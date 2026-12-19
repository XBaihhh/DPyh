"""Algorithm invariants independent of any task collection."""

import random
import unittest

from traceweave import cgpe, vsr, vtp
from traceweave.inputs import decode


class CoreTests(unittest.TestCase):
    def test_alignment_never_reuses_a_witness(self):
        token = object()
        aligned = vtp.alignment([token, token], [token], lambda a, b: a is b)
        self.assertEqual(len(aligned), 1)

    def test_argument_types_are_distinct(self):
        self.assertFalse(vtp.args_match({"k": False}, {"k": 0}))
        self.assertFalse(vtp.args_match({"k": 0}, {}))
        self.assertTrue(vtp.args_match({"k": None}, {}))

    def test_failure_cannot_get_full_reward(self):
        self.assertLess(vtp.score(1, False, goal_count=1), 1)
        self.assertEqual(vtp.score(0, True, goal_count=0), 1)

    def test_json_rejects_ambiguous_values(self):
        for value in ('{"k":0,"k":1}', "NaN", "Infinity"):
            with self.assertRaises(ValueError):
                decode(value)

    def test_verification_requires_both_gains(self):
        point = vsr.Decision("a", "m", {"x": False}, (), True, 0, 1, 1, ())
        trace = vsr.Trace("t", (point,), 0)
        candidate = vsr.rank_candidates([trace], upstream_weight=0, top_k=1)[0]
        states = []

        def restore(*_):
            states.append({})
            return states[-1]

        def resume(state, action):
            state.update(action)
            return 1

        result = vsr.verify(candidate, {"x": True}, minimum_gain=0, restore=restore, resume=resume)
        self.assertNotEqual(*states)
        self.assertFalse(result.verified)
        self.assertFalse(vsr.select_repairs([result]))

    def test_merge_direct_and_overlapping_edits(self):
        initial = dict.fromkeys("abc", "-")
        pop = cgpe.Population(
            initial, high_capacity=1, specialist_capacity=1, min_improvements=1, min_complement=0
        )
        rng = random.Random()
        pop.register("x", dict(a="x", b="-", c="x"), [1, 0], depth=0)
        pop.update("x", rng)
        pop.register("y", dict(a="-", b="y", c="y"), [0, 1], depth=0)
        pop.update("y", rng)
        self.assertEqual(pop.groups["S"], ["y"])
        pair = pop.choose_pair(rng, max_depth=1)
        self.assertEqual(pair.direct, ("b",))
        self.assertEqual(pair.merge, ("c",))
        child = pop.combine(pair, lambda name, old, x, y: x + y)
        self.assertEqual(child, dict(a="x", b="y", c="xy"))
        self.assertIsNone(pop.choose_pair(rng, max_depth=1))
