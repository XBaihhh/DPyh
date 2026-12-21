"""Validate private inputs, run search and evaluate a frozen policy."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from . import inputs
from .agent import Agent
from .client import Client
from .search import evolve


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def evaluate(agent, modules, tasks, output):
    successes = 0
    total_reward = total_coverage = 0.0
    with (output / "outcomes.jsonl").open("x", encoding="utf-8") as stream:
        for task in tasks:
            outcome = agent.run(modules, task).outcome
            stream.write(json.dumps(dict(id=task["id"], **asdict(outcome)), allow_nan=False) + "\n")
            successes += outcome.success
            total_reward += outcome.reward
            total_coverage += outcome.coverage
    n = len(tasks)
    return dict(
        count=n,
        successes=successes,
        success_rate=successes / n,
        mean_reward=total_reward / n,
        mean_coverage=total_coverage / n,
    )


def execute(args):
    full = args.policy is None
    cfg = inputs.settings(inputs.read(args.settings), full=full)
    rules = inputs.protocol(inputs.read(args.protocol))
    prompts = inputs.policy(inputs.read(args.prompts if full else args.policy), full=full)
    modules = {name: prompts[name] for name in inputs.MODULES}
    seen = set()
    if full:
        training = inputs.tasks(args.train, rules, seen)
        selection = inputs.tasks(args.selection, rules, seen)
    final = inputs.tasks(args.test, rules, seen)
    if args.check:
        return {"inputs_valid": True}

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    client = Client(cfg)
    agent = Agent(client, cfg["max_steps"], rules)
    best = "provided"
    if full:
        with (output / "history.jsonl").open("x", encoding="utf-8") as stream:

            def record(event):
                stream.write(json.dumps(event, allow_nan=False) + "\n")
                stream.flush()

            best, modules = evolve(agent, prompts, modules, training, selection, cfg, record)
    write(output / "policy.json", modules)
    search_usage = client.usage()
    elapsed = monotonic() - start
    result = evaluate(agent, modules, final, output)
    total = client.usage()
    result.update(
        policy=best,
        search_usage=search_usage,
        evaluation_usage={k: total[k] - search_usage[k] for k in total},
        search_seconds=elapsed,
        total_seconds=monotonic() - start,
    )
    write(output / "summary.json", result)
    return result


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("settings", "protocol", "test"):
        parser.add_argument("--" + name, type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prompts", type=Path, help="Initial modules and operator instructions")
    modes.add_argument("--policy", type=Path, help="Evaluate a frozen module map")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, help="Fresh directory for local artifacts")
    parser.add_argument("--check", action="store_true", help="Validate inputs without model calls")
    args = parser.parse_args(argv)
    if args.prompts and not (args.train and args.selection):
        parser.error("--prompts requires --train and --selection")
    if args.policy and (args.train or args.selection):
        parser.error("--policy cannot be combined with --train or --selection")
    if not args.check and not args.output:
        parser.error("Supply --output for execution")
    return args


def main(argv=None):
    args = parse(argv)
    try:
        result = execute(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, allow_nan=False))
