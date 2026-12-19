"""Read and validate caller-supplied inputs without generating any partitions."""

import json
import math
from pathlib import Path
from urllib.parse import urlsplit

MODULES = ("planner", "selector", "caller", "synthesizer")
STAGES = MODULES + ("diagnose", "repair", "mutate", "merge")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def fields(obj, keys, label):
    require(
        isinstance(obj, dict) and set(obj) == set(keys),
        f"{label} requires exactly {', '.join(keys)}",
    )


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj

    obj = json.loads(raw, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def read(path):
    return decode(Path(path).read_text(encoding="utf-8-sig"))


def policy(obj, *, full):
    fields(obj, STAGES if full else MODULES, "Prompt map")
    require(all(map(text, obj.values())), "Each prompt must be a nonempty string")
    return obj


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def settings(obj, *, full):
    keys = ["endpoint", "model", "timeout", "options", "max_steps"]
    if full:
        keys += [
            "seed",
            "generations",
            "batch_size",
            "top_k",
            "upstream_weight",
            "minimum_gain",
            "high_capacity",
            "specialist_capacity",
            "min_improvements",
            "min_complement",
            "weights",
            "combination_probability",
            "max_depth",
        ]
    fields(obj, keys, "Settings")
    require(text(obj["endpoint"]) and text(obj["model"]), "Missing endpoint or model")
    url = urlsplit(obj["endpoint"])
    require(
        url.scheme in ("http", "https")
        and url.hostname
        and url.username is None
        and not url.query
        and not url.fragment,
        "Invalid endpoint",
    )
    require(numeric(obj["timeout"]) and obj["timeout"] > 0, "Invalid timeout")
    options = obj["options"]
    require(
        isinstance(options, dict)
        and not {"model", "messages", "stream", "n", "api_key"} & options.keys(),
        "Invalid request options",
    )
    for key in set(keys) & {
        "max_steps",
        "generations",
        "batch_size",
        "top_k",
        "high_capacity",
        "specialist_capacity",
        "min_improvements",
        "max_depth",
    }:
        require(type(obj[key]) is int and obj[key] > 0, f"Expected a positive integer for {key}")
    if full:
        require(type(obj["seed"]) is int, "Expected an integer seed")
        for key in ("combination_probability", "minimum_gain", "min_complement"):
            require(numeric(obj[key]) and 0 <= obj[key] <= 1, f"Invalid {key}")
        require(
            numeric(obj["upstream_weight"]) and obj["upstream_weight"] >= 0,
            "Invalid upstream weight",
        )
        weights = obj["weights"]
        fields(weights, ("H", "M", "S"), "Parent weights")
        require(
            all(numeric(w) and w >= 0 for w in weights.values()) and weights["H"] > 0,
            "Invalid parent weights",
        )
    return obj


def protocol(obj):
    fields(obj, ("success", "coverage"), "Scoring protocol")
    require(obj["success"] in ("answer", "calls", "both"), "Unknown success criterion")
    require(obj["coverage"] in ("calls", "calls_and_outcome"), "Unknown coverage criterion")
    return obj


def call_key(tool, args):
    return (tool, json.dumps(args, sort_keys=True, allow_nan=False))


def validate_task(task, rules):
    fields(task, ("id", "query", "tools", "responses", "goals", "answers"), "Task")
    require(text(task["id"]) and text(task["query"]), "Missing task ID or query")
    for key in ("tools", "responses", "goals", "answers"):
        require(isinstance(task[key], list), f"Task {key} must be an array")
    names = set()
    for card in task["tools"]:
        require(
            isinstance(card, dict) and text(card.get("name")) and card["name"] not in names,
            "Invalid or duplicate tool name",
        )
        names.add(card["name"])
    seen = set()
    for kind in ("responses", "goals"):
        keys = ["tool", "args"]
        if kind == "responses":
            keys.append("observation")
        for call in task[kind]:
            fields(call, keys, kind)
            require(
                text(call["tool"]) and call["tool"] in names and isinstance(call["args"], dict),
                "Expected a known tool and an argument object",
            )
            if kind == "responses":
                key = call_key(call["tool"], call["args"])
                require(key not in seen, "Ambiguous replay response")
                seen.add(key)
    require(all(map(text, task["answers"])), "Invalid answer")
    require(task["answers"] or rules["success"] == "calls", "Answer criterion requires answers")
    require(task["goals"] or rules["success"] == "answer", "Call criterion requires goals")


def tasks(path, rules, seen):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                task = decode(raw)
                validate_task(task, rules)
                require(task["id"] not in seen, "Repeated task ID across inputs")
            except ValueError as exc:
                raise ValueError(f"Invalid task on line {line}: {exc}") from exc
            seen.add(task["id"])
            rows.append(task)
    require(rows, "Empty task input")
    return rows
