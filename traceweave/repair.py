"""Turn verified single-action interventions into a single-module edit."""

from . import vsr
from .agent import validate
from .client import InvalidOutput
from .inputs import text
from .vtp import canonical


def diagnose(client, instruction, episode):
    decisions = [
        dict(decision_id=str(i), module=p.module, action=p.action, depends_on=p.depends_on)
        for i, p in enumerate(episode.points)
    ]
    response = client.ask(
        instruction,
        dict(
            query=episode.task["query"],
            tools=episode.task["tools"],
            decisions=decisions,
            steps=episode.steps,
            answer=episode.answer,
            success=episode.outcome.success,
            reward=episode.outcome.reward,
        ),
    )
    rows = response.get("steps")
    if not isinstance(rows, list) or len(rows) != len(decisions):
        raise InvalidOutput("Incomplete diagnosis")
    grades = {}
    for row in rows:
        if not isinstance(row, dict) or not text(row.get("decision_id")):
            raise InvalidOutput("Invalid decision ID")
        grades[row["decision_id"]] = row
    points = []
    for decision in decisions:
        row = grades.get(decision["decision_id"], {})
        upstream = row.get("upstream_errors")
        if (
            row.get("module") != decision["module"]
            or not isinstance(upstream, list)
            or not all(map(text, upstream))
        ):
            raise InvalidOutput("Invalid diagnosis")
        points.append(
            vsr.Decision(
                **decision,
                suspected_error=row.get("suspected_error"),
                progress_score=row.get("progress_score"),
                severity=row.get("severity"),
                confidence=row.get("confidence"),
                upstream_errors=tuple(upstream),
            )
        )
    return vsr.Trace(episode.task["id"], tuple(points), episode.outcome.reward)


def propose(agent, modules, episodes, prompts, cfg, stats):
    """Use only scored parent failures. Never pass later observations to repair."""
    failed = {ep.task["id"]: ep for ep in episodes if not ep.outcome.success}
    ranked = []
    stats.update(failures=len(failed), invalid_diagnoses=0, rejected_actions=0)
    limit = cfg["top_k"]
    for episode in failed.values():
        try:
            trace = diagnose(agent.client, prompts["diagnose"], episode)
        except InvalidOutput:
            stats["invalid_diagnoses"] += 1
            continue
        try:
            ranked.extend(
                vsr.rank_candidates([trace], upstream_weight=cfg["upstream_weight"], top_k=limit)
            )
        except ValueError:
            stats["invalid_diagnoses"] += 1
    ranked.sort(key=lambda c: (-c.priority, c.ordinal, c.trace.trace_id))
    stats["selected"] = min(len(ranked), limit)

    def restore(trace, ordinal):
        return failed[trace.trace_id], ordinal

    def resume(boundary, action):
        episode, ordinal = boundary
        branch = agent.run(
            modules, episode.task, source=episode, ordinal=ordinal, replacement=action
        )
        return branch.outcome.reward

    verified = []
    for candidate in ranked[:limit]:
        episode, ordinal = restore(candidate.trace, candidate.ordinal)
        point = episode.points[ordinal]
        try:
            action = agent.client.ask(
                prompts["repair"],
                dict(module=point.module, before=point.context, original_action=point.action),
            )
            validate(point.module, action, {t["name"] for t in episode.task["tools"]})
            if canonical(action) == canonical(point.action):
                raise InvalidOutput("Unchanged action")
            repair = vsr.verify(
                candidate, action, minimum_gain=cfg["minimum_gain"], restore=restore, resume=resume
            )
        except InvalidOutput:
            stats["rejected_actions"] += 1
            continue
        if repair.verified:
            verified.append(repair)
    stats["verified"] = len(verified)
    selected = vsr.select_repairs(verified)
    if not selected:
        return None

    target = selected[0].candidate.point.module
    stats["target"] = target
    evidence = []
    for repair in selected:
        c = repair.candidate
        point = failed[c.trace.trace_id].points[c.ordinal]
        evidence.append(
            dict(
                before=point.context,
                original_action=point.action,
                alternative_action=repair.alternative,
                reward_gain=repair.reward_gain,
                gain_over_control=repair.gain_over_control,
            )
        )
    out = agent.client.ask(
        prompts["mutate"],
        dict(target_module=target, current_spec=modules[target], verified_repairs=evidence),
    )
    revised = out.get("revised_spec")
    if (
        out.get("target_module") != target
        or not text(revised)
        or not text(out.get("general_rule"))
        or revised.strip() == modules[target]
    ):
        raise InvalidOutput("Invalid module edit")
    return {**modules, target: revised.strip()}
