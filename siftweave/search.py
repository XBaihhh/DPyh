"""Population search over modular policies with no access to final tasks."""

from random import Random

from .cgpe import Population
from .client import InvalidOutput
from .repair import propose


def batches(rows, size, rng):
    while True:
        order = list(rows)
        rng.shuffle(order)
        for start in range(0, len(order), size):
            yield order[start : start + size]


def evolve(agent, prompts, initial, training, selection, cfg, log):
    rng = Random(cfg["seed"])
    pop = Population(
        initial,
        high_capacity=cfg["high_capacity"],
        specialist_capacity=cfg["specialist_capacity"],
        min_improvements=cfg["min_improvements"],
        min_complement=cfg["min_complement"],
    )

    # A scored training trace belongs to one policy content and task.
    # Selection and final evaluation always use separate rollouts.
    cache = {}

    def training_episode(modules, task):
        key = (frozenset(modules.items()), task["id"])
        if key not in cache:
            cache[key] = agent.run(modules, task)
        return cache[key]

    def admit(key, modules, depth):
        rewards = [agent.run(modules, t).outcome.reward for t in selection]
        pop.register(key, modules, rewards, depth=depth)
        pop.update(key, rng)

    def merge(name, original, base, donor):
        out = agent.client.ask(
            prompts["merge"],
            dict(target_module=name, initial_spec=original, base_spec=base, donor_spec=donor),
        )
        if out.get("target_module") != name:
            raise InvalidOutput("Merge target mismatch")
        return out.get("revised_spec")

    def snapshot(**event):
        best = max(pop.active, key=lambda k: pop.records[k].mean)
        log(
            dict(
                **event,
                best=best,
                groups=pop.groups,
                means={k: pop.records[k].mean for k in pop.active},
                usage=agent.client.usage(),
            )
        )
        return best

    admit("initial", initial, 0)
    best = snapshot(event="initial")
    stream = batches(training, cfg["batch_size"], rng)
    for generation in range(cfg["generations"]):
        batch = next(stream)
        requested = rng.random() < cfg["combination_probability"]
        pair = pop.choose_pair(rng, max_depth=cfg["max_depth"]) if requested else None
        if pair:
            base, depth = pair.base, pair.depth
        else:
            _, base = pop.sample_parent(rng, cfg["weights"])
            depth = pop.records[base].depth
        parent = pop.records[base].modules
        episodes = [training_episode(parent, task) for task in batch]
        parent_mean = sum(ep.outcome.reward for ep in episodes) / len(batch)
        stats = dict(
            event="generation",
            generation=generation,
            base=base,
            operation="combine" if pair else "mutate",
            fallback=requested and not pair,
            parent_mean=parent_mean,
            accepted=False,
            retained=False,
        )
        try:
            if pair:
                stats.update(donor=pair.donor, complement=pair.complement)
                child = pop.combine(pair, merge)
            else:
                child = propose(agent, parent, episodes, prompts, cfg, stats)
                if child:
                    pop.seen.add(frozenset(child.items()))
        except InvalidOutput:
            child = None
            stats["invalid_edit"] = True
        if child is not None:
            rewards = [training_episode(child, task).outcome.reward for task in batch]
            stats["child_mean"] = sum(rewards) / len(rewards)
            if stats["child_mean"] > parent_mean:
                key = f"candidate-{generation}"
                admit(key, child, depth)
                stats.update(accepted=True, retained=key in pop.active, child=key)
        best = snapshot(**stats)
    return best, dict(pop.records[best].modules)
