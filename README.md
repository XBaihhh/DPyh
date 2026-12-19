# TraceWeave

TraceWeave evolves the instructions of a modular tool-using agent. It diagnoses individual decisions, verifies proposed repairs by replaying a trajectory, and combines policies that solve different tasks. The selected policy can be evaluated independently.

| Component | Implementation | Role |
| --- | --- | --- |
| Agent | [agent.py](traceweave/agent.py) | Plan, select a tool, construct arguments and synthesize an answer |
| Verified step repair (VSR) | [vsr.py](traceweave/vsr.py) · [repair.py](traceweave/repair.py) | Rank suspect decisions, replay competing actions and edit one module |
| Complementary policy search (CGPE) | [cgpe.py](traceweave/cgpe.py) · [search.py](traceweave/search.py) | Maintain a population and combine compatible edits |
| Progress scoring (VTP) | [vtp.py](traceweave/vtp.py) · [environment.py](traceweave/environment.py) | Align observed calls with goals and supply the reward for search and selection |
| Execution | [runner.py](traceweave/runner.py) · [client.py](traceweave/client.py) · [inputs.py](traceweave/inputs.py) | Validate private inputs, call the model, record progress and evaluate the selected policy |

## Getting started

Use Python 3.10 or newer from the repository root. All runtime and test dependencies are in the standard library.

```sh
python run.py --help
python -m unittest discover -s tests -v
```

The tests use in-memory doubles and need no endpoint. For a run, prepare your own task files, scoring protocol, settings and instructions using the contracts below. Provide a Chat Completions endpoint. If it requires bearer authentication, set `TRACEWEAVE_API_KEY` in your process environment. Use a trusted endpoint since the model receives instructions, task context and observed tool results.

The paths below are placeholders. Keep your inputs and output directories outside the checkout. Use a fresh directory for each execution.

### Check inputs offline

```sh
python run.py --settings ../private/settings.json --protocol ../private/protocol.json --prompts ../private/prompts.json --train ../private/train.jsonl --selection ../private/selection.jsonl --test ../private/test.jsonl --check
```

This validates structure, required fields and task ID uniqueness. It makes no model calls and creates no run files. It cannot check model availability, instruction quality or semantic overlap between tasks.

### Search and evaluate

```sh
python run.py --settings ../private/settings.json --protocol ../private/protocol.json --prompts ../private/prompts.json --train ../private/train.jsonl --selection ../private/selection.jsonl --test ../private/test.jsonl --output ../runs/search
```

Search receives only the training and selection inputs. It reuses scored training trajectories by policy content and task ID. VSR restores the same pre-decision context independently for both actions and compares the repair with the original reward and the replayed control. CGPE compares a proposal with its parent on the same batch. Improvements enter population selection. The runner freezes the active policy with the highest mean selection reward before evaluating final tasks.

### Evaluate a saved policy

```sh
python run.py --settings ../private/evaluation.json --protocol ../private/protocol.json --policy ../runs/search/policy.json --test ../private/test.jsonl --output ../runs/evaluation
```

Use only the shared settings below for this command. It skips search. Model sampling and endpoint behavior can change the measured results even when the policy stays fixed.

## Input contracts

Use UTF-8 JSON objects with unique keys and finite numbers. The authoritative validation code is in [inputs.py](traceweave/inputs.py). All listed fields are required for their mode.

### Settings

| Shared key | Type and meaning |
| --- | --- |
| `endpoint` | Full HTTP or HTTPS URL for Chat Completions, without embedded credentials or query parameters |
| `model` | Nonempty model identifier accepted by the endpoint |
| `timeout` | Positive request timeout in seconds |
| `options` | Object of provider request fields. The client owns `model`, `messages` and `stream`. Omit `n` and credentials |
| `max_steps` | Positive integer limiting the number of planned subgoals processed |

| Additional search key | Type and meaning |
| --- | --- |
| `seed` | Integer controlling local search randomness |
| `generations`, `batch_size` | Positive integers for search iterations and tasks per batch |
| `top_k` | Positive integer limiting repair candidates per batch |
| `upstream_weight` | Nonnegative influence weight |
| `minimum_gain` | Margin in [0, 1] that both repair gains must exceed |
| `high_capacity`, `specialist_capacity` | Positive integer capacities for high performers and specialists |
| `min_improvements` | Positive integer minimum for the number of improved reward coordinates |
| `min_complement` | Complementarity threshold in [0, 1] |
| `weights` | Object with nonnegative relative weights for `H` (high performers), `M` (other winners) and `S` (specialists). The weight for `H` must be positive |
| `combination_probability` | Probability in [0, 1] of requesting recombination |
| `max_depth` | Positive integer limit on inherited recombination depth |

### Tasks and offline tools

Supply a nonempty JSON Lines file for each requested role. Prepare the partitions externally. The loader preserves membership and checks that each ID occurs once across the supplied files.

| Field | Required content |
| --- | --- |
| `id`, `query` | Nonempty strings |
| `tools` | Array of public tool descriptions, each with a unique string `name`. Only include fields intended for the model |
| `responses` | Array of objects containing `tool`, `args` and `observation`. Each tool and argument pair must be unique |
| `goals` | Ordered array of reference calls with `tool` and `args` |
| `answers` | Array of acceptable answer strings |

Each tool name must occur in the catalog. Arguments are JSON objects. Observations can be any JSON value. The built-in environment performs a deterministic lookup by tool and exact arguments, independent of key order. A missing response yields an unmatched step with a null observation. No tool network requests are made. The model sees the steps executed so far, never the complete response table, reference goals or accepted answers.

### Scoring protocol

Supply a separate object with both keys.

* `success` selects `answer` (case-sensitive match after trimming), `calls` (all goals matched in order) or `both`. Provide nonempty references for every selected criterion.
* `coverage` selects `calls` for the fraction of matched goals or `calls_and_outcome` to include the final outcome as another goal. Empty goal coverage is zero.

Only calls with recorded responses count. Each observation can witness one goal. VTP assigns full reward on success and partial credit on failure. A failed outcome with complete coverage adds an unmet condition. The same reward drives repair, acceptance and selection.

For custom semantics, instantiate `Agent(client, max_steps, rules, environment=..., scorer=...)` in Python. The environment factory receives a task and must create a fresh deterministic object with `execute(tool, args)` returning a JSON-compatible step. The scorer receives `(task, steps, answer, rules)` and returns `Outcome(success, coverage, reward)`. Pass that agent to `search.evolve` and `runner.evaluate`. The CLI uses the built-in replay and scoring contracts.

### Instructions and model responses

The prompt file maps each stage below to a nonempty system instruction string. A saved policy contains just the four agent stages. Each request pairs that instruction with a JSON user message. The first completion must contain one JSON object in `message.content` without Markdown fences. Use your own instructions to enforce the following contracts.

| Stage | Context fields | Response fields |
| --- | --- | --- |
| `planner` | `query`, `steps`, `tools`, `max_steps` | `plan` as an array of nonempty subgoal strings |
| `selector` | `query`, `steps`, `plan`, `index`, `subgoal`, `tools` | `tool` as a catalog name or null to skip |
| `caller` | Same focus as the selector, with the chosen `tool` card in place of `tools` | `arguments` as an object |
| `synthesizer` | `query`, `steps` | `answer` as a nonempty string |
| `diagnose` | `query`, `tools`, `decisions`, `steps`, `answer`, `success`, `reward` | `steps` as one diagnosis per decision |
| `repair` | `module`, `before`, `original_action` | A different action in the target module's exact response format |
| `mutate` | `target_module`, `current_spec`, `verified_repairs` | Matching `target_module`, nonempty `revised_spec` and `general_rule` strings |
| `merge` | `target_module`, `initial_spec`, `base_spec`, `donor_spec` | Matching `target_module` and nonempty `revised_spec` |

Each agent action contains exactly one field. Each diagnosis echoes the string `decision_id` and `module` from its decision. Include a boolean `suspected_error`, numeric `progress_score`, `severity` and `confidence` in [0, 1], and an array `upstream_errors` of distinct ancestor IDs reachable through `depends_on`.

Malformed diagnoses or proposals are skipped. Invalid primary agent outputs and transport errors stop the run. Inspect the completion status before using partial files.

## Local artifacts

| File | Contents |
| --- | --- |
| `history.jsonl` | Initial population and generation events with proposals, acceptance, retention, reward summaries and cumulative usage. Only written during search |
| `policy.json` | Frozen instructions. Treat this file as private |
| `outcomes.jsonl` | Final task IDs, success flags, coverage and rewards |
| `summary.json` | Completed run totals, success fraction, mean coverage, mean reward, timings and separate search and evaluation usage |

The client counts provider-reported tokens and tracks requests without usage separately. The runner prints the summary after evaluation. Keep run artifacts private, including failed runs.

## License

See [LICENSE](LICENSE) for the retained MIT notice.
