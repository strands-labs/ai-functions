# Example: JIT on tau-bench

A support agent on ai-functions (Claude Opus 4.8, on Bedrock, by default) helps a user fix their
phone, in [tau-bench](https://github.com/sierra-research/tau2-bench)'s telecom domain, where
tau-bench's user simulator (Claude Opus 4.6) plays the user. Each episode, one conversation, from
the user's first message until the agent calls `done` or the user ends it, is one JIT run. tau-bench
scores each episode by the phone's and the account's final state, and that score is the run's
reward. A program doesn't need a reward, but this example has one, so JIT can also stop a version
whose episodes score worse than the LLM's alone.

The [JIT guide](../../../docs/jit.md) explains each step below, and [its quick
start](../../../docs/jit.md#quick-start) is a smaller setup that needs no configuration.

JIT runs both of its loops in this example. `jit optimize` reads the recorded episodes and places
gates at the agent's model calls, such as one gate that decides each of the agent's steps, and a
person approves them. From then on, each gated step the LLM takes is recorded as a label. The runner
trains each gate's decision model once it has enough labels, serves an accepted version with every
option in shadow, and lets each option answer once its picks agree with the LLM's. An answering
option takes the steps it is confident about, sending its fixed message or making its tool call
without calling the LLM.

## What you need

- **`uv` and git,** which install the example and tau-bench.
- **Access to the models below,** in every terminal you run the example in. With the defaults,
  that's AWS credentials with Bedrock access, such as with `AWS_PROFILE` and `AWS_REGION`. Each
  model can be changed where the table says:

  | Who calls it | Model | Set in |
  |---|---|---|
  | The support agent | `us.anthropic.claude-opus-4-8` | `run_batches.py --agent-model`, and `--agent-provider litellm` for any model LiteLLM names, such as `openai/gpt-5.5` |
  | The user, tau-bench's user simulator | `bedrock/us.anthropic.claude-opus-4-6-v1` | `run_batches.py --user-model`, any LiteLLM model id |
  | The coding agent `jit optimize` runs, Claude Code by default | `us.anthropic.claude-opus-4-8-v1:0` | `optimize.agent_cli` and `optimize.agent_model` in `jit/config.yaml` |
  | The gate's labeler | `us.anthropic.claude-haiku-4-5-20251001-v1:0` | `optimize.labeler` in `jit/config.yaml`, and the gates file's `labeler`, each with its `provider` |

  With another support agent model, set the recipe's `cost.llm_input_per_million` and
  `cost.llm_output_per_million` (in `jit/recipe.yaml`) to its prices, since `setup.py` writes the
  default model's, so that `jit optimize` scores its tries in dollars.

- **A coding agent for `jit optimize`,** which AutoHelix runs. It is Claude Code by default, with
  `claude` on the `PATH`, or Codex or OpenCode with `optimize.agent_cli` (see
  [Updating the gates](../../../docs/jit.md#updating-the-gates-with-jit-optimize)). If your
  Claude Code settings set `enforceAvailableModels`, Claude Code ignores a model that
  `availableModels` doesn't list, and runs its default model instead. In that case, set
  `optimize.agent_model` to the listed name that your `modelOverrides` maps to the model.
- **For training, a machine with GPUs and Hybrid Model Factory
  ([HMF](https://github.com/awslabs/hybrid-model-factory)).** Every trained version needs one. It
  can be your machine (the one that runs `jit run`), for the `local` backend, or one you reach over
  SSH that runs HMF's container image, for the `ssh` backend. To get HMF, clone it on that machine
  and install it as its README says. Without one at first, the `manual` backend lets the example
  place gates and collect labels, and each training job waits as a folder, with a `README.md` of the
  commands that train it, until you train it on such a machine.

## Install

From this folder, in a clone of ai-functions:

```sh
git clone https://github.com/sierra-research/tau2-bench tau2-bench
git -C tau2-bench checkout 380c03f49095278df3ec3b9bb7f95f4b5e3fdda0
uv sync --group dev
uv run pytest -q smoke_test.py   # offline, about two minutes, and free
```

tau-bench's tasks and policies are in its repository's `data/` folder, which a package install
leaves out, so the example installs tau-bench from its clone in `tau2-bench/`, which git ignores.
This repository holds none of tau-bench's code or data, apart from its agent instruction, which
`setup.py` adapts. tau-bench is MIT-licensed, Copyright (c) 2025 Sierra Research. The example is a
uv project of its own, on Python 3.13, since the tau-bench commit it pins runs only on 3.12 and
3.13, with ai-functions installed from this repository with its `jit` extra, which brings AutoHelix.
The smoke test runs the example with stand-ins for every model, the user simulator, and the decision
model's server, so it calls no model and costs no money. Run every command below from this folder.

## Choose how to start

`setup.py` makes the example's folder, `--root`, with the JIT folder in `jit/`, with these options:

| Option | What it does | Default |
|---|---|---|
| `--manual`, `--local --hmf-dir DIR`, `--ssh HOST --remote-root DIR --hmf-dir DIR --image IMAGE`, or `--backend-file FILE` | Where training jobs run and versions are served, as `jit init` takes them. | `--manual` |
| `--gates placed` | Starts with no gates. Every step goes to the LLM until `jit optimize` places the gates and a person approves them. | (default) |
| `--gates written` | Starts with the gate of `template/gates.yaml`, `next_step`, which decides each of the agent's steps with 38 options, and which `jit optimize` then revises. | |
| `--no-optimize` | With `--gates written`, does not start any update of the gates on its own (`optimize.auto: false` in `jit/config.yaml`), so the runner only compiles and serves the written gate. Each automatic update is a paid run of its agent, costing at most about `optimize.max_dollars`, and `jit optimize` still runs one by hand. | |
| `--place-after N` | The ended episodes that start an update of the gates (`optimize.trigger.new_runs`), and the fewest an update starts with (`optimize.min_runs`). More episodes give it more to go on. | 10 |
| `--audit-rate R`, `--explore-rate R` | The share of a live version's confident steps that the LLM also answers, and the share of episodes left wholly to the LLM, in `jit/config.yaml`. They measure agreement and reward against the LLM, and keep adding training labels. | 0.05, 0.1 |
| `--count N`, `--from N` | The training episodes to list, `N` of them from the one at `--from` on. | 20, 0 |
| `--seed N` | The seed that shuffles the training tasks, since tau-bench lists them easiest first. | 0 |
| `--test-count N`, `--test-seed N` | The evaluation tasks, chosen at random from tau-bench's telecom tasks with the seed. Their episodes run as evaluation runs, which JIT never trains on. | 30, 0 |
| `--root PATH` | The example's folder. | `~/jit-tau` |
| `--fresh` | Deletes the example's folder (`--root`, `~/jit-tau` by default) with everything in it, its episodes, labels, trained versions, and proposals, then makes the folder again. It refuses a folder that this script didn't make, unless it is empty. Use it only to start over. | |
| `--tasks-only` | Adds a training list to a folder that exists, such as a second batch. | |

For a folder that exists, `setup.py` changes nothing but its list of the episodes still to run, so the
same command also resumes a stopped run. The recipe it writes keeps `jit init`'s defaults, but five
settings tau-bench needs, each with a comment that says why, and the agent's model's prices, so that
`jit optimize` scores tries in dollars.

## Run it

Steps 2 and 3 run at the same time, in two terminals side by side.

### 1. Make the folder

```sh
uv run python setup.py --backend-file /path/to/backend.yaml --place-after 48 --count 48
```

This makes `~/jit-tau`, with no gates yet, and lists the first 48 training episodes. `jit optimize`
places the gates once those 48 have ended. The list stops there, since only the episodes
`jit optimize` read are labeled when you approve the gates, so an episode that ran after them and
before your approval would give no labels. `/path/to/backend.yaml` stands for a backend file of your
own, outside the repository, such as one `jit init --ssh` wrote, and `--local --hmf-dir` trains on
your machine instead. The script prints the commands for steps 2 and 3.

### 2. In terminal A, start the runner

```sh
uv run python -m ai_functions.experimental.jit run ~/jit-tau/jit
```

Leave it running. Every minute, it takes one tick, a round of its work in which it trains each
gate's decision model once it has enough labels, judges and serves each version, moves options
between shadow and answering, and starts `jit optimize` once 48 episodes have ended. The update's
output goes to `jit/state/optimize/runner.log`, whose first lines give an `autohelix view
--terminal` command that follows its tries live in a third terminal. An update takes a while, up to
5 tries of its agent writing the gates file. Stopping the runner stops its servers and a running
update, which then makes no proposal.

### 3. In a second terminal, B, run the episodes

```sh
uv run python run_batches.py --root ~/jit-tau --batch 24 --concurrency 12 --pause-while-training
```

It runs the list in batches of 24, with up to 12 episodes at once, and exits once the list is done.
With `--pause-while-training`, it waits before each batch while a decision model trains, as
`jit.status` says, so that the next episodes use it. It stops after a batch whose every episode
failed, such as when the AWS credentials expired. `--evaluation` runs the evaluation episodes of
`tasks/test.json` instead.

### 4. Review and approve the gates

When the update ends, terminal A prints its outcome and the commands to review it:

```sh
uv run python -m ai_functions.experimental.jit diff ~/jit-tau/jit <id>      # the gates file and decision points
uv run python -m ai_functions.experimental.jit approve ~/jit-tau/jit <id>   # the next episodes use the gates
uv run python -m ai_functions.experimental.jit reject ~/jit-tau/jit <id>    # keep things as they are
```

The proposal's notes say which tries were kept and why the others were rejected, which gates were
placed, what they would save per episode, and what the agent noted. An update can also end with
no change, when no try passes the score check, and its notes say why. The next update starts after
48 new episodes and 6 hours.

### 5. Run the other episodes

```sh
uv run python setup.py --from 48 --count 952 --tasks-only
```

This lists the other 952 of the 1,000 training episodes. Then run step 3's command again. Each
episode now goes through the gates. With no decision model live yet, the LLM still takes every step,
and each gated step is recorded as a label. The labels of the episodes `jit optimize` read were
backfilled when you approved, so they count too.

### 6. Training and serving

Once a gate has the recipe's `compile.first_labels` (1,000), the runner submits a training job. A
gate that decides every step gets about 20 labels an episode, so that's about 50 episodes, most of
them the 48 whose labels were backfilled.

- **With the `local` or `ssh` backend,** the job trains on the GPU machine, and once its reports pass
  the recipe's acceptance check, the version is served with every option in shadow, and each option
  answers once its picks agree with the LLM's. Terminal A prints each step.
- **With the `manual` backend,** the job's folder waits under `~/jit-tau/jit/state/jobs/`, with a
  `README.md` of the commands to train it on a machine with HMF, copy its reports back, start its
  server, and make it live with `jit serve`.

Later, the runner recompiles as the labels grow, sends an option whose audits disagree back to
shadow and flags its gate, which starts an update of the gates at once, and stops a version whose
episodes' reward falls below the explored episodes'. Each revision waits for your approval.

### 7. See how it's going

```sh
uv run python report.py --root ~/jit-tau                         # each episode's reward, steps, and cost
uv run python -m ai_functions.experimental.jit status ~/jit-tau/jit    # what's live, training, and pending
uv run python -m ai_functions.experimental.jit history ~/jit-tau/jit   # the log, newest first
uv run python -m ai_functions.experimental.jit report ~/jit-tau/jit    # each run's and version's savings
```

`report.py` builds on `jit report`'s rows (`jit report --json` gives the same) and adds tau-bench's
outcome of each episode, which JIT doesn't record.

For a small first try, follow the same steps with smaller numbers, such as `--place-after 5 --count
5` in step 1 and `--from 5 --count 20` in step 5.

## Costs

- **An episode** costs the support agent's calls, and the labeler's once gates are placed. The user
  simulator's calls are billed too, but a run's cost leaves them out, since tau-bench makes them
  itself.
- **A `jit optimize` update** spends at most about `optimize.max_dollars`, $20, on its agent and
  its checks, within `optimize.max_time`, 2 hours. Claude Code holds each of its 5 tries to $4, and
  [the guide](../../../docs/jit.md#updating-the-gates-with-jit-optimize) says which calls the
  limit leaves out.
- **Training** costs the GPU time of each job, on the machine that trains it, whichever backend runs it.

## Stopping, resuming, and cleaning up

Ctrl-C stops either terminal. Stopping terminal A stops the decision models' servers it started and a
running update, and the next `jit run` starts them again. To resume, run step 1's command again,
which writes the list of the episodes still to run, then steps 2 and 3. To start over, add `--fresh`
to step 1's command, which deletes the example's folder.

## Files

- `setup.py` makes the example's folder: the JIT folder, with `jit init`, its settings, and the
  written gate when asked, `prompt.md` (tau-bench's agent instructions and the telecom policy), and
  the task lists in `tasks/`, and, for a folder that exists, the list of the episodes still to run.
- `tau_demo/episode.py` is one tau-bench episode, stepped by the agent's tools, with a start retried
  when the user simulator gives no first message, and a stop of an unfinished episode.
- `tau_demo/agent.py` is the agent: its tools, `send_message_to_user`, the telecom tools, and `done`;
  `TextAsMessage`, which sends the agent's plain-text answers to the user while the episode goes
  on, as tau-bench's own agent does; and `run_episode`, which runs one episode as one JIT run and
  writes how it ended to `results.jsonl`.
- `template/` holds the written gate and its question.
- `run_batches.py` runs a task list in batches, each batch's episodes at the same time.
- `report.py` reports each episode's reward, how it ended, its steps, and its cost.
- `smoke_test.py` is the offline test of all of the above.
