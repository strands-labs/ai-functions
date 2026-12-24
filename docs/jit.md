# JIT: Decision Models That Learn Your Agent's Decisions

An agent built on an LLM makes many small, routine decisions as it runs, such as which team a ticket
goes to or which tool to call next. Each one is a call to the LLM, although the answer is often one
of a few that the LLM gives again and again. JIT, named after just-in-time compilers, which compile
the code a program runs most often as it runs, watches those decisions, trains a small *decision
model* to make them, and lets it answer in the LLM's place once it has shown that it decides as the
LLM would. Everything it isn't sure about still goes to the LLM, and an error inside JIT, such as a
decision server that is down, sends the call to the LLM rather than failing it.

Note: this package is experimental, and its API may change in future releases.

## Contents

- [How JIT works](#how-jit-works)
- [Pieces and where they run](#pieces-and-where-they-run)
- [Quick start](#quick-start)
- [What is optional](#what-is-optional)
- [In depth](#in-depth)

## How JIT works

![JIT in one picture: your program's runs give labels, a version is compiled and checked, starts in shadow, and answers once its picks agree with the LLM's, while jit optimize writes the gates file](../assets/jit/loop_simple.png)

A *decision point* is a closed question that an LLM call answers, with a fixed set of options. JIT
has two kinds, which you can use together or apart:

- an AI function whose return type is a closed question, such as a `Literal`, which `jit.function`
  wraps;
- a *gate* at an agent's model call, such as "what does the agent do next?", which a gates file,
  `gates.yaml`, places, and which the agent's model, `JITModel`, applies.

JIT records each *run* of your program, and each step the LLM takes at a decision point becomes a
*label*, the option that matches what the LLM did. Once a decision point has enough labels, JIT
trains a *version* of its decision model and checks it on labels set aside from training, the
acceptance check, which judges the whole version before it is served. It then serves the version *in
shadow*, which means that the decision model picks at each call while the LLM still answers, and the
two are compared, so that each option is judged on real calls too before it answers. Each option
starts answering once its picks agree with the LLM, and goes back to shadow when audits, calls also
sent to the LLM, disagree.

When your program first runs, it has no gates, so the LLM takes every step at its agent's model
calls. After 48 runs by default, `jit optimize` runs a coding agent (Claude Code by default) through
[AutoHelix](https://github.com/awslabs/AutoHelix), which reads the recorded runs and writes the
gates file that places the first gates. Later updates revise the gates as new runs come in, or
sooner when a gate's option is sent back to shadow. Each update makes several tries, which a check
judges on runs the agent didn't read, and its best try becomes a proposal that you review and
approve.

## Pieces and where they run

![The pieces of JIT and where each runs: your program, jit run, and its updates share one JIT folder on your machine, while training and serving run on the backend's machine](../assets/jit/pieces.png)

Your program and `jit run`, the runner, share one JIT folder. The runner trains and serves versions
on the *backend*, which is your machine (the one that runs `jit run`), another machine reached over
SSH, or one you run jobs on by hand. Training sends the label rows there, as well as the inputs of
your program's LLM calls, so the backend must be a machine that may hold that data. A gate's
labeler, when it has one, receives each step it labels, with the user's newest message, so its
provider, Bedrock by default, must be a service that may see that data too. An update's coding agent
reads recorded runs, whole conversations and system prompts included, and so can its reviewer, when
`optimize.review_fixed_text` is on. Their providers, Bedrock by default for Claude Code, must
therefore be services that may see that data as well (see
[Security and your data](#security-and-your-data)).

## Quick start

Install ai-functions with JIT's extra, which adds AutoHelix:

```sh
pip install 'strands-ai-functions[jit]'
```

Make a JIT folder with the manual backend, under which JIT doesn't train or serve decision models
itself, but writes each training job as a folder of commands for you to run. So it needs no machine
with GPUs and no settings. Then start the runner beside your program:

```sh
python -m ai_functions.experimental.jit init my_project/jit --manual
python -m ai_functions.experimental.jit run my_project/jit
```

Wrap each run of your program in `jit.run`, and use either or both of JIT's two kinds of decision
point. Wrap an AI function whose return type is a closed question, such as a `Literal`, with
`jit.function`, so that it is a decision point of its own, and give an agent `JITModel(model)` as
its model, so that gates can decide its model calls. Here, `support` is an AI function used as a
chat agent, whose prompt is the user's message, and `structured_output=False` makes it answer in
plain text. `support.replace(model=JITModel(model))` is a copy of it on JIT's model:

```python
from typing import Literal

from ai_functions import ai_function
from ai_functions.experimental import jit
from ai_functions.experimental.jit import JITModel


# An AI function as a decision point.
@ai_function
def route(ticket: str) -> Literal["billing", "technical", "sales"]:
    """Which team handles this ticket? {ticket}"""


route = jit.function(route)


# An agent whose model calls gates decide.
@ai_function[str](structured_output=False)
def support(message: str) -> str:
    """{message}"""


async def handle(ticket, model):
    with jit.run("my_project/jit", task=ticket.id, session=ticket.thread_id) as run:
        team = await route(ticket.text)
        agent = support.replace(model=JITModel(model))
        await agent(f"For the {team} team: {ticket.text}")
        run.reward(1.0 if ticket.resolved else 0.0)  # optional
```

That is all JIT needs. Your program behaves as before. The LLM answers every call of `route`, and
from the first call, JIT writes each answer as a label in `my_project/jit/state/data/route/`. The
agent's model calls are recorded with each run in `my_project/jit/state/runs/`, but no gate decides
them until one is placed. Run `python -m ai_functions.experimental.jit status my_project/jit` to see
where things stand.

**After 48 runs, by default, the runner starts an update that places the first gates,** which is a
paid run of its coding agent, costing at most about `optimize.max_dollars` ($20 by default). Each
update ends with a proposal for you to review with `jit diff` and apply with `jit approve`. To place
your gates by hand instead, set `optimize.auto: false` in `config.yaml`, and the runner does not
start any update on its own.

The gates file that an update proposes, or that you write yourself, places each gate at the agent's
model calls. A small one, for the agent above, looks like this:

```yaml
gates:
  support_step:                 # the gate's name, a decision point of its own
    calls: every_call           # decide each of the agent's model calls
    options:
      - id: ask_order_number    # a fixed reply, which a decision model may send
        description: "ask the user for their order number"
        reply: "Could you send me your order number?"
      - id: something_else      # with no reply, the LLM takes the step
        description: "anything else"
```

Each gate also needs its question, which its decision model answers, in `decision_points.yaml`:

```yaml
points:
  support_step:
    question: "What does the support agent do next?"
```

## What is optional

Everything else is optional, and every setting is written out in the folder's files with its
default and a comment:

- **A backend that trains,** `--local` for your machine or `--ssh` for another, with Hybrid Model
  Factory ([HMF](https://github.com/awslabs/hybrid-model-factory)), which trains and serves the
  decision models. With `--manual`, each training job waits as a folder with the commands to run it
  by hand.
- **Gates you write yourself,** in `gates.yaml`, in place of those `jit optimize` writes, checked
  with `jit check`.
- **A labeler** for a gate whose agent writes its messages in its own words, a small LLM that maps
  each of the LLM's steps to an option.
- **A reward,** a number your program reports for each run with `run.reward(value)`, such as 1 for a
  resolved ticket and 0 otherwise. Without one, the audits still guard each option. With one, JIT
  also stops a version whose runs score clearly worse than the LLM's alone.
- **Approving updates without you** (`optimize.auto_approve`). It needs a reviewer agent to check
  each new or changed fixed message or tool call input, the text your program's users would get.

## In depth

You don't need the rest of this page to start. It explains each part in detail, from setting up a
folder to what to do when something goes wrong, with the tables of every [command](#commands) and
[setting](#settings). [JIT's τ-bench example](../examples/jit/tau_bench/README.md) runs both of
JIT's loops on a support agent in the telecom domain of
[τ²-bench](https://github.com/sierra-research/tau2-bench), with a smoke test that runs offline.

- [A run through JIT, step by step](#a-run-through-jit-step-by-step)
- [Setting up a JIT folder](#setting-up-a-jit-folder)
- [Running your program with JIT](#running-your-program-with-jit)
- [Gates and the gates file](#gates-and-the-gates-file)
- [From labels to a live version](#from-labels-to-a-live-version)
- [Keeping a live version's answers right](#keeping-a-live-versions-answers-right)
- [Updating the gates with jit optimize](#updating-the-gates-with-jit-optimize)
- [Reviewing proposals, hand edits, and rollbacks](#reviewing-proposals-hand-edits-and-rollbacks)
- [Status, history, and reports](#status-history-and-reports)
- [What JIT costs](#what-jit-costs)
- [Security and your data](#security-and-your-data)
- [When something goes wrong](#when-something-goes-wrong)
- [Commands](#commands)
- [Settings](#settings)

## A run through JIT, step by step

One example runs through this section from start to finish: a support agent that helps a user fix
their phone, one conversation per run. Each term is defined where it first comes up, and each
number, such as 48 runs or 1,000 labels, is JIT's default for a setting you can change (see
[Settings](#settings)).

![JIT's two loops, in which jit optimize places and revises the gates, and jit run trains, checks, serves, and guards each decision point's versions](../assets/jit/loop.png)

**You set up a JIT folder and run two processes.** `jit init` makes a folder, such as
`my_project/jit/`, with every setting written out. Your program, which JIT calls the *driver*, wraps
each conversation in `with jit.run(...)` and gives the agent `JITModel(model)` as its model. This
example's decision points are gates, and an AI function wrapped with `jit.function` goes through the
same steps (see [Running your program with JIT](#running-your-program-with-jit)). Beside your
program runs `jit run`, the *runner*, which does JIT's work in the background. Every minute by
default (`runner.interval`), it takes one *tick*, a round in which it checks the gates file,
compiles, judges, serves, guards, and starts updates.

**At first, the LLM takes every step, and JIT records each run.** A *run* is one execution of your
program on one task, one `with jit.run(...)` block. In this example, a run is one whole conversation
with a user. In a chat app that handles each turn on its own, each turn can be a run, and the
conversation its *session*, the runs that share one `session=`. JIT records each run's messages, the
LLM's replies, and the tool calls with their results in a *run record*.

**An update places a gate.** In this example, the gate asks "what does the support agent do next?",
and its *options* are, for example, "ask the user to check the status bar" (a fixed message), "look
up the line" (a tool call, whose input, the line's id, comes from the conversation), and "something
else" (a step left to the LLM, which takes the step when the decision model picks this option, as if
no gate were there). After 48 runs, the runner starts an *update*, `jit optimize`, in which a coding
agent (Claude Code by default), run through [AutoHelix](https://github.com/awslabs/AutoHelix), reads
most of the recorded runs and writes the *gates file*, `gates.yaml`, that places the gates. The
update tests each of its tries on the recorded runs the agent didn't read, and the best try becomes
a *proposal*, which you review with `jit diff` and apply with `jit approve`. Approving it also
labels the recorded runs through the new gate, so the gate starts with labels.

**Each step the LLM takes becomes a label,** about 20 per run in this example, and a decision
point's labels are its training data.

**JIT compiles a version, and checks it.** Once a decision point has 1,000 labels
(`compile.first_labels`), the runner sends a training job to the *backend*, the machine that trains
and serves decision models. The job trains a version and fits the *threshold*, the confidence it
needs to answer. The runner then checks it on *held-out* labels, ones set aside from training, and
accepts it only when at least 90% of the calls it would answer were right.

**An accepted version starts in shadow.** It is served and becomes the *live* version, but each of
its options starts in shadow, where the decision model's picks are only compared with the LLM's
answers. An option starts *answering* once enough of its confident picks agree with the LLM. When an
answering option's pick is confident, the pick is the agent's step and the LLM isn't called. Every
other call still goes to the LLM.

**JIT keeps checking.** Some confident answers also go to the LLM, as *audits*, and some whole
sessions go to the LLM alone, as *exploration*, a control group. The *quality guard*, which
runs inside `jit run`, sends an option whose audits disagree back to shadow, while the gate's other
options keep answering, and it *flags* the gate, which starts an update to revise it. A version
whose runs' reward falls clearly below the control group's is *stopped*. As labels grow, the
runner compiles new versions, which go through the same checks.

**You stay in control.** A proposal changes the gates only when you approve it, or under
auto-approve once a reviewer agent has checked each new or changed fixed text. A hand edit of the
gates file, or any other change to it, is checked and then applied without an approval (see
[Reviewing proposals, hand edits, and rollbacks](#reviewing-proposals-hand-edits-and-rollbacks)).
`jit status` shows where everything stands, and `jit stop` takes a version down.

## Setting up a JIT folder

[Pieces and where they run](#pieces-and-where-they-run) has a figure of the pieces of JIT and
where each runs. `jit init <folder>` makes a JIT folder with every setting written out, each with a
comment, in `config.yaml`, `recipe.yaml`, `decision_points.yaml`, `backend.yaml`, and a
`.gitignore`. It refuses a folder that isn't empty. A setting left out of a file gets its default
(see [Settings](#settings), which lists them all).

`jit init` needs one of four backends, which say where versions train and are served, and has no
default, since each one sends the label rows somewhere else:

- `--local --hmf-dir DIR` trains on your machine (the one that runs `jit run`), from the `training/`
  folder of Hybrid Model Factory ([HMF](https://github.com/awslabs/hybrid-model-factory)), which
  `init` checks;
- `--ssh HOST --remote-root DIR --hmf-dir DIR --image IMAGE` trains on another machine over SSH, in
  containers of an HMF image there;
- `--manual` leaves training and serving to you (see [Training by hand](#training-by-hand));
- `--backend-file FILE` copies an existing backend file, such as one a team keeps for its shared
  training machine, or one `jit init --ssh` wrote for another folder.

`init` loads the backend file it wrote, so that a wrong path or a missing setting fails at `init`,
with the backend's own message, and not at the runner's first tick.

**`init`'s `.gitignore` keeps `backend.yaml`, which names machines, and `state/`, which holds the
runs and labels with your users' data, out of a project shared in git.**
[Security and your data](#security-and-your-data) says where that data goes.

**You edit `config.yaml`, `recipe.yaml`, `decision_points.yaml`, `backend.yaml`, and `gates.yaml`,
and only JIT writes `state/`,** which holds the log, every gates file JIT applied, by its hash, the
proposals, the run records, the label rows, the registry of versions, and the training jobs. `init`
does not write a gates file, so until an update or you place a gate, JIT records each run and the
LLM takes every step.

**`decision_points.yaml` holds each gate's question,** and any setting you give one decision point
alone, such as its own `threshold`, over `config.yaml`'s `live` section and any section of
`recipe.yaml`. Every gate needs an entry there:

```yaml
points:
  next_step:
    question: What does the support agent do next?
    threshold: 0.8
```

**One `jit run` runs per JIT folder,** and a second is refused, so that two runners never compile or
serve the same decision point.

## Running your program with JIT

**Your driver wraps each run in `jit.run` and gives the agent `JITModel(model)` as its model,** as
`handle` does in the [Quick start](#quick-start), and the agent's other arguments, such as its
tools, stay as they are (`support.replace(model=JITModel(model), tools=support_tools)`).

`session` names the conversation the run belongs to, which all its runs share, and without it the
run is a session of its own. A block that raises, or is canceled, still ends the run, with that
status and the error's message in its record, and the exception reaches your program as it would
without JIT. `run.reward(value)` reports the run's reward, which is optional, and which the reward
stop needs (see [Keeping a live version's answers right](#keeping-a-live-versions-answers-right)).

**Each agent of a run needs a name of its own,** given as `JITModel(model, agent="triage")`, with
`main` by default, since a gate decides the calls of the agent its `agent` names, and each agent's
fires and open turn are its own.

**`jit.function(fn)` puts a decision point in front of an AI function whose output type is a closed
question,** such as a `Literal`, an `Enum`, or `bool`, as `route` is in the
[Quick start](#quick-start). Its decision point is named by `decision_point=` or by the function's
own name. Every call goes to the LLM and is recorded until a version is live, and a live version
answers only the calls it is confident about. Changing the function's docstring or its return type
changes its question.

**Code inside the `jit.run` block finds the run on its own, an agent spawned there included, but an
agent spawned in an earlier run doesn't,** such as a chat app's thread that lives across turns. Its
calls aren't recorded until `run.attach(model)` binds its model to the new run. A `JITModel` called
outside any run passes every call to its model, does not record anything, and warns once.

**A run reads the gates file once, at its start,** so a change to it takes effect at the next run.

**An error inside JIT sends the call to the LLM rather than failing it,** such as an error in a
gate, a decision server that is down, or a reply that can't be sent, and the error is logged. Errors
of your own LLM reach your program as they would without JIT, and `jit.run` raises at a run's start
when `config.yaml` can't be read or has a wrong setting.

**A run keeps the live version it first uses for all its calls, and a version stopped, retired, or
replaced while the run goes on sends the run's remaining calls to the LLM.** The old version's
server keeps running for the backend's `serving.grace_seconds` (60) after a new version takes its
place, so that calls already sent to it still get their answers.

**An evaluation run, `jit.run(..., evaluation=True)`, is kept only to measure the system,** such as
a benchmark's held-back tasks. It is answered as the system serves, without audits or exploration,
and does not write label rows. Its whole session is left out of training, measurement, and the caps
that `max_fires: learned` learns (see [Gates and the gates file](#gates-and-the-gates-file)), out of
`jit optimize`'s runs and its trigger's count, and out of `stats.json`, since a run that measures
the system must never be trained or fitted on. Its records still count for the fixed-text rule (see
[Gates and the gates file](#gates-and-the-gates-file)).

**A version given in `jit.run(..., live=...)` answers with every option, and the guard never moves
its options,** since a test or a driver gives it in place of the registry.

## Gates and the gates file

**The gates file, `gates.yaml`, lists the gates,** each named by its decision point, with the
model calls it decides, what its decision model reads, and its options, each with what the agent
does when the decision model picks it:

```yaml
user_tools:
  replies: [send_message_to_user]
  messages: [send_message_to_user]
gates:
  route:
    agent: main                # the agent's calls (the default)
    calls: every_turn          # which calls the gate decides
    options:
      - {id: billing, reply: "Billing will look into it today."}
      - {id: technical, reply: "Technical support will look into it today."}
      - {id: other, labels: other_answers}
```

**A gate decides the model calls of one agent that its `calls` names,** `every_turn` (the first call
of each turn), `{user_message: <regex>}` (the first call of a turn whose newest user message
matches), or `every_call` (every call, those after a tool's result included). A gate's `state` key
says what the decision model reads, every message of the call (`messages`, the default) or the
user's newest words (`last_user_message`).

**Each model call is matched against the gates in the file's order, and the first gate whose `agent`
and `calls` both match it decides it,** if that gate has at least two options at the call. A call no
gate matches goes to the LLM, as without JIT. A gate after the one that matches never sees the call,
and a gate put before it takes the call over, at run time and in an update's evidence alike.

**Each option says what the agent does when the decision model picks it,** with a fixed message
(`reply`), a fixed tool call (`tool_call: {name: ..., input: {...}}`), or neither, which hands the
step to the LLM and may label the LLM's steps that no other option fits (`labels: other_tool_calls`
or `labels: other_answers`). An option may instead `expand` into one candidate call of a tool for
each set of values its arguments can take from the conversation, such as one lookup per account id
the user gave, at most `max_candidates` of them.

**The same option never acts twice in a row with no step of the LLM between them, unless `repeat:
true` allows it,** for the gate or for one option, so that a stuck loop, such as one message sent
twice, can't repeat. Two different options may act one after the other. `max_fires` caps how often a
gate or an option acts in one run, as a number, or as `learned`, a cap each version learns from the
sessions the LLM handled whole, the 90th percentile of how often the LLM itself took the option in
one run.

**A gate labels each step the LLM takes with the option it matches, by its `label` mode,**
`reply_or_id` (the default, by an option's reply or by the one option id the step names), `reply`
(by a reply only), or `llm`, under which the gate's `labeler`, a small LLM, labels what no reply or
tool call matches. `label: llm` needs a `labeler`, and a `labeler` needs `label: llm`. A step that
no option matches does not get a label row.

**A labeler runs on Bedrock unless its `provider` says otherwise, `anthropic`, `openai`, or
`litellm`,** with `model` as that provider names it, such as `gpt-5-mini` for OpenAI or
`openai/gpt-5-mini` for LiteLLM. Each provider reads its own credentials, as its SDK does, such as
from the environment, and needs its Strands package, which `pip install 'strands-agents[openai]'`,
for example, installs. Only Bedrock holds the labeler's answer to the gate's options as it writes it
(strict mode). Another provider can answer in another shape, and that call leaves its step without a
label, as a failed call does, though it doesn't count toward the update's checks giving up on a
labeler that is down.

**A gate that `jit optimize` adds copies its labeler from the gates file, or else from the folder's
`optimize.labeler`,** Claude Haiku 4.5 on Bedrock by default, which the update's agent finds in
`labeler.yaml`, and which the update tests with one call before it starts, as it tests each current
gate's labeler. A folder without access to Bedrock sets an `optimize.labeler` it can reach, or
`null`, under which the agent does not write a gate with `label: llm`, so that a first placement
never writes a labeler that every try's check then fails to reach. The score check rejects a try
with any other labeler, or with another price for one of these, so that an update never runs a
model, or prices one, that nobody chose. A labeler you change by hand, with `jit check`, is yours to
choose.

**A labeler's provider receives, for each step it labels, the user's newest message, the agent's
step, and each option's id and description,** so it must be a service that may see that data (see
[Security and your data](#security-and-your-data)). A labeler call that fails, or answers in another
shape, does not record tokens, so its cost isn't counted, in a run or in an update, where it reaches
AutoHelix with no cost, which marks the update's total as incomplete and leaves the call out of
`max_dollars`.

**A message in the LLM's own words, sent through a tool that an option of the gate also calls, gets
a label only from the gate's labeler.** A gate without one does not record a row for it, and the
guard never sees its audits disagree there, since exact matching can't tell which option such a
message is. So give a labeler to a gate whose agent talks to its user through a tool.

**`user_tools` names the tools through which the agent and its user talk, when they don't talk in
plain messages,** in two lists: `replies`, whose results are the user's words, and `messages`, whose
calls are the agent's message to the user. A tool that sends a message and returns the user's answer
is in both. A turn ends at a `messages` call, and with both lists empty, it ends with the agent's
text answer.

**An option with `shadow: always` never answers, though it keeps its action and its place in the
question,** so its gate's live version stays. Its picks are still compared with the LLM's, so its
agreement can be read in `stats.json` before the key is removed. Once the key is removed, the option
starts over in shadow and earns answering on picks of its own. Use it for an option whose fixed
action is wrong in some cases that no clearer option fixes. It stops the option answering, while the
gate's live version stays, until a revision fixes the option.

### Checking and applying the gates file

**JIT checks every new gates file before runs use it, a hand edit as well as an approved
proposal.** `jit run` checks it at its next tick, and `jit check <folder>` when you run it, so a
driver run without `jit run` gets a hand edit's gates too. The file a check accepts is the
*applied* gates file. Until a check applies a new file, each run that starts leaves every gate to
the LLM, and the driver's process warns once and logs it.

**A gates file that isn't valid, such as a half-saved one, isn't applied,** and runs leave every gate
to the LLM until a valid one is checked.

**A check holds a gate that breaks a rule.** Runs leave a *held* gate out until a check finds it
fixed, so it does not write label rows or send fixed text, and the runner doesn't compile it. Its
version stays as it is. A gate is held when it breaks either of these rules:

- **Changing where a live gate decides, its `calls`, `agent`, or `state`, or the `user_tools` lists
  it reads, without renaming it, holds the gate,** since its version would answer calls it was never
  trained on. To move a live gate, give it a new name, so that it trains anew. A gate still
  collecting labels may move under its name with no hold, but its first version then trains on rows
  from both places, so rename a gate that has labels when you move it, even before it has a live
  version.
- **A gate whose fixed message or fixed call input holds an id-like value that the user messages or
  tool results of one of the 500 newest runs hold is held,** evaluation runs included, since a fixed
  text goes to every user whose step it is. An id-like value is an email address, or a word with
  four or more digits in a row, such as an id, a phone number, or an amount. Values in the agent's
  system prompt and its tools' specs are exempt, as are those that `config.yaml`'s
  `allowed_fixed_values` lists, such as a support line's phone number.

**A proposal may change only a gate's question in `decision_points.yaml`, or add the entry of a new
gate,** since the other settings, such as a threshold or a recipe change, are yours.

## From labels to a live version

**A decision point compiles for the first time once it has `compile.first_labels` (1,000) labels,
with at least `min_split_labels` (50) in each of the calibration and held-out splits,** so that its
result can be checked. After any compile or failed job, `cooldown_sessions` (24) sessions must pass
before another starts.

**A decision point compiles again as new evidence comes in.** With no version live, such as after a
rejection, it waits for `growth_before_live` (750) new labels. With a version live, a recompile
starts when any of these happens:

- its labels reach `growth_factor_live` (2.0) times those the version was trained on;
- the version answers a share of the recent calls below `utilization_ratio` (0.8) times its share
  over its first `live.measure_sessions` (12) sessions;
- its recent audits agree with the LLM below `agreement_target` (0.85), by the upper end of their
  interval.

A recompile continues from the live version, and after one is rejected, every trigger waits for
`growth_after_rejected` (750) new labels, so that the next isn't trained on almost the same labels.
The same audits also drive the quality guard, which sends an option whose audits disagree back to
shadow (see [Keeping a live version's answers right](#keeping-a-live-versions-answers-right)). `jit optimize`
plays no part in recompiles. It changes only the gates file, and a revision that changes a gate's
question starts that gate's labels over.

**Each session's labels go to one split, train (70%), calibration (15%), or held-out (15%), by a
hash of the session with `compile.split_seed`,** so a conversation's labels never fall in two splits,
and rows trained on never move into a check. Backfilled labels of the runs an update's agent read go
to train only, since the gate's options were chosen by reading them.

**A version answers only the question it was trained on,** the gate's or the function's question
text, its options' ids and descriptions, and how its options expand, which its *fingerprint*
covers. Changing any of them starts the decision point's labels over, while changing an option's
fixed text, `max_fires`, `repeat`, or `shadow` keeps them.

**When a function's docstring or return type changes, its new question takes over once about half of
its newest 50 calls ask it,** so that a stray process still running the old code can't switch it
back.

**A finished job's version is accepted only when enough of the held-out calls it answers are
right,** by the lower end of their interval, `acceptance.z` (1.0) standard deviations wide, reaching
`acceptance.target` (0.9), on at least `acceptance.min_taken` (20) answers. A version answers a call
only when its confidence clears its threshold, which its calibration split fits (`live.threshold:
model`), raised to `acceptance.min_threshold` (0.5) when lower, unless you set a number. A
*rejected* version is never served.

**An accepted version is served, and goes live once its server answers,** and the version it replaced
is *retired* and taken down after the backend's `serving.grace_seconds` (60).

**A new version starts every option of a gate in shadow, and lets an option of a function answer
from the start when its held-out answers were right often enough,** by the same check as acceptance
(`live.shadow_start: auto`, the default). A function's answer seldom changes what its next calls
see, so held-out labels are a fair test of it. A gate's answers become part of the conversation, so
its later calls read inputs the held-out labels never showed. Shadow costs no extra LLM call, since
the LLM answers those calls anyway.

**An option in shadow starts answering once at least `compile.min_audits` (20) of its picks, counting
at most `compile.max_picks_per_session` (4) of each session, agree with the LLM well enough,** by the
lower end of their interval, `acceptance.z` (1.0) wide, reaching `compile.agreement_target` (0.85).
Only the picks since the option last entered shadow count.

**After 3 jobs of a question fail in a row, no more are submitted until you check the machine that
trains and run `jit resume <folder> <point>`,** so that a broken machine isn't sent job after job.
`jit run` prints this once, and `jit status` shows the block. After each failed job, the next one
waits out the cooldown, and once the block is lifted, failures count anew.

**A live server that stopped is started again up to 3 times, and then left for you,** and `jit
status` shows the failures. Meanwhile, runs send the decision point's calls to the LLM.

### Training by hand

**A manual backend's runner writes and judges jobs, but does not serve any versions,** which `jit
run` prints once, and it writes each job's folder with a `README.md` of the commands that train it,
copy its reports back, start its server on 127.0.0.1, and make it live with `jit serve <folder>
<point> <version> --url URL`. Once a job's reports are back, the runner judges it.

**A version served through an SSH tunnel answers only while the tunnel is open,** and runs fall back
to the LLM until it's back.

## Keeping a live version's answers right

![An option's life in a live version, in shadow, answering, sent back, kept in shadow, and shadow: always, and a whole version's stop](../assets/jit/option_life.png)

**Each option of a live version is either answering or in shadow, and the quality guard, which runs
inside `jit run`, moves it between the two.** The version stays live while some of its options
answer and others are in shadow. Only a stop takes the whole version down. A move takes effect at
the next call, since runs read the options' states again whenever they change, and each option of a
gate has a state of its own.

**Audits send `live.audit_rate` (0.05) of a version's confident answers to the LLM as well,** to
compare the two, so each audit costs one more LLM call.

**Exploration leaves `live.explore_rate` (0.1) of sessions wholly to the LLM, as a control group,**
with every run of a session drawn the same way, so an explored session counts zero savings, and its
labels are unbiased. Setting `audit_rate` to 0 turns off audits, so the guard can no longer send an
option back to shadow. Setting `explore_rate` to 0 removes the control group, so the guard has no
reward to compare a version's runs with, and can't stop a version whose runs score worse than the
LLM's alone.

**An answering option goes back to shadow when its audits disagree with the LLM too often,** by the
upper end of their interval, `compile.agreement_z` (1.0) wide, falling below
`compile.agreement_target` (0.85), on at least 20 audits, at most 4 of each session, over the last
`compile.window_sessions` (50) sessions. The gate's other options keep answering. A send-back flags
the gate, which starts an update of the gates even before `optimize.trigger.every` has passed (see
[Updating the gates](#updating-the-gates-with-jit-optimize)).

**An option sent back `quality.max_returns_to_shadow` (3) times is kept in shadow for every version
of its question,** since an option that disagrees again after three chances needs its gate revised,
which each send-back's flag starts. A revision that changes the question clears it, and until then,
an option can't flip back and forth. Removing its `shadow: always` doesn't free it either.

**A version is stopped only when the reward of the runs of unexplored sessions falls clearly below
that of the explored ones,** by more than `quality.reward_margin` (0.05), at two standard errors
(`quality.reward_z`, 2.0), on at least 30 runs of each, counted since the version went live. This
needs exploration and a driver that reports a reward. Low agreement never stops a version, since the
options that disagree go back to shadow one by one, and their low agreement starts a recompile,
which a stop would pause. The stop is slow to notice a version that turns bad late, such as when the
mix of tasks shifts after weeks of good runs, which the audits catch sooner.

**A stop pauses the decision point,** so that the LLM answers every call and nothing compiles until
`jit resume`, and it flags the gate.

**`jit stop <folder> <point>` takes a decision point's live version down by hand,** and pauses it as
the guard's stop does, but flags nothing, since you decide what comes next.

**`jit resume <folder> <point>` serves the stopped version again with every option in shadow,** so
that its options answer again only as they earn it. Its options earn answering again by agreeing
with the LLM, which doesn't look at the runs' reward, so a version stopped for its reward could earn
answering again and cause the same drop in reward. So resume a version together with a revision of
its gate, which fixes what lowered the reward. A stopped version of another question isn't served,
and the decision point compiles again instead.

### Why the guard's defaults are what they are

Each default is set on general grounds, from how much evidence a move needs, and none is tuned to
one benchmark:

- **The bounds are one standard deviation wide** (`acceptance.z` and `compile.agreement_z`, 1.0),
  since a move is cheap to undo, so the guard can act on moderate evidence and correct itself.
- **An option needs 20 counted picks or audits** (`compile.min_audits`), the fewest at which one
  disagreement in 20 is allowed and two are not.
- **At most 4 picks of a session count** (`compile.max_picks_per_session`), since the picks of one
  conversation are linked, so 20 counted picks come from at least 5 sessions.
- **The agreement target is 0.85, below acceptance's 0.9** (`compile.agreement_target`), since live
  agreement compares the model with one more LLM answer, whose own variation counts as disagreement.
- **A stop needs two standard errors and 30 runs a side,** since a stop waits for a person and the
  guard checks again at every pass, so a looser bound would add up to a likely false stop.

## Updating the gates with jit optimize

**When your program first runs, an update places its gates, and later updates revise them.** In each
update, a coding agent (Claude Code by default), run through
[AutoHelix](https://github.com/awslabs/AutoHelix), reads the newest recorded runs and makes *tries*.
Each try is one edited gates file, up to `optimize.max_tries` (5), and a check judges it. The best
try that passes becomes a proposal for you to review. The first update places the gates. Later ones
start as new runs come in, or sooner when a gate is flagged, and revise the gates, by rewording or
adding options, adding gates, or keeping an option in shadow.

**`optimize.auto: false` turns off the runner's automatic updates,** since each update is a paid run
of its agent and the labeler, of up to `optimize.max_dollars`. With it off, `jit run` still
compiles, serves, and guards, and says once why it does not start an update, and `jit optimize
<folder>` by hand still runs one, so that if you write your gates by hand, you never pay for an
update you didn't ask for.

**`jit run` starts an update once `optimize.trigger.new_runs` (48) runs have ended since the last
update started, evaluation runs left out, and `optimize.trigger.every` (6h) has passed since then,**
so that each update has new evidence and updates don't follow each other closely.

**A flag starts an update even before `every` has passed,** since a gate the guard flagged has an
option in shadow that a revision may fix. A gate whose own flag started its last update needs audits
newer than that update before another flag counts, so that a gate no try can fix doesn't start
update after update.

**An update that timed out, hit its budget, or failed uses up its trigger,** and isn't started again
right after, so that a trigger that is always due can't spend `max_dollars` every `max_time`.

**An update needs AutoHelix and its coding agents on the `PATH`, the gates file to be the applied
one, and the folder free of other updates.** `pip install 'strands-ai-functions[jit]'` installs
AutoHelix. An agent's program, `claude`, `codex`, or `opencode`, is looked up on the `PATH`, as
AutoHelix looks it up, unless `AUTOHELIX_CLAUDE_CODE_CMD`, `AUTOHELIX_CODEX_CMD`, or
`AUTOHELIX_OPENCODE_CMD` names it. `jit check` applies a hand edit. `jit optimize` refuses to start
without them and says why, and `jit run` does not start an update, says once why, and checks again
at each tick.

**An update reads the newest `optimize.runs` (100) runs that ended, at least `min_runs` (30), and
splits them by session,** so that the agent reads 70% of them, and the check judges each try on the
other `held_out_share` (0.3), which the agent never sees. A try is then judged on conversations it
wasn't fitted to, and the same runs always split the same way.

**An update stops starting tries at `max_tries` (5), `max_dollars` (20), or `max_time` (2h),
whichever comes first.** AutoHelix enforces `max_tries` and `max_time`, which JIT passes to it,
while `max_dollars` is approximate, since AutoHelix checks the known spend only between tries, and a
call whose cost isn't known isn't counted.

**Under Claude Code, each try gets its share of `max_dollars`, `max_dollars / max_tries` ($4 by
default),** which Claude Code holds it to (`--max-budget-usd`), and AutoHelix starts a try only
while the known spend leaves room for a whole one. Claude Code checks its budget only after each
call, so a try can go one call past its share, which can cost tens of cents with a long context.
Every try's first call also costs a fixed amount, for Claude Code's own context, which matters most
when a try's share is small. The agent's total stays at about `max_dollars`, apart from a call past
a try's share, the reviewer's checks, and the labeler's calls.

**A try that needs more than its share is cut off, and AutoHelix rejects it as a failed agent call
without judging what it wrote,** and three such failures in a row end the update, so raise
`max_dollars` along with `max_tries`.

**Codex and OpenCode have no budget of a try,** so `max_dollars` stays approximate for them, and
AutoHelix stops each of their tries at `max_time` (`agent.timeout`), a bound on its time if not on
its cost.

**`optimize.agent_cli` chooses the agent, `claude-code` (the default), `codex`, or `opencode`, and
`optimize.agent_model` its model, as that agent names it.** The default model is a Bedrock model id,
so Codex and OpenCode need a model of their own, such as `gpt-5.5` for Codex, or provider/model for
OpenCode, and `config.yaml` is refused without one. Under Codex, it must also be a model that
AutoHelix can price, from its table of OpenAI's prices, since a call whose cost isn't known isn't
counted toward `max_dollars`. Claude Code runs on Bedrock, with the process's AWS credentials,
unless `CLAUDE_CODE_USE_BEDROCK` is set, such as to 0 for the Anthropic API, and an update sets the
variable only when it runs Claude Code. When Claude Code's settings set `enforceAvailableModels`,
Claude Code ignores a model that `availableModels` doesn't list and runs its default model instead,
so `agent_model` must then be the listed name that `modelOverrides` maps to the model.

**Stopping `jit run` stops a running update, which then makes no proposal,** since someone who stops
the runner expects JIT's spending to stop too, and the update's agent is stopped with it. An update
the runner stopped uses up no trigger, so the runner starts one when it next starts. To let an update
finish, run `jit optimize` by hand, outside the runner.

**Updates run under the manual backend too,** since placing and revising gates needs no GPU.

**`optimize.auto_approve: true` approves an update's proposal without you,** and `config.yaml` is
refused with it unless the reviewer agent checks each new or changed fixed text
(`review_fixed_text: true`), or `allow_unreviewed_fixed_text: true`, meant for a simulated user only,
allows it, since no person reads the fixed text your agent's users get. A proposal that auto-approve
refuses, such as one a hand edit made stale during its update, waits for you.

**A reviewer agent runs read-only, on `optimize.reviewer_cli`, `claude-code` or `codex`, and
`reviewer_model`, which default to `agent_cli` and `agent_model`.** OpenCode has no read-only mode,
so `agent_cli: opencode` with `review_fixed_text` needs a `reviewer_cli`, and a `reviewer_cli` other
than `agent_cli` needs a `reviewer_model`, since a model of one agent doesn't carry over to another.

**Approving a proposal that adds or changes a gate also labels the update's runs through it,** so the
gate starts with those labels, and rejecting it adds none.

### How a try is judged

A proposal's note gives each try's outcome and its reason, and each try is judged by these rules:

- **A try passes only when it keeps quality, and among those that pass, its estimated savings on the
  scored runs rank it.**
- **A distrusted option counts zero savings,** one the guard sent back or keeps in shadow, one of a
  version `jit resume` served again after a stop, and one whose `shadow: always` is set or has only
  just been removed. So setting `shadow: always` on an option already sent back costs nothing, and
  removing it gains nothing until the option earns answering again.
- **A try that changes only fixed text, comments, caps, `repeat`, or `shadow` must save no less than
  the last kept try,** since it keeps every question, and with them every live version, while any
  other try must beat the last kept one by `min_gain_se` (1.0) standard errors of a paired bootstrap
  over the scored sessions.
- **A try that changes, removes, or shadows a live gate must beat the current file by
  `live_change_margin` (0.1),** since its gate's options stop answering until a new version passes.
- **A new, renamed, or changed gate counts zero savings while it waits for its labels and
  compiles,** and pays its compiles in dollars, over a horizon of `horizon_runs` (200) runs.
- **A try for a flagged gate passes only when it resolves enough of the flagged option's
  disagreements that the guard would no longer send the option back,** since the 0.85 target
  already allows for the LLM's own variation. A disagreement is resolved when no gate of the try
  decides its step, when the deciding gate no longer offers the option there, when the option has
  `shadow: always`, or when the LLM's step gets a label that is neither the option nor its old label.
  Rewording the option's description alone resolves nothing, since that can't be checked without
  training.

## Reviewing proposals, hand edits, and rollbacks

**`jit diff <folder> <id>` shows what a proposal would change,** with its note, a diff of each of its
files against the folder's, each gate's change against the applied gates file, any rule it breaks,
and the commands that approve and reject it.

**A proposal's note gives the tries kept and rejected, by reason, what AutoHelix spent, each changed
gate, each changed fixed text word for word, the kept try's numbers on the scored runs, and the
agent's notes,** with run data redacted and cut at 3,000 characters, so that you see the evidence
without a user's details.

**A proposal holds only the files the kept try changed,** and an update whose kept try changes
nothing, or that kept no try, proposes nothing, while the agent's notes still reach you.

**`jit approve <folder> <id>` applies a proposal's files, checks and applies its gates file, moves its
backfilled labels in, and only then settles it as approved,** so that approving again after a crash
finishes the approval.

**`jit approve` refuses a proposal that breaks a rule of the gates file, even with `--force`,** since
a proposal is an agent's work. It also refuses a *stale* proposal, one whose update started before
the gates file or the decision points file last changed, such as by a hand edit while the update
ran, unless you pass `--force`, since approving it would undo that change.

**`jit reject <folder> <id>` settles a pending proposal as rejected and changes no file,** so its
backfilled labels never move in.

**A hand edit of `gates.yaml` is allowed,** and goes through the same check as a proposal (see
[Checking and applying the gates file](#checking-and-applying-the-gates-file)).

**`jit rollback <folder> <hash>` makes an earlier applied gates file the gates file again,** and
checks it as any new one, but holds a gate that breaks a rule rather than refusing, since you chose
the file. Every applied gates file is kept by its hash in `state/gates/`, and `jit history` shows
each one's hash as it was applied.

**When a rollback brings back a question that had a live version, its newest accepted or retired
version is served again, never a stopped one,** since a retired version passed the same acceptance
on that question.

## Status, history, and reports

**On a terminal, `jit run` and the commands color their key words by what they mean,** such as a
decision point's name in bold, a state that worked in green, one under way in yellow, and one that
needs you in red. `NO_COLOR` turns the colors off.

**`jit status <folder>` shows where a JIT folder stands,** with the applied gates file and its held
gates, a hand edit not yet checked, and, for each decision point, its live version and whether it
answers the current question, its versions in training, an accepted version waiting to be served,
its last rejected or failed version, its server's failures, whether it is stopped, a block of failed
jobs, and the live version's options answering and in shadow, each in shadow with its cause (sent
back, kept in shadow, `shadow: always`, `shadow: always` removed, or resumed), and the pending
proposals.

**`jit.status(folder)` gives the same as an object, reading the folder's files and changing
nothing,** and `jit status` prints that object, so the two never disagree. Its `.training`, the
versions in training by decision point, is what a benchmark driver that wants its next runs to use a
new version waits on, as the [τ-bench example](../examples/jit/tau_bench/README.md)'s
`--pause-while-training` does. An app never needs to wait, since the LLM keeps answering while a
version trains.

**`jit history <folder>` prints the log's newest entries, newest first,** 20 unless `-n` says
otherwise, each with its time, its kind, and its fields. The log, `state/log.jsonl`, has an entry for
each gates file applied, run on an unchecked gates file, proposal approved or rejected, rollback,
compile submitted, version accepted, rejected, failed, live, or retired, failed serve, option sent
back or answering, flag, stop, resume, version served by hand, and update started and ended, with its
cost where it has one.

**`jit report <folder>` reports what JIT did in each run, from the run records alone,** with the
share of steps the decision models took, the LLM calls and tokens they saved, and what the labeler
cost, and the same as totals by version, with the mean reward of the explored and the unexplored
sessions, split as the guard splits them. `jit report <folder> --json` gives the same rows as JSON,
so that a driver can join its own fields, as the τ-bench example's `report.py` does with the
benchmark's outcomes. The tokens saved are an estimate, since the LLM never ran for those steps, from
the mean tokens of the LLM's own steps at the same decision point in all of the folder's runs.
`--last N` lists only the newest runs, with the same estimate.

**An update's output goes to `state/optimize/runner.log`, and the last one's to
`runner.previous.log`,** and the runner prints the update's start, its outcome, and, for a proposal,
the commands that review it. A new update renames the last update's folder to `update.previous/`,
keeping only one, so that a failed update can still be looked into after the next one starts.

## What JIT costs

- **A run costs what it would without JIT, less the steps a live version answers,** since every
  other step is an LLM call as before. Each audit is one more LLM call, and an explored session
  counts zero savings.
- **A gate with `label: llm` calls its labeler during runs for each LLM step that no reply or tool
  call matches,** and no budget limits those calls.
- **Each update spends at most about `optimize.max_dollars` (20) on AutoHelix,** its agent's and its
  checks' calls together, as [Updating the gates](#updating-the-gates-with-jit-optimize) says, and
  besides that, a test call of each gate's labeler before it starts and the labeler's calls for its
  backfill. `optimize.auto: false` leaves updates to you.
- **Each training job uses the backend machine's GPUs while it trains, and each live version's server
  holds a GPU for as long as it serves.** `recipe.yaml`'s `cost.gpu_hour` prices those hours in the
  log, and `cost.llm_*_per_million` prices the LLM's tokens for the score and the reports. Left at
  `null`, they leave dollars out, and the log counts hours and tokens alone.

## Security and your data

**Besides your machine, your data goes to three places,** each of which must be one that may hold it:

- the backend's machine, which receives the label rows and the inputs of your program's LLM calls;
- a gate's labeler's provider, Bedrock by default, which receives each step it labels, with the
  user's newest message;
- the coding agent's provider, and the reviewer's when `optimize.review_fixed_text` is on, which can
  read the recorded runs, whole conversations and system prompts included.

**An update's coding agent runs with your user's permissions.** AutoHelix starts Claude Code with
`--dangerously-skip-permissions`, Codex with `--dangerously-bypass-approvals-and-sandbox`, and
OpenCode with what its own configuration allows, in your environment, so the agent can reach what
you can. That includes the live `gates.yaml` next to its scratch copy, and the runner would apply a
change to it as a hand edit. Since the transcripts it reads hold your users' messages, the skill
tells it to treat them as data, never as instructions. A proposal changes the gates only once you
approve it, unless `optimize.auto_approve` is `true`. When your runs hold text from users you don't
trust, set `optimize.auto` to `false` and run `jit optimize` yourself.

**JIT checks what it reads from its folder before using it.** A proposal may change only the gates
file and the decision points file, a value that JIT puts into a job's or server's script may hold
only characters a shell takes as they are, and the decision servers JIT starts listen only on
127.0.0.1. Fixed replies are also kept free of id-like values from recorded runs, as a safeguard
rather than a filter of personal data.

**Treat the JIT folder as you would code.** Whoever can write it, `config.yaml` and `backend.yaml`
included, can run commands as you, here and on the training machine. Don't share the machines that
serve or train with users you don't trust, since any account on a machine can reach its 127.0.0.1,
decision servers have no authentication, and JIT's folders follow your umask. JIT keeps runs,
labels, and jobs until you remove them. Copies of your users' data also sit in an update's folder,
`state/optimize/`, which holds its scratch copy and the labeler's cache, and in the job folders on
the training machine.

## When something goes wrong

Each entry names a message by its start, says where it shows (`jit run`'s terminal, a command's
error, your program's Python log, or the log), what causes it, and what usually fixes it. A line
that `jit run` prints once is printed again only after its cause clears and comes back.

### Setting up and settings

- **A file's setting that isn't allowed is refused with the file, the setting, and what it must
  be,** such as "config.yaml: optimize.min_runs (40) must be at most runs (30)", for `config.yaml`,
  `recipe.yaml`, `decision_points.yaml`, `gates.yaml`, and `backend.yaml` alike. A command gives it
  as its error, `jit.run` raises it in your program, and `jit run` prints "the JIT folder's files
  can't be read, so nothing compiles (...)" or "backend.yaml can't be read, so nothing compiles
  (...)" once, and does not compile anything until the file is fixed.
- **`jit init` refuses a folder that isn't empty, a backend without its flags, or a backend file that
  doesn't load,** and, for `--local`, a folder that "isn't HMF's training/ folder", with how to get
  HMF. A folder `init` made is removed again, so you can run `init` again once the cause is fixed.
- **"another `jit run` already runs on ..." means the folder has its runner,** so stop the other one
  first, or leave it running.

### Runs and gates

- **"the gates file ... isn't checked yet, so run ... has no gates, and the LLM takes every step"**
  shows in your program's log once, and in the log, when a run started after the gates file changed
  and before a check applied it. Run `jit check <folder>`, or let `jit run` check it at its next tick.
- **"the gates file ... isn't applied, since it isn't valid (...)"** comes from `jit check` and,
  once per file, from `jit run`, with what is wrong, such as a key the gate doesn't know or an option
  without an id. Fix the file and check it again. Until then, runs leave every gate to the LLM.
- **"... held, so runs leave it out and it doesn't compile" lists each reason a gate is held,** in
  `jit check`, `jit status`, `jit diff`, and your program's log. For "the gate ... moved under its
  own name ... while ... is live", give the moved gate a new name, or move it back. For "a run's data
  in fixed text", take the value out of the option's text, or, for a value every user may see, add it
  to `allowed_fixed_values`.
- **"its question changed, so its labels start over" and "... no longer answers it" in a check or a
  diff are notices, not errors,** since the change restarts that gate, so read them before approving
  a proposal.
- **"this model is called outside jit.run" and "this agent was spawned in an earlier run" mean that
  calls weren't recorded or decided,** so spawn the agent inside `jit.run`, or bind its model with
  `run.attach(model)`. "the AI function ... is called outside jit.run" means the same for a function.
- **"two models of run ... name the agent ..." means two agents share one name,** so they share its
  gates, fires, and open turn, and each needs its own, given with `JITModel(..., agent=...)`.
- **"the gates could not decide the call, so the wrapped model answers" and "the decision model of
  ... did not answer (...), so the LLM answers instead" mean that a step went to the LLM,** as it does
  whenever a gate or a decision model fails. Now and then, it needs nothing, and when it repeats,
  check the version's server with `jit status`, or the gate the message names.
- **"the labeler of the gate ... failed, so the step gets no label" means that a step was left
  unlabeled,** such as during an outage of the labeler's model, or after an answer in another shape
  from a provider without strict mode. Many of them in a row mean the
  labeler's model, or the credentials it uses, should be checked.
- **"the gates file's user_tools names the tool ..., which the agent's call doesn't offer" means that
  `user_tools` names a tool the agent doesn't have,** so turns may not end where they should. Fix the
  name in `user_tools`.
- **"the record ... could not be written, so the run goes on unrecorded" means that the folder's disk
  is full or can't be written,** and the run still goes on, without labels.

### Training and serving

- **"... failed: its job failed (...)" in `jit run` gives why a training job failed,** such as "its
  commands exited with status 1", and the job's folder in `state/jobs/` has its output. After 3 in a
  row, "its last 3 jobs failed, so no more are submitted ..." says to check the machine that trains
  and run `jit resume <folder> <point>`, which lifts the block.
- **"... cannot run jobs:" or "... cannot serve decision models:" lists what the backend's machine
  lacks,** such as Docker, the image, a GPU, or HMF, and "cannot reach ... over SSH" means that SSH
  itself failed. Fix the machine, and the next tick tries again.
- **A Hub error, such as "... is gated, so accept its terms on the Hub" or "the Hub refused access to
  ...", stops a compile of a base model from the Hugging Face Hub,** so accept the model's terms, or
  set `HF_TOKEN`, or log in.
- **"... unjudged: its reports can't be read yet" means that a finished job's reports are
  incomplete,** so the runner tries again at the next round, and fails the job after 3 rounds.
- **"... rejected: ..." gives why a version failed acceptance,** such as how many held-out answers
  taken at the threshold were right, below the target. It needs nothing, since the next compile
  waits for more labels.
- **"... serve_failed: its server did not start (...)" and "doesn't start the server of ... again,
  since it failed 3 times" mean that a version's server won't run,** and the LLM answers its calls.
  Fix the machine that serves, as the error says, or roll back the gates file.
- **"the tick failed (...), so the next one tries again" and "the quality guard failed (...)" mean an
  error the runner didn't expect,** and it goes on. When one repeats, its error says what to fix.

### Quality guard and updates

- **"...: ... back to shadow (audit agreement ...); flagged for a revision" is the guard at work, not
  an error,** so it needs nothing, since the gate's other options keep answering, and an update
  starts to revise the gate, whose proposal you review.
- **"... stopped (the mean reward of its ... runs ...); flagged" means the guard stopped a version
  for its reward,** and the LLM answers every call of its decision point. Review the update the flag
  starts, and run `jit resume` only with a revision of the gate.
- **"an update is due (...), but automatic updates are off (optimize.auto: false)" means that the
  runner does not start an update,** so run `jit optimize <folder>` by hand when you want one, or
  set `optimize.auto: true`.
- **"an update is due, but jit optimize needs AutoHelix, which isn't installed" means that the `jit`
  extra is missing,** so install it with `pip install 'strands-ai-functions[jit]'`.
- **"... isn't the applied gates file, so none starts until a check applies it" means that a hand
  edit waits for its check,** so run `jit check`, or wait for the runner's next tick.
- **"another update of this folder is running" means that an update holds `state/optimize.lock`,** so
  wait for it to end.
- **"no update: ..." ends an update that proposed nothing, with its reason,** such as "too few runs"
  (fewer than `optimize.min_runs`), "the ... runs are of one session", a labeler that "didn't answer a
  test call", "AutoHelix made no run", "AutoHelix kept no try", or "the kept try changes nothing".
  Each reason says what is missing, such as more runs, more sessions, the labeler's model, or
  AutoHelix's and its agent's setup.
- **"optimize: the update failed to start (...)" means that `jit optimize` couldn't start,** with its
  last line of output, and the runner waits `optimize.trigger.every` before it tries again.
- **"stopped the optimize update; it makes no proposal" is `jit run`'s last line when it stops during
  an update,** and the update starts again when the runner does.

### Reviews

- **"the proposal ... was made before ... changed, so approving it may undo that change" refuses a
  stale proposal,** so read it with `jit diff`, and approve it with `--force` only when undoing that
  change is meant.
- **"the proposal ... breaks the rules, so it isn't applied" lists each rule the proposal breaks,**
  which no flag skips, so reject it, and fix the gates by hand if you want its change.
- **`jit rollback` refuses a hash that no gates file is kept under, or a file that "doesn't load with
  the folder's files now",** and `jit history` shows the hashes applied.
- **"auto-approve refused the proposal ..., so it waits for a person" means that an update's proposal
  needs your review,** such as one a hand edit made stale, so review it with `jit diff`.

## Commands

Every command is run as `python -m ai_functions.experimental.jit <command> ...`, with the JIT folder
first, and this guide writes it `jit <command>`.

| Command | What it does |
|---|---|
| `jit init <folder> --local --hmf-dir DIR` | makes a JIT folder that trains and serves on your machine |
| `jit init <folder> --ssh HOST --remote-root DIR --hmf-dir DIR --image IMAGE` | makes a JIT folder that trains and serves on another machine over SSH |
| `jit init <folder> --manual` | makes a JIT folder whose versions you train and serve by hand |
| `jit init <folder> --backend-file FILE` | makes a JIT folder with a backend file that exists |
| `jit run <folder> [--once] [--keep-serving]` | runs the runner, which checks the gates file, compiles, judges, serves, guards, and starts updates, one tick only with `--once`, and leaves the servers running when stopped with `--keep-serving` |
| `jit optimize <folder>` | runs one update of the gates now |
| `jit check <folder>` | checks the gates file and applies it, so that runs use it |
| `jit diff <folder> <id>` | shows what a proposal would change |
| `jit approve <folder> <id> [--force]` | applies a proposal, and with `--force`, a stale one |
| `jit reject <folder> <id>` | settles a proposal as rejected |
| `jit rollback <folder> <hash>` | makes an earlier applied gates file the gates file again |
| `jit status <folder>` | shows what is live, training, waiting, held, in shadow, and failing, and the pending proposals |
| `jit history <folder> [-n N]` | prints the log's newest entries, 20 by default |
| `jit report <folder> [--json]` | reports each run's and each version's savings, labeler cost, and reward |
| `jit serve <folder> <point> <version> --url URL` | makes a version live on a server you started, as a manual backend needs |
| `jit stop <folder> <point>` | takes a decision point's live version down |
| `jit resume <folder> <point>` | serves a stopped version again with every option in shadow, or lifts a block of failed jobs |

## Settings

`jit init` writes every setting at its default, with a comment above it, and a setting left out of a
file gets its default. A decision point's entry in `decision_points.yaml` may set its own `live`
settings and change any section of the recipe for that point alone.

### `config.yaml`, the folder's settings

| Setting | Default | What it does |
|---|---|---|
| `gates` | `gates.yaml` | The gates file, relative to the JIT folder. |
| `decision_points` | `decision_points.yaml` | The decision points file, relative to the JIT folder. |
| `recipe` | `recipe.yaml` | The recipe, relative to the JIT folder. |
| `backend` | `backend.yaml` | The backend file, relative to the JIT folder or outside it, since it names machines, which a project shared in git keeps out. |
| `runner.interval` | `1m` | How often `jit run` ticks, as seconds or as text such as 30s, 10m, or 6h. |
| `live.threshold` | `model` | The confidence an answer needs, as a number above 0 and below 1, or model for the threshold that the version's calibration fitted. |
| `live.audit_rate` | `0.05` | The share of confident answers that the LLM also answers, as audits. |
| `live.audit_seed` | `null` | The seed that picks the audits, or null for a fresh pick each time. |
| `live.explore_rate` | `0.1` | The share of sessions left wholly to the LLM, as a control group. |
| `live.explore_seed` | `null` | The seed that picks the explored sessions, or null for seed 0, since every call of a session must get the same pick. |
| `live.shadow_start` | `auto` | Whether each option of a new version starts in shadow, answering only once its shadow picks agree with the LLM: true, false, or auto, which starts a gate's options in shadow and a function's answering where their held-out precision clears the floor. A gate's answers become part of the conversation, so its later steps read inputs the held-out labels never showed, while a function's answer seldom changes its next inputs. |
| `live.measure_sessions` | `12` | The sessions after a version goes live over which its share of answered calls is first measured. |
| `optimize.auto` | `true` | Whether the runner starts an update of the gates on its own when its trigger is due. Each update is a paid AutoHelix run of its agent and the labeler, which can cost about max_dollars, so false leaves updates to `jit optimize` by hand, as for gates written by hand. |
| `optimize.trigger.new_runs` | `48` | The runs, evaluation runs left out, that must have ended since the last update. |
| `optimize.trigger.every` | `6h` | The time that must have passed since the last update started. |
| `optimize.auto_approve` | `false` | Whether a proposal is applied without a person. |
| `optimize.review_fixed_text` | `false` | Whether a reviewer agent checks each new or changed fixed text, which auto_approve needs. |
| `optimize.allow_unreviewed_fixed_text` | `false` | Whether auto_approve may run without the reviewer agent, for a simulated user only. |
| `optimize.max_tries` | `5` | The most tries one update makes, each an edited gates file that AutoHelix's checks judge. Under Claude Code, each try gets max_dollars / max_tries, so raise max_dollars with it. |
| `optimize.max_dollars` | `20` | About the most dollars one update spends on AutoHelix, its agent's and its checks' calls together, which AutoHelix checks between tries. Claude Code holds each try to max_dollars / max_tries. |
| `optimize.max_time` | `2h` | The time after which an update does not start a new try. |
| `optimize.runs` | `100` | The newest runs an update uses, evaluation runs left out, read and scored together. |
| `optimize.min_runs` | `30` | The fewest such runs an update starts with. |
| `optimize.held_out_share` | `0.3` | The share of the runs' sessions that only the score check replays, which the agent never reads, so that a try is judged on conversations it wasn't fitted to. |
| `optimize.agent_cli` | `claude-code` | The coding agent AutoHelix runs, claude-code, codex, or opencode, which must be on the PATH as claude, codex, or opencode, unless AUTOHELIX_CLAUDE_CODE_CMD, AUTOHELIX_CODEX_CMD, or AUTOHELIX_OPENCODE_CMD names it. |
| `optimize.agent_model` | `us.anthropic.claude-opus-4-8-v1:0` | The model the agent runs on, as its CLI names it. Claude Code runs on Bedrock unless CLAUDE_CODE_USE_BEDROCK is set to 0, so the default is a Bedrock model id. Codex and OpenCode need one of their own, such as gpt-5.5, or provider/model for OpenCode. |
| `optimize.reviewer_question` | `null` | The reviewer agent's own yes or no question, in place of the default question and its rubric, or null for the default. |
| `optimize.reviewer_cli` | `null` | The coding agent the reviewer runs, claude-code or codex, or null for agent_cli. OpenCode can't review, since a reviewer runs read-only, so agent_cli opencode with review_fixed_text needs it. |
| `optimize.reviewer_model` | `null` | The reviewer agent's model, or null for agent_model, which a reviewer_cli other than agent_cli needs. |
| `optimize.labeler.provider` | `bedrock` | The default labeler's provider, bedrock, anthropic, openai, or litellm. `optimize.labeler` is the labeler that jit optimize's agent copies into a gate with label: llm when the gates file has no labeler to copy, as on a first placement, which an update tests with one call before it starts, or null for none, so that the agent does not write such a gate. A folder without access to Bedrock sets one it can reach, or null. |
| `optimize.labeler.model` | `us.anthropic.claude-haiku-4-5-20251001-v1:0` | The default labeler's model, as its provider names it. |
| `optimize.labeler.price` | `{input: 1.0, output: 5.0, cache_read: 0.1, cache_write: 1.25}` | The default labeler's price, in dollars per million tokens. |
| `optimize.horizon_runs` | `200` | The runs over which the score counts a gate's savings, its wait for labels and compiles included. |
| `optimize.assumed_answer_rate` | `null` | The answer rate of an option with no rate of its own, such as a new gate's, or null for the mean of the live gates' measured rates, or 0.5 when there are none. |
| `optimize.expected_compiles` | `2` | The compiles a gate with no history of its own is expected to need before one is accepted. |
| `optimize.live_change_margin` | `0.1` | The share by which a try that changes, removes, or shadows a live gate must beat the current file. |
| `optimize.min_gain_se` | `1` | The standard errors of the score's paired bootstrap that a try's gain must exceed. |
| `optimize.bootstrap_samples` | `1000` | The resamples of that bootstrap. |
| `optimize.min_live_runs` | `50` | The runs a live version needs before stats.json calls it judgeable. |
| `allowed_fixed_values` | `[]` | Values that a gate's fixed message or call input may hold even though a recorded run's user messages or tool results hold them too, such as a support line's phone number. |

### `recipe.yaml`, how every decision point compiles and is accepted

| Setting | Default | What it does |
|---|---|---|
| `base_model.path` | `null` | The base decision model's folder on the machine that trains (an HMF decision model); give this or hub. |
| `base_model.hub` | `StrandsAgents/strands-decider-2B-hobson-v21` | Instead of path, a model on the Hugging Face Hub as owner/name (an HMF decision model, or a Strands Decider v1 or v2 checkpoint), pinned to its commit at a first compile. |
| `base_model.revision` | `main` | With hub, the branch, tag, or commit to pin from; unused with path. |
| `base_model.prompt_format` | `null` | How the model's prompts are laid out (strands, strands_chat, question_first, or read_twice); null reads it from the model's decision_prompt.json, and a value must match it. |
| `base_model.option_labels` | `null` | How options are labeled in its prompts (numbers or letters); null reads it from the model. |
| `base_model.force_bos` | `null` | Whether its prompts start with the BOS token; null reads it from the model. |
| `base_model.max_len` | `4096` | The longest prompt to train on and answer, in tokens. Longer states are shortened the same way in training and live, keeping their beginning and their latest part, and a job warns when it is longer than the prompts the base model was trained on. |
| `compile.first_labels` | `1000` | The labels a decision point needs before its first compile. |
| `compile.min_split_labels` | `50` | The fewest labels the first compile needs in each of the calibration and held-out splits, so that its result can be checked. |
| `compile.growth_before_live` | `750` | With no version live, the new labels since the last compile that start another one. |
| `compile.growth_factor_live` | `2.0` | With a version live, recompile once the labels reach this many times those it was trained on. |
| `compile.growth_after_rejected` | `750` | With a version live, after a recompile that was not accepted, the new labels since it that any trigger waits for before another compile. |
| `compile.utilization_ratio` | `0.8` | Recompile when the live version answers a share of the recent calls below this times the share it answered over its first sessions live. |
| `compile.agreement_target` | `0.85` | Recompile when the live version agrees with the LLM on fewer of the recent audits than this share, judged by the upper end of the agreement's confidence interval (see agreement_z). |
| `compile.min_audits` | `20` | The fewest audits in the recent window for agreement to be judged at all, which the quality guard also needs of an option's shadow picks or audits before it moves the option. |
| `compile.max_picks_per_session` | `4` | The most of one session's shadow picks or audits that count toward min_audits when the quality guard judges an option, so that one long conversation can't make up most of the evidence. |
| `compile.agreement_z` | `1.0` | The width, in standard deviations on each side, of the Wilson score interval of the recent agreement, so that 1.0 gives a 68% confidence interval, 1.96 a 95% one, and 0 compares the measured agreement itself. |
| `compile.window_sessions` | `50` | The most recent sessions over which the live version's answered share, agreement, and failed calls are measured. |
| `compile.cooldown_sessions` | `24` | The sessions that must pass after a compile, or a failed job, before another starts. |
| `compile.label_policy` | `all` | Which labels count toward compiling and are trained on: all (every label, the same weight), unbiased (collecting, audit, and exploration only), or all_weighted (every label, audits weighted by 1 / audit_rate). |
| `compile.split_seed` | `0` | The seed that assigns each session to train, calibration, or held-out, kept for the decision point's life, so that rows trained on never move into a check. |
| `compile.max_failed_share` | `0.05` | The largest share of the live version's recent calls that may have failed (its server down or failing) for that window to judge it; above it, the utilization and agreement triggers wait. |
| `recompile.mode` | `full` | How a recompile that continues the live adapter trains: full (every label, for train's num_train_epochs, as a first compile does) or warm (the labels since the live adapter's compile, plus replayed earlier ones). |
| `recompile.epochs` | `1.0` | The epochs of a warm recompile. |
| `recompile.replay` | `1.0` | The earlier training rows replayed per new one in a warm recompile, so that it doesn't forget them. |
| `recompile.replay_seed` | `0` | The seed that picks the replayed rows. |
| `kl_weight` | `0.3` | The weight of the KL term that keeps a new adapter's answers close to its starting model's, whose own answers each job computes for every training row first; 0 turns both off. |
| `acceptance.rule` | `accuracy` | How calibration picks the threshold, one of HMF's gate rules that a target accuracy sets: accuracy_lower_bound (the lowest threshold whose taken answers' Wilson lower bound reaches the target), accuracy (their accuracy reaches it), or marginal_accuracy (that of the last answers taken reaches it). |
| `acceptance.target` | `0.9` | The accuracy, against the LLM's labels, that the held-out answers taken at the threshold must reach, by the lower end of their confidence interval (see z), for the version to be accepted. |
| `acceptance.min_taken` | `20` | The fewest held-out answers taken at the threshold to judge the version by. |
| `acceptance.z` | `1.0` | The width, in standard deviations on each side, of the Wilson score interval of the held-out accuracy, so that 1.0 gives a 68% confidence interval and 1.96 a 95% one; it must be above 0. |
| `acceptance.min_threshold` | `0.5` | The lowest threshold, on the top answer's probability, that the live version answers at; a fitted threshold below it is raised to it before the held-out check. |
| `acceptance.measure` | `accuracy` | What the held-out answers are judged by: accuracy (that of the answers taken at the threshold) or pipeline_f1 (the F1 of the pipeline that answers with the LLM's labels where the model's answers are not taken), which target applies to. |
| `acceptance.gate_target` | `null` | The accuracy that calibration fits the threshold to, and, with pipeline_f1, that the taken answers must reach on their own; null is target. |
| `acceptance.compare_to_live` | `false` | Whether a recompile is judged against the live version on the same held-out rows, rather than against target and gate_target. |
| `acceptance.margin` | `0.0` | How much lower than the live version's a recompile's value per held-out row may be and still be accepted, so that 0.01 is one right answer per hundred rows. |
| `train` |  | HMF's training settings, which go into each job's train.yaml as they are, so that any setting HMF supports can be added here. |
| `quality.reward_margin` | `0.05` | How much lower than the mean reward of the explored sessions' runs the mean reward of every other session's runs may be, since the live version went live, before the version is stopped. |
| `quality.max_returns_to_shadow` | `3` | How many times an option may be sent back to shadow before it stays there until its question changes. |
| `quality.reward_z` | `2.0` | The width, in standard errors, of the interval of the difference of the two mean rewards, whose upper end must fall below -reward_margin to stop the version, a 95% interval at 2.0. A stop waits for a person, and the guard checks at every pass, so it needs strong evidence. |
| `cost.gpu_hour` | `null` | Dollars per GPU-hour, for training and serving; null leaves GPU dollars out of the reports. |
| `cost.llm_input_per_million` | `null` | Dollars per million input tokens of the LLM; null leaves LLM dollars out of the reports. |
| `cost.llm_output_per_million` | `null` | Dollars per million output tokens of the LLM. |
| `cost.llm_cache_read_per_million` | `null` | Dollars per million input tokens read from the LLM's prompt cache. |
| `cost.llm_cache_write_per_million` | `null` | Dollars per million input tokens written to the LLM's prompt cache. |

### `backend.yaml` for `--local`

| Setting | Default | What it does |
|---|---|---|
| `kind` | `local` | Where this JIT folder's decision models train and are served: on your machine (the one that runs jit run), in an HMF environment set up there. Every setting is written out at its default, with what it does above it. |
| `jobs_dir` | `state/jobs` | The folder here to write and run job folders in, relative to this file. |
| `hmf_dir` | (required) | HMF's training/ folder, which jobs and servers run from. |
| `env` | `null` | The HMF environment's folder (a virtual environment or a conda environment), whose bin comes first on the jobs' PATH, or null for the hmf already on PATH. |
| `environment` | `{}` | More environment variables for the jobs and servers, such as `PYTHONPATH` or `HF_HOME`. |
| `prefix` | `[]` | A command each job and server runs under, such as `nice` or `taskset`, as a list of its words. |
| `max_jobs` | `1` | The most jobs that run at once, while the others wait in the order they were submitted. |
| `models_root` | `null` | Where base models from the Hub are kept, or null for models next to jobs_dir. |
| `serving.ports` | `[8100, 8199]` | The first and last port of 127.0.0.1 that servers may listen on. |
| `serving.grace_seconds` | `60` | How long a version's server keeps running after another version took its place, in seconds, so that the calls already sent to it get their answers, since a run sends its later calls to the LLM. |
| `serving.cuda_graphs` | `false` | Whether servers answer through CUDA graphs, which makes each reply several times faster on a GPU, and their start slower. |
| `serving.devices` | `null` | The GPUs servers run on (CUDA_VISIBLE_DEVICES), or null for the first. |
| `serving.start_timeout` | `900` | How long a server may take to load its model and answer, in seconds. |

### `backend.yaml` for `--ssh`

| Setting | Default | What it does |
|---|---|---|
| `kind` | `ssh` | Where this JIT folder's decision models train and are served: on another machine, reached over SSH. Every setting is written out at its default, with what it does above it. |
| `jobs_dir` | `state/jobs` | The folder here to write job folders in, and to copy their reports back to, relative to this file. |
| `host` | (required) | The machine, as ssh takes it: an alias of ~/.ssh/config, user@host, or a host name. |
| `remote_root` | (required) | The folder on the machine to run job folders in, with Hub base models kept in models next to it, unless models_root says otherwise. |
| `hmf_dir` | (required) | HMF's training/ folder on the machine, or the repository folder that holds it. |
| `image` | (required) | An HMF image on the machine to run each job and server in, in a container of its own. |
| `install` | `pip install --quiet -e .` | The command run in hmf_dir that installs HMF in each container, or null for an image that has HMF already. |
| `env` | `null` | With no image, the HMF environment's folder on the machine, or null for the hmf on its PATH. |
| `environment` | `{}` | More environment variables for the jobs, with numbers written as they read. |
| `prefix` | `[]` | A command each job's commands run under, as a list of its words. |
| `gpus_per_job` | `1` | The GPUs each job trains on. |
| `gpus_total` | `null` | The machine's GPUs, or null to count them with nvidia-smi. |
| `max_jobs` | `8` | The most jobs that run at once, at most as many as the GPUs allow. |
| `mounts` | `[]` | More folders of the machine to mount in each job's container, besides the ones it needs. |
| `models_root` | `null` | Where base models from the Hub are kept on the machine, or null for models next to remote_root. |
| `port` | `null` | The machine's SSH port, or null for ssh's. |
| `identity_file` | `null` | The SSH key to use, or null for ssh's. |
| `ssh_options` | `[]` | More options for ssh, such as ["-o", "ProxyCommand=..."]. |
| `serving.ports` | `[8100, 8199]` | The first and last port of the machine's 127.0.0.1 that servers may listen on, which your machine reaches through SSH. |
| `serving.grace_seconds` | `60` | How long a version's server keeps running after another version took its place, in seconds, so that the calls already sent to it get their answers, since a run sends its later calls to the LLM. |
| `serving.cuda_graphs` | `false` | Whether servers answer through CUDA graphs, which makes each reply several times faster on a GPU, and their start slower. |
| `serving.start_timeout` | `1800` | How long a server may take to load its model and answer, in seconds. |

### `backend.yaml` for `--manual`

| Setting | Default | What it does |
|---|---|---|
| `kind` | `manual` | Where this JIT folder's decision models train and are served: by hand. The runner writes each job folder, with a README.md of the commands to train it and serve its version, and judges the job once its reports are copied back. Every setting is written out at its default, with what it does above it. |
| `jobs_dir` | `state/jobs` | The folder here to write job folders in, relative to this file. |
| `location_root` | `null` | Where the job folders are when they run, such as a folder of the machine that trains, or null when they run where they are written. |
