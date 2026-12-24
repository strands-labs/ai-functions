<div align="center">
  <div>
    <a href="https://strandsagents.com">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://strandsagents.com/latest/assets/wordmark-github-dark.svg">
        <img src="https://strandsagents.com/latest/assets/wordmark-github-light.svg" alt="Strands" width="320">
      </picture>
    </a>
  </div>

  <h1>
    Strands AI Functions
  </h1>

  <p>
    <b>Functions that think, learn, and self-correct. Welcome to programming with built-in intelligence.</b>
  </p>

  <div align="center">
    <a href="https://python.org"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/strands-ai-functions"/></a>
    <a href="https://pypi.org/project/strands-ai-functions/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/strands-ai-functions"/></a>
    <a href="https://github.com/strands-labs/ai-functions/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/github/license/strands-labs/ai-functions"/></a>
    <a href="https://github.com/strands-labs/ai-functions/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/strands-labs/ai-functions?style=flat"/></a>
  </div>

  <p>
    <a href="docs/tutorial.md">Tutorial</a>
    · <a href="examples/">Examples</a>
    · <a href="docs/architecture.md">Architecture</a>
    · <a href="https://strandsagents.com/">Strands Agents</a>
  </p>
</div>

<hr>

Strands AI Functions is a Python library built around a new abstraction: functions that behave like standard Python functions, but are evaluated by AI agents. The library develops this idea from a single verified call up to distributed teams of agents that improve run over run:

- **Don't prompt-and-pray** — Declare *post-conditions* on a function and the library runs a self-correcting loop until the output satisfies them, preventing cascading errors in complex workflows. When checking the output isn't enough, ask for a proof: state formal rules, and each answer is returned proven correct. Or have the agent write an implementation proved correct for every input, and run it as native code with no model calls.
- **Native Python objects** — Agents can dynamically generate and execute code, so an AI Function can take and return real Python values (a `DataFrame`, not a JSON blob).
- **Just functions** — Run them in parallel with `asyncio.gather`, pass them to other agents as tools, and share them as ordinary Python libraries.
- **Stateful threads and teams** — Spawn a function into a live **AI Thread** that keeps its history; run several threads on a coordinator and let them discover and message each other.
- **One team, many runtimes** — Threads implement a common protocol, so any agent runtime can join a team; wrappers for Claude Code, Kiro and Codex ship in the box and are discovered, messaged, and orchestrated exactly like native threads.
- **Natively distributed execution** — Swap the in-process coordinator for a client, and the same code runs across processes and machines.
- **Memory and optimization** — Backpropagation-style natural-language feedback updates the prompts, facts, and code your workflow relies on, so it continuously improves.
- **Economics-aware execution** — Declare what a result is worth in dollars, what each candidate model's tokens cost, and the library decides which model to try, whether to switch after a failure, and when to stop.
- **Learned decision models** — JIT watches the routine decisions your LLM calls make, such as which team a ticket goes to or which tool to call next, trains a small decision model to make them, and lets it answer in the LLM's place once it has shown that it decides as the LLM would.

## Getting Started

```bash
# using pip
pip install strands-ai-functions
# using uv
uv add strands-ai-functions
```

AI Functions supports all Strands [model providers](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/model-providers/) and defaults to Amazon Bedrock (see [Configuring Credentials](https://strandsagents.com/latest/documentation/docs/user-guide/quickstart/python/#configuring-credentials)). To use a different provider or model, pass it in the decorator:

```python
from strands.models.openai import OpenAIModel

model = OpenAIModel(client_args={"api_key": "<KEY>"}, model_id="gpt-4o")

@ai_function(model=model)
def my_function() -> str:
    """[...]"""
```

## A First AI Function

An AI Function is defined with the `@ai_function` decorator: the return type is declared with an ordinary return annotation, and the task is described in the docstring, which is interpreted as a template and filled in with the call arguments.

```python
from ai_functions import ai_function

@ai_function
def translate_text(text: str, lang: str) -> str:
    """
    Translate the text below to the following language: {lang}.
    ---
    {text}
    """

print(translate_text.run_sync("It was the best of times", lang="fr"))
```

That's the whole thing: the library creates an agent, builds the prompt, runs it, and parses and validates the typed result. AI Functions are async-native, so `await translate_text(...)` is the canonical form, and `run_sync` is the blocking convenience for scripts. In codebases with strict type checking, the return type can instead be declared on the decorator (`@ai_function[str]`), which type-checks cleanly; see the [tutorial](docs/tutorial.md#return-types).

## Post-Conditions

Programmers should not "prompt-and-pray" for an agent's result to be correct – they should *verify* it. Post-conditions are functions (plain Python or other AI Functions) that validate the result; if any fail, the model is automatically re-prompted with the errors and tries again, up to `max_attempts` times. The function only returns once every post-condition passes.

```python
from pydantic import BaseModel

from ai_functions import ai_function
from ai_functions.ai_thread import PostConditionResult


class MeetingSummary(BaseModel):
    attendees: list[str]
    summary: str
    action_items: list[str]


# A post-condition can be any Python function that validates the output...
def check_length(response: MeetingSummary):
    length = len(response.summary.split())
    assert length < 50, f"Summary must be less than 50 words long, but is {length}."


# ... or an AI Function, since AI Functions *are* just functions.
@ai_function
def check_style(response: MeetingSummary) -> PostConditionResult:
    """
    Check if the summary below uses bullet points and provides the reader
    with the necessary context:
    <summary>
    {response.summary}
    </summary>
    """


@ai_function(post_conditions=[check_length, check_style], max_attempts=5)
def summarize_meeting(transcripts: str) -> MeetingSummary:
    """
    Write a summary of the following meeting in less than 50 words.
    <transcripts>
    {transcripts}
    </transcripts>
    """


summary = await summarize_meeting(transcripts)  # a validated MeetingSummary instance
```

Each direct call is a one-shot: it runs on a fresh, private thread and keeps no history between calls (for state, see [Stateful AI Threads](#stateful-ai-threads) below).

### From checks to proofs

Post-conditions work well when the correctness of a result is easy to check. But sometimes a result can only be shown correct by showing that its derivation is correct. For example, the answer to a question about a policy is right only if it follows from records retrieved from trusted sources, with every relevant rule applied correctly. The `ai_functions.experimental.verified` module supports exactly this. You write the policy in Lean or Python, and the agent returns the answer together with a proof, which Lean checks before the call returns. Each answer comes with a certificate listing what the proof trusts: the records returned by your tools, and the agent's judgments, such as how it read the question.

```python
from ai_functions.experimental import verified

@verified.ai_function(
    contract=HR.DecisionCorrect,                  # a correct decision, defined in Lean
    tools=[tenure_months, vacation_days_left],    # tool results become facts the proof can use
    judgments=[HR.requestedLeave],                # what the agent must read from the message
)
def decide(employee: str, message: str) -> bool:
    """Decide the leave request employee {employee} sent: "{message}" """


@verified.ai_compile(contract=best_payout)        # proved once, for every input
def max_payout(balance_cents: int, fixed_fee_cents: int, fee_bps: int, limit_cents: int) -> int:
    """Return the largest affordable payout in cents."""
```

Sometimes the same derivation works for every input, with no records to look up or messages to interpret. Rather than running an agent on every call, `verified.ai_compile` has the agent write a program once and prove that it satisfies the contract for *every* input. After that, the function is compiled to machine code and runs with no model involved. See the [verified documentation](docs/verified.md), and the [leave-request](examples/verified/hr.py) and [payout](examples/verified/payout.py) examples.

## Native Python Objects

Agents are usually limited to serializable inputs and outputs. An AI Function can instead be given a Python execution environment, letting the agent generate and run code to process arbitrary data and return native Python objects, with post-conditions guaranteeing the result's shape.

The "universal loader" below takes a file in *any* format, inspects it, and returns a validated `DataFrame` (see `examples/code_execution/universal_loader.py`):

```python
from pandas import DataFrame, api

from ai_functions import ai_function


def check_invoice(df: DataFrame):
    assert {"product_name", "quantity", "price", "purchase_date"}.issubset(df.columns)
    assert api.types.is_integer_dtype(df["quantity"]), "quantity must be an integer"
    assert api.types.is_float_dtype(df["price"]), "price must be a float"


# code execution has to be explicitly enabled
@ai_function(code_execution_mode="local", code_executor_additional_imports=["pandas.*", "sqlite3", "json"], post_conditions=[check_invoice])
def import_invoice(path: str) -> DataFrame:
    """
    The file `{path}` contains purchase logs. Extract them in a DataFrame with
    columns: product_name (str), quantity (int), price (float), purchase_date (datetime).
    """


df = import_invoice.run_sync("data/invoice.json")     # agent inspects the JSON and maps it
df = import_invoice.run_sync("data/invoice.sqlite3")  # agent reads the schema and writes the queries
```

See [Security](#security) for the safety properties of local code execution.

## Multi-Agent Workflows

Because AI Functions are just async functions, multi-agent systems are built with the composition tools Python already has, and the library adds two more styles on top: **compose** functions in code when the control flow is known, hand functions to an agent as **tools** when the agent should decide, or spawn **teams of threads** that discover and message each other.

### Composing functions

Standard `asyncio` composition runs agents in parallel; native return types let their results flow through the workflow like any other data (see `examples/workflows/stock_report.py`):

```python
import asyncio

import pandas as pd
from strands_tools import exa

from ai_functions import ai_function


@ai_function(tools=[exa])
def research_news(stock: str) -> str:
    """Research and summarize the current news for the stock symbol: {stock}"""


@ai_function(code_execution_mode="local", code_executor_additional_imports=["pandas.*", "yfinance.*"])
def research_price(stock: str) -> pd.DataFrame:
    """
    Use the `yfinance` package to retrieve the historical prices of {stock} over
    the last 30 days. Return a DataFrame with columns ["date", "price"].
    """


@ai_function
def write_report(stock: str, news: str, prices: pd.DataFrame) -> str:
    """
    Write an HTML report on the trend of the stock {stock}, based on the
    provided `prices` DataFrame and this news summary: {news}
    """


async def stock_report(stock: str) -> str:
    news, prices = await asyncio.gather(research_news(stock), research_price(stock))
    return await write_report(stock, news, prices)
```

### AI Functions as tools

An AI Function can be handed to another agent as a tool, delegating the decision of when to invoke it (see `examples/workflows/research_team.py`):

```python
@ai_function(description="Perform web searches relevant to a query and return a summary of the results.", tools=[exa])
def websearch(query: str) -> str:
    """Perform a web search on the following topic and summarize your findings: {query}"""


@ai_function(tools=[websearch])
def report_writer(topic: str) -> str:
    """Research the following topic and write a report: {topic}"""
```

## Stateful AI Threads

When the same conversation should be reused across several calls, a function can be spawned into a stateful **AI Thread**. The handle returned by `spawn()` refers to a live thread on which every `run` accumulates history:

```python
handle = await assistant.spawn()

r1 = await handle.run(message="What is the capital of France?")
# The agent sees the full conversation history from turn 1.
r2 = await handle.run(message="What about Germany?")
```

A handle also supports `notify` (inject out-of-band context without starting a cycle), `fork` (branch a conversation, sharing the past but diverging from the fork point), and explicit lifecycle control (`pause`, `resume`, `cancel`, `terminate`). See the [tutorial](docs/tutorial.md#ai-threads-adding-state) for details.

## A Team of AI Threads

Several threads can run side by side on the same **coordinator** and communicate with each other. An `InMemoryCoordinator` is the registry and router; a `LocalWorker` is the execution engine that hosts threads and drives their cycles. Every AI Thread is automatically given two tools, `list_threads` (to discover its peers) and `send_message` (to delegate work to them), so no manual wiring is needed:

```python
import asyncio

from strands_tools import exa

from ai_functions import ai_function
from ai_functions.runtime import InMemoryCoordinator, LocalWorker


# `researcher` knows how to look things up on the web.
@ai_function(tools=[exa])
def researcher(topic: str) -> str:
    """
    Research the following topic on the web and return a concise factual
    summary, citing the sources you used: {topic}
    """


# `writer` produces short reports and can delegate fact-finding to its teammate.
@ai_function
def writer(brief: str) -> str:
    """
    Write a short report based on the following brief: {brief}

    Work with a teammate named `researcher` (who has access to web search).
    Send them messages describing what to search for, or follow-up messages to
    request missing information.
    """


async def main() -> None:
    coord = InMemoryCoordinator()
    worker = await LocalWorker(coord).register()

    _ = await coord.spawn(researcher, thread_name="researcher")
    writer_handle = await coord.spawn(writer, thread_name="writer")

    # The writer reaches out to the researcher on its own whenever it needs a fact.
    report = await writer_handle.run(brief="recent progress on room-temperature superconductors")
    print(report)

    await worker.close()


if __name__ == "__main__":
    asyncio.run(main())
```

`send_message` supports three modes: `"wait"` (block on the peer's reply), `"fire_and_forget"` (schedule and return immediately), and `"continue_then_receive"` (dispatch, end the current cycle, and resume automatically when the reply arrives). Children spawned with `parent_id` have their token usage roll up to the parent, and every turn, tool call, and lifecycle transition is available as an event stream via `coordinator.on(...)`. Orchestration logic that is not naturally expressed as a single prompt can be written as a custom **Spawnable**: a plain-Python workflow that runs as a thread and spawns AI subagents of its own. See the [tutorial](docs/tutorial.md) for all of these.

## Threads Are a Protocol: Claude Code, Kiro, or Your Own

An AI Function is only one implementation of the thread contract. Anything that implements the small `Spawnable` protocol can be hosted by a worker, and every implementation gets the full runtime surface: peers discover it with `list_threads` and delegate to it with `send_message`, orchestrators drive it through the same handle and lifecycle, its activity streams into the same event log, and post-conditions validate its results. The library ships three implementations that wrap external agent runtimes: `ClaudeAgent` runs a [Claude Code](https://docs.anthropic.com/en/docs/claude-code) session (via the Claude Agent SDK), `KiroAgent` runs a [Kiro](https://kiro.dev) session (via the Agent Client Protocol), and `CodexAgent` runs a [Codex](https://developers.openai.com/codex) session (via the Codex SDK). The external runtime keeps its own conversation and tools; to the rest of the team, it is a thread like any other.

```python
from claude_agent_sdk import ClaudeAgentOptions

from ai_functions.claude_code import ClaudeAgent
from ai_functions.runtime import InMemoryCoordinator, LocalWorker

coord = InMemoryCoordinator()
worker = await LocalWorker(coord).register()

# A Claude Code session as a thread, next to the AI Functions from the previous section.
coder = await worker.spawn_locally(ClaudeAgent(options=ClaudeAgentOptions()), thread_name="coder")
_ = await coord.spawn(researcher, thread_name="researcher")

# Same handle API, same events, same peer messaging.
result = await coder.run("Profile src/parser.py and fix the hot spot. Ask `researcher` for the algorithm.")
```

The Claude and Codex sessions are even given the coordinator's `list_threads` / `send_message` tools (bridged in over MCP), so they can delegate to their teammates on their own, exactly like a native thread. Backends ship as extras (`pip install 'strands-ai-functions[claude-code]'`, `[kiro]`, or `[codex]`); see the [tutorial](docs/tutorial.md#threads-as-a-protocol-claude-code-kiro-and-codex) and the runnable `examples/integrations/claude_code.py` and `examples/integrations/kiro.py`.

## Distributed Operation

The coordinator and workers do not have to live in the same process. A `CoordinatorEndpoint` is a WebSocket server that fronts a coordinator; a `CoordinatorClient` connects to it and behaves exactly like a local coordinator:

```python
# in-process
coord = InMemoryCoordinator()

# distributed: nothing else in the application changes
coord = await CoordinatorClient.connect("ws://coordinator.internal:9901/rpc")
```

`coord.spawn`, `handle.run`, `send_message`, and event subscriptions all work identically. Threads hosted on different clients are full peers: a thread that closes over local state (a database connection, an in-memory model) keeps running in the process that owns that state, while remaining reachable by every other thread through the shared coordinator. See the [tutorial](docs/tutorial.md#distributed-operation) for a worked example.

### From the CLI

The `ai-functions` CLI turns the coordinator into a machine-wide runtime: agent scripts started in separate terminals register with it, become discoverable by each other, and can be driven from the shell:

```console
$ ai-functions server
ai-functions coordinator listening at ws://127.0.0.1:52115/rpc

$ ai-functions run alice.py        # host an agent script as a live thread
hosting 'main' as thread-a3f2…

$ ai-functions ps
THREAD ID        STATUS   SHAPE        NAME    WORKER
thread-a3f2…     idle     str_prompt   alice   worker-91b4…
thread-77c1…     idle     str_prompt   bob     worker-c802…

$ ai-functions submit thread-a3f2 "pick a city"
How about Kyoto?

$ ai-functions logs thread-a3f2 --follow   # stream the event log
$ ai-functions attach thread-a3f2          # open a live TUI for the thread
```

`attach` opens a live view of a running thread (here the writer delegating a fact-check to its researcher teammate via `send_message`), and its input bar can submit new work or inject context mid-run:

<p align="center">
  <img src="assets/tui.png" alt="The attach TUI showing a live writer thread: the transcript includes a send_message tool call to the researcher thread and its reply, with an input bar for submitting or injecting messages." width="720">
</p>

See the [tutorial](docs/tutorial.md#running-agents-across-processes) for writing agent scripts with `ai_functions.serve`.

## Memory and Optimization

Just as PyTorch or JAX optimize parameters via backpropagation through a computation graph, AI Functions optimize agentic workflows via natural-language feedback propagation. Named parameters (prompt fragments, learned facts, or reusable Python code) live in a pluggable *memory backend* and are passed to functions as ordinary arguments. After a run, feedback attached to the output is propagated backward through the *computation graph* of the calls that produced it, and an *optimizer* updates only the parameters responsible:

```python
memory = JSONMemoryBackend(WritingMemory, actor_id="user-1", path="memory.json")
optimizer = TextGradOptimizer()

# Forward pass: trace() runs the function and remembers which recalled
# parameters (and prior results) it consumed; passing them as arguments
# is what wires the computation graph.
summary = await summarize.trace(
    text=document,
    tone_guidelines=await memory.recall("tone_guidelines"),
)

# Propagate natural-language feedback backward through the computation graph
# and commit the updated parameters. The next run recalls the improved values.
await optimizer.step(
    summary,
    "The summary should be more concise and use bullet points.",
    backends=[memory]
)
```

*Procedural* parameters extend the same mechanism to code: the optimizer can store the Python an agent wrote to solve a task, so later runs reuse a proven implementation instead of regenerating it, a form of JIT compilation for agentic logic. Backends and optimizers are pluggable, and memory can also be exposed to agents as tools. See the [tutorial](docs/tutorial.md#memory-and-optimization) for the full workflow, `examples/memory/optimization.py` for a multi-agent example, and `examples/projects/scipy_learning.py` for a complete learning loop on a code-generation benchmark.

## Economics-Aware Execution

Post-conditions give an AI Function correctness semantics; the `ai_functions.experimental.economics` module adds the economics: what a result is worth in dollars, what each candidate model's tokens cost, and therefore which model to try, whether to switch after a failure, and when to stop. One rule governs every attempt: **an attempt is worth making only when it's expected to yield more than it costs**.

```python
from ai_functions import ai_function
from ai_functions.experimental.economics import LLMForecaster, PricedModel, Prices, routed

# The candidate models, priced at what you pay (dollars per million tokens).
HAIKU = PricedModel(model="global.anthropic.claude-haiku-4-5-20251001-v1:0",
                    prices=Prices(input=1.00, output=5.00))
SONNET = PricedModel(model="global.anthropic.claude-sonnet-4-6",
                     prices=Prices(input=3.00, output=15.00))


# A solved instance is worth 50 cents to us; check_sat is an ordinary
# post-condition that verifies the assignment against the clauses.
# Per-model pass rate and cost estimates come from a lightweight
# AI Function (LLMForecaster).
@routed(models=[HAIKU, SONNET], value=0.50, beliefs=LLMForecaster())
@ai_function(post_conditions=[check_sat])
def solve(clauses: str) -> Assignment:
    """Find a satisfying assignment for this 3-SAT formula over variables x1..xN.

    {clauses}"""

result = await solve(clauses=clauses)   # called like any AI Function
```

`@routed` stacks on an ordinary `@ai_function`, routing each call across several models. `value` is what a verified success is worth in dollars; `models` are the candidates, each pairing a model with its token prices; and the post-conditions define success. Each call starts from per-candidate estimates (the chance of passing and expected cost, provided here by `LLMForecaster`), tries the most profitable candidate, returns its result if it passes, switches if it fails, and abstains when no candidate is worth its cost. See the [economics documentation](docs/economics.md) for more details.

## Method Agents

The `ai_functions.experimental.methods` module applies `@ai_function` to methods. Each `@ai_method` on a `MethodAgent` is a typed AI Function whose docstring can read the object's state through `self`, and `agents()` hands every method to another agent as a typed tool (see `examples/methods/analyst_team.py`):

```python
from ai_functions.experimental.methods import MethodAgent, ai_method


class Analyst(MethodAgent):
    def __init__(self, notes: str) -> None:
        self.notes = notes

    # Other agents see this method as the `analyst_causes` tool.
    @ai_method(Finding, description="Name the likely causes of a symptom")
    def causes(self, symptom: str, max_causes: int = 2) -> Finding:
        """Using only these notes, name at most {max_causes} likely causes of {symptom}:

        {self.notes}
        """


analyst = Analyst(notes)


@ai_function(tools=analyst.agents())
def postmortem(incident: str) -> str:
    """Write a short postmortem for this incident, using the analyst's tools: {incident}"""
```

A method can also run on a live thread whose calls share history, have its proposals checked by a gate that runs as its post-condition, or read memory that the optimizer can update. See the [methods documentation](docs/methods.md) for details.

## AI Workspaces

The `ai_functions.experimental.workspace` module keeps an agent's files (skills, scripts, always-on instructions) in a git repo of their own, a *workspace*, that you use in your projects and that improves from your sessions. Each fix is a commit on your own branch that you review before it is made:

```bash
ai-workspace add ~/release-agent    # use a workspace repo in this project, as a git worktree on your branch
claude                              # work as usual; each session is recorded on your machine
ai-workspace update improve         # an agent goes back over your sessions and fixes the workspace's files
ai-workspace log                    # your branch's commits, and what made each
ai-workspace undo                   # revert the last one, with a new commit
```

`update` runs an *update module* on a scratch copy of the workspace, shows the diff, and commits it only if you say yes. `improve` is built in, and a module of your own is an async function over the sessions' traces, which can be an AI Function. Sharing a fix is a `git push` and a code review. See the [workspace documentation](docs/workspace.md) for a walkthrough with `examples/workspace/release-agent`.

## Learned Decision Models for LLM Calls

Many LLM calls answer a closed question, such as which team a ticket goes to or which tool an agent calls next, and the answer is often one of a few that the LLM gives again and again. The `ai_functions.experimental.jit` module, JIT (just-in-time), records those answers as your program runs, trains a small *decision model* on them, and lets it answer in the LLM's place once it has shown that it decides as the LLM would. Everything the decision model isn't sure about still goes to the LLM. Wrap an AI function whose return type is a closed question with `jit.function`, and each run of your program in `jit.run`:

```python
from typing import Literal

from ai_functions import ai_function
from ai_functions.experimental import jit


@ai_function
def route(ticket: str) -> Literal["billing", "technical", "sales"]:
    """Which team handles this ticket? {ticket}"""


route = jit.function(route)  # a decision point, which learns from the LLM's answers


async def handle(ticket):
    with jit.run("my_project/jit", task=ticket.id):  # one run of your program
        return await route(ticket.text)
```

*Gates* make an agent's model calls decision points too, each a closed question such as "what does the agent do next?". `jit optimize` has a coding agent place the gates from the recorded runs, and `JITModel`, which wraps the agent's model, lets each gate's decision model answer the agent's calls. A runner beside your program, `python -m ai_functions.experimental.jit run`, trains each decision model, checks it on labels set aside from training, and serves it. Each option starts answering only once its picks agree with the LLM's. See the [JIT documentation](docs/jit.md) for a quick start and every setting, and the [τ-bench example](examples/jit/tau_bench/README.md) for an agent whose steps JIT learns.

## Security

Code execution is off by default. The `"local"` mode validates generated code with AST checks, restricts imports to the allowlist you pass in, and applies timeouts. But it is not a sandbox: it cannot stop resource exhaustion (an infinite loop, runaway memory allocation) and offers no process-level isolation. For production, run AI Functions inside a container or other isolated environment, which adds the process isolation and resource limits that `"local"` mode cannot provide. For untrusted input, use `"disabled"` mode.

## Examples

The [examples guide](examples/README.md) provides a summary of available examples with instructions. In general, configure credentials for a supported model provider (see [Getting Started](#getting-started)), then:

```bash
# Clone the repository
git clone https://github.com/strands-labs/ai-functions.git
cd ai-functions/examples

# Optional: enable rich tool visualization in the terminal
export STRANDS_TOOL_CONSOLE_MODE="enabled"

# Run an example using uv (recommended)
uv run getting_started/one_shot.py
```

The examples use `BedrockModel`s by default. Edit [models.py](examples/example_helpers/models.py) to change the model configuration or use a different model or provider.

## Tutorial

For a full walkthrough of AI Functions, stateful threads, teams, distributed operation, custom spawnables, observability, memory, and optimization, see the [tutorial](docs/tutorial.md).

For certified agents and tool calls, and for compiling verified workflows and functions, see [Verified AI Functions](docs/verified.md). For cost-aware model routing and learning, see [Economics](docs/economics.md). For decision models that learn to answer an LLM's routine calls, see [JIT](docs/jit.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
