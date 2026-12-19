# AI Workspaces

An agent's behavior depends on files: its skills, scripts, docs and always-on instructions. The
`ai_functions.experimental.workspace` module keeps those files in a git repo of their own, a
**workspace**, used in your projects. You work as usual; afterwards an agent goes back over your
sessions and proposes fixes to the workspace, which you review like any commit.

This enables:

- **Learning across sessions.** A correction you make once becomes a change to the workspace's
  files, instead of something you repeat in the next conversation.
- **Changes you can review and undo.** Every change is a commit on your own branch: you see the
  diff before it is made, and `ai-workspace undo` reverts it with a new commit.
- **Sharing through code review.** Git does the transport. What an agent learns in a session
  reaches anyone else only as a commit a person reviewed.
- **Your own update strategies.** An update module is a Python function that reads the sessions'
  traces and edits a scratch copy of the workspace; it can be an AI Function.
- **Other agent programs.** A harness says how a workspace is loaded into an agent's program and
  how its sessions are observed. Claude Code's is built in.

The module provides the `ai-workspace` command and a small Python API for writing update modules
and harnesses. It needs git, and runs on macOS and Linux.

Note: the module is experimental, and its API may change in future releases.

## Contents

- [The idea](#the-idea)
- [Install](#install)
- [Try it with the example workspace](#try-it-with-the-example-workspace)
- [Start your own workspace](#start-your-own-workspace)
- [Concepts](#concepts)
- [What a workspace looks like](#what-a-workspace-looks-like)
- [Where things live](#where-things-live)
- [Writing an update module](#writing-an-update-module)
- [Writing a harness](#writing-a-harness)
- [What it changes on your machine](#what-it-changes-on-your-machine)

## The idea

1. **`ai-workspace add <repo>`** in a project makes the workspace's files available to the agent
   there, as a git worktree on your own branch.
2. **You work as usual** (`claude`). When the agent gets something wrong, correct it and go on.
   Each session is recorded, on your machine.
3. **Afterwards, `ai-workspace update improve`:** an agent goes back over your sessions, finds
   what went wrong because of the workspace's files, and fixes them on a scratch copy. You see the
   diff and say yes; it is a commit on your branch.
4. **To share a fix, push your branch** and open a code review in the workspace's repo. Its owners
   decide, as for any code.
5. **To get others' fixes, pull** in the worktree.

You can also fix a file during a session: ask the agent to, and the session's changes are
committed on your branch when it ends. Git does the transport; AI Workspaces observes sessions,
keeps the bookkeeping, and runs the update modules. What an agent learns in a session reaches anyone
else only as a commit a person reviewed.

## Install

You need Python 3.12 or later, git, and [Claude Code](https://docs.claude.com/en/docs/claude-code)
(the one harness in this version). The command comes with AI Functions:

```sh
uv tool install strands-ai-functions    # or: pipx install strands-ai-functions
ai-workspace --help
```

Install it as a tool like this rather than only in a virtual environment: the hooks `add` writes
run `ai-workspace` by its full path, and must find it whatever Claude Code's PATH is. If you move or
reinstall it elsewhere, run `ai-workspace add` again in each project.

## Try it with the example workspace

`examples/workspace/release-agent/` is a small workspace: a Claude Code plugin with one skill
(`skills/release/SKILL.md`), always-on instructions (`INSTRUCTIONS.md`), a script people run too
(`scripts/release.sh`, so `ai-workspace.yaml` freezes it) and the built-in `improve` module.

**1. Make it a repo of its own.** A workspace is any git repo with a commit; here, a local one,
from a checkout of this repository:

```sh
cp -r examples/workspace/release-agent ~/release-agent
cd ~/release-agent
git init -q -b main && git add -A && git commit -qm "the release agent"
```

**2. Add it to a project** (any git repo of yours):

```sh
cd ~/my-project
ai-workspace add ~/release-agent
```

`add` makes a worktree of the workspace at `.ai-workspace/imports/release-agent/`, on the branch
`<you>/my-project`, and commits there the plugin's `.claude-plugin/marketplace.json` (the example
has none). It then shows what it will write in the project and writes it only if you say yes:

- `.gitignore`: `.ai-workspace/imports/`;
- `CLAUDE.md`: `@.ai-workspace/imports/release-agent/INSTRUCTIONS.md`;
- `.claude/settings.json` (commit it with your code): the workspace's repo as a marketplace, so a
  teammate without the tool gets the plugin read-only;
- `.ai-workspace/imports/.claude-plugin/marketplace.json` (in the ignored folder): the project's
  own marketplace, named for it, listing your worktree's plugin;
- `.claude/settings.local.json` (not shared): that marketplace, its plugin enabled from there and
  turned off from the repo's, and the hooks that observe your sessions.

Each project loads its own worktree, whatever else is installed: another project's import of the
same workspace, or a copy installed from the repo with `/plugin`. (Claude Code keeps one marketplace
per name on a machine, so the project's has a name of its own.) A project loads one plugin of a
name, so `add` refuses a second workspace whose plugin has the name of one there already.

It never commits, stages or pushes in the project. Run it again any time to repair what's missing.

**3. Work as usual.**

```sh
claude
```

The first time, Claude Code asks whether you trust the folder (it configures a plugin and hooks):
say yes. Only then does it load the workspace's plugin and run the hooks, in this session and every
later one, `claude -p` included. The session starts with `ai-workspace: observing; release-agent <version> on <you>/my-project`.
Ask for something the skill covers ("cut release 1.2.0"). When it gets a step wrong, correct it
("no: push the tag too") and go on; the session is recorded on your machine.

**4. Let an agent go back over it.** After a session or a few:

```sh
ai-workspace update improve
```

`improve` runs your own agent (`claude -p` by default) on a scratch copy of the workspace, with the
sessions it hasn't read yet as files to search. It fixes what went wrong because of the files
(`skills/release/SKILL.md` says to push the tag), leaves the rest, and says what it changed and why.
You see the diff and say yes: one commit on your branch, `improve: update release skill`. Say no
and nothing changes; those sessions stay unread for the next run. `-p` gives it a goal
(`-p "make the release skill check the changelog"`).

**Or fix it during the session:** ask the agent to edit `skills/release/SKILL.md` (in its default
mode, Claude Code asks before each edit); after `/reload-plugins` the fix is live. When the session
ends, the changed files are one commit on your branch, titled from them (`update release skill`). An
edit to `scripts/release.sh` is left uncommitted, since it is frozen, and named at the next session
start. While a session runs, the workspace's files are its: edit them by hand between sessions, and
commit those edits yourself.

**5. See what happened, and undo it if you like.**

```sh
ai-workspace status      # version, branch, uncommitted, unpushed, new upstream
ai-workspace log         # your branch's commits, and what made each (a session, add, undo, a module, you)
ai-workspace undo        # revert your branch's last commit, with a new commit
```

**6. Review it, share it, and get others' fixes,** with git in the worktree (`status` prints these
commands with the right path):

```sh
cd .ai-workspace/imports/release-agent
git diff origin/main...              # what your branch changes: look before you push
git push origin HEAD                 # then open a code review from your branch
git pull origin main                 # others' reviewed fixes
```

Look before you push: what a session changes is committed without asking when it ends, and a
pushed branch is visible to everyone who can read the repo.

**7. More update modules.** Another `improve` with its own standing instructions is one line of
`ai-workspace.yaml`: `tidy: {uses: improve, config: {goal: "merge duplicate skills"}}`, run as
`ai-workspace update tidy`. An update module of your own is any installed Python package's
`UpdateModule`, named there with an `entrypoint` (see [Writing an update module](#writing-an-update-module)).

With several workspaces in one project, `-w NAME` picks one (`status -w`, `log -w`, `undo -w`,
`update -w`); in a worktree's folder it defaults to that one.

## Start your own workspace

```sh
ai-workspace new ~/my-skills      # an empty workspace: the harness's starting files, as a first commit
cd ~/my-project && ai-workspace add ~/my-skills
```

A workspace can stay a local folder: `add` takes anything `git clone` can reach, and you only need a
server to share it with others. It starts empty: after a few sessions, `ai-workspace update improve
-p "add skills for what we keep doing"`, or ask the agent during one ("remember how we deploy; put
it in my-skills"). `new` refuses a folder that has files, or one inside another git
repo (a workspace is a repo of its own).

## Concepts

| Concept | What it is |
|---|---|
| **Workspace** | an agent's files (skills, instructions, scripts) in a git repo of their own: on a server, or just a folder on your machine |
| **Import** | one workspace used in one project: a git worktree of it at `.ai-workspace/imports/<name>/`, on your own branch |
| **Harness** | the agent's program (Claude Code by default): how an import is loaded into it, and how its sessions are observed; chosen per import, on your machine |
| **Session** | you working with the harness; it is recorded as traces, and what it changes in the import's files is committed on your branch when it ends |
| **Trace** | the record of one turn of a session, kept on your machine |
| **Update module** | code that changes the import's files from many sessions' traces (`ai-workspace update`) |

In one sentence: a **workspace** is imported into a project; you work in **sessions** of a
**harness**; **update modules** read their **traces** and change the import's files; those changes
are commits on your branch, shared by git.

## What a workspace looks like

A workspace is any git repo with at least one commit: on a server, or just a folder on your
machine. It holds the agent's files, in the format of the agent's program (the harness), and one
optional file of its own:

```
my-workspace/                  a git repo of its own
  ai-workspace.yaml            optional: its harness, its frozen files, its update modules
  ...                          the agent's files, in the harness's format: skills, always-on
                               instructions, scripts, docs, whatever the skills point to
```

What the agent's files mean is the harness's business. The core never reads them: it tracks which
of them changed, and commits those changes. The one file the core reads is `ai-workspace.yaml`,
which people edit and sessions and update modules never do:

```yaml
harness: claude-code                  # the agent program whose format these files are in (or a list)
frozen: [scripts/release.sh]          # paths sessions and update modules never change
updates:                              # update modules, each with its own settings
  improve: {}                         # the built-in one
  tidy: {uses: improve, config: {goal: "merge duplicate skills"}}        # another instance of it
  lessons: {entrypoint: "my_package.lessons:LESSONS", config: {}}        # one of your own
```

- **`harness`** names the harness the files are for; `add` sets that one up (the first, if it
  lists several), and Claude Code's when the file says none.
- **`frozen`** lists paths (a trailing `/` for a folder, globs allowed). `ai-workspace.yaml` itself
  and the harness's own files are always frozen. Everything else may be changed by sessions and
  update modules, so freeze any file that people or CI run.
- **`updates`** maps each update module's name to its settings: an `entrypoint`
  (`package.module:NAME`) for one of your own, or `uses` for another instance of a built-in one,
  and its `config`.

Each harness adds its own layout on top. With Claude Code, the one harness in this version, the
workspace repo is a Claude Code plugin:

```
my-workspace/
  ai-workspace.yaml
  .claude-plugin/plugin.json        name, version, description (required: `add` reads the name)
  .claude-plugin/marketplace.json   lists the plugin itself; `add` writes it if missing
  skills/<name>/SKILL.md            on-demand procedures and knowledge
  commands/, agents/, hooks/        as Claude Code plugins have them
  scripts/, docs/                   anything the skills point to
  INSTRUCTIONS.md                   always-on instructions, loaded into every session
```

Its own files, always frozen, are the `.claude-plugin/` and `hooks/` folders.
`ai-workspace new <folder>` makes a repo with the harness's starting files and an
`ai-workspace.yaml`, as its first commit.

## Where things live

A workspace is in three places: its repo, each project that uses it, and your machine's state
folder.

**The workspace repo** holds the files and their history, and is the only thing shared. Others
see a change only when you push your branch and it is reviewed there.

**In a project**, an import is a git worktree of the workspace, on a branch of your own
(`<user>/<project>` by default):

```
my-project/
  .ai-workspace/imports/<name>/     a worktree of the workspace repo (git-ignored by the project)
  ...                               plus what the harness needs to load it, written by `add`
```

A project may import several workspaces, each under its own name. The files the agent loads, and
the ones a session or an update module edits, are the ones in this worktree. What the harness
adds beside it is listed in [What it changes on your machine](#what-it-changes-on-your-machine).

**On your machine**, everything else is under one state folder, and none of it is ever in a repo:

```
~/.local/state/ai-workspace/        ($XDG_STATE_HOME/ai-workspace/ when that is set)
  repos/<name>-<hash>/              one bare clone per workspace repo, shared by every project
  worktrees/<worktree-id>/          one per import:
    branch, folder, harnesses         its own branch, its folder, the harnesses set up for it
    sessions/<session>/               one per session: its start, its traces (a turn per line), its end
    commits.jsonl                     what made each commit: which session, module or command
    left.json                         what sessions left uncommitted, and why
    modules/<name>/                   each update module's own state, kept between runs
```

The clone holds the commits and a worktree only the files, so deleting an import's folder loses
only its uncommitted edits: `ai-workspace add` again recreates it on the same branch.

| What | Where | How it reaches others |
|---|---|---|
| The agent's files and `ai-workspace.yaml` | the workspace repo; your copy is the import's worktree | `git push` from the worktree, then a code review |
| What loads the import into the agent's program | the project, in the files `add` showed | the shared ones, when you commit them with your code |
| Sessions, traces, update modules' state | the state folder on your machine | only through the agent that `update improve` runs, which reads your sessions |

## Writing an update module

An update module improves a workspace from many sessions: it reads their traces and changes files.
It is an async function from a scratch copy of the workspace to the copy to keep, wrapped in an
`UpdateModule`. This one is an AI Function that turns the person's corrections into a lessons file:

```python
# my_package/lessons.py
from ai_functions import ai_function
from ai_functions.experimental.workspace import UpdateContext, UpdateModule, WorkspaceCopy


@ai_function
def lessons(sessions: str, current: str) -> str:
    """Below are an agent's recent sessions: each prompt, and the agent's answer.

    {sessions}

    Rewrite this lessons file so the agent doesn't repeat what it was corrected on. Keep it short,
    one lesson per line, and keep the lessons that still hold:

    {current}
    """


async def learn(copy: WorkspaceCopy, context: UpdateContext) -> WorkspaceCopy:
    traces = context.traces(limit=50)  # newest first
    if not traces:
        return copy  # returned unchanged, there is no update
    file = copy.root / "skills/lessons/SKILL.md"
    sessions = "\n\n".join(f"> {trace.task}\n{trace.result or ''}" for trace in reversed(traces))
    text = await lessons(sessions=sessions, current=file.read_text() if file.exists() else "")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text.rstrip() + "\n")
    context.note(f"read {len(traces)} turns")  # shown with the diff
    return copy


LESSONS = UpdateModule(name="lessons", version="1", strategy=learn)
```

Name it in the workspace's `ai-workspace.yaml`, and run it like the built-in one:

```yaml
updates:
  lessons: {entrypoint: "my_package.lessons:LESSONS"}
```

```sh
ai-workspace update lessons
```

`update` runs the module on a scratch copy of the worktree's files, in a temporary folder with no
`.git`. It refuses a run that changed a frozen file or one with uncommitted edits, then shows the
diff and the module's notes, and commits only if you say yes. The context gives the module:

| Member | What it is |
|---|---|
| `traces(limit=, session=)` | the worktree's traces, newest first; each `Trace` has the turn's `task`, `result`, `events` (model and tool calls, workspace files changed), `cost` and `status` |
| `goal` | what the person asked for with `-p TEXT`, if anything |
| `config` | the module's `config` in `ai-workspace.yaml`, with this run's options over it |
| `frozen` | the paths it must not change |
| `state` | a folder of its own, kept between runs when the run's changes are committed or it made none |
| `note(text)` | say something to the person, shown with the diff |

A module is responsible for its own checks, held-out data included.

## Writing a harness

A harness is the agent's program: it says how a workspace is loaded in a project, reports each
session's start, turns and end, and says whether a session is running in a worktree. It is an
object with the `Harness` protocol's members, in an installed package that registers it under the
`ai_functions.experimental.workspace.harnesses` entry point group:

```toml
[project.entry-points."ai_functions.experimental.workspace.harnesses"]
my-harness = "my_package.harness:HARNESS"
```

`ai-workspace add --harness my-harness <repo>` then finds it by that name. Its `setup` returns the
changes the project needs as `ProjectFile`s (`AddLines`, `MergeJson`, `CreateFile`), which `add`
shows and writes only after you say yes. From its own program or hooks, the harness reports what
happens with `start_session`, `record_turn` (one `Trace` per turn) and `end_session`. The `Harness`
protocol in `ai_functions.experimental.workspace.harness` documents each member.

## What it changes on your machine

Only these, and nothing in your Claude Code or git configuration:

- **In each project you `add` to:** `.gitignore`, a line in `CLAUDE.md`, `.claude/settings.json`,
  `.claude/settings.local.json` (the plugin and the hooks) and the project's marketplace in
  `.ai-workspace/imports/.claude-plugin/`. Other projects are untouched: their
  sessions aren't observed or changed.
- **`~/.local/state/ai-workspace/`:** the clones, each import's state and its sessions' traces.
- **The command** `ai-workspace`, where you installed it.

Claude Code itself, when it opens such a project, records the project's marketplace (and the
repo's) in `~/.claude/plugins/` (they then show in `/plugin` everywhere, enabled only in that project) and adds
`**/.claude/settings.local.json` to your global git ignore, as it does for any project with that file.
