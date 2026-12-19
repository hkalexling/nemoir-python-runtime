# NemoIR Runtime

Python runtime core for [NemoIR](https://github.com/hkalexling/nemoir) — an LLVM-inspired compiler stack for agentic workflows.

Executes compiled agent workflows as structured state machines with tool orchestration, policy enforcement, model-backed stage execution (via [LiteLLM](https://github.com/BerriAI/litellm)), and live event streaming.

## Features

- **Workflow runtime** — state-machine execution with stage ordering, read/write resolution, transition selection, and run limits.
- **Tool framework** — capability-based tool registration, catalog-driven parameter validation, and policy-gated invocation (`fs.read`, `fs.write`, `user.confirm`, `os.shell`, `user.elicit`).
- **Policy engine** — deny and before-policies with expression evaluation: `and`/`or` boolean combinators, `eq`/`starts_with`/`contains` predicates over bound trigger arguments, path containment and equality guards.
- **Model integration** — `ModelStageExecutor` with LiteLLM adapter, structured output enforcement, tool-call loop, `ModelRouter` for per-stage model routing, and optional streaming via `ModelStreamingAdapter`.
- **Deterministic stages** — `exec:` workflow stages run a fixed capability with bound args via `DeterministicStageExecutor`, with no model call. Tool selection happens at runtime construction (fail-fast on no-match/ambiguous). `Tool.output_schema` / `@tool(returns=…)` declare tool return shapes so the runtime can match tools to stage outputs.
- **Live event streaming** — `WorkflowRuntime.stream()` / generated `Agent.stream()` async iterator emitting `WorkflowEvent` values (run lifecycle, model deltas, tool calls, policy decisions) for UIs, debugging, and observability.
- **Compiler backend target** — generated workflow-specific Python packages consume this runtime; see the [Python target guide](https://github.com/hkalexling/nemoir/blob/master/docs/targets/python.md) in the public compiler repo.

## Install

Use Python 3.11 or later in an active virtual environment. For this
checkout, install from the repository root.

```bash
python -m pip install .
python -c 'from importlib.metadata import version; print(version("nemoir-runtime"))'
```

For a published version use `python -m pip install nemoir-runtime`.
Compiler 0.1.11 generates packages requiring runtime 0.17.0 or later.
If the registry is behind, install this checkout or a matching wheel first.

## Compiler references

NemoIR is a compiler stack for agent workflows. Canonical workflow language, IR semantics, and compiler-target behavior live in the public compiler repo:

- [Compiler repo](https://github.com/hkalexling/nemoir)
- [DSL and IR spec](https://github.com/hkalexling/nemoir/blob/master/docs/dsl-and-ir.md)
- [Python target guide](https://github.com/hkalexling/nemoir/blob/master/docs/targets/python.md)

## Quick start

Save this script and run it with Python 3.11 or later. The local adapter
requests one read against an in-memory example and returns a typed summary.
It needs no model service or API key. Generated packages normally supply the
manifest and create the executor for you.

```python
import asyncio
from pathlib import Path

from nemoir_runtime import (
    InputSpec, ModelResponse, ModelStageExecutor, ModelToolCall, StageSpec,
    ToolContext, ToolRegistry, WorkflowManifest, WorkflowRuntime, WriteSpec, tool,
)


@tool(capability="fs.read", description="Read the sample document")
async def read_file(*, path: Path, ctx: ToolContext) -> str:
    return {"example.txt": "Hello from NemoIR"}[path.name]


class LocalModel:
    def __init__(self):
        self.requested = False

    async def complete(self, request):
        if not self.requested:
            self.requested = True
            call = ModelToolCall(id="1", name="read_file", arguments={"path": "example.txt"})
            return ModelResponse(tool_calls=(call,))
        assert "Hello from NemoIR" in str(request.messages)
        return ModelResponse(content='{"summary": "A greeting from NemoIR"}')


async def main():
    tools = ToolRegistry([read_file])
    manifest = WorkflowManifest(
        workflow_id="Example", entry_stage_id="Analyze",
        exit_stage_ids=frozenset({"Analyze"}),
        inputs=(InputSpec(name="task", type="string"),),
        capabilities=frozenset({"fs.read"}), policies=(),
        stages=(StageSpec(
            id="Analyze", prompt="Summarize example.txt", reads=(),
            writes=(WriteSpec(name="summary", type="string", optional=False),),
            requires=frozenset({"fs.read"}), transitions=(),
        ),),
    )
    executor = ModelStageExecutor(model=LocalModel(), tools=tools)
    runtime = WorkflowRuntime(manifest=manifest, tools=tools, stage_executor=executor)
    result = await runtime.run({"task": "Summarize example.txt"})
    print(result.output["summary"])


asyncio.run(main())
```

## Execution contracts

The Python runtime supports compiler-generated workflows with execution
contracts. A generated agent accepts trusted host configuration for subject
roots and the effect workspace, plus an optional per-run contract trace factory.
The runtime mediates declared effects, snapshot verification and publication;
workflow values do not supply the trusted host mappings. A successful run's
`commit_result` reports whether it exited or admitted a commit. Denials and
errors raise with the corresponding terminal record attached. See the
[Python target guide](https://github.com/hkalexling/nemoir/blob/master/docs/targets/python.md)
for the generated interface.

A contract decision ledger is distinct from a NemoTrace archive. Its records
are bound to a run and contract-bearing IR hash; redaction and hashes do not
make identifiers or digests automatically safe to share. Review both artifacts
before disclosure.

## Policy engine

Deny policies use expression evaluation to gate capability calls.  Supported
predicates: ``eq`` (exact match), ``starts_with`` (prefix), ``contains``
(substring or path containment).  Boolean ``and``/``or`` combinators
short-circuit at runtime.  ``in [...]`` is DSL sugar that lowers to ``or``
of ``eq`` calls.

```python
from nemoir_runtime import PolicySpec, ExprSpec, TriggerSpec, RefSpec

# deny os.shell(command) if not (
#   command.eq("python run.py")
#   or command.starts_with("git commit -m ")
# )
shell_allowlist = PolicySpec(
    id="shell-allowlist",
    kind="deny",
    trigger=TriggerSpec(capability="os.shell", bind={"command": "command"}),
    condition=ExprSpec(
        kind="not",
        expr=ExprSpec(
            kind="or",
            exprs=(
                ExprSpec(
                    kind="method_call",
                    receiver=ExprSpec(kind="ref", ref=RefSpec(kind="bound", name="command")),
                    method="eq",
                    args=(ExprSpec(kind="literal", type="string", value="python run.py"),),
                ),
                ExprSpec(
                    kind="method_call",
                    receiver=ExprSpec(kind="ref", ref=RefSpec(kind="bound", name="command")),
                    method="starts_with",
                    args=(ExprSpec(kind="literal", type="string", value="git commit -m "),),
                ),
            ),
        ),
    ),
)

# deny fs.write(path) if not path.eq(candidate_path)
write_allowlist = PolicySpec(
    id="write-allowlist",
    kind="deny",
    trigger=TriggerSpec(capability="fs.write", bind={"path": "path"}),
    condition=ExprSpec(
        kind="not",
        expr=ExprSpec(
            kind="method_call",
            receiver=ExprSpec(kind="ref", ref=RefSpec(kind="bound", name="path")),
            method="eq",
            args=(ExprSpec(kind="ref", ref=RefSpec(kind="input", name="candidate_path")),),
        ),
    ),
)
```

## Official tools

`nemoir-runtime` ships with official, importable `Tool` implementations for every
capability in the catalog.  Import exactly the tools you need:

```python
from nemoir_runtime import ToolRegistry
from nemoir_runtime.official_tools import (
    ask_user,
    confirm_user,
    edit_file,
    read_file,
    run_shell,
    write_file,
)

tools = ToolRegistry([read_file, write_file, edit_file, run_shell, ask_user, confirm_user])
```

Pick a subset if you don't need every capability:

```python
tools = ToolRegistry([read_file, edit_file, run_shell])
```

### Policy boundary

Official tools validate inputs and perform the operation.  They do **not** enforce
workflow policy — path containment, write confirmation, shell allowlists, and
similar authorization remain owned by NemoIR policies.

The `user.elicit` and `user.confirm` tools use the console and will raise on
non-interactive environments.  Provide your own tool implementations for such
deployments.

### Linux shell confinement

Official `run_shell` and `run_check` use bubblewrap by default. A live workflow
that can reach `os.shell` and registers either official handler checks availability
before stages start. It needs Linux with unprivileged user namespaces and
pidfds; bubblewrap with `--info-fd`, `--disable-userns`, and `--as-pid-1`; and
system `/usr/bin/python3` with its standard library (including `ctypes` and
`os.posix_spawn` with synchronous exec errors, as on modern glibc). A runtime
virtual environment alone is not sufficient. The installed interpreters,
stdlib, and native libraries in the read-only system base must be trusted
and immutable to the payload's host uid.

The gate starts in `/` with a fixed environment, authorizes an exact byte
frame, and returns the executed payload's signed wait status. The payload
receives its own cwd and environment only after authorization and does not
inherit the gate's control socket. A configured bubblewrap must not be
writable by the runtime user or have multiple links. Mediated setup failure
raises rather than returning a shell exit code. Trusted custom
handlers may use `ToolContext.launcher`; subprocesses they start themselves
are not confined. This is a direct filesystem-write and process-lifetime
boundary, not a general host sandbox.

Host code can set `WorkflowRuntime(..., confinement=ConfinementConfig(mode="off"))`
(import `ConfinementConfig` from `nemoir_runtime`). Generated hosts can set
`NEMOIR_SHELL_CONFINEMENT=off` before constructing the runtime; explicit
configuration takes precedence. Opting out restores legacy **unconfined**
process execution for the official shell handlers in that runtime. Trusted adapters
using `ToolContext.launcher.run_trusted(...)` still execute the program directly
in this mode, including when they supply extra environment variables. A missing
program raises `RuntimeError` (`failed to spawn process`) rather than
returning exit status 127. The run records opt-out in its archive, or warns
once on stderr if no archive is recorded. Workflow inputs and run options
cannot select this mode. Taped replay does not start processes or require
bubblewrap.

#### Host configuration and launcher API

`ConfinementConfig` takes these trusted host settings:

| Keyword | Default | Meaning |
| --- | --- | --- |
| `mode` | `"on"` | Mediate shell launches; `"off"` opts out. |
| `bwrap_path` | `None` | Absolute path to a trusted executable; otherwise try `/usr/bin/bwrap` and `/bin/bwrap`. |
| `state_dir` | `None` | Private placeholder journal directory. Defaults to `$XDG_STATE_HOME/nemoir` or `~/.local/state/nemoir`; keep it outside mounted trees. |
| `writable_roots` | `()` | Extra writable host directories. A snapshot verifier instead gets only its session as a writable grant. |
| `ro_paths` | `()` | Extra host paths to mount read-only, subject to overlap checks. |
| `env_allowlist` | `()` | Copy present, permitted host variables into the payload environment. Then set `PWD` to the payload cwd and apply any trusted `run_trusted` environment overrides. |
| `share_net` | `False` | Set to `True` to share the host network namespace instead of unsharing it. |

Without explicit configuration, `NEMOIR_SHELL_RO_PATHS` uses the OS path
separator and `NEMOIR_SHELL_ENV_ALLOW` uses comma-separated variable names.
Runtime grants come from host-configured roots (including the effect workspace
when configured), or the process cwd without a host root configuration.
Preserved subjects use read-only mounts over the literal prefixes of includes,
even when exclusions make the actual nm1 selection smaller. By contrast, calling
`run_shell.handler` directly without a launcher uses standalone confinement:
for an ordinary call, the absolute path of `ctx.inputs["cwd"]` (or the process
cwd if omitted) is itself the writable grant, not a selection within a runtime
plan. A direct caller must trust that value. Verifier contexts prefer their
provided verifier root and otherwise ignore the `cwd` input.

A trusted shell adapter can use these methods on `ToolContext.launcher` during
its call:

```python
def run(
    command: str, *, cwd: Path, deadline: float,
) -> Coroutine[object, object, LaunchResult]: ...
def run_trusted(
    argv: Sequence[str], *, cwd: Path, deadline: float,
    ro_binds: Sequence[Path] = (), env: Mapping[str, str] | None = None,
) -> Coroutine[object, object, LaunchResult]: ...
```

Both methods register the submission immediately and return a coroutine you can
`await` directly or schedule with `asyncio.create_task`. `run` runs shell text.
`run_trusted` executes fixed host-supplied argv without a shell; never derive
`argv`, `ro_binds`, or `env` from model-chosen values. Its extra binds are
read-only in confined mode, and `env` is applied to the payload, not the gate.
`deadline` is absolute time in seconds on the running asyncio loop's clock
(for example, `asyncio.get_running_loop().time() + 30`). In confined mode it
covers waiting for the launch lock, setup and execution. Expiry before
authorization raises a denial unless cancellation interrupts the launch; after
authorization the launcher can return a result with `timed_out=True`. Teardown
still joins its witnesses and may outlast the deadline.

On a cache miss, availability is checked before a confined payload can launch:
with no host grants, a real gate must run a shell successfully and a second gate
must report the exact `ENOENT` exec error for a missing executable. Official
runtime handlers use the same check at run start; custom adapters and standalone
calls check lazily on launch. Only successful checks are cached, keyed by the
bubblewrap and interpreter identities and the network profile.

All three errors below are exported from `nemoir_runtime` and carry diagnostic
`NIR-EC040`:

| Error | Phase |
| --- | --- |
| `ConfinementError` (`NemoIRRuntimeError`) | Common base; also raised for unsafe journal or teardown state, invalid payload status, or use of a revoked launcher. |
| `ConfinementUnavailableError` (`ConfinementError`) | Availability checks, including official run-start preflight, cannot establish the required Linux, bubblewrap or gate support. |
| `ConfinementDeniedError` (`ConfinementError`) | A launch is refused during validation or setup (including an unavailable probe discovered at launch), or the authorized program fails to execute. |

A tool call cannot complete if either launcher entry point was invoked during
its shell dispatch and that submission did not deliver a `LaunchResult`. This
includes use of a launcher saved from a previous call, cancellation before a
scheduled coroutine starts, and returning before a scheduled launch runs. A
later successful submission does not clear an incomplete one. On normal handler
return, dispatch raises the recorded denial, if any, or a `ConfinementError`;
cancellation that propagates from the handler remains cancellation. This rule
also applies to unconfined launcher calls in opt-out mode.

Handlers and adapters are trusted host code. Invoking a launcher only after the
shell dispatch has ended, or from another thread or event loop, is outside this
accounting. A saved launcher remains revoked after its dispatch ends.

#### Trace labels and archive markers

| Event | Legal `metadata.confinement` labels |
| --- | --- |
| `run_started` (run policy) | `bwrap`, `bwrap-shared-net`, `off` |
| `tool_call_completed`, `tool_call_failed` for `os.shell` (observed mode) | `bwrap`, `host-handler`, `denied`, `unconfined` |
| Other events | Field not allowed |

On a shell call, `bwrap` means the launcher authorized a payload; `host-handler`
means it observed no payload authorization or refusal; `denied` records a
refusal; `unconfined` records host opt-out. On interruption the observed label
is best effort: `denied` if a denial was recorded by the time the call fails,
otherwise what had been observed up to then. These labels are not attestation
or proof that a handler used no other subprocesses. Older readers that
enforce a closed metadata key list may reject labeled archives. The current Web
runtime verifies these archives, but its publication scanner refuses to
republish them until its allowlist is updated.

A confined live run can still write its final archive to an exposed tree, but
if the sibling `.partial` marker would be in a declared exposed tree, the runtime
suppresses that marker so no live recorder marker is exposed there. Recorder
marker controls (`partial_marker_path`, `disable_partial_marker`),
`SnapshotStore.scratch_root`, mount and journal internals, and the runtime's
`_taped_replay` flag are internal integration details, not host API.
`_taped_replay` is used with taped handlers, not as a way to run live handlers.

## Reasoning channel

`WorkflowEventChannel` includes a dedicated `"reasoning"` value for **raw
provider chain-of-thought** (DeepSeek `delta.reasoning_content`, Qwen, etc.).
It is distinct from `"reasoning_summary"`, which is reserved for future
curated public summaries (Anthropic thinking, OpenAI o-series).

Reasoning forwarding is **opt-in** (default off) to preserve the default
posture of not exposing hidden/private chain-of-thought.  Enable it via
`ModelSpec.reasoning` or a model config mapping:

```python
agent = Agent(
    model={"name": "openai/deepseek-v4-flash", "reasoning": "raw"},
    tools=tools,
)

async for event in agent.stream(inputs):
    if event.kind == "model_delta" and event.channel == "reasoning":
        print(f"[reasoning] {event.text}", end="", flush=True)
    elif event.kind == "model_delta" and event.channel == "assistant":
        print(event.text, end="", flush=True)
```

Or per-run via `RunOptions(reasoning="raw")`.

Reasoning text is **never merged into the final structured-output content**;
stage output validation is unaffected.

## Trace verification

The runtime writes **NemoTrace** archives (`*.nemotrace`): one redacted,
portable execution record per run, optionally with an encrypted replay vault.
Install the vault crypto extra for unlock/replay: `pip install
"nemoir-runtime[trace]"`.

The artifact format, capture profiles, verification and replay levels, and
publication gates are documented in the public compiler docs:
[Trace artifacts](https://github.com/hkalexling/nemoir/blob/master/docs/trace.md).

The bundled `nemotrace` CLI verifies an archive and reports its levels —
integrity, structural, semantic, and replayability — reusing the same library
reports as the viewer:

```bash
nemotrace verify run.nemotrace                          # public levels only
nemotrace verify run.nemotrace --unlock env:VAULT_PW    # + semantic evidence
nemotrace verify run.nemotrace --replay file:./pw.txt   # + taped replay
```

`--unlock` and `--replay` are mutually exclusive and take a passphrase source:
`env:VAR`, `file:PATH`, or `prompt`. Output is a stable `key: value` report on
stdout; the exit code is `0` when the requested level passed, `1` when it
failed, and `2` for usage errors. Passphrase values, vault plaintext, and
stack traces are never printed. `python -m nemoir_runtime verify …` is
equivalent when the console script is not on `PATH`.

Taped replay re-executes the recorded state machine with recorded model/tool
fixtures only — no provider calls, no real tool effects. It is deterministic
playback of captured evidence, not a live rerun.

### Publishing a trace (`publication-v1`)

An `audit` archive is safe-by-default local capture, not automatically safe to
post. Publication is a separate, reviewed transform that produces one stricter,
vault-free `publication` artifact:

```bash
# 1. project for review (writes a disclosure report; publishes nothing)
nemotrace scan-publication runs/<id>/run.nemotrace

# 2. bind your review to the projection digest it reported
nemotrace attest-publication \
  --report runs/<id>/run.nemotrace.publication-report.json \
  --reviewer "Your Name" --license CC-BY-4.0 \
  --consent "I reviewed the disclosure report and certify this trace is safe to publish."

# 3. write the attested archive (+ its report sidecar)
nemotrace prepare-publication runs/<id>/run.nemotrace published/run.nemotrace \
  --attest runs/<id>/run.nemotrace.publication-report.json.attestation.json
```

Publication refuses a vault-bearing or already-published source, an
interrupted run, incomplete compiler provenance, a projection the attestation
does not cover, and any `secrets-v1` scanner finding. By default it drops
static tool names and replaces alias-relative paths with opaque `path-N`
refs; `--allow-tool-name NAME` (repeatable) and `--keep-relative-paths` opt
individual review decisions back in, and each choice changes the projection
digest you are asked to attest. Reports and attestations are local review
artifacts — they are never written inside the archive.

Redaction reduces risk; it cannot prove that reviewed identifiers or approved
scalar metrics are non-sensitive. Human review remains mandatory.

### Sharing a trace on a public Gist

Publishing stays a deliberate, credential-owning step. The CLI gates the
artifact and verifies the result; the upload itself uses your own Git/GitHub
credential (GitHub's API models file content as JSON text, so a binary
`.nemotrace` must go over the Gist's Git remote — the viewer never uploads
anything):

```bash
nemotrace publish-plan published/run.nemotrace \
  --title "Example workflow run" --license CC-BY-4.0   # gate + runbook

# ...run the printed gh/git commands with your credential...

nemotrace publish-verify <gist-id> --filename run.nemotrace \
  --expect-content-identity sha256:...
```

`publish-plan` refuses an audit/replay archive, a vault, an unattested
archive, a failed scanner, incomplete provenance, and anything over the 8 MiB
public budget, then prints the upload runbook, a suggested Gist README, the
Gist permanence warning, and a ready catalog entry.
`publish-verify` re-downloads the public Gist through the documented
metadata → pinned revision → `raw_url` path, re-verifies the archive, and
prints the pinned citation URL. Remember that a public Gist is public and
durable, and a secret Gist is not private storage.

## Requirements

- Python ≥ 3.11
- LiteLLM ≥ 1.0.0 (for `LiteLLMModelAdapter`; custom `ModelAdapter` implementations can avoid this dependency)

## Releasing

Maintainers should follow [RELEASE.md](RELEASE.md); PyPI publication is
performed only by the trusted GitHub Actions workflow.
