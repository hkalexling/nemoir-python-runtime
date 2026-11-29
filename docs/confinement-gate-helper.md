# Follow-up: a compiled start gate for shell confinement

Status: not started. Recorded on 2026-11-29 so the work can be picked up later.

## Why

Confined shell calls start through a small trusted "gate" that runs as the first
process inside the bubblewrap sandbox. The gate is currently a Python program run by
the system interpreter (`/usr/bin/python3 -I -S -c ...`). Starting that interpreter
is most of the per-call cost of confinement.

Measured on one machine (i7-11700K, Linux 7.3.6, bubblewrap 0.13.1, 30 warm samples,
small layouts, full dispatch time of one confined shell call):

| Gate | Runtime commit | Confined call | Added over unconfined |
|---|---|---|---|
| Shell script (`sh` with `read`) | 6b4d977 | 5.4-5.8 ms | 4.2-4.9 ms |
| Python, using `subprocess` | 0066bac | 22-23 ms | about 21 ms |
| Python, using `os.posix_spawn` (current) | ae26488 and later | 16-17 ms | 15-16 ms |

The one-off availability check per process went from 6.4 ms to about 30 ms for the
same reason. Raw data and method are in the compiler checkout under
`examples/mediation-probe/` (`results-summary.md`, `results/`).

The shell gate was replaced because it could not do three things that the runtime
promises:

- report a payload killed by a signal as a negative status (it returned 143 for both
  SIGTERM and `exit 143`; the official handlers document `-15`);
- tell "the program could not be executed" from "the program ran and exited 126 or
  127", so that the first is a launch denial and never an exit status;
- compare the authorization token byte for byte (`read` drops NUL bytes).

A compiled helper can keep all three and should start in well under a millisecond.
That expectation has not been measured.

## What the helper must do

It replaces only the in-sandbox gate. The supervisor, the mount plan, the journal and
the wire protocol stay as they are. The current gate source is the reference; it is
defined near the top of `src/nemoir_runtime/confine.py`. In order, the gate:

1. Runs as process 1 of the sandbox's PID namespace (bubblewrap `--as-pid-1`), in a
   fixed directory with a fixed environment. Payload working directory, argv and
   environment arrive as data and are not applied until step 5.
2. Sets itself non-dumpable (`PR_SET_DUMPABLE` 0), resets every catchable signal to
   its default disposition and clears the signal mask.
3. Closes every descriptor above 2. Descriptor 0 is the private control socket.
4. Writes the ready token, then reads the authorization. It proceeds only on the
   exact authorization bytes followed by end-of-file on the supervisor's write half.
   End-of-file alone, a partial token, a wrong token, trailing bytes or an embedded
   NUL all end the gate without starting anything.
5. Changes to the payload directory and starts the payload as a child with
   descriptor 0 opened on `/dev/null`, descriptors 1 and 2 the output pipes, nothing
   else inherited, and default signal dispositions. The model's command stays one
   argument to `/bin/sh -c --`; the trusted-adapter form runs a fixed argv.
6. Waits for the child and writes one frame on the control socket: `S` plus the
   signed wait status (negative signal number if killed by a signal), or `E` plus the
   errno if the program could not be executed. Then exits, which tears down the
   namespace and any remaining descendants.

A signal sent by the payload must not be able to interrupt steps 5 and 6.

## What gets better, beyond speed

- The Python gate tells an exec failure from a real exit by relying on the C library
  reporting `posix_spawn` exec errors synchronously. The availability check tests
  this with a nonexistent program and refuses hosts where it does not hold. A helper
  that uses `fork` and `execve` with a close-on-exec pipe reports the exec error
  itself and removes that prerequisite.
- The system `/usr/bin/python3` and its standard library stop being part of the
  trusted base inside the sandbox.

## Open design questions

- Distribution. The runtime is pure Python today. Options: a platform wheel with the
  helper prebuilt (statically linked, per architecture), building at install time, or
  shipping the source and letting the host build and point the runtime at it.
- Trust checks. The helper has to pass the same checks as the bubblewrap executable:
  not writable by the current user, a single hard link, outside every writable grant,
  identity included in the availability cache key. It must be bound into the sandbox
  read-only.
- Fallback. Keep the Python gate for hosts without the helper, selected by the host
  and never by a workflow, and record which gate ran if the two can differ in what
  they guarantee.

## Done means

- Every test in `tests/test_confinement_*.py` and `tests/test_mediation_probe.py`
  passes with the helper as the gate, and still passes with the Python gate where the
  fallback is kept.
- The gate tests that inspect the real gate (process id, non-dumpable setting, signal
  dispositions, descriptors and capabilities seen by the child, exact authorization,
  exec failure as denial, signed status) run against the helper.
- The benchmark in the compiler checkout (`examples/mediation-probe/bench_overhead.py`)
  is re-run and the table above gets a new row.
- An independent review of the helper, since it is the most sensitive code on the path.
