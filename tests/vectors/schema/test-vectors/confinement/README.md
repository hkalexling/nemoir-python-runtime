# Shell confinement metadata

One fixture, three audit archives (one per run-level policy):

| Archive | Run policy | Shell-call labels |
|---|---|---|
| `bwrap.nemotrace` | `bwrap` | `host-handler`, `bwrap`, `denied` |
| `shared-net.nemotrace` | `bwrap-shared-net` | `bwrap` on a failed call with `error_type: Cancelled` |
| `off.nemotrace` | `off` | `unconfined` |

The Python runtime tests reproduce the ledger with real bubblewrap and a fixed
clock/trace ID, verify integrity, and project each archive through publication.
Provenance is synthetic fixture data. In the shared-network case a trusted host
executor cancels one shell task, waits for teardown, then finishes the run;
publication still rejects a run whose overall status is interrupted.

`metadata.confinement` is optional and closed-enum. Its absence is not evidence
of any mode. The field describes the run policy or observed launcher use, not
attestation or exclusivity. Older consumers with a fixed metadata allowlist,
including the current Web runtime, reject archives carrying the new key.
