"""Linux shell mediation: validate the mount graph, then own launch through reap.

This is a direct filesystem-write and process-lifetime boundary, not a general
host sandbox. In particular, host handlers are trusted and can choose not to
use the launcher. The graph assumes a single owner of the workspace, with no
concurrent host-side changes to paths or mounts.
"""

from __future__ import annotations

import asyncio
import codecs
import errno
import json
import os
import re
import select
import signal
import socket
import stat
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, cast, get_args

from .errors import ConfinementDeniedError, ConfinementError, ConfinementUnavailableError
from .subjects import Nm1Error, is_selected, validate_path, validate_provider, walk_tree_metadata

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping, Sequence

    from .subjects import SubjectProvider

_READY = b"NEMOIR-READY\n"
_GO = b"NEMOIR-GO\n"
# The gate is namespace PID 1. It never evaluates argv as text. The sole
# control socket stays in the non-dumpable gate: only stdin=/dev/null and the
# two output pipes reach the payload. Linux libc posix_spawn reports exec
# failure separately; waitpid gives the executed child's signed status.
_GATE_PYTHON = Path("/usr/bin/python3")
_GATE = r"""
import _signal as signal
import ctypes
import errno
import os
import sys

# Linux PR_SET_DUMPABLE. No payload may inspect/change the gate's memory or
# duplicate its control descriptor through ptrace while we wait for status.
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(4, 0, 0, 0, 0) != 0:
    raise SystemExit(125)
# Linux only delivers same-namespace signals to PID 1 if it installed a
# handler for them. Remove CPython's SIGINT handler as well as inherited
# dispositions (notably SIGCHLD), and give the child ordinary defaults.
for signum in signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}:
    signal.signal(signum, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_SETMASK, ())
# No descriptor except 0, 1, 2 is needed. listdir's own fd is already closed.
for name in os.listdir('/proc/self/fd'):
    if int(name) > 2:
        try:
            os.close(int(name))
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
# An interpreter missing a required primitive is a startup failure, never
# a gate that claims readiness and then fails before exec.
spawn_exec = os.posix_spawn
exit_status = os.waitstatus_to_exitcode
actions = [(os.POSIX_SPAWN_OPEN, 0, '/dev/null', os.O_RDONLY, 0)]
os.write(0, b"NEMOIR-READY\n")
expected = b"NEMOIR-GO\n"
frame = bytearray()
while len(frame) <= len(expected):
    piece = os.read(0, len(expected) + 1 - len(frame))
    if not piece:
        break
    frame.extend(piece)
if frame != expected:
    raise SystemExit(125)

# Payload cwd/env are data, never used for interpreter startup. Search PATH
# from the payload env rather than posix_spawnp's caller environment.
cwd, count = sys.argv[1:3]
end = 3 + int(count)
env = dict(entry.split('=', 1) for entry in sys.argv[3:end])
argv = sys.argv[end:]

def spawn():
    program = argv[0]
    if '/' in program:
        return spawn_exec(program, argv, env, file_actions=actions)
    failure = FileNotFoundError(errno.ENOENT, 'program not found')
    for directory in os.get_exec_path(env):
        try:
            return spawn_exec(os.path.join(directory, program), argv, env, file_actions=actions)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except PermissionError as error:
            failure = error
    raise failure

try:
    os.chdir(cwd)
    pid = spawn()
except OSError as error:
    os.write(0, b'E' + error.errno.to_bytes(4, 'big', signed=True))
else:
    _, status = os.waitpid(pid, 0)
    os.write(0, b'S' + exit_status(status).to_bytes(4, 'big', signed=True))
"""
_SHELL_EXEC = ("/bin/sh", "-c", "--")
_STATUS_BYTES = 5
_MAX_EXIT_STATUS = 255


def _gate_argv(
    payload: Sequence[str],
    *,
    cwd: Path = Path("/"),
    environment: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    env = _BASE_ENV if environment is None else environment
    entries = tuple(f"{key}={value}" for key, value in env.items())
    return (
        str(_GATE_PYTHON),
        "-I",
        "-S",
        "-c",
        _GATE,
        str(cwd),
        str(len(entries)),
        *entries,
        *payload,
    )


_OUTPUT_LIMIT = 200_000
_INFO_LIMIT = 4096
_SYMLINK_LIMIT = 40
_TOP_LEVEL_LIBS = ("bin", "sbin", "lib", "lib64", "lib32", "libx32")
_PRIVATE_TMP = "/tmp"  # noqa: S108 - sandbox tmpfs path, not a host temporary file
_SPECIAL = (Path("/proc"), Path("/dev"), Path(_PRIVATE_TMP))
_BASE_ENV = {
    "PATH": "/usr/bin:/bin",
    "HOME": _PRIVATE_TMP,
    "TMPDIR": _PRIVATE_TMP,
    "LANG": "C.UTF-8",
}
_BWRAP_CANDIDATES = (Path("/usr/bin/bwrap"), Path("/bin/bwrap"))
_PREFLIGHT_TIMEOUT = 5.0

RunPolicy = Literal["bwrap", "bwrap-shared-net", "off"]
ObservedMode = Literal["bwrap", "host-handler", "denied", "unconfined"]
RUN_POLICIES: frozenset[str] = frozenset(get_args(RunPolicy))
CALL_MODES: frozenset[str] = frozenset(get_args(ObservedMode))


def _default_state_dir() -> Path:
    state = os.environ.get("XDG_STATE_HOME")
    return (Path(state) if state else Path.home() / ".local/state") / "nemoir"


@dataclass(frozen=True)
class ConfinementConfig:
    """Host-only settings for Linux shell mediation (enabled by default).

    Explicit configuration takes precedence over runtime environment defaults.
    Setting ``mode="off"`` permits legacy, unconfined subprocesses. Do not
    derive these settings from workflow inputs, options, or model arguments.
    """

    mode: Literal["on", "off"] = "on"
    bwrap_path: Path | None = None
    state_dir: Path | None = None
    writable_roots: tuple[Path, ...] = ()
    ro_paths: tuple[Path, ...] = ()
    env_allowlist: tuple[str, ...] = ()
    share_net: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"on", "off"}:
            msg = "confinement mode must be 'on' or 'off'"
            raise ValueError(msg)
        object.__setattr__(self, "writable_roots", tuple(Path(p) for p in self.writable_roots))
        object.__setattr__(self, "ro_paths", tuple(Path(p) for p in self.ro_paths))
        object.__setattr__(self, "env_allowlist", tuple(self.env_allowlist))
        if self.state_dir is not None:
            object.__setattr__(self, "state_dir", Path(self.state_dir))
        if self.bwrap_path is not None:
            object.__setattr__(self, "bwrap_path", Path(self.bwrap_path))

    @classmethod
    def from_host_environment(cls) -> ConfinementConfig:
        """Read once during runtime construction, never at dispatch."""
        if os.environ.get("NEMOIR_SHELL_CONFINEMENT") == "off":
            return cls(mode="off")
        ro_paths = os.environ.get("NEMOIR_SHELL_RO_PATHS", "").split(os.pathsep)
        env_allowlist = os.environ.get("NEMOIR_SHELL_ENV_ALLOW", "").split(",")
        return cls(
            ro_paths=tuple(Path(p) for p in ro_paths if p),
            env_allowlist=tuple(name.strip() for name in env_allowlist if name.strip()),
        )

    def resolve_state_dir(self) -> Path:
        """Only confined live uses need a home directory or state path."""
        return self.state_dir if self.state_dir is not None else _default_state_dir()

    @property
    def policy(self) -> RunPolicy:
        if self.mode == "off":
            return "off"
        return "bwrap-shared-net" if self.share_net else "bwrap"


@dataclass(frozen=True)
class StageConfinementPlan:
    """Declared inputs only. Filesystem validation is redone at every launch."""

    config: ConfinementConfig
    grants: tuple[Path, ...]
    destinations: tuple[Path, ...] = ()
    verifier_sandbox: Path | None = None
    store_root: Path | None = None
    is_verifier: bool = False
    private_paths: tuple[Path, ...] = ()
    live_roots: tuple[Path, ...] = ()
    other_subject_roots: tuple[Path, ...] = ()
    preserved: tuple[tuple[SubjectProvider, Path], ...] = ()


def _refuse(message: str) -> ConfinementDeniedError:
    return ConfinementDeniedError(f"confinement layout refused: {message}")


def _contains(parent: Path, path: Path) -> bool:
    return path.is_relative_to(parent)


def _overlaps(a: Path, b: Path) -> bool:
    return _contains(a, b) or _contains(b, a)


def _inspect(path: Path) -> tuple[Path, os.stat_result | None]:
    """Return the first missing component, or the canonical no-symlink path.

    In particular, do NOT normalize away a symlink or '..' before checking.
    MountPlan uses identical source and target paths for all host binds.
    """
    if path.anchor != "/" or ".." in path.parts:
        msg = f"expected an absolute, unambiguous path: {path}"
        raise _refuse(msg)
    current = Path("/")
    info = current.lstat()
    for index, part in enumerate(path.parts[1:], start=1):
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            return current, None
        if stat.S_ISLNK(info.st_mode):
            msg = f"symlink component: {current}"
            raise _refuse(msg)
        if index < len(path.parts) - 1 and not stat.S_ISDIR(info.st_mode):
            msg = f"non-directory ancestor: {current}"
            raise _refuse(msg)
    return Path(os.path.realpath(path, strict=True)), info


def _host_bind(path: Path, *, directory: bool) -> Path:
    path, info = _inspect(Path(path))
    if info is None or not (
        stat.S_ISDIR(info.st_mode) or (not directory and stat.S_ISREG(info.st_mode))
    ):
        msg = f"invalid host bind source: {path}"
        raise _refuse(msg)
    _validate_bind_location(path)
    return path


def _validate_bind_location(path: Path) -> None:
    if any(_contains(path, s) for s in _SPECIAL) or any(_contains(s, path) for s in _SPECIAL[:2]):
        msg = f"host bind overlaps a private system mount: {path}"
        raise _refuse(msg)


def protected_objects_for(
    provider: SubjectProvider,
    root: Path,
) -> dict[Path, os.stat_result | None]:
    """Over-approximate nm1 selection by guarding each include's literal prefix.

    Excludes never subtract mounts. The separate link gate, in contrast, uses
    exact nm1 selection including excludes. A missing prefix is represented by
    its first absent component (a journaled placeholder).
    """
    validate_provider(provider)
    objects: dict[Path, os.stat_result | None] = {}
    for pattern in provider.include:
        literal: list[str] = []
        for segment in pattern.split("/"):
            if "*" in segment:
                break
            literal.append(segment)
        target, info = _inspect(root.joinpath(*literal))
        if info is not None:
            is_dir = stat.S_ISDIR(info.st_mode)
            if not stat.S_ISREG(info.st_mode) and not is_dir:
                msg = f"unsupported preserved object: {target}"
                raise _refuse(msg)
            if is_dir and "*" not in pattern:
                msg = f"literal preserved file is a directory: {target}"
                raise _refuse(msg)
        objects[target] = info
    return objects


def _subject_guards(
    preserved: Sequence[tuple[SubjectProvider, Path]],
) -> dict[Path, os.stat_result | None]:
    groups: dict[Path, list[SubjectProvider]] = defaultdict(list)
    for provider, root in preserved:
        groups[root].append(provider)
    guards: dict[Path, os.stat_result | None] = {}
    for root, providers in groups.items():
        _, info = _inspect(root)
        if info is not None and not stat.S_ISDIR(info.st_mode):
            msg = f"preserved subject root is not a directory: {root}"
            raise _refuse(msg)
        try:
            for provider in providers:
                guards.update(protected_objects_for(provider, root))
            if info is not None:
                _check_subject_links(root, providers)
        except (Nm1Error, UnicodeError) as exc:
            msg = f"cannot validate preserved subject at {root}: {exc}"
            raise _refuse(msg) from exc
    return guards


def _check_subject_links(root: Path, providers: Sequence[SubjectProvider]) -> None:
    def check_file(relative: str, info: os.stat_result) -> None:
        if not stat.S_ISREG(info.st_mode) or info.st_nlink <= 1:
            return
        validate_path(relative)
        if any(is_selected(p.include, p.exclude, relative) for p in providers):
            msg = f"multiply linked file in preserved subject: {root / relative}"
            raise _refuse(msg)

    walk_tree_metadata(root, check_file)


def _writable_root(path: Path, protected: Mapping[Path, os.stat_result | None]) -> Path:
    if path in protected and protected[path] is None:
        # A missing subject root can be the placeholder itself. It will be
        # created before bwrap and entirely shadowed by its read-only guard.
        _validate_bind_location(path)
        return path
    return _host_bind(path, directory=True)


def _check_destination_links(path: Path, info: os.stat_result) -> None:
    """No file contents are read. Child traversal is relative to a no-follow fd."""

    def check_file(relative: str, metadata: os.stat_result) -> None:
        if stat.S_ISREG(metadata.st_mode) and metadata.st_nlink > 1:
            msg = f"multiply linked file in publication destination: {path / relative}"
            raise _refuse(msg)

    if stat.S_ISDIR(info.st_mode):
        try:
            walk_tree_metadata(path, check_file)
        except Nm1Error as exc:
            msg = f"cannot inspect destination link counts at {path}: {exc.message}"
            raise _refuse(msg) from exc
    elif stat.S_ISREG(info.st_mode):
        check_file("", info)
    else:
        msg = f"unsupported publication destination: {path}"
        raise _refuse(msg)


@dataclass(frozen=True)
class _Mount:
    option: str
    target: Path
    source: str | Path | None = None

    def render(self) -> list[str]:
        source = [] if self.source is None else [str(self.source)]
        return [self.option, *source, str(self.target)]


def _base_mounts(host_root: Path = Path("/")) -> tuple[_Mount, ...]:
    mounts = [_Mount("--ro-bind", Path(p), Path(p)) for p in ("/usr", "/etc")]
    for name in _TOP_LEVEL_LIBS:
        host_path = host_root / name
        target = Path("/") / name
        try:
            info = host_path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            link = os.readlink(host_path)  # noqa: PTH115 - pass exact symlink text to bwrap
            mounts.append(_Mount("--symlink", target, link))
        elif stat.S_ISDIR(info.st_mode):
            mounts.append(_Mount("--ro-bind", target, target))
        else:
            msg = f"unexpected base entry: {host_path}"
            raise _refuse(msg)
    mounts.extend(
        _Mount(op, path) for op, path in zip(("--proc", "--dev", "--tmpfs"), _SPECIAL, strict=True)
    )
    return tuple(mounts)


def declared_exposed_roots(config: ConfinementConfig, grants: Sequence[Path]) -> tuple[Path, ...]:
    """Host sources known before a run; adapter binds are validated at launch."""
    return (
        *grants,
        *config.writable_roots,
        *config.ro_paths,
        *(mount.target for mount in _base_mounts() if mount.option == "--ro-bind"),
    )


def _resolve_base_path(
    start: Path,
    symlinks: Mapping[Path, str | Path | None],
    binds: tuple[Path, ...],
) -> Path:
    """Follow a sandbox base path without crossing into any optional grant."""
    todo = deque(start.parts[1:])
    current = Path("/")
    followed = 0
    while todo:
        path = current / todo.popleft()
        if path in symlinks:
            link = Path(str(symlinks[path]))
        elif any(_contains(root, path) for root in binds):
            if not stat.S_ISLNK(path.lstat().st_mode):
                current = path
                continue
            link = path.readlink()
        else:
            msg = f"{start} resolves outside the trusted base at {path}"
            raise _refuse(msg)
        followed += 1
        if followed > _SYMLINK_LIMIT or ".." in link.parts:
            msg = f"unverifiable base symlink: {path}"
            raise _refuse(msg)
        todo.extendleft(reversed((current / link).parts[1:]))
        current = Path("/")
    return current


_ExecutableIdentity = tuple[Path, int, int, int, int]


def _check_trusted_gate(
    base: tuple[_Mount, ...],
    binds: tuple[Path, ...],
) -> tuple[_ExecutableIdentity, ...]:
    # The platform must provide a trusted immutable system package tree,
    # including stdlib and native libraries. A writable base root is never
    # admissible, even if the interpreter binary itself looks trusted.
    for root in binds:
        if root.stat().st_uid != 0 or os.access(root, os.W_OK):
            msg = f"gate base dependency tree is not trusted: {root}"
            raise _refuse(msg)
    symlinks = {mount.target: mount.source for mount in base if mount.option == "--symlink"}
    for alias in symlinks:
        # In particular, a runtime-configured workspace cannot supply the
        # loader by backing a synthetic /lib* symlink.
        if not _resolve_base_path(alias, symlinks, binds).is_dir():
            msg = f"base alias does not name a trusted directory: {alias}"
            raise _refuse(msg)
    identities: list[_ExecutableIdentity] = []
    for program in (_GATE_PYTHON, Path("/bin/sh")):
        interpreter = _resolve_base_path(program, symlinks, binds)
        info = interpreter.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or not os.access(interpreter, os.X_OK)
            or os.access(interpreter, os.W_OK)
        ):
            msg = f"trusted base interpreter must be root-owned and not writable: {interpreter}"
            raise _refuse(msg)
        identities.append(
            (interpreter, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        )
    return tuple(identities)


def _host_environment(config: ConfinementConfig) -> dict[str, str]:
    env = dict(_BASE_ENV)
    for name in config.env_allowlist:
        if (
            re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None
            or name.startswith(("LD_", "PYTHON"))
            or name in {"BASH_ENV", "ENV"}
        ):
            msg = f"unsafe environment allowlist name: {name!r}"
            raise _refuse(msg)
        if name in os.environ:
            env[name] = os.environ[name]
    return env


@dataclass(frozen=True)
class MountPlan:
    mounts: tuple[_Mount, ...]
    grants: tuple[Path, ...]
    pins: tuple[Path, ...]
    guards: tuple[Path, ...]
    placeholders: tuple[Path, ...]
    cwd: Path

    def validate(self) -> None:
        guards = set(self.guards)
        pins = set(self.pins)
        found_guards: set[Path] = set()
        found_pins: set[Path] = set()
        final_index = {mount.target: i for i, mount in enumerate(self.mounts)}
        for index, mount in enumerate(self.mounts):
            path = mount.target
            # No later ancestor (or second mount at the same path) may hide
            # a pin or a guard. A nested guard is fine.
            if any(_contains(path, p) for p in found_pins | found_guards):
                msg = f"mount covers a pin or protection: {path}"
                raise _refuse(msg)
            if mount.option == "--bind":
                if any(_contains(guard, path) and guard != path for guard in guards):
                    msg = f"writable mount under protected path: {path}"
                    raise _refuse(msg)
                # A pin may duplicate a grant; only its final mount counts.
                if path in pins and index == final_index[path]:
                    found_pins.add(path)
            if mount.option == "--ro-bind" and path in guards:
                found_guards.add(path)
        if found_guards != guards or found_pins != pins:
            msg = "mount graph is missing a guard or an ancestor pin"
            raise _refuse(msg)
        for guard in guards:
            for grant in (*self.grants, *self.pins):
                if _contains(grant, guard) and grant != guard:
                    for ancestor in guard.parents:
                        if ancestor == grant:
                            break
                        readonly = any(_contains(g, ancestor) for g in guards)
                        if ancestor not in pins and not readonly:
                            msg = f"unprotected ancestor: {ancestor}"
                            raise _refuse(msg)

    def render(self, config: ConfinementConfig) -> list[str]:
        self.validate()
        argv = [
            "--unshare-all",
            "--share-net" if config.share_net else "--unshare-net",
            "--unshare-user",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--new-session",
            "--disable-userns",
            "--as-pid-1",
        ]
        for mount in self.mounts:
            argv.extend(mount.render())
        # The interpreter never starts in a model-selected directory or with
        # an allowlisted loader/startup variable. The gate applies those
        # values solely to the authorized program after GO.
        argv.extend(("--clearenv", "--chdir", "/"))
        for key, value in _BASE_ENV.items():
            argv.extend(("--setenv", key, value))
        return argv


def _shallow_first(paths: set[Path]) -> tuple[Path, ...]:
    return tuple(sorted(paths, key=lambda p: (len(p.parts), p)))


def _build_mount_plan(
    plan: StageConfinementPlan,
    cwd: Path,
    ro_binds: Sequence[Path],
    bwrap: Path,
    *,
    state_dir: Path | None = None,
) -> MountPlan:
    base = _base_mounts()
    extras = tuple(
        dict.fromkeys(_host_bind(p, directory=False) for p in (*plan.config.ro_paths, *ro_binds))
    )
    # Check both the host source and the destination of the trusted base.
    # On merged-/usr hosts /bin and /lib* are synthetic symlinks to /usr.
    base_targets = tuple(m.target for m in base if m.option in {"--ro-bind", "--symlink"})
    base_binds = tuple(
        _host_bind(m.target, directory=True) for m in base if m.option == "--ro-bind"
    )
    _check_trusted_gate(base, base_binds)
    ro_sources = (*base_binds, *extras)
    destinations = dict(_inspect(path) for path in plan.destinations)
    for target, info in destinations.items():
        if info is not None:
            _check_destination_links(target, info)
    verifier = plan.verifier_sandbox
    protected: dict[Path, os.stat_result | None] = {}
    if verifier is None:
        protected = {**destinations, **_subject_guards(plan.preserved)}
        grants = _shallow_first(
            {_writable_root(p, protected) for p in (*plan.grants, *plan.config.writable_roots)}
        )
    else:
        verifier = _host_bind(verifier, directory=True)
        if verifier.parent != plan.store_root:
            msg = f"verifier session is not a direct child of the store: {verifier}"
            raise _refuse(msg)
        grants = (verifier,)
        cwd = verifier
        excluded = (*plan.live_roots, *plan.other_subject_roots)
        excluded = (*excluded, *(path for path, info in destinations.items() if info is not None))
        for p in excluded:
            _inspect(p)
            if _overlaps(p, verifier):
                msg = f"session bind overlaps a path excluded from the verifier: {p}"
                raise _refuse(msg)
            if any(_overlaps(p, source) for source in ro_sources):
                msg = f"read-only bind overlaps a path excluded from the verifier: {p}"
                raise _refuse(msg)
    _check_bwrap_location(bwrap, plan.config, (*grants, *plan.grants))
    for root in grants:
        if any(_overlaps(root, path) for path in (*base_targets, *ro_sources)):
            msg = f"writable grant overlaps a trusted base or read-only bind: {root}"
            raise _refuse(msg)
    private = (*plan.private_paths, state_dir or plan.config.resolve_state_dir())
    if plan.store_root is not None:
        private = (*private, plan.store_root)
    for path in private:
        _inspect(path)
        for source in (*ro_sources, *grants):
            if path == plan.store_root and source == verifier and source.parent == path:
                continue
            if _overlaps(path, source):
                msg = f"private runtime path overlaps exposed tree: {path} and {source}"
                raise _refuse(msg)

    # Unlike protected paths, model cwd may use a symlink, but only its actual
    # target is used and it must still be in view. Recheck on every launch.
    if plan.is_verifier and verifier is None:
        cwd = Path.cwd()
    cwd = Path(cwd).resolve(strict=True)
    if not cwd.is_dir() or not any(_contains(grant, cwd) for grant in grants):
        msg = f"working directory is outside writable grants: {cwd}"
        raise _refuse(msg)
    guards: set[Path] = set()
    placeholders: set[Path] = set()
    pins: set[Path] = set()
    for target, info in protected.items():
        if not any(_contains(grant, target) for grant in grants):
            msg = f"protected path is outside the grants: {target}"
            raise _refuse(msg)
        if info is None:
            placeholders.add(target)
        guards.add(target)
        for grant in grants:
            if _contains(grant, target) and grant != target:
                for parent in target.parents:
                    if parent == grant:
                        break
                    pins.add(parent)
    # Descendants of a RO guard are already read-only. No pin may remount
    # any of them writable, even temporarily in the final mount graph.
    pins = {pin for pin in pins if not any(_contains(guard, pin) for guard in guards)}
    pin_order = _shallow_first(pins)
    guard_order = _shallow_first(guards)
    mounts = (
        *base,
        *(_Mount("--ro-bind", p, p) for p in extras if p not in base_binds),
        *(_Mount("--bind", p, p) for p in grants),
        *(_Mount("--bind", p, p) for p in pin_order),
        *(_Mount("--ro-bind", p, p) for p in guard_order),
    )
    return MountPlan(mounts, grants, pin_order, guard_order, _shallow_first(placeholders), cwd)


def _resolve_bwrap(config: ConfinementConfig) -> Path:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        msg = "Linux pidfd support is required"
        raise ConfinementUnavailableError(msg)
    choices = (config.bwrap_path,) if config.bwrap_path is not None else _BWRAP_CANDIDATES
    for choice in choices:
        path = Path(choice)
        if not path.is_absolute():
            msg = "bubblewrap path must be absolute"
            raise ConfinementUnavailableError(msg)
        try:
            if config.bwrap_path is not None:
                # A configured symlink chain could include a mutable grant
                # component even when its first and last paths are trusted.
                resolved, info = _inspect(path)
                if info is None:
                    continue
            else:
                resolved = path.resolve(strict=True)
                info = resolved.stat()
        except FileNotFoundError:
            continue
        if _is_trusted_executable(resolved, info, explicit=config.bwrap_path is not None):
            return resolved
        if config.bwrap_path is not None:
            msg = (
                "configured bubblewrap is writable, multiply linked, or not a trusted executable: "
                f"{resolved}"
            )
            raise ConfinementUnavailableError(msg)
    msg = "no trusted bubblewrap executable found"
    raise ConfinementUnavailableError(msg)


def _is_trusted_executable(path: Path, info: os.stat_result, *, explicit: bool) -> bool:
    # A disjoint pathname is not proof of immutable bytes: the same inode
    # might be reachable through another link under an exposed grant.
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_uid in {0, os.getuid()}
        and os.access(path, os.X_OK)
        and not os.access(path, os.W_OK)
        and (not explicit or info.st_nlink == 1)
    )


def _check_bwrap_location(bwrap: Path, config: ConfinementConfig, grants: Sequence[Path]) -> None:
    paths = (bwrap,) if config.bwrap_path is None else (bwrap, config.bwrap_path)
    for raw in (*grants, *config.writable_roots):
        root = Path(raw).resolve()
        if any(_overlaps(root, path) for path in paths):
            msg = f"writable grant overlaps the trusted executable: {root}"
            raise _refuse(msg)


@dataclass(frozen=True)
class BwrapSelection:
    """Resolve without probing; save an actionable error for the live boundary."""

    path: Path | None
    error: str = ""
    explicit: bool = False

    @classmethod
    def resolve(cls, config: ConfinementConfig) -> BwrapSelection:
        try:
            return cls(_resolve_bwrap(config), explicit=config.bwrap_path is not None)
        except ConfinementError as exc:
            return cls(None, exc.message)
        except (OSError, ValueError, RuntimeError) as exc:
            return cls(None, str(exc))

    def require(self) -> Path:
        if self.path is None:
            raise ConfinementUnavailableError(self.error)
        return self.path

    def checked(self) -> tuple[Path, os.stat_result]:
        path = self.require()
        current, info = _inspect(path)
        if (
            current != path
            or info is None
            or not _is_trusted_executable(path, info, explicit=self.explicit)
        ):
            msg = f"selected bubblewrap is no longer a trusted executable: {path}"
            raise ConfinementUnavailableError(msg)
        return path, info


_JOURNAL = "placeholders.json"
_JOURNAL_TEMP = _JOURNAL + ".tmp"
_STATE_MODE = 0o700


@dataclass(frozen=True)
class _Placeholder:
    path: Path
    identity: tuple[int, int] | None = None

    def record(self) -> dict[str, str | int]:
        result: dict[str, str | int] = {"path": str(self.path), "state": "pending"}
        if self.identity is not None:
            result.update(state="identified", st_dev=self.identity[0], st_ino=self.identity[1])
        return result


def _unverified(path: Path) -> ConfinementError:
    return ConfinementError(f"inspect {path}: unverified NemoIR placeholder")


@contextmanager
def _directory_fd(path: Path) -> Generator[int, None, None]:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        yield fd
    finally:
        os.close(fd)


class PlaceholderJournal:
    """Durable identity records, under the design's single-run ownership assumption."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self._entries: dict[Path, _Placeholder] = {}

    @contextmanager
    def _state_fd(self, *, create: bool = False) -> Generator[int, None, None]:
        first_missing, info = _inspect(self.state_dir)
        if info is None and create:
            self.state_dir.mkdir(mode=_STATE_MODE, parents=True)
            for ancestor in self.state_dir.parents:
                with _directory_fd(ancestor) as parent:
                    os.fsync(parent)
                if ancestor == first_missing.parent:
                    break
        with _directory_fd(self.state_dir) as fd:
            actual = os.fstat(fd)
            if (
                actual.st_uid != os.getuid()
                or stat.S_IMODE(actual.st_mode) != _STATE_MODE
                or (
                    info is not None
                    and (info.st_dev, info.st_ino) != (actual.st_dev, actual.st_ino)
                )
            ):
                msg = f"journal state directory must be uid-owned and mode 0700: {self.state_dir}"
                raise _refuse(msg)
            yield fd

    @staticmethod
    def _verify_record_file(info: os.stat_result) -> None:
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            msg = "unverified placeholder journal file"
            raise ValueError(msg)

    def _load(self, state_fd: int) -> dict[Path, _Placeholder]:
        try:
            fd = os.open(
                _JOURNAL,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=state_fd,
            )
        except FileNotFoundError:
            return {}
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            self._verify_record_file(os.fstat(f.fileno()))
            records: object = json.load(f)
        if not isinstance(records, list):
            msg = "placeholder journal must be an array"
            raise TypeError(msg)
        entries: dict[Path, _Placeholder] = {}
        for item in cast("list[object]", records):
            if not isinstance(item, dict):
                msg = "invalid placeholder journal entry"
                raise TypeError(msg)
            record = cast("dict[str, object]", item)
            value = record.get("path")
            if not isinstance(value, str):
                msg = "placeholder journal entry has no path"
                raise TypeError(msg)
            path = Path(value)
            if path in entries:
                raise _unverified(path)
            if record.get("state") == "pending" and record.keys() == {"path", "state"}:
                entries[path] = _Placeholder(path)
                continue
            dev, ino = record.get("st_dev"), record.get("st_ino")
            if (
                record.get("state") != "identified"
                or record.keys() != {"path", "state", "st_dev", "st_ino"}
                or type(dev) is not int
                or type(ino) is not int
                or dev < 0
                or ino <= 0
            ):
                raise _unverified(path)
            entries[path] = _Placeholder(path, (dev, ino))
        return entries

    def _write(self) -> None:
        try:
            with self._state_fd() as state_fd:
                fd = os.open(
                    _JOURNAL_TEMP,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                    0o600,
                    dir_fd=state_fd,
                )
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump([entry.record() for entry in self._entries.values()], f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(_JOURNAL_TEMP, _JOURNAL, src_dir_fd=state_fd, dst_dir_fd=state_fd)
                os.fsync(state_fd)
        except OSError as exc:
            msg = f"cannot persist placeholder journal at {self.state_dir}: {exc}"
            raise ConfinementError(msg) from exc

    def recover(self) -> None:
        """Inspect interrupted entries before a live run is allowed to scan subjects."""
        try:
            with self._state_fd(create=True) as state_fd:
                self._entries = self._load(state_fd)
                try:
                    temp = os.stat(_JOURNAL_TEMP, dir_fd=state_fd, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    # Only the renamed journal is authoritative. A crash can
                    # leave an uncommitted temporary file from any update.
                    self._verify_record_file(temp)
                    os.unlink(_JOURNAL_TEMP, dir_fd=state_fd)
                    os.fsync(state_fd)
        except (OSError, ValueError, TypeError) as exc:
            msg = f"cannot read placeholder journal at {self.state_dir}: {exc}"
            raise ConfinementError(msg) from exc
        for entry in tuple(self._entries.values()):
            if entry.identity is None:
                if self._inspect_entry(entry.path) is not None:
                    raise _unverified(entry.path)
                self._clear(entry.path)
            else:
                self.remove(entry.path)

    @staticmethod
    def _inspect_entry(path: Path) -> os.stat_result | None:
        try:
            return _inspect(path)[1]
        except (ConfinementError, OSError, ValueError) as exc:
            raise _unverified(path) from exc

    @property
    def outstanding(self) -> Path | None:
        return next(iter(self._entries), None)

    def _clear(self, path: Path) -> None:
        entry = self._entries.pop(path)
        try:
            self._write()
        except BaseException:
            self._entries[path] = entry
            raise

    def create(self, path: Path) -> None:
        first_missing, info = _inspect(path)
        if path in self._entries or first_missing != path or info is not None:
            raise _unverified(path)
        self._entries[path] = _Placeholder(path)
        self._write()
        try:
            with _directory_fd(path.parent) as parent:
                os.mkdir(path.name, _STATE_MODE, dir_fd=parent)
                info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
                # Persist the parent mutation as well as the journal ordering:
                # a power loss must not roll back mkdir after identification.
                os.fsync(parent)
        except OSError as exc:
            msg = f"cannot create journaled placeholder at {path}: {exc}"
            raise ConfinementError(msg) from exc
        self._entries[path] = _Placeholder(path, (info.st_dev, info.st_ino))
        self._write()

    def remove(self, path: Path) -> None:
        entry = self._entries[path]
        info = self._inspect_entry(path)
        if (
            info is None
            or not stat.S_ISDIR(info.st_mode)
            or (info.st_dev, info.st_ino) != entry.identity
        ):
            raise _unverified(path)
        try:
            with _directory_fd(path.parent) as parent:
                os.rmdir(path.name, dir_fd=parent)  # also requires an empty directory
                os.fsync(parent)
        except OSError as exc:
            raise _unverified(path) from exc
        self._clear(path)


@dataclass(frozen=True)
class LaunchResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool


@dataclass
class CallModeRecord:
    opted_out: bool = False
    launches: int = 0
    denial: ConfinementDeniedError | None = None
    failure: ConfinementError | None = None
    # Include submissions whose coroutines have not started. Only a submission
    # returning its own result can remove its entry.
    incomplete_launches: int = 0

    def fail(self, exc: ConfinementError) -> None:
        if isinstance(exc, ConfinementDeniedError):
            self.denial = exc
        # Any unsafe teardown/journal state must also stop the enclosing call,
        # but it is not a setup denial for the observed-mode taxonomy.
        if self.failure is None or not isinstance(exc, ConfinementDeniedError):
            self.failure = exc

    @property
    def terminal_error(self) -> ConfinementError | None:
        return self.denial or self.failure

    @property
    def mode(self) -> ObservedMode:
        if self.opted_out:
            return "unconfined"
        if self.denial is not None:
            return "denied"
        return "bwrap" if self.launches else "host-handler"


@dataclass
class _ShellCallBinding:
    record: CallModeRecord | None


_SHELL_CALL: ContextVar[_ShellCallBinding | None] = ContextVar("shell_call", default=None)


@contextmanager
def bind_shell_call(record: CallModeRecord | None) -> Generator[None, None, None]:
    if record is None:
        yield
        return
    binding = _ShellCallBinding(record)
    token = _SHELL_CALL.set(binding)
    try:
        yield
    finally:
        # Child tasks inherit the binding, so resetting only this context is not enough.
        binding.record = None
        _SHELL_CALL.reset(token)


class _Output:
    def __init__(self) -> None:
        self.remaining = _OUTPUT_LIMIT
        self.truncated = False
        self.stdout: list[str] = []
        self.stderr: list[str] = []

    async def drain(self, reader: asyncio.StreamReader, chunks: list[str]) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            data = await reader.read(8192)
            text = decoder.decode(data, final=not data)
            take = min(self.remaining, len(text))
            if take:
                chunks.append(text[:take])
                self.remaining -= take
            if take < len(text):
                self.truncated = True
            if not data:
                return


_T = TypeVar("_T")


async def _settle(work: Awaitable[_T]) -> _T:
    """Wait through repeated cancellation, then propagate it to the caller."""
    task = asyncio.ensure_future(work)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except BaseException:
            # The work failed; retrieve its exception below.
            break
    if cancelled is not None:
        if not task.cancelled() and (exc := task.exception()) is not None:
            cancelled.add_note(f"confinement teardown failed: {exc!r}")
        raise cancelled
    return task.result()


async def _readable(fd: int) -> None:
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def ready() -> None:
        if not future.done():
            future.set_result(None)

    loop.add_reader(fd, ready)
    try:
        await future
    finally:
        loop.remove_reader(fd)


async def _read_info(fd: int) -> int:
    data = bytearray()
    while True:
        try:
            chunk = os.read(fd, _INFO_LIMIT + 1 - len(data))
        except BlockingIOError:
            await _readable(fd)
            continue
        if not chunk:
            break
        data += chunk
        if len(data) > _INFO_LIMIT:
            msg = "oversized bubblewrap info record"
            raise ConfinementDeniedError(msg)
    try:
        record: object = json.loads(data)
    except ValueError as exc:
        msg = "missing or malformed bubblewrap info record"
        raise ConfinementDeniedError(msg) from exc
    pid = cast("dict[str, object]", record).get("child-pid") if isinstance(record, dict) else None
    if type(pid) is not int or pid <= 1:
        msg = "missing or malformed bubblewrap info record (invalid init pid)"
        raise ConfinementDeniedError(msg)
    return pid


async def _wait_ready(control: socket.socket) -> None:
    loop = asyncio.get_running_loop()
    received = b""
    while len(received) < len(_READY):
        fragment = await loop.sock_recv(control, len(_READY) - len(received))
        received += fragment
        if not fragment or not _READY.startswith(received):
            msg = "bubblewrap gate exited or failed before READY"
            raise ConfinementDeniedError(msg)


async def _authorize(
    control: socket.socket, deadline: float, check_confirmation: Callable[[], None]
) -> None:
    # This checkpoint is before sending *any* bytes. A fresh socket has room
    # for the small token, so there is no await between the checks and send.
    await asyncio.sleep(0)
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError
    check_confirmation()
    if control.send(_GO) != len(_GO):
        msg = "short write authorizing the bubblewrap gate"
        raise ConfinementDeniedError(msg)


@dataclass
class _PayloadStatus:
    frame: bytearray = field(default_factory=bytearray)
    eof: bool = False
    denial: ConfinementDeniedError | None = None

    @property
    def complete(self) -> bool:
        return self.eof or len(self.frame) > _STATUS_BYTES

    @property
    def exec_errno(self) -> int | None:
        if len(self.frame) == _STATUS_BYTES and self.frame.startswith(b"E"):
            value = int.from_bytes(self.frame[1:], "big", signed=True)
            if value > 0:
                return value
        return None

    def read(self, control: socket.socket) -> None:
        # Do not suspend between consuming bytes and recording a denial.
        part = control.recv(_STATUS_BYTES + 1 - len(self.frame))
        self.eof = not part
        self.frame.extend(part)
        if self.frame.startswith(b"E") and (self.complete or len(self.frame) == _STATUS_BYTES):
            if (value := self.exec_errno) is None:
                self.denial = ConfinementDeniedError(
                    "authorized shell returned an invalid exec-error frame"
                )
            elif self.denial is None:
                self.denial = ConfinementDeniedError(
                    f"authorized program did not execute: {os.strerror(value)}"
                )


async def _read_payload_status(
    control: socket.socket, status: _PayloadStatus, observe_status: Callable[[], None]
) -> int:
    while not status.complete:
        try:
            status.read(control)
        except BlockingIOError:
            await _readable(control.fileno())
        else:
            observe_status()
    if status.denial is not None:
        raise status.denial
    if len(status.frame) != _STATUS_BYTES:
        msg = "authorized shell did not return an exact payload wait status"
        raise ConfinementError(msg)
    kind = status.frame[0]
    value = int.from_bytes(status.frame[1:], "big", signed=True)
    if kind != ord("S") or not -signal.NSIG < value <= _MAX_EXIT_STATUS:
        msg = "authorized shell returned an invalid status frame"
        raise ConfinementError(msg)
    return value


async def _poll_init_exit(fd: int) -> None:
    """Independent of the asyncio selector, using the same owned pidfd."""
    poll = select.poll()
    poll.register(fd, select.POLLIN | select.POLLHUP)
    while True:
        if any(events & (select.POLLIN | select.POLLHUP) for _, events in poll.poll(0)):
            return
        await asyncio.sleep(0.01)  # Poll a kernel descriptor, not an Event.


async def _confirm_init_by_poll(fd: int, report_failure: Callable[[Exception], None]) -> None:
    # Never report completion or close the pidfd without proof of exit.
    first_poll_error = True
    while True:
        try:
            await _poll_init_exit(fd)
        except Exception as exc:
            if first_poll_error:
                report_failure(exc)
                first_poll_error = False
            await asyncio.sleep(0.01)
        else:
            return


async def _watch_init(
    fd: int, report_failure: Callable[[Exception], None], started: asyncio.Event
) -> None:
    # _readable registers with the event loop before its first suspension.
    # Waking our owner here ensures registration has been attempted before GO.
    started.set()
    try:
        await _readable(fd)
    except Exception as exc:
        report_failure(exc)
        await _confirm_init_by_poll(fd, report_failure)


async def _confirm_reaped(child: asyncio.subprocess.Process) -> None:
    # The transport's returncode is set by the actual child-reaping watcher.
    while child.returncode is None:  # noqa: ASYNC110 - independently observe the reap
        await asyncio.sleep(0.01)


async def _watch_reap(
    child: asyncio.subprocess.Process, report_failure: Callable[[Exception], None]
) -> None:
    try:
        await child.wait()
    except Exception as exc:
        report_failure(exc)
        await _confirm_reaped(child)


async def _watch_pipe(
    output: _Output,
    reader: asyncio.StreamReader,
    chunks: list[str],
    report_failure: Callable[[Exception], None],
) -> None:
    try:
        await output.drain(reader, chunks)
    except Exception as exc:
        report_failure(exc)
    await _discard_to_eof(reader, report_failure)


async def _discard_to_eof(
    reader: asyncio.StreamReader, report_failure: Callable[[Exception], None]
) -> None:
    # A persistent I/O error is not evidence of EOF: fail closed by waiting.
    first_read_error = True
    while not reader.at_eof():
        try:
            await reader.read(8192)
        except Exception as exc:
            if first_read_error:
                report_failure(exc)
                first_read_error = False
            await asyncio.sleep(0.01)


def _verify_init_origin(pid: int, outer_pid: int) -> None:
    # Reject a stale/reused child PID rather than signal an unrelated
    # process. bwrap may have intermediate parent processes.
    if pid == outer_pid:
        msg = "bubblewrap info PID refers to the outer supervisor"
        raise ConfinementDeniedError(msg)
    parent = pid
    visited: set[int] = set()
    while parent != outer_pid:
        visited.add(parent)
        status = Path(f"/proc/{parent}/status").read_text()
        if parent == pid:
            ns = re.search(r"^NSpid:[ \t]+(.+)$", status, re.MULTILINE)
            if ns is None or ns[1].split()[-1:] != ["1"]:
                msg = "bubblewrap info PID is not a namespace init"
                raise ConfinementDeniedError(msg)
        match = re.search(r"^PPid:[ \t]+([0-9]+)$", status, re.MULTILINE)
        parent = int(match[1]) if match is not None else 0
        if parent <= 1 or parent in visited:
            msg = "bubblewrap info PID is not a descendant of bwrap"
            raise ConfinementDeniedError(msg)


def _open_init_pidfd(pid: int, outer_pid: int) -> int:
    fd = os.pidfd_open(pid)
    try:
        _verify_init_origin(pid, outer_pid)
    except BaseException:
        os.close(fd)
        raise
    return fd


@dataclass
class _LaunchOwnership:
    # Once spawn starts, no placeholder can be removed until teardown has
    # been confirmed (or spawn was known to have failed).
    needs_confirmation: bool = False


_POSITIVE_PROBE_ERROR = "bubblewrap gate probe did not complete successfully"
_NEGATIVE_PROBE_ERROR = (
    "bubblewrap gate did not report ENOENT for a missing executable; "
    "synchronous posix_spawn exec errors are required"
)


@dataclass
class _ProbeVerdict:
    # Never count probe authorization as a payload launch. Only a known
    # capability failure can affect the dispatch's observed mode.
    negative: bool = False
    failure: ConfinementError | None = None

    def fail(self, failure: ConfinementError) -> None:
        if self.failure is None:
            self.failure = failure

    @property
    def response_error(self) -> str:
        return _NEGATIVE_PROBE_ERROR if self.negative else _POSITIVE_PROBE_ERROR

    def expects_exec_error(self, status: _PayloadStatus, exc: BaseException) -> bool:
        return self.negative and exc is status.denial and status.exec_errno == errno.ENOENT

    def observe_status(self, status: _PayloadStatus) -> None:
        # A prefix inconsistent with the expected frame can never pass, even
        # if the read is interrupted while the control socket is still open.
        expected = b"E" + errno.ENOENT.to_bytes(4, "big") if self.negative else b"S\0\0\0\0"
        frame = bytes(status.frame)
        if not expected.startswith(frame) or (status.eof and frame != expected):
            failure = None if self.negative else status.denial
            self.fail(failure or ConfinementUnavailableError(self.response_error))


async def _supervise(
    bwrap: Path,
    options: Sequence[str],
    gate_argv: Sequence[str],
    deadline: float,
    record: CallModeRecord | _ProbeVerdict,
    ownership: _LaunchOwnership,
    *,
    status: _PayloadStatus | None = None,
) -> LaunchResult:
    output = _Output()
    status = status if status is not None else _PayloadStatus()
    released = timed_out = False
    exit_code: int | None = None
    init_fd: int | None = None
    spawn: asyncio.Task[asyncio.subprocess.Process] | None = None
    proc: asyncio.subprocess.Process | None = None
    witnesses: dict[asyncio.Task[None], Callable[[], Coroutine[object, object, None]]] = {}
    lost_witness = tearing_down = False
    failures: list[Exception] = []
    confirmation_error: ConfinementError | None = None
    info_r = info_w = None
    control, gate = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

    def report_witness_failure(exc: Exception) -> None:
        nonlocal confirmation_error
        if not failures:
            if not released and not tearing_down:
                confirmation_error = ConfinementDeniedError(
                    f"bubblewrap setup lost a required confirmation watcher: {exc}"
                )
            else:
                msg = f"shell confirmation reported an error: {exc}"
                confirmation_error = ConfinementError(msg)
            confirmation_error.__cause__ = exc
            # Report here, not after the witness or its recovery is joined.
            record.fail(confirmation_error)
        failures.append(exc)

    def check_confirmation() -> None:
        if confirmation_error is not None:
            raise confirmation_error

    def observe_status() -> None:
        if isinstance(record, _ProbeVerdict):
            record.observe_status(status)
        elif status.denial is not None:
            record.fail(status.denial)

    def close_spawn_fds() -> None:
        nonlocal info_w
        gate.close()
        if info_w is not None:
            os.close(info_w)
            info_w = None

    def watch(
        observation: Coroutine[object, object, None],
        recover: Callable[[], Coroutine[object, object, None]],
    ) -> None:
        witnesses[asyncio.create_task(observation)] = recover

    async def spawned() -> None:
        nonlocal proc
        if proc is None and spawn is not None:
            try:
                child = await asyncio.shield(spawn)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                # A shielded spawn can fail even after its owner is cancelled.
                ownership.needs_confirmation = False
                denial = ConfinementDeniedError(f"could not set up bubblewrap: {exc}")
                record.fail(denial)
                raise denial from exc
            proc = child
            close_spawn_fds()
            watch(_watch_reap(child, report_witness_failure), partial(_confirm_reaped, child))
            for reader, chunks in ((child.stdout, output.stdout), (child.stderr, output.stderr)):
                if reader is None:
                    msg = "bubblewrap output pipes are unavailable"
                    report_witness_failure(ConfinementError(msg))
                else:
                    watch(
                        _watch_pipe(output, reader, chunks, report_witness_failure),
                        partial(_discard_to_eof, reader, report_witness_failure),
                    )

    async def confirm() -> None:
        nonlocal lost_witness
        # Process.wait() on some asyncio transports can depend on a paused
        # pipe reaching EOF. Recover each lost witness without waiting for
        # the others. The tasks remain owned across deadline/cancellation.
        while witnesses:
            done, _ = await asyncio.wait(witnesses, return_when=asyncio.FIRST_COMPLETED)
            for waiter in done:
                recover = witnesses.pop(waiter)
                if waiter.cancelled():
                    lost_witness = True
                elif (failure := waiter.exception()) is not None:
                    if not isinstance(failure, Exception):
                        failure = ConfinementError(repr(failure))
                    report_witness_failure(failure)
                else:
                    continue
                witnesses[asyncio.create_task(recover())] = recover
        ownership.needs_confirmation = False
        if lost_witness:
            # Propagate only *after* every proof is joined. The outer finally
            # will close the pidfd and the caller's journal may be cleared.
            raise asyncio.CancelledError

    async def terminate_and_confirm() -> None:
        try:
            await spawned()
        except ConfinementDeniedError:
            # spawned() recorded the failure; there is no process to reap.
            return
        except asyncio.CancelledError:
            if spawn is None or not spawn.cancelled():
                raise
            # create_subprocess_exec owns cleanup if itself cancelled; the
            # unopened control channel cannot have authorized a payload.
            ownership.needs_confirmation = False
            raise
        if proc is None:
            return
        try:
            if init_fd is not None:
                signal.pidfd_send_signal(init_fd, signal.SIGKILL)
            elif proc.returncode is None:
                # No payload can have been authorized without a pidfd.
                proc.kill()
        except ProcessLookupError:
            pass
        except OSError as exc:
            # An unexpected signaling failure does not excuse missing proof.
            report_witness_failure(exc)
        await confirm()

    async def finish_teardown() -> None:
        cancellation = None
        while ownership.needs_confirmation:
            try:
                await _settle(terminate_and_confirm())
            except asyncio.CancelledError as exc:
                # The cleanup task itself can also be cancelled (loop
                # shutdown). Retry unfinished confirmation with a new owner.
                cancellation = exc
        if cancellation is not None:
            raise cancellation

    primary: BaseException | None = None
    try:
        try:
            async with asyncio.timeout_at(deadline):
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError  # noqa: TRY301 - same deadline as the async setup below
                control.setblocking(False)  # noqa: FBT003 - positional-only socket method
                info_r, info_w = os.pipe2(os.O_CLOEXEC)
                os.set_blocking(info_r, False)
                # Place --info-fd before the command, never among payload args.
                spawn = asyncio.create_task(
                    asyncio.create_subprocess_exec(
                        str(bwrap),
                        *options,
                        "--info-fd",
                        str(info_w),
                        "--",
                        *gate_argv,
                        stdin=gate.fileno(),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        pass_fds=(info_w,),
                        close_fds=True,
                        env={"PATH": "/usr/bin:/bin"},
                        cwd="/",
                    )
                )
                ownership.needs_confirmation = True
                await spawned()
                init_pid = await _read_info(info_r)
                os.close(info_r)
                info_r = None
                assert proc is not None  # noqa: S101 - populated by successful spawn
                init_fd = _open_init_pidfd(init_pid, proc.pid)
                started = asyncio.Event()
                watch(
                    _watch_init(init_fd, report_witness_failure, started),
                    partial(_confirm_init_by_poll, init_fd, report_witness_failure),
                )
                await started.wait()
                await _wait_ready(control)
                await _authorize(control, deadline, check_confirmation)
                released = True
                if isinstance(record, CallModeRecord):
                    record.launches += 1
                control.shutdown(socket.SHUT_WR)
                exit_code = await _read_payload_status(control, status, observe_status)
                await confirm()
        except TimeoutError as exc:
            if not released:
                denial = ConfinementDeniedError(
                    "bubblewrap setup deadline expired before authorization"
                )
                raise denial from exc
            timed_out = True
            if isinstance(record, _ProbeVerdict):
                record.fail(ConfinementUnavailableError(record.response_error))
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            if released:
                failure = ConfinementError(f"supervising the authorized shell failed: {exc}")
                if status.denial is not None:
                    record.fail(failure)
                    raise status.denial from exc
                raise failure from exc
            denial = ConfinementDeniedError(f"could not set up bubblewrap: {exc}")
            raise denial from exc
    except BaseException as exc:
        # A caller may already be handling an unrelated exception.
        primary = exc
        raise
    finally:
        tearing_down = True
        pending_error_eof = status.denial is not None and not status.complete
        # Synchronous failures reach the record before cancellation can win at
        # the teardown join. Suppress only the negative leg's expected exec error.
        if isinstance(primary, ConfinementError) and not (
            isinstance(record, _ProbeVerdict) and record.expects_exec_error(status, primary)
        ):
            record.fail(primary)
        if not pending_error_eof:
            control.close()  # EOF without the exact GO frame never authorizes.
        try:
            await finish_teardown()
        except asyncio.CancelledError as exc:
            for failure in failures:
                exc.add_note(f"shell confirmation: {failure!r}")
            raise
        finally:
            if pending_error_eof:
                # An error frame has all five bytes. Once the gate and outer
                # wrapper are gone, one read must find EOF or a trailing byte.
                try:
                    status.read(control)
                except OSError as exc:
                    status.denial = ConfinementDeniedError(
                        f"could not validate exec-error frame EOF: {exc}"
                    )
                    record.fail(status.denial)
                else:
                    observe_status()
                finally:
                    control.close()
            close_spawn_fds()
            if info_r is not None:
                os.close(info_r)
            if init_fd is not None and not ownership.needs_confirmation:
                os.close(init_fd)
        if status.denial is not None and primary is None:
            # A deadline interrupted EOF validation, not a running payload.
            for failure in failures:
                status.denial.add_note(f"shell confirmation: {failure!r}")
            raise status.denial
        if primary is None:
            check_confirmation()
        else:
            for failure in failures:
                primary.add_note(f"shell confirmation: {failure!r}")
    return LaunchResult(
        None if timed_out else exit_code,
        "".join(output.stdout),
        "".join(output.stderr),
        timed_out,
        output.truncated,
    )


# Cache successes only. Include the namespace profile as a separate lane for
# the same executable identity: shared-net success cannot prove isolated-net.
_PREFLIGHT_OK: set[tuple[Path, int, int, int, bool, tuple[_ExecutableIdentity, ...]]] = set()


async def _probe_bwrap(bwrap: Path, config: ConfinementConfig, verdict: _ProbeVerdict) -> None:
    """Actually run the real flags and the same gate, without host grants."""
    base = _base_mounts()
    binds = tuple(_host_bind(m.target, directory=True) for m in base if m.option == "--ro-bind")
    _check_trusted_gate(base, binds)
    probe_config = ConfinementConfig(state_dir=config.state_dir, share_net=config.share_net)
    args = MountPlan(base, (), (), (), (), Path("/")).render(probe_config)
    result = await _supervise(
        bwrap,
        args,
        _gate_argv((*_SHELL_EXEC, "true")),
        asyncio.get_running_loop().time() + _PREFLIGHT_TIMEOUT,
        verdict,
        _LaunchOwnership(),
    )
    if result.exit_code != 0:
        verdict.fail(ConfinementUnavailableError(_POSITIVE_PROBE_ERROR))
    if verdict.failure is not None:
        raise verdict.failure

    # This probe has a fresh /tmp with no host grants. If libc instead starts
    # a child that exits 127, the gate reports S, not E, and is unsuitable.
    missing = f"{_PRIVATE_TMP}/nemoir-probe-missing"
    status = _PayloadStatus()
    verdict.negative = True
    try:
        await _supervise(
            bwrap,
            args,
            _gate_argv((missing,)),
            asyncio.get_running_loop().time() + _PREFLIGHT_TIMEOUT,
            verdict,
            _LaunchOwnership(),
            status=status,
        )
    except ConfinementError as exc:
        if verdict.failure is None and status.eof and verdict.expects_exec_error(status, exc):
            return
        failure = verdict.failure or ConfinementUnavailableError(_NEGATIVE_PROBE_ERROR)
        verdict.fail(failure)
        if failure is exc:
            raise
        raise failure from exc
    failure = verdict.failure or ConfinementUnavailableError(_NEGATIVE_PROBE_ERROR)
    verdict.fail(failure)
    raise failure


async def require_bwrap_available(
    selection: BwrapSelection,
    config: ConfinementConfig,
    grants: Sequence[Path],
    *,
    mode: CallModeRecord | None = None,
) -> None:
    bwrap = selection.require()
    verdict = _ProbeVerdict()
    try:
        _, info = selection.checked()
        # The probe invokes a host executable; do not run a grant-owned file.
        _check_bwrap_location(bwrap, config, grants)
        base = _base_mounts()
        binds = tuple(_host_bind(m.target, directory=True) for m in base if m.option == "--ro-bind")
        gate_identity = _check_trusted_gate(base, binds)
        key = (bwrap, info.st_dev, info.st_ino, info.st_mtime_ns, config.share_net, gate_identity)
        if key not in _PREFLIGHT_OK:
            await _probe_bwrap(bwrap, config, verdict)
            _PREFLIGHT_OK.add(key)
    except asyncio.CancelledError:
        if mode is not None and verdict.failure is not None:
            msg = f"bubblewrap preflight failed for {bwrap}: {verdict.failure.message}"
            mode.fail(ConfinementDeniedError(msg))
        raise
    except ConfinementError as exc:
        msg = f"bubblewrap preflight failed for {bwrap}: {exc.message}"
        raise ConfinementUnavailableError(msg) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        msg = f"bubblewrap preflight failed for {bwrap}: {exc}"
        raise ConfinementUnavailableError(msg) from exc


async def _run_legacy(
    *,
    use_shell: bool,
    trailing: Sequence[str],
    cwd: Path,
    deadline: float,
    environment: Mapping[str, str] | None,
) -> LaunchResult:
    """Explicit host opt-out only; preserve the old shell ABI and behavior."""
    seconds = deadline - asyncio.get_running_loop().time()
    try:
        if use_shell:
            proc = await asyncio.create_subprocess_shell(
                trailing[0],
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        else:
            proc = await asyncio.create_subprocess_exec(
                *trailing,
                cwd=cwd,
                env={**os.environ, **environment} if environment else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
    except OSError as exc:
        msg = f"failed to spawn process: {exc}"
        raise RuntimeError(msg) from exc
    timed_out = False
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=seconds)
    except TimeoutError:
        timed_out = True
        proc.kill()
        try:
            stdout_bytes, stderr_bytes = await proc.communicate()
        except Exception:
            stdout_bytes, stderr_bytes = b"", b""
    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    size = len(stdout) + len(stderr)
    if size > _OUTPUT_LIMIT:
        ratio = _OUTPUT_LIMIT / size
        stdout = stdout[: int(len(stdout) * ratio)]
        stderr = stderr[: int(len(stderr) * ratio)]
    return LaunchResult(
        None if timed_out else proc.returncode, stdout, stderr, timed_out, size > _OUTPUT_LIMIT
    )


@dataclass
class RunConfinement:
    """Ownership shared by every stage visit and dispatch in one live run."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    journal: PlaceholderJournal | None = None
    selection: BwrapSelection | None = None
    blocked: ConfinementError | None = None

    @classmethod
    def start(
        cls,
        config: ConfinementConfig,
        grants: Sequence[Path],
        selection: BwrapSelection | None = None,
    ) -> RunConfinement:
        if config.mode == "off":
            return cls()
        try:
            state_dir = config.resolve_state_dir()
            _inspect(state_dir)
            for path in declared_exposed_roots(config, grants):
                if _overlaps(state_dir, Path(path).resolve()):
                    msg = f"journal state directory overlaps an exposed tree: {state_dir}"
                    raise _refuse(msg)
        except (OSError, RuntimeError) as exc:
            msg = f"cannot validate journal state directory: {exc}"
            raise _refuse(msg) from exc
        journal = PlaceholderJournal(state_dir)
        journal.recover()
        return cls(journal=journal, selection=selection)

    @property
    def unsafe(self) -> bool:
        return self.blocked is not None or (
            self.journal is not None and self.journal.outstanding is not None
        )

    def require_quiescent(self) -> None:
        if self.blocked is not None:
            msg = f"prior shell cleanup is unresolved: {self.blocked.message}"
            raise ConfinementError(msg) from self.blocked
        if self.journal is not None and (path := self.journal.outstanding) is not None:
            raise _unverified(path)

    def latch(self, exc: ConfinementError) -> None:
        if self.blocked is None:
            self.blocked = exc

    def launcher(self, plan: StageConfinementPlan, record: CallModeRecord) -> ConfinedLauncher:
        return ConfinedLauncher(plan, record, self.lock, run=self)


class ConfinedLauncher:
    def __init__(
        self,
        plan: StageConfinementPlan,
        mode: CallModeRecord,
        lock: asyncio.Lock,
        *,
        run: RunConfinement | None = None,
    ) -> None:
        self._plan = plan
        self._lock = lock
        self._run = run if run is not None else RunConfinement(lock=lock)
        self._journal = self._run.journal
        self._selection = self._run.selection
        self._revoked = False
        self._tasks: set[asyncio.Task[LaunchResult]] = set()
        self._mode = mode

    @property
    def observed_mode(self) -> ObservedMode:
        return self._mode.mode

    @classmethod
    def standalone(cls, cwd: Path) -> ConfinedLauncher:
        plan = StageConfinementPlan(ConfinementConfig(), (cwd,))
        return cls(plan, CallModeRecord(), asyncio.Lock())

    def run(
        self, command: str, *, cwd: Path, deadline: float
    ) -> Coroutine[object, object, LaunchResult]:
        """Submit a command with an absolute asyncio-loop deadline (in seconds)."""
        return self._submit((command,), cwd, deadline, (), use_shell=True)

    def run_trusted(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        deadline: float,
        ro_binds: Sequence[Path] = (),
        env: Mapping[str, str] | None = None,
    ) -> Coroutine[object, object, LaunchResult]:
        """Submit a host adapter's fixed argv, not a shell command.

        Model-chosen values must never flow into argv, ro_binds or env. Extra
        environment is supplied to the program itself only after authorization.
        """
        return self._submit(argv, cwd, deadline, ro_binds, use_shell=False, environment=env)

    @staticmethod
    def _trusted_args(argv: Sequence[str]) -> tuple[str, ...]:
        parts = tuple(argv)
        if not parts or isinstance(argv, str) or not parts[0]:
            msg = "trusted launch requires nonempty argv with a program name"
            raise ValueError(msg)
        if any(
            not isinstance(arg, str) or "\0" in arg for arg in cast("tuple[object, ...]", parts)
        ):
            msg = "trusted launch arguments must be strings without NULs"
            raise ValueError(msg)
        return parts

    @staticmethod
    def _trusted_environment(env: Mapping[str, str] | None) -> dict[str, str]:
        extra = dict(env) if env is not None else {}
        for name, value in cast("dict[object, object]", extra).items():
            if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None:
                msg = "invalid trusted adapter environment name"
                raise ValueError(msg)
            if not isinstance(value, str) or "\0" in value:
                msg = "trusted adapter environment values must be strings without NULs"
                raise ValueError(msg)
        return extra

    def _submit(
        self,
        trailing: Sequence[str],
        cwd: Path,
        deadline: float,
        ro_binds: Sequence[Path],
        *,
        use_shell: bool,
        environment: Mapping[str, str] | None = None,
    ) -> Coroutine[object, object, LaunchResult]:
        binding = _SHELL_CALL.get()
        calling_record = binding.record if binding is not None else None
        accepted = not self._revoked and (calling_record is None or calling_record is self._mode)
        if calling_record is not None:
            calling_record.incomplete_launches += 1
        elif accepted:  # Unbound launchers (e.g. standalone use) use their own record.
            self._mode.incomplete_launches += 1
        return self._run_submission(
            trailing,
            cwd,
            deadline,
            ro_binds,
            accepted=accepted,
            use_shell=use_shell,
            environment=environment,
        )

    async def _run_submission(
        self,
        trailing: Sequence[str],
        cwd: Path,
        deadline: float,
        ro_binds: Sequence[Path],
        *,
        accepted: bool,
        use_shell: bool,
        environment: Mapping[str, str] | None,
    ) -> LaunchResult:
        if not accepted or self._revoked:
            msg = "shell launcher is no longer active"
            raise ConfinementError(msg)
        if not use_shell:
            try:
                trailing = self._trusted_args(trailing)
                environment = self._trusted_environment(environment)
                ro_binds = tuple(Path(bind) for bind in ro_binds)
            except (AttributeError, TypeError, ValueError) as exc:
                if self._plan.config.mode == "off":
                    raise
                denial = ConfinementDeniedError(str(exc))
                self._mode.fail(denial)
                raise denial from exc
        task = asyncio.create_task(
            self._launch(
                trailing, cwd, deadline, ro_binds, use_shell=use_shell, environment=environment
            )
        )
        self._tasks.add(task)
        try:
            result = await task
        finally:
            self._tasks.discard(task)
        self._mode.incomplete_launches -= 1
        return result

    async def aclose(self) -> None:
        """Revoke the capability and confirm any launch a host handler left active."""
        # Submissions without a task are already counted and cannot start after this.
        self._revoked = True
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await _settle(asyncio.gather(*tasks, return_exceptions=True))

    async def _launch(
        self,
        trailing: Sequence[str],
        cwd: Path,
        deadline: float,
        ro_binds: Sequence[Path],
        *,
        use_shell: bool,
        environment: Mapping[str, str] | None,
    ) -> LaunchResult:
        if self._plan.config.mode == "off":
            # Do not resolve bwrap or inspect confinement paths in this mode.
            async with self._lock:
                return await _run_legacy(
                    use_shell=use_shell,
                    trailing=trailing,
                    cwd=cwd,
                    deadline=deadline,
                    environment=environment,
                )
        if deadline <= asyncio.get_running_loop().time():
            msg = "shell launch deadline expired before mount validation"
            denial = ConfinementDeniedError(msg)
            self._mode.fail(denial)
            raise denial
        try:
            # A launch that expires waiting for another call has not run a payload.
            async with asyncio.timeout_at(deadline):
                await self._lock.acquire()
            try:
                self._run.require_quiescent()
                selection = self._selection or BwrapSelection.resolve(self._plan.config)
                bwrap, _ = selection.checked()
                state_dir = self._journal.state_dir if self._journal is not None else None
                mount_plan = _build_mount_plan(
                    self._plan, cwd, ro_binds, bwrap, state_dir=state_dir
                )
                args = mount_plan.render(self._plan.config)
                payload_env = _host_environment(self._plan.config)
                payload_env["PWD"] = str(mount_plan.cwd)
                if environment:
                    payload_env.update(environment)
                argv = (*_SHELL_EXEC, *trailing) if use_shell else trailing
                # Custom adapters and standalone callers may not have run preflight.
                async with asyncio.timeout_at(deadline):
                    if asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError
                    await require_bwrap_available(
                        selection, self._plan.config, mount_plan.grants, mode=self._mode
                    )
                return await self._run_mounted(
                    bwrap,
                    args,
                    mount_plan.placeholders,
                    _gate_argv(argv, cwd=mount_plan.cwd, environment=payload_env),
                    deadline,
                )
            finally:
                self._lock.release()
        except ConfinementUnavailableError as exc:
            denial = ConfinementDeniedError(exc.message)
            self._mode.fail(denial)
            raise denial from exc
        except TimeoutError as exc:
            denial = ConfinementDeniedError("shell launch deadline expired before authorization")
            self._mode.fail(denial)
            raise denial from exc
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            denial = _refuse(str(exc) or "shell launch deadline expired")
            self._mode.fail(denial)
            raise denial from exc
        except ConfinementError as exc:
            self._mode.fail(exc)
            raise

    async def _run_mounted(
        self,
        bwrap: Path,
        args: Sequence[str],
        placeholders: Sequence[Path],
        gate_argv: Sequence[str],
        deadline: float,
    ) -> LaunchResult:
        journal = self._journal
        if placeholders and journal is None:
            msg = "publication placeholder requires the runtime journal"
            raise _refuse(msg)
        created: list[Path] = []
        ownership = _LaunchOwnership()
        interrupted: asyncio.CancelledError | None = None
        try:
            if journal is not None:
                for path in placeholders:
                    try:
                        journal.create(path)
                    except ConfinementError as exc:
                        msg = f"could not prepare publication placeholder {path}: {exc}"
                        denial = ConfinementDeniedError(msg)
                        self._mode.fail(denial)
                        raise denial from exc
                    created.append(path)
            return await _supervise(bwrap, args, gate_argv, deadline, self._mode, ownership)
        except asyncio.CancelledError as exc:
            interrupted = exc
            raise
        finally:
            if ownership.needs_confirmation:
                failure = ConfinementError("shell teardown has no exit confirmation")
                self._run.latch(failure)
                self._mode.fail(failure)
                if interrupted is not None:
                    interrupted.add_note(str(failure))
            elif journal is not None:
                try:
                    for path in reversed(created):
                        journal.remove(path)
                except ConfinementError as exc:
                    self._run.latch(exc)
                    if interrupted is None:
                        raise
                    self._mode.fail(exc)
                    interrupted.add_note(str(exc))
