"""``nm1`` canonical ``source_tree`` subject snapshots (spec §8.2.1).

``nm1`` is the frozen W1 canonicalizer for subject versions. It defines the
pattern dialect (``*`` matches within one path segment, ``**`` matches whole
path segments), the byte-exact relative-path rules, entry ordering, the
optional executable-bit classification, and the manifest that is serialized
with RFC 8785 before hashing.

The generated runtime, never model or verifier code, creates snapshots. This
module is the Python side of the shared identity implementation (the Rust
counterpart lives in ``compiler/crates/nemoir-ir/src/nm1.rs``); both must
reproduce the frozen vectors in
``docs/submission/fixtures/nm1-golden-vectors.json`` byte-for-byte.

Snapshot capture (:func:`capture_source_tree`) reads each file once with
``O_NOFOLLOW`` and keeps the exact bytes it hashed, so the subject version and
the materialized verifier sandbox cannot diverge through a replacement-symlink
file read or a later live-tree mutation. Traversal itself is
directory-descriptor based (``scandir(fd)`` plus ``openat``-style opens with
``dir_fd``), so a parent-directory swap cannot redirect a read: every entry
below the trusted root is opened relative to the descriptor of the directory
that was actually listed. After the walk, each scanned directory's path is
re-resolved and its identity compared with the descriptor that was read, so a
parent-directory swap that lands during the scan fails closed (``NIR-EC013``)
instead of being accepted under the old mapping. File reads use
``O_NONBLOCK`` so a regular file replaced by a FIFO between the listing and
the open is rejected by the descriptor-type check instead of blocking.
Platforms without ``O_NOFOLLOW``/``O_NONBLOCK``/``O_DIRECTORY`` and
directory-fd support fail closed rather than silently falling back to a
path-based scan.

Deliberate W1 limits (spec §8.1): only the ``source_tree`` provider kind is
implemented (``file`` is optional W1 work), ``symlinks`` must be ``reject``
because ``nm1`` has no ``follow_internal``, and any filesystem object that is
neither a regular file nor a directory fails the scan closed. A scan walks
every directory under the root, including directories matched by no pattern,
so an unsupported entry is never silently skipped.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NoReturn, cast

from nemoir_runtime.canonical import hash_record, sha256_tag, to_canonical_bytes
from nemoir_runtime.errors import WorkflowValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

SUBJECT_SCHEMA_ID = "agent-workflow.subject/v1"
CANONICALIZER_NM1 = "nm1"

_DIAGNOSTIC_INVALID = "NIR-EC009"
_DIAGNOSTIC_SCAN = "NIR-EC013"

_UNDEFINED_METACHARACTERS = frozenset("?[]{}")
_EXECUTABLE_BITS = 0o111
_DIGEST_PREFIX = "sha256:"
_DIGEST_PREFIX_LENGTH = len(_DIGEST_PREFIX)
_DIGEST_HEX_LENGTH = 64
_CONTENT_DIGEST_LENGTH = _DIGEST_PREFIX_LENGTH + _DIGEST_HEX_LENGTH
_READ_CHUNK = 1 << 20

# Directory-fd primitives captured at import: the capability check below keys
# into ``os.supports_dir_fd``/``os.supports_fd``, whose membership is by these
# exact function objects. Capturing them keeps the platform check honest even
# when a test patches ``os.scandir``/``os.open`` to inject a race.
_OPEN = os.open
_SCANDIR = os.scandir

# Serialized IR `subject_providers[]` fields (spec §1.2). `path` may be null
# (or omitted by serde) for `source_tree`; every other field is required.
_IR_PROVIDER_FIELDS = frozenset(
    {
        "provider_id",
        "kind",
        "root_id",
        "path",
        "include",
        "exclude",
        "symlinks",
        "modes",
        "canonicalizer_version",
    }
)
_IR_PROVIDER_REQUIRED_FIELDS = _IR_PROVIDER_FIELDS - {"path"}


class Nm1Error(Exception):
    """Failure from ``nm1`` validation, canonicalization, or snapshot scanning.

    ``diagnostic`` is the stable ``NIR`` code the runtime reports
    (``NIR-EC009`` for malformed declarations, ``NIR-EC013`` for scan-time and
    canonicalization failures; spec §6).
    """

    def __init__(self, diagnostic: str, message: str) -> None:
        super().__init__(f"{diagnostic} {message}")
        self.diagnostic = diagnostic
        self.message = message


def _invalid(message: str) -> NoReturn:
    raise Nm1Error(_DIAGNOSTIC_INVALID, message)


def _scan(message: str) -> NoReturn:
    raise Nm1Error(_DIAGNOSTIC_SCAN, message)


@dataclass(frozen=True)
class SubjectProvider:
    """A declared subject provider restricted to the W1 ``nm1`` surface.

    This is the runtime view of one serialized IR ``subject_providers[]``
    entry (spec §1.2); :meth:`from_ir_json` is the only mapping from the wire
    shape, so the runtime never grows a second schema.
    """

    provider_id: str
    root_id: str
    include: tuple[str, ...]
    kind: str = "source_tree"
    path: str | None = None
    exclude: tuple[str, ...] = ()
    symlinks: str = "reject"
    modes: str = "exclude"
    canonicalizer_version: str = "nm1"

    @classmethod
    def from_ir_json(cls, data: Mapping[str, Any]) -> SubjectProvider:
        """Build the provider from a serialized IR ``subject_providers[]`` entry.

        The IR is the wire schema; this maps it onto the runtime dataclass
        without inventing a second representation. The lowering already
        applies provider defaults, so every field except ``path`` is required
        and the full field set is validated. Unlike the Rust IR struct, which
        ignores unknown fields, this mapping rejects them: consuming untrusted
        serialized IR fails closed. Shape violations raise :class:`Nm1Error`
        with ``NIR-EC009``.
        """
        if not isinstance(data, Mapping):  # type: ignore[reportUnnecessaryIsInstance] - guards untrusted JSON
            _invalid(f"subject provider must be an object, got {type(data).__name__}")
        supplied = {str(key) for key in data}
        unknown = sorted(supplied - _IR_PROVIDER_FIELDS)
        if unknown:
            _invalid(f"subject provider has unknown field(s): {', '.join(unknown)}")
        missing = sorted(_IR_PROVIDER_REQUIRED_FIELDS - supplied)
        if missing:
            _invalid(f"subject provider is missing field(s): {', '.join(missing)}")

        provider_id = _require_string(data, "provider_id")
        root_id = _require_string(data, "root_id")
        kind = _require_string(data, "kind")
        symlinks = _require_string(data, "symlinks")
        modes = _require_string(data, "modes")
        canonicalizer_version = _require_string(data, "canonicalizer_version")
        include = _require_string_list(data, "include")
        exclude = _require_string_list(data, "exclude")
        path_value = data.get("path")
        path: str | None
        if path_value is None:
            path = None
        elif isinstance(path_value, str):
            path = path_value
        else:
            msg = (
                f"subject provider 'path' must be a string or null, got {type(path_value).__name__}"
            )
            _invalid(msg)

        provider = cls(
            provider_id=provider_id,
            root_id=root_id,
            include=include,
            kind=kind,
            path=path,
            exclude=exclude,
            symlinks=symlinks,
            modes=modes,
            canonicalizer_version=canonicalizer_version,
        )
        validate_provider(provider)
        return provider


def _require_string(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        _invalid(f"subject provider '{field}' must be a string, got {type(value).__name__}")
    return value


def _require_string_list(data: Mapping[str, Any], field: str) -> tuple[str, ...]:
    value = data.get(field)
    if not isinstance(value, (list, tuple)):
        _invalid(f"subject provider '{field}' must be a list of strings")
    items: list[str] = []
    for item in cast("list[object] | tuple[object, ...]", value):
        if not isinstance(item, str):
            _invalid(f"subject provider '{field}' must contain only strings")
        items.append(item)
    return tuple(items)


def resolve_provider_root(
    provider: SubjectProvider,
    roots: Mapping[str, str | os.PathLike[str]],
) -> Path:
    """Resolve a provider's logical ``root_id`` through trusted host configuration.

    A workflow can only name a logical root; the absolute host path is
    supplied by the host and is never part of the subject digest (spec §8.1,
    execution plan §3.5). An undeclared root id or a relative path fails
    closed with :class:`WorkflowValidationError` before any scan runs, so a
    workflow value can never manufacture or replace a root mapping.
    """
    declared = roots.get(provider.root_id)
    if declared is None:
        msg = (
            f"subject provider '{provider.provider_id}' declares root id "
            f"'{provider.root_id}' that trusted host configuration does not map"
        )
        raise WorkflowValidationError(msg)
    root = Path(declared)
    if not root.is_absolute():
        msg = f"trusted host root '{provider.root_id}' must be an absolute path, got {declared!r}"
        raise WorkflowValidationError(msg)
    return root


@dataclass(frozen=True)
class Nm1Entry:
    """One selected file supplied to the canonicalizer.

    ``size`` and ``content_sha256`` describe the same bytes; use
    :meth:`Nm1Entry.from_bytes` unless they were computed while reading.
    """

    path: str
    size: int
    content_sha256: str
    executable: bool = False

    @classmethod
    def from_bytes(cls, path: str, content: bytes, *, executable: bool = False) -> Nm1Entry:
        """Build an entry from raw bytes, computing size and content digest."""
        return cls(
            path=path,
            size=len(content),
            content_sha256=sha256_tag(content),
            executable=executable,
        )


def _is_windows_drive_prefixed(value: str) -> bool:
    head = value[:1]
    return bool(head) and value[1:2] == ":" and head.isascii() and head.isalpha()


def validate_path(value: str) -> None:
    """``nm1`` path rules (spec §8.2.1 rule 2).

    Single-line UTF-8, relative, ``/``-separated, with no empty, ``.`` or
    ``..`` segments. Raises :class:`Nm1Error` with ``NIR-EC009``.
    """
    if "\0" in value or "\n" in value or "\r" in value:
        _invalid("path must be a single-line UTF-8 string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        _invalid("path must be a single-line UTF-8 string")
    if _is_windows_drive_prefixed(value):
        _invalid(f"path '{value}' must be relative to the provider root")
    if "\\" in value:
        _invalid(f"path '{value}' must use '/' separators")
    if value.startswith("/"):
        _invalid(f"path '{value}' must be relative to the provider root")
    if value.endswith("/"):
        _invalid(f"path '{value}' must not end with '/'")
    if any(segment in ("", ".", "..") for segment in value.split("/")):
        _invalid(f"path '{value}' must not contain empty, '.' or '..' segments")


def validate_pattern(pattern: str) -> None:
    """``nm1`` pattern rules (spec §8.2.1 rules 1-2).

    A non-empty single-line UTF-8 string with ``/`` separators, only the
    defined metacharacter, and no absolute, drive-prefixed, or
    traversal-escape shape. Raises :class:`Nm1Error` with ``NIR-EC009``.
    """
    if not pattern:
        _invalid("pattern must be non-empty")
    if "\0" in pattern or "\n" in pattern or "\r" in pattern:
        _invalid("pattern must be a single-line UTF-8 string")
    try:
        pattern.encode("utf-8")
    except UnicodeEncodeError:
        _invalid("pattern must be a single-line UTF-8 string")
    undefined = sorted(set(pattern) & _UNDEFINED_METACHARACTERS)
    if undefined or "\\" in pattern:
        character = undefined[0] if undefined else "\\"
        _invalid(f"pattern '{pattern}' uses undefined metacharacter '{character}'")
    if _is_windows_drive_prefixed(pattern) or pattern.startswith("/"):
        _invalid(f"pattern '{pattern}' must be relative to the provider root")
    if pattern.endswith("/"):
        _invalid(f"pattern '{pattern}' must not end with '/'")
    if any(segment == ".." for segment in pattern.split("/")):
        _invalid(f"pattern '{pattern}' must not traverse outside the provider root")
    if any(segment in ("", ".") for segment in pattern.split("/")):
        _invalid(f"pattern '{pattern}' must not contain empty or '.' segments")


def _segment_matches(pattern: bytes, name: bytes) -> bool:
    """Wildcard match for one path segment: ``*`` matches zero or more bytes."""
    pattern_index = 0
    name_index = 0
    star_pattern_index: int | None = None
    star_name_index = 0
    while name_index < len(name):
        if pattern_index < len(pattern) and pattern[pattern_index : pattern_index + 1] == b"*":
            star_pattern_index = pattern_index
            star_name_index = name_index
            pattern_index += 1
        elif pattern_index < len(pattern) and pattern[pattern_index] == name[name_index]:
            pattern_index += 1
            name_index += 1
        elif star_pattern_index is not None:
            pattern_index = star_pattern_index + 1
            star_name_index += 1
            name_index = star_name_index
        else:
            return False
    while pattern_index < len(pattern) and pattern[pattern_index : pattern_index + 1] == b"*":
        pattern_index += 1
    return pattern_index == len(pattern)


def _matches_unchecked(pattern: str, path: str) -> bool:
    segments = pattern.split("/")
    parts = path.split("/")
    reachable = [False] * (len(parts) + 1)
    reachable[0] = True
    for segment in segments:
        nxt = [False] * (len(parts) + 1)
        if segment == "**":
            nxt[0] = reachable[0]
            for index in range(1, len(parts) + 1):
                nxt[index] = reachable[index] or nxt[index - 1]
        else:
            encoded = segment.encode("utf-8")
            for index in range(1, len(parts) + 1):
                nxt[index] = reachable[index - 1] and _segment_matches(
                    encoded, parts[index - 1].encode("utf-8")
                )
        reachable = nxt
    return reachable[len(parts)]


def pattern_matches(pattern: str, path: str) -> bool:
    """Whether an ``nm1`` pattern matches a relative path.

    The pattern is validated first, so an ill-formed pattern raises
    :class:`Nm1Error` instead of matching by accident. Callers pass paths that
    have already passed :func:`validate_path`.
    """
    validate_pattern(pattern)
    return _matches_unchecked(pattern, path)


def is_selected(include: Iterable[str], exclude: Iterable[str], path: str) -> bool:
    """Whether ``path`` matches at least one include and no exclude pattern.

    Exclusion wins (spec §8.2.1 rule 1).
    """
    include_patterns = list(include)
    exclude_patterns = list(exclude)
    for pattern in (*include_patterns, *exclude_patterns):
        validate_pattern(pattern)
    included = any(_matches_unchecked(pattern, path) for pattern in include_patterns)
    excluded = any(_matches_unchecked(pattern, path) for pattern in exclude_patterns)
    return included and not excluded


def validate_provider(provider: SubjectProvider) -> None:
    """Validate one provider's full ``nm1`` shape (``NIR-EC009``).

    Public because the runtime re-checks a hand-built artifact's providers at
    the admission boundary, before a run starts: capture-time validation only
    runs when a verifier reaches its provider, so a run that exits before its
    verifier would otherwise never validate the shape.
    """
    if provider.kind != "source_tree":
        _invalid(
            f"canonicalizer '{CANONICALIZER_NM1}' supports only 'source_tree' providers, "
            f"got '{provider.kind}'"
        )
    if provider.canonicalizer_version != CANONICALIZER_NM1:
        _invalid(f"unsupported canonicalizer version '{provider.canonicalizer_version}'")
    if provider.symlinks != "reject":
        _invalid(f"canonicalizer '{CANONICALIZER_NM1}' does not implement 'follow_internal'")
    if provider.path is not None:
        _invalid("source_tree provider must not declare a path")
    if not provider.include:
        _invalid("provider include set must be non-empty")
    if not provider.provider_id or not provider.root_id:
        _invalid("provider id and root id must be non-empty")
    if provider.modes not in ("include", "exclude"):
        _invalid(f"unknown mode policy '{provider.modes}'")
    for pattern in (*provider.include, *provider.exclude):
        validate_pattern(pattern)


def _validate_content_digest(entry: Nm1Entry) -> None:
    digest = entry.content_sha256
    hex_digits = digest[_DIGEST_PREFIX_LENGTH : _DIGEST_PREFIX_LENGTH + _DIGEST_HEX_LENGTH]
    valid = (
        len(digest) == _CONTENT_DIGEST_LENGTH
        and digest.startswith(_DIGEST_PREFIX)
        and all(character in "0123456789abcdef" for character in hex_digits)
    )
    if not valid:
        _scan(f"entry '{entry.path}' content digest must be 'sha256:' plus 64 lowercase hex digits")


def select_entries(
    provider: SubjectProvider,
    entries: Iterable[Nm1Entry],
) -> tuple[Nm1Entry, ...]:
    """Validate, filter, sort, and de-duplicate entries for a provider.

    Applies exclusion-wins selection (spec §8.2.1 rule 1) and the canonical
    path order (rule 4). Malformed input raises ``NIR-EC009``; an empty
    selection or duplicate selected path raises ``NIR-EC013``.
    """
    validate_provider(provider)
    include = list(provider.include)
    exclude = list(provider.exclude)

    materialized = list(entries)
    for entry in materialized:
        validate_path(entry.path)
        _validate_content_digest(entry)

    selected = [entry for entry in materialized if is_selected(include, exclude, entry.path)]
    if not selected:
        _scan("snapshot selection is empty")
    selected.sort(key=lambda entry: entry.path.encode("utf-8"))
    for left, right in pairwise(selected):
        if left.path == right.path:
            _scan(f"duplicate selected path '{left.path}'")
    return tuple(selected)


def canonical_manifest(
    provider: SubjectProvider,
    entries: Iterable[Nm1Entry],
) -> dict[str, Any]:
    """Build the canonical manifest for a provider from the tree's files.

    Entries are validated, filtered by include/exclude precedence, sorted by
    path bytes, and classified with ``mode`` exactly when ``modes: include``.
    Malformed input is reported as ``NIR-EC009``; an empty selection and
    duplicate paths are ``NIR-EC013``.
    """
    validate_provider(provider)
    selected = select_entries(provider, entries)

    manifest_entries: list[dict[str, Any]] = []
    for entry in selected:
        manifest_entry: dict[str, Any] = {
            "path": entry.path,
            "kind": "file",
            "size": entry.size,
            "content_sha256": entry.content_sha256,
        }
        if provider.modes == "include":
            manifest_entry["mode"] = "exec" if entry.executable else "data"
        manifest_entries.append(manifest_entry)

    return {
        "schema": SUBJECT_SCHEMA_ID,
        "class_id": provider.provider_id,
        "provider_kind": provider.kind,
        "root_id": provider.root_id,
        "canonicalizer_version": provider.canonicalizer_version,
        "include": list(provider.include),
        "exclude": list(provider.exclude),
        "modes": provider.modes,
        "entries": manifest_entries,
    }


def canonical_manifest_bytes(provider: SubjectProvider, entries: Iterable[Nm1Entry]) -> bytes:
    """RFC 8785 bytes of the canonical manifest (spec §8.2.1 rule 6)."""
    return to_canonical_bytes(canonical_manifest(provider, entries))


def subject_version(provider: SubjectProvider, entries: Iterable[Nm1Entry]) -> str:
    """``subject_version = hash_record("agent-workflow.subject/v1", manifest)``."""
    return hash_record(SUBJECT_SCHEMA_ID, canonical_manifest(provider, entries))


@dataclass(frozen=True)
class SourceTreeCapture:
    """One immutable read of a resolved root.

    ``entries`` describes every regular file found (the fail-closed scan
    result); ``contents`` holds the exact bytes that were read and hashed,
    keyed by relative path. Snapshot creation selects from these bytes, so a
    live-tree mutation after the capture cannot change the subject version or
    the materialized sandbox.
    """

    provider: SubjectProvider
    entries: tuple[Nm1Entry, ...]
    contents: Mapping[str, bytes]


def read_regular_file_nofollow(
    path: str | os.PathLike[str],
    relative: str,
) -> tuple[bytes, int]:
    """Read a regular file without following a final-component symlink.

    The scan inspects each entry before opening it, but that check alone
    leaves a replacement window in which the entry can become a symlink.
    Snapshot creation is in the TCB, so the read itself refuses to follow a
    symlink (``O_NOFOLLOW``) and re-checks the opened descriptor's type with
    ``fstat``. The scan's own traversal anchors every read to the directory
    descriptor it listed (``_read_regular_file_at``); this path-based entry is
    the public single-file helper. Returns the bytes and the descriptor's
    ``st_mode``.

    Raises :class:`Nm1Error` with ``NIR-EC013`` when the platform cannot
    provide a no-follow read, the entry cannot be opened, or the opened
    descriptor is not a regular file.
    """
    return _read_regular_file_at(str(path), dir_fd=None, relative=relative, display=str(path))


def _read_regular_file_at(
    name: str,
    *,
    dir_fd: int | None,
    relative: str,
    display: str,
) -> tuple[bytes, int]:
    """Read one regular file, anchored to ``dir_fd`` when the scan has one.

    A non-``None`` ``dir_fd`` resolves ``name`` relative to the directory
    descriptor the traversal already holds, so a swap of an ancestor path
    cannot redirect the read; ``display`` is the path used in errors for the
    public helper. Only the final component is covered: a swap of the trusted
    root itself is host configuration, not a scanned entry.
    """
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        _scan(
            f"platform does not provide O_NOFOLLOW/O_NONBLOCK; cannot read '{relative}' fail-closed"
        )
    # ``O_NONBLOCK`` keeps a regular file that was replaced by a FIFO between
    # the listing and this open from blocking the scanner; the descriptor-type
    # check below then rejects it. It has no effect on regular-file reads.
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(name if dir_fd is not None else display, flags, dir_fd=dir_fd)
    except OSError as exc:
        _scan(f"cannot open file '{relative}': {exc}")
    try:
        mode = os.fstat(descriptor).st_mode
        if not stat.S_ISREG(mode):
            _scan(f"unsupported filesystem entry rejected by nm1: '{relative}'")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, _READ_CHUNK)
            if not chunk:
                break
            chunks.append(chunk)
    except OSError as exc:
        _scan(f"cannot read file '{relative}': {exc}")
    finally:
        os.close(descriptor)
    return b"".join(chunks), mode


def capture_source_tree(
    root: str | os.PathLike[str],
    provider: SubjectProvider,
) -> SourceTreeCapture:
    """Scan a resolved root once and capture the bytes of every regular file.

    Fails closed on any symlink, special file, encoding failure, unreadable
    directory, or a directory whose path mapping changed during the scan. The
    scan does not follow symlinks and does not prune directories by pattern:
    everything under the root is inspected so that an unsupported entry is
    reported instead of silently skipped. The caller selects paths with
    :func:`select_entries`; the captured bytes are the same bytes that were
    hashed, with no second read.

    The root path itself is resolved by trusted host configuration; ``nm1``
    rejects symlinks among the scanned entries, not a root that the host
    deliberately resolves to a directory.
    """
    entries, contents = _scan_tree(root, provider, capture=True)
    return SourceTreeCapture(
        provider=provider,
        entries=tuple(entries),
        contents=MappingProxyType(contents or {}),
    )


def scan_source_tree(root: str | os.PathLike[str], provider: SubjectProvider) -> list[Nm1Entry]:
    """Scan a resolved root and collect every regular file.

    Content is read once (see :func:`read_regular_file_nofollow`) and only the
    entries are returned; use :func:`capture_source_tree` when the bytes are
    needed for an immutable snapshot. Like capture, the scan fails closed when
    a directory's path mapping changed during the walk.
    """
    entries, _ = _scan_tree(root, provider, capture=False)
    return entries


def _scan_tree(
    root: str | os.PathLike[str],
    provider: SubjectProvider,
    *,
    capture: bool,
) -> tuple[list[Nm1Entry], dict[str, bytes] | None]:
    validate_provider(provider)
    _require_directory_fd_traversal()
    root_path = Path(root)
    root_fd = _open_root_directory(root_path)
    directories: dict[str, tuple[int, int]] = {}
    try:
        entries: list[Nm1Entry] = []
        contents: dict[str, bytes] | None = {} if capture else None
        _walk(root_fd, "", entries, contents, directories)
    finally:
        os.close(root_fd)
    _verify_directory_stability(root_path, directories)
    return entries, contents


def _verify_directory_stability(root: Path, directories: Mapping[str, tuple[int, int]]) -> None:
    """Fail closed if a scanned directory's path no longer resolves to it.

    The descriptor walk reads a coherent tree even when a parent directory is
    swapped mid-scan, but a version computed from a directory that is no
    longer reachable at the scanned path must not be accepted: the walk
    records every directory's ``(st_dev, st_ino)`` from the descriptor it
    opened, and this check re-resolves each path afterwards and refuses a
    changed or missing mapping (``NIR-EC013``). The trusted root may be a
    symlink the host deliberately resolves, so its identity is compared
    through the path; scanned entries are compared without following a final
    symlink.

    The check is a bounded detection, not an atomic guarantee: a swap that
    lands after this verification is the mutation between the check and the
    external effect that the live-admission mode explicitly disclaims
    (spec §8.3), and a byte mutation that preserves every path mapping is not
    observable here. It closes the mid-scan parent-directory swap the
    descriptor walk alone would accept under the old mapping.
    """
    for relative in sorted(directories):
        path = root if not relative else root / relative
        try:
            info = path.stat(follow_symlinks=not relative)
        except OSError as exc:
            _scan(
                f"directory '{relative or '.'}' is no longer reachable at its scanned path: {exc}"
            )
        if (info.st_dev, info.st_ino) != directories[relative]:
            _scan(
                f"directory '{relative or '.'}' was replaced during the scan; "
                "refusing a capture whose path mapping changed"
            )


def _require_directory_fd_traversal() -> None:
    """Fail closed where the parent-swap-resistant primitives are unavailable.

    The W2 traversal opens every directory relative to its parent's descriptor
    (``dir_fd``) and refuses to follow a final symlink (``O_NOFOLLOW``), so a
    path swap cannot redirect a read. A platform without those primitives
    cannot make the guarantee; it fails closed rather than silently scanning
    by path (execution plan P9). The support-set membership is checked against
    the primitives captured at import time, because the support sets are keyed
    by those exact objects.
    """
    if (
        os.name != "posix"
        or not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_NONBLOCK")
        or not hasattr(os, "O_DIRECTORY")
        or _OPEN not in os.supports_dir_fd
        or _SCANDIR not in os.supports_fd
    ):
        _scan(
            "platform does not provide directory-fd traversal "
            "(O_NOFOLLOW, O_NONBLOCK, O_DIRECTORY, dir_fd, scandir(fd)); cannot "
            "scan fail-closed"
        )


def _open_root_directory(root: Path) -> int:
    """Open the trusted root as a directory descriptor.

    The root itself is resolved by trusted host configuration and may be a
    symlink the host deliberately resolves to a directory; ``nm1`` rejects
    symlinks among the scanned entries, not the root. Every entry below the
    root is opened relative to this descriptor.
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_DIRECTORY
    try:
        return os.open(root, flags)
    except OSError as exc:
        _scan(f"root '{root}' cannot be resolved as a directory: {exc}")


def _open_directory_nofollow(name: str, *, dir_fd: int | None, relative: str) -> int:
    """Open one scanned directory relative to its parent's descriptor.

    ``O_NOFOLLOW`` refuses a directory entry that became a symlink after the
    listing, so a swap fails closed instead of redirecting the walk.
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        return os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        _scan(f"cannot open directory '{relative}': {exc}")


def walk_tree_metadata(root: Path, visit: Callable[[str, os.stat_result], None]) -> None:
    """Walk a validated directory with no-follow metadata reads only.

    ``visit`` sees each non-directory entry, including symlinks as links.
    Unlike snapshot capture this does not apply nm1 path or entry rules and
    never opens or hashes a file. Confinement uses it to check link counts.
    """
    _require_directory_fd_traversal()
    fd = _open_directory_nofollow(str(root), dir_fd=None, relative=str(root))
    try:
        _walk(fd, "", [], metadata_visitor=visit)
    finally:
        os.close(fd)


def _walk(
    directory_fd: int,
    prefix: str,
    entries: list[Nm1Entry],
    capture: dict[str, bytes] | None = None,
    directories: dict[str, tuple[int, int]] | None = None,
    *,
    metadata_visitor: Callable[[str, os.stat_result], None] | None = None,
) -> None:
    if directories is not None:
        info = os.fstat(directory_fd)
        directories[prefix] = (info.st_dev, info.st_ino)
    try:
        iterator = os.scandir(directory_fd)
    except OSError as exc:
        _scan(f"cannot read directory '{prefix or '.'}': {exc}")
    with iterator:
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                break
            except OSError as exc:
                # ``os.scandir`` builds entries lazily, so a concurrent
                # deletion or an I/O error surfaces here rather than from the
                # ``os.scandir`` call above. It must fail closed as
                # ``NIR-EC013`` like every other scan error instead of
                # escaping the scanner as a raw ``OSError``.
                _scan(f"cannot read directory '{prefix or '.'}': {exc}")
            relative = f"{prefix}/{item.name}" if prefix else item.name
            try:
                if metadata_visitor is not None:
                    info = os.stat(item.name, dir_fd=directory_fd, follow_symlinks=False)
                    is_directory = stat.S_ISDIR(info.st_mode)
                    if not is_directory:
                        metadata_visitor(relative, info)
                        continue
                    is_file = False  # This branch only reaches directory recursion.
                else:
                    if item.is_symlink():
                        _scan(f"symlink entry rejected by nm1: '{relative}'")
                    is_directory = item.is_dir(follow_symlinks=False)
                    is_file = not is_directory and item.is_file(follow_symlinks=False)
            except OSError as exc:
                _scan(f"cannot inspect '{relative}': {exc}")
            if is_directory:
                child_fd = _open_directory_nofollow(
                    item.name, dir_fd=directory_fd, relative=relative
                )
                try:
                    _walk(
                        child_fd,
                        relative,
                        entries,
                        capture,
                        directories,
                        metadata_visitor=metadata_visitor,
                    )
                finally:
                    os.close(child_fd)
                continue
            if not is_file:
                _scan(f"unsupported filesystem entry rejected by nm1: '{relative}'")
            _scan_path(relative)
            content, mode = _read_regular_file_at(
                item.name, dir_fd=directory_fd, relative=relative, display=item.name
            )
            if capture is not None:
                capture[relative] = content
            entries.append(
                Nm1Entry.from_bytes(
                    relative,
                    content,
                    executable=bool(mode & _EXECUTABLE_BITS),
                )
            )


def _scan_path(relative: str) -> None:
    try:
        validate_path(relative)
    except Nm1Error as exc:
        _scan(exc.message)


def live_subject_digest(root: str | os.PathLike[str], provider: SubjectProvider) -> str:
    """Canonical digest of a class's live subject, for the ``preserves:`` check.

    Equal to :func:`subject_version` of the files the provider selects under
    ``root`` whenever that selection is non-empty, so the value is the same
    ``subject_version`` a snapshot of the same bytes would carry. Two states a
    snapshot refuses are given their own fixed digests instead of failing,
    because a stage may legitimately run before its subject exists: a missing
    root, and a root whose selection is empty. Any other scan failure (a
    symlink, a special file, an unreadable entry) raises :class:`Nm1Error`
    exactly as snapshot capture would.
    """
    root_path = Path(root)
    if not os.path.lexists(root_path):
        return hash_record(SUBJECT_SCHEMA_ID, {"preserves_state": "missing_root"})
    entries = scan_source_tree(root_path, provider)
    selected = [e for e in entries if is_selected(provider.include, provider.exclude, e.path)]
    if not selected:
        return hash_record(SUBJECT_SCHEMA_ID, {"preserves_state": "empty_selection"})
    return subject_version(provider, selected)
