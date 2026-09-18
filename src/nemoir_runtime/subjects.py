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

Deliberate W1 limits (spec §8.1): only the ``source_tree`` provider kind is
implemented (``file`` is optional W1 work), ``symlinks`` must be ``reject``
because ``nm1`` has no ``follow_internal``, and any filesystem object that is
neither a regular file nor a directory fails the scan closed. A scan walks
every directory under the root, including directories matched by no pattern,
so an unsupported entry is never silently skipped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from nemoir_runtime.canonical import hash_record, sha256_tag, to_canonical_bytes

if TYPE_CHECKING:
    from collections.abc import Iterable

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
    """A declared subject provider restricted to the W1 ``nm1`` surface."""

    provider_id: str
    root_id: str
    include: tuple[str, ...]
    kind: str = "source_tree"
    path: str | None = None
    exclude: tuple[str, ...] = ()
    symlinks: str = "reject"
    modes: str = "exclude"
    canonicalizer_version: str = "nm1"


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


def _validate_provider(provider: SubjectProvider) -> None:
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
    _validate_provider(provider)
    include = list(provider.include)
    exclude = list(provider.exclude)
    for pattern in (*include, *exclude):
        validate_pattern(pattern)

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
        "include": include,
        "exclude": exclude,
        "modes": provider.modes,
        "entries": manifest_entries,
    }


def canonical_manifest_bytes(provider: SubjectProvider, entries: Iterable[Nm1Entry]) -> bytes:
    """RFC 8785 bytes of the canonical manifest (spec §8.2.1 rule 6)."""
    return to_canonical_bytes(canonical_manifest(provider, entries))


def subject_version(provider: SubjectProvider, entries: Iterable[Nm1Entry]) -> str:
    """``subject_version = hash_record("agent-workflow.subject/v1", manifest)``."""
    return hash_record(SUBJECT_SCHEMA_ID, canonical_manifest(provider, entries))


def scan_source_tree(root: str | os.PathLike[str], provider: SubjectProvider) -> list[Nm1Entry]:
    """Scan a resolved root and collect every regular file.

    Fails closed on any symlink, special file, encoding failure, or unreadable
    directory. The scan does not follow symlinks and does not prune
    directories by pattern: everything under the root is inspected so that an
    unsupported entry is reported instead of silently skipped. The caller
    selects paths with :func:`canonical_manifest`.

    The root path itself is resolved by trusted host configuration; ``nm1``
    rejects symlinks among the scanned entries, not a root that the host
    deliberately resolves to a directory.
    """
    _validate_provider(provider)
    root_path = Path(root)
    if not root_path.is_dir():
        _scan(f"root '{root_path}' cannot be resolved as a directory")
    entries: list[Nm1Entry] = []
    _walk(root_path, "", entries)
    return entries


def _walk(directory: Path, prefix: str, entries: list[Nm1Entry]) -> None:
    try:
        iterator = os.scandir(directory)
    except OSError as exc:
        _scan(f"cannot read directory '{prefix or '.'}': {exc}")
    with iterator:
        for item in iterator:
            relative = f"{prefix}/{item.name}" if prefix else item.name
            try:
                is_symlink = item.is_symlink()
                is_directory = not is_symlink and item.is_dir(follow_symlinks=False)
                is_file = (
                    not is_symlink and not is_directory and item.is_file(follow_symlinks=False)
                )
            except OSError as exc:
                _scan(f"cannot inspect '{relative}': {exc}")
            if is_symlink:
                _scan(f"symlink entry rejected by nm1: '{relative}'")
            if is_directory:
                _walk(Path(item.path), relative, entries)
                continue
            if not is_file:
                _scan(f"unsupported filesystem entry rejected by nm1: '{relative}'")
            _scan_path(relative)
            try:
                content = Path(item.path).read_bytes()
                st_mode = item.stat(follow_symlinks=False).st_mode
            except OSError as exc:
                _scan(f"cannot read file '{relative}': {exc}")
            entries.append(
                Nm1Entry.from_bytes(
                    relative,
                    content,
                    executable=bool(st_mode & _EXECUTABLE_BITS),
                )
            )


def _scan_path(relative: str) -> None:
    try:
        validate_path(relative)
    except Nm1Error as exc:
        _scan(exc.message)
