"""Frozen ``nm1`` vectors, pattern semantics, and snapshot scanning (spec §8.2.1).

The vector file is a vendored copy of
``docs/submission/fixtures/nm1-golden-vectors.json``; ``verify_sync.py`` in the
meta repository detects drift. The Python and Rust implementations must
reproduce every vector byte-for-byte.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from nemoir_runtime.canonical import hash_record
from nemoir_runtime.subjects import (
    CANONICALIZER_NM1,
    SUBJECT_SCHEMA_ID,
    Nm1Entry,
    Nm1Error,
    SubjectProvider,
    canonical_manifest,
    canonical_manifest_bytes,
    is_selected,
    pattern_matches,
    scan_source_tree,
    subject_version,
    validate_path,
    validate_pattern,
)

VECTORS = Path(__file__).resolve().parent / "vectors" / "nm1" / "nm1-golden-vectors.json"


def load_vectors() -> dict[str, Any]:
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def vector_provider(vector: dict[str, Any]) -> SubjectProvider:
    return SubjectProvider(
        provider_id="candidate",
        root_id="workspace",
        include=tuple(vector["include"]),
        exclude=tuple(vector.get("exclude", [])),
        modes=vector["modes"],
        canonicalizer_version=CANONICALIZER_NM1,
    )


def vector_entries(vector: dict[str, Any]) -> list[Nm1Entry]:
    return [
        Nm1Entry.from_bytes(
            file["path"], file["content"].encode("utf-8"), executable=file["executable"]
        )
        for file in vector["files"]
    ]


def manifest_vectors() -> list[dict[str, Any]]:
    return [vector for vector in load_vectors()["vectors"] if "canonical_manifest" in vector]


def test_frozen_vectors_reproduce_manifest_bytes_and_subject_version() -> None:
    vectors = manifest_vectors()
    assert [vector["id"] for vector in vectors] == ["V1", "V2", "V3", "V4"]
    for vector in vectors:
        provider = vector_provider(vector)
        entries = vector_entries(vector)
        assert canonical_manifest_bytes(provider, entries) == vector["canonical_manifest"].encode(
            "utf-8"
        ), vector["id"]
        assert canonical_manifest(provider, entries) == json.loads(vector["canonical_manifest"]), (
            vector["id"]
        )
        assert subject_version(provider, entries) == vector["expected"]["subject_version"], vector[
            "id"
        ]


def test_frozen_vectors_selection_matches() -> None:
    for vector in load_vectors()["vectors"]:
        selected_paths = vector.get("selected_paths")
        if selected_paths is None:
            continue
        provider = vector_provider(vector)
        for file in vector["files"]:
            assert is_selected(provider.include, provider.exclude, file["path"]) == (
                file["path"] in selected_paths
            ), f"{vector['id']} selection for {file['path']}"


@pytest.mark.skipif(os.name != "posix", reason="symlink semantics are POSIX")
def test_v5_symlink_entry_fails_closed(tmp_path: Path) -> None:
    vector = next(
        item
        for item in load_vectors()["vectors"]
        if item["expected"].get("diagnostic") == "NIR-EC013"
    )
    for file in vector["files"]:
        target = tmp_path / file["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file["content"].encode("utf-8"))
    (tmp_path / "link.py").symlink_to("src/a.py")

    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, vector_provider(vector))

    assert error.value.diagnostic == vector["expected"]["diagnostic"] == "NIR-EC013"
    assert vector["expected"]["reason"] in error.value.message


@pytest.mark.skipif(os.name != "posix", reason="executable bits are POSIX")
def test_scan_reproduces_frozen_vectors(tmp_path: Path) -> None:
    for vector in manifest_vectors():
        root = tmp_path / vector["id"]
        for file in vector["files"]:
            target = root / file["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file["content"].encode("utf-8"))
            if file["executable"]:
                target.chmod(0o755)
        provider = vector_provider(vector)
        entries = scan_source_tree(root, provider)
        assert canonical_manifest_bytes(provider, entries) == vector["canonical_manifest"].encode(
            "utf-8"
        ), vector["id"]


def test_star_does_not_cross_segments_and_globstar_does() -> None:
    assert pattern_matches("*.py", "a.py")
    assert not pattern_matches("*.py", "dir/a.py")
    assert pattern_matches("**/*.py", "a.py")
    assert pattern_matches("**/*.py", "dir/a.py")
    assert pattern_matches("**/*.py", "a/b/c.py")
    assert not pattern_matches("**/*.py", "a.pyc")


def test_globstar_matches_zero_segments_in_the_middle() -> None:
    assert pattern_matches("a/**/b", "a/b")
    assert pattern_matches("a/**/b", "a/x/b")
    assert pattern_matches("a/**/b", "a/x/y/b")
    assert not pattern_matches("a/*/b", "a/b")
    assert not pattern_matches("a/*/b", "a/x/y/b")


def test_exclusion_wins() -> None:
    include = ("src/**",)
    exclude = ("**/*_test.py",)
    assert is_selected(include, exclude, "src/a.py")
    assert not is_selected(include, exclude, "src/a_test.py")
    assert not is_selected(include, exclude, "lib/a.py")


def test_invalid_patterns_are_rejected() -> None:
    for pattern in ("", "a?b", "a[b]", "a]b", "a{b}", "a}b", "a\\b", "a\ud800b"):
        with pytest.raises(Nm1Error) as error:
            validate_pattern(pattern)
        assert error.value.diagnostic == "NIR-EC009"
    for pattern in ("/abs", "C:/abs", "a/", "a//b", "a/./b", "a/../b"):
        with pytest.raises(Nm1Error):
            validate_pattern(pattern)
    assert pattern_matches("a**b", "axxb")
    validate_pattern("**")


def test_invalid_paths_are_rejected() -> None:
    for path in ("", "a\0b", "a\nb", "C:/abs", "a\\b", "/abs", "a/", "a//b", "a/./b", "a/../b"):
        with pytest.raises(Nm1Error) as error:
            validate_path(path)
        assert error.value.diagnostic == "NIR-EC009"
    validate_path("src/a.py")


def test_provider_shape_failures() -> None:
    base = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    entries = [Nm1Entry.from_bytes("a.py", b"a\n")]
    cases = [
        SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",), kind="file"),
        SubjectProvider(
            provider_id="candidate",
            root_id="workspace",
            include=("**",),
            symlinks="follow_internal",
        ),
        SubjectProvider(
            provider_id="candidate",
            root_id="workspace",
            include=("**",),
            canonicalizer_version="nm2",
        ),
        SubjectProvider(
            provider_id="candidate", root_id="workspace", include=("**",), modes="unknown"
        ),
        SubjectProvider(provider_id="candidate", root_id="workspace", include=()),
        SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",), path="a.py"),
    ]
    for provider in cases:
        with pytest.raises(Nm1Error) as error:
            subject_version(provider, entries)
        assert error.value.diagnostic == "NIR-EC009"
    assert subject_version(base, entries).startswith("sha256:")


def test_empty_selection_is_rejected() -> None:
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))
    with pytest.raises(Nm1Error) as error:
        subject_version(provider, [Nm1Entry.from_bytes("lib/a.py", b"a\n")])
    assert error.value.diagnostic == "NIR-EC013"


def test_duplicate_selected_paths_are_rejected() -> None:
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    entries = [Nm1Entry.from_bytes("a.py", b"a\n"), Nm1Entry.from_bytes("a.py", b"b\n")]
    with pytest.raises(Nm1Error) as error:
        canonical_manifest(provider, entries)
    assert error.value.diagnostic == "NIR-EC013"


def test_entries_sort_by_path_bytes() -> None:
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    entries = [Nm1Entry.from_bytes("b.py", b"b\n"), Nm1Entry.from_bytes("a.py", b"a\n")]
    manifest = canonical_manifest(provider, entries)
    assert [entry["path"] for entry in manifest["entries"]] == ["a.py", "b.py"]


def test_mode_policy_controls_the_mode_field() -> None:
    excluded = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    included = SubjectProvider(
        provider_id="candidate", root_id="workspace", include=("**",), modes="include"
    )
    exec_entry = Nm1Entry.from_bytes("run.sh", b"#!/bin/sh\n", executable=True)
    data_entry = Nm1Entry.from_bytes("run.sh", b"#!/bin/sh\n", executable=False)

    excluded_manifest = canonical_manifest(excluded, [exec_entry])
    assert all("mode" not in entry for entry in excluded_manifest["entries"])
    assert canonical_manifest_bytes(excluded, [exec_entry]) == canonical_manifest_bytes(
        excluded, [data_entry]
    )

    included_manifest = canonical_manifest(included, [exec_entry])
    assert included_manifest["entries"][0]["mode"] == "exec"
    assert canonical_manifest_bytes(included, [exec_entry]) != canonical_manifest_bytes(
        included, [data_entry]
    )


def test_manifest_fields_are_covered_by_the_subject_version() -> None:
    vector = manifest_vectors()[0]
    manifest = canonical_manifest(vector_provider(vector), vector_entries(vector))
    base = hash_record(SUBJECT_SCHEMA_ID, manifest)
    assert base == vector["expected"]["subject_version"]

    def mutated(**updates: Any) -> dict[str, Any]:
        clone = json.loads(json.dumps(manifest))
        clone.update(updates)
        return clone

    for field, value in (
        ("schema", "other"),
        ("class_id", "other"),
        ("provider_kind", "file"),
        ("root_id", "other"),
        ("canonicalizer_version", "nm2"),
        ("include", ["other"]),
        ("exclude", ["other"]),
        ("modes", "include"),
        ("entries", [{**manifest["entries"][0], "size": 99}]),
    ):
        assert hash_record(SUBJECT_SCHEMA_ID, mutated(**{field: value})) != base, field


@pytest.mark.skipif(os.name != "posix", reason="symlink semantics are POSIX")
def test_symlink_outside_the_selection_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"a\n")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "link.py").symlink_to("../src/a.py")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, provider)
    assert error.value.diagnostic == "NIR-EC013"
    assert "link.py" in error.value.message


@pytest.mark.skipif(os.name != "posix", reason="symlink semantics are POSIX")
def test_symlinked_directory_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"a\n")
    (tmp_path / "link_src").symlink_to("src")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, provider)
    assert error.value.diagnostic == "NIR-EC013"


@pytest.mark.skipif(os.name != "posix", reason="POSIX filename semantics")
def test_backslash_filename_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "bad\\name.py").write_bytes(b"x")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, provider)
    assert error.value.diagnostic == "NIR-EC013"


@pytest.mark.skipif(os.name != "posix", reason="POSIX byte filenames")
def test_non_utf8_filename_fails_closed(tmp_path: Path) -> None:
    raw = os.fsencode(tmp_path) + b"/bad-\xff.py"
    descriptor = os.open(raw, os.O_CREAT | os.O_WRONLY, 0o644)
    os.close(descriptor)
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, provider)
    assert error.value.diagnostic == "NIR-EC013"


@pytest.mark.skipif(os.name != "posix", reason="POSIX special files")
def test_fifo_entry_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"a\n")
    os.mkfifo(tmp_path / "entry.fifo")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path, provider)
    assert error.value.diagnostic == "NIR-EC013"


def test_pattern_order_changes_the_subject_version() -> None:
    """Include/exclude arrays are hashed in author order (spec §1.2)."""
    entries = [Nm1Entry.from_bytes("src/a.py", b"a\n")]
    first = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**", "src/**"))
    second = SubjectProvider(provider_id="candidate", root_id="workspace", include=("src/**", "**"))
    assert subject_version(first, entries) != subject_version(second, entries)


def test_missing_root_fails_closed(tmp_path: Path) -> None:
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    with pytest.raises(Nm1Error) as error:
        scan_source_tree(tmp_path / "missing", provider)
    assert error.value.diagnostic == "NIR-EC013"


def test_directories_are_not_entries(tmp_path: Path) -> None:
    (tmp_path / "src" / "nested").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_bytes(b"a\n")
    (tmp_path / "src" / "nested" / "b.py").write_bytes(b"b\n")
    provider = SubjectProvider(provider_id="candidate", root_id="workspace", include=("**",))
    entries = scan_source_tree(tmp_path, provider)
    assert sorted(entry.path for entry in entries) == ["src/a.py", "src/nested/b.py"]
