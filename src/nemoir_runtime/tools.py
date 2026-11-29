from __future__ import annotations

import dataclasses
import inspect
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nemoir_runtime.capabilities import CAPABILITY_CATALOG, CapabilityParamType
from nemoir_runtime.errors import (
    DataUnavailableError,
    MissingCapabilityError,
    NemoIRRuntimeError,
    ToolInvocationError,
    ToolValidationError,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from nemoir_runtime.confine import ConfinedLauncher


@dataclass(frozen=True, slots=True)
class AdmittedSubject:
    """One runtime-only admitted-subject slot (spec §8.3.1 step 2).

    The runtime writes one slot per class named by a protected commit's
    ``commit_requires`` after admission, and the commit stage body reads it
    through :meth:`ToolContext.admitted_subject` /
    :meth:`ToolContext.admitted_version`. The slot is not a DSL value, a
    stage output, or a workflow input, and it is never serialized; only a
    handler running inside the generated host API sees it. ``snapshot_handle``
    is the opaque store token named by accepted verifier evidence, exposed for
    commit-bound publication (spec §8.3.1 step 3); it has no JSON form and is
    deliberately excluded from ``repr``.

    The class declares ``slots=True`` as well as ``frozen=True``: there is no
    instance ``__dict__`` to mutate in place, and the runtime hands each stage
    its own copies. The terminal ``CommitResult`` is built from private
    admission data the handler never receives, so neither attribute writes nor
    ``__dict__``/``object.__setattr__`` tricks can change what the run reports.
    """

    class_id: str
    subject_version: str | None = None
    snapshot_handle: object = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ToolContext:
    workflow_id: str
    stage_id: str
    inputs: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)  # type: ignore[reportUnknownVariableType]
    # Runtime-only contract slots. They are populated by ``WorkflowRuntime``
    # from the generated manifest and trusted host configuration, never from a
    # workflow value (execution plan §3.5); ``repr`` is suppressed so a
    # copied context never prints an opaque handle or a trusted absolute root.
    verifier_root: Path | None = field(default=None, repr=False)
    # Set by the runtime when the calling stage is a contract ``@verifier``.
    # The official tools then never take their working directory from the
    # workflow input ``cwd`` (an adversary-supplied value under the threat
    # model): they use ``verifier_root`` when the runtime provides a snapshot,
    # and otherwise the host process working directory (review 2, N3/B2).
    verifier_stage: bool = field(default=False, repr=False)
    admitted: Mapping[str, AdmittedSubject] = field(
        default_factory=dict[str, AdmittedSubject],
        repr=False,
        compare=False,
    )

    # Host-only capability for the duration of a shell-class dispatch.
    launcher: ConfinedLauncher | None = field(default=None, repr=False, compare=False)

    def admitted_subject(self, class_id: str) -> AdmittedSubject:
        """Return the runtime-only admitted slot for ``class_id``.

        Only a commit stage body runs after admission, so a handler reading a
        class the commit did not require has no slot; that misuse fails closed
        like any other unavailable execution value.
        """
        slot = self.admitted.get(class_id)
        if slot is None:
            msg = (
                f"stage '{self.stage_id}' has no admitted subject slot for class "
                f"'{class_id}'; only a commit stage body runs after admission"
            )
            raise DataUnavailableError(msg)
        return slot

    def admitted_version(self, class_id: str) -> str | None:
        """Return the ``subject_version`` admitted for ``class_id``."""
        return self.admitted_subject(class_id).subject_version


CATALOG_TYPE_MAP: dict[CapabilityParamType, Any] = {
    CapabilityParamType.STRING: str,
    CapabilityParamType.PATH: Path,
    CapabilityParamType.BOOL: bool,
    CapabilityParamType.JSON: typing.Any,
}


@dataclass(frozen=True)
class Tool:
    name: str
    capability: str
    description: str
    input_schema: Mapping[str, type]
    handler: Callable[..., Any]
    output_schema: Mapping[str, type] | None = None

    @property
    def param_defaults(self) -> Mapping[str, Any]:
        """Default values the handler applies to omitted input parameters.

        Computed from the handler signature, intersected with
        ``input_schema`` (the same rule as
        :func:`nemoir_runtime.models._non_defaulted_params`), so the value is
        identical for ``@tool``-decorated and ad-hoc ``Tool(...)`` instances.
        The execution-contract mediator applies these defaults to omitted
        protected parameters so a defaulted call is bound to the effective
        value the handler will dispatch (spec §8.5), rather than denied as if
        the mutation were unknown.
        """
        return _derive_param_defaults(self.handler, self.input_schema)


def tool(
    *,
    capability: str,
    description: str,
    returns: Mapping[str, type] | None = None,
) -> Callable[[Callable[..., Any]], Tool]:
    def decorator(handler: Callable[..., Any]) -> Tool:
        output_schema = returns
        if output_schema is None:
            output_schema = _derive_output_schema(handler)
        return Tool(
            name=handler.__name__,
            capability=capability,
            description=description,
            input_schema=_derive_input_schema(handler),
            handler=handler,
            output_schema=output_schema,
        )

    return decorator


def _derive_input_schema(handler: Callable[..., Any]) -> Mapping[str, type]:
    sig = inspect.signature(handler)
    hints = typing.get_type_hints(handler)
    schema: dict[str, type] = {}
    for name in sig.parameters:
        if name == "ctx":
            continue
        if name in hints:
            schema[name] = hints[name]
    return schema


def _derive_param_defaults(
    handler: Callable[..., Any], input_schema: Mapping[str, type]
) -> Mapping[str, Any]:
    """Default values the handler declares for its ``input_schema`` params."""
    sig = inspect.signature(handler)
    defaults: dict[str, Any] = {}
    for name in input_schema:
        param = sig.parameters.get(name)
        if param is not None and param.default is not inspect.Parameter.empty:
            defaults[name] = param.default
    return defaults


def _derive_output_schema(handler: Callable[..., Any]) -> Mapping[str, type] | None:
    """Derive tool output schema from the handler's return type annotation.

    Returns a ``Mapping[str, type]`` when the return type is a dataclass
    or TypedDict; returns ``None`` when the return type is unknown or
    not derivable.
    """
    hints = typing.get_type_hints(handler)
    ret_annotation = hints.get("return")
    if ret_annotation is None:
        return None

    # TypedDict return type (check first — TypedDict is not a dataclass)
    if typing.is_typeddict(ret_annotation):
        try:
            td_hints = typing.get_type_hints(ret_annotation)
        except Exception:
            return None
        schema: dict[str, type] = {}
        for f_name, f_type in td_hints.items():
            mapped = _map_python_type_to_nemoir(f_name, f_type)
            if mapped is not None:
                schema[f_name] = mapped
        return schema or None
    # Dataclass return type
    if isinstance(ret_annotation, type) and dataclasses.is_dataclass(ret_annotation):
        try:
            field_hints = typing.get_type_hints(ret_annotation)
        except Exception:
            return None
        schema = {}
        for f_name, f_type in field_hints.items():
            mapped = _map_python_type_to_nemoir(f_name, f_type)
            if mapped is not None:
                schema[f_name] = mapped
        return schema or None

    return None


def _map_python_type_to_nemoir(field_name: str, py_type: type) -> type | None:  # noqa: ARG001
    """Map a Python type annotation to a NemoIR-compatible type.

    Returns the Python type unchanged when it is compatible (str, bool,
    Path); returns ``None`` when the type cannot be represented in
    NemoIR's type system.
    """
    if py_type is str:
        return str
    if py_type is bool:
        return bool
    if py_type is Path:
        return Path
    # list[str] → list[str] for compatibility (the runtime compares structural
    # types via get_origin + _type_satisfies_write)
    origin = typing.get_origin(py_type)
    if origin is list:
        args = typing.get_args(py_type)
        if args == (str,):
            return list[str]  # type: ignore[return-value]
    return None


_SUPPORTED_TOOL_PARAM_TYPES: set[Any] = {
    str,
    bool,
    int,
    float,
    Path,
}


def _is_supported_tool_param_type(typ: Any) -> bool:
    """Check whether a type annotation is supported for tool parameters.

    Supported: str, bool, int, float, Path, list[str], list[str] | None,
    Optional[list[str]].
    """
    if typ in _SUPPORTED_TOOL_PARAM_TYPES:
        return True
    if _is_list_str(typ):
        return True
    return bool(_is_optional_list_str(typ))


def _is_list_str(typ: Any) -> bool:
    """Detect bare ``list[str]``."""
    origin = typing.get_origin(typ)
    if origin is not list:
        return False
    args = typing.get_args(typ)
    return args == (str,)


def _is_optional_list_str(typ: Any) -> bool:
    """Detect ``list[str] | None`` or ``Optional[list[str]]``."""
    origin = typing.get_origin(typ)
    if origin is None:
        return False
    # Both Union and UnionType (py 3.10+ `| None`) share the same pattern.
    if origin not in (typing.Union, type(int | None)):  # UnionType
        return False
    args = typing.get_args(typ)
    # Exactly two args: one must be NoneType, the other must be list[str].
    if len(args) != 2:  # noqa: PLR2004
        return False
    type_none = type(None)
    found_none = False
    found_list_str = False
    for arg in args:
        if arg is type_none:
            found_none = True
        elif _is_list_str(arg):
            found_list_str = True
    return found_none and found_list_str


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools_by_capability: dict[str, list[Tool]] = {}
        self._tools_by_name: dict[str, Tool] = {}
        tool_list = list(tools)
        for t in tool_list:
            if t.name in self._tools_by_name:
                msg = (
                    f"Duplicate tool name: '{t.name}' used by capability "
                    f"'{self._tools_by_name[t.name].capability}' "
                    f"and capability '{t.capability}'"
                )
                raise ToolValidationError(msg)
            self._tools_by_capability.setdefault(t.capability, []).append(t)
            self._tools_by_name[t.name] = t
        # Validate after registration so catalog lookups inside validation
        # can find tools we just stored.
        # NOTE: validation is already done in _validate_tools which uses
        # the catalog, not the registry's own storage.  We run it on the
        # original list to preserve the caller's insertion order for
        # deterministic error messages.
        self._validate_tools(tool_list)

    def get(self, capability: str) -> Tool | None:
        tools = self._tools_by_capability.get(capability)
        if tools:
            return tools[0]
        return None

    def get_by_name(self, name: str) -> Tool | None:
        return self._tools_by_name.get(name)

    def tools_for_capabilities(self, capabilities: Iterable[str]) -> tuple[Tool, ...]:
        cap_set = set(capabilities)
        return tuple(t for t in self._tools_by_name.values() if t.capability in cap_set)

    def require_capabilities(self, capabilities: Iterable[str]) -> None:
        for cap in capabilities:
            if cap not in self._tools_by_capability or not self._tools_by_capability[cap]:
                msg = f"Required capability '{cap}' has no registered tool"
                raise MissingCapabilityError(msg)

    async def call(
        self,
        capability: str,
        args: Mapping[str, Any],
        ctx: ToolContext,
        *,
        tool_name: str | None = None,
    ) -> Any:
        if tool_name is not None:
            tool = self._tools_by_name.get(tool_name)
            if tool is None:
                msg = f"No tool named '{tool_name}' registered"
                raise MissingCapabilityError(msg)
            if tool.capability != capability:
                msg = (
                    f"Tool '{tool_name}' has capability '{tool.capability}', "
                    f"but was called as '{capability}'"
                )
                raise MissingCapabilityError(msg)
        else:
            tool = self.get(capability)
            if tool is None:
                msg = f"No tool registered for capability '{capability}'"
                raise MissingCapabilityError(msg)
        try:
            return await tool.handler(**args, ctx=ctx)
        except NemoIRRuntimeError:
            raise
        except Exception as e:
            msg = f"Tool '{tool.name}' (capability '{tool.capability}') failed: {e}"
            raise ToolInvocationError(msg) from e

    @staticmethod
    def _validate_tools(tools: list[Tool]) -> None:
        for t in tools:
            spec = CAPABILITY_CATALOG.get(t.capability)
            if spec is None:
                msg = f"Tool '{t.name}' declares unknown capability '{t.capability}'"
                raise ToolValidationError(msg)
            ToolRegistry._validate_tool_params(t, spec)

    @staticmethod
    def _validate_tool_params(t: Tool, spec: Any) -> None:
        sig = inspect.signature(t.handler)
        hints = typing.get_type_hints(t.handler)

        if not inspect.iscoroutinefunction(t.handler):
            msg = f"Tool '{t.name}' must be async"
            raise ToolValidationError(msg)

        if "ctx" not in sig.parameters:
            msg = f"Tool '{t.name}' must have a 'ctx' parameter"
            raise ToolValidationError(msg)

        for param_spec in spec.required_params:
            # Optional catalog params may be omitted from the tool's handler.
            if not param_spec.required:
                continue
            if param_spec.name not in sig.parameters:
                expected_type_name = CATALOG_TYPE_MAP[param_spec.type].__name__
                msg = (
                    f"Tool '{t.name}' declares capability '{t.capability}' "
                    f"but is missing required parameter "
                    f"'{param_spec.name}: {expected_type_name}'"
                )
                raise ToolValidationError(msg)

        ToolRegistry._validate_param_types(t, spec, sig, hints)

    @staticmethod
    def _validate_param_types(
        t: Tool,
        spec: Any,
        sig: inspect.Signature,
        hints: dict[str, Any],
    ) -> None:
        for name in sig.parameters:
            if name == "ctx":
                continue
            is_catalog_required = any(p.name == name for p in spec.required_params)
            if is_catalog_required:
                expected_type = CATALOG_TYPE_MAP[
                    next(p.type for p in spec.required_params if p.name == name)
                ]
                actual_type = hints.get(name)
                if actual_type is None:
                    msg = (
                        f"Tool '{t.name}' parameter '{name}' is missing type annotation, "
                        f"expected '{expected_type.__name__}' for capability '{t.capability}'"
                    )
                    raise ToolValidationError(msg)
                # JSON-typed params accept any annotation (dict, list, str, etc.)
                if expected_type is not typing.Any and actual_type is not expected_type:
                    actual_name = getattr(actual_type, "__name__", str(actual_type))
                    msg = (
                        f"Tool '{t.name}' parameter '{name}' has type "
                        f"'{actual_name}', expected "
                        f"'{expected_type.__name__}' for capability "
                        f"'{t.capability}'"
                    )
                    raise ToolValidationError(msg)
            else:
                # Tool-specific parameter: required or optional is fine,
                # but the annotation must be a supported type (and must exist).
                actual_type = hints.get(name)
                if actual_type is None:
                    msg = f"Tool '{t.name}' parameter '{name}' is missing a type annotation"
                    raise ToolValidationError(msg)
                if not _is_supported_tool_param_type(actual_type):
                    actual_name = getattr(actual_type, "__name__", str(actual_type))
                    msg = (
                        f"Tool '{t.name}' parameter '{name}' has unsupported "
                        f"type annotation '{actual_name}'"
                    )
                    raise ToolValidationError(msg)
