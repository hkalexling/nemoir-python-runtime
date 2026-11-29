from __future__ import annotations


class NemoIRRuntimeError(Exception):
    pass


class ConfinementError(NemoIRRuntimeError):
    """The runtime could not safely set up or clean up shell confinement."""

    diagnostic = "NIR-EC040"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.diagnostic} {message}")
        self.message = message


class ConfinementDeniedError(ConfinementError):
    """The launcher refused setup or the authorized program failed to execute."""


class ConfinementUnavailableError(ConfinementError):
    """Required Linux confinement primitives or bubblewrap are unavailable."""


class ToolValidationError(NemoIRRuntimeError):
    pass


class MissingCapabilityError(NemoIRRuntimeError):
    pass


class ToolInvocationError(NemoIRRuntimeError):
    pass


class PolicyDeniedError(NemoIRRuntimeError):
    pass


class PolicyEvaluationError(NemoIRRuntimeError):
    pass


class StageOutputValidationError(NemoIRRuntimeError):
    pass


class DataUnavailableError(NemoIRRuntimeError):
    pass


class NoTransitionMatchedError(NemoIRRuntimeError):
    pass


class MaxStepsExceededError(NemoIRRuntimeError):
    pass


class WorkflowTimeoutError(NemoIRRuntimeError):
    pass


class WorkflowValidationError(NemoIRRuntimeError):
    pass


class ContractDeniedError(NemoIRRuntimeError):
    """Runtime denial from contract enforcement (spec §§6, 8.4).

    ``diagnostic`` is one of the frozen runtime identifiers::

    * ``NIR-EC012`` — the presented subject version differs from the accepted
      evidence version (snapshot/commit binding).
    * ``NIR-EC013`` — snapshot creation, materialization, or verifier
      isolation failed.
    * ``NIR-EC014`` — the commit consumed no handle named by current accepted
      evidence: a live path, a forged handle, or one from another run or IR.
    * ``NIR-EC015`` — an effect descriptor mismatch, canonicalization error,
      or approval-permit reuse.
    * ``NIR-EC018`` — a confirmation policy whose capability has no catalog
      effect profile. This is a static rejection for a compiled artifact
      (spec §8.5); the runtime raises it only when a host configures an
      ``EffectContract`` directly, where a boolean fallback would be a silent
      fail-open.

    The remaining fields carry the comparison the denial is about so the
    runtime can report it without leaking subject bytes or effect arguments
    (spec §8.4). ``class_id``, ``provider_id``, ``expected_subject_version``,
    and ``commit_edge`` are completed by the generated runtime, which knows
    which class and stage preceded the protected commit and which provider
    owns the denied class; a denial raised at the store or mediator boundary
    may leave some of them unset until that enrichment.
    """

    def __init__(
        self,
        diagnostic: str,
        message: str,
        *,
        class_id: str | None = None,
        expected_subject_version: str | None = None,
        observed: str | None = None,
        binding: str | None = None,
        policy_id: str | None = None,
        permit_id: str | None = None,
        expected_effect_id: str | None = None,
        provider_id: str | None = None,
        commit_edge: str | None = None,
    ) -> None:
        super().__init__(f"{diagnostic} {message}")
        self.diagnostic = diagnostic
        self.message = message
        self.class_id = class_id
        self.expected_subject_version = expected_subject_version
        self.observed = observed
        self.binding = binding
        self.policy_id = policy_id
        self.permit_id = permit_id
        self.expected_effect_id = expected_effect_id
        self.provider_id = provider_id
        self.commit_edge = commit_edge
        # Set by ``WorkflowRuntime`` when a commit denial terminates a
        # contract-bearing run: the logical terminal record (spec §8.3.1 step
        # 7). Typed as ``object`` because ``errors`` cannot import the runtime
        # that defines ``CommitResult`` (cycle); callers read it as
        # ``nemoir_runtime.runtime.CommitResult``.
        self.commit_result: object | None = None

    def with_commit_context(
        self,
        *,
        class_id: str | None = None,
        provider_id: str | None = None,
        expected_subject_version: str | None = None,
        commit_edge: str | None = None,
        binding: str | None = None,
    ) -> ContractDeniedError:
        """Attach generated-runtime commit attribution to a denial, in place.

        The store and mediator deny at their own boundary and do not know the
        workflow stage that preceded the commit; the generated runtime enriches
        the denial before it terminates the run so ``NIR-EC012``-``NIR-EC014``
        can name the class, provider, expected ``subject_version``, observed
        version or handle, failing predecessor -> commit edge, and binding
        (spec §8.4). Existing values are never overwritten, so a more specific
        boundary keeps its own report.
        """
        if self.class_id is None:
            self.class_id = class_id
        if self.provider_id is None:
            self.provider_id = provider_id
        if self.expected_subject_version is None:
            self.expected_subject_version = expected_subject_version
        if self.commit_edge is None:
            self.commit_edge = commit_edge
        if self.binding is None:
            self.binding = binding
        return self


class CommitPublicationError(NemoIRRuntimeError):
    """Commit-bound snapshot publication failed after a successful admission.

    Named ``CommitPublicationError`` rather than ``PublicationError`` to keep
    it distinct from :class:`nemoir_runtime.publication.PublicationError`,
    which is NemoTrace archive/export code (execution plan §3.7).

    ``NIR-EC020`` is the frozen diagnostic for a `fs.publish_snapshot`
    dispatch that failed at runtime (I/O, destination conflict, or a
    malformed destination); ``NIR-EC021`` covers any other post-admission
    commit-stage failure that terminates the workflow with status ``error``
    (spec §8.3.1 step 7). The failed :class:`EffectRecord` and the terminal
    ``CommitResult`` are attached by the publication mediator and the run
    loop respectively; both are typed as ``object`` because this module
    cannot import the runtime types that define them.
    """

    def __init__(
        self,
        diagnostic: str,
        message: str,
        *,
        effect_record: object | None = None,
    ) -> None:
        super().__init__(f"{diagnostic} {message}")
        self.diagnostic = diagnostic
        self.message = message
        self.effect_record = effect_record
        # Set by ``WorkflowRuntime`` when the failure terminates a
        # contract-bearing run: the terminal ``error`` record (spec §8.3.1
        # step 7). Callers read it as ``nemoir_runtime.commit.CommitResult``.
        self.commit_result: object | None = None


class PublicationTraceError(NemoIRRuntimeError):
    """The contract trace could not record a publication outcome.

    Raised by :class:`nemoir_runtime.commit.PublicationMediator` after the
    atomic rename when writing the dispatched ``EffectRecord`` to the trace
    sink fails. The publication itself completed, so ``effect_record``
    carries the dispatched record and the run terminates with ``NIR-EC021``
    (a post-admission non-publication failure) instead of a terminal record
    that falsely reports a failed, absent effect. The terminal ``CommitResult``
    is attached by ``WorkflowRuntime`` when the failure terminates a
    contract-bearing run; ``effect_record`` and ``commit_result`` are typed
    as ``object`` because this module cannot import the runtime types that
    define them.
    """

    def __init__(self, diagnostic: str, message: str, *, effect_record: object) -> None:
        super().__init__(f"{diagnostic} {message}")
        self.diagnostic = diagnostic
        self.message = message
        self.effect_record = effect_record
        self.commit_result: object | None = None


class ModelProviderError(NemoIRRuntimeError):
    pass


class ModelOutputValidationError(NemoIRRuntimeError):
    pass
