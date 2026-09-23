from __future__ import annotations


class NemoIRRuntimeError(Exception):
    pass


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


class ModelProviderError(NemoIRRuntimeError):
    pass


class ModelOutputValidationError(NemoIRRuntimeError):
    pass
