"""Request-scoped semantic pressure, separate from canonical evidence size."""

import copy
import inspect

from amplifier_core import ChatRequest

from .checkpoint import digest
from .summary import public_messages


def supports_native_for(provider, model):
    """A local provider declaration; never discover support with an API request."""
    supports = getattr(provider, "supports_native_compaction", None)
    if not callable(supports):
        return False
    if "model" in inspect.signature(supports).parameters:
        return supports(model=model)
    return supports()


def measured_limit(config, provider_limit, fallback_budget, token_budget=None):
    """The endpoint has already reserved output for this exact request."""
    if token_budget is not None or config.get("output_reserve_fraction") is not None:
        return min(provider_limit, fallback_budget)
    cap = config.get("max_tokens")
    return min(provider_limit, cap) if cap is not None else provider_limit


def estimate_pressure(fitter, messages):
    # This is only the semantic trigger's fallback. The request fitter still
    # owns hard input safety, including media and provider-owned opaque state.
    return fitter._estimate_tokens(public_messages(messages))


def transient_count_unavailable(error):
    """Classify retryable count outages, including OpenAI TokenCountError."""
    if getattr(error, "context_count_unavailable", False) is True:
        return True
    diagnostic = getattr(error, "count_failure", None)
    if isinstance(diagnostic, dict):
        if diagnostic.get("retryable") is False:
            return False
        if diagnostic.get("kind") == "measurement_unavailable":
            return True
    if (type(error).__module__, type(error).__name__) != (
            "amplifier_module_provider_openai._token_count", "TokenCountError"):
        return False
    return (isinstance(diagnostic, dict) and diagnostic.get("retryable") is True
            and diagnostic.get("category") in {"timeout", "connection", "rate_limit", "service"})


def is_loop_measurement_unavailable(error):
    """Recognize loop-streaming's RequestMeasurementUnavailable compatibility contract.

    Real loop-streaming raises RequestMeasurementUnavailable with
    count_failure={'category': 'invalid_response', 'retryable': False} when a
    provider returns no usable count. Reject unrelated permanent failures such
    as invalid_request, auth, or configuration errors.
    """
    diagnostic = getattr(error, "count_failure", None)
    if not isinstance(diagnostic, dict):
        return False
    return (
        diagnostic.get("category") == "invalid_response"
        or (diagnostic.get("kind") == "measurement_unavailable"
            and diagnostic.get("retryable") is not False)
    )


class RequestMeasurement:
    """Reuse one preflight only when the final provider-facing view is exact.

    The loop callback adds tools, instructions and request options. Calling a
    provider directly with history alone cannot measure that complete request.
    No model completion, history fit or tool execution occurs here.
    """

    def __init__(self, count_view):
        self.callback = count_view
        self.cached = None
        self.preflight_calls = 0
        self.reused_calls = 0
        self.dispatch = None

    @staticmethod
    def key(view):
        # A fitter stamps and removes its internal sequence metadata, leaving
        # an empty metadata object where the original row had no metadata.
        rows = copy.deepcopy(view)
        for row in rows:
            if row.get("metadata") == {}:
                row.pop("metadata", None)
        return digest(rows)

    async def measure(self, fitter, view):
        public_view = fitter._strip_internal_metadata(view)
        envelope = await self.callback(public_view)
        self.preflight_calls += 1
        if not isinstance(envelope, dict) or "dispatch" not in envelope:
            raise TypeError("count_view must return {dispatch, budget_decision}")
        if self.dispatch is None and isinstance(envelope["dispatch"], ChatRequest):
            self.dispatch = envelope["dispatch"].model_copy(deep=True)
        measurement = fitter._measured_budget_decision(envelope)
        self.cached = (self.key(public_view), envelope)
        decision = envelope.get("budget_decision")
        if measurement is not None:
            count, _estimate, limit, _source = measurement
            return count, limit, "provider_count"
        if isinstance(decision, dict):
            # The validator above checks these original hard-safety fields
            # even when a provider-native measurement is unavailable.
            return decision["estimated_input_tokens"], decision["input_limit_tokens"], "provider_estimate"
        return None, None, "public_estimate"

    async def count(self, view):
        cached, self.cached = self.cached, None
        if cached is not None and cached[0] == self.key(view):
            self.reused_calls += 1
            return cached[1]
        return await self.callback(view)
