"""Finite, in-memory observations; never scheduling or persistence authority."""
import copy
from uuid import UUID

from .errors import CompactionError


_CATEGORIES = {"timeout", "connection", "rate_limit", "service", "request_error",
               "invalid_request", "invalid_response", "unavailable"}
_CODES = {"native_input_oversized", "native_measurement_unavailable", "native_checkpoint_invalid",
          "ordinary_compaction_deferred", "checkpoint_retention_incompatible",
          "checkpoint_persist_failed", "summary_failed", "previous_failure",
          "summary_provider_unavailable", "summary_progress_incompatible",
          "ordinary_pressure_unavailable", "native_no_reduction", "summary_no_fitting_prefix"}
_BUDGETS = {"semantic_input_tokens", "semantic_policy_budget", "semantic_trigger", "source_messages",
            "eligible_through_message", "checkpoint_through_message", "retained_tail_messages"}


def _number(value):
    return type(value) in (int, float) and 0 <= value <= 2**53 - 1


def _count_id(value):
    if type(value) is not str or len(value) != 36:
        return None
    try:
        return value if str(UUID(value)) == value else None
    except ValueError:
        return None


def _state(context):
    if not hasattr(context, "_maintenance_observation"):
        context._maintenance_observation = {}
    return context._maintenance_observation


def checkpoint_status(context):
    result = copy.deepcopy(context.checkpoint_status)
    state = getattr(context, "_maintenance_observation", None)
    if state:
        result["maintenance"] = copy.deepcopy(state)
    return result


def admission(context, reason, waiting):
    _state(context)["lastAdmission"] = {"revision": context.revision,
        "mode": "waiting" if waiting else "settled", "accepted": reason is None,
        "reason": reason or "accepted"}


def failure(error):
    # Provider classes, exception messages and arbitrary codes can contain input.
    # Keep only shared, bounded classifications and protocol status numbers.
    try:
        attributes = vars(error)
    except Exception:
        attributes = {}
    if type(attributes) is not dict:
        attributes = {}
    diagnostic = attributes.get("count_failure")
    if type(diagnostic) is dict or attributes.get("context_count_unavailable") is True:
        result = {"kind": "count_unavailable"}
        if type(diagnostic) is dict:
            category = diagnostic.get("category")
            if type(category) is str and category in _CATEGORIES:
                result["category"] = category
            status = diagnostic.get("httpStatus", diagnostic.get("status", diagnostic.get("status_code")))
            if type(status) is int and 100 <= status <= 599:
                result["statusCode"] = status
            if type(diagnostic.get("retryable")) is bool:
                result["retryable"] = diagnostic["retryable"]
            if identity := _count_id(diagnostic.get("count_id")):
                result["countId"] = identity
        return result
    if isinstance(error, CompactionError):
        code = attributes.get("code")
        return {"kind": "compaction_error", "code": code if type(code) is str and code in _CODES else "other"}
    for kind in (TimeoutError, ValueError, TypeError, RuntimeError):
        if isinstance(error, kind):
            return {"kind": kind.__name__}
    return {"kind": "other"}


class Attempt:
    def __init__(self, context, revision, waiting):
        self.context = context
        self.row = {"revision": revision, "mode": "waiting" if waiting else "settled",
                    "phase": "scheduled", "countCalls": 0, "paidCalls": 0, "checkpointSaved": False, "checkpointPublished": False}
        _state(context)["active"] = self.row

    def phase(self, value):
        self.row["phase"] = value

    async def count(self, callback, view):
        self.phase("counting")
        self.row["countCalls"] += 1
        result = await callback(view)
        decision = result.get("budget_decision") if type(result) is dict else None
        if type(decision) is dict:
            # These are reported by the callback, not a second admission check.
            fields = {key: decision[key] for key in ("estimated_input_tokens", "input_limit_tokens")
                      if _number(decision.get(key))}
            measured = decision.get("measurement")
            if type(measured) is dict and _number(measured.get("input_tokens")):
                fields["measured_input_tokens"] = measured["input_tokens"]
            if type(measured) is dict and (identity := _count_id(measured.get("count_id"))):
                fields["countId"] = identity
            self.row["reportedCount"] = fields
        self.phase("preparing")
        return result

    def finish(self, outcome, error=None, budget=None):
        self.row["outcome"] = outcome
        self.row["unconfirmedPaidWork"] = bool(self.context._foreground_unconfirmed)
        if error is not None:
            self.row["failure"] = failure(error)
        if type(budget) is dict:
            self.row["budget"] = {key: budget[key] for key in _BUDGETS if _number(budget.get(key))}
        state = _state(self.context)
        if state.get("active") is self.row:
            state["lastAttempt"] = copy.deepcopy(self.row)
            state.pop("active")
