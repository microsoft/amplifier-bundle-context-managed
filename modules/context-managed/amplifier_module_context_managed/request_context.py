"""Validate a compacted request without mechanically deleting or clipping history."""
import copy
import json

from amplifier_core import ChatRequest, Message
from amplifier_core.llm_errors import ContextLengthError
from amplifier_module_context_simple import SimpleContextManager

from .summary import request_fits, public_messages


_IMAGE_TOKEN_ALLOWANCE = 2048


def _strip_media_payloads(value):
    """Return (sanitized_value, image_count) with raw base64 image data omitted.

    Base64 image strings can be megabytes long and are tokenized as vision
    patches rather than 1 UTF-8 byte per token. Replacing raw image bytes with
    a bounded per-image allowance prevents multi-megabyte screenshots from
    triggering false multi-million-token budget failures on estimate-only
    providers while keeping text/tool accounting strictly conservative.
    """
    if isinstance(value, dict):
        btype = value.get("type")
        if btype == "image" and isinstance(value.get("source"), dict):
            src = value["source"]
            if isinstance(src.get("data"), str) and len(src["data"]) > 64:
                clean_src = {**src, "data": "<image_data>"}
                return {**value, "source": clean_src}, 1
            return value, 1
        if btype == "image_url" and "image_url" in value:
            return {"type": "image_url"}, 1
        out = {}
        images = 0
        changed = False
        for k, v in value.items():
            nv, nimg = _strip_media_payloads(v)
            images += nimg
            if nv is not v:
                changed = True
            out[k] = nv
        return (out if changed else value), images
    if isinstance(value, list):
        out = []
        images = 0
        changed = False
        for item in value:
            ni, nimg = _strip_media_payloads(item)
            images += nimg
            if ni is not item:
                changed = True
            out.append(ni)
        return (out if changed else value), images
    return value, 0


def conservative_tokens(request):
    # Include structured tool arguments, tools and overlays when no authoritative
    # count exists. Strip raw base64 image bytes so screenshots use a bounded
    # per-image allowance rather than 1 token per base64 byte.
    dumped = request.model_dump(mode="json", exclude_none=True)
    sanitized, image_count = _strip_media_payloads(dumped)
    return (
        len(json.dumps(sanitized, ensure_ascii=False).encode())
        + 16 * len(request.messages)
        + image_count * _IMAGE_TOKEN_ALLOWANCE
    )


class RequestContext(SimpleContextManager):
    """Reuse budget/measurement contracts, never the emergency reduction ladder."""

    async def set_messages(self, messages):
        # The parent ingress path can truncate tool results. Only semantic or
        # native compaction may transform the request owned by this module.
        self.messages = copy.deepcopy(messages)

    async def _view(self):
        rows = copy.deepcopy(self.messages)
        if self._system_prompt_factory:
            prompt = await self._system_prompt_factory()
            rows = [{"role": "system", "content": prompt}] + [row for row in rows
                if row.get("role") != "system" or (row.get("metadata") or {}).get("source") == "hook"]
        return self._strip_internal_metadata(rows)

    @staticmethod
    def _oversize(count, limit):
        error = ContextLengthError(
            f"Context preparation stopped: input {count} tokens exceeds allowance {limit}. "
            "No emergency history trimming was applied. Restore a compatible compaction "
            "checkpoint or explicitly recover the oversized history before continuing.")
        error.context_input_tokens = count
        error.context_input_limit = limit
        raise error

    async def get_messages_for_request_retaining(self, *, retain_contents, provider=None, token_budget=None,
                                                 hard_fit=False, conservative=False):
        view = await self._view()
        budget = self._calculate_budget(token_budget, provider)
        request = ChatRequest(messages=[Message(**row) for row in view])
        count = conservative_tokens(request) if conservative else self._estimate_tokens(public_messages(view))
        fits, decision = await request_fits(provider, request)
        if decision:
            count = (max(count, decision["input_tokens"]) if conservative
                     and decision["measurement_kind"] != "provider_count" else decision["input_tokens"])
            budget = min(budget, decision["input_limit_tokens"])
        if not fits or count > budget:
            self._oversize(count, budget)
        return view

    async def get_measured_request_view(self, *, provider, retain_contents, count_view, fit_output=None,
                                        conservative=False):
        view = await self._view()
        attempt = await count_view(view)
        if not isinstance(attempt, dict) or "dispatch" not in attempt:
            raise TypeError("count_view must return {dispatch, budget_decision}")
        measurement = self._measured_budget_decision(attempt)
        decision = attempt.get("budget_decision")
        count_calls = 1
        outcome = "unchanged"
        if decision and decision["estimated_input_tokens"] > decision["input_limit_tokens"]:
            # Output reserve relief may change generation options, never input.
            independent = decision.get("input_limit_independent_of_output") is True
            fitted = await self._fit_measured_output(fit_output, view, attempt) if fit_output and not independent else None
            if fitted:
                attempt, measurement, extra = fitted
                decision = attempt["budget_decision"]
                count_calls += extra
                outcome = "reduced_output"
            if decision["estimated_input_tokens"] > decision["input_limit_tokens"]:
                self._oversize(decision["estimated_input_tokens"], decision["input_limit_tokens"])
        if decision is None or conservative and measurement is None:
            budget = self._calculate_budget(None, provider)
            if decision is not None:
                budget = min(budget, decision["input_limit_tokens"])
            if conservative:
                if not isinstance(attempt["dispatch"], ChatRequest):
                    raise TypeError("Conservative fitting requires the exact ChatRequest dispatch")
                count = conservative_tokens(attempt["dispatch"])
            else:
                count = self._estimate_tokens(public_messages(view))
            if count > budget:
                self._oversize(count, budget)
        else:
            budget = decision["input_limit_tokens"]
        return {"base_view": view, "final_attempt": attempt, "outcome": outcome,
                "measured_before": measurement[0] if measurement else None,
                "measured_after": measurement[0] if measurement else None,
                "policy_budget": budget, "trigger": budget, "target": budget,
                "count_calls": count_calls, "transaction": None}
