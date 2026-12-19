"""Validate a compacted request without mechanically deleting or clipping history."""
import copy
import json
import math

from amplifier_core import ChatRequest, Message
from amplifier_core.llm_errors import ContextLengthError
from amplifier_module_context_simple import SimpleContextManager

from .summary import request_fits, public_messages


_IMAGE_TOKEN_ALLOWANCE = 2048


def _strip_media_in_content_list(parts):
    """Strip raw base64 media payloads from a recognized content block list."""
    new_parts = []
    images = 0
    changed = False
    for part in parts:
        if not isinstance(part, dict):
            new_parts.append(part)
            continue
        btype = part.get("type")
        if not isinstance(btype, str):
            new_parts.append(part)
            continue
        if btype == "image" and isinstance(part.get("source"), dict):
            images += 1
            src = part["source"]
            if isinstance(src.get("data"), str) and len(src["data"]) > 64:
                new_parts.append({**part, "source": {**src, "data": "<image_data>"}})
                changed = True
            else:
                new_parts.append(part)
        elif btype in {"image_url", "input_image"} and "image_url" in part:
            images += 1
            new_parts.append({**part, "image_url": "<image_url>"})
            changed = True
        elif btype == "tool_result":
            part_copy = None
            for field in ("content", "output"):
                if isinstance(part.get(field), list):
                    nested_parts, nested_imgs, nested_changed = _strip_media_in_content_list(part[field])
                    images += nested_imgs
                    if nested_changed:
                        if part_copy is None:
                            part_copy = dict(part)
                        part_copy[field] = nested_parts
                        changed = True
            new_parts.append(part_copy if part_copy is not None else part)
        else:
            new_parts.append(part)
    return (new_parts if changed else parts), images, changed


def _strip_media_payloads(dumped_request):
    """Return (sanitized_request, image_count) stripping raw base64 media ONLY in message content blocks.

    Restricts stripping strictly to recognized media blocks inside top-level
    ``messages[*].content`` lists (and nested ``tool_result.content`` block
    lists, never recursing into tool arguments, tool schemas, or arbitrary
    dicts) and preserves any unrelated sibling keys.
    """
    if not isinstance(dumped_request, dict):
        return dumped_request, 0
    messages = dumped_request.get("messages")
    if not isinstance(messages, list):
        return dumped_request, 0
    new_messages = []
    images = 0
    changed = False
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            new_messages.append(msg)
            continue
        new_parts, msg_imgs, msg_changed = _strip_media_in_content_list(msg["content"])
        images += msg_imgs
        if msg_changed:
            changed = True
            new_messages.append({**msg, "content": new_parts})
        else:
            new_messages.append(msg)
    if not changed:
        return dumped_request, images
    return {**dumped_request, "messages": new_messages}, images


def _serialized_media_aware_size(request):
    dumped = request.model_dump(mode="json", exclude_none=True)
    sanitized, image_count = _strip_media_payloads(dumped)
    return (
        len(json.dumps(sanitized, ensure_ascii=False).encode()),
        len(request.messages),
        image_count,
    )


def conservative_tokens(request):
    # Include structured tool arguments, tools and overlays when no authoritative
    # count exists. Strip raw base64 image bytes inside message content blocks so
    # screenshots use a bounded per-image allowance rather than 1 token per base64 byte.
    payload_bytes, message_count, image_count = _serialized_media_aware_size(request)
    return payload_bytes + 16 * message_count + image_count * _IMAGE_TOKEN_ALLOWANCE


def calibrated_floor_tokens(request):
    # Media-aware, full-request heuristic floor (including tool args, nested results,
    # tools, and overlays) at ~3 UTF-8 bytes/token: prevents gross under-reporting from
    # estimate-only providers while avoiding 1-byte-per-token false rejections.
    payload_bytes, message_count, image_count = _serialized_media_aware_size(request)
    return math.ceil(payload_bytes / 3) + 16 * message_count + image_count * _IMAGE_TOKEN_ALLOWANCE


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
        fits, decision = await request_fits(provider, request)
        if decision:
            # Trust exact provider_count decisions directly; for estimate-only
            # decisions, enforce a media-aware calibrated floor (~3 UTF-8 bytes/token)
            # so naive estimate-only providers cannot drop the local size estimate to 0.
            if decision.get("measurement_kind") == "provider_count":
                count = decision["input_tokens"]
            else:
                floor = (
                    calibrated_floor_tokens(request)
                    if conservative
                    else self._estimate_tokens(public_messages(view))
                )
                count = max(decision["input_tokens"], floor)
            budget = min(budget, decision["input_limit_tokens"])
        else:
            count = conservative_tokens(request) if conservative else self._estimate_tokens(public_messages(view))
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
        if decision is None:
            budget = self._calculate_budget(None, provider)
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
            # Enforce explicit max_tokens only on continuation/conservative admission
            # where an omission recovery path exists (and preserve reduced_output relief).
            if self.max_tokens is not None and conservative and outcome != "reduced_output":
                cap = self._calculate_budget(None, provider) if measurement is None else self.max_tokens
                budget = min(budget, cap)
            effective_count = decision["estimated_input_tokens"]
            if measurement is None and conservative:
                if not isinstance(attempt["dispatch"], ChatRequest):
                    raise TypeError("Conservative fitting requires the exact ChatRequest dispatch")
                effective_count = max(effective_count, calibrated_floor_tokens(attempt["dispatch"]))
            if effective_count > budget:
                self._oversize(effective_count, budget)
        return {"base_view": view, "final_attempt": attempt, "outcome": outcome,
                "measured_before": measurement[0] if measurement else None,
                "measured_after": measurement[0] if measurement else None,
                "policy_budget": budget, "trigger": budget, "target": budget,
                "count_calls": count_calls, "transaction": None}
