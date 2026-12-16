"""Optional, session-owned checkpoint maintenance on a settled turn."""
import asyncio
import copy
import inspect
import logging

from .errors import CompactionError
from .measurement import RequestMeasurement, supports_native_for
from .checkpoint import digest
from .maintenance_diagnostics import Attempt, admission

# These are the derived pieces exported or restored together. Canonical history,
# operation state and the host's authority never move between contexts.
_FIELDS = ("summary", "summary_identity", "summary_omitted_indices", "evidence_refs",
           "_summary_progress", "_restored_progress", "summary_failure", "recovery",
           "checkpoint_status", "_foreground_native_refusal", "_checkpoint_legacy_foreground")


def _writer_guard(context):
    # The durable mount deliberately resolves this capability lazily. Its
    # forwarding function stays the same when the host changes actual writers.
    callback = context.persist_checkpoint
    resolve = context._host_capability
    selected = resolve("context.persist_checkpoint") if resolve else None

    def current():
        return (context.persist_checkpoint is callback and context._host_capability is resolve
                and (resolve is None or callable(selected) and resolve("context.persist_checkpoint") is selected))

    return current


def after_response(context, provider, retain_contents, input_tokens, output_tokens, prompt_characters):
    """Plan one checkpoint from an already confirmed reply; do not start it here."""
    if (any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens, prompt_characters))
            or input_tokens == 0 or prompt_characters == 0 or not context.requires_measured_foreground
            or callable(getattr(provider, "request_budget", None)) or callable(getattr(provider, "stream", None))
            or not callable(getattr(provider, "complete", None)) or context.summary_provider is not None
            or supports_native_for(provider, getattr(provider, "default_model", None))
            or not context.messages or context.messages[-1].get("role") != "assistant"):
        return None
    fitter = context._fitter()
    budget = fitter._calculate_budget(None, provider)
    window = fitter._budget_provenance.get("context_window", budget)
    if input_tokens + output_tokens > window:
        return None
    # The preceding dispatch reports its own cost, including tools and instructions.
    # One more similarly sized prompt is a forecast for scheduling, not admission.
    anticipated_prompt = (prompt_characters + 3) // 4
    forecast = input_tokens + output_tokens + anticipated_prompt
    if forecast < budget * context.config.get("summarize_trigger", 0.70):
        return None

    def identity():
        return (context.checkpoint_identity() if context.checkpoint_identity else None,
                getattr(provider, "name", None), getattr(provider, "default_model", None))

    selected = copy.deepcopy(identity())
    checkpoint_identity = selected[0] if selected[0] is not None else {"provider": selected[1], "model": selected[2]}

    def available():
        return (not context._ordinary_transition and not context.recovery
                and not context._summary_progress and not context._restored_progress
                and not context._foreground_unconfirmed and not context.summary_failure
                and context.checkpoint_status.get("status") != "rejected"
                and (context.summary is None or isinstance(context.summary[1], str)
                     and context.summary_identity == checkpoint_identity))

    writer_current = _writer_guard(context)
    if not available() or not writer_current():
        return None
    revision, config, checkpoint = context.revision, copy.deepcopy(context.config), context._checkpoint_state()
    operations_current = context._operations_guard(context.active_operations() if context.active_operations else None)
    retained, consumed = tuple(retain_contents), False

    def settle():
        # Execution-end hooks may have stopped or superseded this exact reply.
        nonlocal consumed
        if consumed:
            return False
        consumed = True
        if (context.revision != revision or context.config != config or identity() != selected
                or context._checkpoint_state() != checkpoint or not operations_current() or not available() or not writer_current()):
            return False
        return schedule(context, provider, None, retained, anticipated_prompt_tokens=anticipated_prompt,
                        writer_current=writer_current)

    return settle


def schedule(context, provider, count_view, retain_contents, *, anticipated_prompt_tokens=0,
             writer_current=None, waiting=False):
    selected_model = getattr(provider, "default_model", None)
    provider_name = getattr(provider, "name", type(provider).__name__)
    checkpoint_now = context._checkpoint_state()
    backoff = getattr(context, "_maintenance_failure_backoff", None)
    in_backoff = False
    if isinstance(backoff, dict):
        same_scope = (
            backoff.get("provider") == provider_name
            and backoff.get("model") == selected_model
            and backoff.get("checkpoint") == digest(checkpoint_now)
        )
        if same_scope and context.revision < backoff.get("until_revision", 0):
            in_backoff = True
        elif not same_scope:
            context._maintenance_failure_backoff = None
    reason = ("unsupported" if not context.requires_measured_foreground else
              "not_requested" if not (context._maintenance_requested or anticipated_prompt_tokens) else
              "already_running" if context._maintenance_task is not None else
              "context_locked" if context.lock.locked() else
              "revision_already_attempted" if context._maintenance_revision == context.revision else
              "failure_backoff" if in_backoff else
              "transition_pending" if context._ordinary_transition is not None else
              "unconfirmed_paid_work" if context._foreground_unconfirmed else
              "stopped" if context._is_cancelled and context._is_cancelled() else None)
    admission(context, reason, waiting)
    if reason is not None:
        return False
    revision = context.revision
    config = copy.deepcopy(context.config)
    identity = copy.deepcopy(context.checkpoint_identity()) if context.checkpoint_identity else None
    operations = copy.deepcopy(context.active_operations()) if context.active_operations else None
    operations_current = context._operations_guard(operations)
    retain = tuple(retain_contents)
    if waiting and writer_current is None:
        writer_current = _writer_guard(context)
    context._maintenance_requested = False
    context._maintenance_revision = revision

    history = context.messages
    history_snapshot = list(history)
    source_revision = {"messages": len(history), "sha256": digest(history)} if waiting else None
    checkpoint = copy.deepcopy(context._checkpoint_state())
    selected = getattr(provider, "default_model", None)
    paid = None
    observation = Attempt(context, revision, waiting)
    worker = None

    def current():
        source_current = context.revision == revision
        if waiting or paid is not None and paid.allow_append:
            source_current = (context.messages is history and context._checkpoint_state() == checkpoint
                              and getattr(provider, "default_model", None) == selected
                              and (not waiting or context._same_prefix(
                                  {"source_revision": source_revision}, context.messages)))
        return (source_current and (writer_current is None or writer_current()) and context.config == config
                and context._ordinary_transition is None and not task.cancelling()
                and context._maintenance_task is task and (waiting or operations_current())
                and not (context._is_cancelled and context._is_cancelled())
                and (context.checkpoint_identity is None or context.checkpoint_identity() == identity))

    async def maintain():
        nonlocal worker
        observation.phase("preparing")
        if not current():
            observation.phase("superseded")
            return
        # Generation works on private state. A provider may finish even after
        # cancellation. Only a still-current snapshot can publish its result.
        worker = copy.copy(context)
        worker.messages = list(history_snapshot)
        worker.config = config
        worker._settled_maintenance = True
        if context.hooks is not None:
            class MaintenanceHooks:
                async def emit(self, event, data):
                    return await context.hooks.emit(event, {**data, "context_work": "settled_maintenance"})
            worker.hooks = MaintenanceHooks()
        worker._is_cancelled = lambda: not current()
        for name in _FIELDS:
            setattr(worker, name, copy.deepcopy(getattr(context, name)))

        async def pay(invoke, input_key):
            nonlocal paid
            if anticipated_prompt_tokens or waiting:
                from .pending_foreground import PaidPrefix
                # Waiting maintenance also supports native checkpoints, which
                # have no semantic summary-progress record. Bind the complete
                # immutable snapshot: later appends are safe, replacements must
                # never publish the old result.
                paid_source = source_revision if waiting else worker._summary_progress["source_revision"]
                paid = PaidPrefix(task, provider, paid_source, current, writer_current, waiting=waiting)
                context._paid_settled_prefix = paid
            async def observed_invoke():
                observation.phase("generating")
                observation.row["paidCalls"] += 1
                return await invoke()
            response = await context._paid_compaction(observed_invoke, input_key)
            if paid is not None and paid.allow_append and not context._same_prefix(
                    {"source_revision": paid.source_revision}, context.messages):
                raise asyncio.CancelledError()
            return response

        worker._paid_compaction = pay

        async def publish():
            observation.phase("saving")
            async with context.lock:
                if not current():
                    raise asyncio.CancelledError()
                fields = _FIELDS
                if paid is not None and paid.allow_append:
                    # The already-paid note must still cover the exact original
                    # bytes. Whole-history evidence belongs to the current host.
                    if (context._checkpoint_state() != checkpoint
                            or not context._same_prefix({"source_revision": paid.source_revision}, context.messages)):
                        raise asyncio.CancelledError()
                    if context.revision != revision:
                        fields = tuple(name for name in _FIELDS if name != "evidence_refs")
                previous = {name: getattr(context, name) for name in fields}
                for name in fields:
                    setattr(context, name, copy.deepcopy(getattr(worker, name)))
                try:
                    if context.persist_checkpoint:
                        saved = context.persist_checkpoint()
                        if inspect.isawaitable(saved):
                            saved = await saved
                        if saved is False:
                            raise RuntimeError("Checkpoint storage declined the candidate")
                    if paid is not None and paid.allow_append:
                        paid.committed_checkpoint = copy.deepcopy(context._checkpoint_state())
                except (Exception, asyncio.CancelledError):
                    # A suffix replacement may already have invalidated parts
                    # of the derived state; never restore a stale pointer.
                    if context.revision == revision or (paid is not None and paid.allow_append
                            and context.messages is history and context.summary == worker.summary):
                        for name, value in previous.items():
                            setattr(context, name, value)
                    raise
            observation.row["checkpointPublished"] = True
            observation.row["checkpointSaved"] = context.persist_checkpoint is not None
            context._maintenance_failure_backoff = None
            observation.phase("preparing")
            return True

        worker.persist_checkpoint = publish
        try:
            await worker._prepare(provider, None, retain,
                                  RequestMeasurement(lambda view: observation.count(count_view, view)) if count_view else None,
                                  ordinary=True, operations_guard=current,
                                  anticipated_prompt_tokens=anticipated_prompt_tokens)
        except CompactionError as error:
            if error.code == "native_input_oversized" and current():
                context._foreground_native_refusal = worker._foreground_native_refusal
                # The foreground may have its own fit failure. Keep the last
                # confirmed native refusal visible alongside the active checkpoint.
                context.checkpoint_status = {**context.checkpoint_status,
                    "lastNativeFailure": copy.deepcopy(worker.checkpoint_status["failure"])}
            raise
        if worker.summary != context.summary:
            await publish()

    def finished(done):
        if paid is not None and context._paid_settled_prefix is paid:
            context._paid_settled_prefix = None
        if context._maintenance_task is done:
            context._maintenance_task = None
            context._maintenance_waiting = False
        error = None if done.cancelled() else done.exception()
        observation.finish("cancelled_or_superseded" if done.cancelled() or observation.row["phase"] == "superseded" else
                           "failed" if error is not None else
                           "saved" if observation.row["checkpointSaved"] else
                           "installed" if observation.row["checkpointPublished"] else "no_checkpoint",
                           error, worker.last_budget if worker is not None else None)
        if error is not None:
            # Record bounded exponential revision backoff on repeated non-retryable
            # background failures (e.g. native_measurement_unavailable, InvalidRequestError,
            # native_no_reduction) so broken endpoints never spin 100+ times on every turn.
            # native_input_oversized uses _foreground_native_refusal for 0-cost refusal.
            err_code = getattr(error, "code", type(error).__name__)
            retryable = getattr(error, "retryable", False)
            # Never engage failure backoff on benign deferrals (e.g. ordinary_compaction_deferred)
            # or native_input_oversized (which uses _foreground_native_refusal for 0-cost refusal).
            is_benign_deferral = (
                err_code == "ordinary_compaction_deferred"
                or (isinstance(err_code, str) and err_code.endswith("_deferred"))
            )
            if not retryable and err_code != "native_input_oversized" and not is_benign_deferral:
                prev = getattr(context, "_maintenance_failure_backoff", None)
                ckpt_digest = digest(checkpoint)
                same = (
                    isinstance(prev, dict)
                    and prev.get("provider") == provider_name
                    and prev.get("model") == selected
                    and prev.get("checkpoint") == ckpt_digest
                )
                fail_count = (prev.get("count", 0) + 1) if same else 1
                # Engage backoff starting on the 2nd consecutive failure so
                # single-retry dedup tests still run normally while storms stop.
                step = min(32, 4 * (2 ** min(fail_count - 2, 3))) if fail_count >= 2 else 0
                context._maintenance_failure_backoff = {
                    "code": err_code,
                    "provider": provider_name,
                    "model": selected,
                    "checkpoint": ckpt_digest,
                    "count": fail_count,
                    "until_revision": context.revision + step,
                }
            # The bounded public diagnostic keeps the reason without exposing
            # arbitrary exception text or making observer I/O own settlement.
            logging.getLogger(__name__).info("Settled compaction deferred (%s)", type(error).__name__)

    task = asyncio.create_task(maintain(), name="context-managed-settled-compaction")
    context._maintenance_task = task
    context._maintenance_waiting = waiting
    task.add_done_callback(finished)
    return True
