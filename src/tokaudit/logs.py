"""Parsing of LLM request logs into normalized Request records.

Supported line formats (one JSON object per line, JSONL):

- OpenAI chat style: ``{"model": ..., "messages": [{"role", "content"}]}``
  where content is a string or a list of typed parts. A part carrying
  ``prompt_cache_breakpoint`` marks an explicit cache breakpoint.
- Anthropic messages style: ``{"model": "claude-...", "system": ...,
  "messages": [{"role", "content"}]}`` where content is a string or a list
  of content blocks. A block carrying ``cache_control`` marks an explicit
  cache breakpoint. A top-level ``system`` becomes the first message.
- Generic: ``{"prompt": "..."}`` (or ``text``) becomes a single user
  message.

Optional fields: ``id``, ``ts``/``timestamp``/``created`` (epoch seconds or
ISO-8601 string), ``provider`` (explicit override).

Prefix analysis renders each request with a deterministic canonical
template (``<role>`` headers + content, in order). Real providers render
with their own chat templates and may include hidden system content, so
absolute prefix lengths are approximate; *relative* reuse patterns across
requests from the same workload are preserved.
"""

from __future__ import annotations

import json

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from .adapters import adapt
from .native_usage import native_usage

from .jsoninput import DuplicateJSONMember, unique_object


@dataclass
class Message:
    role: str
    text: str
    # Text-block ends and marker positions preserve explicit cache scope.
    # None means one text block, including legacy Python API messages.
    block_ends: Optional[Tuple[int, ...]] = None
    cache_points: Tuple[int, ...] = ()


@dataclass
class Request:
    rid: str
    model: str
    provider: str
    messages: List[Message]
    breakpoints: List[int] = field(default_factory=list)
    ts: Optional[Union[int, float]] = None
    session_id: Optional[str] = None
    cache_key: Optional[str] = None
    # Provider-reported token usage when the source export includes it
    # (e.g. Helicone prompt_cache_read_tokens). Never synthesized.
    actual_usage: Optional[Dict[str, int]] = None
    # Set only for explicitly declared native usage, not legacy adapters or
    # caller-normalized counts (which lack a known source provider).
    actual_usage_provider: Optional[str] = None
    # Explicit offline label, not an API cache key or a value for display.
    cache_partition: Optional[str] = field(default=None, repr=False)

    def canonical(self) -> str:
        return "\n".join(f"<{m.role}>\n{m.text}" for m in self.messages)


def _parse_ts(value: Any) -> Optional[Union[int, float]]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        # json.loads accepts the non-standard NaN/Infinity literals; a
        # non-finite timestamp must not enter TTL arithmetic (NaN
        # comparisons are silently False), so treat it like an
        # unparseable string: no timestamp, conservative ordering.
        try:
            if not math.isfinite(value):
                return None
        except OverflowError:
            return None  # keep the finite-float-range timestamp input contract
        # Integer epoch seconds must reach exact TTL arithmetic unrounded.
        # Converting here can collapse distinct seconds before simulation.
        return value
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _content_to_text(content: Any) -> str:
    """Accept represented text only; never silently discard other content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", None):
                raise ValueError("unsupported message content: only text parts are represented")
            if not isinstance(part.get("text"), str):
                raise ValueError("text content must be a string")
            texts.append(part["text"])
        return "".join(texts)
    raise ValueError("unsupported message content: expected a string or text-part list")


def _message(role: str, content: Any) -> Message:
    text = _content_to_text(content)
    if not isinstance(content, list):
        return Message(role, text)
    ends, points, end = [], [], 0
    for index, part in enumerate(content):
        end += len(part["text"])
        ends.append(end)
        if "cache_control" in part or "prompt_cache_breakpoint" in part:
            points.append(index)
    return Message(role, text, tuple(ends), tuple(points))


def _breakpoint_marked(content: Any) -> bool:
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and (
                "cache_control" in part or "prompt_cache_breakpoint" in part
            ):
                return True
    return False



def _parse_actual_usage(value: Any, rid: str) -> Optional[Dict[str, int]]:
    """Read nonnegative integral counts without truncation or bool coercion.

    Integral floats and base-10 integer strings remain supported for exported
    formats. Missing optional usage is distinct from malformed present data.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"record {rid}: actual_usage must be an object or null")
    usage: Dict[str, int] = {}
    for k, v in value.items():
        try:
            if isinstance(v, bool):
                raise ValueError("boolean is not a token count")
            count = int(v)
            if count < 0 or (isinstance(v, float) and v != count):
                raise ValueError("token counts must be nonnegative integers")
        except (TypeError, OverflowError, ValueError) as exc:
            raise ValueError(
                f"record {rid}: actual_usage.{k} is not a nonnegative integer "
                f"({v!r}): {exc}"
            ) from exc
        usage[str(k)] = count
    return usage


def _check_cache_partition(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("cache_partition must be a non-blank string")
    return value


_CACHE_PARTITION_COVERAGE = "cache_partition must be supplied on every request or none"


def cache_partition_count(requests: Iterable[Request]) -> Optional[int]:
    partitions = set()
    unlabeled = False
    for request in requests:
        label = request.cache_partition
        if label is None:
            unlabeled = True
        else:
            partitions.add(_check_cache_partition(label))
        if partitions and unlabeled:
            raise ValueError(_CACHE_PARTITION_COVERAGE)
    return len(partitions) if partitions else None


def parse_record(obj: Dict[str, Any], idx: int = 0) -> Request:
    cache_partition = (_check_cache_partition(obj['cache_partition'])
                       if 'cache_partition' in obj else None)
    rid = str(obj.get("id") or f"req-{idx}")
    model = str(obj.get("model") or "unknown")
    ts = _parse_ts(obj.get("ts", obj.get("timestamp", obj.get("created"))))
    provider_hint = str(obj.get("provider") or "").lower()

    for field in ("tools", "functions", "tool_choice", "function_call"):
        if obj.get(field) not in (None, [], {}):
            raise ValueError(f"record {rid}: unsupported {field} configuration; export represented text-only requests")
    messages: List[Message] = []
    breakpoints: List[int] = []

    system = obj.get("system")
    if system is not None:
        messages.append(_message("system", system))
        if _breakpoint_marked(system):
            breakpoints.append(len(messages) - 1)

    raw_messages = obj.get("messages")
    if raw_messages is None:
        prompt = obj.get("prompt", obj.get("text"))
        if prompt is None:
            raise ValueError(f"record {rid}: no messages/prompt field")
        raw_messages = [{"role": "user", "content": prompt}]
    if not isinstance(raw_messages, list):
        raise ValueError(
            f"record {rid}: messages must be a list, got "
            f"{type(raw_messages).__name__}"
        )

    for m in raw_messages:
        if not isinstance(m, dict):
            raise ValueError(f"record {rid}: message is not an object")
        role = m.get("role", "user")
        if not isinstance(role, str) or not role:
            raise ValueError(f"record {rid}: message role must be a nonempty string")
        if role in ("tool", "function"):
            raise ValueError(f"record {rid}: unsupported tool/function message role")
        for field in ("tool_calls", "function_call", "tool_call_id"):
            if m.get(field) not in (None, [], {}):
                raise ValueError(f"record {rid}: unsupported {field} message payload")
        messages.append(
            _message(role, m.get("content"))
        )
        if _breakpoint_marked(m.get("content")):
            breakpoints.append(len(messages) - 1)

    if provider_hint in ("openai", "anthropic"):
        provider = provider_hint
    elif system is not None or model.lower().startswith(("claude",)):
        provider = "anthropic"
    elif model.lower().startswith(("gpt", "o1", "o3", "o4")):
        provider = "openai"
    else:
        provider = "generic"

    source_provider = None
    if 'provider_usage' in obj:
        if 'actual_usage' in obj:
            raise ValueError(f'record {rid}: supply provider_usage or actual_usage, not both')
        try:
            source_provider, actual_usage = native_usage(obj['provider_usage'], provider_hint)
        except ValueError as exc:
            raise ValueError(f'record {rid}: {exc}') from None
    else:
        actual_usage = _parse_actual_usage(obj.get('actual_usage'), rid)

    return Request(
        rid=rid, model=model, provider=provider,
        messages=messages, breakpoints=breakpoints, ts=ts,
        session_id=(str(obj["session_id"]) if obj.get("session_id") else None),
        cache_key=(
            str(obj.get("prompt_cache_key") or obj.get("cache_key"))
            if (obj.get("prompt_cache_key") or obj.get("cache_key"))
            else None
        ),
        actual_usage=actual_usage, actual_usage_provider=source_provider,
        cache_partition=cache_partition,
    )


def load_log(path: str) -> List[Request]:
    requests: List[Request] = []
    has_partitions = None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line, object_pairs_hook=unique_object)
                except DuplicateJSONMember as exc:
                    raise SystemExit(f"{path}:{idx + 1}: {exc}")
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"{path}:{idx + 1}: invalid JSON: {exc}")
                except RecursionError:
                    raise SystemExit(
                        f"{path}:{idx + 1}: JSON nested too deeply to parse"
                    )
                if not isinstance(obj, dict):
                    raise SystemExit(
                        f"{path}:{idx + 1}: expected a JSON object per line"
                    )
                try:
                    normalized = adapt(obj)
                    if normalized is not obj and 'provider_usage' in obj:
                        raise ValueError('provider_usage is supported only on plain request records')
                    request = parse_record(normalized, idx)
                    present = request.cache_partition is not None
                    if has_partitions is not None and present != has_partitions:
                        raise ValueError(_CACHE_PARTITION_COVERAGE)
                    has_partitions = present
                    requests.append(request)
                except ValueError as exc:
                    raise SystemExit(f"{path}:{idx + 1}: {exc}")
    except OSError as exc:
        raise SystemExit(f"{path}: cannot read log: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{path}: not valid UTF-8: {exc}") from exc
    if not requests:
        raise SystemExit(f"no requests found in {path}")
    return requests
