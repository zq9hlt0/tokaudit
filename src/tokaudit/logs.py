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
- Tool traffic: ``tools``/``functions`` become a first ``tools`` message;
  tool calls and results are kept as compact JSON blocks.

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
from typing import Any, Dict, List, Optional, Tuple, Union

from .adapters import adapt

from .jsoninput import DuplicateJSONMember, unique_object


@dataclass
class Message:
    role: str
    text: str
    # Text-block ends and marker positions preserve explicit cache scope.
    # None means one text block, including legacy Python API messages.
    block_ends: Optional[Tuple[int, ...]] = None
    cache_points: Tuple[int, ...] = ()
    # One kind per block when a message carries tool payloads, so literal text
    # that looks like a rendered tool call never shares its cache identity.
    # Empty for text-only messages.
    kinds: Tuple[str, ...] = ()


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


_MARKERS = ("cache_control", "prompt_cache_breakpoint")

# (kind, text, carries a cache marker)
Block = Tuple[str, str, bool]


def _marked(part: Any) -> bool:
    return isinstance(part, dict) and any(key in part for key in _MARKERS)


def _render(value: Any) -> str:
    """Compact JSON in the logged key order, which providers cache by."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unmarked(part: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in part.items() if key not in _MARKERS}


def _text_part(part: Any) -> str:
    if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", None):
        raise ValueError("unsupported message content: only text and tool parts are represented")
    if not isinstance(part.get("text"), str):
        raise ValueError("text content must be a string")
    return part["text"]


def _block(part: Any) -> Block:
    kind = part.get("type") if isinstance(part, dict) else None
    if kind == "tool_use":
        if not isinstance(part.get("name"), str) or "input" not in part:
            raise ValueError("unsupported message content: tool_use needs a name and input")
        return "tool_use", _render(_unmarked(part)), _marked(part)
    if kind == "tool_result":
        body, marked = _unmarked(part), _marked(part)
        inner = body.get("content")
        if isinstance(inner, list):
            for item in inner:
                _text_part(item)
                marked = marked or _marked(item)
            body["content"] = [_unmarked(item) for item in inner]
        elif inner is not None and not isinstance(inner, str):
            raise ValueError("unsupported message content: tool_result must hold text")
        return "tool_result", _render(body), marked
    return "text", _text_part(part), _marked(part)


def _content_blocks(content: Any) -> List[Block]:
    """Accept represented content only; never silently discard other content."""
    if isinstance(content, str):
        return [("text", content, False)]
    if isinstance(content, list):
        return [_block(part) for part in content]
    raise ValueError("unsupported message content: expected a string or part list")


def _message(role: str, blocks: List[Block], split: bool) -> Message:
    """One message from its blocks; split keeps the block boundaries."""
    text = "".join(block[1] for block in blocks)
    if not split:
        return Message(role, text)
    ends, end = [], 0
    for _, part, _ in blocks:
        end += len(part)
        ends.append(end)
    points = tuple(i for i, block in enumerate(blocks) if block[2])
    kinds = tuple(block[0] for block in blocks)
    if all(kind == "text" for kind in kinds):
        kinds = ()
    return Message(role, text, tuple(ends), points, kinds)


def _definitions(obj: Dict[str, Any], rid: str) -> List[Block]:
    """Tool and function definitions, which providers cache ahead of the prompt."""
    blocks: List[Block] = []
    for field in ("tools", "functions"):
        value = obj.get(field)
        if value in (None, [], {}):
            continue
        if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
            raise ValueError(f"record {rid}: unsupported {field}: expected a list of objects")
        for item in value:
            function = item.get("function")
            marked = _marked(item) or _marked(function)
            item = _unmarked(item)
            if isinstance(function, dict):
                item["function"] = _unmarked(function)
            blocks.append((field, _render(item), marked))
    # Any other choice changes what the provider can reuse, and is not modelled.
    for field, default in (("tool_choice", ("auto", {"type": "auto"})),
                           ("function_call", ("auto",))):
        value = obj.get(field)
        if value not in (None, [], {}) and value not in default:
            raise ValueError(f"record {rid}: unsupported {field} setting; only auto is modelled")
    return blocks


def _calls(m: Dict[str, Any], rid: str) -> Tuple[List[Block], List[Block]]:
    """Blocks to put before and after a message's content."""
    before: List[Block] = []
    after: List[Block] = []
    # "name" tells function results apart; on other roles it stays ignored.
    for field in ("tool_call_id",) + (("name",) if m.get("role") == "function" else ()):
        value = m.get(field)
        if value in (None, "", [], {}):
            continue
        if not isinstance(value, str):
            raise ValueError(f"record {rid}: unsupported {field}: expected a string")
        before.append((field, _render({field: value}), False))
    calls = m.get("tool_calls")
    if calls not in (None, [], {}):
        if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            raise ValueError(f"record {rid}: unsupported tool_calls: expected a list of objects")
        after += [("tool_calls", _render(_unmarked(c)), _marked(c)) for c in calls]
    call = m.get("function_call")
    if call not in (None, [], {}):
        if not isinstance(call, dict):
            raise ValueError(f"record {rid}: unsupported function_call: expected an object")
        after.append(("function_call", _render(call), False))
    return before, after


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


def parse_record(obj: Dict[str, Any], idx: int = 0) -> Request:
    rid = str(obj.get("id") or f"req-{idx}")
    model = str(obj.get("model") or "unknown")
    ts = _parse_ts(obj.get("ts", obj.get("timestamp", obj.get("created"))))
    provider_hint = str(obj.get("provider") or "").lower()

    messages: List[Message] = []
    breakpoints: List[int] = []

    def add(role: str, blocks: List[Block], split: bool) -> None:
        messages.append(_message(role, blocks, split))
        if any(block[2] for block in blocks):
            breakpoints.append(len(messages) - 1)

    definitions = _definitions(obj, rid)
    if definitions:
        add("tools", definitions, True)

    system = obj.get("system")
    if system is not None:
        add("system", _content_blocks(system), isinstance(system, list))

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
        before, after = _calls(m, rid)
        content = m.get("content")
        if content is None and after:
            blocks: List[Block] = []
        else:
            blocks = _content_blocks(content)
        add(role, before + blocks + after,
            isinstance(content, list) or bool(before or after))

    if provider_hint in ("openai", "anthropic"):
        provider = provider_hint
    elif system is not None or model.lower().startswith(("claude",)):
        provider = "anthropic"
    elif model.lower().startswith(("gpt", "o1", "o3", "o4")):
        provider = "openai"
    else:
        provider = "generic"

    return Request(
        rid=rid, model=model, provider=provider,
        messages=messages, breakpoints=breakpoints, ts=ts,
        session_id=(str(obj["session_id"]) if obj.get("session_id") else None),
        cache_key=(
            str(obj.get("prompt_cache_key") or obj.get("cache_key"))
            if (obj.get("prompt_cache_key") or obj.get("cache_key"))
            else None
        ),
        actual_usage=_parse_actual_usage(obj.get("actual_usage"), rid),
    )


def load_log(path: str) -> List[Request]:
    requests: List[Request] = []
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
                    requests.append(parse_record(adapt(obj), idx))
                except ValueError as exc:
                    raise SystemExit(f"{path}:{idx + 1}: {exc}")
    except OSError as exc:
        raise SystemExit(f"{path}: cannot read log: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{path}: not valid UTF-8: {exc}") from exc
    if not requests:
        raise SystemExit(f"no requests found in {path}")
    return requests
