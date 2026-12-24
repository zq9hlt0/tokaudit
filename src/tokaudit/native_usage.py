"""Explicit native response-usage normalization for plain request logs.

No provider auto-detection from opaque usage keys; callers label the schema
and attach a usage object they have already paired with the request.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


_PROVIDER_BY_SCHEMA = {
    'openai-chat': 'openai',
    'openai-responses': 'openai',
    'anthropic-messages': 'anthropic',
}


def _count(payload: Dict, key: str, path: str, *, nullable=False) -> Optional[int]:
    if key not in payload or (nullable and payload[key] is None):
        return None
    value = payload[key]
    if type(value) is not int or value < 0:
        raise ValueError(f'{path}.{key} must be a nonnegative JSON integer')
    return value


def native_usage(value: Any, provider_hint: str) -> Tuple[str, Dict[str, int]]:
    """Read only the documented text-input token counts of the named schema."""
    if not isinstance(value, dict) or set(value) != {'schema', 'usage'}:
        raise ValueError('provider_usage must contain exactly schema and usage')
    schema = value['schema']
    if not isinstance(schema, str) or schema not in _PROVIDER_BY_SCHEMA:
        raise ValueError('provider_usage schema must be openai-chat, openai-responses, or anthropic-messages')
    provider = _PROVIDER_BY_SCHEMA[schema]
    if provider_hint != provider:
        raise ValueError('provider_usage requires an explicit provider matching its schema')
    payload = value['usage']
    if not isinstance(payload, dict):
        raise ValueError('provider_usage.usage must be an object')

    path = 'provider_usage.usage'
    if schema == 'anthropic-messages':
        foreign = {'prompt_tokens', 'prompt_tokens_details', 'input_tokens_details'}
        if foreign.intersection(payload):
            raise ValueError('provider_usage token fields contradict its schema')
        ordinary = _count(payload, 'input_tokens', path)
        read = _count(payload, 'cache_read_input_tokens', path, nullable=True)
        write = _count(payload, 'cache_creation_input_tokens', path, nullable=True)
        # The fields are exclusive buckets. A missing (or null) bucket does
        # not prove zero, so avoid inventing a partial inclusive total.
        total = ordinary + read + write if None not in (ordinary, read, write) else None
    else:
        chat = schema == 'openai-chat'
        root = 'prompt_tokens' if chat else 'input_tokens'
        field = root + '_details'
        other = 'input_tokens' if chat else 'prompt_tokens'
        foreign = {other, other + '_details', 'cache_read_input_tokens',
                   'cache_creation_input_tokens', 'cache_creation'}
        if foreign.intersection(payload):
            raise ValueError('provider_usage token fields contradict its schema')
        total = _count(payload, root, path)
        details = payload.get(field, {})
        if not isinstance(details, dict):
            raise ValueError(f'{path}.{field} must be an object')
        if chat and {'cache_write_tokens', 'cache_write_tokens_details'}.intersection(details):
            raise ValueError('provider_usage token fields contradict its schema')
        read = _count(details, 'cached_tokens', f'{path}.{field}')
        write = None if chat else _count(details, 'cache_write_tokens', f'{path}.{field}')
        # OpenAI's reported total already includes the observed buckets.
        if total is not None and (read or 0) + (write or 0) > total:
            raise ValueError('provider_usage reported cache buckets exceed the reported input total')

    return provider, {k: v for k, v in (
        ('prompt_tokens', total), ('cache_read_tokens', read), ('cache_write_tokens', write),
    ) if v is not None}
