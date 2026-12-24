"""Emit an invented text-only trace with two declared offline cache scopes."""

import json

for i, scope in enumerate(('scope-a', 'scope-b', 'scope-a')):
    print(json.dumps({
        'id': 'demo-' + str(i + 1), 'ts': i,
        'provider': 'openai', 'model': 'gpt-6-astra',
        'cache_partition': scope,
        'prompt': 'A shared synthetic input for this cache comparison. ' * 200,
    }))
