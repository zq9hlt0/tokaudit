"""Grounded native usage mappings, explicitly paired and separate from modeling."""
import json

import pytest

from tokaudit.cli import main
from tokaudit.logs import load_log, parse_record
from tokaudit.prefix import RequestCost, SimulationResult
from tokaudit.report import _provider_reported


def row(schema, usage, provider=None):
    p = provider or schema.split('-', 1)[0]
    return {'id': 'native-1', 'model': 'gpt-6-astra' if p == 'openai' else 'claude-opus-4-6',
            'provider': p, 'prompt': 'text-only input',
            'provider_usage': {'schema': schema, 'usage': usage}}


@pytest.mark.parametrize('schema,usage,wanted', [
    ('openai-chat', {'prompt_tokens': 2000, 'prompt_tokens_details': {'cached_tokens': 512}},
     {'prompt_tokens': 2000, 'cache_read_tokens': 512}),
    ('openai-chat', {'prompt_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 0,
                                                                   'audio_tokens': 0}},
     {'prompt_tokens': 100, 'cache_read_tokens': 0}),
    ('openai-chat', {'prompt_tokens': 0}, {'prompt_tokens': 0}),
    ('openai-responses', {'input_tokens': 12000, 'input_tokens_details': {
        'cached_tokens': 4000, 'cache_write_tokens': 7000,
        'cache_write_tokens_details': {'ttl_30m_tokens': 6000, 'ttl_12h_tokens': 1000}}},
     {'prompt_tokens': 12000, 'cache_read_tokens': 4000, 'cache_write_tokens': 7000}),
    ('openai-responses', {'input_tokens': 200, 'input_tokens_details': {'cache_write_tokens': 0}},
     {'prompt_tokens': 200, 'cache_write_tokens': 0}),
    ('openai-responses', {'input_tokens_details': {'cached_tokens': 0}}, {'cache_read_tokens': 0}),
    ('anthropic-messages', {'input_tokens': 100, 'cache_read_input_tokens': 1500,
                            'cache_creation_input_tokens': 400,
                            'cache_creation': {'ephemeral_5m_input_tokens': 200,
                                               'ephemeral_1h_input_tokens': 200}},
     {'prompt_tokens': 2000, 'cache_read_tokens': 1500, 'cache_write_tokens': 400}),
    ('anthropic-messages', {'input_tokens': 54, 'cache_read_input_tokens': 0,
                            'cache_creation_input_tokens': 0},
     {'prompt_tokens': 54, 'cache_read_tokens': 0, 'cache_write_tokens': 0}),
    ('anthropic-messages', {'input_tokens': 123, 'cache_read_input_tokens': 0}, {'cache_read_tokens': 0}),
    ('anthropic-messages', {'input_tokens': 3, 'cache_read_input_tokens': None,
                            'cache_creation_input_tokens': 10}, {'cache_write_tokens': 10}),
    ('anthropic-messages', {'input_tokens': 123}, {}),
])
def test_native_fields_normalize_without_inference_or_double_count(schema, usage, wanted):
    source = row(schema, usage)
    original = json.dumps(source)
    req = parse_record(source)
    assert req.actual_usage == wanted
    assert req.actual_usage_provider == source['provider']
    assert req.messages[0].text == 'text-only input'
    assert json.dumps(source) == original


@pytest.mark.parametrize('bad', [None, 0, 'private sample', ['wrong'], {}, {'schema': {}},
    {'schema': {}, 'usage': {}}, {'schema': 'private-schema', 'usage': {}},
    {'schema': 'openai-chat', 'usage': [], 'extra': 3}])
def test_invalid_wrapper_and_schema_are_rejected_without_echo(bad):
    source = row('openai-chat', {})
    source['provider_usage'] = bad
    with pytest.raises(ValueError, match='provider_usage') as caught:
        parse_record(source)
    assert 'private' not in str(caught.value)


@pytest.mark.parametrize('schema,usage', [
    ('openai-chat', {'prompt_tokens': '10'}),
    ('openai-chat', {'prompt_tokens': True}),
    ('openai-chat', {'prompt_tokens': -1}),
    ('openai-chat', {'prompt_tokens': 1.0}),
    ('openai-chat', {'prompt_tokens_details': None}),
    ('openai-chat', {'prompt_tokens_details': {'cached_tokens': False}}),
    ('openai-chat', {'prompt_tokens': 10, 'prompt_tokens_details': {'cached_tokens': 11}}),
    ('openai-chat', {'input_tokens': 10}),
    ('openai-responses', {'usageDetails': 'ignored', 'input_tokens_details': []}),
    ('openai-responses', {'input_tokens': 100, 'input_tokens_details': {'cached_tokens': 60,
                                                                    'cache_write_tokens': 41}}),
    ('openai-responses', {'input_tokens': 100, 'cache_creation_input_tokens': 50}),
    ('anthropic-messages', {'input_tokens': None}),
    ('anthropic-messages', {'cache_read_input_tokens': 0.5}),
    ('anthropic-messages', {'prompt_tokens_details': {'cached_tokens': 0}}),
])
def test_bad_known_fields_fail_closed(schema, usage):
    with pytest.raises(ValueError, match='provider_usage'):
        parse_record(row(schema, usage))


@pytest.mark.parametrize('foreign', [
    {'cache_write_tokens': 110},
    {'cache_write_tokens': 'not a count'},
    {'cache_write_tokens_details': {'ttl_30m_tokens': 110}},
    {'cache_write_tokens_details': False},
])
def test_chat_rejects_recognized_responses_only_write_details(foreign):
    usage = {'prompt_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 10, **foreign}}
    with pytest.raises(ValueError, match='contradict its schema'):
        parse_record(row('openai-chat', usage))


def test_chat_keeps_known_usage_with_unrelated_forward_compatible_details():
    usage = {'prompt_tokens': 100, 'prompt_tokens_details': {
        'cached_tokens': 10, 'novel_modality': {'count': 9}}}
    assert parse_record(row('openai-chat', usage)).actual_usage == {
        'prompt_tokens': 100, 'cache_read_tokens': 10,
    }


@pytest.mark.parametrize('provider', [None, 'generic', 'anthropic'])
def test_model_inference_cannot_bypass_explicit_provider_tag(provider):
    source = row('openai-chat', {'prompt_tokens': 23})
    source.pop('provider')
    if provider is not None:
        source['provider'] = provider
    with pytest.raises(ValueError, match='explicit provider matching'):
        parse_record(source)


def test_normalized_usage_and_native_sidecar_are_mutually_exclusive():
    source = row('openai-chat', {'prompt_tokens': 6})
    source['actual_usage'] = None
    with pytest.raises(ValueError, match='not both'):
        parse_record(source)


def test_bare_usage_stays_unsupported_instead_of_guessing():
    source = {'provider': 'openai', 'prompt': 'plain text', 'usage': {'prompt_tokens': 42}}
    assert parse_record(source).actual_usage is None


def test_gateway_adapter_cannot_silently_lose_a_native_sidecar(tmp_path):
    source = {'request_id': 'gateway-1', 'request_body': {'prompt': 'text'},
              'provider_usage': {'schema': 'openai-responses', 'usage': {'input_tokens': 42}}}
    p = tmp_path / 'log.jsonl'
    p.write_text('\n' + json.dumps(source) + '\n', encoding='utf-8')
    with pytest.raises(SystemExit, match=':2: provider_usage is supported only on plain request'):
        load_log(str(p))


def test_duplicate_json_member_in_native_usage_rejected_at_physical_line(tmp_path):
    p = tmp_path / 'log.jsonl'
    p.write_text('\n{"provider":"openai","prompt":"x","provider_usage":{"schema":"openai-chat",'
                 '"usage":{"prompt_tokens":10,"prompt_tokens":11}}}\n', encoding='utf-8')
    with pytest.raises(SystemExit, match=':2: .*duplicate'):
        load_log(str(p))


def test_actual_usage_of_other_provider_does_not_enter_comparison():
    native = parse_record(row('openai-chat', {'prompt_tokens': 20}))
    sim = SimulationResult('anthropic', [RequestCost(native.rid, 12, 0, 0, 12, 12., 12.)], 12., 12., 0)
    report = _provider_reported([native], sim)
    assert report['requests_with_usage'] == 1
    assert report['requests_compared'] == 0
    assert report['actual_prompt_tokens'] is None
    assert 'different provider simulation' in report['note']


def test_native_usage_changes_diagnostics_not_simulation(tmp_path, capsys):
    source = row('openai-responses', {'input_tokens': 2600, 'input_tokens_details': {
        'cached_tokens': 700, 'cache_write_tokens': 90}})
    source['prompt'] = 'standard long context ' * 2500
    p = tmp_path / 'log.jsonl'
    p.write_text(json.dumps(source), encoding='utf-8')
    args = ['analyze', str(p), '--tokenizer', 'estimate', '--format', 'json']
    assert main(args) == 0
    with_details = json.loads(capsys.readouterr().out)
    assert with_details['provider_reported']['coverage'] == {
        'prompt_tokens': 1, 'cache_read_tokens': 1, 'cache_write_tokens': 1,
    }
    for name, expected in [('prompt_tokens', 2600), ('cache_read_tokens', 700), ('cache_write_tokens', 90)]:
        assert with_details['provider_reported']['actual_' + name] == expected
    source.pop('provider_usage')
    p.write_text(json.dumps(source), encoding='utf-8')
    assert main(args) == 0
    without_details = json.loads(capsys.readouterr().out)
    assert without_details['provider_reported'] is None
    with_details.pop('provider_reported')
    without_details.pop('provider_reported')
    assert with_details == without_details
