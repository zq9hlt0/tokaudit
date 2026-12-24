import json
from dataclasses import replace

import pytest

from tokaudit.adapters import adapt
from tokaudit.cli import main
from tokaudit.logs import load_log, parse_record
from tokaudit.prefix import simulate
from tokaudit.rules import ProviderRules
from tokaudit.whatif import run_scenarios

RULES = ProviderRules('openai', 8, 1800, 1.25, 0.1, False, True)
ENC = lambda text: list(text.encode('utf-8'))
A = 'partition-do-not-print-1'
B = 'partition-do-not-print-2'
SYSTEM = 'a reusable local policy section ' * 100


def row(i, *, partition=None, **fields):
    return dict(id=f'q{i}', provider='openai', model='gpt-6-astra', ts=i,
                prompt=SYSTEM, **({'cache_partition': partition} if partition else {}), **fields)


def write_log(path, rows):
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def test_interleaved_labels_match_independent_simulations_and_write_attribution():
    data = [parse_record(row(i, partition=p)) for i, p in enumerate((A, B, A))]
    pooled = simulate(data, ENC, RULES)
    independent = [simulate([r for r in data if r.cache_partition == p], ENC, RULES) for p in (A, B)]
    assert [c.read for c in pooled.per_request] == [0, 0, len(ENC(data[0].canonical()))]
    assert {c.rid: c for c in pooled.per_request} == {
        c.rid: c for sim in independent for c in sim.per_request
    }
    assert pooled.wasted_write_tokens == sum(s.wasted_write_tokens for s in independent) > 0
    assert pooled.cache_partition_count == 2
    legacy = simulate([replace(r, cache_partition=None) for r in data], ENC, RULES)
    assert legacy.per_request[1].read > 0 and legacy.wasted_write_tokens == 0
    assert legacy.cache_partition_count is None


def test_labels_compose_with_request_key_and_optional_session():
    specs = [(A, 'k', 's'), (B, 'k', 's'), (A, 'other', 's'), (A, 'k', 'other'), (A, 'k', 's')]
    data = [parse_record(row(i, partition=p, prompt_cache_key=k, session_id=s))
            for i, (p, k, s) in enumerate(specs)]
    for isolate, want in [(False, [False, False, False, True, True]),
                          (True, [False, False, False, False, True])]:
        report = simulate(data, ENC, RULES, isolate_sessions=isolate)
        assert [c.read > 0 for c in report.per_request] == want
    (dedup,) = run_scenarios(['dedup'], data, ENC, RULES)
    assert '(4 of 5 kept): q4' in dedup['notes'][0]


def test_random_pooled_simulation_matches_isolated_runs():
    import random

    rng = random.Random(9012)
    for _ in range(50):
        requests = [parse_record({**row(i, partition=rng.choice((A, B, 'three'))),
                                  'ts': rng.randrange(0, 4000),
                                  'prompt': rng.choice(('different policy A', 'different policy B')),
                                  'prompt_cache_key': rng.choice(('k', 'l')),
                                  'session_id': rng.choice(('s', 't'))}) for i in range(30)]
        for isolate in (False, True):
            pooled = simulate(requests, ENC, RULES, isolate_sessions=isolate)
            chunks = [simulate([r for r in requests if r.cache_partition == p], ENC, RULES,
                               isolate_sessions=isolate) for p in (A, B, 'three')]
            assert {c.rid: c for c in pooled.per_request} == {
                c.rid: c for chunk in chunks for c in chunk.per_request
            }
            assert pooled.wasted_write_tokens == sum(c.wasted_write_tokens for c in chunks)


def test_all_single_label_preserves_legacy_token_flows():
    before = [parse_record(row(i)) for i in range(2)]
    after = [replace(r, cache_partition=A) for r in before]
    legacy, labeled = (simulate(data, ENC, RULES) for data in (before, after))
    assert legacy.per_request == labeled.per_request
    assert legacy.wasted_write_tokens == labeled.wasted_write_tokens
    assert labeled.cache_partition_count == 1
    assert A not in repr(labeled) and A not in repr(after[0])


@pytest.mark.parametrize('invalid', [None, True, [], {}, 10, '', ' \t\n'])
def test_invalid_present_label_fails_closed(tmp_path, invalid):
    path = tmp_path / 'traffic.jsonl'
    write_log(path, [{**row(0), 'cache_partition': invalid}])
    with pytest.raises(SystemExit, match=r':1: cache_partition must be a non-blank string'):
        load_log(str(path))


@pytest.mark.parametrize('reverse', [True, False])
def test_missing_label_fails_before_any_report_across_provider_groups(tmp_path, capsys, reverse):
    path = tmp_path / 'traffic.jsonl'
    records = [row(0, partition=A), {**row(1), 'provider': 'anthropic'}]
    write_log(path, records[::-1] if reverse else records)
    output = tmp_path / 'report.json'
    output.write_text('existing', encoding='utf-8')
    with pytest.raises(SystemExit, match=r':2: cache_partition must be supplied on every request or none'):
        main(['analyze', str(path), '--tokenizer', 'estimate', '--format', 'json', '--output', str(output)])
    assert output.read_text(encoding='utf-8') == 'existing'
    assert capsys.readouterr().out == ''
    models = [parse_record(r) for r in records]
    for action in [lambda: simulate(models, ENC, RULES),
                   lambda: run_scenarios(['dedup'], models, ENC, RULES)]:
        with pytest.raises(ValueError, match='every request or none'):
            action()


@pytest.mark.parametrize('serialized', [False, True])
def test_outer_adapter_label_only(tmp_path, serialized):
    path = tmp_path / 'traffic.jsonl'
    body = {'prompt': SYSTEM, 'cache_partition': 'nested-untrusted', 'prompt_cache_key': 'k'}
    encoded = json.dumps(body) if serialized else body
    exports = [dict(request_id=f'q{i}', request_created_at=i,
                    request_model='gpt-6-astra', provider='openai', request_body=encoded,
                    cache_partition=p) for i, p in enumerate((A, B, A))]
    assert 'cache_partition' not in adapt({k: v for k, v in exports[0].items() if k != 'cache_partition'})
    write_log(path, exports)
    parsed = load_log(str(path))
    assert [r.cache_partition for r in parsed] == [A, B, A]
    assert [r.cache_key for r in parsed] == ['k'] * 3
    assert [c.read > 0 for c in simulate(parsed, ENC, RULES).per_request] == [False, False, True]


@pytest.mark.parametrize('format', ['json', 'md'])
def test_installed_cli_partitioned_preview_and_flags(tmp_path, capsys, format):
    path = tmp_path / 'traffic.jsonl'
    records = [{**row(i, partition=p), "prompt": SYSTEM * 4} for i, p in enumerate((A, B, A))]
    write_log(path, records)
    assert main(['analyze', str(path), '--tokenizer', 'estimate', '--format', format,
                 '--what-if', 'dedup', '--omit-content-previews', '--dup-max-shingles', '0']) == 0
    out = capsys.readouterr().out
    assert A not in out and B not in out
    assert 'caller-declared cache partitions' in out
    if format == 'json':
        report = json.loads(out)
        assert report['summary']['cache_partition_count'] == 2
        assert [r['cache_read'] > 0 for r in report['cache_simulation']] == [False, False, True]
        assert '(2 of 3 kept): q2' in report['what_if'][0]['notes'][0]
