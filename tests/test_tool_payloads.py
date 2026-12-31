"""Tool definitions, calls and results are counted and keep their own identity."""
import json

from tokaudit.cli import main
from tokaudit.logs import parse_record
from tokaudit.prefix import simulate
from tokaudit.rules import load_rules
from tokaudit.tokenizers import get_backend
from tokaudit.whatif import _dedup

LONG = "Look up one order by its identifier and return its current state. " * 400
CLAUDE = "claude-fable-5"


def tool(description=LONG, **extra):
    return {"name": "lookup", "description": description,
            "input_schema": {"type": "object"}, **extra}


def turn(rid, ts, messages, **extra):
    return parse_record({"id": rid, "ts": ts, "model": CLAUDE, "messages": messages, **extra})


def reads(requests):
    result = simulate(requests, get_backend("estimate").encode,
                      load_rules().for_provider("anthropic"))
    return [cost.read for cost in result.per_request]


ASK = [{"role": "user", "content": "Where is order 7?"}]


def test_openai_agent_turn_is_represented_in_order():
    request = parse_record({"model": "gpt-4o", "tool_choice": "auto",
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "messages": ASK + [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"id\": 7}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "shipped"}]})
    assert [m.role for m in request.messages] == ["tools", "user", "assistant", "tool"]
    assert request.messages[2].kinds == ("tool_calls",)
    assert request.messages[3].kinds == ("tool_call_id", "text")
    assert request.messages[3].text == '{"tool_call_id":"c1"}shipped'


def test_anthropic_tool_blocks_keep_key_order():
    use = {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"b": 1, "a": 2}}
    done = {"type": "tool_result", "tool_use_id": "t1",
            "content": [{"type": "text", "text": "shipped", "cache_control": {"type": "ephemeral"}}]}
    request = turn("a", 0, [{"role": "assistant", "content": [use]},
                            {"role": "user", "content": [done]}])
    assert '"input":{"b":1,"a":2}' in request.messages[0].text
    assert "cache_control" not in request.messages[1].text
    assert request.messages[1].cache_points == (0,)
    assert request.breakpoints == [1]


def test_unchanged_tools_are_read_from_cache_and_changed_tools_are_not():
    marked = tool(cache_control={"type": "ephemeral"})
    same = [turn("a", 0, ASK, tools=[marked]), turn("b", 10, ASK, tools=[marked])]
    assert same[0].breakpoints == [0]
    assert reads(same)[1] > 1024
    changed = [turn("a", 0, ASK, tools=[marked]),
               turn("b", 10, ASK, tools=[tool(LONG + "New.", cache_control={"type": "ephemeral"})])]
    assert reads(changed) == [0, 0]


def test_text_that_looks_like_a_tool_call_shares_no_cache_identity():
    use = {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": LONG}}
    text = json.dumps(use, ensure_ascii=False, separators=(",", ":"))
    mark = {"cache_control": {"type": "ephemeral"}}
    real = turn("a", 0, [{"role": "assistant", "content": [{**use, **mark}]}])
    typed = turn("b", 10, [{"role": "assistant",
                            "content": [{"type": "text", "text": text, **mark}]}])
    assert real.messages[0].text == typed.messages[0].text
    assert reads([real, typed]) == [0, 0]
    assert "No exact duplicate" in _dedup([real, typed], get_backend("estimate").encode,
                                        load_rules().for_provider("anthropic"), None, False)["notes"][0]


def test_shared_text_block_is_read_whatever_follows_it():
    rules = load_rules().providers["anthropic"]
    shared = {"type": "text", "text": "D" * 20000, "cache_control": {"type": "ephemeral"}}
    model = next(iter(rules.model_minimums))

    def record(second, index):
        return parse_record({"id": str(index), "model": model, "ts": 1000 + index,
                             "messages": [{"role": "user", "content": [shared, second]}]}, index)

    result = simulate(
        [record({"type": "text", "text": "q"}, 0),
         record({"type": "tool_result", "tool_use_id": "t", "content": "ok"}, 1)],
        lambda text: list(text.encode()), rules)
    assert result.per_request[1].read > 0


def test_repeated_tool_definitions_are_not_advised_into_a_system_message(tmp_path):
    def advice(row):
        log, out = tmp_path / "log.jsonl", tmp_path / "report.json"
        log.write_text("".join(json.dumps({**row, "id": str(i)}) + "\n" for i in range(3)))
        main(["analyze", str(log), "--format", "json", "--output", str(out)])
        return out.read_text()

    plain = advice({"model": CLAUDE, "messages": [{"role": "user", "content": LONG}]})
    assert "Hoist 1 repeated block(s)" in plain
    with_tools = advice({"model": CLAUDE, "tools": [tool()], "messages": ASK})
    assert "Hoist" not in with_tools
    assert "Tool definitions are already at the front of the prompt" in with_tools
