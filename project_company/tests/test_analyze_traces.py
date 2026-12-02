"""Проверки метрик, для которых в замере v0 нет положительных примеров."""
import json
from collections import Counter

from tools.analyze_traces import analyze, count_day


def step(tool, obs, **args):
    return {"tool": tool, "args": json.dumps(args), "observation": obs}


def test_read_scopes_and_retry_outcomes_stay_within_day():
    ok = {"result": {}}
    retry = {"error": "аргументы", "retry": True}
    refusal = {"error": "касса", "retry": False}
    days = [
        [step("get_state", ok, scope="all"), step("get_state", ok, scope="sales"),
         step("get_state", ok, scope="all"), step("place_order", retry),
         step("set_price", ok), step("place_order", retry), step("place_order", ok),
         step("place_order", refusal), step("save_note", retry), step("auto:save_note", ok)],
        [step("get_state", ok, scope="all"), step("save_note", ok)],
    ]
    tools, statuses, metrics = Counter(), Counter(), Counter()
    for steps in days:
        count_day({"steps": steps, "status": "committed"}, tools, statuses, metrics, v0_prompt=True)
    assert metrics == {"reads": 4, "repeated_reads": 1, "retry_true": 3,
                       "retry_false": 1, "fixed": 1, "prompt_reads": 4}
    assert tools["place_order"] == 4
    assert statuses == {"committed": 2}


def test_series_counts_each_episode_once(tmp_path):
    series = {"k": 3, "pass_k_count": 1, "scenarios_total": 1}
    (tmp_path / "pass_k.json").write_text(json.dumps(series))
    for i in range(1, 4):
        run = tmp_path / f"run_{i}"
        run.mkdir()
        episode = {"scenario_id": "sc", "agent_name": "v1", "net_profit": 50 * i,
                   "weighted_tokens": 100 * i, "llm_calls": i}
        summary = {"profile": {"call_cost_rub": 120}, "episodes": [episode]}
        (run / "summary.json").write_text(json.dumps(summary))
        day = {"steps": [step("commit_day", {"result": {}})], "status": "committed"}
        (run / "traces.jsonl").write_text(json.dumps({"scenario_id": "sc", "days": [day]}) + "\n")

    tools, statuses, metrics, report = analyze(tmp_path)
    assert tools == {"commit_day": 3}
    assert statuses == {"committed": 3}
    assert metrics == {"episodes": 3, "profit": 300, "tokens": 600, "calls": 6, "cost": 720}
    assert report == series
