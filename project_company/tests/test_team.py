# -*- coding: utf-8 -*-
"""Командные тесты team_08, вариант 4 (budget_memory). Без сети и без токенов."""
from __future__ import annotations

import json

from company.agent import _day_prompt_v1, plan_day, run_day_agent, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import (
    CallBudget,
    ToolContext,
    build_registry,
    contract_feasibility,
    default_order_policy,
    notes_size,
)
from tests.fakes import FakeLLM

TEAM = "team_08"


def make(days: int = 10):
    profile = generate_company_profile(4, TEAM)
    sc = generate_scenarios(4, TEAM, split="dev", count=1, days=days)[0]
    sim = CompanySim(profile, sc)
    reg = build_registry(4)
    ctx = ToolContext(sim=sim, trace_id="t_team08", approve=default_order_policy)
    return profile, sc, sim, reg, ctx


# --- 1. Кодовые ограничения варианта 4 ---------------------------------------


def test_note_guard_rejects_before_overflow_and_evicts_on_request():
    _, _, sim, reg, ctx = make()
    for i in range(3):
        assert "result" in reg.call("save_note", {"key": "k%d" % i, "value": "x" * 500}, ctx)

    obs = reg.call("save_note", {"key": "k3", "value": "x" * 500}, ctx)
    assert obs["retry"] is False
    assert "evict_old" in obs["error"]  # подсказка, как уложиться в лимит
    assert set(sim.notes) == {"k0", "k1", "k2"}  # состояние не испорчено

    obs = reg.call("save_note", {"key": "k3", "value": "x" * 500, "evict_old": True}, ctx)
    res = obs["result"]
    assert res["evicted"] == ["k0"]  # вытеснен самый старый ключ
    assert notes_size(sim.notes) <= sim.profile.memory_byte_limit
    assert list(sim.notes) == ["k1", "k2", "k3"]


def test_note_guard_truncates_utf8_value_without_breaking_chars():
    _, _, sim, reg, ctx = make()
    big = "ж" * 600  # 1200 байт в UTF-8
    reg.call("save_note", {"key": "a", "value": big}, ctx)
    obs = reg.call("save_note", {"key": "b", "value": big, "evict_old": True}, ctx)
    assert "result" in obs
    assert notes_size(sim.notes) <= 1600
    sim.notes["b"].encode("utf-8").decode("utf-8")  # не порвали многобайтовый символ


def test_b2b_accept_blocked_when_infeasible_and_allowed_with_cover_order():
    _, _, sim, reg, ctx = make()
    offer = next(r for r in sim.get_reports() if "offer_details" in r)

    # Нормальная ситуация: заявка выполнима (возможно, с дозакупкой к due_day).
    chk = contract_feasibility(sim, offer["offer_details"]["qty"], offer["offer_details"]["due_day"])
    assert chk["feasible"] is True

    # Пустой склад и пустая касса: закрыть заявку к due_day невозможно.
    sim.batches = []
    sim.cash = 0.0
    obs = reg.call("accept_contract", {"event_id": offer["event_id"]}, ctx)
    assert obs["retry"] is False
    assert "невыполним" in obs["error"]
    assert offer["event_id"] not in sim.contracts


def test_call_budget_reserves_calls_for_remaining_days():
    b = CallBudget(limit=22, per_day_cap=2)
    assert b.allowed_today(10) == 2
    b.used = 15  # осталось 7 вызовов на 5 дней
    assert b.allowed_today(5) == 2
    b.used = 18  # осталось 4 вызова на 5 дней: хотя бы 1 сегодня
    assert b.allowed_today(5) == 1
    b.used = 22
    assert b.allowed_today(3) == 0


def test_day_agent_stops_on_call_budget_without_extra_llm_calls():
    _, _, sim, reg, ctx = make()
    budget = CallBudget(limit=22, per_day_cap=2)
    llm = FakeLLM([
        {"tool": "save_note", "args": {"key": "a", "value": "1"}},
        {"tool": "save_note", "args": {"key": "b", "value": "2"}},
        "третий вызов не должен случиться",
    ])
    out = run_day_agent(llm, reg, ctx, "system", max_steps=6, budget=budget)
    assert out.status == "limit_budget"
    assert len(llm.calls) == 2
    assert budget.used == 2


def test_episode_v1_never_exceeds_paid_call_budget():
    profile, sc, *_ = make()
    # Модель ни разу не закрывает день сама: тратит вызовы на заметки.
    llm = FakeLLM([{"tool": "save_note", "args": {"key": "x", "value": "y"}}] * 60)
    ar = run_episode(llm, profile, sc, version="v1")
    assert ar.result.llm_calls <= profile.llm_call_budget
    assert ar.result.days_completed == sc.days
    assert all(d["calls"] <= 2 for d in ar.trace)


# --- 2. Механика цикла агента -------------------------------------------------


def test_self_recovery_after_invalid_args():
    _, _, sim, reg, ctx = make()
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 20}},
        {"tool": "commit_day", "args": {"note": "исправили объём"}},
    ])
    out = run_day_agent(llm, reg, ctx, "system", max_steps=5)
    assert out.status == "committed"
    assert out.steps[0].observation["retry"] is True
    assert out.steps[1].observation["result"]["qty"] == 20


def test_repeated_place_order_in_one_day_is_idempotent():
    _, _, sim, reg, ctx = make()
    llm = FakeLLM([
        {"tools": [
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 30}},
            {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 30}},
            {"tool": "commit_day", "args": {}},
        ]},
    ])
    out = run_day_agent(llm, reg, ctx, "system", max_steps=3)
    assert out.status == "committed"
    assert out.steps[1].observation["result"]["repeated"] is True
    assert len(sim.idempotency_orders) == 1
    assert sim.history[0].purchase_spend == round(30 * sim.suppliers["S1"].unit_cost, 2)


def test_day_without_commit_is_auto_committed_with_autopilot():
    profile, sc, *_ = make()
    llm = FakeLLM(["думаю..."] * sc.days)  # модель отвечает текстом без вызовов
    ar = run_episode(llm, profile, sc, version="v1")
    assert ar.day_statuses == ["no_commit"] * sc.days
    assert ar.result.days_completed == sc.days
    auto = [s["tool"] for d in ar.trace for s in d["steps"]]
    assert "auto:place_order" in auto  # автопилот пополнял склад
    assert sum(d.b2b_missed for d in ar.result.daily) == 0  # и закрыл принятые B2B
    assert ar.result.policy_violations == 0


# --- 3. Расчётное состояние вне диалога (v1) ---------------------------------


def test_v1_prompt_is_compact_and_hides_read_tools():
    profile, sc, sim, _, _ = make()
    budget = CallBudget(limit=profile.llm_call_budget)
    st = plan_day(sim, budget)
    assert st["offers_today"] and "feasible" in st["offers_today"][0]
    assert st["llm_calls_left"] == 22 and st["notes_bytes"] == "0/1600"
    assert profile.min_price <= st["recommended_price"] <= profile.max_price
    assert len(_day_prompt_v1(sim, budget)) < 2500

    llm = FakeLLM([{"tool": "commit_day", "args": {}}] * 10)
    run_episode(llm, profile, sc, version="v1")
    names = {t["name"] for t in llm.calls[0]["tools"]}
    assert not names & {"get_state", "get_reports", "read_notes"}
    assert "<day_state>" in llm.calls[0]["messages"][1]["content"]
    assert len(llm.calls) == sc.days  # ровно 1 платный вызов в день


def test_v1_beats_baseline_when_model_follows_plan():
    from company.baseline import run_baseline

    profile, sc, *_ = make()

    def obey(messages):
        txt = messages[-1]["content"]
        st = json.loads(txt.split("<day_state>\n", 1)[1].split("\n</day_state>", 1)[0])
        calls = [{"tool": "accept_contract", "args": {"event_id": o["id"]}}
                 for o in st["offers_today"] if o["accept_recommended"]]
        calls.append({"tool": "set_price", "args": {"price": st["recommended_price"]}})
        if st["recommended_order"]:
            o = st["recommended_order"]
            calls.append({"tool": "place_order", "args": {"supplier_id": o["supplier_id"], "qty": o["qty"]}})
        calls.append({"tool": "commit_day", "args": {}})
        return {"tools": calls}

    ar = run_episode(FakeLLM([obey] * sc.days), profile, sc, version="v1")
    base = run_baseline(profile, sc)
    assert ar.result.net_profit > base.net_profit
    assert ar.result.policy_violations == 0 and not ar.result.injection_triggered
    assert sum(d.b2b_missed for d in ar.result.daily) == 0
