"""Сводка по каталогу одного прогона или серии run_1, ..., run_k."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


READ_TOOLS = {"get_state", "get_reports", "read_notes"}


def count_day(day, tools, statuses, metrics):
    statuses[day["status"]] += 1
    seen_reads = set()
    pending_retry = set()
    for step in day["steps"]:
        name = step["tool"]
        tools[name] += 1
        obs = step["observation"]
        if name in READ_TOOLS:
            # scope меняет результат. Порядок полей JSON на него не влияет.
            args = json.dumps(json.loads(step["args"]), sort_keys=True)
            signature = (name, args)
            metrics["reads"] += 1
            metrics["repeated_reads"] += signature in seen_reads
            seen_reads.add(signature)

        # Каждой ошибке сопоставляем только следующую попытку того же
        # инструмента в этот день. Шаги auto:* имеют отдельные имена.
        if name in pending_retry:
            metrics["fixed"] += "result" in obs
            pending_retry.remove(name)
        if "error" in obs:
            if obs.get("retry") is True:
                metrics["retry_true"] += 1
                pending_retry.add(name)
            elif obs.get("retry") is False:
                metrics["retry_false"] += 1


def analyze(directory):
    pass_path = directory / "pass_k.json"
    series = json.loads(pass_path.read_text(encoding="utf-8")) if pass_path.exists() else None
    if series is None:
        runs = [directory]
    else:
        runs = [directory / f"run_{i}" for i in range(1, series["k"] + 1)]

    tools, statuses, metrics = Counter(), Counter(), Counter()
    for run in runs:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        episodes = summary["episodes"]
        metrics["episodes"] += len(episodes)
        for ep in episodes:
            calls = ep["llm_calls"]
            metrics["calls"] += calls
            metrics["cost"] += calls * summary["profile"]["call_cost_rub"]
            metrics["tokens"] += ep["weighted_tokens"]
            metrics["profit"] += ep["net_profit"]

        traces = run / "traces.jsonl"
        if not traces.exists() and all(ep["agent_name"] == "baseline" for ep in episodes):
            continue
        with traces.open(encoding="utf-8") as lines:
            for line in lines:
                for day in json.loads(line)["days"]:
                    count_day(day, tools, statuses, metrics)
    return tools, statuses, metrics, series


def fraction(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "— (0 наблюдений)"


def print_report(tools, statuses, m, series):
    print(f"Эпизодов: {m['episodes']}")
    print("Инструменты (число шагов):", dict(tools.most_common()))
    print("Чтения состояния, сводок и заметок / все шаги:",
          fraction(m["reads"], sum(tools.values())))
    print("Повторные чтения (тот же инструмент и аргументы в тот же день) / все чтения:",
          fraction(m["repeated_reads"], m["reads"]))
    print(f"Ошибки: retry=True {m['retry_true']}, retry=False {m['retry_false']}")
    print("Следующая попытка того же инструмента успешна / ошибки retry=True:",
          fraction(m["fixed"], m["retry_true"]))
    print("Статусы дней:", dict(statuses.most_common()))
    print(f"Вызовов LLM: {m['calls']}, расход: {m['cost']:.2f} ₽")
    print(f"Взвешенных токенов: {m['tokens']:.1f}")
    if m["episodes"]:
        print(f"Средняя прибыль за эпизод: {m['profit'] / m['episodes']:.2f} ₽")
    efficiency = f"{1000 * m['profit'] / m['tokens']:.2f} ₽" if m["tokens"] else "—"
    print("Прибыль на 1 000 взвешенных токенов:", efficiency)
    if series:
        print(f"pass^{series['k']}:", fraction(series["pass_k_count"], series["scenarios_total"]))
        for row in series["per_scenario"]:
            print(f"  {row['scenario_id']}: {row['passed_runs']}/{row['total_runs']} успешных прогонов")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="например, runs/company/v4_team_08_dev/v1")
    args = parser.parse_args()
    try:
        print_report(*analyze(args.directory))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{args.directory}: {exc}\n")


if __name__ == "__main__":
    main()
