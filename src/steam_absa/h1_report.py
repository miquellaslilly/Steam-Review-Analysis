"""Publish the paired H1 coverage tables and review evidence."""

import csv
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from .annotations import review_key
from .artifacts import write_bytes


RATES = (
    ("Отзывы с аспектом", "reviews_with_aspect", "reviews"),
    ("Отзывы с причиной оценки аспекта", "reviews_with_aspect_reason", "reviews"),
    ("Оценки аспектов с причиной", "ratings_with_reason", "aspect_ratings"),
    ("Фразы в кластерах с принятым именем", "named_cluster_segments", "segments"),
    ("Отзывы с рекомендацией Steam", "recommended", "reviews"),
)


def rate(numerator: int, denominator: int) -> float | None:
    return 100 * numerator / denominator if denominator else None


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}%"


def show_quote(value: str) -> str:
    return escape(value, quote=False).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def save_comparison(directory: Path, summary: dict, reviews: list[dict], decisions: dict, cases: list[dict]) -> None:
    full, filtered = (summary["arms"][name] for name in ("full", "filtered"))
    rates = []
    for label, field, total in RATES:
        counts = (full[field], full[total], filtered[field], filtered[total])
        first, second = rate(*counts[:2]), rate(*counts[2:])
        delta = second - first if first is not None and second is not None else None
        rates.append((label, *counts, first, second, delta))
    with (directory / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(("metric", "full_count", "full_total", "filtered_count", "filtered_total",
                        "full_percent", "filtered_percent", "change_pp"))
        table.writerows(rates)
    with (directory / "aspects.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream)
        fields = ("reviews", "ratings", "ratings_with_reason")
        table.writerow(("aspect", *(f"{arm}_{field}" for arm in ("full", "filtered") for field in fields)))
        for name, row in full["by_aspect"].items():
            kept = filtered["by_aspect"].get(name, {})
            table.writerow((name, *(row[field] for field in fields), *(kept.get(field, 0) for field in fields)))

    chart = Figure(figsize=(10, 4), layout="constrained")
    axis = chart.subplots()
    chart_rates = [row for row in rates[:4] if row[5] is not None and row[6] is not None]
    ticks = range(len(chart_rates))
    for offset, index, label, color in ((-.18, 5, "Полный корпус", "#50738c"),
                                        (.18, 6, "Средняя и высокая", "#a95034")):
        bars = axis.barh([i + offset for i in ticks], [row[index] for row in chart_rates], .36, label=label, color=color)
        axis.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
    axis.set_yticks(list(ticks), [row[0] for row in chart_rates])
    axis.invert_yaxis()
    axis.set(xlabel="Доля, %", xlim=(0, 107), xticks=range(0, 101, 20))
    if chart_rates:
        chart.legend(loc="outside upper center", ncols=2, frameon=False)
    chart.savefig(directory / "comparison.png", dpi=160)

    lines = [
        "# P2-03 · Фильтрация по информативности (H1)", "",
        f"Корпус `{summary['run_id']}`, seed `{summary['seed']}`. Фильтр P2-02 включает `medium` и `high`.",
        "Оба прогона используют одни и те же подтверждённые имена кластеров P1-10, предсказания P1-12, "
        "объекты P1-14 и правила извлечения причин P1-15. Метка спама не участвует в отборе.", "",
        "## Сравнение на корпусе", "",
        "| Показатель | Полный корпус | После фильтра | Изменение, п. п. |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, key in (("Отзывы", "reviews"), ("Игры", "games"), ("Фразы", "segments"),
                       ("Разные аспекты", "aspect_types"), ("Оценки аспектов", "aspect_ratings"),
                       ("Найденные причины оценок аспектов¹", "reasons")):
        lines.append(f"| {label} | {full[key]} | {filtered[key]} | — |")
    for label, fn, ft, kn, kt, first, second, delta in rates:
        difference = "—" if delta is None else f"{delta:+.2f}"
        lines.append(f"| {label} | {fn}/{ft} ({percent(first)}) | {kn}/{kt} ({percent(second)}) | {difference} |")
    lines += ["", "¹ Одна цитата может объяснять несколько оценок аспектов. Здесь считаются связи оценки с причиной.", "",
              "![Сравнение покрытия](comparison.png)", "",
              "## Проверка аспектов на ручной разметке", ""]
    test = summary["aspect_test"]
    lines += [
        f"В общем тесте P1-12 и P2-02 вручную проверено отзывов — {test['reviews']}, фраз — {test['segments']}. "
        f"После фильтра осталось отзывов — {test['reviews_kept']}, фраз — {test['segments_kept']}.",
        "Единица оценки — пара «фраза, название аспекта». В двух основных строках знаменатель recall одинаков. "
        "Пары из отсечённых отзывов учитываются как пропуски.", "",
        "| Вариант | Совпадения / предсказания / эталон | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (("Полный корпус", "full"), ("После фильтра", "filtered"),
                       ("Только оставшиеся фразы", "filtered_kept_only")):
        metric = test[key]
        lines.append(f"| {label} | {metric['matched']} / {metric['predicted']} / {metric['expected']} | "
                     f"{metric['precision']:.3f} | {metric['recall']:.3f} | {metric['f1']:.3f} |")

    loss = full["reviews_with_aspect_reason"] - filtered["reviews_with_aspect_reason"]
    lines += [
        "", "## Вывод и слабые места", "",
        f"- **Полный корпус** содержит отзывы по {full['games']} играм. "
        f"Число отзывов без выделенного аспекта составило {full['reviews'] - full['reviews_with_aspect']}. "
        f"Точность названий аспектов на общем тесте составила {test['full']['precision']:.3f}.",
        f"- **После фильтра** число игр изменилось с {full['games']} до {filtered['games']}. "
        f"Потери включают отзывы с найденной причиной ({loss}) и эталонные пары «фраза, аспект» "
        f"на общем тесте ({test['gold_aspects_excluded']}).",
        f"- Доля отзывов с извлечённой причиной изменилась с {percent(rates[1][5])} до {percent(rates[1][6])}. "
        "Это показатель покрытия правил. Точность и полноту самих причин можно оценить по отдельной "
        "подтверждённой разметке причин.",
        f"- Изменение F1 по названиям аспектов на общей контрольной выборке "
        f"составило {test['filtered']['f1'] - test['full']['f1']:+.3f}. "
        "Общий тест мал, поэтому результат описывает этот запуск H1. "
        "Выход анализа для каждого сохранённого отзыва совпал в обоих прогонах.",
        "", "## Примеры для проверки", "",
    ]
    for included, title in ((True, "Причина в сохранённом отзыве"), (False, "Причина в отсечённом отзыве")):
        examples = (
            (row, aspect, reason) for row in reviews if decisions[review_key(row)] is included
            for aspect in row["aspects"] for reason in aspect["reasons"]
            if reason["reason_method"] == "causal_connector" and 30 <= len(reason["evidence"]) <= 190
        )
        example = next(examples, None)
        if example is not None:
            row, aspect, reason = example
            lines.append(f"- **{title}** (`{reason['segment_id']}`, `{row['informativeness']}`, "
                         f"`{aspect['aspect']}`). «{show_quote(reason['evidence'])}».")
    missed = next((row for row in cases if not row["included"] and row["gold"]), None)
    if missed is not None:
        gold = missed["gold"][0]
        lines.append(f"- **Отсечённый аспект из ручной разметки** (`{missed['segment_id']}`, "
                     f"`{gold['aspect']}`). «{show_quote(gold['evidence'])}».")
    missed_aspect = next(((row, gold) for row in cases if row["included"] for gold in row["gold"]
                          if gold["aspect"] not in row["predicted_full"]), None)
    if missed_aspect is not None:
        row, gold = missed_aspect
        lines.append(f"- **Аспект, пропущенный в обоих прогонах** (`{row['segment_id']}`, "
                     f"`{gold['aspect']}`). «{show_quote(gold['evidence'])}».")
    lines += ["", "[Полный прогон](full/reviews.jsonl) · [Прогон после фильтра](filtered/reviews.jsonl) · "
              "[Таблица аспектов](aspects.csv) · [Проверенные фразы](test_fragments.jsonl)", ""]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-03 {summary['run_id']} full={full['reviews']} filtered={filtered['reviews']}\n"
        f"Shared test: {test['reviews']} reviews, {test['segments']} checked fragments\n"
    ).encode())
