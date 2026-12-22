"""Publish the evidence and coverage of experiment C."""

import csv
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from .artifacts import write_bytes


def rate(numerator: int, denominator: int) -> str:
    return f"{100 * numerator / denominator:.1f}%".replace(".", ",") if denominator else "—"


def percent(value: str) -> str:
    return f"{100 * float(value):.1f}%".replace(".", ",") if value else "—"


def quote(text: str) -> str:
    return f"«{escape(' '.join(text.splitlines()), quote=False)}»"


def save_report(directory: Path, summary: dict, associations: list[dict], examples: list[dict],
                heldout: list[dict], heldout_aspect_f1: float) -> None:
    cohorts = summary["cohorts"]
    full, filtered = (cohorts[name] for name in ("full", "filtered"))
    for filename, rows in (
        ("coverage.csv", [{"cohort": cohort, **counts} for cohort, counts in cohorts.items()]),
        ("by_playtime.csv", summary["by_playtime"]),
    ):
        with (directory / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    chart = Figure(figsize=(9.5, 3.8), layout="constrained")
    axis = chart.subplots()
    categories = ("Неотрицательная тональность при «не рекомендую»",
                  "С найденной отрицательной нитью", "Из них в ситуации S2")
    counts = [full[key] for key in ("negative_vote_nonnegative_text", "hidden_negative_threads", "s2_hidden_negative_threads")]
    bars = axis.barh(list(categories), counts, color=("#71889a", "#457565", "#95674e"))
    axis.bar_label(bars, fmt="%d", padding=5)
    axis.invert_yaxis()
    axis.set(xlabel="Отзывы в полном корпусе", xlim=(0, max(5, max(counts) * 1.15)))
    chart.savefig(directory / "negative_threads.png", dpi=150)

    holdout = summary["holdout_check"]
    lines = [
        "# P2-07. Эксперимент C", "",
        f"Корпус `{summary['run_id']}`. Число отзывов — {full['reviews']}. Объекты и причины получены в P1-14 и P1-15, "
        "информативность — в P2-02, ситуации и связи — в P2-04, группы игрового времени — в P2-05. "
        "Проверка на отложенных отзывах использует ручные метки из P2-06.", "",
        "## Какая отрицательная нить видна в тексте", "",
    ]
    if full["hidden_negative_threads"]:
        lines.append(f"В полном корпусе аспектный разбор показал отрицательную сторону игры у "
                     f"**{full['hidden_negative_threads']} из {full['negative_vote_nonnegative_text']}** отзывов "
                     f"({rate(full['hidden_negative_threads'], full['negative_vote_nonnegative_text'])}), "
                     "где целому тексту присвоена положительная или нейтральная тональность при «не рекомендую». "
                     f"Из них **{full['s2_hidden_negative_threads']}** отнесены к ситуации S2 по правилам P2-04.")
    else:
        lines.append("В этом корпусе среди отзывов с положительной или нейтральной меткой текста и «не рекомендую» "
                     "аспектная модель не выделила отрицательных оценок.")
    lines += [
        "", "![Охват отрицательной нити](negative_threads.png)", "",
        "| Корпус | Отзывы | «Не рекомендую» с неотрицательной меткой | Из них с отрицательным аспектом | "
        "Из них в S2 | С объектом отрицательной оценки | С причиной отрицательной оценки |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in (("Полный", full), ("По маске информативности P2-02", filtered)):
        base = row["negative_vote_nonnegative_text"]
        lines.append(f"| {name} | {row['reviews']} | {base} | "
                     f"{row['hidden_negative_threads']} ({rate(row['hidden_negative_threads'], base)}) | "
                     f"{row['s2_hidden_negative_threads']} | {row['with_negative_target']} | {row['with_negative_reason']} |")
    lines += [
        "", "Каждый отзыв учитывается один раз в колонке. В выгрузке сохранены оценки фрагментов, все оценки аспектов, "
        "объекты и причины с координатами цитат. Класс информативности и флаг включения записаны отдельно. "
        "Группы времени используют `playtime_at_review`.", "",
        "## Связь с рекомендацией по таблицам P2-04", "",
        "| Аспект | Отзывы с отрицательной нитью | «Не рекомендую» при отрицательной оценке аспекта | "
        "«Не рекомендую» без отрицательной оценки аспекта |",
        "| --- | ---: | ---: | ---: |",
    ]
    supported = [row for row in associations if row["small_group"] == "False"
                 and summary["by_negative_aspect"].get(row["aspect"], 0)]
    for row in sorted(supported, key=lambda item: (-summary["by_negative_aspect"][item["aspect"]], item["aspect"]))[:4]:
        lines.append(
            f"| {row['aspect']} | {summary['by_negative_aspect'][row['aspect']]} | "
            f"{row['aspect_negative_with_negative_vote']}/{row['aspect_negative_total']} "
            f"({percent(row['p_negative_vote_given_aspect_negative'])}) | "
            f"{row['aspect_not_negative_with_negative_vote']}/{row['aspect_not_negative_total']} "
            f"({percent(row['p_negative_vote_given_aspect_not_negative'])}) |"
        )
    lines += [
        "", "Во втором столбце указаны частоты среди отзывов с найденной нитью. Две правые колонки взяты из P2-04 "
        "и относятся к полному корпусу. Связь с отказом описывает совместную встречаемость. "
        "В таблице приведены аспекты с достаточным размером групп по правилам P2-04.", "",
        "## Цитаты из исходных отзывов", "",
    ]
    titles = {"mixed": "Похвала и отрицательная оценка в одном отзыве", "object": "Конкретный объект оценки",
              "reason": "Выраженная причина отрицательной оценки"}
    for case in examples:
        rating = case["negative_rating"]
        lines.append(f"- **{titles[case['role']]}** (`{rating['segment_id']}`, «не рекомендую», "
                     f"метка текста `{case['document_sentiment']}`). Отрицательная оценка `{rating['aspect']}` "
                     f"подкреплена цитатой {quote(rating['evidence'])}.")
        if case["positive_rating"]:
            positive = case["positive_rating"]
            lines.append(f"  Положительная оценка `{positive['aspect']}` — {quote(positive['evidence'])}.")
        if rating["targets"]:
            names = ", ".join(quote(item["target"]) for item in rating["targets"])
            lines.append(f"  Объект оценки — {names}.")
        if rating["reasons"]:
            lines.append(f"  Причина — {quote(rating['reasons'][0]['reason'])}. "
                         f"Цитата с причиной — {quote(rating['reasons'][0]['evidence'])}.")
    lines += [
        "", "## Проверка на отложенных отзывах и ограничения", "",
        f"В отложенной ручной разметке P2-06 число отзывов с положительной или нейтральной тональностью текста "
        f"и «не рекомендую» составило {holdout['confirmed_disagreements']}. Эксперимент C выделил отрицательный аспект в "
        f"{holdout['with_predicted_negative_aspect']} из них. F1 поиска аспекта вместе с тональностью в P2-06 — "
        f"{heldout_aspect_f1:.3f}. Результат на полном корпусе описывает модельные оценки, "
        "а малая отложенная группа ограничивает выводы о его надёжности.",
    ]
    misses = [item for row in heldout if not row["negative_aspects"] for item in row["checked_negative_fragments"]]
    if misses:
        item = min(misses, key=lambda value: (abs(len(value["evidence"]) - 110), value["segment_id"]))
        lines.append(f"Пример пропуска — {quote(item['evidence'])} (`{item['segment_id']}`). "
                     "У фрагмента ручная отрицательная тональность, а в разборе отзыва отрицательный аспект отсутствует.")
    lines += [
        "", "[Полный разбор](reviews.jsonl) · [Отзывы с отрицательной нитью](negative_threads.jsonl) · "
        "[Сравнение подвыборок](coverage.csv) · [Разрез по игровому времени](by_playtime.csv) · "
        "[Таблица ситуаций P2-04](p2-04-situations.csv) · [Таблица связей P2-04](p2-04-associations.csv) · "
        "[Отложенные расхождения](heldout_disagreements.jsonl)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-07 {summary['run_id']} reviews={full['reviews']} "
        f"filtered={filtered['reviews']} hidden_negative_threads={full['hidden_negative_threads']}\n"
    ).encode())
