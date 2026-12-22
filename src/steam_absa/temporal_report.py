"""Publish comparable counts and verbatim examples for experiment C by period."""

from pathlib import Path

from matplotlib.figure import Figure

from .artifacts import write_bytes
from .experiment_c_report import quote, rate
from .h2 import MIN_GROUP, save_csv


LABELS = {"earlier": "Ранний", "later": "Поздний"}


def save_report(directory: Path, summary: dict, associations: dict, examples: list[dict],
                association_examples: list[dict]) -> None:
    cohorts = summary["cohorts"]
    scope = f", игра `{summary['app_id']}`" if summary["app_id"] is not None else ""
    lines = [
        "# P2-10. Повтор эксперимента C на более поздних отзывах", "",
        f"Корпус `{summary['run_id']}`{scope}, исходный прогон P2-07 `{summary['source']['p2_07_run']}`. "
        f"Для сравнения взяты два соседних периода по {summary['settings']['period_months']} полных календарных "
        f"месяцев UTC и **{len(summary['selection']['games'])} игр**, представленных в обоих периодах. "
        "Границы определены по дате создания отзыва (`timestamp_created`). Последний неполный месяц снимка исключён. "
        "Из обоих срезов исключены отзывы в разбиениях классификаторов и совпадения текстов.", "",
        "## Отрицательная оценка аспекта при неотрицательной оценке текста", "",
        "| Период UTC (правая дата исключена) | Отзывы | «Не рекомендую» | Из них текст положительный или нейтральный | "
        "Из них с отрицательным аспектом | В S2 | Из них с объектом¹ | Из них с причиной¹ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    comparison = []
    for name, label in LABELS.items():
        bounds = summary["selection"]["periods"].get(name, {})
        for filter_name, counts in cohorts[name].items():
            if filter_name not in ("full", "filtered"):
                continue
            denom = counts["negative_vote_nonnegative_text"]
            comparison.append({"period": name, **bounds, "cohort": filter_name, **counts,
                               "hidden_thread_share": counts["hidden_negative_threads"] / denom if denom else None})
        counts = cohorts[name]["full"]
        base = counts["negative_vote_nonnegative_text"]
        threads = counts["hidden_negative_threads"]
        dates = f"{bounds['start']} — {bounds['end_exclusive']}" if bounds else "даты отсутствуют"
        lines.append(
            f"| {label}, {dates} | {counts['reviews']} | {counts['negative_votes']} | {base} | "
            f"{threads} ({rate(threads, base)}) | {counts['s2_hidden_negative_threads']} | "
            f"{counts['with_negative_target']} | {counts['with_negative_reason']} |"
        )
    save_csv(directory / "comparison.csv", comparison)
    lines += ["", "¹ Среди отзывов с найденным отрицательным аспектом. S2 использует определение P2-04.", ""]
    later = cohorts["later"]["full"]
    if summary["limited_periods"]:
        names = ", ".join(LABELS[name].lower() for name in summary["limited_periods"])
        lines.append(f"Сравнение ограничено. В этих периодах отсутствует одна из рекомендаций Steam или "
                     f"нет случаев «не рекомендую» с неотрицательной меткой текста ({names}).")
    elif later["hidden_negative_threads"]:
        lines.append(f"В позднем периоде разбор снова выявил отрицательную оценку отдельного аспекта "
                     f"при положительной или нейтральной метке целого текста у "
                     f"**{later['hidden_negative_threads']} из {later['negative_vote_nonnegative_text']}** таких отзывов.")
    else:
        lines.append("В позднем периоде аспектная модель не выделила отрицательных оценок среди таких расхождений.")
    lines += ["", "![Доля найденных отрицательных аспектов по периодам](comparison.png)", "",
              "## Связь отрицательных аспектов с рекомендацией", ""]
    early_aspects = {row["aspect"]: row for row in associations["earlier"] if not row["small_group"]}
    comparable = [row for row in associations["later"] if not row["small_group"] and row["aspect"] in early_aspects]
    for row in sorted(comparable, key=lambda val: (-abs(val["difference_pp"]), val["aspect"]))[:4]:
        early = early_aspects[row["aspect"]]
        fragments = []
        for name, values in ((LABELS["earlier"], early), (LABELS["later"], row)):
            a, b = values["aspect_negative_with_negative_vote"], values["aspect_negative_total"]
            c, d = values["aspect_not_negative_with_negative_vote"], values["aspect_not_negative_total"]
            fragments.append(f"{name.lower()} период — {a}/{b} ({rate(a, b)}) против {c}/{d} ({rate(c, d)})")
        lines.append(f"- `{row['aspect']}`. Доли «не рекомендую» при отрицательной оценке аспекта и без неё. "
                     + ". ".join(fragments).capitalize() + ".")
        case = next((item["example"] for item in association_examples
                     if item["period"] == "later" and item["aspect"] == row["aspect"]), None)
        if case:
            lines.append(f"  Отзыв `{case['review_id']}`, фрагмент `{case['segment_id']}`. {quote(case['evidence'])}")
    if not comparable:
        lines.append(f"Нет аспектов, для которых в обоих периодах группы сравнения достигли {MIN_GROUP} отзывов. "
                     "Все оценки связи и размеры групп оставлены в таблицах.")
    lines += ["", "## Примеры из двух периодов", ""]
    for case in examples:
        rating = case["negative_rating"]
        lines.append(f"- {LABELS[case['period']]} период, `{rating['segment_id']}`, «не рекомендую». "
                     f"Отрицательный аспект `{rating['aspect']}` — {quote(rating['evidence'])}.")
        if case["positive_rating"]:
            positive = case["positive_rating"]
            lines.append(f"  В том же отзыве положительная оценка `{positive['aspect']}` — {quote(positive['evidence'])}.")
        if rating["targets"]:
            lines.append(f"  Объект оценки — {quote(rating['targets'][0]['target'])}.")
        if rating["reasons"]:
            lines.append(f"  Причина — {quote(rating['reasons'][0]['reason'])}.")
    if not examples:
        lines.append("Подходящих примеров по правилам отбора P2-07 в этих периодах нет.")
    strict = summary["after_supervised_fit"]
    lines += [
        "", "## Ограничения", "",
        "Периоды выделены внутри исходного снимка. Повторены расчёты P2-04 и P2-07 на сохранённых "
        "предсказаниях и кластеризации, построенной на общем корпусе. Доли описывают результаты моделей. "
        "Распределение отзывов по играм и доля «не рекомендую» могут различаться между периодами. "
        "Частоты показывают статистическую связь, а надёжность распознавания требует проверенной разметки периода.", "",
        f"Число отзывов вне размеченных наборов, созданных позже самого позднего отзыва в обучении "
        f"или валидации классификаторов, составляет {strict['reviews']}. "
        f"Среди них {strict['negative_votes']} с отметкой «не рекомендую». "
        "Этот короткий хвост приведён для оценки возможности отдельной проверки на более поздних данных.", "",
        "[Сравнение](comparison.csv) · [Числа по играм](by_game.csv) · [Цитаты из расхождений](examples.jsonl) · "
        "[Цитаты по аспектам](association_examples.jsonl) · [Журнал исключений](exclusions.jsonl)", "",
        "Ранний период — [ситуации](earlier/situations.csv), [связи](earlier/associations.csv), [разбор отзывов](earlier/reviews.jsonl), "
        "[расхождения](earlier/disagreements.jsonl).", "",
        "Поздний период — [ситуации](later/situations.csv), [связи](later/associations.csv), [разбор отзывов](later/reviews.jsonl), "
        "[расхождения](later/disagreements.jsonl).", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-10 {summary['run_id']} status={summary['status']} "
        f"earlier={cohorts['earlier']['full']['reviews']} later={later['reviews']}\n"
    ).encode())

    chart = Figure(figsize=(7.8, 3.0), layout="constrained")
    axis = chart.subplots()
    full_rows = [row for row in comparison if row["cohort"] == "full"]
    values = [100 * (row["hidden_thread_share"] or 0) for row in full_rows]
    bars = axis.barh(list(LABELS.values()), values, color=("#71889a", "#457565"))
    axis.bar_label(bars, [f"{rate(row['hidden_negative_threads'], row['negative_vote_nonnegative_text'])} "
                          f"({row['hidden_negative_threads']}/{row['negative_vote_nonnegative_text']})"
                          for row in full_rows], padding=5)
    axis.invert_yaxis()
    axis.set(xlabel="Доля расхождений с отрицательным аспектом, %", xlim=(0, max(10, max(values) * 1.6)))
    chart.savefig(directory / "comparison.png", dpi=150)
