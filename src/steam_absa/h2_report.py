"""Write the H2 findings, their supporting excerpts and the situation chart."""

from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from .artifacts import write_bytes


LABELS = {
    "S1": "Не рекомендую, отрицательных аспектов не меньше положительных",
    "S2": "Не рекомендую, положительных аспектов больше или есть отдельная отрицательная нить",
    "S3": "Рекомендую, положительных аспектов больше",
    "S4": "Рекомендую, есть отрицательный аспект",
    "other": "Вне четырёх ситуаций",
}


def percentage(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%".replace(".", ",")


def signed(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}".replace(".", ",")


def quote(example: dict | None) -> str:
    if not example or not example["evidence"].strip():
        return "—"
    text = escape(example["evidence"], quote=False).replace("|", "&#124;")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    key = example["segment_id"] or f"{example['app_id']}:{example['review_id']}"
    return f"«{text}» (`{key}`)"


def comparison(report: list[str], rows: list[dict], examples: dict, key: str, *, sole: bool = False) -> None:
    for row in rows:
        aspect = row["aspect"]
        if sole:
            rate_a = percentage(row["p_negative_vote_given_sole_with_others"])
            rate_b = percentage(row["p_negative_vote_given_no_negative_aspects"])
            explanation = (f"при одной отрицательной нити «не рекомендую» стоит у {rate_a} "
                           f"({row['sole_with_others_negative_votes']} из {row['sole_with_others_total']}) "
                           f"против {rate_b} ({row['no_negative_aspects_negative_votes']} из "
                           f"{row['no_negative_aspects_total']}) при отсутствии отрицательных аспектов")
        else:
            rate_a = percentage(row["p_negative_vote_given_aspect_negative"])
            rate_b = percentage(row["p_negative_vote_given_aspect_not_negative"])
            explanation = (f"«не рекомендую» стоит у {rate_a} ({row['aspect_negative_with_negative_vote']} из "
                           f"{row['aspect_negative_total']}) против {rate_b} ({row['aspect_not_negative_with_negative_vote']} "
                           f"из {row['aspect_not_negative_total']}) при отсутствии отрицательной оценки этого аспекта")
        explanation = explanation[0].upper() + explanation[1:]
        report.append(f"- Отрицательное упоминание `{aspect}` связано с отказом. {explanation}. "
                      f"{quote(examples[aspect][key])}")


def save_report(directory: Path, summary: dict, quotes: list[dict], situations: dict,
                focus: dict | None, reverse: dict | None) -> None:
    examples = {item["aspect"]: item for item in quotes}
    roles = summary["associations"]
    stats = summary["situations"]
    eligible = [row for row in roles if not row["small_group"] and row["difference_pp"] > 0]
    top = sorted(eligible, key=lambda row: (-row["difference_pp"], row["aspect"]))[:3]
    sole = sorted((row for row in roles if not row["sole_small_group"] and row["sole_difference_pp"] > 0),
                  key=lambda row: (-row["sole_difference_pp"], row["aspect"]))[:2]
    positive = sorted((row for row in roles if not row["small_group"] and row["aspect_negative_with_positive_vote"] > 0),
                      key=lambda row: (-row["aspect_negative_with_positive_vote"], row["aspect"]))[:2]
    chart = Figure(figsize=(8, 3.7), layout="constrained")
    axis = chart.subplots()
    bars = axis.barh([row["situation"] if row["situation"] != "other" else "Вне ситуаций" for row in stats],
                     [100 * row["share_of_known"] for row in stats], color="#41657c")
    axis.bar_label(bars, fmt="%.1f%%", padding=4)
    axis.invert_yaxis()
    axis.set(xlabel="Доля отзывов с известной рекомендацией, %", xlim=(0, 107))
    chart.savefig(directory / "situations.png", dpi=150)

    refusals = summary["negative_recommendations"]
    recommendations = summary["positive_recommendations"]
    forward_n = summary["divergences"].get("nonnegative_text_negative_vote", 0)
    reverse_n = summary["divergences"].get("negative_text_positive_vote", 0)
    if focus and focus.get("positive_example"):
        focus_quotes = f"Похвала в примере — {quote(focus['positive_example'])}. Отрицательная оценка — {quote(focus)}."
    else:
        focus_quotes = quote(focus)
    report = [
        "# P2-04. Связь аспектов с рекомендацией Steam (H2)", "",
        f"Корпус `{summary['run_id']}`. Отзывов с известной рекомендацией — {summary['known_recommendation']}. "
        f"«Не рекомендую» — {refusals}, «рекомендую» — {recommendations}. "
        f"Без известной рекомендации — {summary['unknown_recommendation']}. "
        f"Без оценки тональности текста — {summary['unscored_documents']}.", "",
        "## Четыре ситуации", "",
        "Аспект считается отрицательным, если хотя бы один фрагмент оценён отрицательно. Для сравнения числа "
        "аспектов положительными считаются аспекты с положительной и без отрицательной оценки. "
        "Для S2 отдельная отрицательная нить означает ровно один отрицательный аспект при положительном "
        "или нейтральном тексте. При пересечении S1 и S2 в основном подсчёте приоритет у S2, "
        "при пересечении S3 и S4 — у S4. Вне ситуаций остаются отзывы, которые не подошли ни под одно правило.", "",
        "| Ситуация | Отзывы | Доля всех | Отзывы по правилу до устранения пересечений | Пример |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in stats:
        code = row["situation"]
        report.append(f"| {code} · {LABELS[code]} | {row['exclusive_reviews']} | {percentage(row['share_of_known'])} | "
                      f"{row['matching_reviews']} | {quote(situations.get(code))} |")
    report += ["", "![Четыре ситуации](situations.png)", "",
               "## Расхождения между текстом и рекомендацией", "",
               f"- **Положительный или нейтральный текст и «не рекомендую»** — {forward_n} из {refusals} "
               f"({percentage(forward_n / refusals if refusals else None)}). В {summary['main_case']} отзывах "
               f"этой группы есть отрицательный аспект и выполняется S2. {focus_quotes}",
               f"- **Отрицательный текст и «рекомендую»** — {reverse_n} из {recommendations} "
               f"({percentage(reverse_n / recommendations if recommendations else None)}). {quote(reverse)}",
               f"- У {summary['divergence_without_negative_aspect']} отзывов с неотрицательным текстом и отказом "
               "аспектный разбор не нашёл отрицательной оценки. В списке расхождений для них сохранены "
               "доступные оценки и цитата из текста.", "",
               "## Сила связи по аспектам", "",
               "Δ — разница долей «не рекомендую» при отрицательной оценке аспекта и при её отсутствии. "
               "В колонке одной нити есть хотя бы один другой аспект, и все остальные аспекты положительны "
               "или нейтральны. Фон для этой колонки — отзывы без отрицательных аспектов, включая отзывы без "
               "выделенных аспектов. При размере любой сравниваемой группы меньше 30 показатель помечен звёздочкой.", "",
               "| Аспект | A− среди «не рекомендую» | A− среди «рекомендую» | «Не рекомендую» при A− | "
               "«Не рекомендую» без A− | Δ, п. п. | «Не рекомендую» при одной нити | Δ к фону, п. п. |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in roles:
        delta = signed(row["difference_pp"]) + ("*" if row["small_group"] else "")
        sole_delta = signed(row["sole_difference_pp"]) + ("*" if row["sole_small_group"] else "")
        report.append(
            f"| {row['aspect']} | {row['aspect_negative_with_negative_vote']}/{refusals} "
            f"({percentage(row['p_aspect_negative_given_negative_vote'])}) | "
            f"{row['aspect_negative_with_positive_vote']}/{recommendations} "
            f"({percentage(row['p_aspect_negative_given_positive_vote'])}) | "
            f"{row['aspect_negative_with_negative_vote']}/{row['aspect_negative_total']} "
            f"({percentage(row['p_negative_vote_given_aspect_negative'])}) | "
            f"{row['aspect_not_negative_with_negative_vote']}/{row['aspect_not_negative_total']} "
            f"({percentage(row['p_negative_vote_given_aspect_not_negative'])}) | {delta} | "
            f"{row['sole_with_others_negative_votes']}/{row['sole_with_others_total']} "
            f"({percentage(row['p_negative_vote_given_sole_with_others'])}) | {sole_delta} |"
        )
    report += ["", "## Вывод по H2", ""]
    if top and summary["main_case"]:
        report.append("В этом корпусе положительный или нейтральный тон сочетается с отказом и отрицательной "
                      "оценкой отдельной стороны игры. Ниже приведены наиболее выраженные связи "
                      "по разнице долей на полном корпусе.")
    else:
        report.append("В этом прогоне критерий H2 не выполнен. Для него нужны отзывы основного случая "
                      "и хотя бы одна положительная разница долей при достаточном размере групп.")
    report.append("")
    comparison(report, top, examples, "negative_vote")
    if sole:
        report += ["", "**Когда остальные упомянутые аспекты оценены без минуса**", ""]
        comparison(report, sole, examples, "sole_negative_vote", sole=True)
    if positive:
        report += ["", "**Отрицательные аспекты в положительных рекомендациях**", ""]
    for row in positive:
        aspect = row["aspect"]
        report.append(f"- `{aspect}` отмечен отрицательно в {row['aspect_negative_with_positive_vote']} "
                      f"положительных рекомендациях. {quote(examples[aspect]['positive_vote'])}")
    report += [
        "", "Сопоставление описывает совместную встречаемость в корпусе. У рекомендаций могут быть другие "
        "связанные факторы, включая различия между играми. Цитаты показывают отдельные случаи, "
        "а агрегаты используют модельные оценки. Интервалы неопределённости не рассчитывались.", "",
        "## Ручная проверка", "",
        "Ожидает проверки человеком. В выборке отдельно отобраны отзывы S2 и отзывы с одной отрицательной "
        "нитью при других оценённых аспектах. Из отбора исключены отзывы, участвовавшие в обучении "
        "и подборе параметров P1-11 и P1-12. После просмотра результаты импорта сохраняются "
        "в подпапке `human-review/`.", "",
        "[Ситуации](situations.csv) · [Сила связи](associations.csv) · [Расхождения с цитатами](disagreements.jsonl) · "
        "[Цитаты по каждому аспекту](association_quotes.jsonl) · [Выборка для проверки](review_sample.csv)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(report).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-04 {summary['run_id']} known={summary['known_recommendation']} "
        f"disagreements={forward_n + reverse_n} manual_review_pending\n"
    ).encode())
