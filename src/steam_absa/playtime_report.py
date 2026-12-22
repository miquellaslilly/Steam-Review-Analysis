"""Publish the tables, plot and interpretation of the playtime comparison."""

from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from .artifacts import write_bytes


TONES = (("positive", "Положительная", "#327367"), ("neutral", "Нейтральная", "#b99b52"),
         ("negative", "Отрицательная", "#a94c46"))


def percentage(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}%".replace(".", ",")


def count_share(count: int, value: float | None) -> str:
    return f"{count} ({percentage(value)})"


def save_report(directory: Path, summary: dict, aspects: list[dict], reasons: list[dict]) -> None:
    groups = summary["groups"]
    measured = [row for row in groups[:-1] if row["reviews"]]
    figure = Figure(figsize=(10.5, 8), layout="constrained")
    tone_axis, gameplay_axis, detail_axis = figure.subplots(3, 1, sharex=True)
    if measured:
        ticks = range(len(measured))
        bases = [0.0] * len(measured)
        for tone, name, color in TONES:
            values = [100 * row[f"document_{tone}_share"] for row in measured]
            tone_axis.bar(list(ticks), values, bottom=bases, color=color, label=name)
            bases = [base + value for base, value in zip(bases, values, strict=True)]
        if any(row["document_unscored"] for row in measured):
            tone_axis.bar(list(ticks), [100 * row["document_unscored"] / row["reviews"] for row in measured],
                          bottom=bases, color="#a6aeb2", label="Без оценки")
        tone_axis.set(ylabel="Доля отзывов, %", ylim=(0, 100), title="Тональность целого отзыва")
        figure.legend(*tone_axis.get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
        gameplay = [100 * row["gameplay_share"] for row in measured]
        gameplay_axis.bar(list(ticks), gameplay, color="#427b95")
        gameplay_axis.set(ylabel="Доля отзывов, %", ylim=(0, max(5, max(gameplay) + 5)), title="Игровой процесс")
        for key, name, color in (
            ("technical_problem_share", "Технические проблемы", "#a94c46"),
            ("negative_aspect_reason_share", "Причина отрицательной оценки", "#65528d"),
        ):
            detail_axis.plot(list(ticks), [100 * row[key] for row in measured], marker="o", label=name, color=color)
        detail_axis.set(ylabel="Доля отзывов, %", xlabel="Игровое время на момент публикации, ч",
                        xticks=list(ticks), xticklabels=[f"{row['group']}\nn={row['reviews']}" for row in measured])
        maximum = max(max(row["technical_problem_share"], row["negative_aspect_reason_share"]) for row in measured)
        detail_axis.set_ylim(0, max(1, 145 * maximum))
        detail_axis.legend(frameon=False, ncols=2, loc="upper center")
    else:
        tone_axis.set_axis_off()
        gameplay_axis.set_axis_off()
        detail_axis.set_axis_off()
        tone_axis.text(0.5, 0.5, "Нет отзывов с известным историческим временем", ha="center",
                       transform=tone_axis.transAxes)
    figure.savefig(directory / "playtime.png", dpi=160)

    issues = summary["time_issues"]
    missing = issues.get("missing_playtime_at_review", 0)
    invalid = issues.get("invalid_playtime_at_review", 0)
    exceeds = issues.get("playtime_at_review_exceeds_forever", 0)
    lines = [
        "# P2-05. Игровое время и содержание отзывов (H3)", "",
        f"Корпус `{summary['run_id']}`, {summary['total_reviews']} отзывов. "
        "Основное поле — `playtime_at_review` в минутах. Границы интервалов указаны в часах. "
        "Квадратная скобка включает границу, круглая оставляет её за интервалом. "
        "`playtime_forever` используется только для проверки согласованности.", "",
        f"Историческое время известно у **{summary['known_playtime']}** отзывов. "
        f"Отсутствующее ({missing}) и некорректное ({invalid}) время вынесено в отдельную строку. "
        f"Случаев, где историческое время превышает общее, — {exceeds}. "
        "Они отмечены в журнале и учтены по историческому полю.", "",
        "## Тональность и рекомендация", "",
        "| Время, ч | Отзывы | Игры | Положительная | Нейтральная | Отрицательная | Без оценки | «Не рекомендую»¹ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in groups:
        cells = [count_share(row[f"document_{tone}"], row[f"document_{tone}_share"]) for tone, _, _ in TONES]
        lines.append(f"| {row['group']} | {row['reviews']} | {row['games']} | {' | '.join(cells)} | "
                     f"{row['document_unscored']} | {count_share(row['not_recommended'], row['not_recommended_share_known'])} |")
    lines += ["", "¹ Доля среди отзывов с известной рекомендацией. Доли тональности считаются от всех отзывов группы.", "",
              "![Различия по игровому времени](playtime.png)", "",
              "## Аспекты и причины", "",
              "| Время, ч | Ведущие аспекты по числу отзывов | Игровой процесс | Технические проблемы | "
              "С причиной оценки аспекта | С причиной отрицательной оценки аспекта |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in groups:
        top = sorted((item for item in aspects if item["group"] == row["group"] and item["reviews"]),
                     key=lambda item: (-item["reviews"], item["aspect"]))[:3]
        common = ", ".join(f"{item['aspect']} ({percentage(item['share'])})" for item in top) or "—"
        lines.append(
            f"| {row['group']} | {common} | {count_share(row['gameplay_reviews'], row['gameplay_share'])} | "
            f"{count_share(row['technical_problem_reviews'], row['technical_problem_share'])} | "
            f"{count_share(row['reviews_with_aspect_reason'], row['aspect_reason_share'])} | "
            f"{count_share(row['reviews_with_negative_aspect_reason'], row['negative_aspect_reason_share'])} |"
        )
    lines += [
        "", "Игровые механики представлены категорией `gameplay`. Технические проблемы — отрицательными "
        "оценками `performance` или `technical quality`. Аспект учитывается один раз на отзыв, а в CSV "
        "отдельно приведены числа положительных, нейтральных и отрицательных оценок фрагментов. "
        "В одном отзыве могут сочетаться несколько аспектов и оценок.", "",
        "### Примеры причин отрицательной оценки", "",
    ]
    negative_reasons = [item for item in reasons if item["aspect_sentiment"] == "negative"]
    for row in groups:
        entries = [item for item in negative_reasons if item["group"] == row["group"]]
        if not entries:
            continue
        item = min(entries, key=lambda value: (abs(len(value["evidence"]) - 110), value["segment_id"]))
        quote = escape(" ".join(item["evidence"].splitlines()), quote=False)
        lines.append(f"- **{row['group']}** · `{item['aspect']}`. «{quote}» (`{item['segment_id']}`).")
    if not negative_reasons:
        lines.append("Правила P1-15 не выделили ни одной причины отрицательной оценки аспекта в этом прогоне.")
    if summary["source"]["p2_02"]:
        lines += ["", "## Информативность", "",
                  "| Время, ч | Низкая | Средняя | Высокая |", "| --- | ---: | ---: | ---: |"]
        for row in groups:
            levels = " | ".join(count_share(row[f"informativeness_{level}"], row[f"informativeness_{level}_share"])
                                for level in ("low", "medium", "high"))
            lines.append(f"| {row['group']} | {levels} |")
        lines += ["", "Классы взяты из P2-02. В анализ включены отзывы всех классов."]
    else:
        lines += ["", "Информативность в этом прогоне не сопоставлялась. Источник P2-02 не задан."]
    lines += ["", "## Вывод и ограничения", ""]
    if len(measured) >= 2:
        for field, name in (("document_negative_share", "Доля отзывов с отрицательной тональностью"),
                            ("gameplay_share", "Доля отзывов с упоминанием игрового процесса"),
                            ("technical_problem_share", "Доля отзывов с техническими проблемами")):
            low, high = min(measured, key=lambda item: item[field]), max(measured, key=lambda item: item[field])
            lines.append(f"- {name} по группам составила от {percentage(low[field])} "
                         f"(`{low['group']}`, {low['reviews']} отзывов) до {percentage(high[field])} "
                         f"(`{high['group']}`, {high['reviews']} отзывов).")
    if not measured:
        lines.append("- Историческое время отсутствует во всей выборке. Сравнение по времени на момент отзыва недоступно.")
    lines += [
        "- Доли описывают связь с игровым временем в этом корпусе. В группах различаются размеры и состав игр. "
        "Тональность и аспекты получены моделями, а причины — правилами P1-15.",
        "- Извлечённые причины редки. Нулевая частота означает, что правило ничего не выделило в данной группе. "
        "Игровое время используется только для группировки отзывов.", "",
        "[Таблица групп](groups.csv) · [Таблица аспектов](aspects.csv) · [Сводка причин](reason_counts.csv) · "
        "[Причины с цитатами](reasons.jsonl) · [Группы по ID отзывов](review_groups.jsonl) · "
        "[Журнал проблем времени](time_issues.jsonl)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-05 {summary['run_id']} field={summary['time_field']} "
        f"known={summary['known_playtime']} unknown={summary['unknown_playtime']}\n"
    ).encode())
