"""Publish novelty detection metrics and source examples."""

import csv
from html import escape
from pathlib import Path

from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from .artifacts import write_bytes, write_jsonl


NAMES = {"one_class_svm": "One-Class SVM", "isolation_forest": "Isolation Forest"}
OUTCOMES = {
    "true_positive": ("Найденные редкие темы", True, True),
    "false_negative": ("Пропущенные редкие темы", True, False),
    "false_positive": ("Ложные срабатывания", False, True),
}


def number(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def choose_examples(predictions: list[dict]) -> list[dict]:
    examples = []
    for model in NAMES:
        for outcome, (_, rare, detected) in OUTCOMES.items():
            candidates = [row for row in predictions if row["gold_rare"] is rare
                          and row["detectors"][model]["predicted_rare"] is detected]
            candidates.sort(key=lambda row: (
                len(row["evidence"]) > 230,
                row["detectors"][model]["anomaly_score"] * (-1 if detected else 1),
                row["segment_id"],
            ))
            seen = set()
            for row in candidates:
                if row["gold_aspect"] in seen:
                    continue
                examples.append({"model": model, "outcome": outcome, "app_id": row["app_id"],
                                 "review_id": row["review_id"], "segment_id": row["segment_id"],
                                 "gold_aspect": row["gold_aspect"], "p1_10_topic": row["p1_10_topic"],
                                 "anomaly_score": row["detectors"][model]["anomaly_score"],
                                 "evidence": row["evidence"], "evidence_start_char": row["evidence_start_char"],
                                 "evidence_end_char": row["evidence_end_char"]})
                seen.add(row["gold_aspect"])
                if len(seen) == 2:
                    break
    return examples


def save_report(directory: Path, summary: dict, predictions: list[dict]) -> None:
    methods = summary["methods"]
    fields = ("precision", "recall", "f1", "macro_f1", "weighted_f1", "average_precision", "tp", "fp", "fn", "tn")
    with (directory / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", *fields))
        for name, result in methods.items():
            writer.writerow((NAMES[name], *(result["test"][field] for field in fields)))
    with (directory / "rare_aspects.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("aspect", "train", "validation", "test", *NAMES))
        writer.writeheader()
        writer.writerows(summary["rare_aspects"])
    examples = choose_examples(predictions)
    write_jsonl(directory / "examples.jsonl", examples)

    chart = Figure(figsize=(7.5, 4.7), layout="constrained")
    axis = chart.subplots()
    gold = [row["gold_rare"] for row in predictions]
    for (name, title), color in zip(NAMES.items(), ("#416b85", "#a14f39"), strict=True):
        precision, recall, _ = precision_recall_curve(gold, [row["detectors"][name]["anomaly_score"] for row in predictions])
        axis.step(recall, precision, where="post", label=title, color=color)
        test = methods[name]["test"]
        axis.scatter(test["recall"], test["precision"], color=color, zorder=3)
    axis.axhline(summary["settings"]["test_prevalence"], color="#777777", linestyle="--", label="Доля редких тем")
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.04))
    axis.legend(frameon=False)
    chart.savefig(directory / "precision_recall.png", dpi=150)

    train = summary["splits"]["train"]
    test = summary["splits"]["test"]
    lines = [
        "# P2-09. Детекция редких аспектов", "",
        f"Корпус `{summary['run_id']}`. Для обоих детекторов использованы сохранённые векторы фрагментов Sentence-BERT "
        "из P1-08 и проверенная разметка P1-07. Названия кластеров из P1-10 приводятся для контекста примеров. "
        "Признаки детекторов состоят только из эмбеддингов.", "",
        f"Известными считались аспекты с поддержкой от **{summary['min_known_train_support']}** фрагментов "
        "в тренировочной части. Редкие аспекты определены по этому порогу до подбора моделей. Их фрагменты "
        f"исключены из обучения. Обе модели обучались на одних и тех же **{train['used_for_fitting']}** фрагментах известных тем. "
        "Фрагменты с несколькими аспектами и фрагменты без подтверждённого аспекта вынесены в журнал.", "",
        "## Состав выборки", "",
        "| Часть | Отзывы | Известные | Редкие |",
        "| --- | ---: | ---: | ---: |",
    ]
    for part, label in (("train", "Тренировка"), ("validation", "Валидация"), ("test", "Тест")):
        row = summary["splits"][part]
        lines.append(f"| {label} | {row['reviews']} | {row['known']} | {row['rare']} |")
    lines += [
        "", "Параметры и пороги выбраны по F1 редкого класса на валидации. Для каждого варианта проверялись "
        "пороги по одним и тем же квантилям баллов на тренировочных данных. "
        "На тесте для каждого детектора использован его зафиксированный порог.", "",
        "## Метрики на отложенных отзывах", "",
        "| Детектор | Precision | Recall | F1 | Macro-F1 | Weighted-F1 | Average precision | Найдено | Пропущено | Ложных срабатываний |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in methods.items():
        row = result["test"]
        lines.append(f"| {NAMES[name]} | " + " | ".join(
            [number(row[key]) for key in fields[:6]] + [str(row[key]) for key in ("tp", "fn", "fp")]
        ) + " |")
    lines += [
        "", f"В тесте **{test['rare']}** редких фрагментов из {test['known'] + test['rare']}. "
        "Precision, recall и F1 в таблице относятся к редкому классу. "
        "Точки на графике показывают выбранные на валидации пороги.", "",
        "![Precision–recall на отложенных отзывах](precision_recall.png)", "",
        "| Редкий аспект | В тесте | Найдено SVM | Найдено Isolation Forest |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in summary["rare_aspects"]:
        if row["test"]:
            lines.append(f"| {row['aspect']} | {row['test']} | {row['one_class_svm']} | {row['isolation_forest']} |")
    lines += ["", "## Примеры из теста", ""]
    for name, title in NAMES.items():
        lines.append(f"### {title}")
        lines.append("")
        for outcome, (label, _, _) in OUTCOMES.items():
            lines.extend([f"**{label}**", ""])
            selected = [row for row in examples if row["model"] == name and row["outcome"] == outcome]
            if not selected:
                lines.extend(["Таких случаев в тесте нет.", ""])
                continue
            for row in selected:
                quote = escape(" ".join(row["evidence"].splitlines()), quote=False)
                lines.append(f"- `{row['gold_aspect']}` (`{row['segment_id']}`). «{quote}»")
            lines.append("")
    ranked = sorted(methods, key=lambda name: methods[name]["test"]["f1"], reverse=True)
    first, second = ranked
    chosen = methods[first]["test"]
    gap = chosen["f1"] - methods[second]["test"]["f1"]
    if gap:
        lines.append(f"На этом тесте у **{NAMES[first]}** выше F1 редкого класса на {number(gap)}.")
    else:
        lines.append("На этом тесте F1 редкого класса совпал.")
    prevalence = summary["settings"]["test_prevalence"]
    lines += [
        f"У правила «считать редким каждый фрагмент» precision составляет {number(prevalence)}, "
        f"recall составляет 1,000, а F1 составляет {number(2 * prevalence / (1 + prevalence))}. "
        "Оба детектора дали много ложных срабатываний.", "",
        "Редкость определяется внутри размеченной выборки. Редкие темы исключены из обучения детекторов, "
        "а размеченные редкие примеры из валидации использованы для настройки. "
        "Близкие метки разметки, например `audio` и `music`, могут попадать в разные классы. "
        f"В тесте всего {test['rare']} редких фрагментов, поэтому метрики чувствительны к каждому решению.", "",
        "[Метрики](metrics.csv) · [Редкие аспекты](rare_aspects.csv) · [Все тестовые решения](test_predictions.jsonl) · "
        "[Примеры с цитатами](examples.jsonl) · [Состав выборки](sample.jsonl) · [Журнал исключений](exclusions.jsonl)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-09 {summary['run_id']} train={train['used_for_fitting']} test_rare={test['rare']}\n"
    ).encode())
