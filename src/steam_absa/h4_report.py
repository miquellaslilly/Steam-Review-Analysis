"""Publish the paired sentiment comparison and its Steam disagreements."""

import csv
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

from .artifacts import write_bytes


DISAGREEMENTS = {
    "nonnegative_text_negative_vote": "Положительный или нейтральный текст и «не рекомендую»",
    "negative_text_positive_vote": "Отрицательный текст и «рекомендую»",
}


def rate(value: float) -> str:
    return f"{100 * value:.2f}%".replace(".", ",")


def metric(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def sample_quote(row: dict, category: str) -> str:
    tone = "negative" if category == "negative_text_positive_vote" else row["predicted_document_sentiment"]
    fragment = min(row["fragments"], key=lambda item: (
        item["gold_sentiment"] != tone, abs(len(item["evidence"]) - 110), item["segment_id"],
    ))
    evidence = escape(" ".join(fragment["evidence"].splitlines()), quote=False)
    return f"«{evidence}» (`{fragment['segment_id']}`)"


def save_report(directory: Path, summary: dict, disagreements: list[dict]) -> None:
    sample = summary["sample"]
    scores = summary["local_comparison"]
    fields = ("accuracy", "macro_f1", "weighted_f1", "equal_review_accuracy")
    methods = {"A": "Метка целого отзыва перенесена на каждый его фрагмент",
               "B": "Метка предсказана для каждого фрагмента"}
    with (directory / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment", "unit", "test_reviews", "test_fragments", *fields))
        for arm, metrics in scores.items():
            writer.writerow((arm, "fragment", sample["common_reviews"], sample["common_fragments"],
                             *(metrics[field] for field in fields)))
    with (directory / "disagreements.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("app_id", "review_id", "recommended", "gold_document_sentiment",
                                                     "predicted_document_sentiment", "model_disagreement", "human_disagreement"),
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(disagreements)

    chart = Figure(figsize=(10.5, 4.7), layout="constrained")
    matrices = {arm: np.asarray(metrics["confusion_matrix"]) for arm, metrics in scores.items()}
    maximum = max(matrix.max() for matrix in matrices.values())
    axes = chart.subplots(1, 2)
    for (arm, matrix), axis in zip(matrices.items(), axes, strict=True):
        display = ConfusionMatrixDisplay(matrix, display_labels=summary["labels"])
        display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d", im_kw={"vmin": 0, "vmax": maximum})
        axis.set(title=f"Эксперимент {arm}", xlabel="Предсказанная метка", ylabel="Ручная метка фрагмента")
    chart.colorbar(axes[0].images[0], ax=axes, shrink=0.85, label="Число фрагментов")
    chart.savefig(directory / "comparison.png", dpi=150)

    lines = [
        "# P2-06. Тональность отзыва и фрагмента (H4)", "",
        f"Корпус `{summary['run_id']}`. Общий тест содержит **{sample['common_reviews']} отзывов** "
        f"и **{sample['common_fragments']} проверенных фрагментов**. Использованы сохранённые предсказания "
        f"P1-11 (`{summary['source']['p1_11_run']}`) и P1-12 (`{summary['source']['p1_12_run']}`). "
        "Оценка проведена по ручной тональности каждого фрагмента.", "",
        "## Сравнение на одной тестовой выборке", "",
        "| Эксперимент | Способ поставить метку фрагменту | Accuracy | Macro-F1 | Weighted-F1 | "
        "Средняя accuracy по отзывам¹ |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, metrics in scores.items():
        lines.append(f"| {arm} | {methods[arm]} | {rate(metrics['accuracy'])} | {metric(metrics['macro_f1'])} | "
                     f"{metric(metrics['weighted_f1'])} | {rate(metrics['equal_review_accuracy'])} |")
    distribution = scores["B"]["per_class"]
    pairs = summary["paired_outcomes"]
    lines += [
        "", "¹ Сначала доля верных фрагментов считается внутри каждого отзыва, затем эти доли усредняются.",
        "", f"Состав выборки — {int(distribution['negative']['support'])} отрицательных, "
        f"{int(distribution['neutral']['support'])} нейтральных и {int(distribution['positive']['support'])} положительных фрагментов. "
        f"Число верных ответов только у A — {pairs['only_a_correct']}, только у B — {pairs['only_b_correct']}, "
        f"у обеих моделей — {pairs['both_correct']}. Число общих ошибок — {pairs['both_incorrect']}.",
        "", "![Матрицы ошибок на одних и тех же фрагментах](comparison.png)", "",
    ]
    delta = scores["B"]["macro_f1"] - scores["A"]["macro_f1"]
    if delta > 0:
        lines.append(f"На общем тесте результат поддерживает H4. Macro-F1 фрагментной модели выше на {metric(delta)}.")
    elif delta < 0:
        lines.append(f"На общем тесте H4 не подтвердилась. Macro-F1 фрагментной модели ниже на {metric(-delta)}.")
    else:
        lines.append("На общем тесте у обеих моделей одинаковый Macro-F1.")
    lines += [
        f"Recall отрицательных фрагментов составил {rate(distribution['negative']['recall'])} у B "
        f"и {rate(scores['A']['per_class']['negative']['recall'])} у A. Тест небольшой, а фрагменты одного отзыва связаны.",
        "", "## Дополнительные результаты на тех же отзывах", "",
        f"- **A на уровне отзыва.** По ручной тональности целого текста accuracy "
        f"{rate(summary['a_document_metrics']['accuracy'])}, macro-F1 {metric(summary['a_document_metrics']['macro_f1'])}.",
        f"- **B на уровне аспекта.** F1 поиска аспекта {metric(summary['b_aspects']['detection']['f1'])}, "
        f"F1 поиска аспекта вместе с его тональностью {metric(summary['b_aspects']['detection_with_sentiment']['f1'])}. "
        "Аспектная часть использует кластеры, построенные на полном корпусе.", "",
        "## Расхождения с рекомендацией Steam", "",
    ]
    votes = summary["disagreements"]
    lines += [
        f"В общем тесте {votes['negative_votes']} отрицательных рекомендаций и {votes['positive_votes']} положительных. "
        f"Рекомендация отсутствует у {votes['unknown_votes']} отзывов. Рекомендация Steam хранится отдельно от меток тональности.", "",
        "| Ситуация | По предсказанию A | По ручной метке целого отзыва |", "| --- | ---: | ---: |",
    ]
    for key, label in DISAGREEMENTS.items():
        lines.append(f"| {label} | {votes['model'].get(key, 0)} | {votes['human'].get(key, 0)} |")
    lines.append("")
    for key, label in DISAGREEMENTS.items():
        examples = [row for row in disagreements if row["model_disagreement"] == key]
        if examples:
            row = min(examples, key=lambda item: (item["human_disagreement"] != key, item["app_id"], item["review_id"]))
            lines.append(f"- **{label}.** Предсказание A `{row['predicted_document_sentiment']}`, ручная метка "
                         f"`{row['gold_document_sentiment']}`. {sample_quote(row, key)}.")
    lines += [
        "", "[Эксперимент A](experiment-a/) · [Эксперимент B](experiment-b/) · "
        "[Сводная таблица](comparison.csv) · [Таблица расхождений](disagreements.csv) · "
        "[Расхождения с исходными текстами](disagreements.jsonl)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-06 {summary['run_id']} reviews={sample['common_reviews']} "
        f"fragments={sample['common_fragments']} cached_predictions\n"
    ).encode())
