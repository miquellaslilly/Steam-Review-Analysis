"""Write the corpus and held-out metric summaries for P1-12."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay


def save_fragment_report(directory: Path, summary: dict) -> None:
    corpus = summary["corpus"]
    splits = summary["splits"]
    metrics = summary["metrics"]
    polarity = ("segment_sentiment", "aspect_sentiment_on_gold_quotes")
    names = ("Тональность фразы", "Тональность аспекта по ручной цитате")
    lines = [
        "# Тональность фраз и аспектов (P1-12)", "",
        f"В корпусе `{summary['run_id']}` оценено {corpus['segments']} фраз. "
        f"Аспекты найдены в {corpus['segments_with_aspects']} фразах, всего {corpus['aspect_ratings']} оценок. "
        f"В {corpus['reviews_with_positive_and_negative_aspects']} отзывах присутствуют обе полярности аспектов.",
        "", "| Выборка | Отзывы | Фразы | Ручные оценки аспектов |", "| --- | ---: | ---: | ---: |",
    ]
    for name, row in splits.items():
        lines.append(f"| {name} | {row['reviews']} | {row['segments']} | {row['aspect_ratings']} |")
    lines.extend(["", "| Задача | Macro-F1 | Weighted-F1 | Accuracy |", "| --- | ---: | ---: | ---: |"])
    figure = Figure(figsize=(10.5, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "metric", "value"))
        for task, title, ax in zip(polarity, names, figure.subplots(1, 2), strict=True):
            data = metrics[task]
            values = [data[key] for key in ("macro_f1", "weighted_f1", "accuracy")]
            lines.append(f"| {title} | " + " | ".join(f"{value:.3f}" for value in values) + " |")
            for key, value in zip(("macro_f1", "weighted_f1", "accuracy"), values, strict=True):
                writer.writerow((task, key, value))
            display = ConfusionMatrixDisplay(np.asarray(data["confusion_matrix"]), display_labels=summary["labels"])
            display.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set(title=title, xlabel="Предсказанная метка", ylabel="Ручная метка")
        lines.extend(["", "| Задача | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: |"])
        for task, title in (("aspect_detection", "Поиск аспекта"), ("aspect_with_sentiment", "Аспект вместе с тональностью")):
            values = [metrics[task][key] for key in ("precision", "recall", "f1")]
            lines.append(f"| {title} | " + " | ".join(f"{value:.3f}" for value in values) + " |")
            for key, value in zip(("precision", "recall", "f1"), values, strict=True):
                writer.writerow((task, key, value))
    figure.savefig(directory / "confusion_matrices.png", dpi=140)
    cluster = summary["source"]["cluster"]["run"]
    lines.extend([
        "", f"Seed `{summary['seed']}`. Для поиска аспектов использованы текст и принятые названия кластеров `{cluster}`. "
        f"Порог {summary['aspect_threshold']:.2f} выбран на валидации. Модели тональности используют текст; "
        "модель оценки аспекта также получает имя найденной стороны игры.",
        "", "### Интерпретация", "",
        "- Кластеры P1-09 построены на полном корпусе. Числа поиска аспектов относятся к этому корпусу.",
        "- Проверка тональности на ручных цитатах оценивает классификатор при заданном аспекте и цитате. "
        "Метрика «аспект вместе с тональностью» проверяет обе стадии сразу.",
        "- Фразы без найденного аспекта имеют пустой список `aspects`. Низкая уверенность поиска может скрывать аспект.",
        "- Уверенность берётся из вероятностей классификатора. Калибровка вероятностей отдельно не проверялась.",
        "- Цитаты и координаты относятся к исходному `review_text`. В них может остаться исходная разметка Steam.", "",
    ])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (directory / "run.log").write_text(
        f"{summary['created_at']} P1-12 run={summary['run_id']} seed={summary['seed']}\n"
        f"corpus={corpus}\nsplits={splits}\nexcluded={summary['training_exclusions']}\n",
        encoding="utf-8",
    )
