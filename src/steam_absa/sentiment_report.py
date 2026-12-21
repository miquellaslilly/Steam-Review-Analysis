"""Write the P1-11 metric table, confusion matrices and run notes."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay


MODEL_TITLES = {
    "logistic_regression": "TF-IDF + логистическая регрессия",
    "linear_svm": "TF-IDF + линейная SVM",
    "sentence_bert_logistic_regression": "Sentence-BERT + логистическая регрессия",
}


def save_report(directory: Path, summary: dict) -> None:
    models = summary["models"]
    labels = summary["labels"]
    figures = Figure(figsize=(4.8 * len(models), 4.5), layout="constrained")
    FigureCanvasAgg(figures)
    axes = figures.subplots(1, len(models), squeeze=False)[0]
    lines = [
        "# Тональность целого отзыва (P1-11)", "",
        f"Корпус `{summary['run_id']}`. Seed `{summary['seed']}`. Целевая метка `document_sentiment`.",
        "", "| Выборка | Отзывы | Отрицательные | Нейтральные | Положительные |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, split in summary["splits"].items():
        counts = " | ".join(str(split["labels"][label]) for label in labels)
        lines.append(f"| {name} | {split['reviews']} | {counts} |")
    lines.extend([
        "", "| Модель | Macro-F1 (validation) | Macro-F1 (test) | Weighted-F1 (test) | Accuracy (test) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "C", "validation_macro_f1", "test_macro_f1", "test_weighted_f1", "test_accuracy"))
        for (name, entry), ax in zip(models.items(), axes, strict=True):
            test = entry["test"]
            values = (entry["validation_macro_f1"], test["macro_f1"], test["weighted_f1"], test["accuracy"])
            writer.writerow((name, entry["C"], *values))
            lines.append(f"| {MODEL_TITLES[name]} | " + " | ".join(f"{value:.3f}" for value in values) + " |")
            display = ConfusionMatrixDisplay(np.asarray(test["confusion_matrix"]), display_labels=labels)
            display.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set(title=MODEL_TITLES[name], xlabel="Предсказанная метка", ylabel="Ручная метка")
    figures.savefig(directory / "confusion_matrices.png", dpi=140)

    bert = summary["bert"]
    selected = summary["selected_model"]
    lines.extend(["", f"На валидации выбрана модель **{MODEL_TITLES[selected]}**.", ""])
    if bert["status"] == "unavailable":
        lines.append(f"Сравнение с Sentence-BERT недоступно (`{bert['embedding']['reason']}`).")
    else:
        embedding = bert["embedding"]
        decision = {"accepted": "добавлен в итоговый набор моделей", "rejected": "остался кандидатом"}
        lines.append(
            f"Вариант с замороженным `{embedding['model']}` (ревизия `{embedding['revision']}`) "
            f"дал {bert['validation_macro_f1']:.3f} macro-F1 на валидации. "
            f"Разница с лучшей классической моделью {bert['validation_macro_f1_gain']:+.3f}, "
            f"порог {bert['min_macro_f1_gain']:.3f}. Вариант {decision[bert['status']]}.",
        )
    lines.extend([
        "", "### Ограничения", "",
        "- Выборка P1-07 стратифицирована по рекомендациям Steam при отборе. Результаты относятся к этой выборке.",
        "- Разбиение по отзывам может включать одну игру в разных частях. Перенос на новые игры не проверялся.",
        "- Точность для редких классов оценена на малом числе примеров. Метрики по классам и числа ошибок есть в `summary.json`.",
        "- Метки взяты из строк с `checked = yes`. История подготовки черновиков на листе «Отзывы» отдельно не записана.",
        "",
    ])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (directory / "run.log").write_text(
        f"{summary['created_at']} P1-11 run={summary['run_id']} seed={summary['seed']}\n"
        f"splits={summary['splits']} exclusions={summary['exclusions']}\n"
        f"selected={selected} bert={bert['status']} test_macro_f1={models[selected]['test']['macro_f1']:.6f}\n",
        encoding="utf-8",
    )
