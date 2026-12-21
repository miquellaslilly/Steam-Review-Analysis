"""Write held-out quality and selection results for P2-02."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay


MODEL_TITLES = {"tfidf": "TF-IDF + логистическая регрессия",
                "tfidf_with_structure": "TF-IDF и структура текста + логистическая регрессия",
                "most_frequent": "Самый частый класс"}


def save_report(directory: Path, summary: dict) -> None:
    selected = summary["selected_model"]
    classes = summary["labels"]
    corpus = summary["corpus"]
    selection = summary["test_selection"]
    figure = Figure(figsize=(5.8, 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    matrix = summary["test"][selected]["confusion_matrix"]
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(title="Информативность на отложенных отзывах", xlabel="Предсказанная метка", ylabel="Ручная метка")
    figure.savefig(directory / "confusion_matrix.png", dpi=140)

    lines = [
        "# Классификация информативности (P2-02)", "",
        f"Корпус `{summary['run_id']}`, импорт P2-01 `{summary['source']['p2_01_run']}`, seed `{summary['seed']}`.",
        "", "| Выборка | Отзывы | low | medium | high |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, split in summary["splits"].items():
        counts = " | ".join(str(split["labels"][label]) for label in classes)
        lines.append(f"| {name} | {split['reviews']} | {counts} |")
    lines.extend(["", "| Модель | Macro-F1 (validation) | Macro-F1 (test) | Weighted-F1 (test) | Accuracy (test) |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name, metrics in summary["test"].items():
        validation = summary["validation"].get(name)
        validation_f1 = f"{validation['macro_f1']:.3f}" if validation is not None else "—"
        values = " | ".join(f"{metrics[key]:.3f}" for key in ("macro_f1", "weighted_f1", "accuracy"))
        lines.append(f"| {MODEL_TITLES[name]} | {validation_f1} | {values} |")
    lines.extend([
        "", f"На валидации выбрана модель **{MODEL_TITLES[selected]}**.",
        "Словарь, веса TF-IDF и параметры преобразования признаков обучены на train. "
        "Рекомендация Steam, тональность и метки спама не используются как признаки.",
        "", "![Матрица ошибок выбранной модели](confusion_matrix.png)",
        "", f"Политика включения — классы `{', '.join(summary['settings']['included_classes'])}`. "
        f"Включено {corpus['included']} из {corpus['reviews']} записей обработанного корпуса. "
        f"Класс `low` назначен правилом для {corpus['empty_text']} отзывов с пустым очищенным текстом.",
        "", f"Из тестовых отзывов, подходящих по ручной метке, фильтр сохранил {selection['eligible_retained']} "
        f"и исключил {selection['eligible_excluded']}. Среди неподходящих по ручной метке фильтр исключил "
        f"{selection['ineligible_excluded']} и сохранил {selection['ineligible_retained']}.",
        "", "`predictions.jsonl` хранит предсказанный класс, а `selection.jsonl` — флаг включения по тем же идентификаторам. "
        "Исходные отзывы доступны для прогона без фильтра. Метрики рассчитаны на отложенной части этой размеченной выборки. "
        "Переносимость на другие корпуса отдельно не проверялась.", "",
    ])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (directory / "run.log").write_text(
        f"{summary['created_at']} P2-02 run={summary['run_id']} seed={summary['seed']}\n"
        f"selected={selected} test_macro_f1={summary['test'][selected]['macro_f1']:.6f}\n"
        f"included={corpus['included']} reviews={corpus['reviews']}\n",
        encoding="utf-8",
    )
