"""Publish comparable clustering metrics and examples for P2-08."""

import csv
from html import escape
from pathlib import Path

from matplotlib.figure import Figure

from .artifacts import write_bytes


NAMES = {"tfidf": "TF-IDF", "word2vec": "Word2Vec", "sentence_bert": "Sentence-BERT"}


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}".replace(".", ",")


def quote(text: str) -> str:
    return escape(" ".join(text.splitlines()), quote=False).replace("|", "&#124;")


def save_report(directory: Path, summary: dict, examples: list[dict]) -> None:
    methods = summary["methods"]
    sample = summary["sample"]
    with (directory / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("representation", "features", "train_fragments", "test_fragments", "test_clusters",
                         "test_noise_fraction", "largest_test_cluster_fraction", "silhouette", "silhouette_fragments",
                         "co_cluster_jaccard", "gold_ari", "gold_fragments"))
        for key, row in methods.items():
            writer.writerow((NAMES[key], row["features"], sample["train"], sample["test"], row["clusters"],
                             row["noise_fraction"], row["largest_cluster_fraction_assigned"], row["silhouette"],
                             row["silhouette_segments"], row["stability"]["co_cluster_jaccard"],
                             row["gold_ari"], row["gold_segments"]))
    chart = Figure(figsize=(10.5, 3.8), layout="constrained")
    for (field, title), axis in zip((("silhouette", "Силуэт на общих фрагментах теста"),
                                   ("gold_ari", "ARI по ручным меткам аспектов")), chart.subplots(1, 2), strict=True):
        available = [(NAMES[name], row[field]) for name, row in methods.items() if row[field] is not None]
        if available:
            labels, values = zip(*available, strict=True)
            axis.barh(labels, values, color="#426d84")
            for position, value in enumerate(values):
                axis.annotate(number(value), (max(0, value), position), xytext=(5, 0), textcoords="offset points", va="center")
            axis.axvline(0, color="#68747a", linewidth=0.8)
            axis.invert_yaxis()
            axis.set_xlim(min(0, min(values) * 1.15), max(0.06, max(values) + 0.08))
        else:
            axis.text(0.5, 0.5, "Метрика недоступна", transform=axis.transAxes, ha="center")
        axis.set_title(title)
    chart.savefig(directory / "comparison.png", dpi=150)

    p = summary["kmeans"]
    fits = summary["classical_settings"]["features"]["word2vec"]
    lines = [
        "# P2-08. Сравнение представлений фрагментов", "",
        f"Корпус `{summary['run_id']}`, исходных фрагментов — {sample['input_fragments']}. "
        f"Общая выборка для обучения — {sample['train']} фрагментов из {sample['train_reviews']} отзывов, "
        f"для теста — {sample['test']} фрагментов из {sample['test_reviews']} отзывов. "
        f"Силуэт посчитан на одной зафиксированной подвыборке из {sample['scoring']} тестовых фрагментов.", "",
        f"Для каждого представления использован K-Means с `k={p['n_clusters']}`, "
        f"`n_init={p['n_init']}`, `max_iter={p['max_iter']}`, seed `{summary['seed']}` и евклидовым расстоянием "
        "на L2-нормированных векторах. Настройки зафиксированы по прогону P1-09. "
        "Кластеры обучены на одной тренировочной части. Устойчивость оценивается по индексу Жаккара "
        "для пар фрагментов, попавших в один кластер при повторе с другим seed.", "",
        f"Для TF-IDF и Word2Vec подготовлены английские леммы со стандартным списком стоп-слов. Отрицания сохранены. "
        f"Word2Vec обучен методом skip-gram с отрицательными примерами, размерность {fits['dimensions']}, "
        f"окно {fits['window']}, эпох {fits['epochs']}. Для Sentence-BERT использованы векторы P1-08 по мягко "
        "очищенным текстам. Словарь TF-IDF и векторы слов обучались только на тренировочных фрагментах.", "",
        f"Фрагментов вне общей выборки — {sample['excluded']}. В журнале указаны пустые векторы и повторы "
        "тестовых фрагментов из тренировки. Совпадающие или близкие по тексту отзывы, обнаруженные правилом "
        "из аудита, включались в одну часть. При наличии P1-12 его отложенные отзывы зарезервированы для теста.", "",
        "## Сводная таблица", "",
        "| Представление | Размерность | Кластеры на тесте | Силуэт | Жаккар | ARI по ручной разметке |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in methods.items():
        lines.append(f"| {NAMES[name]} | {row['features']} | {row['clusters']} | {number(row['silhouette'])} | "
                     f"{number(row['stability']['co_cluster_jaccard'])} | {number(row['gold_ari'])} |")
    lines += ["", "K-Means присваивает кластер каждому фрагменту общей выборки. "
              "В CSV также записаны размеры выборок и доля крупнейшего кластера.", "",
              "![Метрики кластеризации](comparison.png)", "", "## Одни и те же фрагменты в трёх представлениях", "",
              "| Фрагмент | Ручной аспект | TF-IDF | Word2Vec | Sentence-BERT |",
              "| --- | --- | --- | --- | --- |"]
    for row in examples:
        cells = [f"№ {row['methods'][name]['cluster_id']} · " + ", ".join(row["methods"][name]["keywords"][:4])
                 for name in NAMES]
        lines.append(f"| {quote(row['segment_text'])} (`{row['segment_id']}`) | {row['gold_aspect'] or '—'} | "
                     f"{' | '.join(cells)} |")
    lines += ["", "Номера кластеров локальны для каждого метода. В файле примеров есть ближайшие к средним векторам "
              "фрагменты соответствующих кластеров.", "", "## Вывод и ограничения", ""]
    silhouettes = {name: row["silhouette"] for name, row in methods.items() if row["silhouette"] is not None}
    if silhouettes:
        top = max(silhouettes, key=silhouettes.get)
        lines.append(f"- Наибольший силуэт получен у **{NAMES[top]}** ({number(silhouettes[top])}). "
                     "Силуэт характеризует геометрию в пространстве самого представления.")
    reference = {name: row["gold_ari"] for name, row in methods.items() if row["gold_ari"] is not None}
    if reference:
        top = max(reference, key=reference.get)
        lines.append(f"- На общей выборке из {sample['gold']} отложенных фрагментов с одним проверенным аспектом "
                     f"наибольший ARI у **{NAMES[top]}** ({number(reference[top])}). "
                     "Эта выборка покрывает лишь часть возможных тем корпуса.")
    else:
        lines.append("- Для ARI не хватило общих отложенных фрагментов с разными проверенными аспектами.")
    lines += [
        "- Сравнение относится к одному корпусу, фиксированному числу кластеров и одному способу агрегации Word2Vec.",
        "", "[Сводная таблица](comparison.csv) · [Примеры](examples.jsonl) · "
        "[Общая выборка](sample.jsonl) · [Журнал исключений](exclusions.jsonl)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_bytes(directory / "run.log", (
        f"{summary['created_at']} P2-08 {summary['run_id']} train={sample['train']} test={sample['test']} "
        f"gold={sample['gold']} classical_cache_hit={summary['source']['classical_cache_hit']}\n"
    ).encode())
