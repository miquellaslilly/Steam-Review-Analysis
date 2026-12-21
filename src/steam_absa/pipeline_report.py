"""Summarize outputs of the assembled pipeline without fitting another model."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay


LABELS = ("negative", "neutral", "positive")
LABEL_NAMES = ("Отрицательно", "Нейтрально", "Положительно")
COLORS = ("#ae553c", "#84929a", "#327775")


def summarize_predictions(directory: Path, app_id: int | None) -> dict:
    reviews = 0
    rated = 0
    recommended = 0
    mixed = 0
    with (directory / "reviews.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if app_id is None or row["app_id"] == app_id:
                reviews += 1
                rated += row["document_sentiment"] is not None
                recommended += row["recommended"]
                mixed += row["mixed_aspect_sentiment"]

    groups = Counter()
    names = {}
    ratings = defaultdict(Counter)
    sentences = Counter()
    named_segments = 0
    with (directory / "segments.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if app_id is not None and row["app_id"] != app_id:
                continue
            cluster = row["cluster_id"]
            groups[cluster] += 1
            names[cluster] = row["cluster_topic"]
            sentences[row["segment_sentiment"]] += 1
            named_segments += bool(row["aspects"])
            for item in row["aspects"]:
                ratings[item["aspect"]][item["aspect_sentiment"]] += 1
    if not reviews:
        raise ValueError(f"no P1-12 review predictions for App ID {app_id}")
    return {"reviews": reviews, "document_ratings": rated, "recommended": recommended,
            "not_recommended": reviews - recommended, "segments": sum(groups.values()),
            "segments_with_aspects": named_segments, "mixed_reviews": mixed, "sentence_sentiment": dict(sentences),
            "clusters": [{"cluster_id": key, "size": groups[key], "name": names[key]} for key in sorted(groups)],
            "aspect_sentiment": {key: dict(values) for key, values in sorted(ratings.items())}}


def draw_overview(scope: dict, matrix: list[list[int]], top_groups: list[dict], top_aspects: list[str]) -> Figure:
    plot = Figure(figsize=(13, 9.5), layout="constrained")
    FigureCanvasAgg(plot)
    axes = plot.subplots(2, 2)
    votes, groups, aspects, errors = axes.ravel()
    votes.bar(["Рекомендую", "Не рекомендую"], [scope["recommended"], scope["not_recommended"]],
              color=[COLORS[2], COLORS[0]])
    votes.set(title="Рекомендации Steam", ylabel="Отзывы")

    group_labels = ["Шум" if row["cluster_id"] == -1 else str(row["cluster_id"]) for row in top_groups]
    positions = range(len(group_labels))
    groups.bar(positions, [row["size"] for row in top_groups], color="#476c91")
    groups.set_xticks(positions, group_labels)
    groups.set(title="Крупнейшие группы", xlabel="Номер кластера", ylabel="Фразы")

    totals = np.zeros(len(top_aspects), dtype=int)
    for label, name, color in zip(LABELS, LABEL_NAMES, COLORS, strict=True):
        values = [scope["aspect_sentiment"][aspect].get(label, 0) for aspect in top_aspects]
        aspects.barh(top_aspects, values, left=totals, label=name, color=color)
        totals += values
    aspects.set(title="Тональность по аспектам", xlabel="Оценки")
    if top_aspects:
        aspects.legend(loc="lower right")
        aspects.invert_yaxis()

    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=LABELS).plot(ax=errors, cmap="Blues", colorbar=False)
    errors.set(title="Тональность отзыва · тест P1-11", xlabel="Предсказание", ylabel="Ручная метка")
    return plot


def pipeline_report(summary: dict) -> tuple[str, Figure]:
    scope = summary["report_scope"]
    stages = summary["stages"]
    app_id = scope["app_id"]
    title = f"{scope['game'] or 'Steam'} (App ID {app_id})" if app_id is not None else f"корпус {summary['run_id']}"
    doc = summary["document_metrics"]
    fragment = summary["fragment_metrics"]
    top_groups = sorted(scope["clusters"], key=lambda row: (-row["size"], row["cluster_id"]))[:10]
    top_aspects = sorted(scope["aspect_sentiment"], key=lambda name: (-sum(scope["aspect_sentiment"][name].values()), name))[:8]
    lines = [
        f"# Сквозной прогон P1-13 · {title}", "",
        f"В отчёте {scope['reviews']} отзывов и {scope['segments']} фраз. "
        f"Игру рекомендуют {scope['recommended']} авторов, не рекомендуют {scope['not_recommended']}. "
        f"Модель нашла аспекты в {scope['segments_with_aspects']} фразах, "
        f"в {scope['mixed_reviews']} отзывах сохранены положительные и отрицательные аспектные оценки.",
        "", "![Рекомендации, группы, аспектная тональность и матрица ошибок](overview.png)",
        "", "| Группа | Принятое имя | Фразы |", "| ---: | --- | ---: |",
    ]
    for row in top_groups:
        name = (row["name"] or "").replace("|", "\\|")
        lines.append(f"| {row['cluster_id']} | {name} | {row['size']} |")
    lines.extend(["", "| Аспект | Отрицательные | Нейтральные | Положительные |", "| --- | ---: | ---: | ---: |"])
    for name in top_aspects:
        counts = " | ".join(str(scope["aspect_sentiment"][name].get(label, 0)) for label in LABELS)
        lines.append(f"| {name} | {counts} |")
    lines.extend([
        "", f"На отложенной выборке исходного корпуса macro-F1 тональности отзыва {doc['macro_f1']:.3f}, "
        f"macro-F1 фразы {fragment['segment_sentiment']['macro_f1']:.3f}, "
        f"F1 аспекта вместе с тональностью {fragment['aspect_with_sentiment']['f1']:.3f}.",
        "", f"Использованы группы `{stages['P1-09']['run']}` и подтверждённые решения P1-10. "
        f"В P1-03 режим `{stages['P1-03']['mode']}`, в P1-08 режим `{stages['P1-08']['mode']}`. "
        f"Закодировано новых текстов {stages['P1-08']['encoded_texts']}.", "",
    ])
    if app_id is not None:
        lines.append(f"Отчёт по игре использует выводы прогона на корпусе из {summary['corpus_games']} игр.\n")
    return "\n".join(lines), draw_overview(scope, doc["confusion_matrix"], top_groups, top_aspects)
