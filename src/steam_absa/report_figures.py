"""Render section 8 charts from published counts and test matrices."""

from pathlib import Path
from textwrap import shorten

import numpy as np
from matplotlib.figure import Figure

from .h2 import save_csv
from .report_tables import TONES


COLORS = ("#a34d3d", "#8a8e95", "#347464")
TONE_NAMES = ("Отрицательная", "Нейтральная", "Положительная")


def bars(axis, labels: list[str], values: list[float], *, color: str = "#416780",
         annotations: list[str] | None = None) -> None:
    if not values:
        axis.text(0.5, 0.5, "Нет записей", ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        return
    artists = axis.barh(labels, values, color=color)
    axis.bar_label(artists, annotations, padding=4, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, max(1, max(values)) * 1.24)


def one_chart(path: Path, labels: list[str], values: list[int], xlabel: str) -> None:
    fig = Figure(figsize=(8, max(2.8, 0.32 * len(labels) + 1.4)), layout="constrained")
    axis = fig.subplots()
    bars(axis, labels, values)
    axis.set_xlabel(xlabel)
    fig.savefig(path, dpi=155)


def aspect_sentiment_chart(path: Path, rows: list[dict]) -> None:
    fig = Figure(figsize=(8.5, max(4.0, 0.34 * len(rows) + 1.2)), layout="constrained")
    axis = fig.subplots()
    x = np.arange(len(rows))
    for offset, (tone, label, color) in enumerate(zip(TONES, TONE_NAMES, COLORS, strict=True)):
        axis.barh(x + (offset - 1) * 0.24, [row[f"reviews_{tone}"] for row in rows], height=0.23,
                  label=label, color=color)
    axis.set(yticks=x, yticklabels=[r["aspect"] for r in rows], xlabel="Отзывы с данной оценкой аспекта")
    axis.invert_yaxis()
    axis.legend(frameon=False)
    fig.savefig(path, dpi=155)


def reasons_chart(path: Path, topics: list[dict], phrases: list[dict], sentiment: str) -> None:
    fig = Figure(figsize=(12, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    by_topic = [row for row in topics if row["sentiment"] == sentiment][:8]
    top_phrases = [row for row in phrases if row["sentiment"] == sentiment][:7]
    bars(left, [row["aspect"] for row in by_topic], [row["reviews"] for row in by_topic])
    bars(right, [shorten(row["reason"], width=37, placeholder="…") for row in top_phrases],
         [row["reviews"] for row in top_phrases], color="#5c786f")
    left.set(title="Аспекты с выраженной причиной", xlabel="Отзывы")
    right.set(title="Дословные причины по частоте", xlabel="Отзывы")
    fig.savefig(path, dpi=155)


def recommendation_chart(path: Path, rows: list[dict], strict: list[dict], baseline: dict) -> None:
    fig = Figure(figsize=(11.5, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    known = {(r["aspect"], r["recommendation"]): r for r in rows if r["aspect_sentiment"] == "negative"}
    top = sorted({r["aspect"] for r in rows},
                 key=lambda a: (-known[a, "not_recommended"]["reviews"], a))[:10]
    labels = np.arange(len(top))
    for offset, (vote, name, color) in enumerate((
        ("not_recommended", "Не рекомендую", COLORS[0]), ("recommended", "Рекомендую", COLORS[2]),
    )):
        left.barh(labels + (offset - 0.5) * 0.32,
                  [100 * (known[a, vote]["share_of_recommendation"] or 0) for a in top], height=0.30,
                  color=color, label=name)
    left.set(yticks=labels, yticklabels=top, xlabel="Отрицательный аспект внутри группы, %",
             title="Оценка аспекта и рекомендация")
    left.invert_yaxis()
    left.legend(frameon=False)
    supported = sorted((row for row in strict if not row["small_group"]),
                       key=lambda row: (-row["rate"], row["aspect"]))
    if supported and baseline["rate"] is not None:
        bars(right, [row["aspect"] for row in supported], [100 * row["rate"] for row in supported],
             annotations=[f"{row['not_recommended']}/{row['reviews']}" for row in supported])
        right.axvline(100 * baseline["rate"], color="#555555", linestyle="--", label="Фон без минуса")
        right.legend(frameon=False)
    else:
        bars(right, [], [])
    right.set(xlabel="Доля «не рекомендую», %", title="Один отрицательный аспект")
    fig.savefig(path, dpi=155)


def playtime_chart(path: Path, aspects: list[dict], groups: list[dict], top_aspects: list[str]) -> None:
    if not top_aspects:
        one_chart(path, [], [], "Отзывы")
        return
    order = [row["group"] for row in groups if row["reviews"]]
    known = {(row["aspect"], row["group"]): float(row["share"] or 0) for row in aspects}
    array = np.array([[100 * known.get((name, group), 0) for group in order] for name in top_aspects])
    fig = Figure(figsize=(10.2, 5.3), layout="constrained")
    axis = fig.subplots()
    matrix = axis.imshow(array, cmap="Blues", vmin=0, aspect="auto")
    axis.set(xticks=range(len(order)), xticklabels=order, yticks=range(len(top_aspects)), yticklabels=top_aspects,
             xlabel="Игровое время на момент отзыва, часы")
    for y, row in enumerate(array):
        for x, value in enumerate(row):
            axis.text(x, y, f"{value:.1f}".replace(".", ","), ha="center", va="center",
                      color="white" if value > array.max() * 0.58 else "#1c2a36", fontsize=9)
    fig.colorbar(matrix, ax=axis, label="% отзывов группы")
    fig.savefig(path, dpi=155)


def confusion_charts(path: Path, table_path: Path, h4: dict, info: dict) -> None:
    cases = (
        ("P2-06 · целый отзыв", "document", h4["labels"], h4["a_document_metrics"]),
        ("P2-06 · фрагменты A", "fragment_a", h4["labels"], h4["local_comparison"]["A"]),
        ("P2-06 · фрагменты B", "fragment_b", h4["labels"], h4["local_comparison"]["B"]),
        ("P2-02 · информативность", "informativeness", info["labels"], info["test"][info["selected_model"]]),
    )
    fig = Figure(figsize=(8.7, 7.8), layout="constrained")
    table = []
    for axis, (title, key, labels, metrics) in zip(fig.subplots(2, 2).flat, cases, strict=True):
        matrix = np.asarray(metrics["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0)
        axis.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
                 title=title, xlabel="Предсказание", ylabel="Разметка")
        for i, actual in enumerate(labels):
            for j, predicted in enumerate(labels):
                n = int(matrix[i, j])
                axis.text(j, i, str(n), ha="center", va="center",
                          color="white" if n > matrix.max() * 0.55 else "#1c2a36")
                table.append({"classifier": key, "gold": actual, "prediction": predicted, "count": n})
    fig.savefig(path, dpi=155)
    save_csv(table_path, table)


def cluster_chart(path: Path, metrics: list[dict]) -> None:
    fig = Figure(figsize=(8.5, 3.2), layout="constrained")
    for axis, (field, label) in zip(fig.subplots(1, 2), (
        ("silhouette", "Silhouette на назначенных фрагментах"),
        ("noise_fraction", "Без кластера, %"),
    ), strict=True):
        available = [row for row in metrics if row[field] is not None]
        multiplier = 100 if field == "noise_fraction" else 1
        values = [row[field] * multiplier for row in available]
        labels = [row["algorithm"] for row in available]
        if values and min(values) < 0:
            axis.barh(labels, values, color="#416780")
            axis.axvline(0, color="#777777")
        else:
            bars(axis, labels, values, annotations=[f"{x:.3f}" for x in values])
        axis.set_xlabel(label)
    fig.savefig(path, dpi=155)


def draw_figures(figures: Path, tables: Path, data: dict, playtime: list[dict], h3: dict, h4: dict,
                 info: dict, cluster_metrics: list[dict]) -> None:
    rows = data["recommendations"]
    one_chart(figures / "01_recommendations.png", ["Рекомендую", "Не рекомендую", "Нет отметки"],
              [r["reviews"] for r in rows], "Отзывы")
    rows = data["informativeness"]
    labels = {"low": "Низкая", "medium": "Средняя", "high": "Высокая"}
    one_chart(figures / "02_informativeness.png", [labels.get(r["class"], r["class"]) for r in rows],
              [r["reviews"] for r in rows], "Отзывы")
    rows = data["aspects"]
    one_chart(figures / "03_aspect_reviews.png", [r["aspect"] for r in rows], [r["reviews"] for r in rows], "Отзывы")
    aspect_sentiment_chart(figures / "04_aspect_sentiment.png", rows)
    for tone, filename in (("negative", "05_negative_reasons.png"), ("positive", "06_positive_reasons.png")):
        reasons_chart(figures / filename, data["reason_topics"], data["reason_phrases"], tone)
    recommendation_chart(figures / "07_aspect_recommendations.png", data["aspect_recommendation"],
                         data["strict"], data["baseline"])
    playtime_chart(figures / "08_playtime_aspects.png", playtime, h3["groups"], [r["aspect"] for r in rows[:8]])
    confusion_charts(figures / "11_confusion_matrices.png", tables / "confusion_matrices.csv", h4, info)
    cluster_chart(figures / "10b_kmeans_dbscan.png", cluster_metrics)
    game = data["game"]["aspects"]
    one_chart(figures / "game_aspects.png", [r["aspect"] for r in game], [r["reviews"] for r in game], "Отзывы")
