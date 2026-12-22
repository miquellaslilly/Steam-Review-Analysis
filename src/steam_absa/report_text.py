"""Write the P2-11 narrative, evidence appendix and per-game report."""

from pathlib import Path

from .annotations import review_key
from .artifacts import write_bytes
from .experiment_c_report import quote, rate
from .h2 import MIN_GROUP


FIGURES = (
    ("Рекомендации Steam", "01_recommendations", "recommendations"),
    ("Информативность отзывов", "02_informativeness", "informativeness"),
    ("Число отзывов по аспектам", "03_aspect_reviews", "aspects"),
    ("Тональность по аспектам", "04_aspect_sentiment", "aspects"),
    ("Причины отрицательных оценок", "05_negative_reasons", "reason_phrases"),
    ("Причины положительных оценок", "06_positive_reasons", "reason_phrases"),
    ("Аспектная тональность и рекомендация", "07_aspect_recommendations", "aspect_recommendation"),
    ("Аспекты по игровому времени", "08_playtime_aspects", "playtime_aspects"),
    ("До и после фильтра информативности", "09_filter_comparison", "filter_comparison"),
    ("TF-IDF, Word2Vec и Sentence-BERT", "10_representations", "representations"),
    ("Матрицы ошибок классификаторов", "11_confusion_matrices", "confusion_matrices"),
    ("Детекция редких аспектов", "12_novelty", "novelty_metrics"),
)


def number(value: float | None) -> str:
    return f"{value:.3f}".replace(".", ",") if value is not None else "—"


def evidence_link(row: dict) -> str:
    return f"[`{row['review_id']}`](evidence.md#review-{row['app_id']}-{row['review_id']})"


def applied_section(lines: list[str], data: dict, meta: dict) -> None:
    c, h2 = meta["P2-07"], meta["P2-04"]
    full, base = c["cohorts"]["full"], data["baseline"]
    supported = [row for row in data["strict"] if not row["small_group"] and row["difference_pp"] > 0]
    relevant = sorted(supported, key=lambda row: (-row["difference_pp"], row["aspect"]))
    lines += [
        "## Какие отрицательные аспекты связаны с «не рекомендую»", "",
        f"Из {full['negative_votes']} отзывов с отметкой «не рекомендую» в {full['negative_vote_nonnegative_text']} текст получил "
        f"положительную или нейтральную метку. В {full['hidden_negative_threads']} таких отзывах аспектная модель "
        f"нашла локальный минус, в {full['s2_hidden_negative_threads']} из них выполнялось правило S2. "
        f"В {full['with_negative_reason']} случаях из {full['hidden_negative_threads']} извлечена явная причина "
        "отрицательной оценки аспекта.", "",
        "Для основного сравнения использованы отзывы с положительной или нейтральной меткой целого текста "
        "и минимум двумя выявленными аспектами. В группе A− ровно один аспект имеет отрицательную оценку, "
        "а вне его фрагментов модель не поставила других отрицательных меток. "
        "В фоновой группе у всех аспектов и фрагментов метки без минуса.", "",
        f"Фон — {base['not_recommended']} из {base['reviews']} с отметкой «не рекомендую» "
        f"({rate(base['not_recommended'], base['reviews'])}). Для вывода использованы сравниваемые группы "
        f"численностью от {MIN_GROUP} отзывов.", "",
        "| Единственный отрицательный аспект | «Не рекомендую» | Разница с фоном, п. п. | Цитата и review_id |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in relevant:
        aspect = row["aspect"]
        example = data["examples"].get(aspect)
        evidence = f"{evidence_link(example)} · {quote(example['evidence']).replace('|', '&#124;')}" if example else "—"
        delta = f"{row['difference_pp']:+.1f}".replace(".", ",")
        lines.append(f"| `{aspect}` | {row['not_recommended']}/{row['reviews']} "
                     f"({rate(row['not_recommended'], row['reviews'])}) | {delta} | {evidence} |")
    if not relevant:
        lines.append("| Поддержанных положительных связей нет | — | — | — |")
    lines += [
        "", "Доли описывают статистическую связь в этом корпусе. Даже в строгой группе могут остаться отзывы "
        "с несколькими жалобами, если модель пропустила часть замечаний. Цитаты в таблице показывают найденный "
        "аспект. По ссылкам доступны полные отзывы для проверки остальных оценок.", "",
        "![Отрицательные аспекты и рекомендация Steam](figures/07_aspect_recommendations.png)", "",
        "[Все сравнения, включая малые группы](tables/strict_associations.csv) · "
        "[Состав сравниваемых групп по review_id](tables/strict_members.csv) · "
        "[Все отзывы с найденной отрицательной нитью](tables/negative_threads.jsonl)", "",
        "### Связь с исходным анализом P2-04", "",
        "В P2-04 сравнение одной нити допускало любую тональность целого текста. Остальные упомянутые аспекты "
        "имели положительные или нейтральные оценки. В фон входили и отзывы без выявленных аспектов.", "",
    ]
    original = sorted((row for row in h2["associations"] if not row["sole_small_group"]
                       and row["sole_difference_pp"] > 0), key=lambda row: (-row["sole_difference_pp"], row["aspect"]))
    if original:
        h2_base = original[0]
        lines.append(f"Доля отказов фона P2-04 — "
                     f"{rate(h2_base['no_negative_aspects_negative_votes'], h2_base['no_negative_aspects_total'])}.")
        lines.append("")
        for row in original[:4]:
            a, b = row["sole_with_others_negative_votes"], row["sole_with_others_total"]
            lines.append(f"- `{row['aspect']}` связан с отказом в {a}/{b} отзывах ({rate(a, b)}).")
    lines += ["", "[Четыре ситуации P2-04](tables/h2_situations.csv) · [Сила связи P2-04](tables/h2_associations.csv) · "
              "[Цитаты к связям P2-04](tables/h2_association_quotes.jsonl)", ""]


def quality_section(lines: list[str], meta: dict, error: dict, clusters: list[dict]) -> None:
    info, h1, h3, h4 = (meta[key] for key in ("P2-02", "P2-03", "P2-05", "P2-06"))
    c, representation, novelty = (meta[key] for key in ("P2-07", "P2-08", "P2-09"))
    test = h4["sample"]
    aspect = h4["b_aspects"]
    heldout = c["holdout_check"]
    model = info["test"][info["selected_model"]]
    dbscan_noise = f"{100 * next(row['noise_fraction'] for row in clusters if row['algorithm'] == 'dbscan'):.1f}".replace(".", ",")
    lines += [
        "## Качество, малые группы и ошибки разбора", "",
        "| Проверка | Тест | Macro-F1 | Weighted-F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, n, result in (
        ("Информативность P2-02", info["splits"]["test"]["reviews"], model),
        ("Тональность отзыва P2-06", test["common_reviews"], h4["a_document_metrics"]),
        ("Тональность фразы A", test["common_fragments"], h4["local_comparison"]["A"]),
        ("Тональность фразы B", test["common_fragments"], h4["local_comparison"]["B"]),
    ):
        lines.append(f"| {name} | {n} | {number(result['macro_f1'])} | {number(result['weighted_f1'])} |")
    arms, h1_test = h1["arms"], h1["aspect_test"]
    full, filtered = arms["full"], arms["filtered"]
    lines += [
        "",
        f"- **Информативность и H1.** Доля отзывов с найденным аспектом выросла с "
        f"{rate(full['reviews_with_aspect'], full['reviews'])} до {rate(filtered['reviews_with_aspect'], filtered['reviews'])}. "
        f"На общем тесте из {h1_test['reviews']} отзывов F1 аспектов составил "
        f"{number(h1_test['full']['f1'])} до отбора и {number(h1_test['filtered']['f1'])} после. "
        f"Число отзывов с выделенной причиной изменилось с {full['reviews_with_aspect_reason']} "
        f"до {filtered['reviews_with_aspect_reason']}. Для причин в этих прогонах измерено покрытие извлечения.",
        f"- **H3.** Использовано время `{h3['time_field']}`. У {h3['unknown_playtime']} отзывов время отсутствовало "
        "или не прошло проверку. Эта группа сохранена отдельно. Игровое время описывает опыт игроков.",
        f"- **H4 и C.** У модели B recall отрицательной тональности фразы равен "
        f"{number(h4['local_comparison']['B']['per_class']['negative']['recall'])}. F1 поиска аспекта вместе с тональностью "
        f"равен {number(aspect['detection_with_sentiment']['f1'])}. Эксперимент C выделил отрицательный аспект "
        f"в {heldout['with_predicted_negative_aspect']} из {heldout['confirmed_disagreements']} расхождений "
        "из ручной отложенной выборки. [Проверить эти отзывы](tables/heldout_disagreements.jsonl).",
        f"- **Векторизация.** ARI на {representation['sample']['gold']} однозначно размеченных фрагментах у "
        f"TF-IDF {number(representation['methods']['tfidf']['gold_ari'])}, "
        f"у Word2Vec {number(representation['methods']['word2vec']['gold_ari'])}, "
        f"у Sentence-BERT {number(representation['methods']['sentence_bert']['gold_ari'])}. "
        f"В P1-09 доля фрагментов без группы у DBSCAN составила {dbscan_noise}%. "
        "Silhouette P1-09 для DBSCAN учитывает фрагменты с назначенной группой.",
        f"- **Редкие аспекты.** На тесте из {novelty['splits']['test']['rare']} редких фрагментов "
        f"F1 One-Class SVM равен {number(novelty['methods']['one_class_svm']['test']['f1'])}, "
        f"F1 Isolation Forest равен {number(novelty['methods']['isolation_forest']['test']['f1'])}. "
        "Частые ложные срабатывания и малая выборка ограничивают выводы.",
    ]
    if "P2-10" in meta:
        early = meta["P2-10"]["cohorts"]["earlier"]["full"]
        later = meta["P2-10"]["cohorts"]["later"]["full"]
        lines.append(f"- **Проверка по времени.** Отрицательный аспект при расхождении найден в "
                     f"{early['hidden_negative_threads']}/{early['negative_vote_nonnegative_text']} ранних "
                     f"и {later['hidden_negative_threads']}/{later['negative_vote_nonnegative_text']} поздних отзывах. "
                     "Срезы получены внутри исходного снимка. [Таблица](tables/temporal_comparison.csv) · "
                     "[График](figures/temporal_comparison.png).")
    lines += ["", f"Таблицы связей помечают группы меньше {MIN_GROUP} отзывов. "
              "Разница долей по таким группам приведена для проверки и имеет высокую неопределённость. "
              "Интервалы неопределённости для наблюдаемых связей не рассчитаны.", ""]
    audit = error["audit"]
    if audit:
        state = ("Проверка человеком завершена." if audit["human_review_complete"]
                 else "Замечания взяты из принятого черновика P2-04. Независимая проверка человеком не завершена."
                 if audit["review_source"] == "accepted_draft" else "Независимая проверка человеком пока неполная.")
        lines += [f"**Проверка разбора P2-04.** В {sum(audit['checked'].values())} записях проверки отмечено "
                  f"{audit['findings']['aspect_mismatches']} ошибок назначения аспекта и "
                  f"{audit['findings']['quote_mismatches']} несовпадений цитаты. {state}", ""]
        for row in error["h2"][:3]:
            lines.append(f"- Отзыв {evidence_link(row)}, `{row['segment_id']}`. {row['notes']}")
    else:
        lines.append("Для использованного прогона P2-04 отсутствует импорт результатов проверки.")
    lines += ["", "[Разбор примеров с исходными текстами](evidence.md) · "
              "[Все ошибки P2-04](tables/h2_errors.jsonl) · "
              "[Ошибки тональности фрагментов P2-06](tables/fragment_errors.jsonl)", ""]


def write_evidence(directory: Path, reviews: list[dict], examples: dict, errors: dict) -> None:
    cases: dict[tuple[int, str], list[str]] = {}
    for aspect, row in sorted(examples.items()):
        cases.setdefault(review_key(row), []).append(
            f"- Одна отрицательная сторона, `{aspect}`, фрагмент `{row['segment_id']}`. {quote(row['evidence'])}"
        )
    for row in errors["h2"]:
        cases.setdefault(review_key(row), []).append(
            f"- Замечание P2-04, `{row['segment_id']}`, аспект `{row['aspect']}`. "
            f"{quote(row['evidence'])}. {row['notes']}"
        )
    for name in ("negative", "neutral", "positive"):
        row = next((item for item in errors["fragments"] if item["gold_sentiment"] == name), None)
        if row:
            cases.setdefault(review_key(row), []).append(
                f"- Ошибка P2-06, `{row['segment_id']}`. Эталон `{name}`, "
                f"предсказание `{row['predicted_sentiment']}`. {quote(row['evidence'])}"
            )
    lookup = {review_key(row): row for row in reviews}
    lines = ["# Отзывы и ошибки разбора", "", "[Вернуться в отчёт](report.md)", ""]
    for (app, ident), notes in sorted(cases.items()):
        row = lookup[app, ident]
        vote = {True: "рекомендую", False: "не рекомендую", None: "нет отметки"}[row["recommended"]]
        lines += [f'<a id="review-{app}-{ident}"></a>', "",
                  f"## Отзыв {ident} · игра {app}", "",
                  f"Steam — «{vote}». Метка тональности текста — `{row['document_sentiment']}`.", "",
                  *notes, "", "**Исходный отзыв**", "", quote(row["review_text"]), ""]
    write_bytes(directory / "evidence.md", "\n".join(lines).encode())


def write_report(directory: Path, summary: dict, data: dict, meta: dict, errors: dict,
                 reviews: list[dict], clusters: list[dict]) -> None:
    count = f"{len(reviews):,}".replace(",", " ")
    lines = [
        "# P2-11. Аспектный анализ отзывов о платформерах", "",
        f"В корпусе `{summary['run_id']}` **{count} отзывов по {summary['games']} играм**. "
        "Отчёт собран из сохранённых экспериментов. Рекомендация Steam, тональность текста и тональность аспекта "
        "учитываются отдельно.", "",
    ]
    applied_section(lines, data, meta)
    quality_section(lines, meta, errors, clusters)
    lines += [
        "## Графики и таблицы §8 ТЗ", "",
        "| № | Показатель | График | Таблица |", "| ---: | --- | --- | --- |",
    ]
    for i, (name, image, table) in enumerate(FIGURES, start=1):
        lines.append(f"| {i} | {name} | [PNG](figures/{image}.png) | [CSV](tables/{table}.csv) |")
    lines += [
        "", "[K-Means и DBSCAN](figures/10b_kmeans_dbscan.png) · [Метрики кластеризации P1-09](tables/clustering.csv) · "
        "[Аспекты с выраженными причинами](tables/reason_topics.csv) · [Дословные причины с review_id](tables/reason_evidence.jsonl)", "",
        "Графики причин используют результаты автоматического извлечения. Совпадающие формулировки объединены "
        "по регистру и пробелам с нормализацией Unicode. При равной частоте примеры упорядочены по алфавиту. "
        "Доля отзывов по аспектам учитывает один отзыв один раз на аспект. У отзыва могут быть разные оценки одного аспекта.", "",
        "## Проверка результатов", "",
        "В приложении есть дословные цитаты, исходные тексты и идентификаторы фрагментов. "
        "Полный указатель связывает `review_id` с текстом, метками, аспектами и игровым временем.", "",
        "[Приложение с отзывами](evidence.md) · [Указатель исходных отзывов](tables/review_index.jsonl) · "
        "[Отчёт по одной игре](game.md) · [Манифест входных прогонов и файлов](summary.json)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())
    write_evidence(directory, reviews, data["examples"], errors)
    game = data["game"]
    name = summary["report_game_title"] or f"App ID {data['game_id']}"
    positive = game["recommendations"][0]["reviews"]
    negative = game["recommendations"][1]["reviews"]
    lines = [f"# {name} · {data['game_id']}", "", f"Отзывов в корпусе — {data['game_reviews']}. "
             f"«Рекомендую» — {positive}, «не рекомендую» — {negative}.", "",
             "![Отзывы по аспектам](figures/game_aspects.png)", "",
             "[Рекомендации](tables/game_recommendations.csv) · [Информативность](tables/game_informativeness.csv) · "
             "[Аспекты и тональность](tables/game_aspects.csv) · [Аспекты и рекомендация](tables/game_aspect_recommendation.csv) · "
             "[Список review_id игры](tables/game_review_ids.csv) · [Тексты по review_id](tables/review_index.jsonl)", "",
             "[Общий отчёт](report.md)", ""]
    write_bytes(directory / "game.md", "\n".join(lines).encode())
