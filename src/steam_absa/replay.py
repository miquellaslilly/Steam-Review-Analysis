"""Reproduce the second-part experiments from the frozen P2-11 inputs."""

import json
import logging
import platform
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_info

from .artifacts import file_hash, json_bytes, publish_directory, read_checked, write_bytes, write_jsonl
from .collect import validate_id
from .config import ExperimentConfig, load_clustering, load_informativeness
from .experiment_c import published_stage, run_experiment_c
from .final_report import build_final_report
from .h1 import compare_informativeness
from .h2 import compare_recommendations, save_csv
from .h2_review import import_judgments, render_review_report
from .h4 import compare_sentiment
from .informativeness import train_informativeness
from .novelty import evaluate_novelty
from .playtime import analyze_playtime
from .replay_comparison import TOLERANCE, compare_outputs
from .replay_splits import check_splits
from .representations import compare_representations
from .temporal import repeat_analysis


LOGGER = logging.getLogger(__name__)


def verified(path: Path, expected: str) -> Path:
    if file_hash(path) != expected:
        raise ValueError(f"saved artifact differs from the reference: {path}")
    return path


def read_reference(config: ExperimentConfig, run_id: str, report_run: str) -> dict:
    final = published_stage(config, "P2-11", run_id, report_run)
    references = {}
    for number in range(2, 11):
        stage = f"P2-{number:02}"
        entry = final[1]["sources"][stage]
        path, meta = published_stage(config, stage, run_id, entry["run"])
        verified(path / "summary.json", entry["summary_sha256"])
        if meta["seed"] != final[1]["seed"]:
            raise ValueError(f"{stage} and P2-11 record different seeds")
        references[stage] = path, meta
    references["P2-11"] = final
    return references


def frozen_inputs(config: ExperimentConfig, run_id: str, references: dict, workbook: Path | None) -> dict:
    h4 = references["P2-06"][1]["source"]
    c = references["P2-07"][1]["source"]
    rep = references["P2-08"][1]["source"]
    document_dir = config.results_dir / "sentiment" / run_id / validate_id(h4["p1_11_run"])
    prediction_dir = config.results_dir / "predictions" / run_id / validate_id(h4["p1_12_run"])
    p1_12 = json.loads(verified(prediction_dir / "summary.json",
                              references["P2-03"][1]["source"]["p1_12_summary_sha256"]).read_bytes())
    p1_11 = json.loads((document_dir / "summary.json").read_bytes())
    model = h4["p1_11_model"]
    verified(document_dir / p1_11["models"][model]["artifact"], h4["p1_11_model_sha256"])
    for name, digest in h4["p1_12_models_sha256"].items():
        verified(prediction_dir / name, digest)
    sources = {
        "reviews_sha256": verified(config.data_dir / "processed" / run_id / "reviews.jsonl", h4["processed_reviews_sha256"]),
        "segments_sha256": verified(config.data_dir / "processed" / run_id / "segments.jsonl", rep["segments_sha256"]),
        "sentence_bert_vectors": verified(
            config.data_dir / "embeddings" / "runs" / run_id / rep["p1_08_cache_key"][:16] / "segments.npy",
            rep["p1_08_vectors_sha256"],
        ),
        "document_split": verified(document_dir / "splits.jsonl", h4["p1_11_splits_sha256"]),
        "fragment_split": verified(prediction_dir / "evaluation_segments.jsonl", h4["p1_12_evaluation_segments_sha256"]),
        "annotations": verified(workbook or Path(p1_12["source"]["annotations"]), p1_12["source"]["annotations_sha256"]),
        "review_reasons": verified(config.results_dir / "reasons" / run_id / validate_id(c["p1_15_run"]) / "reviews.jsonl",
                                   c["p1_15_reviews_sha256"]),
    }
    clusters = {}
    for algorithm, entry in references["P2-11"][1]["cluster_sources"].items():
        path = config.results_dir / "cluster" / run_id / algorithm / validate_id(entry["run"]) / "summary.json"
        verified(path, entry["summary_sha256"])
        clusters[algorithm] = json.loads(path.read_bytes())
    info = references["P2-02"][1]["source"]
    sources["informativeness_labels"] = verified(
        config.data_dir / "annotations" / run_id / "p2-01" / validate_id(info["p2_01_run"]) / "review_labels.jsonl",
        info["review_labels_sha256"],
    )
    return {"document_dir": document_dir, "prediction_dir": prediction_dir, "paths": sources,
            "clusters": clusters, "p1_12": p1_12, "p1_11": p1_11}


def replay_settings(config: ExperimentConfig, references: dict, frozen: dict) -> ExperimentConfig:
    rep = references["P2-08"][1]
    novelty = references["P2-09"][1]
    clustering = load_clustering(frozen["clusters"]["kmeans"]["settings"])
    if rep["clustering_cpu_threads"] != novelty["settings"]["cpu_threads"]:
        raise ValueError("the reference P2-08 and P2-09 use different CPU thread counts")
    return replace(
        config, seed=references["P2-11"][1]["seed"], embedding_model=rep["source"]["sentence_bert_model"],
        embedding_model_revision=rep["source"]["sentence_bert_revision"],
        clustering=replace(clustering, cpu_threads=rep["clustering_cpu_threads"]),
        informativeness=load_informativeness(references["P2-02"][1]["settings"]),
        playtime_boundaries_hours=tuple(references["P2-05"][1]["boundaries_hours"]),
        novelty_min_known_support=novelty["min_known_train_support"],
    )


def replay_audit(before: tuple[Path, dict], after: tuple[Path, dict], reference: dict) -> None:
    previous, _ = before
    audit = reference["audit_source"]
    if audit is None:
        return
    for branch in ("human-review", "review"):
        manifest = previous / branch / validate_id(audit["run"]) / "summary.json"
        if manifest.is_file():
            break
    else:
        raise ValueError("the P2-11 reference audit is missing")
    old = json.loads(verified(manifest, audit["summary_sha256"]).read_bytes())
    source = manifest.parent
    new_path, new = after
    sample_hash = new["artifacts_sha256"]["review_sample.jsonl"]
    if sample_hash != old["sample_sha256"]:
        raise ValueError("the H2 audit cannot be reused because the review sample changed")
    saved = read_checked(source / "judgments.jsonl", old["artifacts_sha256"]["judgments.jsonl"])
    sample = read_checked(new_path / "review_sample.jsonl", sample_hash)
    imported = import_judgments(sample, iter(saved))
    errors = read_checked(source / "errors.jsonl", old["artifacts_sha256"]["errors.jsonl"])
    if imported != saved or [row for row in imported if row["parse_error"]] != errors:
        raise ValueError("the stored H2 audit judgments or errors changed")
    now = datetime.now(UTC)
    with publish_directory(new_path / branch / now.strftime("%Y%m%dT%H%M%S%fZ")) as directory:
        write_jsonl(directory / "judgments.jsonl", saved)
        write_jsonl(directory / "errors.jsonl", errors)
        report_hash = new["artifacts_sha256"]["report.md"]
        report = verified(new_path / "report.md", report_hash).read_text()
        updated = {**old, "created_at": now.isoformat(), "h2_run": new_path.name,
                   "replayed_judgments_from": audit["run"], "report_before_review_sha256": report_hash}
        write_bytes(directory / "report.md", render_review_report(report, updated, errors).encode())
        updated["artifacts_sha256"] = {item.name: file_hash(item) for item in sorted(directory.iterdir())}
        write_bytes(directory / "summary.json", json_bytes(updated))


def execute_replay(config: ExperimentConfig, run_id: str, references: dict, frozen: dict) -> dict:
    replay = {}

    def run(stage: str, function: Callable, **params):
        LOGGER.info("P2-12 running %s", stage)
        replay[stage] = function(config, run_id=run_id, **params)
        return replay[stage][0].name

    sheet = frozen["paths"]["annotations"]
    scope = references["P2-07"][1]["app_id"]
    info = references["P2-02"][1]["source"]
    c = references["P2-07"][1]["source"]
    rep = references["P2-08"][1]["source"]
    report = references["P2-11"][1]
    prediction_run = frozen["prediction_dir"].name
    informativeness = run("P2-02", train_informativeness, annotation_run=info["p2_01_run"], app_id=scope)
    run("P2-03", compare_informativeness, target_run=c["p1_lineage"]["p1_14_run"],
        informativeness_run=informativeness, workbook=sheet, app_id=scope)
    h2 = run("P2-04", compare_recommendations, reason_run=c["p1_15_run"], app_id=scope)
    replay_audit(references["P2-04"], replay["P2-04"], report)
    time = run("P2-05", analyze_playtime, reason_run=c["p1_15_run"], informativeness_run=informativeness, app_id=scope)
    h4 = run("P2-06", compare_sentiment, prediction_run=prediction_run, workbook=sheet, app_id=scope)
    experiment_c = run("P2-07", run_experiment_c, h2_run=h2, playtime_run=time,
                       h4_run=h4, informativeness_run=informativeness, app_id=scope)
    run("P2-08", compare_representations, cluster_run=rep["p1_09_run"], prediction_run=prediction_run,
        workbook=sheet, app_id=scope)
    run("P2-09", evaluate_novelty, prediction_run=prediction_run, workbook=sheet, app_id=scope)
    run("P2-10", repeat_analysis, experiment_c_run=experiment_c, app_id=scope)
    run("P2-11", build_final_report, experiment_c_run=experiment_c, app_id=report["report_app_id"],
        dbscan_run=report["cluster_sources"]["dbscan"]["run"])
    return replay


def representation_history(parent: Path, reference: dict, current: dict) -> list[dict]:
    records = []
    for path in sorted(parent.glob("*/summary.json")):
        prior = json.loads(path.read_bytes())
        if prior.get("stage") != "P2-12" or prior.get("reference_report_run") != reference["reference_report_run"]:
            continue
        entry = prior["experiments"]["P2-08"]
        replay_file = path.parent / entry["path"] / "summary.json"
        previous = json.loads(verified(replay_file, entry["summary_sha256"]).read_bytes())
        same = ("seed", "kmeans", "clustering_cpu_threads", "sample", "versions")
        input_keys = ("p1_08_vectors_sha256", "classical_cache_key")
        if (all(previous[key] == current[key] for key in same)
                and all(previous["source"][key] == current["source"][key] for key in input_keys)):
            metrics = previous["methods"]["sentence_bert"]
            records.append({"run": path.parent.name, "ari": metrics["gold_ari"], "silhouette": metrics["silhouette"]})
    return records


def write_report(directory: Path, summary: dict, audits: list[dict], replay: dict) -> None:
    lines = [
        "# P2-12. Повторный прогон", "",
        f"Корпус `{summary['run_id']}`, seed **{summary['seed']}**, исходный отчёт P2-11 "
        f"`{summary['reference_report_run']}`. Повторены расчёты P2-02…P2-11 на сохранённых данных. "
        "Для A, B и C использованы зафиксированные модели, предсказания, имена аспектов и причины из части 1. "
        "Кэш эмбеддингов Sentence-BERT прочитан с диска.", "",
        "## Сравнение с исходными прогонами", "",
        "| Шаг | Проверено полей | Различий в полях | Различий в выгрузках | Различий на графиках | Повторный прогон |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for stage, stats in summary["comparison"].items():
        link = replay[stage][0].relative_to(directory) / "report.md"
        lines.append(f"| {stage} | {stats['metric_fields']} | {stats['different_metrics']} | {stats['different_data']} | "
                     f"{stats['different_figures']} | [Отчёт]({link}) |")
    lines += [
        "", "Сравнивались численные результаты, зафиксированные настройки, распределения и выгрузки. "
        "Для вещественных чисел допустимое различие — 10⁻¹⁰. Смена даты прогона и путей публикации "
        "отражается в новых манифестах.", "",
    ]
    rep = summary["sentence_bert_comparison"]
    if summary["comparison"]["P2-08"]["different_metrics"]:
        ari = rep["gold_ari"]
        silhouette = rep["silhouette"]
        lines += [
            f"В P2-08 изменились результаты K-Means на Sentence-BERT. ARI изменился "
            f"с {ari['reference']:.6f} до {ari['replay']:.6f}, silhouette — "
            f"с {silhouette['reference']:.6f} до {silhouette['replay']:.6f}. "
            f"Seed, число потоков, состав выборки и входные артефакты сверены в манифесте. "
            "Результаты повторного запуска сохранены для сравнения.", "",
        ]
    if summary["version_differences"] or summary["changed_vector_inputs"]:
        lines += ["В манифесте отмечены различия версий или входов повторного прогона.", ""]
    history = summary["sentence_bert_history"]
    if history:
        lines += ["### Повторяемость P2-08", "",
                  "При одинаковых сохранённых входах, настройках и версиях библиотек сравнивались "
                  "результаты нескольких повторов K-Means на Sentence-BERT.", "",
                  "| Повтор | ARI | Silhouette |", "| --- | ---: | ---: |"]
        for item in history:
            lines.append(f"| [`{item['run']}`](../{item['run']}/report.md) | {item['ari']:.6f} | {item['silhouette']:.6f} |")
        current_ari, current_silhouette = rep["gold_ari"]["replay"], rep["silhouette"]["replay"]
        lines.append(f"| Текущий | {current_ari:.6f} | {current_silhouette:.6f} |")
        lines.append("")
    lines += [
        "## Пересечения по review_id", "",
        "| Разбиение | Обучение | Валидация | Тест | Обучение ∩ тест | Валидация ∩ тест |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in audits:
        lines.append(f"| {item['experiment']} | {item['train']} | {item['validation']} | {item['test']} | "
                     f"{item['train_test_id_overlap']} | {item['validation_test_id_overlap']} |")
    for key, passed in summary["split_checks"].items():
        if not passed:
            lines.append(f"\nПроверка `{key}` обнаружила расхождение.")
    lines += [
        "", "Проверка по совпадающим нормализованным текстам отзывов и фрагментов, а также проверки состава "
        "тестов A–C, H1, редких аспектов и временного среза сохранены отдельно. Описательные расчёты "
        "по полному корпусу используют все подходящие отзывы, как в исходных прогонах.", "",
        "[Проверка разбиений](split_audit.csv) · [Записи пересечений](split_overlaps.jsonl) · "
        "[Сравнение метрик](metrics_comparison.csv) · [Сравнение файлов](artifact_comparison.csv)", "",
        "## Слабые результаты и ограничения", "",
        f"F1 поиска аспекта вместе с тональностью в P2-06 — "
        f"{replay['P2-06'][1]['b_aspects']['detection_with_sentiment']['f1']:.3f}. "
        f"В P2-07 отрицательный аспект найден в "
        f"{replay['P2-07'][1]['holdout_check']['with_predicted_negative_aspect']} из "
        f"{replay['P2-07'][1]['holdout_check']['confirmed_disagreements']} расхождений "
        "в отложенной ручной выборке. "
        "Малые группы, ошибки разбора и происхождение замечаний P2-04 приведены в повторном сводном отчёте.", "",
        f"[Сводный отчёт]({replay['P2-11'][0].relative_to(directory) / 'report.md'}) · "
        "[Настройки](config.json) · [Манифест](summary.json)", "",
    ]
    write_bytes(directory / "report.md", "\n".join(lines).encode())


def reproduce(config: ExperimentConfig, *, run_id: str, report_run: str,
              workbook: Path | None = None) -> tuple[Path, dict]:
    run_id = validate_id(run_id)
    references = read_reference(config, run_id, report_run)
    frozen = frozen_inputs(config, run_id, references, workbook)
    original_hashes = {key: file_hash(path) for key, path in frozen["paths"].items()}
    config_fixed = replay_settings(config, references, frozen)
    now = datetime.now(UTC)
    directory = config.part2_results_dir / "p2-12" / run_id / now.strftime("%Y%m%dT%H%M%S%fZ")
    with publish_directory(directory) as pending:
        actual = replace(config_fixed, part2_results_dir=pending / "experiments")
        replay = execute_replay(actual, run_id, references, frozen)
        compare, differences = compare_outputs(pending, references, replay)
        audits, overlap, checks = check_splits(actual, run_id, replay, frozen)
        for key, hash_value in original_hashes.items():
            verified(frozen["paths"][key], hash_value)
        old_rep, new_rep = references["P2-08"][1], replay["P2-08"][1]
        vector_inputs = ("segments_sha256", "p1_08_cache_key", "p1_08_vectors_sha256", "classical_cache_key",
                         "p1_09_summary_sha256", "gold", "sentence_bert_revision")
        input_changes = [name for name in vector_inputs if old_rep["source"][name] != new_rep["source"][name]]
        version_changes = [stage for stage, (_, result) in replay.items()
                           if references[stage][1]["versions"] != result["versions"]]
        status = "complete"
        if overlap or not all(checks.values()):
            status = "split_conflict"
        elif differences or version_changes or input_changes or any(row["different_data"] for row in compare.values()):
            status = "complete_with_differences"
        summary = {
            "stage": "P2-12", "status": status,
            "run_id": run_id, "created_at": now.isoformat(), "seed": actual.seed, "reference_report_run": report_run,
            "input_sha256": original_hashes, "comparison": compare, "split_checks": checks,
            "split_overlaps": len(overlap), "float_absolute_tolerance": TOLERANCE,
            "version_differences": version_changes, "changed_vector_inputs": input_changes,
            "sentence_bert_comparison": {
                name: {"reference": old_rep["methods"]["sentence_bert"][name],
                       "replay": new_rep["methods"]["sentence_bert"][name]}
                for name in ("gold_ari", "silhouette", "largest_cluster_size")
            },
            "machine": {"system": platform.system(), "architecture": platform.machine()},
            "thread_libraries": [{key: value for key, value in item.items() if key != "filepath"}
                                 for item in threadpool_info()],
            "model_sources": {"p1_11": frozen["document_dir"].name, "p1_12": frozen["prediction_dir"].name,
                              "p1_11_selected_model": replay["P2-06"][1]["source"]["p1_11_model"],
                              "p1_11_sha256": replay["P2-06"][1]["source"]["p1_11_model_sha256"],
                              "p1_12_sha256": replay["P2-06"][1]["source"]["p1_12_models_sha256"],
                              "p1_11_versions": frozen["p1_11"]["versions"], "p1_12_versions": frozen["p1_12"]["versions"],
                              "sentence_bert": {"model": new_rep["source"]["sentence_bert_model"],
                                                "revision": new_rep["source"]["sentence_bert_revision"],
                                                "versions": new_rep["source"]["sentence_bert_versions"]},
                              "p2_08_classical_cache_hit": replay["P2-08"][1]["source"]["classical_cache_hit"]},
            "experiments": {key: {"path": str(path.relative_to(pending)), "seed": meta["seed"],
                                  "summary_sha256": file_hash(path / "summary.json"),
                                  "reference_run": references[key][0].name,
                                  "reference_sha256": file_hash(references[key][0] / "summary.json"),
                                  "versions": meta["versions"]} for key, (path, meta) in replay.items()},
            "versions": {"python": platform.python_version(), **{item: version(item)
                         for item in ("steam-absa", "scikit-learn", "numpy", "scipy", "joblib", "matplotlib", "openpyxl", "simplemma")}},
            "code_sha256": {name: file_hash(Path(__file__).with_name(name))
                            for name in ("replay.py", "replay_comparison.py", "replay_splits.py")},
        }
        # Published manifests use JSON arrays for tuples.
        summary["sentence_bert_history"] = representation_history(
            directory.parent, summary, json.loads(json_bytes(new_rep)),
        )
        settings = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config_fixed).items()}
        settings["part2_results_dir"] = "experiments"
        save_csv(pending / "split_audit.csv", audits)
        write_jsonl(pending / "split_overlaps.jsonl", overlap)
        write_bytes(pending / "config.json", json_bytes(settings))
        write_report(pending, summary, audits, replay)
        write_bytes(pending / "run.log", (
            f"{summary['created_at']} P2-12 {run_id} {summary['status']} seed={actual.seed}\n"
            + "\n".join(f"{key} {item['path']}" for key, item in summary["experiments"].items()) + "\n"
        ).encode())
        summary["artifacts_sha256"] = {item.name: file_hash(item) for item in sorted(pending.iterdir()) if item.is_file()}
        write_bytes(pending / "summary.json", json_bytes(summary))
    LOGGER.info("P2-12 %s %s: %d experiment runs, %d metric differences, %d split overlaps, %s",
                run_id, summary["status"], len(replay), len(differences), len(overlap), directory)
    return directory, summary
