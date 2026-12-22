.DEFAULT_GOAL := help

UV ?= uv
CONFIG ?= config/config.yaml
PORT ?= 8765

run_cli = $(UV) run --locked $(1) steam-absa
all_extras = --extra embeddings --extra clustering --extra sentiment
comparison_extras = $(all_extras) --extra representations
scope = --config "$(CONFIG)" $(if $(RUN_ID),--run-id "$(RUN_ID)") $(if $(APP_ID),--app-id "$(APP_ID)") $(if $(DATA_DIR),--data-dir "$(DATA_DIR)")
offline = $(if $(filter 1,$(OFFLINE)),--offline)
limit = $(if $(REVIEW_LIMIT),--review-limit "$(REVIEW_LIMIT)")
annotations = $(if $(ANNOTATIONS),--annotations "$(ANNOTATIONS)")
cluster_run = $(if $(CLUSTER_RUN),--cluster-run "$(CLUSTER_RUN)")

.PHONY: help setup stages check check-config test run collect audit preprocess segment export-annotations import-annotations embed cluster review-clusters train score-fragments extract extract-reasons train-informativeness compare-informativeness
.PHONY: compare-recommendations import-h2-review analyze-playtime compare-sentiment run-experiment-c compare-representations detect-novelty evaluate report reproduce

help:
	@printf '%s\n' \
	  'make setup          Install locked dependencies and pipeline extras' \
	  'make check          Validate configuration' \
	  'make test           Run the test suite' \
	  'make run            Run the research pipeline through P1-13' \
	  'make stages         List CLI stages' \
	  'Individual targets: collect audit preprocess segment export-annotations import-annotations' \
	  '                    embed cluster' \
	  '                    review-clusters train score-fragments extract extract-reasons' \
	  '                    train-informativeness compare-informativeness' \
	  '                    compare-recommendations import-h2-review analyze-playtime compare-sentiment' \
	  '                    run-experiment-c compare-representations detect-novelty evaluate report reproduce' \
	  'Overrides: CONFIG RUN_ID APP_ID DATA_DIR OFFLINE=1 REVIEW_LIMIT ALGORITHM CLUSTER_RUN' \
	  '           ANNOTATIONS ANNOTATION_RUN DOCUMENT_RUN PREDICTION_RUN TARGET_RUN' \
	  '           INFORMATIVENESS_RUN REASON_RUN H2_RUN PLAYTIME_RUN H4_RUN EXPERIMENT_C_RUN' \
	  '           ACCEPT_DRAFT=1 REPORT_APP_ID REPORT_RUN PORT'

setup:
	$(UV) sync --locked $(comparison_extras)

stages:
	$(call run_cli) stages

check: check-config

check-config:
	$(call run_cli) check-config --config "$(CONFIG)"

test:
	$(UV) run --locked $(comparison_extras) python -m unittest discover -s tests -v

collect:
	$(call run_cli) collect $(scope) $(limit) $(offline)

audit preprocess segment export-annotations:
	$(call run_cli) $@ $(scope)

import-annotations:
	$(call run_cli,--extra sentiment) import-annotations $(scope) $(annotations)

embed:
	$(call run_cli,--extra embeddings) embed $(scope) $(offline)

cluster:
	$(call run_cli,--extra clustering) cluster $(scope) --algorithm "$(or $(ALGORITHM),kmeans)"

review-clusters:
	$(call run_cli) review-clusters $(scope) --port "$(PORT)"

train:
	$(call run_cli,--extra sentiment) train $(scope) $(annotations)

train-informativeness:
	$(call run_cli,--extra sentiment) train-informativeness $(scope) $(if $(ANNOTATION_RUN),--annotation-run "$(ANNOTATION_RUN)")

compare-informativeness:
	$(call run_cli,--extra sentiment) compare-informativeness $(scope) $(annotations) $(if $(TARGET_RUN),--target-run "$(TARGET_RUN)") $(if $(INFORMATIVENESS_RUN),--informativeness-run "$(INFORMATIVENESS_RUN)")

compare-recommendations:
	$(call run_cli,--extra sentiment) compare-recommendations $(scope) $(if $(REASON_RUN),--reason-run "$(REASON_RUN)")

import-h2-review:
	$(call run_cli,--extra sentiment) import-h2-review $(scope) $(annotations) $(if $(H2_RUN),--h2-run "$(H2_RUN)") $(if $(filter 1,$(ACCEPT_DRAFT)),--accept-draft)

analyze-playtime:
	$(call run_cli,--extra sentiment) analyze-playtime $(scope) $(if $(REASON_RUN),--reason-run "$(REASON_RUN)") $(if $(INFORMATIVENESS_RUN),--informativeness-run "$(INFORMATIVENESS_RUN)")

compare-sentiment:
	$(call run_cli,--extra sentiment) compare-sentiment $(scope) $(annotations) $(if $(PREDICTION_RUN),--prediction-run "$(PREDICTION_RUN)")

run-experiment-c:
	$(call run_cli,--extra sentiment) run-experiment-c $(scope) $(if $(H2_RUN),--h2-run "$(H2_RUN)") $(if $(PLAYTIME_RUN),--playtime-run "$(PLAYTIME_RUN)") $(if $(H4_RUN),--h4-run "$(H4_RUN)") $(if $(INFORMATIVENESS_RUN),--informativeness-run "$(INFORMATIVENESS_RUN)")

compare-representations:
	$(call run_cli,--extra clustering --extra sentiment --extra representations) compare-representations $(scope) $(cluster_run) $(annotations) $(if $(PREDICTION_RUN),--prediction-run "$(PREDICTION_RUN)")

detect-novelty:
	$(call run_cli,--extra sentiment) detect-novelty $(scope) $(annotations) $(if $(PREDICTION_RUN),--prediction-run "$(PREDICTION_RUN)")

evaluate:
	$(call run_cli,--extra sentiment) evaluate $(scope) $(if $(EXPERIMENT_C_RUN),--experiment-c-run "$(EXPERIMENT_C_RUN)")

report:
	$(call run_cli,--extra sentiment) report $(scope) $(if $(EXPERIMENT_C_RUN),--experiment-c-run "$(EXPERIMENT_C_RUN)") $(if $(REPORT_APP_ID),--report-app-id "$(REPORT_APP_ID)")

reproduce:
	$(UV) run --locked --offline $(comparison_extras) steam-absa reproduce $(scope) $(annotations) $(if $(REPORT_RUN),--report-run "$(REPORT_RUN)")

score-fragments:
	$(call run_cli,--extra sentiment) score-fragments $(scope) $(annotations) $(cluster_run) $(if $(DOCUMENT_RUN),--document-run "$(DOCUMENT_RUN)")

run:
	$(call run_cli,$(all_extras)) run $(scope) $(limit) $(offline) $(annotations) $(cluster_run) $(if $(ALGORITHM),--algorithm "$(ALGORITHM)") $(if $(REPORT_APP_ID),--report-app-id "$(REPORT_APP_ID)")

extract:
	$(call run_cli) extract $(scope) $(if $(PREDICTION_RUN),--prediction-run "$(PREDICTION_RUN)")

extract-reasons:
	$(call run_cli) extract-reasons $(scope) $(if $(TARGET_RUN),--target-run "$(TARGET_RUN)")
