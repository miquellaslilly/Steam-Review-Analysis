.DEFAULT_GOAL := help

UV ?= uv
CONFIG ?= config/config.yaml
PORT ?= 8765

run_cli = $(UV) run --locked $(1) steam-absa
all_extras = --extra embeddings --extra clustering --extra sentiment
scope = --config "$(CONFIG)" $(if $(RUN_ID),--run-id "$(RUN_ID)") $(if $(APP_ID),--app-id "$(APP_ID)") $(if $(DATA_DIR),--data-dir "$(DATA_DIR)")
offline = $(if $(filter 1,$(OFFLINE)),--offline)
limit = $(if $(REVIEW_LIMIT),--review-limit "$(REVIEW_LIMIT)")
annotations = $(if $(ANNOTATIONS),--annotations "$(ANNOTATIONS)")
cluster_run = $(if $(CLUSTER_RUN),--cluster-run "$(CLUSTER_RUN)")

.PHONY: help setup stages check check-config test run collect audit preprocess segment export-annotations import-annotations embed cluster review-clusters train score-fragments extract extract-reasons train-informativeness

help:
	@printf '%s\n' \
	  'make setup          Install locked dependencies and pipeline extras' \
	  'make check          Validate configuration' \
	  'make test           Run the test suite' \
	  'make run            Run the research pipeline through P1-13' \
	  'make stages         List CLI stages' \
	  'Individual targets: collect audit preprocess segment export-annotations import-annotations' \
	  '                    embed cluster' \
	  '                    review-clusters train score-fragments extract extract-reasons train-informativeness' \
	  'Overrides: CONFIG RUN_ID APP_ID DATA_DIR OFFLINE=1 REVIEW_LIMIT ALGORITHM CLUSTER_RUN' \
	  '           ANNOTATIONS ANNOTATION_RUN DOCUMENT_RUN PREDICTION_RUN TARGET_RUN REPORT_APP_ID PORT'

setup:
	$(UV) sync --locked $(all_extras)

stages:
	$(call run_cli) stages

check: check-config

check-config:
	$(call run_cli) check-config --config "$(CONFIG)"

test:
	$(UV) run --locked $(all_extras) python -m unittest discover -s tests -v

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

score-fragments:
	$(call run_cli,--extra sentiment) score-fragments $(scope) $(annotations) $(cluster_run) $(if $(DOCUMENT_RUN),--document-run "$(DOCUMENT_RUN)")

run:
	$(call run_cli,$(all_extras)) run $(scope) $(limit) $(offline) $(annotations) $(cluster_run) $(if $(ALGORITHM),--algorithm "$(ALGORITHM)") $(if $(REPORT_APP_ID),--report-app-id "$(REPORT_APP_ID)")

extract:
	$(call run_cli) extract $(scope) $(if $(PREDICTION_RUN),--prediction-run "$(PREDICTION_RUN)")

extract-reasons:
	$(call run_cli) extract-reasons $(scope) $(if $(TARGET_RUN),--target-run "$(TARGET_RUN)")
