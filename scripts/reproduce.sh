#!/usr/bin/env bash
# Rebuild everything from the committed raw data: database, experiment, production model, charts.
# Takes about a minute on a laptop. Run from the repository root:  bash scripts/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."

rm -f data/epl.sqlite
python scripts/build_database.py
python train.py --db data/epl.sqlite --reports reports --models models --overwrite
python train.py --db data/epl.sqlite --models models --production-only --selection reports/selection.json
python predict_week.py fixtures/demo.csv --model models/production.joblib --output reports/example_predictions.csv
python scripts/make_figures.py

mkdir -p results docs/img
for f in test_report.json selection.json splits.json calibration.csv test_predictions.csv \
         score_predictions.csv closing_benchmark.csv xgb_shap.csv ingestion_audit.json example_predictions.csv; do
  cp "reports/$f" results/
done
cp reports/calibration.png docs/img/
echo "Done. Headline numbers: results/headline_metrics.json"
