# Premier League match prediction

![tests](https://github.com/Avi0790/epl-match-prediction/actions/workflows/tests.yml/badge.svg)

**Tools:** Python (pandas, scikit-learn, XGBoost, SciPy) · SQLite · unittest · GitHub Actions

Predicts home win / draw / away win probabilities and likely scorelines for Premier League matches, using
12 seasons of real results (2014/15 to 2025/26, 4,560 matches). The model only sees information that was
available before each match, and it is judged against bookmakers' closing odds on a season it never saw
during model selection.

## Results

Test set: all 380 matches of the 2025/26 season. Models were chosen on earlier seasons and then
scored on this season once.

![Test season results](docs/img/test_season_results.png)

| Model | Accuracy | Log loss (lower is better) |
|---|---:|---:|
| No-skill baseline (league-average odds, always picks home) | 42.6% | 1.084 |
| Elo model (selected) | 48.2% | 1.028 |
| XGBoost | 47.1% | 1.044 |
| Bookmakers' closing odds | 49.5% | 1.012 |

- The Elo model picks the right result 5.6 points more often than the no-skill baseline and gives better
  probabilities.
- It does not beat the bookmakers. Closing odds include information my model doesn't have, such as
  confirmed lineups and late betting. Over 2,000 bootstrap resamples of the season's weeks, the gap in log loss stays
  in the bookmakers' favour (95% interval +0.0005 to +0.034).
- XGBoost, with more features, did worse than the simpler Elo model. In walk-forward validation over six
  seasons (2018/19 to 2023/24), Elo also had the lowest log loss, so the simple model was chosen before
  the test season was scored.
- Scorelines: the exact score was right 11.6% of the time, and the actual score was in the model's top 5
  for 49.5% of matches. Over/under 2.5 goals was right 53.2% of the time, against 57.1% for bookmakers.

The probabilities are mostly well calibrated between 20% and 55%. Above that the model is a little
overconfident: home wins it gave about 68% happened 58% of the time.

![Calibration](docs/img/calibration.png)

## How it works

1. Data (`data/football_data/`, `epl_data/`): unmodified season files from
   [football-data.co.uk](https://www.football-data.co.uk/englandm.php) with results, shots, cards and
   bookmaker odds. `scripts/build_database.py` loads them into SQLite with validation and an audit report.
2. Features (`features.py`): Elo ratings, recent form over the last 3, 5 and 10 matches (points, goals,
   shots, shots on target), the same form split by home and away, and rest days. Every feature is computed with a strict cutoff of
   midnight before the match, so no result from the same day or later can leak in. Tests check this by
   changing future results and confirming the features don't move.
3. Models (`epl_model/`): multinomial logistic regression on Elo, a team-strength Poisson model and two
   XGBoost classifiers, each with and without Platt calibration. A separate goal model (XGBoost Poisson)
   produces the scoreline grid, rescaled to match the selected model's win/draw/loss probabilities.
4. Evaluation (`train.py`, `evaluate.py`): expanding-window walk-forward selection over six seasons,
   then one final score on 2025/26. Metrics are log loss, Brier score, ranked probability score and
   accuracy, plus a calendar-week bootstrap against the bookmakers.

## Quick start

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests       # 64 tests
bash scripts/reproduce.sh                  # rebuild database, models, results and charts (~1 minute)
```

Predict any fixture with the saved model:

```bash
python predict_week.py fixtures/demo.csv --model models/production.joblib --output predictions.csv
```

```
date,home,away,home_win_pct,draw_pct,away_win_pct,modal_score,expected_home_goals,expected_away_goals
2026-10-31,Arsenal,Chelsea,65.5,21.1,13.4,2-0,2.13,0.85
2026-10-31,Liverpool,Everton,55.4,23.9,20.7,1-1,1.90,1.03
```

The fixtures in `fixtures/demo.csv` are example pairings, not the real schedule. The model's data ends in
May 2026, so it warns that team form is out of date until newer results are loaded.

## Repository layout

```
data/football_data/   raw season CSVs (2014/15 to 2025/26)
epl_data/             ingestion, SQLite schema, validation, audits
features.py           point-in-time features
epl_model/            classifiers, goal models, scoreline matrix
train.py, evaluate.py walk-forward selection, final test, metrics
predict.py            single match; predict_week.py for a CSV of fixtures
scripts/              build_database.py, reproduce.sh, make_figures.py
results/              test-season predictions, metrics and selection (from reproduce.sh)
models/               saved production model
docs/                 full baseline report, xG experiment, data sources, schemas
tests/                64 unit and regression tests
```

## Extra experiment: rolling xG

I also tested adding rolling expected-goals (xG) features from Understat. On validation seasons the model
improved slightly (log loss 0.9676 to 0.9633), and on the 2025/26 test season it went from 1.0284 to
1.0257 (48.2% to 49.2% accuracy). The test-season improvement is within noise, and the xG data isn't
included in this repo, so I treat it as exploratory. Details: [docs/xg_experiment.md](docs/xg_experiment.md).

## What I learned

- A simple, well-built model (Elo plus logistic regression) beat XGBoost here. With about 380 matches a
  season and a lot of randomness in football, extra features mostly added noise.
- The hardest part was avoiding leakage: making sure each prediction only uses data that existed before
  kickoff. Most of the tests exist for that.
- Bookmakers' closing odds are a hard benchmark. My model ended 0.017 log loss behind them; closing that
  gap would probably need lineup and injury data.

## Limitations

- One test season (380 matches) is a small sample.
- No lineups, injuries or player data. Rest days only count Premier League matches.
- The model makes no betting claims and has not been tested for profit.

## Data and license

Match data: [football-data.co.uk](https://www.football-data.co.uk/). Code: MIT License.
Full method and numbers: [docs/baseline_report.md](docs/baseline_report.md).
