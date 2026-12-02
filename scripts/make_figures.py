"""Summary chart and headline numbers for the README, built from reports/ after train.py.

    python scripts/make_figures.py

Adds a no-skill baseline so the model can be judged against something simple: the same
home/draw/away probabilities for every match, taken from the training seasons' outcome
frequencies (it therefore always picks a home win).
Writes docs/img/test_season_results.png and results/headline_metrics.json.
"""
from pathlib import Path
import json, sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REP, IMG = ROOT / "reports", ROOT / "docs" / "img"


def log_loss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))))


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    rep = json.loads((REP / "test_report.json").read_text())
    test = pd.read_csv(REP / "test_predictions.csv")
    test = test[test.model == rep["selected_classifier"]]
    y = test.target.to_numpy()  # 0 home, 1 draw, 2 away

    con = sqlite3.connect(ROOT / "data" / "epl.sqlite")
    hist = pd.read_sql("SELECT f.season_start AS season, r.home_goals, r.away_goals FROM match_results r "
                       "JOIN fixtures f USING (match_id)", con)
    train = hist[hist.season.isin(rep["train"]["seasons"])]
    rates = np.array([(train.home_goals > train.away_goals).mean(),
                      (train.home_goals == train.away_goals).mean(),
                      (train.home_goals < train.away_goals).mean()])

    rows = {
        "No-skill baseline": {"accuracy": float((y == rates.argmax()).mean()),
                             "log_loss": log_loss(np.tile(rates, (len(y), 1)), y)},
        "Elo model (selected)": rep["test_model_metrics"][rep["selected_classifier"]],
        "XGBoost": rep["test_model_metrics"]["xgb_shallow"],
        "Bookmakers' closing odds": rep["market_average_closing"],
    }
    headline = {k: {m: (round(v[m], 4) if v.get(m) is not None else None) for m in ("accuracy", "log_loss")}
                for k, v in rows.items()}
    headline["test_matches"] = int(len(y))
    headline["train_outcome_rates_HDA"] = [round(float(r), 3) for r in rates]
    (ROOT / "results" / "headline_metrics.json").write_text(json.dumps(headline, indent=2))
    print(json.dumps(headline, indent=2))

    names = list(rows)
    colors = ["#BDBDBD", "#1F6FB2", "#7FA7CF", "#E07B39"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    acc = [100 * rows[n]["accuracy"] for n in names]
    b = a1.barh(names, acc, color=colors)
    a1.bar_label(b, fmt="%.1f%%", padding=4); a1.invert_yaxis(); a1.set_xlim(0, 60)
    a1.set_title("Accuracy: picked the right result (higher is better)")
    ll_names = [n for n in names if rows[n]["log_loss"] is not None]
    ll = [rows[n]["log_loss"] for n in ll_names]
    b = a2.barh(ll_names, ll, color=[colors[names.index(n)] for n in ll_names])
    a2.bar_label(b, fmt="%.3f", padding=4); a2.invert_yaxis(); a2.set_xlim(0.95, 1.10)
    a2.set_title("Log loss: quality of the probabilities (lower is better)")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"2025/26 Premier League season, {len(y)} matches never seen during model selection", y=1.0)
    fig.tight_layout(); fig.savefig(IMG / "test_season_results.png", dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
