"""Build data/epl.sqlite from the committed football-data.co.uk season files.

    python scripts/build_database.py            # writes data/epl.sqlite
    python scripts/build_database.py --db other.sqlite

The CSVs in data/football_data/ are unmodified downloads of
https://www.football-data.co.uk/mmz4281/<season>/E0.csv for 2014/15 to 2025/26.
"""
import argparse, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/epl.sqlite")
    args = p.parse_args()
    db = ROOT / args.db
    if db.exists():
        sys.exit(f"{db} already exists; delete it or choose another --db")
    files = sorted((ROOT / "data" / "football_data").glob("E0_*.csv"))
    run = lambda *a: subprocess.run([sys.executable, "data_ingest.py", "--db", str(db), *a], cwd=ROOT, check=True)
    run("init")
    for f in files:
        season = int(re.search(r"E0_(\d{4})-", f.name).group(1))
        print(f"importing {f.name} as season {season}/{season + 1}")
        run("import-football-data", "--file", str(f), "--season", str(season))
    run("audit", "--output", "reports/ingestion_audit.json")
    print(f"built {db} from {len(files)} seasons")


if __name__ == "__main__":
    main()
