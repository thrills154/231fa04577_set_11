"""Batch prediction.  Usage: python predict.py --input new_records.csv --output predictions.csv
Output columns: record_id, prediction (0 = Service Stable, 1 = SLA Breach Risk)."""
import argparse, sys
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from slapipe import config as C                      # noqa: E402
from slapipe.validation import validate_frame        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with the 8 raw feature columns (+ optional record_id)")
    ap.add_argument("--output", required=True, help="CSV to write (record_id, prediction)")
    ap.add_argument("--model", default=str(C.FINAL_MODEL))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    for problem in validate_frame(df):
        print(f"WARNING: {problem}", file=sys.stderr)
    missing = [c for c in C.RAW_FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: input is missing required columns: {missing}")

    model = joblib.load(args.model)
    pred = model.predict(df[C.RAW_FEATURES]).astype(int)
    ids = df[C.ID_COL] if C.ID_COL in df.columns else pd.Series(range(1, len(df) + 1))
    pd.DataFrame({C.ID_COL: ids, "prediction": pred}).to_csv(args.output, index=False)
    print(f"wrote {len(df)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
