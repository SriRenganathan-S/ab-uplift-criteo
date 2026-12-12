"""Local Criteo Uplift v2.1 loader. No network access is used."""
from pathlib import Path
import hashlib, json
import pandas as pd

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = PROJECT_ROOT / "data/raw/criteo-uplift-v2.1.csv"
EXPECTED_COLUMNS = [f"f{i}" for i in range(12)] + ["treatment", "conversion", "visit", "exposure"]
DTYPES = {**{f"f{i}": "float32" for i in range(12)}, **{c: "int8" for c in ["treatment", "conversion", "visit", "exposure"]}}

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def fetch():
    if not DEFAULT_PATH.exists():
        raise FileNotFoundError(f"Required local Criteo file is missing: {DEFAULT_PATH}. Downloads are disabled.")
    return DEFAULT_PATH

def load(path=None):
    path = Path(path or fetch())
    if not path.exists():
        raise FileNotFoundError(f"Required local Criteo file is missing: {path}. Downloads are disabled.")
    df = pd.read_csv(path, engine="c", dtype=DTYPES)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected Criteo schema: {list(df.columns)}")
    if int(df.isna().sum().sum()) != 0:
        raise ValueError("Criteo file contains missing values")
    if not bool(df["treatment"].isin([0, 1]).all()):
        raise ValueError("treatment must be binary")
    return df

def metadata(df=None):
    path = fetch()
    if df is None:
        df = load(path)
    return {
        "dataset_name": "Criteo Uplift v2.1",
        "version": "v2.1",
        "file_name": path.name,
        "file_size_bytes": path.stat().st_size,
        "file_sha256": file_sha256(path),
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "treatment_share": float(df["treatment"].mean()),
    }

def main():
    df = load()
    meta = metadata(df)
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results/dataset.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
