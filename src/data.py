"""Download/cache Criteo uplift data, with documented fallbacks."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np, pandas as pd
from urllib.request import urlopen

SEED=42
def _sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def fetch():
    out=Path("data/raw"); out.mkdir(parents=True,exist_ok=True)
    path=out/"uplift.csv"
    if path.exists(): return path
    # First requested source: scikit-uplift. API versions vary, so normalize defensively.
    try:
        from sklift.datasets import fetch_criteo
        d=fetch_criteo(percent10=False)
        if hasattr(d,"data"):
            df=d.data.copy()
            if hasattr(d,"treatment"): df["treatment"]=d.treatment
            if hasattr(d,"target"): df["conversion"]=d.target
            if hasattr(d,"feature_names"): df.columns=list(d.feature_names)+["treatment","conversion"]
        elif isinstance(d,tuple): df=pd.DataFrame(d[0]); df["treatment"]=d[1]; df["conversion"]=d[2]
        else: df=pd.DataFrame(d)
        df.to_csv(path,index=False); return path
    except Exception as first_error:
        # Second source: public Hugging Face Criteo copies, downloaded through datasets.
        try:
            from datasets import load_dataset
            ds=load_dataset("criteo-uplift",split="train")
            pd.DataFrame(ds).to_csv(path,index=False); return path
        except Exception:
            # Third source: public Hillstrom MineThatData email experiment.
            try:
                url="http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
                with urlopen(url,timeout=60) as response: raw=response.read()
                df=pd.read_csv(pd.io.common.BytesIO(raw))
                df=df[df["segment"].isin(["Mens E-Mail","No E-Mail"])].copy()
                df["treatment"]=(df["segment"]=="Mens E-Mail").astype(int)
                df=df.drop(columns=["segment"])
                (out/"SOURCE.txt").write_text("Hillstrom MineThatData E-Mail Analytics And Data Mining Challenge, public CSV; Mens E-Mail versus No E-Mail arms.\nSource: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv\n")
            except Exception:
                raise RuntimeError("Criteo and Hillstrom downloads failed; no permitted dataset fallback is available.")
            df.to_csv(path,index=False)
            return path

def load(path=None):
    path=Path(path or fetch())
    df=pd.read_csv(path)
    # Normalize common names and use float32 for covariates.
    ren={c:"treatment" for c in df.columns if c.lower() in {"treatment","treat","t"}}
    ren.update({c:"conversion" for c in df.columns if c.lower() in {"conversion","target","y"}})
    df=df.rename(columns=ren)
    if "conversion" not in df or "treatment" not in df: raise ValueError("Dataset must contain treatment and conversion")
    for c in df.columns:
        if c not in {"treatment","conversion","visit","exposure"}:
            if not pd.api.types.is_numeric_dtype(df[c]): df[c]=df[c].astype("category").cat.codes
            df[c]=df[c].astype("float32")
    return df

def main():
    p=fetch(); df=load(p)
    source=(Path("data/raw/SOURCE.txt").read_text().splitlines()[0] if Path("data/raw/SOURCE.txt").exists() else "Criteo uplift dataset")
    meta={"dataset_name":source,"version":"cached download","row_count":int(len(df)),"file_sha256":_sha256(p),"path":str(p)}
    Path("results").mkdir(exist_ok=True); Path("results/dataset.json").write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
if __name__=="__main__": main()

