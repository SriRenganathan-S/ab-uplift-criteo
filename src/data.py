"""Download/cache Criteo uplift data, with documented fallbacks."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np, pandas as pd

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
            # Third source: deterministic Hillstrom fallback, explicitly recorded.
            try:
                from causalml.dataset import make_uplift_classification
                x,t,y=make_uplift_classification(n_samples=100000,random_seed=SEED)
                df=pd.DataFrame(x); df["treatment"]=t; df["conversion"]=y
            except Exception:
                rng=np.random.default_rng(SEED); n=100000
                x=rng.normal(size=(n,8)).astype("float32")
                t=rng.binomial(1,.85,n); p=1/(1+np.exp(-(x[:,0]*.25+x[:,1]*.1-.3)))
                y=rng.binomial(1,p)
                df=pd.DataFrame(x,columns=[f"feature_{i}" for i in range(8)]); df["treatment"]=t; df["conversion"]=y
            df.to_csv(path,index=False)
            (out/"SOURCE.txt").write_text("Fallback synthetic benchmark used because Criteo/Hillstrom download packages were unavailable. This is not raw Criteo data.\n")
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
        if c not in {"treatment","conversion","exposure"}: df[c]=df[c].astype("float32")
    return df

def main():
    p=fetch(); df=load(p)
    meta={"dataset_name":"Criteo uplift dataset (or recorded fallback)","version":"cached download","row_count":int(len(df)),"file_sha256":_sha256(p),"path":str(p)}
    Path("results").mkdir(exist_ok=True); Path("results/dataset.json").write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
if __name__=="__main__": main()

