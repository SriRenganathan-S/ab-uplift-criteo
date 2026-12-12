import json, yaml
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from .data import load, fetch
from .stats import two_prop_ztest,diff_ci,srm,benjamini_hochberg

def analyze(df):
    t=df.treatment.astype(int).to_numpy(); y=df.conversion.astype(int).to_numpy(); nt=int(t.sum()); nc=int((1-t).sum())
    cov=[c for c in df.columns if c not in {"treatment","conversion","exposure"}]
    smd={}
    for c in cov:
        a=df.loc[t==1,c].to_numpy(); b=df.loc[t==0,c].to_numpy(); den=np.sqrt((np.var(a)+np.var(b))/2)
        smd[c]=float((np.mean(a)-np.mean(b))/den) if den else 0.0
    conv=two_prop_ztest(int(y[t==1].sum()),nt,int(y[t==0].sum()),nc); conv["ci_95"] = diff_ci(int(y[t==1].sum()),nt,int(y[t==0].sum()),nc)
    visit_col="visit" if "visit" in df else None
    # The Criteo visit outcome is commonly encoded as a second binary target; absent it, record unavailable.
    if visit_col: visit=two_prop_ztest(int(df.loc[t==1,visit_col].sum()),nt,int(df.loc[t==0,visit_col].sum()),nc); visit["ci_95"]=diff_ci(int(df.loc[t==1,visit_col].sum()),nt,int(df.loc[t==0,visit_col].sum()),nc)
    else: visit={"available":False}
    segments=[]; pvals=[]
    for c in cov[:min(10,len(cov))]:
        try: q=pd.qcut(df[c],4,duplicates="drop")
        except Exception: continue
        for lev,g in df.assign(_q=q).groupby("_q",observed=True):
            if g.treatment.nunique()<2: continue
            z=two_prop_ztest(int(g.loc[g.treatment==1,"conversion"].sum()),int((g.treatment==1).sum()),int(g.loc[g.treatment==0,"conversion"].sum()),int((g.treatment==0).sum()))
            segments.append({"feature":c,"quantile":str(lev),"lift":z["absolute_lift"],"raw_p_value":z["p_value"]}); pvals.append(z["p_value"])
    bh=benjamini_hochberg(pvals)
    for x,b in zip(segments,bh): x.update(b)
    return {"data_quality":{"missing_values":int(df.isna().sum().sum()),"duplicates":int(df.duplicated().sum()),"n_rows":len(df),"n_treatment":nt,"n_control":nc},"srm":srm(nt,nc,.85),"randomization":{"smd":smd,"max_abs_smd":max(abs(x) for x in smd.values()) if smd else 0,"flagged_features":[k for k,v in smd.items() if abs(v)>.1]},"conversion":conv,"visit":visit,"segments":segments,"multiple_testing":{"family":"visit plus all exploratory segment tests","bh":bh}}

def main():
    Path("results/figures").mkdir(parents=True,exist_ok=True); df=load(fetch()); r=analyze(df)
    existing=json.loads(Path("results/dataset.json").read_text()) if Path("results/dataset.json").exists() else {}
    cfg=yaml.safe_load(Path("config.yaml").read_text()); out={"dataset":existing,"experiment":r,"assumptions":{"value_per_conversion":cfg["value_per_conversion"],"cost_per_treated_user":cfg["cost_per_treated_user"]}}
    Path("results/metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)); print(json.dumps(r,indent=2))
if __name__=="__main__": main()

