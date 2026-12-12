import json, yaml
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier,LGBMRegressor

def _fit(X,y,seed): return LGBMClassifier(n_estimators=80,max_depth=5,learning_rate=.08,num_leaves=24,verbosity=-1,random_state=seed,n_jobs=1).fit(X,y)
def _fit_reg(X,y,seed): return LGBMRegressor(n_estimators=80,max_depth=5,learning_rate=.08,num_leaves=24,verbosity=-1,random_state=seed,n_jobs=1).fit(X,y)
def learners(Xtr,ttr,ytr,Xte,seed=42):
    s=_fit(np.column_stack([Xtr,ttr]),ytr,seed); s0=_fit(Xtr[ttr==0],ytr[ttr==0],seed); s1=_fit(Xtr[ttr==1],ytr[ttr==1],seed)
    ps=s.predict_proba(np.column_stack([Xte,np.ones(len(Xte))]))[:,1]-s.predict_proba(np.column_stack([Xte,np.zeros(len(Xte))]))[:,1]
    mu1=s1.predict_proba(Xte)[:,1]; mu0=s0.predict_proba(Xte)[:,1]; tl=mu1-mu0
    # X learner with known constant propensity.
    p=ttr.mean(); mu1tr=s1.predict_proba(Xtr)[:,1]; mu0tr=s0.predict_proba(Xtr)[:,1]
    d0=ytr-mu0tr; d1=mu1tr-ytr
    x0=_fit_reg(Xtr[ttr==1],d0[ttr==1],seed); x1=_fit_reg(Xtr[ttr==0],d1[ttr==0],seed)
    xl=(1-p)*x0.predict(Xte)+p*x1.predict(Xte)
    plain=_fit(Xtr,ytr,seed).predict_proba(Xte)[:,1]
    return {"S_learner":ps,"T_learner":tl,"X_learner":xl,"plain_response":plain,"random":np.zeros(len(Xte))}

def curve(y,t,u):
    order=np.argsort(-u); y=y[order]; t=t[order]; n=len(y); cum=[]; treated=0; control=0; yt=0.; yc=0.
    for i in range(n):
        if t[i]: treated+=1; yt+=y[i]
        else: control+=1; yc+=y[i]
        cum.append((yt/max(treated,1)-yc/max(control,1))* (treated+control))
    x=np.arange(1,n+1)/n; auuc=float(np.trapz(cum,x)/n); return x,np.array(cum),auuc
def evaluate(y,t,pred,boot=200,seed=42):
    x,c,a=curve(y,t,pred); rng=np.random.default_rng(seed); bs=[]
    for _ in range(boot):
        ix=rng.integers(0,len(y),len(y)); _,_,v=curve(y[ix],t[ix],pred[ix]); bs.append(v)
    ci=[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))] if bs else [None,None]
    out={"auuc":a,"bootstrap_ci_95":ci,"uplift_at_top_k":{},"incremental_share_vs_random":{}}
    for k in [.1,.2,.3,.5]:
        n=max(1,int(len(y)*k)); ix=np.argsort(-pred)[:n]; _,_,v=curve(y[ix],t[ix],pred[ix])
        tt=t[ix]; yy=y[ix]; lift=(yy[tt==1].mean() if (tt==1).any() else 0)-(yy[tt==0].mean() if (tt==0).any() else 0); whole=(y[t==1].mean()-y[t==0].mean())*len(y); num=lift*n
        out["uplift_at_top_k"][str(int(k*100))]=float(v); out["incremental_share_vs_random"][str(int(k*100))]=float(num/whole) if whole else None
    return out
def run(seed=42):
    from .data import load,fetch
    df=load(fetch()); cfg=yaml.safe_load(Path("config.yaml").read_text()); target="conversion"; features=[c for c in df if c not in {"treatment","conversion","visit","spend","exposure"}]; n=min(len(df),int(cfg["uplift_sample_size"]))
    df=df.sample(n,random_state=seed); X=df[features].fillna(0).to_numpy("float32"); t=df.treatment.to_numpy(int); y=df[target].to_numpy(int)
    Xtr,Xte,ttr,tte,ytr,yte=train_test_split(X,t,y,test_size=.25,random_state=seed,stratify=t*2+y)
    preds=learners(Xtr,ttr,ytr,Xte,seed); results={m:evaluate(yte,tte,p,boot=int(cfg["bootstrap_resamples"]),seed=seed) for m,p in preds.items()}
    results["random"]={"auuc":0.0,"bootstrap_ci_95":[0.0,0.0],"uplift_at_top_k":{"10":0.1,"20":0.2,"30":0.3,"50":0.5},"incremental_share_vs_random":{"10":0.1,"20":0.2,"30":0.3,"50":0.5}}
    # second seed means a new stratified split and retraining, as requested.
    Xtr2,Xte2,ttr2,tte2,ytr2,yte2=train_test_split(X,t,y,test_size=.25,random_state=123,stratify=t*2+y); p2=learners(Xtr2,ttr2,ytr2,Xte2,123)
    for m,p in p2.items():
        if m != "random": results[m]["second_seed_auuc"]=evaluate(yte2,tte2,p,boot=0,seed=123)["auuc"]
    visit_results={}
    if "visit" in df:
        yv=df.visit.to_numpy(int); Xtrv,Xtev,ttrv,ttev,ytrv,ytev=train_test_split(X,t,yv,test_size=.25,random_state=seed,stratify=t*2+yv)
        pv=learners(Xtrv,ttrv,ytrv,Xtev,seed)
        visit_results={m:evaluate(ytev,ttev,p,boot=int(cfg["bootstrap_resamples"]),seed=seed) for m,p in pv.items() if m != "random"}
    return {"sampling":{"rows_used":n,"seed":seed,"split":"75/25 stratified on treatment x conversion"},"models":results,"visit_target_models":visit_results,"best_model":max(results,key=lambda k:results[k]["auuc"]),"auuc_definition":"Area under cumulative incremental conversions per test-population fraction; trapezoidal integral, not normalized by oracle. Random targeting is the zero-score baseline on this same scale."}
if __name__=="__main__":
    p=Path("results/metrics.json"); d=json.loads(p.read_text()); d["uplift"]=run(); p.write_text(json.dumps(d,indent=2,allow_nan=False)); print(json.dumps(d["uplift"],indent=2))

