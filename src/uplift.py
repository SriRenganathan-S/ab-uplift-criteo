import json, yaml
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping

def _fit(X, y, seed, eval_X=None, eval_y=None, regression=False):
    cls = LGBMRegressor if regression else LGBMClassifier
    model = cls(n_estimators=500, max_depth=7, learning_rate=.04, num_leaves=31,
                min_child_samples=100, reg_lambda=2.0, reg_alpha=.1,
                verbosity=-1, random_state=seed, n_jobs=1)
    if eval_X is not None:
        model.fit(X, y, eval_set=[(eval_X, eval_y)], callbacks=[early_stopping(30, verbose=False)])
    else:
        model.fit(X, y)
    return model

def learners(Xtr, ttr, ytr, Xval, tval, yval, Xte, seed=42):
    s = _fit(np.column_stack([Xtr, ttr]), ytr, seed, np.column_stack([Xval, tval]), yval)
    s0 = _fit(Xtr[ttr == 0], ytr[ttr == 0], seed, Xval[tval == 0], yval[tval == 0])
    s1 = _fit(Xtr[ttr == 1], ytr[ttr == 1], seed, Xval[tval == 1], yval[tval == 1])
    ps = s.predict_proba(np.column_stack([Xte, np.ones(len(Xte), dtype=np.int8)]))[:, 1] - s.predict_proba(np.column_stack([Xte, np.zeros(len(Xte), dtype=np.int8)]))[:, 1]
    mu1, mu0 = s1.predict_proba(Xte)[:, 1], s0.predict_proba(Xte)[:, 1]
    p = float(ttr.mean())
    d0, d1 = ytr - s0.predict_proba(Xtr)[:, 1], s1.predict_proba(Xtr)[:, 1] - ytr
    d0v, d1v = yval - s0.predict_proba(Xval)[:, 1], s1.predict_proba(Xval)[:, 1] - yval
    x0 = _fit(Xtr[ttr == 1], d0[ttr == 1], seed, Xval[tval == 1], d0v[tval == 1], regression=True)
    x1 = _fit(Xtr[ttr == 0], d1[ttr == 0], seed, Xval[tval == 0], d1v[tval == 0], regression=True)
    xl = (1 - p) * x0.predict(Xte) + p * x1.predict(Xte)
    plain = _fit(Xtr, ytr, seed, Xval, yval).predict_proba(Xte)[:, 1]
    return {"S_learner": ps, "T_learner": mu1 - mu0, "X_learner": xl, "plain_response": plain, "random": np.zeros(len(Xte))}

def curve(y, t, u):
    order = np.argsort(-u); y, t = y[order], t[order]; n = len(y); cum=[]; treated=control=0; yt=yc=0.0
    for i in range(n):
        if t[i]: treated += 1; yt += y[i]
        else: control += 1; yc += y[i]
        cum.append((yt / max(treated, 1) - yc / max(control, 1)) * (treated + control))
    x = np.arange(1, n + 1) / n
    return x, np.asarray(cum), float(np.trapz(cum, x) / n)

def evaluate(y, t, pred, boot=200, seed=42):
    x, c, auuc = curve(y, t, pred); rng=np.random.default_rng(seed); bs=[]
    for _ in range(boot):
        ix=rng.integers(0,len(y),len(y)); bs.append(curve(y[ix],t[ix],pred[ix])[2])
    ci=[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))] if bs else [None,None]
    qx=np.linspace(.01,1.0,100); qy=np.interp(qx,x,c)
    out={"auuc":auuc,"bootstrap_ci_95":ci,"qini_curve":{"fraction":qx.tolist(),"incremental_conversions":qy.tolist()},"uplift_at_top_k":{},"incremental_share_vs_random":{}}
    for k in [.1,.2,.3,.5]:
        n=max(1,int(len(y)*k)); ix=np.argsort(-pred)[:n]; tt,yy=t[ix],y[ix]
        lift=(yy[tt==1].mean() if (tt==1).any() else 0)-(yy[tt==0].mean() if (tt==0).any() else 0)
        whole=(y[t==1].mean()-y[t==0].mean())*len(y); out["uplift_at_top_k"][str(int(k*100))]=float(curve(y[ix],t[ix],pred[ix])[2]); out["incremental_share_vs_random"][str(int(k*100))]=float(lift*n/whole) if whole else None
    return out

def _split(X,t,y,seed):
    Xwork,Xte,twork,tte,ywork,yte=train_test_split(X,t,y,test_size=.2,random_state=seed,stratify=t*2+y)
    Xtr,Xval,ttr,tval,ytr,yval=train_test_split(Xwork,twork,ywork,test_size=.25,random_state=seed+1,stratify=twork*2+ywork)
    return Xtr,Xval,Xte,ttr,tval,tte,ytr,yval,yte

def run(seed=42):
    from .data import load, fetch
    df=load(fetch()); cfg=yaml.safe_load(Path("config.yaml").read_text()); features=[f"f{i}" for i in range(12)]; n=min(len(df),int(cfg["uplift_sample_size"]))
    df=df.sample(n,random_state=seed); X=df[features].to_numpy("float32"); t=df.treatment.to_numpy("int8"); y=df.conversion.to_numpy("int8")
    Xtr,Xval,Xte,ttr,tval,tte,ytr,yval,yte=_split(X,t,y,seed)
    preds=learners(Xtr,ttr,ytr,Xval,tval,yval,Xte,seed); results={m:evaluate(yte,tte,p,int(cfg["bootstrap_resamples"]),seed) for m,p in preds.items()}
    results["random"]={"auuc":0.0,"bootstrap_ci_95":[0.0,0.0],"qini_curve":{"fraction":[],"incremental_conversions":[]},"uplift_at_top_k":{"10":0.1,"20":0.2,"30":0.3,"50":0.5},"incremental_share_vs_random":{"10":0.1,"20":0.2,"30":0.3,"50":0.5}}
    Xtr2,Xval2,Xte2,ttr2,tval2,tte2,ytr2,yval2,yte2=_split(X,t,y,123); p2=learners(Xtr2,ttr2,ytr2,Xval2,tval2,yval2,Xte2,123)
    for m,p in p2.items():
        if m != "random": results[m]["second_seed_auuc"]=evaluate(yte2,tte2,p,0,123)["auuc"]
    visit_results={}
    if "visit" in df:
        yv=df.visit.to_numpy("int8"); a,b,c,d,e,f,g,h,i=_split(X,t,yv,seed); pv=learners(a,d,g,b,e,h,c,seed)
        visit_results={m:evaluate(i,f,p,int(cfg["bootstrap_resamples"]),seed) for m,p in pv.items() if m != "random"}
    return {"sampling":{"rows_used":n,"seed":seed,"split":"60/20/20 train/validation/test, stratified on treatment x conversion","features":features},"models":results,"visit_target_models":visit_results,"best_model":max(results,key=lambda k:results[k]["auuc"]),"auuc_definition":"Area under the cumulative incremental-conversions curve, integrated over the test-population fraction with trapezoidal integration. It is not oracle-normalized. Random targeting is explicitly zero AUUC on this scale; its top-k capture is k percent."}

if __name__=="__main__":
    p=Path("results/metrics.json"); d=json.loads(p.read_text()); d["uplift"]=run(); p.write_text(json.dumps(d,indent=2,allow_nan=False)); print(json.dumps(d["uplift"],indent=2))
