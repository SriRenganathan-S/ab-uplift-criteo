import json
from pathlib import Path
import matplotlib.pyplot as plt
def make():
 d=json.loads(Path("results/metrics.json").read_text()); Path("results/figures").mkdir(parents=True,exist_ok=True)
 smd=d["experiment"]["randomization"]["smd"]; plt.figure(figsize=(8,4)); plt.bar(range(len(smd)),list(smd.values())); plt.axhline(.1,color="r"); plt.axhline(-.1,color="r"); plt.xticks(range(len(smd)),list(smd),rotation=90); plt.tight_layout(); plt.savefig("results/figures/smd.png",dpi=120); plt.close()
 seg=d["experiment"]["segments"]; plt.figure(figsize=(8,4)); plt.bar(range(min(20,len(seg))),[x["lift"] for x in seg[:20]]); plt.tight_layout(); plt.savefig("results/figures/segment_lift.png",dpi=120); plt.close()
 plt.figure(figsize=(7,4));
 for m,v in d.get("uplift",{}).get("models",{}).items():
  q=v.get("qini_curve",{});
  if q.get("fraction"): plt.plot(q["fraction"],q["incremental_conversions"],label=m)
 plt.axhline(0,color="black",linewidth=.7); plt.xlabel("Test population fraction"); plt.ylabel("Cumulative incremental conversions"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig("results/figures/qini_curve.png",dpi=120); plt.close()
 models=d.get("uplift",{}).get("models",{}); plt.figure(figsize=(7,4));
 for m,v in models.items():
  ks=sorted(v.get("uplift_at_top_k",{}),key=lambda z:int(z)); plt.plot([int(k) for k in ks],[v["uplift_at_top_k"][k]["uplift"] for k in ks],marker='o',label=m)
 plt.xlabel('Top k percent'); plt.ylabel('Cumulative uplift score'); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig("results/figures/uplift_by_decile.png",dpi=120); plt.close()
if __name__=="__main__": make()

